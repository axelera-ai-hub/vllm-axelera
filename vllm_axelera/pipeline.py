from __future__ import annotations

import json
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

# The manifest file, in the root of every compiled artifact directory.
_MANIFEST_NAME = "pipeline.json"


def _normalized_ladder(name: str, ladder: tuple[int, ...], context_len: int) -> tuple[int, ...]:
    """`ladder` sorted and deduplicated, or the single full-context bucket for an empty
    one. Raises ValueError, naming the field, for one no graph could have been compiled
    for."""
    if not ladder:
        return (context_len,)
    # Exact integers only: int() would truncate 127.9 to a bucket no graph was
    # compiled for, and fail on None with a TypeError naming no field.
    if not all(isinstance(c, numbers.Integral) and not isinstance(c, bool) for c in ladder):
        raise ValueError(f"{name} {ladder} must all be integers")
    buckets = tuple(sorted({int(c) for c in ladder}))
    if buckets[0] <= 0 or buckets[-1] != context_len:
        raise ValueError(
            f"{name} {buckets} must be positive and the widest must be "
            f"context_len {context_len}. A request is admitted against "
            "context_len, so a ladder that stops short of it would leave the "
            "longest sequences with no graph to run"
        )
    # The attention masks are laid out in 64-key PWORDs (make_prefill_mask /
    # make_decode_mask), so reject here what would otherwise fail mid-step.
    if any(c % 64 for c in buckets):
        raise ValueError(f"{name} {buckets} must all be multiples of 64")
    return buckets


@dataclass(frozen=True, kw_only=True)
class Pipeline:
    """The metadata that comes with a a compiled artifact in pipeline.json"""

    # The HF model this artifact was compiled from: what ``--model`` is matched
    # against, so an artifact that names none could never be selected.
    repo_id: str
    # Depth of the compiled KV cache, so the longest sequence a row can hold:
    # what both attention masks are sized to and what a request is capped at.
    context_len: int
    # Rows the prefill graph is compiled for; always 1 in practice (one
    # sequence is ingested at a time, into a row the host picks).
    prefill_batch_size: int = 1
    # KV-cache rows in the artifact, all run by the decode graph in lockstep,
    # and so the number of sequences served concurrently.
    decode_batch_size: int = 1
    # Query positions per prefill call, for chunked prefill. None means
    # unchunked (absent or 0 in the manifest): one call ingests a full context.
    chunk_len: int | None = None
    # Attended spans the artifact carries decode graphs for, so a short sequence can
    # run a graph that reads only a prefix of the KV cache (which is always allocated
    # at the full context_len). As in the manifest, always the full ladder, ending at
    # context_len: (context_len,) for an unbucketed build. `__post_init__` sorts and
    # deduplicates it, checks that each span is a positive multiple of 64 and the
    # widest is context_len, and fills in (context_len,) when left empty.
    context_buckets: tuple[int, ...] = ()
    # Attended spans the artifact carries prefill graphs for, normalized and checked the
    # same way. The framework writes the decode ladder here, or (context_len,) for a
    # build that buckets decode only (`bucket_prefill=False`).
    prefill_context_buckets: tuple[int, ...] = ()
    # Whether the lm_head runs as a device graph rather than the host gemv
    has_device_lm_head: bool = False
    # AI cores the build is sharded over, i.e. the sub-devices the connection has
    # to reserve (4 on Metis, 8 on Europa).
    num_cores: int = 1
    # Artifact-relative names of the two files the plugin loads next to the
    # manifest: the device graph spec, and the host-side weights (embedding,
    # final norm, RoPE/attention constants).
    device_model_json: str = "model.json"
    host_params: str = "host_params.npz"
    # this value must be 1 to be served with this pluging
    # >1 values assume that prefill chunks must be modified on the host
    # in order to handle conv1d windows that span multiple prefill chunks
    min_padded_remainder: int = 1
    # Every manifest key with no field above, kept verbatim.
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Normalized here, however the Pipeline was built, so every reader can walk
        # a ladder narrowest-first (see AxeleraRuntime._bucket_for).
        for name in ("context_buckets", "prefill_context_buckets"):
            object.__setattr__(
                self, name, _normalized_ladder(name, getattr(self, name), self.context_len)
            )

    @classmethod
    def from_json(
        cls, manifest: Mapping[str, Any], *, source: str | Path = _MANIFEST_NAME
    ) -> Pipeline:
        # `source` names the manifest in the errors below; `load` passes the
        # file it read, so a bad artifact is identified by path.
        repo_id = manifest.get("repo_id")
        if not repo_id:
            raise ValueError(
                f"{source} names no repo_id: an artifact that does not record the checkpoint "
                "it was built from can never be matched to --model, so it cannot be loaded"
            )
        context_len = manifest.get("context_len")
        if context_len is None:
            raise ValueError(
                f"{source} declares no context_len: the compiled KV-cache depth is what every "
                "attention mask is sized to, so the artifact cannot be run"
            )
        num_cores = manifest.get("num_cores")
        if num_cores is None:
            raise ValueError(
                f"{source} declares no num_cores: the number of AI cores the build is sharded over "
                "is what the connection must reserve, so the artifact cannot be run"
            )
        chunk_len = manifest.get("chunk_len")
        decode_batch_size = manifest.get("decode_batch_size", manifest.get("batch_size", 1))
        # The framework writes both ladders on every build, and neither before it could
        # bucket: such an artifact is unbucketed, (context_len,) for both. A manifest with
        # only `context_buckets` prefills on that ladder, as the framework's own reader
        # of it (model_axscript/llm/generate.py) assumes.
        ladders = {}
        for name in ("context_buckets", "prefill_context_buckets"):
            ladder = manifest.get(name) or manifest.get("context_buckets")
            if ladder and not isinstance(ladder, list):
                raise ValueError(
                    f"{source}: {name} must be a list of attended spans, got {ladder!r}"
                )
            ladders[name] = tuple(ladder or ())
        try:
            pipeline = cls(
                repo_id=str(repo_id),
                context_len=int(context_len),
                prefill_batch_size=int(manifest.get("prefill_batch_size", 1)),
                decode_batch_size=int(decode_batch_size),
                # Falsy (absent, null, or an explicit 0) means unchunked.
                chunk_len=int(chunk_len) if chunk_len else None,
                **ladders,
                has_device_lm_head=bool(manifest.get("device_lm_head", False)),
                num_cores=int(num_cores),
                device_model_json=str(manifest.get("device_model_json") or "model.json"),
                host_params=str(manifest.get("host_params") or "host_params.npz"),
                min_padded_remainder=int(manifest.get("min_padded_remainder") or 1),
                # Whatever the fields above did not consume. Each field is named for
                # its manifest key, so they are the key set -- plus the batch_size
                # alias read into decode_batch_size and the device_lm_head alias
                # read into has_device_lm_head, and minus `extra` itself.
                extra={
                    key: value
                    for key, value in manifest.items()
                    if key
                    not in (
                        {f.name for f in fields(cls)} - {"extra"}
                        | {"batch_size", "device_lm_head"}
                    )
                },
            )
        except ValueError as e:
            # Name the manifest, which __post_init__ cannot see.
            raise ValueError(f"{source}: {e}") from None
        return pipeline

    @classmethod
    def load(cls, artifact_dir: str | Path) -> Pipeline:
        manifest = Path(artifact_dir).expanduser() / _MANIFEST_NAME
        if not manifest.exists():
            raise FileNotFoundError(
                f"{manifest.parent} is not a compiled Europa artifact (no {_MANIFEST_NAME}); "
                "build one with axelera_compiler/scripts/build_llm_artifacts.py"
            )
        return cls.from_json(json.loads(manifest.read_text()), source=manifest)
