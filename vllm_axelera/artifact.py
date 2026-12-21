"""Resolve which compiled Europa artifact serves a given ``VllmConfig``.

Normally vLLM can load a model from Pytorch at runtime. In our case, compilation is a
separate expensive step. For simplicity, assume that compilation has been done and is available in an
artifact directory.

Which model to load is still passed through ``--model`` (or ``VLLM_MODEL``), but
a pre-compiled artifact is searched in the artifact directory.

The artifact directory contains a list of folders, each corresponding to a compiled
artifact.

A compiled artifact is frozen for
* A model (ie qwen3-0.6b)
* A maximum context length (ie 2048)
* A prefill batch size (always 1 for now: one sequence ingested at a time,
  into a row the host picks by running that row's own prefill graph -- see
  ``vllm_axelera.artifact_contract.prefill_slot_graph_name``) and a decode batch size (the
  number of KV-cache rows the fixed decode graph runs concurrently, ie 1, 2, 4, 8, 16)
* A chunk size for chunked prefill (ie 0, 128, 256, 512, 1024, 2048)

Which artifact to run is normally said outright, with
``--additional_config '{"artifact_dir": "/path/to/artifact"}'``; nothing is then
inferred from the rest of the config.

Without it, the artifact compiled for ``--model`` with the widest coverage is
used -- the longest context, then the widest batch -- so an unattended server
serves as many requests as the available builds allow, at the per-step cost of
running a graph wider than the workload needs. ``batch``, ``context_len`` and
``chunk_len`` in ``--additional_config`` constrain that fallback -- they address
a compiled shape without needing to know directory names -- and vLLM raises if
nothing satisfies them (or if no artifact is compiled for the model at all).

Note that ``--max-num-seqs`` is an *output* of this, not an input: the platform
sets it to the chosen artifact's ``pipeline.decode_batch_size``, since the decode
graph always runs that many rows together regardless of how many are actually
live. Use the ``batch`` key above to ask for a narrower build.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from vllm.logger import init_logger

from vllm_axelera.pipeline import _MANIFEST_NAME, Pipeline

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# Directory *of* artifacts (one subdirectory each), not a single artifact.
ROOT_ENV = "AXELERA_ARTIFACT_ROOT"
# Checked into the package as a gitignored directory of real builds or symlinks
# to them, so an in-tree checkout works with no env at all.
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "artifacts"
# additional_config key naming one artifact explicitly. The intended way in;
# everything below it is the fallback for when nobody said.
ARTIFACT_DIR_KEY = "artifact_dir"
# additional_config key declaring the context an artifact must cover.
CONTEXT_LEN_KEY = "context_len"
# additional_config key requesting a specific compiled decode_batch_size (the
# decode graph's lockstep width).
BATCH_KEY = "batch"
# additional_config key requesting a specific compiled chunk_len (0 = unchunked).
CHUNK_LEN_KEY = "chunk_len"
# additional_config key capping the prompt tokens prefilled per engine step
# (rounded down to whole chunk_len calls; default one chunk). Not an artifact
# selector -- see AxeleraPlatform.
PREFILL_BUDGET_KEY = "prefill_budget"


@dataclass(frozen=True)
class Artifact:
    """A compiled artifact directory, paired with the manifest describing it.

    Where it is, and what shape it was compiled at -- nothing else. Every
    compiled-shape field is read off ``pipeline`` (``artifact.pipeline.chunk_len``,
    ``artifact.pipeline.decode_batch_size``, ...), which parses the manifest once
    for the whole plugin.
    """

    # Directory of the compiled artifact (e.g. .../artifacts/qwen3-0.6b-ctx2048-b8).
    path: Path
    # That directory's pipeline.json, parsed.
    pipeline: Pipeline

    @classmethod
    def load(cls, path: str | Path) -> Artifact:
        path = Path(path).expanduser()
        return cls(path=path, pipeline=Pipeline.load(path))

    def describe(self) -> str:
        """The directory and the compiled shape, for logs and "nothing fits" messages."""
        pipeline = self.pipeline
        return (
            f"{self.path.name} (repo_id={pipeline.repo_id}, "
            f"context_len={pipeline.context_len}, "
            f"prefill_batch_size={pipeline.prefill_batch_size}, "
            f"decode_batch_size={pipeline.decode_batch_size}, chunk_len={pipeline.chunk_len})"
        )


def artifact_root() -> Path:
    return Path(os.environ.get(ROOT_ENV) or DEFAULT_ROOT).expanduser()


def list_artifacts(root: Path | None = None) -> list[Artifact]:
    """Every artifact directly under ``root``, sorted by name."""
    root = root if root is not None else artifact_root()
    if not root.is_dir():
        return []
    found = []
    for child in sorted(root.iterdir()):
        # Symlinks into a build tree are the normal case (artifacts are ~GBs).
        if (child / _MANIFEST_NAME).exists():
            found.append(Artifact.load(child))
    return found


def resolve(vllm_config: VllmConfig) -> Artifact:
    """Load the artifact serving ``vllm_config``, or ``ValueError`` explaining why none does.

    ``additional_config[ARTIFACT_DIR_KEY]`` names the build to run and is the
    intended way in: it is taken as given, with no inference from the rest of
    the config and no check beyond ``_unservable``. Without it, fall back to the
    widest-coverage artifact compiled for ``--model`` (see ``_select``).
    """
    model = vllm_config.model_config.model
    additional = vllm_config.additional_config
    explicit = additional.get(ARTIFACT_DIR_KEY) if isinstance(additional, dict) else None
    if explicit:
        artifact = Artifact.load(explicit)
        reason = _unservable(artifact)
        if reason:
            raise ValueError(f"{ARTIFACT_DIR_KEY}={explicit}: {reason}")
        logger.info("Using explicit artifact_dir for model=%s: %s", model, artifact.describe())
        return artifact

    root = artifact_root()
    available = list_artifacts(root)
    if not available:
        raise ValueError(
            f"no compiled Europa artifacts under {root} (set {ROOT_ENV} to the "
            "directory holding them, or pass --additional_config "
            f'\'{{"{ARTIFACT_DIR_KEY}": "/path/to/artifact"}}\')'
        )

    candidates = [a for a in available if a.pipeline.repo_id == model]
    if not candidates:
        raise ValueError(
            f"no artifact under {root} was compiled for model {model!r}; "
            "available: " + ", ".join(a.describe() for a in available)
        )
    # Skip, rather than fail on, builds this plugin cannot drive, so one stray
    # (say, a Metis LFM build) does not stop the model's other builds being served.
    servable = []
    for artifact in candidates:
        reason = _unservable(artifact)
        if reason:
            logger.warning("Skipping %s: %s", artifact.path.name, reason)
        else:
            servable.append(artifact)
    if not servable:
        raise ValueError(
            f"no artifact under {root} for model {model!r} can be served: "
            + "; ".join(f"{a.path.name} {_unservable(a)}" for a in candidates)
        )
    candidates = servable
    # if an explict artifact wasn't given, try to find a suitable one
    # It honors the requested context_len, batch, and chunk_len in additional_config, but otherwise
    # picks the widest-coverage artifact (longest context, then widest batch).
    selected = _select(candidates, vllm_config)
    logger.info(
        "No %s given for model=%s; falling back to the widest-coverage artifact: %s",
        ARTIFACT_DIR_KEY,
        model,
        selected.describe(),
    )
    return selected


def _unservable(artifact: Artifact) -> str | None:
    """Why this plugin cannot drive ``artifact`` whatever was asked for, or None if it can."""
    floor = artifact.pipeline.min_padded_remainder
    if floor > 1:
        # A Metis LFM build persists its conv window with copy_conv_window, which needs
        # the K-1 window rows real in every right-padded call; _prefill_chunks does not
        # plan chunks around that.
        return (
            f"needs {floor} real tokens in every padded prefill call (min_padded_remainder), "
            "but this plugin splits prompts without a floor."
        )
    return None


def _select(candidates: list[Artifact], vllm_config: VllmConfig) -> Artifact:
    model = vllm_config.model_config.model
    if not candidates:
        # resolve() screens this first, so reaching here means a new caller
        # skipped that check; say so rather than dying in min() below.
        raise ValueError(f"no artifact was compiled for model {model!r}")

    additional = vllm_config.additional_config
    if not isinstance(additional, dict):
        additional = {}
    # Narrowed by each pin below, every one of which raises if it empties the
    # set, so the min() at the end always has something to choose from.
    fitting = candidates

    requested_batch = additional.get(BATCH_KEY)
    if requested_batch is not None:
        fitting = _pinned(
            fitting,
            [a for a in fitting if a.pipeline.decode_batch_size == int(requested_batch)],
            model=model,
            key=BATCH_KEY,
            wanted=int(requested_batch),
        )

    requested_chunk_len = additional.get(CHUNK_LEN_KEY)
    if requested_chunk_len is not None:
        # 0 means "unchunked": the single full-context prefill graph.
        wanted_chunk = int(requested_chunk_len) or None
        fitting = _pinned(
            fitting,
            [a for a in fitting if a.pipeline.chunk_len == wanted_chunk],
            model=model,
            key=CHUNK_LEN_KEY,
            wanted=wanted_chunk if wanted_chunk is not None else "0 (unchunked)",
        )

    requested_context_len = additional.get(CONTEXT_LEN_KEY)
    if requested_context_len is not None:
        wanted_context = int(requested_context_len)
        fitting = _pinned(
            fitting,
            [a for a in fitting if a.pipeline.context_len >= wanted_context],
            model=model,
            key=CONTEXT_LEN_KEY,
            wanted=wanted_context,
        )

    # Widest coverage: longest context, then widest batch.
    return min(
        fitting,
        key=lambda a: (-a.pipeline.context_len, -a.pipeline.decode_batch_size, a.path.name),
    )


def _pinned(
    before: list[Artifact],
    after: list[Artifact],
    *,
    model: str,
    key: str,
    wanted: object,
) -> list[Artifact]:
    """``after``, or ``ValueError`` naming the pin that emptied it.

    ``before`` is only there to be listed in the message: what a caller needs on
    an unsatisfiable pin is the set of shapes actually on offer.
    """
    if not after:
        raise ValueError(
            f"no artifact for {model!r} satisfies {key}={wanted}; available: "
            + ", ".join(a.describe() for a in before)
        )
    return after
