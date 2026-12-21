"""The synthetic artifacts the fake device suite runs against.

Split out from ``make_artifacts.py`` (which also pulls in numpy/torch to
actually build the artifacts) so that tests needing only these specs -- e.g.
to parametrize `runtime` fixtures by ``.name``, or to assert against a real
build parameter like ``.context_buckets`` instead of restating it -- don't
have to import the builder.
"""

from __future__ import annotations

from typing import NamedTuple


class _ArtifactSpec(NamedTuple):
    """One synthetic artifact to build.

    ``prefill_batch_size`` is always 1 as we don't support non-contiguous
    writes to the KV cache in prefill. ``decode_batch_size`` == 1 (p1-d1)
    makes a non-split artifact; > 1 (p1-d4) makes a split artifact with a
    ``prefill_slot{row}`` graph per KV-cache row in model.json (see
    ``prefill_slot_graph``) in place of ``prefill``; a non-split one carries
    ``prefill`` alone. ``context_buckets`` (None means the single
    full-``context_len`` bucket) adds one decode graph per narrower attended
    kv_span, and the matching prefill graph(s) unless
    ``prefill_context_buckets`` gives prefill its own ladder (as a framework
    build with ``bucket_prefill=False`` does, with just ``(context_len,)``).
    The last bucket of each ladder must equal context_len, as
    ``Pipeline``/``AxeleraRuntime`` require.
    """

    name: str
    prefill_batch_size: int
    decode_batch_size: int
    context_len: int
    chunk_len: int | None
    context_buckets: tuple[int, ...] | None = None
    prefill_context_buckets: tuple[int, ...] | None = None


# Named so tests can import the spec itself (e.g. BUCKETS.context_buckets)
# instead of duplicating a bare artifact-name string that could drift from
# the spec that actually builds it.
D1 = _ArtifactSpec(
    name="qwen3-0.6b-p1-d1-ctx4096-chunk512",
    prefill_batch_size=1,
    decode_batch_size=1,
    context_len=4096,
    chunk_len=512,
)
D4 = _ArtifactSpec(
    name="qwen3-0.6b-p1-d4-ctx4096-chunk512",
    prefill_batch_size=1,
    decode_batch_size=4,
    context_len=4096,
    chunk_len=512,
)
NOCHUNK = _ArtifactSpec(
    name="qwen3-0.6b-p1-d1-ctx4096-nochunk",
    prefill_batch_size=1,
    decode_batch_size=1,
    context_len=4096,
    chunk_len=None,
)
BUCKETS = _ArtifactSpec(
    name="qwen3-0.6b-p1-d4-ctx4096-chunk512-buckets",
    prefill_batch_size=1,
    decode_batch_size=4,
    context_len=4096,
    chunk_len=512,
    context_buckets=(128, 256, 512, 1024, 2048, 4096),
)
# Decode bucketed, prefill at the full context only (framework `bucket_prefill=False`).
DECODE_BUCKETS = _ArtifactSpec(
    name="qwen3-0.6b-p1-d4-ctx4096-chunk512-decode-buckets",
    prefill_batch_size=1,
    decode_batch_size=4,
    context_len=4096,
    chunk_len=512,
    context_buckets=(128, 256, 512, 1024, 2048, 4096),
    prefill_context_buckets=(4096,),
)

ARTIFACTS = [D1, D4, NOCHUNK, BUCKETS, DECODE_BUCKETS]
