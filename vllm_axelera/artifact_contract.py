"""Graph names a compiled artifact's ``model.json`` uses for its prefill/decode graphs.

Mirrors ``model_axscript.shared.artifact_contract``. Kept free of any runtime import so
the fake device and the synthetic artifact builder can share it with `AxeleraRuntime`
instead of each restating the convention.
"""

from __future__ import annotations


def bucket_graph_name(phase: str, kv_span: int, context_len: int) -> str:
    """The graph name for `phase` ("prefill"/"decode") attending `kv_span` positions.

    The widest bucket (`kv_span == context_len`) keeps the bare `phase` name, so a
    single-bucket artifact -- and every reader of it that predates buckets -- needs no
    change. A narrower bucket is named `{phase}_ctx{kv_span}`.
    """
    return phase if kv_span == context_len else f"{phase}_ctx{kv_span}"


def prefill_slot_graph_name(row: int, kv_span: int, context_len: int) -> str:
    """A split build's prefill graph for KV-cache row `row`, attending `kv_span` positions:
    the bucket's prefill graph name with a `_slot{row}` suffix."""
    return f"{bucket_graph_name('prefill', kv_span, context_len)}_slot{row}"
