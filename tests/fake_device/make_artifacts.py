"""Build synthetic Europa artifacts for the fake device (no silicon involved).

Each artifact has the same three files a real build has -- ``pipeline.json``,
``model.json``, ``host_params.npz`` -- with the shapes ``AxeleraRuntime``
declares, so it loads and runs the artifact unmodified. What's synthetic is the
content: a random tied embedding table standing in for Qwen3's, and device
graphs that exist only as an input/output spec (the fake ``axelera.runtime``
supplies the "compute").

The embedding table is the trick that makes the toy LM observable end-to-end:
rows are iid normal, so ``argmax_v (E @ RMSNorm(E[t]))`` is ``t`` itself (self
similarity ~hidden vs ~sqrt(hidden) off-diagonal). The fake device emits
``E[target]`` as the hidden state and the host's real final-norm + lm_head
sample ``target`` back out. ``_verify_tied_argmax`` checks that property with
the host's exact arithmetic instead of assuming it.

Usage:  python tests/fake_device/make_artifacts.py [--force]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from artifact_specs import ARTIFACTS

from vllm_axelera.artifact_contract import bucket_graph_name, prefill_slot_graph_name

ROOT = Path(__file__).resolve().parent / "artifacts"

# Qwen3-0.6B's real vocab (so sampled ids are valid for its tokenizer) with a
# toy hidden size: 128 keeps the table at ~39 MB, is a multiple of 64 (the
# artifact's pword axis), and head_dim/2 = 64 satisfies the RoPE packing.
REPO_ID = "Qwen/Qwen3-0.6B"
VOCAB_SIZE = 151936
HIDDEN = 128
HEAD_DIM = 128
NUM_Q_HEADS = 8
ROPE_THETA = 1_000_000.0
RMS_EPS = 1e-6
SEED = 20260813


def embedding_table() -> np.ndarray:
    rng = np.random.default_rng(SEED)
    return rng.standard_normal((VOCAB_SIZE, HIDDEN), dtype=np.float32).astype(np.float16)


def _verify_tied_argmax(embed: np.ndarray, sample: int = 64) -> None:
    """The host's own logits path must map hidden=E[t] back to t.

    Replays ``AxeleraRuntime._compute_logits_batch`` verbatim (fp32 RMSNorm with
    a ones norm weight, then an fp16 mv against the tied table) rather than
    reasoning about it, since that arithmetic is what decides the sampled token.
    """
    rng = np.random.default_rng(SEED + 1)
    tokens = [0, VOCAB_SIZE - 1, *rng.integers(0, VOCAB_SIZE, sample).tolist()]
    lm_head = torch.from_numpy(np.ascontiguousarray(embed))
    for token in tokens:
        vec = embed[token].astype(np.float32)
        normed = vec / np.sqrt(np.mean(vec**2) + RMS_EPS)
        logits = torch.mv(
            lm_head, torch.from_numpy(np.ascontiguousarray(normed, dtype=np.float16))
        )
        got = int(torch.argmax(logits))
        if got != token:
            raise SystemExit(
                f"synthetic table is not argmax-recoverable: hidden=E[{token}] sampled "
                f"{got}. Change SEED or raise HIDDEN and rebuild."
            )


def _verify_no_zero_row(embed: np.ndarray) -> None:
    """No row of the table may be the zero vector.

    The fake device reads a ZEROED ``inputs_embeds`` row as "no real token at
    this slot" -- which is how the host marks a lane's left pad and the slots
    past the end of a shorter prompt. A table row that was itself all-zero would
    make that encoding ambiguous, so it is checked here rather than assumed from
    the rows being iid normal.
    """
    zero_rows = np.flatnonzero(~embed.any(axis=1))
    if zero_rows.size:
        raise SystemExit(
            f"synthetic table has {zero_rows.size} all-zero row(s) (first: token "
            f"{int(zero_rows[0])}), which collide with the fake's encoding of a pad "
            "slot. Change SEED and rebuild."
        )


def _graph(batch: int, span: int, context_len: int) -> dict:
    """The input/output spec of a compiled prefill/decode graph.

    Shapes and dtypes are exactly what ``AxeleraRuntime`` builds (it validates
    against this spec). ``seq_pos`` is lane-packed -- lane b is row b's write
    position -- so it is ceil(batch / 64) PWORDs with no batch axis.
    """
    rope_pw = (HEAD_DIM // 2) // 64
    return {
        "inputs": [
            {
                "name": "inputs_embeds",
                "shape": [batch, span, HIDDEN // 64, 64],
                "dtype": "float32",
            },
            {
                "name": "attn_mask",
                "shape": [batch, 1, span, context_len // 64, 64],
                "dtype": "int8",
            },
            {"name": "rope_trig", "shape": [batch, span, 2 * rope_pw, 64], "dtype": "float32"},
            {"name": "seq_pos", "shape": [-(-batch // 64), 64], "dtype": "uint64"},
        ],
        "outputs": [
            {"name": "hidden", "shape": [batch, span, HIDDEN // 64, 64], "dtype": "float32"}
        ],
    }


def build(
    path: Path,
    prefill_batch_size: int,
    decode_batch_size: int,
    context_len: int,
    chunk_len: int | None,
    embed: np.ndarray,
    context_buckets: tuple[int, ...] | None = None,
    prefill_context_buckets: tuple[int, ...] | None = None,
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    # Like the framework: both ladders, always ending at context_len, and prefill on the
    # decode ladder unless the build gives it its own.
    decode_buckets = context_buckets or (context_len,)
    prefill_buckets = prefill_context_buckets or decode_buckets
    graphs: dict[str, dict] = {}
    for bucket in decode_buckets:
        graphs[bucket_graph_name("decode", bucket, context_len)] = _graph(
            decode_batch_size, 1, bucket
        )
    for bucket in prefill_buckets:
        # The prefill query width itself narrows with the bucket: a fresh row
        # ingested into a 128-wide bucket can take at most 128 positions per call
        query_span = min(chunk_len or context_len, bucket)
        prefill = _graph(prefill_batch_size, query_span, bucket)
        # A split build's per-row prefill graphs: on a real artifact each is the
        # prefill graph with its KV-cache arguments bound to its own row. The fake
        # has no pool offsets, so they are the prefill spec verbatim and the device
        # reads the row off the graph's name. A non-split build carries the bare
        # prefill graph alone.
        if prefill_batch_size != decode_batch_size:
            for row in range(decode_batch_size):
                graphs[prefill_slot_graph_name(row, bucket, context_len)] = prefill
        else:
            graphs[bucket_graph_name("prefill", bucket, context_len)] = prefill
    (path / "model.json").write_text(json.dumps({"graphs": graphs}, indent=2))
    pipeline_payload = {
        "repo_id": REPO_ID,
        "context_len": context_len,
        "prefill_batch_size": prefill_batch_size,
        "decode_batch_size": decode_batch_size,
        "batch_size": decode_batch_size,  # deprecated alias, kept for old readers
        "chunk_len": chunk_len,
        "num_cores": 1,  # the fake device has no cores to shard over
        "device_model_json": "model.json",
        "host_params": "host_params.npz",
        # Written on every build, as the framework does since it could bucket.
        "context_buckets": list(decode_buckets),
        "prefill_context_buckets": list(prefill_buckets),
        "synthetic": True,
    }
    (path / "pipeline.json").write_text(json.dumps(pipeline_payload, indent=2))
    np.savez(
        path / "host_params.npz",
        embed_weight=embed,
        # ones: RMSNorm then only rescales, so the hidden state's direction --
        # and thus the argmax -- survives to the lm_head.
        final_norm_weight=np.ones(HIDDEN, dtype=np.float32),
        rms_eps=np.float32(RMS_EPS),
        head_dim=np.int64(HEAD_DIM),
        num_q_heads=np.int64(NUM_Q_HEADS),
        rope_theta=np.float64(ROPE_THETA),
    )


def build_missing(force: bool = False) -> list[Path]:
    """Build whichever artifacts are absent; returns the paths built.

    Called by ``conftest.py`` at session start, so a fresh checkout needs no
    explicit bootstrap step before the first test run.
    """
    missing = [a for a in ARTIFACTS if force or not (ROOT / a.name / "pipeline.json").exists()]
    if not missing:
        return []

    embed = embedding_table()
    _verify_tied_argmax(embed)
    _verify_no_zero_row(embed)
    built = []
    for spec in missing:
        path = ROOT / spec.name
        if force and path.exists():
            shutil.rmtree(path)
        build(
            path,
            spec.prefill_batch_size,
            spec.decode_batch_size,
            spec.context_len,
            spec.chunk_len,
            embed,
            spec.context_buckets,
            spec.prefill_context_buckets,
        )
        print(
            f"built {path} (prefill_batch_size={spec.prefill_batch_size}, "
            f"decode_batch_size={spec.decode_batch_size}, context_len={spec.context_len}, "
            f"chunk_len={spec.chunk_len}, context_buckets={spec.context_buckets}, "
            f"prefill_context_buckets={spec.prefill_context_buckets})"
        )
        built.append(path)
    return built


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild artifacts that exist")
    args = parser.parse_args()

    if not build_missing(force=args.force):
        print(f"{len(ARTIFACTS)} artifacts already present under {ROOT}")


if __name__ == "__main__":
    main()
