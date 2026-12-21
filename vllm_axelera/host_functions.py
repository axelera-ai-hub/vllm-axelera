# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helper functions that run on the host

They encode the inputs into layouts that the compiled artifact expects,
for example making all shapes pword-aligned.

It also generates inputs needed by the compiled artifact such as
the causal mask and RoPE trig tables, and turns a device graph's hidden-state
output back into token ids/logits (embedding lookup, final RMSNorm + lm_head).

Pure math: these touch no device or runtime state, only numpy arrays and
model weights passed in by the caller. ``AxeleraRuntime`` calls them to build
the named inputs for each prefill/decode invocation and to turn their output
into logits.

There is no more shared-position lockstep batch and no left-padding: each KV
cache row (decode lane, or the prefill graph's host-bound row) carries its own
write position, so a sequence's RoPE positions and causal mask are always its
own real, unpadded progress (see ``vllm_axelera.runtime``).

TODO: These host functions should be factored out to a reusable library
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

# Additive mask sentinel: -30000 (not float32-min) so masked positions underflow
# exp to 0 while staying float18-representable (float32-min NaNs the device exp).
_MASK_NEG = np.float32(-30000.0)


def make_seq_pos(positions: npt.ArrayLike) -> npt.NDArray[np.uint64]:
    """KV-cache write index, lane-packed: ``(ceil(rows / 64), 64)`` uint64.

    A scalar (a one-row prefill call) fills every lane -- the broadcast form.
    A ``(rows,)`` sequence puts row b's write position in lane b, which is how
    the decode graph's ``update_cache`` reads it; lanes past the batch are zero
    and never read.
    """
    positions = np.atleast_1d(np.asarray(positions, dtype=np.uint64)).reshape(-1)
    if positions.size == 1:
        return np.full((1, 64), positions[0], dtype=np.uint64)
    out = np.zeros((-(-positions.size // 64), 64), dtype=np.uint64)
    out.flat[: positions.size] = positions
    return out


def _rope_angles(positions: npt.ArrayLike, rotary_dim: int, rope_theta: float) -> np.ndarray:
    """Rotation angles of a rotary_dim-wide RoPE: (batch, n_positions, rotary_dim/2).

    positions is a scalar, a 1-D sequence, or a (batch, n_positions) array giving each row its
    OWN positions; the unbatched forms get batch 1. The frequencies are over the rotary width
    (as vLLM's `get_rope` and HF's partial_rotary_factor), so a partial RoPE's are not a prefix
    of the full head_dim's.
    """
    pos = np.asarray(positions, dtype=np.float64)
    pos = pos.reshape(1, -1) if pos.ndim < 2 else pos
    if pos.ndim != 2:
        raise ValueError(f"positions must be scalar, 1-D or 2-D (batch, n); got {pos.shape}")
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim))
    return pos[:, :, None] * inv_freq[None, None, :]


def make_rope_cos_sin(
    positions: npt.ArrayLike,
    head_dim: int,
    rope_theta: float,
    inv_freq: npt.ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """RoPE cos/sin for one or more positions, x64-packed.

    positions is a single absolute position (decode), a sequence of them (prefill), or a
    (batch, n_positions) array giving each row its OWN positions. The result is (batch,
    n_positions, rope_pw, 64), with batch 1 for the unbatched forms. Half-rotation RoPE
    uses the head_dim/2 unique frequencies (applied to both halves).

    The head_dim/2 frequencies fill the low lanes of rope_pw = ceil(head_dim/2 / 64) pwords,
    pad lanes 0: the framework's padded "design-P" head layout (`_design_p_dims`), which is
    the plain packing when head_dim/2 is a multiple of 64. `inv_freq` is the export's
    `rope_inv_freq` where it has one (llama3 rescaling is baked into it); otherwise the plain
    `rope_theta` schedule.
    """
    half = head_dim // 2
    if inv_freq is None:
        angles = _rope_angles(positions, head_dim, rope_theta)
    else:
        inv_freq = np.asarray(inv_freq, dtype=np.float64).reshape(-1)
        if inv_freq.size != half:
            raise ValueError(f"rope_inv_freq has {inv_freq.size} frequencies, expected {half}")
        pos = np.asarray(positions, dtype=np.float64)
        pos = pos.reshape(1, -1) if pos.ndim < 2 else pos
        angles = pos[:, :, None] * inv_freq[None, None, :]
    batch, n, _ = angles.shape
    rope_pw = -(-half // 64)
    cos = np.zeros((batch, n, rope_pw * 64), dtype=np.float32)
    sin = np.zeros((batch, n, rope_pw * 64), dtype=np.float32)
    cos[:, :, :half] = np.cos(angles)
    sin[:, :, :half] = np.sin(angles)
    return cos.reshape(batch, n, rope_pw, 64), sin.reshape(batch, n, rope_pw, 64)


def make_rope_trig(
    positions: npt.ArrayLike,
    head_dim: int,
    rope_theta: float,
    inv_freq: npt.ArrayLike | None = None,
) -> np.ndarray:
    """The combined RoPE input the multicore layers take: sin||cos on the pword
    axis, (batch, n_positions, 2*rope_pw, 64). q and k share it.

    Mirrors ``models/multicore_layer.py::_trig``: the batch axis comes from
    ``positions``, so each row carries its own positions.
    """
    cos, sin = make_rope_cos_sin(positions, head_dim, rope_theta, inv_freq)
    return np.ascontiguousarray(np.concatenate([sin, cos], axis=2))


def _mask_rows(allowed: np.ndarray, dtype: npt.DTypeLike) -> np.ndarray:
    masked = -127 if np.dtype(dtype) == np.dtype(np.int8) else _MASK_NEG
    return np.where(allowed, 0, masked).astype(dtype)


def make_prefill_mask(
    base_pos: int,
    query_len: int,
    context_len: int,
    dtype: npt.DTypeLike = np.int8,
) -> np.ndarray:
    """Additive causal mask for one prefill chunk into a single host-bound row.

    No left pad: the row is a fresh (or resumed) sequence, so query at cache
    slot ``base_pos + j`` attends keys ``0 <= k <= base_pos + j``. Result is
    ``(1, 1, query_len, context_len/64, 64)`` -- batch is always 1, since a
    prefill graph runs one row at a time (the row itself is chosen by which
    per-row prefill graph the caller runs, not by a batch axis).
    """
    if context_len % 64 != 0:
        raise ValueError(f"context_len must be a multiple of 64, got {context_len}")
    slots = np.arange(base_pos, base_pos + query_len)
    if slots.size and int(slots.max()) >= context_len:
        raise ValueError(
            f"query slots must be < context_len {context_len}, got max {int(slots.max())}"
        )
    keys = np.arange(context_len)
    allowed = keys[None, :] <= slots[:, None]
    rows = _mask_rows(allowed, dtype)
    return np.ascontiguousarray(rows.reshape(1, 1, query_len, context_len // 64, 64))


def make_decode_mask(
    positions: npt.ArrayLike,
    context_len: int,
    dtype: npt.DTypeLike = np.int8,
) -> np.ndarray:
    """Additive causal mask for one decode step over ``rows`` lanes.

    Each row advances a different sequence at its own current position: row
    b's single query attends keys ``0 <= k <= positions[b]``. A "dead" (free)
    row is passed position 0 by the caller, which masks every key past 0 --
    harmless, since the caller discards a dead row's output. Result is
    ``(rows, 1, 1, context_len/64, 64)``.
    """
    if context_len % 64 != 0:
        raise ValueError(f"context_len must be a multiple of 64, got {context_len}")
    positions = np.atleast_1d(np.asarray(positions)).reshape(-1)
    if positions.size and int(positions.max()) >= context_len:
        raise ValueError(
            f"positions must be < context_len {context_len}, got max {int(positions.max())}"
        )
    keys = np.arange(context_len)
    allowed = keys[None, :] <= positions[:, None]
    rows = _mask_rows(allowed, dtype)
    return np.ascontiguousarray(rows.reshape(positions.size, 1, 1, context_len // 64, 64))


def embed_tokens(
    embed_weight: np.ndarray, token_ids: npt.ArrayLike, live: np.ndarray | None = None
) -> np.ndarray:
    """Embedding rows for token ids, x64-packed to (..., hidden/64, 64).

    `live` (same shape as `token_ids`) marks the slots holding a real token;
    the rest are left as a zero vector rather than looked up. Used only for a
    prefill chunk's right-padded tail -- decode always passes `live=None`,
    embedding every id (including a dead row's placeholder token 0)
    normally, since a dead row's own future reads are what discard its
    output, not a zeroed embedding.
    """
    hidden_size = embed_weight.shape[1]
    ids = np.asarray(token_ids)
    if live is None:
        rows = embed_weight[ids].astype(np.float32)
    else:
        rows = np.zeros((*ids.shape, hidden_size), dtype=np.float32)
        rows[live] = embed_weight[ids[live]].astype(np.float32)
    return np.ascontiguousarray(rows.reshape(*ids.shape, hidden_size // 64, 64))


def compute_logits(
    device_hidden: np.ndarray,
    position: int,
    final_norm_weight: np.ndarray,
    rms_eps: float,
    lm_head_w: torch.Tensor,
    final_norm_bias: np.ndarray | None = None,
) -> np.ndarray:
    """Final RMSNorm + (tied) lm_head for every row, reading each one's hidden
    state at `position`; returns [rows, vocab]. With `final_norm_bias` the norm is
    Domyn-Small's LayerNorm1P instead (mean removed, bias added; the export folds the
    unit offset into `final_norm_weight`).

    `lm_head_w` is `[vocab, hidden]` fp16 (a torch gemm is materially faster
    than the numpy equivalent at this size). The device-compiled lm_head
    (`AxeleraRuntime.has_device_lm_head`) is a separate path -- it needs a
    device call, so it stays a runtime method rather than living here.
    """
    h = np.asarray(device_hidden, dtype=np.float32)
    b, seq, hidden_pw, lane = h.shape
    flat = h.reshape(b, seq, hidden_pw * lane)
    vecs = flat[:, position]  # [rows, hidden]
    if final_norm_bias is None:
        normed = (
            vecs / np.sqrt(np.mean(vecs**2, axis=1, keepdims=True) + rms_eps) * final_norm_weight
        )
    else:
        centered = vecs - vecs.mean(axis=1, keepdims=True)
        inv_std = 1.0 / np.sqrt((centered**2).mean(axis=1, keepdims=True) + rms_eps)
        normed = centered * inv_std * final_norm_weight + final_norm_bias
    normed_t = torch.from_numpy(np.ascontiguousarray(normed, dtype=np.float16))
    return torch.mm(normed_t, lm_head_w.t()).numpy().astype(np.float32)


# --- Qwen3.5 (qwen3.5-europa-multicore) --------------------------------------------------
# The hybrid DeltaNet / gated-attention stack takes a different input set from Qwen3's: partial
# RoPE tables per q/k, the absolute query positions in place of a dense mask (the flash SDPA
# synthesises the mask on device), and two gates for the DeltaNet mixer's carried state. Each
# builder mirrors the framework's (model_axscript/llm/host_inputs.py and the implementation's
# `_rope_tables`); the shapes are what the compiled graphs declare.

#: The only partial-RoPE width the kernel takes: its swizzle rotates exactly one pword.
_PARTIAL_ROTARY_DIM = 64


def make_partial_rope_cos_sin(
    positions: npt.ArrayLike, rotary_dim: int, rope_theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Partial-RoPE cos/sin for a (rows, n) position array: (rows, n, 1, 64) each.

    Only the first rotary_dim channels of a head rotate, channel i paired with
    i + rotary_dim/2, so the rotary_dim/2 angles fill lanes [0, half) and are repeated in
    [half, rotary_dim) (HF's cat(freqs, freqs)). Unlike `make_rope_cos_sin`, whose kernel
    applies each frequency to both halves itself, the repeat is in the table.
    """
    if rotary_dim != _PARTIAL_ROTARY_DIM:
        raise ValueError(
            f"rotary_dim={rotary_dim}: the partial-RoPE kernel rotates exactly one pword "
            f"(rotary_dim={_PARTIAL_ROTARY_DIM})"
        )
    angles = _rope_angles(positions, rotary_dim, rope_theta)  # (rows, n, rotary_dim/2)
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)
    return (
        np.concatenate([cos, cos], axis=-1)[:, :, None, :],
        np.concatenate([sin, sin], axis=-1)[:, :, None, :],
    )


def make_mask_query_positions(positions: npt.ArrayLike) -> np.ndarray:
    """Absolute query positions in split form for a (rows, n) array: (rows, n, 2, 64).

    Column 0 = -64 * (pos // 64), column 1 = pos % 64, each broadcast across the lanes: the
    flash SDPA regenerates the causal mask from these, and the split keeps its float18
    comparison exact. Row b carries its own positions, so rows need not be in lockstep.
    """
    pos = np.asarray(positions, dtype=np.int64)
    pos = pos.reshape(1, -1) if pos.ndim < 2 else pos
    out = np.zeros((*pos.shape, 2, 64), dtype=np.float32)
    out[..., 0, :] = (-64 * (pos // 64)).astype(np.float32)[..., None]
    out[..., 1, :] = (pos % 64).astype(np.float32)[..., None]
    return out


def make_token_mask(valid_len: int, width: int) -> np.ndarray:
    """1.0 for a call's first `valid_len` token slots, 0.0 for its padding: (1, ceil(width/64),
    64). The DeltaNet mixer multiplies its gates by it, so a padded final prefill chunk leaves
    the recurrent state and the conv window as its real tokens would."""
    blocks = max(1, -(-width // 64))
    mask = np.zeros(blocks * 64, dtype=np.float32)
    mask[: min(valid_len, blocks * 64)] = 1.0
    return mask.reshape(1, blocks, 64)


def make_state_scale(base_pos: int) -> np.ndarray:
    """The sequence-start gate on the DeltaNet's carried state: 0.0 when the call's first query
    is at position 0 (a prefill starting the row's sequence, zeroing that row's state inside the
    graph), else 1.0. (1, 1, 1, 64)."""
    return np.full((1, 1, 1, 64), 0.0 if base_pos == 0 else 1.0, dtype=np.float32)


# --- LFM2 (lfm2-metis-opt) ---------------------------------------------------------------
# The short-conv mixer carries a K-1 window across calls (reset by `make_state_scale`), and
# nothing masks a pad slot out of it, so a right-padded chunk says how many of its rows are
# real (valid_len) and a batched call zeroes pad rows (pad_mask). Mirrors the framework's
# model_axscript/llm/host_inputs.py.


def make_valid_len(n_real: int) -> np.ndarray:
    """How many of a call's query rows are real tokens: one uint64 pword, (1, 64). A
    right-padded prefill chunk persists its conv window from its last real rows."""
    return np.full((1, 64), n_real, dtype=np.uint64)


def make_pad_mask(live: np.ndarray) -> np.ndarray:
    """1.0 for a real token's slot, 0.0 for a pad slot, per row: (rows, n_slots, 1, 64).
    ``live`` is (rows, n_slots) bool."""
    live = np.asarray(live, dtype=bool)
    return np.repeat(live.astype(np.float32)[:, :, None, None], 64, axis=3)


# --- Domyn-Edge (domyn-edge-multicore) ---------------------------------------------------
# Interleaved sliding-window and full-attention layers: the sliding layers rotate a 64-wide
# head (rope_trig) and see a windowed mask (swa_mask); the full layers take no RoPE, which the
# kernel is handed as an identity table (nope_trig). Mirrors models/domyn_edge/multicore_impl.py.


def make_sliding_mask(causal: np.ndarray, query_slots: np.ndarray, window: int) -> np.ndarray:
    """``causal`` (rows, 1, n, ctx/64, 64) with every key more than ``window`` slots behind its
    query also masked. ``query_slots`` is (rows, n): each row's own query slots."""
    slots = np.asarray(query_slots).reshape(causal.shape[0], -1)
    keys = np.arange(causal.shape[-2] * 64)
    far = slots[:, :, None] - keys[None, None, :] > window  # (rows, n, ctx)
    return np.where(far.reshape(causal.shape), np.int8(-127), causal).astype(causal.dtype)


def make_nope_trig(rows: int, n: int, head_dim: int) -> np.ndarray:
    """The identity RoPE table (sin 0 || cos 1) for a head_dim-wide layer that does not rotate:
    (rows, n, head_dim/64, 64), laid out as `make_rope_trig`."""
    half = np.zeros((rows, n, head_dim // 128, 64), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate([half, half + 1], axis=2))
