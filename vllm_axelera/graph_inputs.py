"""Per-architecture construction of the named inputs a compiled prefill/decode graph takes.

The host's side of a call is the same for every architecture -- embed the tokens, run the
graph, project the hidden state to logits -- except for the extra inputs the graph declares
alongside `inputs_embeds`: position encodings, masks and, for hybrid stacks, the recurrent
state's gates. Each `GraphInputs` subclass builds that set for one `architecture` value of
pipeline.json; `for_architecture` picks it. `AxeleraRuntime._run` then checks every array
against the compiled graph's declared names and shapes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np

from vllm_axelera.host_functions import (
    make_decode_mask,
    make_mask_query_positions,
    make_nope_trig,
    make_pad_mask,
    make_partial_rope_cos_sin,
    make_prefill_mask,
    make_rope_cos_sin,
    make_rope_trig,
    make_seq_pos,
    make_sliding_mask,
    make_state_scale,
    make_token_mask,
    make_valid_len,
)

#: A graph's named inputs, keyed by the names the compiled graph declares.
GraphInputArrays = dict[str, np.ndarray]


class GraphInputs(ABC):
    """Builds one architecture's graph inputs from already-embedded tokens.

    `host_params` is the artifact's host_params.npz: each builder reads the scalars its graphs
    need (head_dim, rope_theta, and whatever its architecture exports beside them).
    """

    #: Whether the graphs carry per-row state from call to call besides the KV cache (a
    #: DeltaNet recurrence, a short-conv window). The batched decode graph advances that
    #: state on every row, so a row left out of a decode step still has it advanced, by
    #: the token-0 filler, and no later call puts it back.
    carries_state: bool = False

    def __init__(self, host_params: Mapping[str, Any], *, context_len: int):
        self.head_dim = int(host_params["head_dim"])
        # rotary_dim is only exported for a partial RoPE; absent, every channel rotates.
        files = getattr(host_params, "files", host_params)
        self.rotary_dim = (
            int(host_params["rotary_dim"]) if "rotary_dim" in files else self.head_dim
        )
        self.rope_theta = float(host_params["rope_theta"])
        # llama3-style rescaled frequencies, where the export carries them.
        self.inv_freq = (
            np.asarray(host_params["rope_inv_freq"]) if "rope_inv_freq" in files else None
        )
        self.context_len = context_len

    @abstractmethod
    def prefill(
        self, embeds: np.ndarray, real_len: int, base_pos: int, *, kv_span: int | None = None
    ) -> GraphInputArrays:
        """Inputs for one prefill chunk: `embeds` is (1, span, hidden), starting at cache
        position `base_pos`, with only its first `real_len` tokens real (the rest padding).
        `kv_span` is the context bucket the graph attends, which sizes a host-built mask
        (default `context_len`)."""

    @abstractmethod
    def decode(
        self, embeds: np.ndarray, positions: list[int], *, kv_span: int | None = None
    ) -> GraphInputArrays:
        """Inputs for one decode step: `embeds` is (rows, 1, hidden), row b at
        `positions[b]`. `kv_span` as for `prefill`."""


class Qwen3Inputs(GraphInputs):
    """Dense attention: a host-built causal mask and full-head_dim RoPE shared by q and k.

    Also Llama's: the same multicore layer, its head_dim 64 in the padded layout and its
    llama3-rescaled frequencies from the export's `rope_inv_freq` (see `make_rope_cos_sin`).
    """

    def __init__(self, host_params: Mapping[str, Any], *, context_len: int):
        super().__init__(host_params, context_len=context_len)
        if self.rotary_dim != self.head_dim:
            raise ValueError(
                f"rotary_dim={self.rotary_dim} != head_dim={self.head_dim}: these graphs take "
                "a full-rotation RoPE table"
            )

    def prefill(
        self, embeds: np.ndarray, real_len: int, base_pos: int, *, kv_span: int | None = None
    ) -> GraphInputArrays:
        span = embeds.shape[1]
        positions = np.arange(base_pos, base_pos + span).reshape(1, span)
        return {
            "inputs_embeds": np.ascontiguousarray(embeds),
            "attn_mask": make_prefill_mask(
                base_pos, span, kv_span or self.context_len, dtype=np.int8
            ),
            "rope_trig": make_rope_trig(positions, self.head_dim, self.rope_theta, self.inv_freq),
            "seq_pos": make_seq_pos(base_pos),
        }

    def decode(
        self, embeds: np.ndarray, positions: list[int], *, kv_span: int | None = None
    ) -> GraphInputArrays:
        rows = embeds.shape[0]
        return {
            "inputs_embeds": np.ascontiguousarray(embeds),
            "attn_mask": make_decode_mask(positions, kv_span or self.context_len, dtype=np.int8),
            "rope_trig": make_rope_trig(
                np.asarray(positions).reshape(rows, 1),
                self.head_dim,
                self.rope_theta,
                self.inv_freq,
            ),
            "seq_pos": make_seq_pos(positions),
        }


class Qwen3_5Inputs(GraphInputs):
    """The hybrid DeltaNet / gated-attention stack: partial RoPE per q/k, the query positions
    the flash SDPA synthesises its causal mask from, and the DeltaNet mixer's token mask and
    sequence-start gate (upstream vLLM's GDN `has_initial_state`, i.e. num_computed_tokens > 0).
    """

    carries_state = True

    def prefill(
        self, embeds: np.ndarray, real_len: int, base_pos: int, *, kv_span: int | None = None
    ) -> GraphInputArrays:
        span = embeds.shape[1]
        return self._inputs(
            embeds,
            np.arange(base_pos, base_pos + span).reshape(1, span),
            make_seq_pos(base_pos),
            token_mask=make_token_mask(real_len, span),
            state_scale=make_state_scale(base_pos),
        )

    def decode(
        self, embeds: np.ndarray, positions: list[int], *, kv_span: int | None = None
    ) -> GraphInputArrays:
        rows = embeds.shape[0]
        # A decode step never starts a sequence: every row's DeltaNet state continues,
        # including a free row parked at position 0 (its next prefill resets it).
        return self._inputs(
            embeds,
            np.asarray(positions).reshape(rows, 1),
            make_seq_pos(positions),
            token_mask=make_token_mask(1, 1),
            state_scale=make_state_scale(1),
        )

    def _inputs(
        self,
        embeds: np.ndarray,
        positions: np.ndarray,
        seq_pos: np.ndarray,
        *,
        token_mask: np.ndarray,
        state_scale: np.ndarray,
    ) -> GraphInputArrays:
        cos, sin = make_partial_rope_cos_sin(positions, self.rotary_dim, self.rope_theta)
        return {
            "inputs_embeds": np.ascontiguousarray(embeds),
            "q_rope_cos": cos,
            "q_rope_sin": sin,
            "k_rope_cos": cos,
            "k_rope_sin": sin,
            "attn_mask_positions": make_mask_query_positions(positions),
            "token_mask": token_mask,
            "state_scale": state_scale,
            "seq_pos": seq_pos,
        }


class Lfm2Inputs(GraphInputs):
    """LFM2's hybrid stack: attention layers take the dense int8 causal mask and q/k RoPE
    tables; the short-conv layers take the window's sequence-start gate (state_scale), how many
    of a call's rows are real (valid_len) and, on the batched decode graph, which are (pad_mask).
    """

    carries_state = True

    def prefill(
        self, embeds: np.ndarray, real_len: int, base_pos: int, *, kv_span: int | None = None
    ) -> GraphInputArrays:
        span = embeds.shape[1]
        live = np.zeros((1, span), dtype=bool)
        live[0, :real_len] = True
        return self._inputs(
            embeds,
            np.arange(base_pos, base_pos + span).reshape(1, span),
            make_prefill_mask(base_pos, span, kv_span or self.context_len, dtype=np.int8),
            make_seq_pos(base_pos),
            state_scale=make_state_scale(base_pos),
            n_real=real_len,
            live=live,
        )

    def decode(
        self, embeds: np.ndarray, positions: list[int], *, kv_span: int | None = None
    ) -> GraphInputArrays:
        rows = embeds.shape[0]
        # A decode step never starts a sequence: every row's conv window continues,
        # including a free row parked at position 0 (its next prefill resets it).
        return self._inputs(
            embeds,
            np.asarray(positions).reshape(rows, 1),
            make_decode_mask(positions, kv_span or self.context_len, dtype=np.int8),
            make_seq_pos(positions),
            state_scale=make_state_scale(1),
            n_real=1,
            live=np.ones((rows, 1), dtype=bool),
        )

    def _inputs(
        self,
        embeds: np.ndarray,
        positions: np.ndarray,
        attn_mask: np.ndarray,
        seq_pos: np.ndarray,
        *,
        state_scale: np.ndarray,
        n_real: int,
        live: np.ndarray,
    ) -> GraphInputArrays:
        cos, sin = make_rope_cos_sin(positions, self.head_dim, self.rope_theta, self.inv_freq)
        return {
            "inputs_embeds": np.ascontiguousarray(embeds),
            "attn_mask": attn_mask,
            "q_rope_cos": cos,
            "q_rope_sin": sin,
            "k_rope_cos": cos,
            "k_rope_sin": sin,
            "seq_pos": seq_pos,
            "state_scale": state_scale,
            "valid_len": make_valid_len(n_real),
            # Declared by the batched decode graph only; a one-row prefill graph has no pad.
            "pad_mask": make_pad_mask(live),
        }


class Lfm3Inputs(Lfm2Inputs):
    """LFM3: LFM2's conv inputs plus sliding-window attention layers. Full-attention layers rotate
    only the leading `partial_rotary_factor` of each head (the zero-tail form, the rest at
    frequency 0); sliding layers use their own `swa_rope_theta` and a windowed mask
    (`swa_attn_mask`). Mirrors `Lfm3OptimizedImplementation`."""

    def __init__(self, host_params, *, context_len: int):
        super().__init__(host_params, context_len=context_len)
        half = self.head_dim // 2
        angles = int(float(host_params["partial_rotary_factor"]) * self.head_dim) // 2
        steps = np.arange(0, 2 * angles, 2, dtype=np.float64) / self.head_dim
        self.inv_freq = np.concatenate([self.rope_theta**-steps, np.zeros(half - angles)])
        self.swa_rope_theta = float(host_params["swa_rope_theta"])
        self.sliding_window = int(host_params["sliding_window"])

    def _inputs(self, embeds, positions, attn_mask, seq_pos, *, state_scale, n_real, live):
        inputs = super()._inputs(
            embeds,
            positions,
            attn_mask,
            seq_pos,
            state_scale=state_scale,
            n_real=n_real,
            live=live,
        )
        cos, sin = make_rope_cos_sin(positions, self.head_dim, self.swa_rope_theta)
        for side in ("q", "k"):
            inputs[f"swa_{side}_rope_cos"] = cos
            inputs[f"swa_{side}_rope_sin"] = sin
        # LFM3's band holds `sliding_window` keys, the query's own included (keys > slot - window).
        inputs["swa_attn_mask"] = make_sliding_mask(attn_mask, positions, self.sliding_window - 1)
        return inputs


class DomynInputs(Qwen3Inputs):
    """Domyn-Small (Nemotron): Qwen3's dense inputs, with a partial RoPE. The export's
    `rope_inv_freq` covers the rotary width only; the head's remaining lanes rotate at frequency
    0 (cos 1, sin 0), and the weights' q/k channel permutation lines them up. Mirrors
    `DomynMetisImplementation._trig`."""

    def __init__(self, host_params, *, context_len: int):
        super().__init__(host_params, context_len=context_len)
        tail = self.head_dim // 2 - self.inv_freq.size
        self.inv_freq = np.concatenate([self.inv_freq, np.zeros(tail)])


class DomynEdgeInputs(Qwen3Inputs):
    """Domyn-Edge: Qwen3's dense multicore inputs for its sliding-window layers (64-wide RoPE)
    plus a windowed mask for them (swa_mask), and an identity RoPE table for its full-attention
    layers, which do not rotate (nope_trig)."""

    def __init__(self, host_params: Mapping[str, Any], *, context_len: int):
        super().__init__(host_params, context_len=context_len)
        self.sliding_window = int(host_params["sliding_window"])
        self.full_head_dim = int(host_params["full_head_dim"])

    def prefill(
        self, embeds: np.ndarray, real_len: int, base_pos: int, *, kv_span: int | None = None
    ) -> GraphInputArrays:
        inputs = super().prefill(embeds, real_len, base_pos, kv_span=kv_span)
        span = embeds.shape[1]
        return self._domyn(inputs, np.arange(base_pos, base_pos + span).reshape(1, span))

    def decode(
        self, embeds: np.ndarray, positions: list[int], *, kv_span: int | None = None
    ) -> GraphInputArrays:
        inputs = super().decode(embeds, positions, kv_span=kv_span)
        return self._domyn(inputs, np.asarray(positions).reshape(embeds.shape[0], 1))

    def _domyn(self, inputs: GraphInputArrays, query_slots: np.ndarray) -> GraphInputArrays:
        rows, n = query_slots.shape
        inputs["swa_mask"] = make_sliding_mask(
            inputs["attn_mask"], query_slots, self.sliding_window
        )
        inputs["nope_trig"] = make_nope_trig(rows, n, self.full_head_dim)
        return inputs


#: pipeline.json's `architecture` -> the builder for its graphs' inputs.
_BY_ARCHITECTURE: dict[str, type[GraphInputs]] = {
    "qwen3": Qwen3Inputs,
    "qwen3.5": Qwen3_5Inputs,
    "llama": Qwen3Inputs,
    "lfm2": Lfm2Inputs,
    "lfm3": Lfm3Inputs,
    "domyn_edge": DomynEdgeInputs,
    "domyn": DomynInputs,
}

#: Artifacts built before pipeline.json carried `architecture` are all dense Qwen3-style.
_DEFAULT_ARCHITECTURE = "qwen3"


def for_architecture(
    architecture: str | None, host_params: Mapping[str, Any], *, context_len: int
) -> GraphInputs:
    """The input builder for an artifact whose pipeline.json declares `architecture`."""
    return _builder_class(architecture)(host_params, context_len=context_len)


def carries_state(architecture: str | None) -> bool:
    """Whether `architecture`'s graphs carry per-row state besides the KV cache
    (see `GraphInputs.carries_state`)."""
    return _builder_class(architecture).carries_state


def _builder_class(architecture: str | None) -> type[GraphInputs]:
    name = architecture or _DEFAULT_ARCHITECTURE
    try:
        return _BY_ARCHITECTURE[name]
    except KeyError:
        raise ValueError(
            f"pipeline.json architecture {name!r} has no host input builder; known: "
            f"{sorted(_BY_ARCHITECTURE)}"
        ) from None
