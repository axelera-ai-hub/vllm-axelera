# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``HostSampler`` for vLLM >= 0.34, on vLLM's ``CPUSampler``.

0.34 removed the V1 ``Sampler`` that ``_sampling_v1`` wraps; ``CPUSampler``
(model runner V2's sampler for the CPU backend, pure torch) replaced it. It
supports only its built-in processors: logit bias, allowed tokens, min_tokens,
penalties and bad words, so ``--logits-processors`` is refused at start-up.
Import ``HostSampler`` from ``vllm_axelera.sampling``, which picks between the two.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.v1.worker.cpu.logits_processors import (
    MAX_NUM_ALLOWED_TOKEN_IDS,
    MAX_NUM_LOGIT_BIAS_TOKENS,
    MAX_NUM_STOP_TOKEN_IDS,
)
from vllm.v1.worker.cpu.sampler import CPUSampler
from vllm.v1.worker.cpu.states import CPURequestState

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.model import LogprobsMode
    from vllm.sampling_params import SamplingParams
    from vllm.v1.outputs import LogprobsLists


def over_capacity(params: SamplingParams) -> list[str]:
    """The fields over ``CPUSampler``'s fixed per-request capacities.

    It raises on these when the request is added, which here is in the middle
    of an engine step, so they are refused at admission instead.
    """
    over = []
    if params.allowed_token_ids and len(params.allowed_token_ids) > MAX_NUM_ALLOWED_TOKEN_IDS:
        over.append(
            f"{len(params.allowed_token_ids)} allowed_token_ids (max {MAX_NUM_ALLOWED_TOKEN_IDS})"
        )
    if params.logit_bias and len(params.logit_bias) > MAX_NUM_LOGIT_BIAS_TOKENS:
        over.append(
            f"{len(params.logit_bias)} logit_bias tokens (max {MAX_NUM_LOGIT_BIAS_TOKENS})"
        )
    # Stop tokens are only stored to hold them back for min_tokens.
    if params.min_tokens > 0 and len(params.all_stop_token_ids) > MAX_NUM_STOP_TOKEN_IDS:
        over.append(
            f"{len(params.all_stop_token_ids)} stop tokens with min_tokens "
            f"(max {MAX_NUM_STOP_TOKEN_IDS})"
        )
    return over


def warm_up_top_k_top_p(num_rows: int, vocab_size: int) -> None:
    """Compile vLLM's Triton top-k/top-p kernels before the first request.

    With Triton installed (vLLM's CPU wheel ships its CPU backend), top-k/top-p
    runs as a Triton kernel, ~5x faster per step than the torch fallback. It
    is JIT-compiled per variant (top-k and top-p, top-p only, top-k only) and
    separately for a batch of one, ~2 s each, and ``--enforce-eager`` turns
    off vLLM's own JIT warm-up. Unwarmed, those seconds land in the first
    sampled requests' latency. Compiled kernels are cached on disk
    (``~/.triton/cache``), so after the first start this takes milliseconds.
    """
    from vllm.v1.sample.ops import topk_topp_sampler

    if not topk_topp_sampler.HAS_TRITON:
        return
    for n in sorted({1, num_rows}):
        top_k = torch.full((n,), 2, dtype=torch.int32)
        top_p = torch.full((n,), 0.9)
        for k, p in ((top_k, top_p), (None, top_p), (top_k, None)):
            topk_topp_sampler.apply_top_k_top_p(
                torch.randn(n, vocab_size), k, p, has_topp_only_rows=k is None
            )


class HostSampler:
    """Adapts vLLM's CPUSampler to RowExecutor's form of continuous batching.

    CPUSampler keeps its per-request state in slots of a ``CPURequestState``;
    here a request's slot is always its KV-cache row. Each step samples only
    the rows that produced logits, and records each sampled token in its row's
    history, which penalties and bad words read.
    """

    def __init__(
        self,
        num_rows: int,
        vocab_size: int,
        context_len: int,
        logprobs_mode: LogprobsMode = "raw_logprobs",
        vllm_config: VllmConfig | None = None,
    ) -> None:
        """
        Args:
          num_rows: KV-cache rows in the artifact, i.e. the compiled
            ``decode_batch_size``.
          vocab_size: width of one row of logits, i.e. the lm_head's output.
          context_len: the artifact's context length, which bounds each row's
            token history.
          logprobs_mode: ``ModelConfig.logprobs_mode``; whether returned
            logprobs are taken before or after penalties/temperature/top-k/p.
          vllm_config: the engine's config. CPUSampler reads only its
            reasoning config (for thinking budgets, which are refused at
            admission), so without an engine a stand-in with none will do.
            (A default ``VllmConfig()`` won't: building one runs the platform's
            config checks, which need a model.)
        """
        if vllm_config is None:
            vllm_config = SimpleNamespace(reasoning_config=None)  # type: ignore[assignment]
        cpu = torch.device("cpu")
        self.req_states = CPURequestState(
            max_num_reqs=num_rows,
            # +1: the token sampled after a full context is recorded too.
            max_model_len=context_len + 1,
            max_num_batched_tokens=num_rows,
            vocab_size=vocab_size,
            device=cpu,
        )
        self.sampler = CPUSampler(
            vllm_config,
            max_num_reqs=num_rows,
            vocab_size=vocab_size,
            device=cpu,
            req_states=self.req_states,
            logprobs_mode=logprobs_mode,
        )

    @classmethod
    def from_vllm_config(
        cls, vllm_config: VllmConfig, num_rows: int, vocab_size: int, context_len: int
    ) -> HostSampler:
        model_config = vllm_config.model_config
        if model_config.logits_processors:
            raise ValueError(
                "--logits-processors is not supported on Axelera with vLLM >= 0.34: "
                "its CPU sampler runs only the built-in logits processors"
            )
        sampler = cls(
            num_rows,
            vocab_size,
            context_len,
            logprobs_mode=model_config.logprobs_mode,
            vllm_config=vllm_config,
        )
        warm_up_top_k_top_p(num_rows, vocab_size)
        return sampler

    def add(self, row: int, params: SamplingParams, prompt_token_ids: list[int]) -> None:
        states = self.req_states
        # add_request takes the slot at the end of free_indices: make it this row.
        states.free_indices.remove(row)
        states.free_indices.append(row)
        states.add_request(
            req_id=str(row),
            prompt_len=len(prompt_token_ids),
            all_token_ids=prompt_token_ids,
            num_computed_tokens=len(prompt_token_ids),
            max_tokens=params.max_tokens or 0,
        )
        self.sampler.add_request(row, params)

    def remove(self, row: int) -> None:
        self.req_states.remove_request(str(row))

    def sample(
        self, logits_by_row: dict[int, np.ndarray]
    ) -> tuple[list[int], LogprobsLists | None]:
        """One token per row in ``logits_by_row``, in its order, plus their logprobs."""
        rows = list(logits_by_row)
        if not rows:
            return [], None
        states = self.req_states
        idx = torch.tensor(rows, dtype=torch.int64)
        total_len = states.total_len[idx]
        # Each row's logits are for its last token, at position total_len - 1.
        # The position also keys the row's random draw (seed, position).
        pos = (total_len - 1).to(torch.int64)
        logits = torch.from_numpy(
            np.stack(
                [np.asarray(logits_by_row[row], dtype=np.float32).reshape(-1) for row in rows]
            )
        )
        out = self.sampler(logits, self._batch(idx, pos, total_len))

        tokens = out.sampled_token_ids[:, 0].tolist()
        for row, token in zip(rows, tokens):
            states.all_token_ids[row, states.total_len[row]] = token
            states.total_len[row] += 1
        logprobs = out.logprobs_tensors.tolists() if out.logprobs_tensors is not None else None
        return tokens, logprobs

    def _batch(
        self, idx: torch.Tensor, pos: torch.Tensor, total_len: torch.Tensor
    ) -> SimpleNamespace:
        """The fields of vLLM's ``InputBatch`` that ``CPUSampler`` reads, for
        one logit per row. The rest describe the model's forward pass, which
        happens on the device, not here."""
        n = len(idx)
        cu_num_logits = torch.arange(n + 1, dtype=torch.int32)
        return SimpleNamespace(
            num_reqs=n,
            idx_mapping=idx,
            idx_mapping_np=idx.numpy(),
            expanded_idx_mapping=idx,
            expanded_local_pos=torch.zeros(n, dtype=torch.int32),
            positions=pos,
            input_ids=self.req_states.all_token_ids[idx, pos].to(torch.int64),
            logits_indices=torch.arange(n),
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits.numpy(),
            seq_lens=total_len,
            seq_lens_cpu_upper_bound=total_len,
        )
