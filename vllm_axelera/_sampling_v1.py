# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``HostSampler`` for vLLM < 0.34, on vLLM's V1 ``Sampler``.

0.34 removed this sampler; ``_sampling_cpu`` is its replacement there. Import
``HostSampler`` from ``vllm_axelera.sampling``, which picks between the two.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.sampling_params import SamplingType
from vllm.v1.outputs import LogprobsLists
from vllm.v1.sample.logits_processor import BatchUpdate, LogitsProcessors, build_logitsprocs
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.sampler import Sampler

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.model import LogprobsMode
    from vllm.sampling_params import SamplingParams
    from vllm.v1.sample.logits_processor.interface import AddedRequest


def over_capacity(params: SamplingParams) -> list[str]:
    """The V1 sampler has no fixed per-request capacities."""
    return []


@dataclass
class _RowState:
    params: SamplingParams
    prompt_token_ids: list[int]
    # Appended to in place: the logits processors hold this same list.
    output_token_ids: list[int] = field(default_factory=list)
    generator: torch.Generator | None = None


class HostSampler:
    """Adapts vLLM's Sampler to RowExecutor's form of continuous batching

    Each decode batch index is a row in the KV cache,
    and every step samples all rows.  a free row gets zero logits and greedy defaults, and its token is
    dropped.

    We can't use vLLM's ``InputBatch`` because it compacts its rows
    as requests finish and reports every move to the logits processors; with fixed rows nothing ever moves, so the only batch updates are adds and removes.
    """

    def __init__(
        self,
        num_rows: int,
        vocab_size: int,
        context_len: int,
        logitsprocs: LogitsProcessors | None = None,
        logprobs_mode: LogprobsMode = "raw_logprobs",
    ) -> None:
        """
        Args:
          num_rows: KV-cache rows in the artifact, i.e. the compiled
            ``decode_batch_size``. Every ``sample`` call is this wide.
          vocab_size: width of one row of logits, i.e. the lm_head's output.
          context_len: unused here, where token histories are plain lists;
            the CPU sampler sizes its token table by it.
          logitsprocs: vLLM's logits processors, built by
            ``build_logitsprocs``: the built-ins (``logit_bias``,
            ``min_tokens``, ``min_p``) plus any ``--logits-processors``.
            Without them those parameters are silently ignored, so ``None``
            is only for tests that don't use them.
          logprobs_mode: ``ModelConfig.logprobs_mode``; whether returned
            logprobs are taken before or after penalties/temperature/top-k/p.
        """
        self.num_rows = num_rows
        self.vocab_size = vocab_size
        self.sampler = Sampler(logprobs_mode=logprobs_mode)
        self.logitsprocs = logitsprocs or LogitsProcessors()
        # KV-cache row -> the sampling state of the request occupying it; a
        # row not in here is free.
        self.rows: dict[int, _RowState] = {}
        self._added: list[AddedRequest] = []
        self._removed: set[int] = set()

    @classmethod
    def from_vllm_config(
        cls, vllm_config: VllmConfig, num_rows: int, vocab_size: int, context_len: int
    ) -> HostSampler:
        """The engine's sampler: vLLM's built-in logits processors plus any
        ``--logits-processors``."""
        model_config = vllm_config.model_config
        # Host tensors: sampling runs on the CPU, next to the logits.
        logitsprocs = build_logitsprocs(
            vllm_config,
            torch.device("cpu"),
            is_pin_memory=False,
            is_pooling_model=False,
            custom_logitsprocs=tuple(model_config.logits_processors or ()),
        )
        return cls(
            num_rows,
            vocab_size,
            context_len,
            logitsprocs=logitsprocs,
            logprobs_mode=model_config.logprobs_mode,
        )

    def add(self, row: int, params: SamplingParams, prompt_token_ids: list[int]) -> None:
        generator = None
        if params.seed is not None and params.sampling_type == SamplingType.RANDOM_SEED:
            generator = torch.Generator().manual_seed(params.seed)
        state = _RowState(params, prompt_token_ids, generator=generator)
        self.rows[row] = state
        # A row freed and re-admitted in one step is an add only, which
        # BatchUpdate allows ("added requests may replace existing requests
        # with the same index"). Reporting the remove too would be ambiguous:
        # vLLM's built-in processors apply adds before removes (against
        # BatchUpdate's documented order), so the remove would undo the add.
        self._removed.discard(row)
        self._added.append((row, params, prompt_token_ids, state.output_token_ids))

    def remove(self, row: int) -> None:
        del self.rows[row]
        self._removed.add(row)

    def sample(
        self, logits_by_row: dict[int, np.ndarray]
    ) -> tuple[list[int], LogprobsLists | None]:
        """One token per row in ``logits_by_row``, in its order, plus their logprobs."""
        update = None
        if self._added or self._removed:
            update = BatchUpdate(
                batch_size=self.num_rows,
                removed=sorted(self._removed),
                moved=[],
                added=self._added,
            )
            self._added, self._removed = [], set()
        # Every step, not only on a change: min_tokens re-reads the output lengths.
        for proc in self.logitsprocs.all:
            proc.update_state(update)

        logits = torch.zeros(self.num_rows, self.vocab_size, dtype=torch.float32)
        for row, row_logits in logits_by_row.items():
            logits[row] = torch.from_numpy(np.asarray(row_logits, dtype=np.float32).reshape(-1))

        out = self.sampler(logits, self._metadata())
        sampled = out.sampled_token_ids[:, 0].tolist()
        rows = list(logits_by_row)
        tokens = [sampled[row] for row in rows]
        for row, token in zip(rows, tokens):
            self.rows[row].output_token_ids.append(token)

        logprobs = None
        if out.logprobs_tensors is not None:
            lp = out.logprobs_tensors
            logprobs = LogprobsLists(
                lp.logprob_token_ids[rows].numpy(),
                lp.logprobs[rows].numpy(),
                lp.selected_token_ranks[rows].numpy(),
            )
        return tokens, logprobs

    def _metadata(self) -> SamplingMetadata:
        n = self.num_rows
        temperature = torch.zeros(n)
        top_p = torch.ones(n)
        top_k = torch.full((n,), self.vocab_size, dtype=torch.int32)
        frequency = torch.zeros(n)
        presence = torch.zeros(n)
        repetition = torch.ones(n)
        greedy = [True] * n
        generators: dict[int, torch.Generator] = {}
        bad_words: dict[int, list[list[int]]] = {}
        logprob_token_ids: dict[int, list[int]] = {}
        num_logprobs: list[int] = []
        allowed_mask: torch.Tensor | None = None

        for row, state in self.rows.items():
            p = state.params
            if p.sampling_type != SamplingType.GREEDY:
                greedy[row] = False
                temperature[row] = p.temperature
            top_p[row] = p.top_p
            if 0 < p.top_k < self.vocab_size:
                top_k[row] = p.top_k
            frequency[row] = p.frequency_penalty
            presence[row] = p.presence_penalty
            repetition[row] = p.repetition_penalty
            if state.generator is not None:
                generators[row] = state.generator
            if p.bad_words_token_ids:
                bad_words[row] = p.bad_words_token_ids
            if p.logprob_token_ids is not None:
                logprob_token_ids[row] = p.logprob_token_ids
            if p.logprobs is not None:
                num_logprobs.append(self.vocab_size if p.logprobs == -1 else p.logprobs)
            if p.allowed_token_ids:
                if allowed_mask is None:
                    # True means masked out.
                    allowed_mask = torch.zeros(n, self.vocab_size, dtype=torch.bool)
                allowed_mask[row] = True
                allowed_mask[row, p.allowed_token_ids] = False

        no_penalties = bool(
            (frequency == 0).all() and (presence == 0).all() and (repetition == 1).all()
        )
        prompt_token_ids = None
        if not no_penalties:
            longest = max((len(state.prompt_token_ids) for state in self.rows.values()), default=0)
            # Padded with vocab_size, which is no token.
            prompt_token_ids = torch.full((n, longest), self.vocab_size, dtype=torch.int64)
            for row, state in self.rows.items():
                prompt_token_ids[row, : len(state.prompt_token_ids)] = torch.tensor(
                    state.prompt_token_ids
                )

        return SamplingMetadata(
            temperature=None if all(greedy) else temperature,
            all_greedy=all(greedy),
            all_random=not any(greedy),
            top_p=None if bool((top_p >= 1.0).all()) else top_p,
            top_k=None if bool((top_k >= self.vocab_size).all()) else top_k,
            generators=generators,
            max_num_logprobs=max(num_logprobs) if num_logprobs else None,
            no_penalties=no_penalties,
            prompt_token_ids=prompt_token_ids,
            frequency_penalties=frequency,
            presence_penalties=presence,
            repetition_penalties=repetition,
            output_token_ids=[
                self.rows[row].output_token_ids if row in self.rows else [] for row in range(n)
            ],
            allowed_token_ids_mask=allowed_mask,
            bad_words_token_ids=bad_words,
            logitsprocs=self.logitsprocs,
            logprob_token_ids=logprob_token_ids or None,
        )
