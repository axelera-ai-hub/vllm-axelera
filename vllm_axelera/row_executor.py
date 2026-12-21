# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass

import numpy as np
from vllm import SamplingParams
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput

from vllm_axelera.observe import Observer, Row
from vllm_axelera.runtime import AxeleraRuntime
from vllm_axelera.sampling import HostSampler

# vLLM < 0.34 also wants each request's index in req_ids spelled out; 0.34 dropped the field.
_HAS_REQ_ID_TO_INDEX = "req_id_to_index" in {
    field.name for field in dataclasses.fields(ModelRunnerOutput)
}


@dataclass
class _Row:
    """The request occupying one KV-cache row."""

    req_id: str
    sampling_params: SamplingParams | None
    prompt: list[int]
    # Prompt tokens vLLM has handed over so far (of which the device holds
    # `on_device`).
    scheduled: int = 0
    # Tokens in the row's device cache: its next write position.
    on_device: int = 0
    # The row's newest sampled token, not yet in its cache; None while prefilling.
    last_token: int | None = None


class RowExecutor:
    """JetStream-style continuous batching over `decode_batch_size` KV-cache rows.

    Prompts arrive in prefill chunks: vLLM's chunked prefill caps the prompt
    tokens per step (see `AxeleraPlatform`), so one long admission does not
    stall every running row's next token behind its whole prefill. A row stays
    *prefilling* (`last_token` None) until its final prefill chunk lands, and
    emits no token before then. vLLM's prefill chunk boundaries are arbitrary,
    but the device runs a prompt in `chunk_len`-wide graph calls where only the
    last may be padded, so each step sends only whole `chunk_len` calls to the
    device and defers the rest to the next prefill chunk (the scheduler only
    learns of it through the request's final token, which is unaffected).

    The execution steps are:
        1. Release finished rows
        2. Decode every running row the scheduler gave a decode token, in one
           lockstep call
        3. If there are any rows still prefilling, feed each its prefill chunk scheduled for this step
        4. Admit newly-scheduled requests into the lowest free rows, and feed
           each prefilling row the prefill chunk scheduled for it this step
        5. Sample every row that produced logits this step, decode and final
           prefill chunk alike, in one `HostSampler` call
        6. Return the produced responses to vLLM
    """

    def __init__(
        self,
        runtime: AxeleraRuntime,
        sampler: HostSampler | None = None,
        observer: Observer | None = None,
    ) -> None:
        self.runtime = runtime
        self.observer = observer or Observer(runtime.pipeline.decode_batch_size)
        self.sampler = sampler or HostSampler(
            runtime.pipeline.decode_batch_size,
            runtime.vocab_size,
            runtime.pipeline.context_len,
        )
        # row -> the request occupying it; a row not in here is free.
        self.rows: dict[int, _Row] = {}

    def _publish_rows(self) -> None:
        self.observer.set_rows(
            [
                Row(True, state.on_device, len(state.prompt))
                if (state := self.rows.get(row))
                else Row()
                for row in range(self.runtime.pipeline.decode_batch_size)
            ]
        )

    def _row_of(self, req_id: str) -> int | None:
        for row, state in self.rows.items():
            if state.req_id == req_id:
                return row
        return None

    def _get_free_row(self) -> int:
        for row in range(self.runtime.pipeline.decode_batch_size):
            if row not in self.rows:
                return row
        raise NotImplementedError(
            f"no free row (decode_batch_size={self.runtime.pipeline.decode_batch_size} all occupied); "
            "the scheduler "
            "should never admit more concurrent requests than max_num_seqs"
        )

    def _prefill_chunk(self, row: int, num_tokens: int) -> np.ndarray | None:
        """Take `num_tokens` more prompt tokens for prefilling `row`. Returns the
        logits for the request's first token once the prompt is complete, else None."""
        state = self.rows[row]
        prompt = state.prompt
        state.scheduled += num_tokens
        if state.scheduled > len(prompt):
            raise NotImplementedError(
                f"{state.req_id}: scheduled {state.scheduled} tokens of a "
                f"{len(prompt)}-token prompt while prefilling"
            )
        done = state.on_device
        if state.scheduled == len(prompt):
            started = time.perf_counter()
            logits = self.runtime.prefill_row(prompt[done:], row, start_pos=done)
            self.observer.on_prefill(
                tokens=len(prompt) - done, seconds=time.perf_counter() - started
            )
            state.on_device = len(prompt)
            return logits
        # Not the prompt's end: only whole `chunk_len` calls, so the next prefill
        # chunk starts on a call boundary. An unchunked artifact has one
        # full-width call per prefill, so it waits for the whole prompt.
        chunk_len = self.runtime.pipeline.chunk_len
        if chunk_len:
            ready = (state.scheduled - done) // chunk_len * chunk_len
            if ready:
                started = time.perf_counter()
                self.runtime.extend_row(prompt[done : done + ready], row, start_pos=done)
                self.observer.on_prefill(tokens=ready, seconds=time.perf_counter() - started)
                state.on_device = done + ready
        return None

    def execute(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        # 1. Any request that is finished in a previous step of execute()
        # has its row freed here.
        for req_id in scheduler_output.finished_req_ids:
            row = self._row_of(req_id)
            if row is not None:
                self.sampler.remove(row)
                del self.rows[row]

        if scheduler_output.total_num_scheduled_tokens == 0:
            self._publish_rows()
            return EMPTY_MODEL_RUNNER_OUTPUT

        cached = scheduler_output.scheduled_cached_reqs
        # vLLM never preempts here (the plugin reports no KV cache to run out of),
        # but a preempted row's cache would be lost: refuse rather than resume it.
        # vLLM < 0.34 resumes one through scheduled_cached_reqs; 0.34 re-sends it as
        # a new request, and says which it preempted in the step it did.
        preempted = getattr(cached, "resumed_req_ids", None) or getattr(
            scheduler_output, "preempted_req_ids", None
        )
        if preempted:
            raise NotImplementedError(f"preempted requests cannot resume: {sorted(preempted)}")
        num_scheduled = scheduler_output.num_scheduled_tokens
        # row -> the logits it produced this step, sampled together below.
        logits_by_row: dict[int, np.ndarray] = {}
        # Scheduled requests whose prefill chunk did not finish their prompt:
        # reported with no token.
        pending: list[str] = []

        # 2. Run the decode graph on every running row the scheduler scheduled.
        # Prefilling rows, and any running row the step's token budget left
        # out, are parked (None) and do not advance. Every lane writes a slot
        # anyway, so each is given its row's next write position: one the row
        # overwrites before reading it (0 for a free row).
        batch = self.runtime.pipeline.decode_batch_size
        tokens_by_row: list[int | None] = [None] * batch
        positions = [0] * batch
        for row, state in self.rows.items():
            positions[row] = state.on_device
            if state.last_token is not None and state.req_id in num_scheduled:
                tokens_by_row[row] = state.last_token
        if any(token is not None for token in tokens_by_row):
            if self.runtime.carries_state:
                # The decode call would advance these rows' carried state with the
                # filler token. `AxeleraPlatform` schedules a hybrid model so that
                # this never happens: every prompt is ingested whole in one step.
                parked = sorted(
                    state.req_id
                    for row, state in self.rows.items()
                    if tokens_by_row[row] is None and state.on_device > 0
                )
                if parked:
                    raise NotImplementedError(
                        f"decoding would corrupt the carried state of {parked}: a hybrid "
                        "model cannot leave a row with a part-ingested sequence out of a "
                        "decode step"
                    )
            started = time.perf_counter()
            logits = self.runtime.decode(tokens_by_row, positions)
            self.observer.on_decode(
                live=sum(token is not None for token in tokens_by_row),
                seconds=time.perf_counter() - started,
            )
            for row, token in enumerate(tokens_by_row):
                if token is None:
                    continue
                self.rows[row].on_device += 1
                logits_by_row[row] = logits[row]

        # 3. Continue the prompts of rows already prefilling
        for req_id in cached.req_ids:
            row = self._row_of(req_id)
            assert row is not None, f"{req_id} was scheduled but holds no row"
            if row in logits_by_row:  # decoded above
                continue
            logits = self._prefill_chunk(row, num_scheduled[req_id])
            if logits is not None:
                logits_by_row[row] = logits
            else:
                pending.append(req_id)

        # 4. Admit newly scheduled requests
        # Note that by construction, the scheduler does not schedule
        # new requests that would exceed the max_num_seqs limit
        # so you can assume that there are enough rows to admit all new requests.
        for req in scheduler_output.scheduled_new_reqs:
            if req.prompt_token_ids is None:
                raise NotImplementedError("prompt_embeds inputs are not supported")
            assert req.sampling_params is not None
            row = self._get_free_row()
            self.rows[row] = _Row(
                req_id=req.req_id,
                sampling_params=req.sampling_params,
                prompt=list(req.prompt_token_ids),
            )
            self.sampler.add(row, req.sampling_params, list(req.prompt_token_ids))
            logits = self._prefill_chunk(row, num_scheduled[req.req_id])
            if logits is not None:
                logits_by_row[row] = logits
            else:
                pending.append(req.req_id)

        self._publish_rows()

        # 5. Sample only the rows that produced logits this step. They lead
        # req_ids in sampling order, since vLLM reads a request's logprobs at
        # its index in req_ids; pending requests follow with no token.
        tokens, logprobs = self.sampler.sample(logits_by_row) if logits_by_row else ([], None)
        for row, token in zip(logits_by_row, tokens):
            self.rows[row].last_token = token

        req_ids = [self.rows[row].req_id for row in logits_by_row] + pending
        extra = {}
        if _HAS_REQ_ID_TO_INDEX:
            extra["req_id_to_index"] = {req_id: i for i, req_id in enumerate(req_ids)}
        return ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[token] for token in tokens] + [[] for _ in pending],
            logprobs=logprobs,
            **extra,
        )
