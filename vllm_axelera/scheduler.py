"""vLLM's V1 scheduler, with chunked prefill kept on for a chunked artifact."""

from __future__ import annotations

from typing import Any

from vllm.v1.core.sched.scheduler import Scheduler


class ChunkedPrefillScheduler(Scheduler):
    """The stock scheduler, with chunked prefill switched back on.

    A chunked artifact's step budget (`max_num_batched_tokens`, the decode rows plus
    `prefill_budget`) is smaller than a prompt can be, so `AxeleraPlatform` enables vLLM's
    chunked prefill: it lets the scheduler split a new request's prompt across steps. With
    it off, the scheduler admits a new request only if its whole prompt fits the budget
    left in the step, and admits nothing behind it otherwise; a prompt longer than the
    whole budget is never scheduled, and the engine spins on empty steps.

    vLLM's engine core switches chunked prefill off again before building the scheduler,
    for any model whose workers report no KV cache layers ("Disabling chunked prefill for
    model without KVCache"): it has encoder-only models in mind. This plugin reports none
    because its KV cache lives on the device, not because it has none, so this class
    switches it back on.

    vLLM up to 0.31 hid the problem: `long_prefill_token_threshold` cut every prompt to
    `prefill_budget` before the budget check, so it fit. From 0.32 the threshold is skipped
    while only one request is queued, and from 0.34 whenever chunked prefill is off.
    """

    def __init__(self, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        vllm_config.scheduler_config.enable_chunked_prefill = True
        super().__init__(vllm_config, *args, **kwargs)
