# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side token sampling over the logits the artifact returns.

The compiled graph stops at logits, so the engine samples on the host, with
vLLM's own sampler: temperature, top-p/k, min-p, penalties, logit bias,
allowed/bad words, min_tokens, per-request seeds and logprobs all behave as on
any other vLLM backend. What cannot work here is refused at admission by
``check_supported`` rather than silently ignored.

Which of vLLM's samplers depends on its version: 0.34 removed the V1
``Sampler`` and its logits-processor framework, and its CPU backend samples
with model runner V2's ``CPUSampler`` instead. ``HostSampler`` adapts
whichever is installed to RowExecutor's fixed KV-cache rows:

- vLLM < 0.34: ``_sampling_v1``, also running any ``--logits-processors``.
- vLLM >= 0.34: ``_sampling_cpu``, which supports only CPUSampler's built-ins.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import vllm
from packaging.version import Version

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams

USES_CPU_SAMPLER = Version(vllm.__version__).release >= (0, 34)

if USES_CPU_SAMPLER:
    from vllm_axelera._sampling_cpu import HostSampler, over_capacity
else:
    from vllm_axelera._sampling_v1 import HostSampler, over_capacity

__all__ = ["USES_CPU_SAMPLER", "HostSampler", "check_supported"]


def check_supported(params: SamplingParams) -> None:
    """Raise ``ValueError`` naming every field ``HostSampler`` cannot honour."""
    unsupported = {
        # The artifact returns logits for the last prompt position only.
        "prompt_logprobs": params.prompt_logprobs is not None,
        # Needs the scheduler's grammar bitmask applied to the logits.
        "structured_outputs": params.structured_outputs is not None,
        # Needs vLLM's reasoning-config thinking-budget state.
        "thinking_token_budget": params.thinking_token_budget is not None,
    }
    rejected = [f"{name}={getattr(params, name)!r}" for name, bad in unsupported.items() if bad]
    rejected += over_capacity(params)
    if rejected:
        raise ValueError(f"unsupported sampling parameters on Axelera: {', '.join(rejected)}")
