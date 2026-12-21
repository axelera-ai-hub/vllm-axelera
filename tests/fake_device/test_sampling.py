"""`HostSampler`'s bookkeeping, driven directly with hand-made logits.

The sampling maths is vLLM's own. What is ours is how the fixed KV-cache rows
become vLLM's sampler inputs: the per-row state that penalties read, and the
add/remove updates the logits processors (logit_bias, min_tokens) consume.
Those need logits where the winner is chosen by the test, which the toy LM's
peaked distribution cannot give (see ``test_engine.py``).

The same tests run against whichever sampler the installed vLLM gets (see
``vllm_axelera.sampling``).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams

from vllm_axelera.sampling import USES_CPU_SAMPLER, HostSampler, check_supported

ROWS = 4
VOCAB = 16
CONTEXT = 32

cpu_sampler_only = pytest.mark.skipif(not USES_CPU_SAMPLER, reason="vLLM >= 0.34 only")


@pytest.fixture
def sampler() -> HostSampler:
    if USES_CPU_SAMPLER:
        # CPUSampler's logits processors are built in.
        return HostSampler(ROWS, VOCAB, CONTEXT)

    from vllm.v1.sample.logits_processor import (
        LogitBiasLogitsProcessor,
        LogitsProcessors,
        MinTokensLogitsProcessor,
    )

    cpu = torch.device("cpu")
    # Neither processor reads the vllm_config it is handed.
    procs = LogitsProcessors(
        [
            LogitBiasLogitsProcessor(None, cpu, False),
            MinTokensLogitsProcessor(None, cpu, False),  # type: ignore[arg-type]
        ]
    )
    return HostSampler(ROWS, VOCAB, CONTEXT, logitsprocs=procs)


def _logits(**scores: float) -> np.ndarray:
    """Zero logits except ``t<id>=score``: _logits(t3=1.0, t4=0.9)."""
    logits = np.zeros(VOCAB, dtype=np.float32)
    for name, score in scores.items():
        logits[int(name[1:])] = score
    return logits


def _greedy(**kwargs) -> SamplingParams:
    return SamplingParams(temperature=0.0, **kwargs)


def test_row_reused_within_a_step_keeps_the_new_logit_bias(sampler):
    """A row freed and re-admitted in one step is reported as an add only.

    The logits processors apply adds before removes, so if the row were also
    reported as removed, the new request's bias would be dropped along with
    the old one's.
    """
    sampler.add(0, _greedy(logit_bias={5: 100.0}), [1])
    assert sampler.sample({0: _logits()}) == ([5], None)

    sampler.remove(0)
    sampler.add(0, _greedy(logit_bias={7: 100.0}), [1])
    assert sampler.sample({0: _logits()}) == ([7], None)

    # And the bias leaves with the request.
    sampler.remove(0)
    sampler.add(0, _greedy(), [1])
    assert sampler.sample({0: _logits(t2=1.0)}) == ([2], None)


def test_repetition_penalty_reads_prompt_and_output_tokens(sampler):
    """3 narrowly beats 4 on every step, unless only 3 has been seen: a
    penalised row loses 3 to 4 once 3 is in its prompt or its own output, and
    wins it back once 4 is too. The unpenalised neighbour always picks 3."""
    logits = _logits(t3=1.0, t4=0.9)

    sampler.add(0, _greedy(repetition_penalty=1.5), [3])  # 3 in the prompt
    sampler.add(1, _greedy(repetition_penalty=1.5), [9])  # 3 not seen yet
    sampler.add(2, _greedy(), [3])
    assert sampler.sample({0: logits, 1: logits, 2: logits}) == ([4, 3, 3], None)

    # Row 0 has now output 4, so both are penalised; row 1 has output 3.
    assert sampler.sample({0: logits, 1: logits, 2: logits}) == ([3, 4, 3], None)


def test_min_tokens_holds_back_the_stop_token(sampler):
    """The processor keeps a reference to the row's output list and re-reads
    its length every step, so the stop token is banned for exactly
    ``min_tokens`` steps."""
    params = _greedy(min_tokens=2, stop_token_ids=[5])
    sampler.add(0, params, [1])
    logits = _logits(t5=1.0, t4=0.5)

    assert [sampler.sample({0: logits})[0][0] for _ in range(3)] == [4, 4, 5]


def test_logprobs_are_reported_per_sampled_row(sampler):
    """Only rows with logits this step are reported, in ``logits_by_row``'s
    order, each with its sampled token first."""
    sampler.add(1, _greedy(logprobs=2), [1])
    sampler.add(3, _greedy(logprobs=2), [1])
    tokens, logprobs = sampler.sample({3: _logits(t6=2.0, t7=1.0), 1: _logits(t2=1.0)})

    assert tokens == [6, 2]
    assert logprobs is not None
    assert np.asarray(logprobs.logprob_token_ids)[:, 0].tolist() == [6, 2]
    assert np.asarray(logprobs.logprobs).shape == (2, 3)


@cpu_sampler_only
def test_requests_over_the_cpu_samplers_capacities_are_refused():
    """CPUSampler raises on these when a request is added, mid-step; they are
    refused at admission instead."""
    with pytest.raises(ValueError, match="logit_bias"):
        check_supported(SamplingParams(logit_bias={t: 1.0 for t in range(2000)}))


@cpu_sampler_only
def test_custom_logits_processors_are_refused():
    model_config = SimpleNamespace(
        logits_processors=["my.Processor"], logprobs_mode="raw_logprobs"
    )
    with pytest.raises(ValueError, match="--logits-processors"):
        HostSampler.from_vllm_config(
            SimpleNamespace(model_config=model_config), ROWS, VOCAB, CONTEXT
        )
