"""The V1 engine driving the fake device: the vLLM half of the plugin.

Same path as ``tests/test_engine_*.py`` on real silicon -- ``LLM.generate()`` ->
EngineCore -> AxeleraPlatform -> AxeleraWorker -> AxeleraModelRunner ->
AxeleraRuntime -> "device" -- but the device is the deterministic toy LM in
``fakes/``, so every generated id is predictable from the prompt alone. That
turns the usual on-device smoke assertions ("Paris appears somewhere") into
exact ones: a request whose KV bled from the previous one, a row reading
another row's tokens, or an admission that clobbers a still-running row all
produce different ids and fail here.
"""

from __future__ import annotations

import contextlib
import gc

import pytest
from axelera.runtime import Context
from conftest import MODEL, reference_tokens
from vllm import LLM, SamplingParams
from vllm.exceptions import VLLMValidationError

from vllm_axelera.row_executor import RowExecutor

CONTEXT_LEN = 4096
CHUNKED = 512  # matches the chunk_len=512 artifacts
UNCHUNKED = 0  # picks the single full-context prefill graph

PROMPTS = [
    "The capital of France is",
    "The capital of Japan is",
    "The capital of Italy is",
    "The capital of Spain is",
    "The capital of Germany is",
]
MAX_TOKENS = 12


class _Engines:
    """``engine(batch, chunk_len)`` -> an LLM, built once per shape.

    The shape is addressed by ``additional_config["batch"]`` (the decode
    lockstep width), not by ``max_num_seqs`` -- the platform overwrites that
    with the compiled decode_batch_size.

    Engine construction dominates this file's runtime, so every shape's engine
    stays live for the whole module. Unlike a real Europa device (which only one
    engine may hold), the fake gives each runtime its own context, so engines
    of different shapes coexist and tests may alternate between them freely.
    """

    def __init__(self) -> None:
        self.live: dict[tuple[int, int], object] = {}

    def __call__(self, batch: int = 1, chunk_len: int = CHUNKED):
        key = (batch, chunk_len)
        if key not in self.live:
            self.live[key] = LLM(
                model=MODEL,
                enforce_eager=True,
                additional_config={
                    "batch": batch,
                    "context_len": CONTEXT_LEN,
                    "chunk_len": chunk_len,
                },
            )
        return self.live[key]

    def shutdown_all(self) -> None:
        for llm in self.live.values():
            with contextlib.suppress(Exception):
                llm.llm_engine.engine_core.shutdown()
        self.live.clear()
        gc.collect()


@pytest.fixture(scope="module")
def engine():
    engines = _Engines()
    yield engines
    engines.shutdown_all()


def generate(llm, prompts, max_tokens: int = MAX_TOKENS):
    # ignore_eos: the toy LM's ids are pseudorandom, so one could land on
    # Qwen3's EOS and cut a test short for no interesting reason.
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    return llm.generate(prompts, params)


def assert_follows_reference(outputs, max_tokens: int = MAX_TOKENS) -> None:
    """Every request's ids must be the toy LM's continuation of its own prompt."""
    for out in outputs:
        got = list(out.outputs[0].token_ids)
        expected = reference_tokens(list(out.prompt_token_ids), max_tokens)
        assert got == expected, f"{out.prompt!r}: got {got[:6]}..., expected {expected[:6]}..."


def test_sequential_single_prompt(engine):
    assert_follows_reference(generate(engine(1), PROMPTS[:1]))


def test_sequential_consecutive_requests(engine):
    """Three prompts through a decode_batch_size=1 artifact, served one after
    another.

    Each must follow its own reference, i.e. no residue of the previous
    request in the artifact's KV cache -- nothing resets row 0 between
    sequences (`free` only drops its tracked position; the next `prefill_row`
    is expected to overwrite what the previous one left there).
    """
    assert_follows_reference(generate(engine(1), PROMPTS[:3]))


def test_sequential_long_prompt_spans_prefill_chunks(engine):
    """~1500 tokens through the 512-wide prefill graph: 2 full chunks + a partial."""
    prompt = "The capital of France is " * 300
    outputs = generate(engine(1), [prompt], max_tokens=4)
    assert len(outputs[0].prompt_token_ids) > 2 * CHUNKED
    assert_follows_reference(outputs, max_tokens=4)


def test_sequential_unchunked_artifact(engine):
    """The full-context prefill graph (chunk_len=0), one call for the prompt."""
    assert_follows_reference(generate(engine(1, UNCHUNKED), PROMPTS[:1]))


def test_prompt_exceeding_context_len_is_rejected(engine):
    """A prompt longer than the compiled context_len is rejected outright."""

    prompt = "The capital of France is " * 1000  # ~5000 tokens, > CONTEXT_LEN
    with pytest.raises(VLLMValidationError, match="maximum context length"):
        generate(engine(1), [prompt])

    # Rejection must not wedge the engine: the next request is served normally.
    assert_follows_reference(generate(engine(1), PROMPTS[:1]))


def test_rows_of_a_decode_batch_are_independent(engine):
    """Four prompts admitted together into the decode_batch_size=4 artifact."""
    outputs = generate(engine(4), PROMPTS[:4])
    assert len(outputs) == 4
    assert_follows_reference(outputs)


def test_rows_of_different_lengths_are_independent(engine):
    """Unequal prompt lengths sharing one decode call -- no left-padding any
    more (each row holds its own sequence from its own position 0), so this is
    no longer a special case, but it is still worth pinning down."""
    prompts = [PROMPTS[0], "Rome is"]
    assert_follows_reference(generate(engine(4), prompts))


def test_more_requests_than_rows_are_served_continuously(engine):
    """5 prompts on a decode_batch_size=4 artifact: the 5th is admitted into
    whichever row frees up first, rather than waiting for all 4 to finish."""
    outputs = generate(engine(4), PROMPTS)
    assert len(outputs) == 5
    assert_follows_reference(outputs)


def test_request_arriving_mid_batch_joins_the_running_batch(engine, monkeypatch):
    """A request submitted while another is decoding joins the SAME batched
    step, rather than waiting for the running one to finish.

    Requests may be submitted at any time; with continuous batching the
    artifact admits a new one into any free row as soon as it is submitted,
    interleaved with decoding the rows already running -- unlike the old
    static-batch scheduler, which held a late arrival until the whole group
    drained (see git history for that version of this test).

    Driven step-by-step rather than through ``LLM.generate``, which hands the
    engine every prompt before the first ``schedule()`` -- only ``add_request``
    between steps makes the arrival land mid-decode.
    """

    llm = engine(4)

    # Which requests the device actually ran in each step -- whether (and
    # when) 'late' shares a step with 'early' is only observable here.
    steps: list[tuple[str, ...]] = []
    execute = RowExecutor.execute

    def spy(self, scheduler_output):
        output = execute(self, scheduler_output)
        if output.req_ids:
            steps.append(tuple(output.req_ids))
        return output

    monkeypatch.setattr(RowExecutor, "execute", spy)

    params = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True)
    early_id = llm.llm_engine.add_request("early", PROMPTS[0], params)

    finished: dict[str, object] = {}
    late_id: str | None = None
    added_at: int | None = None
    for _ in range(4 * MAX_TOKENS + 20):
        # A few decode steps in, with "early" still running: submit "late".
        if added_at is None and len(steps) >= 3:
            late_id = llm.llm_engine.add_request("late", PROMPTS[1], params)
            added_at = len(steps)
        if not llm.llm_engine.has_unfinished_requests():
            break
        for out in llm.llm_engine.step():
            if out.finished:
                finished[out.request_id] = out
    else:
        pytest.fail(f"engine never drained; steps so far: {steps}")

    early = [i for i, ids in enumerate(steps) if early_id in ids]
    late = [i for i, ids in enumerate(steps) if late_id in ids]
    assert added_at is not None and added_at <= early[-1], (
        f"'late' was submitted at step {added_at}, after 'early' had already "
        f"finished at step {early[-1]}: this is not a mid-flight arrival"
    )

    joined = [i for i in late if early_id in steps[i]]
    assert joined, (
        f"'late' never shared a batched step with 'early' (early steps {early}, "
        f"late steps {late}); continuous batching should have admitted it into "
        f"the running decode instead of waiting for 'early' to finish"
    )
    assert set(finished) == {"early", "late"}
    assert_follows_reference(finished.values())


def test_long_admission_is_prefilled_between_decode_steps(engine, monkeypatch):
    """A long prompt arriving mid-decode is prefilled one chunk per step, so the
    running request keeps getting a token every step instead of stalling
    behind the whole prefill."""

    llm = engine(4)

    # (req_ids that got a token, prefill graph calls) for each device step.
    steps: list[tuple[set[str], int]] = []
    execute = RowExecutor.execute

    def spy(self, scheduler_output):
        before = self.runtime._instance.stats.prefill_calls
        output = execute(self, scheduler_output)
        if output.req_ids:
            got = {r for r, t in zip(output.req_ids, output.sampled_token_ids) if t}
            steps.append((got, self.runtime._instance.stats.prefill_calls - before))
        return output

    monkeypatch.setattr(RowExecutor, "execute", spy)

    params = SamplingParams(temperature=0.0, max_tokens=4 * MAX_TOKENS, ignore_eos=True)
    early_id = llm.llm_engine.add_request("early", PROMPTS[0], params)
    long_prompt = "The capital of France is " * 300

    finished: dict[str, object] = {}
    late_id: str | None = None
    added_at: int | None = None
    for _ in range(8 * MAX_TOKENS):
        if added_at is None and len(steps) >= 3:
            late_id = llm.llm_engine.add_request("late", long_prompt, params)
            added_at = len(steps)
        if not llm.llm_engine.has_unfinished_requests():
            break
        for out in llm.llm_engine.step():
            if out.finished:
                finished[out.request_id] = out
    else:
        pytest.fail(f"engine never drained; steps so far: {steps}")

    assert len(finished["late"].prompt_token_ids) > 2 * CHUNKED
    first_late = next(i for i, (got, _) in enumerate(steps) if late_id in got)
    prefill_steps = steps[added_at : first_late + 1]
    assert len(prefill_steps) > 2, f"late's prefill was not spread over steps: {steps}"
    assert all(calls <= 1 for _, calls in prefill_steps), steps
    assert all(early_id in got for got, _ in prefill_steps), steps
    assert_follows_reference(finished.values(), max_tokens=4 * MAX_TOKENS)


def test_platform_selects_the_matching_artifact(engine):
    """--model + additional_config decide the artifact, not env or max_num_seqs."""
    for batch, expected in [(1, "p1-d1-ctx4096-chunk512"), (4, "p1-d4-ctx4096-chunk512")]:
        config = engine(batch).llm_engine.vllm_config
        assert config.additional_config["artifact_dir"].endswith(expected)
        # max_num_seqs is an output: the platform sets it to the compiled
        # decode_batch_size.
        assert config.scheduler_config.max_num_seqs == batch
        # Capped to the artifact's compiled context, and no paged KV allocated.
        assert config.model_config.max_model_len == CONTEXT_LEN
        assert config.cache_config.enable_prefix_caching is False


# The toy LM's target logit leads by ~hidden (128) against ~sqrt(hidden)
# elsewhere, far more than vLLM's temperature cap of 2 can flatten. Among
# off-target tokens only, the logits are close enough for sampling to show.
OFF_TARGET = list(range(1000, 1100))


def _hot(seed: int):
    from vllm import SamplingParams

    return SamplingParams(
        temperature=2.0,
        seed=seed,
        max_tokens=MAX_TOKENS,
        ignore_eos=True,
        allowed_token_ids=OFF_TARGET,
    )


def _ids(outputs) -> list[list[int]]:
    return [list(out.outputs[0].token_ids) for out in outputs]


def test_seeded_sampling_is_reproducible(engine):
    """Random sampling runs, and a request's seed alone decides its tokens."""
    from vllm import SamplingParams

    llm = engine(1)

    def sample(params):
        return _ids(llm.generate(PROMPTS[:1], params))[0]

    first = sample(_hot(7))
    assert set(first) <= set(OFF_TARGET)
    assert first == sample(_hot(7))
    assert first != sample(_hot(8))
    greedy = SamplingParams(
        temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True, allowed_token_ids=OFF_TARGET
    )
    assert first != sample(greedy)


def test_greedy_row_is_unaffected_by_a_sampling_neighbour(engine):
    """Greedy and random requests share one sampler call per step; the greedy
    row must still be exactly the argmax continuation."""
    from vllm import SamplingParams

    greedy = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True)
    outputs = engine(4).generate(PROMPTS[:2], [greedy, _hot(0)])
    assert_follows_reference(outputs[:1])


def test_logit_bias_moves_the_argmax(engine):
    """logit_bias is a vLLM logits processor, so this exercises their batch updates."""
    from vllm import SamplingParams

    llm = engine(1)
    first = reference_tokens(_prompt_ids(llm, PROMPTS[0]), 1)[0]
    params = SamplingParams(temperature=0.0, max_tokens=1, logit_bias={first: -100.0})
    (ids,) = _ids(llm.generate(PROMPTS[:1], params))
    assert ids != [first]


def test_logprobs_cover_the_sampled_token(engine):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True, logprobs=2)
    (out,) = engine(1).generate(PROMPTS[:1], params)
    completion = out.outputs[0]
    assert completion.logprobs is not None and len(completion.logprobs) == 4
    for token, logprobs in zip(completion.token_ids, completion.logprobs):
        assert token in logprobs


@pytest.mark.parametrize(
    "unsupported",
    [{"prompt_logprobs": 1}],
)
def test_unsupported_sampling_is_refused(engine, unsupported):
    """Refused at admission rather than silently ignored."""
    from vllm import SamplingParams

    with pytest.raises(ValueError, match="unsupported sampling parameters"):
        engine(1).generate(PROMPTS[:1], SamplingParams(max_tokens=1, **unsupported))


def _prompt_ids(llm, prompt: str) -> list[int]:
    return llm.get_tokenizer()(prompt).input_ids


@pytest.mark.skip(reason="Unreliable, sometimes segfaults")
def test_shutdown_releases_the_device(engine):
    """AxeleraWorker.shutdown -> runtime.close must free the device context.

    On silicon this is what lets a second engine (a differently-batched
    artifact) connect in the same process; here the fake tracks it exactly.
    """

    generate(engine(1), PROMPTS[:1], max_tokens=1)
    assert Context.live, "an engine is running, so a device context should be open"
    engine.shutdown_all()
    assert not Context.live, "engine shutdown must release the device context"
