# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""One-at-a-time vs. continuous batching through the V1 engine, across decode
batch sizes (e.g. decode_batch_size=1 vs 4).

Everything here runs through the real serving path -- ``LLM.generate`` ->
scheduler -> ``AxeleraWorker`` -> ``AxeleraModelRunner`` -> the compiled Europa
graph -- so it exercises the wired runner, not the bare primitive. Both modes go
through ``RowExecutor``; only the artifact's compiled decode width differs:

- **Sequential**: the decode_batch_size=1 artifact (``batch=1``), i.e. one KV-
  cache row. N prompts are served one after another, each to completion.
- **Batched**: the decode_batch_size=N artifact (``batch=N``). The same N
  prompts are admitted -- each via its own one-row prefill call, into whichever
  row is free -- and decoded together.

Decode widths are **pre-compiled**: the Axelera compiler bakes a fixed decode
batch dim into each artifact (there is no dynamic batching on-device), so one
artifact per width is built ahead of time (see
``axelera_compiler/scripts/build_llm_artifacts.py``) and the test selects one by
requesting ``batch=N``. The
comparison builds each engine in turn, releasing the single Europa device between
them (``AxeleraWorker.shutdown`` -> ``runtime.close``).

Submitting more than N prompts to a decode_batch_size=N engine is continuous
batching's actual point: the (N+1)th is admitted into whichever row frees up
first rather than waiting for a full round to drain -- the
``more_requests_than_rows`` test exercises exactly that (N+1 prompts).

Requires the Europa device + firmware + the compiled artifacts; a missing
decode_batch_size=N artifact fails just that N (the device and the artifacts
are the point of these tests, so their absence is an error, never a quiet pass).
"""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import time
from collections.abc import Callable

import pytest

from vllm_axelera.artifact import artifact_root, list_artifacts

logger = logging.getLogger(__name__)

# (model, batch size, context_len, chunk_len). Addressed by model like the
# other engine tests: the platform resolves the matching artifact (one per
# compiled (batch, context_len, chunk_len) triple) out of the artifact root.
# context_len/chunk_len are passed explicitly via
# additional_config["context_len"/"chunk_len"] (see vllm_axelera.artifact)
# rather than left to the model's default max_model_len / the tie-break
# between same-context artifacts, since these prompts are only a handful of
# tokens (_MAX_TOKENS=16) and pinning both keeps artifact selection
# deterministic even as more (batch, chunk_len) builds show up.
# chunk_len pins the batch=N build only; the sequential (batch=1) baseline is
# selected by batch + context_len alone, since it is compiled with its own
# chunk width.
_CASES = [
    ("Qwen/Qwen3-0.6B", 4, 4096, 1024),
]

# 5-token "capital of X is" prompts (equal length -> lockstep rows stay
# position-aligned) cycled to fill a batch; distinct answers prove row
# independence.
_PROMPTS_ANSWERS = [
    ("The capital of France is", "Paris"),
    ("The capital of Japan is", "Tokyo"),
    ("The capital of Italy is", "Rome"),
    ("The capital of Spain is", "Madrid"),
    ("The capital of Germany is", "Berlin"),
]
_MAX_TOKENS = 16

# In-process EngineCore so the runner is easy to step into and the device is
# released synchronously on shutdown (AxeleraWorker.shutdown -> runtime.close).
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"


def _batches(model: str, context_len: int, chunk_len: int) -> list[int]:
    """Batch sizes ``_CASES`` wants exercised for this (model, context_len, chunk_len)."""
    return sorted(
        {n for m, n, c, ch in _CASES if m == model and c == context_len and ch == chunk_len}
    )


def _compiled_batches(model: str) -> set[int]:
    """Compiled batch sizes available for `model` in the artifact root.

    Engines below are addressed by model + ``batch``; the platform then
    resolves the widest artifact that fits. This just tells the test which N are
    actually built, so a missing batch=N artifact fails only its own case.
    """
    return {a.pipeline.decode_batch_size for a in list_artifacts() if a.pipeline.repo_id == model}


def _no_artifact(model: str, batch: int) -> FileNotFoundError:
    return FileNotFoundError(
        f"no artifact with compiled batch={batch} for {model} under {artifact_root()}; "
        f"available: {sorted(_compiled_batches(model)) or 'none'}"
    )


def _prompts(n: int) -> list[str]:
    return [_PROMPTS_ANSWERS[i % len(_PROMPTS_ANSWERS)][0] for i in range(n)]


def _expected(n: int) -> list[str]:
    return [_PROMPTS_ANSWERS[i % len(_PROMPTS_ANSWERS)][1] for i in range(n)]


@contextlib.contextmanager
def _engine(model: str, batch: int, context_len: int, chunk_len: int | None):
    """An engine serving `model` at `batch` concurrent sequences.

    ``batch`` pins the compiled decode width exactly, so 1 selects the
    decode_batch_size=1 artifact and N the decode_batch_size=N one (both driven
    by ``RowExecutor``); the platform then sets ``max_num_seqs`` from it.
    ``chunk_len`` pins the
    compiled prefill width (None leaves it to the selection); ``context_len`` asserts that the root can serve that
    length (selection already takes the longest context on offer). Releases the
    Europa device on teardown -- it is exclusive, so only one engine may be live.
    """
    from vllm import LLM

    llm = LLM(
        model=model,
        enforce_eager=True,
        # force the use of an artifact of a certain batch, context and chunk width
        additional_config={
            "batch": batch,
            "context_len": context_len,
            "chunk_len": chunk_len,
        },
    )
    try:
        yield llm
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()
        del llm
        gc.collect()


def _timed_generate(llm, prompts: list[str]) -> dict:
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=_MAX_TOKENS)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, params)
    elapsed = time.perf_counter() - t0
    return {"texts": [out.outputs[0].text for out in outs], "elapsed": elapsed}


def _run_all(model: str, context_len: int, chunk_len: int) -> dict:
    """Run every prompt set through both modes, one engine (device) at a time."""
    batches = _batches(model, context_len, chunk_len)
    compiled = _compiled_batches(model)
    if 1 not in compiled:
        raise _no_artifact(model, 1)

    out: dict = {}
    with _engine(model, batch=1, context_len=context_len, chunk_len=None) as llm:
        for n in batches:
            out[("sequential", n)] = _timed_generate(llm, _prompts(n))
    for n in batches:
        if n not in compiled:
            out[("static", n)] = out[("multigroup", n)] = None
            continue
        with _engine(model, batch=n, context_len=context_len, chunk_len=chunk_len) as llm:
            out[("static", n)] = _timed_generate(llm, _prompts(n))
            # More prompts than there are rows: continuous batching admits the
            # (n+1)th into whichever row frees up first rather than waiting for
            # all n to finish.
            out[("multigroup", n)] = _timed_generate(llm, _prompts(n + 1))
    return out


@pytest.fixture(scope="module")
def results() -> Callable[[str, int, int], dict]:
    """``results(model, context_len, chunk_len)`` -> that case's runs, built once
    and reused.

    Engine construction is the expensive part (and the device is exclusive), so
    each (model, context_len, chunk_len)'s full sweep is run on first request
    and cached for the rest of the module rather than rebuilt per test case.
    """
    cache: dict[tuple[str, int, int], dict] = {}

    def get(model: str, context_len: int, chunk_len: int) -> dict:
        key = (model, context_len, chunk_len)
        if key not in cache:
            cache[key] = _run_all(model, context_len, chunk_len)
        return cache[key]

    return get


@pytest.mark.parametrize("model, n, context_len, chunk_len", _CASES)
def test_sequential_generates_correct_answers(
    results, model: str, n: int, context_len: int, chunk_len: int
):
    seq = results(model, context_len, chunk_len)[("sequential", n)]
    for prompt, expected, text in zip(_prompts(n), _expected(n), seq["texts"]):
        assert expected.lower() in text.lower(), (
            f"sequential[{n}] {prompt!r} expected {expected!r}, got {text!r}"
        )


@pytest.mark.parametrize("model, n, context_len, chunk_len", _CASES)
def test_static_batch_generates_correct_answers(
    results, model: str, n: int, context_len: int, chunk_len: int
):
    static = results(model, context_len, chunk_len)[("static", n)]
    if static is None:
        raise _no_artifact(model, n)
    texts = static["texts"]
    for prompt, text in zip(_prompts(n), texts):
        logger.info("[static N=%d] %r -> %r", n, prompt, text)
    for prompt, expected, text in zip(_prompts(n), _expected(n), texts):
        assert expected.lower() in text.lower(), (
            f"static[{n}] {prompt!r} expected {expected!r}, got {text!r}"
        )


@pytest.mark.parametrize("model, n, context_len, chunk_len", _CASES)
def test_more_requests_than_rows_are_served_continuously(
    results, model: str, n: int, context_len: int, chunk_len: int
):
    """n+1 prompts on a decode_batch_size=n engine: the extra one is admitted
    into whichever row frees up first, rather than waiting for a full round."""
    multi = results(model, context_len, chunk_len)[("multigroup", n)]
    if multi is None:
        raise _no_artifact(model, n)
    texts = multi["texts"]
    assert len(texts) == n + 1
    for prompt, expected, text in zip(_prompts(n + 1), _expected(n + 1), texts):
        assert expected.lower() in text.lower(), (
            f"multigroup[{n}] {prompt!r} expected {expected!r}, got {text!r}"
        )


@pytest.mark.parametrize("model, n, context_len, chunk_len", _CASES)
def test_static_batch_faster_than_sequential(
    results, model: str, n: int, context_len: int, chunk_len: int
):
    runs = results(model, context_len, chunk_len)
    static = runs[("static", n)]
    if static is None:
        raise _no_artifact(model, n)
    seq = runs[("sequential", n)]
    print(
        f"\n[N={n}] {n} prompts x {_MAX_TOKENS} tokens through the engine:\n"
        f"  sequential (batch=1): {seq['elapsed'] * 1e3:8.1f} ms\n"
        f"  static     (batch={n}): {static['elapsed'] * 1e3:8.1f} ms\n"
        f"  speedup             : {seq['elapsed'] / static['elapsed']:.2f}x"
    )
    assert static["elapsed"] < seq["elapsed"], (
        f"expected static batch={n} faster than sequential: "
        f"static={static['elapsed'] * 1e3:.1f} ms vs seq={seq['elapsed'] * 1e3:.1f} ms"
    )
