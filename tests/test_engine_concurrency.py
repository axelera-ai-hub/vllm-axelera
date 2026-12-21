# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Overlapping arrivals: a request sent while another is already generating.

The other engine tests submit every prompt before the engine's first
``schedule()`` -- ``LLM.generate()`` hands over the whole list at once -- so the
scheduler always sees a full waiting queue up front and never has to hold a
request that turned up mid-decode. Real serving does the opposite: clients send
whenever they like.

This drives ``AsyncLLM``, the engine the OpenAI API server wraps, and submits
the second request only once the first is already generating on the device.
Several rounds, not one: the executor reuses its KV-cache rows across rounds,
so a row left dirty by the previous round -- a stale ``last_token``, a row
never freed -- only shows up from the second round on.

Why this is its own module rather than part of ``test_engine_batch.py``:
``AsyncLLM`` always runs EngineCore in a **child process** (it calls
``make_async_mp_client()`` unconditionally, and vLLM rejects asyncio without
multiprocessing outright -- see ``EngineCoreClient.make_client``). The other
engine tests deliberately pin ``VLLM_ENABLE_V1_MULTIPROCESSING=0`` and hold the
exclusive Europa device in-process, one engine at a time; here the device is held
by that child instead -- exactly how the API server holds it in production. The
engine is shut down in a ``finally`` so the device is free for whatever runs
next.

That subprocess also puts the scheduler and the runner out of reach of this
process, so the admission policy is asserted the way a client sees it: with
continuous batching, a request submitted mid-decode should produce a token
WHILE the earlier one is still generating, not only after it finishes.

Requires the Europa device + firmware + the compiled decode_batch_size=N
artifact; a missing artifact is an error, never a quiet pass.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import time

import pytest

from vllm_axelera.artifact import artifact_root, list_artifacts

logger = logging.getLogger(__name__)

# (model, batch size, context_len, chunk_len), as in test_engine_batch.py: the
# platform resolves the matching artifact out of the artifact root, and
# context_len/chunk_len are pinned via additional_config so the selection stays
# deterministic as more builds show up.
_CASES = [
    ("Qwen/Qwen3-0.6B", 4, 4096, 1024),  # matches the axscript-p1-d4 build on hand
]

# Distinct answers per round, so a stale row or leaked KV surfaces as the
# previous round's answer rather than as a plausible one.
_PROMPTS_ANSWERS = [
    ("The capital of France is", "Paris"),
    ("The capital of Japan is", "Tokyo"),
    ("The capital of Italy is", "Rome"),
    ("The capital of Spain is", "Madrid"),
    ("The capital of Germany is", "Berlin"),
]

_OVERLAP_ROUNDS = 3
# A generous token budget: the second request is submitted once the first emits
# a token, and the first must still have work left for that arrival to count as
# mid-flight.
_MAX_TOKENS = 32
_ROUND_TIMEOUT_S = 300.0


def _compiled_batches(model: str) -> set[int]:
    return {a.pipeline.decode_batch_size for a in list_artifacts() if a.pipeline.repo_id == model}


def _no_artifact(model: str, batch: int) -> FileNotFoundError:
    return FileNotFoundError(
        f"no artifact with compiled batch={batch} for {model} under {artifact_root()}; "
        f"available: {sorted(_compiled_batches(model)) or 'none'}"
    )


async def _drain(engine, request_id: str, prompt: str, params, marks: dict) -> str:
    """Consume one request's stream, timestamping its first and last token.

    Returns the final text. ``marks[request_id]`` gets ``{"first": t, "last":
    t}`` in ``time.perf_counter()`` terms -- the client-side view of when this
    request was actually being served.
    """
    text = ""
    async for out in engine.generate(prompt, params, request_id):
        text = out.outputs[0].text
        if out.outputs[0].token_ids:
            now = time.perf_counter()
            marks.setdefault(request_id, {"first": now})["last"] = now
    return text


async def _overlapping_rounds(model: str, n: int, context_len: int, chunk_len: int) -> list[dict]:
    """`_OVERLAP_ROUNDS` rounds of "submit B while A is running", one engine."""
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=model,
            enforce_eager=True,
            additional_config={
                "batch": n,
                "context_len": context_len,
                "chunk_len": chunk_len,
            },
        )
    )
    params = SamplingParams(temperature=0.0, max_tokens=_MAX_TOKENS)
    rounds: list[dict] = []
    try:
        for r in range(_OVERLAP_ROUNDS):
            first = _PROMPTS_ANSWERS[(2 * r) % len(_PROMPTS_ANSWERS)]
            second = _PROMPTS_ANSWERS[(2 * r + 1) % len(_PROMPTS_ANSWERS)]
            early_id, late_id = f"r{r}.early", f"r{r}.late"
            marks: dict[str, dict] = {}

            early = asyncio.create_task(_drain(engine, early_id, first[0], params, marks))
            # Yield until the device has actually produced a token for `early`;
            # only then is `late` a mid-flight arrival rather than a queued one.
            while early_id not in marks and not early.done():
                await asyncio.sleep(0)
            submitted_at = time.perf_counter()
            late = asyncio.create_task(_drain(engine, late_id, second[0], params, marks))

            early_text, late_text = await asyncio.wait_for(
                asyncio.gather(early, late), timeout=_ROUND_TIMEOUT_S
            )
            rounds.append(
                {
                    "early": (first[0], first[1], early_text),
                    "late": (second[0], second[1], late_text),
                    "submitted_at": submitted_at,
                    "marks": {"early": marks[early_id], "late": marks[late_id]},
                }
            )
    finally:
        # The device is exclusive and the child process holds it until here.
        engine.shutdown()
        gc.collect()
    return rounds


@pytest.mark.parametrize("model, n, context_len, chunk_len", _CASES)
def test_overlapping_requests_are_served_concurrently(
    model: str, n: int, context_len: int, chunk_len: int
):
    """A request sent while another is running joins it, rather than waiting.

    Clients may send whenever they like. With continuous batching, the artifact
    admits the late request into whichever KV-cache row is free and decodes it
    alongside the row(s) already running -- it does not wait for them to finish
    (unlike the old static-batch scheduler, which drained the whole group
    first; see git history for that version of this test).

    Two things must hold, and neither implies the other: both answers are right
    (the serving contract -- joining a running batch must not cost the late
    request its output), and the late request produced its first token WHILE
    the early one was still generating (the admission policy -- if it had
    waited for 'early' to finish, there would be no overlap to observe).
    """
    if n not in _compiled_batches(model):
        raise _no_artifact(model, n)

    rounds = asyncio.run(_overlapping_rounds(model, n, context_len, chunk_len))
    assert len(rounds) == _OVERLAP_ROUNDS

    for r, round_ in enumerate(rounds):
        for which in ("early", "late"):
            prompt, expected, text = round_[which]
            logger.info("[overlap r%d %s] %r -> %r", r, which, prompt, text)
            assert expected.lower() in text.lower(), (
                f"overlap round {r} ({which}) {prompt!r} expected {expected!r}, got {text!r}"
            )

        early_marks, late_marks = round_["marks"]["early"], round_["marks"]["late"]
        assert round_["submitted_at"] < early_marks["last"], (
            f"round {r}: 'late' was submitted after 'early' had already produced "
            f"its last token -- not a mid-flight arrival, so this round proves "
            f"nothing about admission"
        )
        assert late_marks["first"] < early_marks["last"], (
            f"round {r}: 'late' produced its first token "
            f"{late_marks['first'] - early_marks['last']:.3f}s after 'early' "
            f"finished, so the two never overlapped; continuous batching should "
            f"have admitted 'late' into the running decode instead of waiting"
        )
