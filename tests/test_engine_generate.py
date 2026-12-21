# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""End-to-end test: the V1 engine drives the Europa artifact via the OOT plugin.

Where ``test_smoke_generate`` exercises the bare AxeleraRuntime primitive, this
drives the full stack -- ``LLM.generate()`` -> EngineCore -> AxeleraPlatform ->
AxeleraWorker -> AxeleraModelRunner -> runtime. Needs a Europa card with the matching
runtime and firmware installed.
"""

from __future__ import annotations

import contextlib
import gc
import os
from contextlib import contextmanager

import pytest

# (model, context_len). The engine is addressed the vLLM way -- by model, not
# by artifact path: the platform resolves the matching artifact out of the
# artifact root (the gitignored artifacts/, holding real builds
# or symlinks to them, unless AXELERA_ARTIFACT_ROOT says otherwise).
# context_len is passed explicitly via additional_config["context_len"] (see
# vllm_axelera.artifact) rather than left to the model's default
# max_model_len, since this prompt is a handful of tokens and pinning a short
# context keeps artifact selection deterministic.
_CASES = [
    ("Qwen/Qwen3-0.6B", 4096),
]
_PROMPT = "The capital of France is"

# Keep EngineCore in-process (no multiprocessing) so debuggers can step into
# it. Forced (not setdefault) since the environment may already export this.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"


def _require_artifact(model: str) -> None:
    from vllm_axelera.artifact import artifact_root, list_artifacts

    if not any(a.pipeline.repo_id == model for a in list_artifacts()):
        raise FileNotFoundError(
            f"no compiled artifact for {model} under {artifact_root()} (build one "
            "with axelera_compiler/scripts/build_llm_artifacts.py, or symlink it)"
        )


@contextmanager
def _engine(model: str, context_len: int):
    """An engine serving `model`; the platform picks the artifact. `context_len`
    pins which compiled context the platform selects for. The device is
    exclusive, so shut the engine down (AxeleraWorker.shutdown -> runtime.close)
    to leave only one live at a time.

    `batch=1` pins the *decode_batch_size=1* artifact: this is the degenerate
    one-row case of `RowExecutor`, and the platform otherwise resolves the
    widest compiled decode batch in the root -- so once a batch=N build sits
    there, omitting the pin would silently serve this one-prompt test through a
    wider artifact instead. Multi-row continuous batching is covered by
    test_engine_batch.py."""
    from vllm import LLM

    _require_artifact(model)
    engine = LLM(
        model=model,
        enforce_eager=True,
        additional_config={"batch": 1, "context_len": context_len},
    )
    try:
        yield engine
    finally:
        with contextlib.suppress(Exception):
            engine.llm_engine.engine_core.shutdown()
        del engine
        gc.collect()


@pytest.mark.parametrize("model, context_len", _CASES)
def test_engine_generates_paris(model: str, context_len: int):
    from vllm import SamplingParams

    with _engine(model, context_len) as llm:
        out = llm.generate(_PROMPT, SamplingParams(temperature=0.0, max_tokens=16))
    text = out[0].outputs[0].text
    print("generated text:", text)
    assert "Paris" in text, f"expected Paris in generated output, got: {text!r}"


@pytest.mark.parametrize("model, context_len", _CASES)
def test_engine_decode_is_stable(model: str, context_len: int):
    from vllm import SamplingParams

    with _engine(model, context_len) as llm:
        out = llm.generate(
            _PROMPT,
            SamplingParams(temperature=0.0, max_tokens=50, ignore_eos=True),
        )
    token_ids = out[0].outputs[0].token_ids
    assert len(token_ids) == 50, f"expected 50 decode steps, got {len(token_ids)}"
