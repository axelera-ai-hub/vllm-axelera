import math
from contextlib import contextmanager

import numpy as np
import pytest
from transformers import AutoTokenizer

from vllm_axelera.artifact import Artifact, artifact_root, list_artifacts
from vllm_axelera.runtime import AxeleraRuntime

# Addressed by model like the engine tests, but driving the bare runtime primitive:
# the artifact serving it is resolved out of the artifact root (the gitignored
# artifacts/, unless AXELERA_ARTIFACT_ROOT says otherwise).
MODELS = ["Qwen/Qwen3-0.6B"]
_PROMPT = "The capital of France is"


def _artifact(model: str) -> Artifact:
    """The unbucketed artifact for `model` (a single, full-context decode bucket): a
    bucketed one in the same root has its own smoke test (test_smoke_buckets.py), and would
    otherwise shadow this one by sorting first."""
    for artifact in list_artifacts():
        if artifact.pipeline.repo_id == model and len(artifact.pipeline.context_buckets) == 1:
            return artifact
    raise FileNotFoundError(
        f"no unbucketed compiled artifact for {model} under {artifact_root()} (build one with "
        "axelera_compiler/scripts/build_llm_artifacts.py, or symlink it)"
    )


@contextmanager
def _load_runtime(artifact: Artifact):
    """The device is exclusive: release it so only one runtime is ever live."""
    rt = AxeleraRuntime(artifact.path)
    try:
        yield rt
    finally:
        rt.close()


def _greedy_generate(runtime, tokenizer, prompt: str, max_new_tokens: int = 12) -> str:
    input_ids = tokenizer(prompt, return_tensors="np").input_ids[0].tolist()
    logits = runtime.prefill_row(input_ids, row=0)
    # Row 0 carries the sequence; the other decode lanes idle at position 0.
    positions = [0] * runtime.pipeline.decode_batch_size
    positions[0] = len(input_ids)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        tid = int(np.argmax(logits))
        if tid == tokenizer.eos_token_id:
            break
        generated.append(tid)
        tokens: list[int | None] = [None] * runtime.pipeline.decode_batch_size
        tokens[0] = tid
        logits = runtime.decode(tokens, positions)[0]
        positions[0] += 1
    return tokenizer.decode(generated, skip_special_tokens=True)


@pytest.mark.parametrize("model", MODELS)
def test_prefill_returns_vocab_logits(model: str):
    artifact = _artifact(model)
    tokenizer = AutoTokenizer.from_pretrained(model)
    input_ids = tokenizer(_PROMPT, return_tensors="np").input_ids[0].tolist()
    with _load_runtime(artifact) as runtime:
        logits = runtime.prefill_row(input_ids, row=0)
        assert logits.shape == (runtime.vocab_size,)
        assert math.isfinite(float(logits.max()))
        assert math.isfinite(float(logits.min()))


@pytest.mark.parametrize("model", MODELS)
def test_generates_coherent_text_on_device(model: str):
    artifact = _artifact(model)
    tokenizer = AutoTokenizer.from_pretrained(model)
    with _load_runtime(artifact) as runtime:
        text = _greedy_generate(runtime, tokenizer, _PROMPT, max_new_tokens=12)
    print("generated text: ", text)
    assert "Paris" in text, f"expected Paris in generated output, got: {text!r}"
