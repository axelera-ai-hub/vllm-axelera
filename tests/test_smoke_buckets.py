"""On-device smoke test for an artifact compiled with context buckets.

A bucketed artifact carries one decode graph per attended KV span (e.g.
128/256/.../4096), and one prefill graph per span of its own prefill ladder (the same
spans, or just the full context for a build that buckets decode only); the runtime runs
the narrowest one that covers a call's positions. These tests check, on a real card, that

* a short prompt runs through the narrowest bucket's graphs only and still answers;
* a sequence that outgrows a bucket mid-generation moves up to the next one;
* the narrow graphs compute what the full-context graph does: the positions past a
  bucket are masked out, so attending a prefix must not change the logits beyond the
  noise of a different compiled tiling.

They need a Qwen3-0.6B build compiled with context buckets under the artifact root.
Without one these tests fail, as test_smoke_generate.py does without its artifact.
"""

from collections.abc import Generator, Iterator
from contextlib import contextmanager

import numpy as np
import pytest
from transformers import AutoTokenizer

from vllm_axelera.artifact import Artifact, artifact_root, list_artifacts
from vllm_axelera.runtime import _LM_HEAD_GRAPH_NAME, AxeleraRuntime

MODEL = "Qwen/Qwen3-0.6B"
_PROMPT = "The capital of France is"
# Long enough text to cut a prompt of any length up to a few hundred tokens out of.
_LONG_TEXT = (
    "The history of Paris spans more than two thousand years. Founded by a Celtic tribe "
    "called the Parisii on an island in the Seine, the settlement became the Roman town of "
    "Lutetia, then the seat of the Frankish kings, and by the Middle Ages one of the largest "
    "cities in Europe. Its university drew scholars from across the continent, its cathedral "
    "of Notre-Dame took nearly two centuries to build, and its markets fed a population that "
    "kept growing despite plague, famine and war. In the nineteenth century Baron Haussmann "
    "tore down much of the medieval city to lay out the wide boulevards, parks and sewers "
    "that still shape it today, and the Eiffel Tower, built for the World's Fair of 1889, "
    "became the emblem of the modern city. "
) * 4


def _bucketed_artifact(model: str) -> Artifact:
    for artifact in list_artifacts():
        if artifact.pipeline.repo_id == model and len(artifact.pipeline.context_buckets) > 1:
            return artifact
    raise FileNotFoundError(
        f"no build of {model} compiled with context buckets under {artifact_root()}"
    )


@pytest.fixture(scope="module")
def artifact() -> Artifact:
    return _bucketed_artifact(MODEL)


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL)


@pytest.fixture(scope="module")
def runtime(artifact: Artifact) -> Iterator[AxeleraRuntime]:
    """One runtime for the module: the device is exclusive and loading is slow. Each test
    starts from a re-zeroed cache and the artifact's own bucket ladder."""
    rt = AxeleraRuntime(artifact.path)
    try:
        yield rt
    finally:
        rt.close()


@pytest.fixture
def rt(runtime: AxeleraRuntime) -> AxeleraRuntime:
    runtime.reset()
    runtime._decode_buckets = runtime.pipeline.context_buckets
    runtime._prefill_buckets = runtime.pipeline.prefill_context_buckets
    return runtime


@contextmanager
def _graphs_run(rt: AxeleraRuntime) -> Generator[list[str]]:
    """Record the name of every device graph `rt` invokes inside the block."""
    names: list[str] = []
    run = rt._run

    def recording(graph_name, named_inputs):
        names.append(graph_name)
        return run(graph_name, named_inputs)

    rt._run = recording
    try:
        yield names
    finally:
        del rt._run  # back to the class's method


def _decode_row0(rt: AxeleraRuntime, token: int, position: int) -> np.ndarray:
    """One decode step of the sequence in row 0, writing `token` at cache `position`; the
    other rows are free. Returns row 0's logits, [vocab]."""
    others = rt.pipeline.decode_batch_size - 1
    return rt.decode([token] + [None] * others, [position] + [0] * others)[0]


def _greedy(rt: AxeleraRuntime, ids: list[int], n: int, eos: int | None) -> list[int]:
    logits = rt.prefill_row(ids, row=0)
    out: list[int] = []
    for step in range(n):
        tid = int(np.argmax(logits))
        if tid == eos:
            break
        out.append(tid)
        logits = _decode_row0(rt, tid, len(ids) + step)
    return out


def _teacher_forced_logits(rt: AxeleraRuntime, prompt: list[int], forced: list[int]) -> np.ndarray:
    """Logits after the prompt, then after each of `forced` fed in turn: [len(forced)+1, vocab].
    Feeding fixed tokens keeps two runs on the same path even where their argmax differ."""
    steps = [rt.prefill_row(prompt, row=0)]
    steps += [_decode_row0(rt, t, len(prompt) + i) for i, t in enumerate(forced)]
    return np.stack(steps).astype(np.float32)


def test_short_prompt_runs_in_the_narrowest_bucket(rt, tokenizer):
    narrowest = rt._decode_buckets[0]
    # Prefill has its own ladder, which a build that buckets decode only narrows to the
    # full context; the prompt is ingested through that ladder's narrowest graph.
    narrowest_prefill = rt._prefill_graph(0, rt._prefill_buckets[0])
    ids = tokenizer(_PROMPT).input_ids
    with _graphs_run(rt) as graphs:
        text = tokenizer.decode(
            _greedy(rt, ids, 12, tokenizer.eos_token_id), skip_special_tokens=True
        )
    print(f"generated text: {text!r}; graphs: {graphs}")
    assert "Paris" in text, f"expected Paris in generated output, got: {text!r}"
    # Every call attended only its phase's narrowest span: no graph of a wider bucket ran.
    # The head graphs (`lm_head`, prefill's `lm_head_b1`) attend nothing, so carry no bucket.
    wider = [
        g
        for g in graphs
        if g != narrowest_prefill
        and not (g.startswith("decode") and f"ctx{narrowest}" in g)
        and not g.startswith(_LM_HEAD_GRAPH_NAME)
    ]
    assert not wider, (
        f"a {len(ids)}-token prompt ran wider graphs than {narrowest_prefill} and "
        f"ctx{narrowest}: {wider}"
    )


def test_generation_moves_up_a_bucket_and_matches_the_full_context(rt, tokenizer):
    """A sequence that starts just inside the narrowest bucket and decodes past it must
    switch to the next bucket, and agree with the same sequence run through the
    full-context graphs alone."""
    narrowest, ctx = rt._decode_buckets[0], rt.pipeline.context_len
    ids = tokenizer(_LONG_TEXT).input_ids
    prompt = ids[: narrowest - 8]
    n_new = 24  # crosses the boundary 8 tokens in

    with _graphs_run(rt) as graphs:
        forced = _greedy(rt, prompt, n_new, eos=None)
    # Agreement with the full context below proves nothing if both paths are broken alike;
    # a broken build degenerates into one or two tokens repeated ("一一一一", "/again/again").
    print(f"continuation: {tokenizer.decode(forced)!r}")
    assert len(set(forced)) >= n_new // 2, f"degenerate continuation {tokenizer.decode(forced)!r}"
    decode_buckets = [g for g in graphs if g.startswith("decode")]
    print(f"decode graphs: {sorted(set(decode_buckets))}")
    assert any(f"ctx{narrowest}" in g for g in decode_buckets), decode_buckets
    assert any(f"ctx{narrowest}" not in g for g in decode_buckets), (
        f"decoding past position {narrowest} never left the ctx{narrowest} bucket"
    )

    rt.reset()
    bucketed = _teacher_forced_logits(rt, prompt, forced[:-1])
    rt.reset()
    rt._decode_buckets = rt._prefill_buckets = (ctx,)
    with _graphs_run(rt) as graphs:
        full = _teacher_forced_logits(rt, prompt, forced[:-1])
    assert all("ctx" not in g for g in graphs), f"forced full context still ran {graphs}"

    cos = (bucketed * full).sum(-1) / (
        np.linalg.norm(bucketed, axis=-1) * np.linalg.norm(full, axis=-1)
    )
    agree = (bucketed.argmax(-1) == full.argmax(-1)).mean()
    print(
        f"bucketed vs full context: min cosine {cos.min():.5f}, top-1 agreement {agree:.2%}, "
        f"max |diff| {np.abs(bucketed - full).max():.3g}"
    )
    assert cos.min() > 0.99, f"per-step cosine similarity {np.round(cos, 4).tolist()}"
    assert agree >= 0.9, f"top-1 agreement {agree:.2%}"
