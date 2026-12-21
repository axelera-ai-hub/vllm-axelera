"""Fake-device (no-silicon) test setup: fake device on the path, synthetic artifacts.

Imported by pytest before any test module, so ``axelera.runtime`` resolves to
the fake for everything downstream -- including ``vllm_axelera.register()``,
which only advertises the platform when that import succeeds.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent

# ENVIRONMENT SETUP
# -----------------
# We override the axelera.runtime package here with a fake version
# that instead of interacting with real devices, fakes its behavior
# for testing on machines that do not have Europa cards
sys.path.insert(0, str(HERE / "fakes"))
# The data-parallel test spawns EngineCore child processes (AsyncLLM always
# does); they re-import everything, so the fake must win on their sys.path too.
_fakes = str(HERE / "fakes")
_pythonpath = os.environ.get("PYTHONPATH")
os.environ["PYTHONPATH"] = _fakes if not _pythonpath else f"{_fakes}{os.pathsep}{_pythonpath}"
os.environ.setdefault("AXELERA_ARTIFACT_ROOT", str(HERE / "artifacts"))
# In-process EngineCore: the fake device's state lives in this process, and it
# keeps the whole stack steppable in a debugger. (The data-parallel test
# overrides this per-test: DP only exists with engine subprocesses.)
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
# No HF weight download happens (the runner loads the artifact, not the model),
# but keep the tokenizer/config fetch quiet and offline-friendly once cached.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, str(HERE))
from make_artifacts import REPO_ID, ROOT, VOCAB_SIZE, build_missing  # noqa: E402

MODEL = REPO_ID


# FIXTURES
# -----------------
def artifact_path(name: str) -> Path:
    return ROOT / name


def reference_tokens(prompt_ids: list[int], count: int) -> list[int]:
    """What the toy LM must generate for this prompt.

    The device's rule is ``next = (sum of visible token ids) % vocab_size`` and
    the visible set is the prompt plus everything generated so far, so the whole
    continuation is a pure function of the prompt. A left-padded slot in a batch
    is masked out of the sum.

    So that this reference can actually detect a mask that fails to do that, the
    fake's cache holds token id ``_PAD_KV`` (1) at a pad slot such that it will effect the sum
    and cause a mismatch with the unpadded output.
    """
    history = list(prompt_ids)
    out = []
    for _ in range(count):
        token = sum(history) % VOCAB_SIZE
        out.append(token)
        history.append(token)
    return out


@pytest.fixture(scope="session", autouse=True)
def _artifacts_built():
    # First-run bootstrap: synthesize any missing artifacts (a few seconds,
    # ~110 MB under artifacts/, which is gitignored).
    build_missing()


# ROW EXECUTOR, DRIVEN BY HAND-BUILT SCHEDULER OUTPUTS
# -----------------
from prometheus_client.parser import text_string_to_metric_families  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput  # noqa: E402

from vllm_axelera.row_executor import RowExecutor  # noqa: E402
from vllm_axelera.runtime import AxeleraRuntime  # noqa: E402

D4 = "qwen3-0.6b-p1-d4-ctx4096-chunk512"

PROMPTS = {
    "req-0": [785, 6722, 315, 9625, 374],  # "The capital of France is"
    "req-1": [785, 6722, 315, 6323, 374],  # "... of Japan is"
    "req-2": [785, 6722, 315, 15344, 374],  # "... of Italy is"
    "req-3": [785, 6722, 315, 9625, 6323],  # distinct filler prompt
    "req-4": [785, 6722, 315, 15344, 6323],  # distinct filler prompt
}


@pytest.fixture
def executor():
    runtime = AxeleraRuntime(artifact_path(D4))
    assert runtime.pipeline.decode_batch_size == 4
    yield RowExecutor(runtime)
    runtime.close()


# vLLM >= 0.34 also wants the tokens to prefill, which for a fresh request are its prompt.
_HAS_PREFILL_TOKEN_IDS = "prefill_token_ids" in {
    field.name for field in dataclasses.fields(NewRequestData)
}


def step(
    *new: str,
    decode: tuple[str, ...] = (),
    prefill_chunks: dict[str, int] | None = None,
    prompts: dict[str, list[int]] = PROMPTS,
) -> SchedulerOutput:
    """A scheduler output for one step, shaped like the V1 scheduler's.

    `new` requests are admitted with their whole prompt, or only the first
    `prefill_chunks[req_id]` tokens of it; `decode` requests are running and
    get one decode token; any other `prefill_chunks` entry continues a running request's
    prefill by that many tokens.
    """
    prefill_chunks = dict(prefill_chunks or {})
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=list(prompts[req_id]),
            mm_features=[],
            sampling_params=SamplingParams(temperature=0.0),
            pooling_params=None,
            block_ids=([],),
            num_computed_tokens=0,
            lora_request=None,
            **({"prefill_token_ids": list(prompts[req_id])} if _HAS_PREFILL_TOKEN_IDS else {}),
        )
        for req_id in new
    ]
    num_scheduled = {r: prefill_chunks.pop(r, len(prompts[r])) for r in new}
    num_scheduled.update({r: 1 for r in decode})
    num_scheduled.update(prefill_chunks)
    out.scheduled_cached_reqs.req_ids = [r for r in num_scheduled if r not in new]
    out.num_scheduled_tokens = num_scheduled
    out.total_num_scheduled_tokens = sum(num_scheduled.values())
    return out


def new_reqs(*req_ids: str) -> SchedulerOutput:
    """A scheduler output admitting `req_ids` as new requests this step."""
    return step(*req_ids)


def finish(*req_ids: str) -> SchedulerOutput:
    out = SchedulerOutput.make_empty()
    out.finished_req_ids = set(req_ids)
    return out


def samples(body: str) -> dict[tuple[str, frozenset[tuple[str, str]]], float]:
    """Prometheus exposition text as {(sample name, labels): value}."""
    return {
        (s.name, frozenset(s.labels.items())): s.value
        for family in text_string_to_metric_families(body)
        for s in family.samples
    }


def sample(name: str, **labels: str) -> tuple[str, frozenset[tuple[str, str]]]:
    """The `samples` key of one series."""
    return name, frozenset(labels.items())
