"""`AxeleraPlatform.check_and_update_config`'s scheduler settings, per artifact."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any, cast

import pytest
from artifact_specs import D4
from conftest import artifact_path

from vllm_axelera.artifact import Artifact
from vllm_axelera.platform import AxeleraPlatform


def _configure(monkeypatch, architecture: str | None, **additional) -> SimpleNamespace:
    """Run the platform's config hook against D4 (batch 4, chunk_len 512), declared as
    `architecture`; returns the scheduler config it set."""
    artifact = Artifact.load(artifact_path(D4.name))
    extra = {**artifact.pipeline.extra, "architecture": architecture}
    artifact = dataclasses.replace(
        artifact, pipeline=dataclasses.replace(artifact.pipeline, extra=extra)
    )
    monkeypatch.setattr("vllm_axelera.artifact.resolve", lambda _: artifact)
    # The hook sets this for the engine's child processes; keep it out of the test process.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    scheduler = SimpleNamespace(
        max_num_seqs=256,
        async_scheduling=True,
        enable_chunked_prefill=True,
        long_prefill_token_threshold=0,
        max_num_batched_tokens=8192,
        scheduler_cls="vllm.v1.core.sched.scheduler.Scheduler",
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(worker_cls="auto", world_size=1, data_parallel_size=1),
        model_config=SimpleNamespace(enforce_eager=False, max_model_len=4096),
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        scheduler_config=scheduler,
        additional_config=dict(additional),
    )
    AxeleraPlatform.check_and_update_config(cast(Any, config))
    return scheduler


@pytest.mark.parametrize("architecture", [None, "qwen3", "domyn"])
def test_chunked_artifact_spreads_prompts_over_steps(monkeypatch, architecture):
    scheduler = _configure(monkeypatch, architecture)

    assert scheduler.enable_chunked_prefill
    assert scheduler.scheduler_cls == "vllm_axelera.scheduler.ChunkedPrefillScheduler"
    assert scheduler.long_prefill_token_threshold == 512
    assert scheduler.max_num_batched_tokens == 4 + 512


@pytest.mark.parametrize("architecture", ["qwen3.5", "lfm2", "lfm3"])
def test_hybrid_chunked_artifact_prefills_each_prompt_in_one_step(monkeypatch, architecture):
    """A hybrid model's decode graph would corrupt the carried state of a row left
    part-ingested, so its prompts are not spread over steps: the budget fits any prompt."""
    scheduler = _configure(monkeypatch, architecture, prefill_budget=1024)

    assert not scheduler.enable_chunked_prefill
    assert scheduler.scheduler_cls == "vllm.v1.core.sched.scheduler.Scheduler"
    assert scheduler.long_prefill_token_threshold == 0
    assert scheduler.max_num_batched_tokens == 4 + 4096
