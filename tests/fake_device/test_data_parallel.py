"""Data parallelism: independent engines, one fake device each.

Multi-device serving is native vLLM data parallelism: ``--data-parallel-size
K`` runs K EngineCore processes, each owning one device (DP rank i -> device
i) and its own (default V1) scheduler, with vLLM's DP load balancer spreading
requests across ranks by queue depth. There is no plugin-level placement
policy.

Two layers are asserted, against the fake ``axelera.runtime``'s 4 devices:

* The runtime primitive, in-process: ``device_index`` selects the device, two
  runtimes on distinct devices generate independently (isolated KV caches and
  positions), and an index beyond the device count is rejected.

* The engine, end-to-end: ``AsyncLLM`` with ``data_parallel_size=2``.
  AsyncLLM always runs EngineCore in child processes, so this is the one
  test in this suite that leaves the in-process mode: the conftest exports
  PYTHONPATH so the children resolve the fake ``axelera.runtime`` too. The
  toy LM keeps every request exactly checkable, and two ranks generating at
  once shows up as overlapping token timestamps -- proof the two are on
  separate devices (and thus separate KV caches), which one engine alone
  could not produce.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import socket
import time
import urllib.request

import numpy as np
import pytest
from conftest import MODEL, artifact_path, reference_tokens, sample, samples

from vllm_axelera.runtime import AxeleraRuntime

B1 = "qwen3-0.6b-p1-d1-ctx4096-chunk512"

CONTEXT_LEN = 4096
CHUNK_LEN = 512

PROMPT_A = [785, 6722, 315, 9625, 374]  # "The capital of France is"
PROMPT_B = [785, 6722, 315, 6323, 374]  # "The capital of Japan is"

DP_SIZE = 2
DP_PROMPTS = ["The capital of France is", "The capital of Japan is"]
# Long enough that two ranks decoding concurrently must overlap in wall time;
# each token is a zmq round-trip, so this is dozens of milliseconds per rank.
DP_MAX_TOKENS = 48
DP_TIMEOUT_S = 300.0


# --- the runtime primitive: one device per runtime ------------------------------


def test_runtimes_on_distinct_devices_generate_independently():
    """Two runtimes interleaved step-by-step: distinct devices, isolated KV."""
    runtimes = [
        AxeleraRuntime(artifact_path(B1), device_index=0),
        AxeleraRuntime(artifact_path(B1), device_index=1),
    ]
    try:
        names = {rt._connection.device.name for rt in runtimes}
        assert len(names) == 2, f"runtimes share a device: {names}"

        prompts = [PROMPT_A, PROMPT_B]
        expected = [reference_tokens(p, 4) for p in prompts]
        tokens = [int(np.argmax(runtimes[i].prefill_row(prompts[i], row=0))) for i in range(2)]
        assert tokens == [e[0] for e in expected]
        # Interleave the decode steps: a runtime reading the other's KV cache
        # (or a shared position) would change the sums and diverge here.
        for step in range(1, 4):
            tokens = [
                int(np.argmax(runtimes[i].decode([tokens[i]], [len(prompts[i]) + step - 1])[0]))
                for i in range(2)
            ]
            assert tokens == [e[step] for e in expected]
    finally:
        for rt in runtimes:
            rt.close()


def test_device_index_beyond_device_count_is_rejected():
    with pytest.raises(RuntimeError, match="device_index=4"):
        AxeleraRuntime(artifact_path(B1), device_index=4)


# --- choosing devices: additional_config["device_filter"] ------------------------------


@pytest.mark.parametrize(
    ("device_filter", "device_index", "expected"),
    [
        ("europa-fake-2", 0, "europa-fake-2"),  # one device, by name
        ("europa-fake-1,europa-fake-3", 1, "europa-fake-3"),  # the index counts matches only
        ("europa-fake-[23]", 0, "europa-fake-2"),  # a pattern, in the runtime's order
        (None, 1, "europa-fake-1"),  # no filter: every device, as before
    ],
)
def test_device_restricts_the_devices_indexed(device_filter, device_index, expected):
    rt = AxeleraRuntime(artifact_path(B1), device_index=device_index, device_filter=device_filter)
    try:
        assert rt._connection.device.name == expected
        assert rt.device_name == expected
    finally:
        rt.close()


def test_device_matching_nothing_is_rejected():
    with pytest.raises(RuntimeError, match=r"no Axelera device matches device_filter='metis-\*'"):
        AxeleraRuntime(artifact_path(B1), device_filter="metis-*")


def test_device_index_beyond_the_matching_devices_is_rejected():
    with pytest.raises(
        RuntimeError, match="device_index=1 .* matching device_filter='europa-fake-0'"
    ):
        AxeleraRuntime(artifact_path(B1), device_index=1, device_filter="europa-fake-0")


def test_engine_drives_the_device_additional_config_names():
    """additional_config["device_filter"] reaches the runtime the engine connects through."""
    from axelera.runtime import Context
    from vllm import LLM

    before = list(Context.live)
    llm = LLM(
        model=MODEL,
        enforce_eager=True,
        additional_config={
            "batch": 1,
            "context_len": CONTEXT_LEN,
            "chunk_len": CHUNK_LEN,
            "device_filter": "europa-fake-3",
        },
    )
    try:
        names = [
            c.device.name
            for ctx in Context.live
            if not any(ctx is b for b in before)
            for c in ctx.connections
        ]
        assert names == ["europa-fake-3"]
    finally:
        with contextlib.suppress(Exception):
            llm.llm_engine.engine_core.shutdown()
        del llm
        gc.collect()


# --- the engine: two DP ranks serving concurrently ------------------------------


async def _dp_generate(
    prompts: list[str], max_tokens: int, metrics_port: int | None = None
) -> tuple[dict[str, dict], dict[int, str]]:
    """All prompts at once on a dp=2 engine; per-request tokens + timestamps.

    With ``metrics_port``, each rank's device exporter is also read before shutdown, by port.
    """
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=MODEL,
            enforce_eager=True,
            data_parallel_size=DP_SIZE,
            additional_config={
                "batch": 1,
                "context_len": CONTEXT_LEN,
                "chunk_len": CHUNK_LEN,
                **({"device_metrics_port": metrics_port} if metrics_port else {}),
            },
        )
    )
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    results: dict[str, dict] = {}
    scrapes: dict[int, str] = {}

    async def drain(request_id: str, prompt: str) -> None:
        entry: dict = {}
        async for out in engine.generate(prompt, params, request_id):
            entry["prompt_token_ids"] = list(out.prompt_token_ids or [])
            entry["token_ids"] = list(out.outputs[0].token_ids)
            now = time.perf_counter()
            entry.setdefault("first", now)
            entry["last"] = now
        results[request_id] = entry

    try:
        await asyncio.wait_for(
            asyncio.gather(*(drain(f"req{i}", prompt) for i, prompt in enumerate(prompts))),
            timeout=DP_TIMEOUT_S,
        )
        if metrics_port:
            for port in range(metrics_port, metrics_port + DP_SIZE):
                url = f"http://127.0.0.1:{port}/metrics"
                scrapes[port] = urllib.request.urlopen(url, timeout=5).read().decode()
    finally:
        # The children hold the (fake) devices until here.
        engine.shutdown()
    return results, scrapes


def _free_ports(n: int) -> int:
    """A base port with ``n`` free ports above it."""
    while True:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            base = probe.getsockname()[1]
        try:
            for port in range(base, base + n):
                with socket.socket() as s:
                    s.bind(("127.0.0.1", port))
            return base
        except OSError:
            continue


@pytest.fixture(scope="module")
def dp_run() -> tuple[dict[str, dict], dict[int, str], int]:
    """One dp=2 serving run shared by this module's engine tests.

    Starting the two spawned EngineCore children dominates their runtime, so
    the requests are served once, with the metrics exporter on, and each test
    asserts on its own part of the outcome. Returns (results, scrapes, base port).
    """
    with pytest.MonkeyPatch.context() as mp:
        # The conftest pins in-process EngineCore for everything else; DP only
        # exists with engine subprocesses.
        mp.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
        # vLLM forks the EngineCore children by default, and forking this
        # multi-threaded parent aborts on macOS (objc initialize-after-fork).
        # Spawned children re-import from scratch; conftest's PYTHONPATH keeps
        # the fake axelera.runtime on their path.
        mp.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        base = _free_ports(DP_SIZE)
        results, scrapes = asyncio.run(_dp_generate(DP_PROMPTS, DP_MAX_TOKENS, metrics_port=base))
    return results, scrapes, base


def test_dp_ranks_serve_requests_concurrently(dp_run):
    """dp=2, batch=1: both requests are correct and generate at the same time.

    Correctness proves the ranks' KV caches are isolated (each continuation is
    a pure function of its own prompt under the toy LM); the timestamp overlap
    proves the requests really ran on two engines -- one batch=1 engine can
    only serve them back-to-back.
    """
    results, _, _ = dp_run
    assert set(results) == {"req0", "req1"}

    for request_id, entry in results.items():
        expected = reference_tokens(entry["prompt_token_ids"], DP_MAX_TOKENS)
        assert entry["token_ids"] == expected, (
            f"{request_id}: got {entry['token_ids'][:6]}..., expected {expected[:6]}..."
        )

    overlap_start = max(entry["first"] for entry in results.values())
    overlap_end = min(entry["last"] for entry in results.values())
    assert overlap_start < overlap_end, (
        "the two requests never generated concurrently "
        f"(req0 {results['req0']['first']:.3f}..{results['req0']['last']:.3f}, "
        f"req1 {results['req1']['first']:.3f}..{results['req1']['last']:.3f}); "
        "with dp=2 each should have its own engine + device"
    )


def test_dp_engines_export_their_own_metrics(dp_run):
    """dp=2: each engine serves its own counters on port + its rank, labelled with it."""
    _, scrapes, base = dp_run

    prefills = 0
    for rank in range(DP_SIZE):
        got = samples(scrapes[base + rank])
        assert sample("axelera_decode_steps_total", engine=str(rank)) in got
        engines = {dict(labels)["engine"] for _, labels in got if dict(labels).get("engine")}
        assert engines == {str(rank)}, "an engine published the other's series"
        prefills += int(got[sample("axelera_prefill_calls_total", engine=str(rank))])
    assert prefills == len(DP_PROMPTS), "each request is counted once, by the engine that ran it"
