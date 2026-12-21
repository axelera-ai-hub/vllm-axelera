"""The device metrics: what the executor records, and the per-engine exporter."""

from __future__ import annotations

import socket
import urllib.request

from conftest import PROMPTS, finish, new_reqs, sample, samples, step

from vllm_axelera import metrics
from vllm_axelera.observe import Observer, Row


def test_executor_counts_steps(executor):
    executor.execute(new_reqs("req-0", "req-1"))
    executor.execute(step("req-2", decode=("req-0", "req-1")))
    snap = executor.observer.snapshot()
    assert snap.prefill_calls == 3
    assert snap.prefill_tokens == sum(len(PROMPTS[r]) for r in ("req-0", "req-1", "req-2"))
    assert (snap.decode_steps, snap.decode_live_lanes) == (1, 2)


def test_rows_follow_requests(executor):
    executor.execute(new_reqs("req-0", "req-1"))
    executor.execute(finish("req-0"))
    rows = executor.observer.snapshot().rows
    assert [r.live for r in rows] == [False, True, False, False]
    assert rows[1].prompt_len == len(PROMPTS["req-1"])
    assert rows[1].position >= rows[1].prompt_len


def _scrape(observer: Observer, engine: int, local_rank: int) -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        base = probe.getsockname()[1] - local_rank
    config = {metrics.PORT_KEY: base}
    server = metrics.serve(observer, config, engine=engine, local_rank=local_rank)
    assert server is not None
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{base + local_rank}").read().decode()
    finally:
        server.shutdown()


def test_exporter_labels_engine_and_rows():
    observer = Observer(rows=2)
    observer.on_decode(live=1, seconds=0.5)
    observer.set_rows([Row(True, 300, 120), Row()])
    # Global rank 3 is the second engine on its host: port P + 1, label engine="3".
    got = samples(_scrape(observer, engine=3, local_rank=1))
    assert got[sample("axelera_decode_steps_total", engine="3")] == 1
    assert got[sample("axelera_row_live", engine="3", row="0")] == 1
    assert got[sample("axelera_row_live", engine="3", row="1")] == 0
    assert got[sample("axelera_row_position", engine="3", row="0")] == 300
    assert got[sample("axelera_row_prompt_tokens", engine="3", row="0")] == 120


def test_exporter_is_off_without_a_port():
    assert metrics.serve(Observer(rows=1), {}, engine=0, local_rank=0) is None
