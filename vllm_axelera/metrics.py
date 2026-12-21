# Copyright Axelera AI, 2025
"""Prometheus exporter for what only the device path knows, one per engine.

vLLM's own /metrics lives in the API server process and cannot see the EngineCore, and vLLM
has no channel for a plugin's stats, so each engine exports its own -- the dcgm-exporter
pattern -- on ``device_metrics_port + local rank``, the same ports on every host. Every series
carries an ``engine`` label, the global data-parallel rank.
"""

from __future__ import annotations

from dataclasses import asdict
from http.server import HTTPServer

from prometheus_client import CollectorRegistry, start_http_server
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

from vllm_axelera.observe import Observer

# additional_config keys; the exporter is off unless the port is given.
PORT_KEY = "device_metrics_port"
HOST_KEY = "device_metrics_host"

_COUNTERS = {
    "decode_steps": "Lockstep decode calls.",
    "decode_seconds": "Wall time in decode calls.",
    "decode_live_lanes": "Rows holding a request, summed over decode calls.",
    "prefill_calls": "Prompt prefill calls.",
    "prefill_seconds": "Wall time in prefill calls.",
    "prefill_tokens": "Prompt tokens prefilled.",
}


class _Collector:
    def __init__(self, observer: Observer, engine: int) -> None:
        self._observer = observer
        self._engine = str(engine)

    def collect(self):
        snap = self._observer.snapshot()
        values = asdict(snap)
        e = [self._engine]
        for name, doc in _COUNTERS.items():
            family = CounterMetricFamily(f"axelera_{name}", doc, labels=["engine"])
            family.add_metric(e, values[name])
            yield family

        for name, doc, value in (
            ("row_live", "1 when the KV-cache row holds a request.", lambda r: int(r.live)),
            ("row_position", "Tokens the row holds: prompt plus generated.", lambda r: r.position),
            ("row_prompt_tokens", "Prompt length of the row's request.", lambda r: r.prompt_len),
        ):
            family = GaugeMetricFamily(f"axelera_{name}", doc, labels=["engine", "row"])
            for i, row in enumerate(snap.rows):
                family.add_metric([*e, str(i)], value(row))
            yield family


def serve(
    observer: Observer, config: object, *, engine: int, local_rank: int
) -> HTTPServer | None:
    """Serve this engine's observer if ``config`` (vLLM's additional_config) names a port.

    ``engine`` is the global data-parallel rank, the label; ``local_rank`` offsets the port.
    The caller shuts the server down.
    """
    if not isinstance(config, dict) or PORT_KEY not in config:
        return None
    registry = CollectorRegistry()
    registry.register(_Collector(observer, engine))
    host = config.get(HOST_KEY, "127.0.0.1")
    server, _ = start_http_server(int(config[PORT_KEY]) + local_rank, addr=host, registry=registry)
    return server
