# Copyright Axelera AI, 2025
"""What one engine's RowExecutor has done, for the device metrics exporter."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Row:
    """One KV-cache row: free, or holding a request at `position` of `prompt_len` + generated."""

    live: bool = False
    position: int = 0
    prompt_len: int = 0


@dataclass
class Snapshot:
    decode_steps: int = 0
    decode_seconds: float = 0.0
    # Sum over steps of the rows that held a request; occupancy = live_lanes / (steps * rows).
    decode_live_lanes: int = 0
    prefill_calls: int = 0
    prefill_seconds: float = 0.0
    prefill_tokens: int = 0
    rows: list[Row] = field(default_factory=list)


class Observer:
    """Counters of one engine, written by its scheduler thread and read by the HTTP thread."""

    def __init__(self, rows: int) -> None:
        # Makes a snapshot consistent: one step's counters are never read half-added.
        self._lock = threading.Lock()
        self._snap = Snapshot(rows=[Row()] * rows)

    def on_decode(self, *, live: int, seconds: float) -> None:
        with self._lock:
            s = self._snap
            s.decode_steps += 1
            s.decode_seconds += seconds
            s.decode_live_lanes += live

    def on_prefill(self, *, tokens: int, seconds: float) -> None:
        with self._lock:
            self._snap.prefill_calls += 1
            self._snap.prefill_seconds += seconds
            self._snap.prefill_tokens += tokens

    def set_rows(self, rows: list[Row]) -> None:
        with self._lock:
            self._snap.rows = rows

    def snapshot(self) -> Snapshot:
        with self._lock:
            s = self._snap
            return replace(s, rows=list(s.rows))
