"""A fake ``axelera.runtime`` that stands in for Europa on a laptop.

It exists so ``vllm_axelera`` can be exercised
end-to-end -- platform -> scheduler -> worker -> model runner -> ``AxeleraRuntime``
-> "device" -- on a machine with no silicon and no ``axelera.runtime`` wheel.
Everything above this module is the real code, unmodified.

The fake device is a *deterministic toy language model*, not a stub returning
zeros, so the tests can predict every token in pure Python:

    next_token = (sum of the token ids the device can see) % vocab_size

"can see" is taken literally from the graph inputs: the fake keeps a KV cache
of *token ids* per physical row (recovered from ``inputs_embeds`` by inverting
the artifact's synthetic embedding table), writes each query's token at the
position ``seq_pos`` says, and sums exactly the cache slots the ``attn_mask``
marks visible. It then emits the embedding row of the target token as the
hidden state, which the host's RMSNorm + tied lm_head turns back into an
argmax at that token (see ``make_artifacts.py``).

So a wrong ``seq_pos``, a mask built for the wrong positions, a chunked prefill
that doesn't thread the cache, or one row leaking into another all change the
generated ids and fail a test. On top of that the fake independently re-derives
the RoPE table and the causal mask from ``seq_pos`` and rejects graph inputs
that disagree (``DeviceContractError``) -- the host-side input construction in
``runtime.py`` is checked against the same contract the real device imposes.

Continuous batching, host-bound rows: there is no shared position and no
left-padding any more. Each of the ``decode_batch_size`` KV-cache rows is
private to whichever sequence occupies it and holds that sequence's own
positions starting at 0 -- a query at cache slot j always means "this
sequence's j'th position", never "the batch's shared write cursor minus a pad
width". The **decode** graph runs every row directly, lane b == row b. The
**prefill** graph is a fixed one-row kernel. A split artifact carries one copy
of it per row, named ``prefill_slot{row}`` by convention with the model_axscript
build (on a real build the same kernels with the cache arguments' pool offsets
on that row); a decode_batch_size=1 build has just ``prefill``. Which physical row a
prefill call targets is simply which of those graphs the host ran -- exactly
the ``run_graph(graph=...)`` primitive the real runtime has always had. The
fake resolves the row from the graph's name.

Context-length buckets: an artifact may carry, per phase, several graphs that
attend a narrower prefix of the (always full-``context_len``) KV cache --
``prefill``/``decode`` for the widest (full) bucket, ``prefill_ctx{C}``/
``decode_ctx{C}`` (and ``prefill_ctx{C}_slot{row}``) for a narrower one. The
fake parses ``(phase, kv_span, row)`` off the graph's name (mirroring
``model_axscript.shared.artifact_contract.parse_graph_name``) and enforces the
bucket as the real device would: a query may not read or write a cache slot
``>= kv_span`` (``kv_span`` is ``context_len`` for the bare names), and the
mask must be exactly that many positions wide.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vllm_axelera.artifact_contract import bucket_graph_name, prefill_slot_graph_name

__all__ = ["Context", "DeviceContractError", "Device", "Connection", "ModelInstance"]


class DeviceContractError(RuntimeError):
    """A graph input violates what the compiled device graph expects."""


_GRAPH_NAME_RE = re.compile(r"(prefill|decode)(?:_ctx(\d+))?(?:_slot(\d+))?$")


def _parse_graph_name(graph: str) -> tuple[str, int | None, int | None] | None:
    """``(phase, kv_span, row)`` a ``prefill``/``decode``-rooted graph name encodes, or
    None for anything else (e.g. ``lm_head``).

    Mirrors ``model_axscript.shared.artifact_contract.parse_graph_name``. ``kv_span`` is
    None for the bare (full-``context_len``) bucket, ``row`` is None for a graph that
    is not a per-cache-row prefill slot.
    """
    m = _GRAPH_NAME_RE.fullmatch(graph)
    if not m:
        return None
    phase, kv_span, row = m.groups()
    return (
        phase,
        (int(kv_span) if kv_span is not None else None),
        (int(row) if row is not None else None),
    )


def _prefill_row(graph: str) -> int | None:
    """The KV-cache row a prefill graph name stands for, or None for a non-prefill graph:
    0 for ``prefill``/``prefill_ctx{C}`` itself, ``r`` for a ``..._slot{r}`` clone."""
    parsed = _parse_graph_name(graph)
    if parsed is None or parsed[0] != "prefill":
        return None
    _, _, row = parsed
    return row if row is not None else 0


def _reference_rope_trig(positions: np.ndarray, head_dim: int, theta: float) -> np.ndarray:
    """sin||cos on the pword axis, (n_positions, 2 * head_dim/2/64, 64).

    Deliberately re-derived here from ``seq_pos`` rather than imported from
    ``vllm_axelera.runtime``: it is the device-side statement of what the tables
    must contain for these positions, so the host's version is checked, not
    trusted.
    """
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    angles = positions[:, None].astype(np.float64) * inv_freq[None, :]
    rope_pw = (head_dim // 2) // 64
    cos = np.cos(angles).astype(np.float32).reshape(positions.size, rope_pw, 64)
    sin = np.sin(angles).astype(np.float32).reshape(positions.size, rope_pw, 64)
    return np.concatenate([sin, cos], axis=1)


# What the fake stores in a slot that a query is not allowed to have written
# (past the real end of the sequence occupying that row). Deliberately NOT 0
# -- the toy LM sums token ids, so a 0 here would make a leaked read contribute
# nothing and the blindness would hide exactly the bug this fake exists to
# catch. Any 0 < value < vocab_size works.
_UNWRITTEN_KV = 1


@dataclass
class _Stats:
    """What the device saw; asserted on by the tests."""

    prefill_calls: int = 0
    decode_calls: int = 0
    queries_seen: int = 0
    # Cache slots a real prefill query could see but which the fake never
    # wrote (past the real end of the chunk still being ingested, or a bug
    # reusing a row without a fresh prefill). Correct masking keeps this at 0;
    # anything above it means some query attended a slot it should not have.
    # Decode rows are excluded (a dead row's own placeholder query at position
    # 0 is an accepted convention, not a bug -- see the module docstring).
    unwritten_slot_reads: int = 0
    # One entry per run_graph call: that call's per-lane base position (a
    # 1-element list for prefill, decode_batch_size-long for decode).
    positions_written: list[list[int]] = field(default_factory=list)
    # One entry per run_graph call: the graph name it ran, so a test can
    # assert which bucket the host picked without inspecting private state.
    graphs_run: list[str] = field(default_factory=list)


class _ModelSpec:
    """The compiled artifact, as the device sees it: graphs + the toy LM's table."""

    def __init__(self, model_json: Path):
        self.model_json = Path(model_json)
        self.artifact_dir = self.model_json.parent
        self.spec = json.loads(self.model_json.read_text())
        pipeline = json.loads((self.artifact_dir / "pipeline.json").read_text())
        self.context_len = int(pipeline["context_len"])
        self.prefill_batch_size = int(pipeline.get("prefill_batch_size", 1))
        self.decode_batch_size = int(
            pipeline.get("decode_batch_size", pipeline.get("batch_size", 1))
        )
        # Everything that ingests a sequence one row at a time: `prefill`/`prefill_ctx{C}`
        # (row 0 of a non-split build) or a split build's per-row `..._slot{row}` copies
        # (see the module docstring).
        self.prefill_graphs = {
            name for name in self.spec["graphs"] if _prefill_row(name) is not None
        }
        # Sorted attended spans this artifact carries graphs for; the last is always
        # context_len (a plain, unbucketed artifact has just the one, itself).
        buckets = pipeline.get("context_buckets")
        self.context_buckets = (
            tuple(sorted({int(b) for b in buckets})) if buckets else (self.context_len,)
        )
        # The prefill ladder, which a build that buckets decode only narrows to
        # [context_len]; absent, it is the decode ladder.
        prefill_buckets = pipeline.get("prefill_context_buckets")
        self.prefill_context_buckets = (
            tuple(sorted({int(b) for b in prefill_buckets}))
            if prefill_buckets
            else self.context_buckets
        )
        # Like a real build, every decode bucket has its decode graph and every (row, prefill
        # bucket) its prefill graph: a split build's per-row `..._slot{row}` copies, or a
        # non-split build's one `prefill`/`prefill_ctx{C}` (which make_artifacts.py mirrors).
        split = self.prefill_batch_size != self.decode_batch_size
        expected = [bucket_graph_name("decode", b, self.context_len) for b in self.context_buckets]
        for bucket in self.prefill_context_buckets:
            if split:
                expected += [
                    prefill_slot_graph_name(row, bucket, self.context_len)
                    for row in range(self.decode_batch_size)
                ]
            else:
                expected.append(bucket_graph_name("prefill", bucket, self.context_len))
        missing = [name for name in expected if name not in self.spec["graphs"]]
        if missing:
            raise DeviceContractError(
                f"artifact for decode buckets {self.context_buckets} and prefill buckets "
                f"{self.prefill_context_buckets} declares no graph for {missing}"
            )
        self.chunk_len = int(pipeline["chunk_len"]) if pipeline.get("chunk_len") else None

        params = np.load(self.artifact_dir / pipeline["host_params"])
        self.embed = params["embed_weight"]  # [vocab, hidden] fp16
        self.head_dim = int(params["head_dim"])
        self.rope_theta = float(params["rope_theta"])
        self.vocab_size, self.hidden = self.embed.shape

        # token id <- embedding row. The rows arrive as the host's fp32 cast of
        # the fp16 table, so the fp16 bit pattern round-trips exactly and can be
        # hashed. (A real device never does this; the fake needs token ids to be
        # a toy LM at all.)
        keys = self.embed.view(np.uint16)
        self._by_row = {hash(keys[t].tobytes()): t for t in range(self.vocab_size)}
        if len(self._by_row) != self.vocab_size:
            raise DeviceContractError("synthetic embedding table has duplicate rows")

    def token_of(self, row: np.ndarray) -> int | None:
        """The token id whose embedding row this is, or None for a zeroed row.

        A zeroed row is how the host says "no real token at this slot" (a lane's
        left pad, or a slot past the end of its prompt). That encoding is
        unambiguous by construction, not by luck: the table's rows are iid
        normal, so none of them is the zero vector, and ``_verify_no_zero_row``
        in make_artifacts.py checks that at build time rather than assuming it.
        """
        if not row.any():
            return None
        key = hash(
            np.ascontiguousarray(row, dtype=np.float32)
            .astype(np.float16)
            .view(np.uint16)
            .tobytes()
        )
        token = self._by_row.get(key)
        if token is None:
            raise DeviceContractError(
                "inputs_embeds row is not a row of the artifact's embedding table; "
                "the host built an embedding the device cannot have been given"
            )
        return token


class ModelInstance:
    """One loaded instance = one KV cache, exactly like the real runtime.

    The cache is physically ``decode_batch_size`` rows; the decode graph
    addresses them directly (lane b == row b) and a prefill graph -- always
    one row wide -- is bound to the physical row its name stands for (see the
    module docstring).
    """

    def __init__(self, model: _ModelSpec):
        self.model = model
        self.stats = _Stats()
        # The KV cache, as token ids (that is all this toy LM needs to keep).
        rows = model.decode_batch_size
        self._tokens = np.zeros((rows, model.context_len), dtype=np.int64)
        self._written = np.zeros((rows, model.context_len), dtype=bool)
        self._released = False

    # --- the seam AxeleraRuntime drives -------------------------------------
    def run_graph(
        self,
        graph: str,
        inputs: list[np.ndarray],
        outputs: list[np.ndarray],
    ) -> None:
        if self._released:
            raise DeviceContractError("run_graph on a released model instance")
        if graph not in self.model.spec["graphs"]:
            raise DeviceContractError(f"model.json declares no graph {graph!r}")
        spec = self.model.spec["graphs"][graph]
        named = self._named(spec["inputs"], inputs)

        embeds = named["inputs_embeds"]
        mask = named["attn_mask"]
        seq_pos = named["seq_pos"]
        call_batch, span = embeds.shape[0], embeds.shape[1]
        positions = self._positions_per_lane(seq_pos, call_batch)

        # This graph's attended bucket -- context_len for the bare names, the
        # named kv_span for a `..._ctx{C}...` one. Every read and write this call
        # makes must stay inside it (a query cannot attend, or a real build
        # never writes, past the prefix its own bucket covers).
        parsed = _parse_graph_name(graph)
        if parsed is None:
            raise DeviceContractError(f"{graph!r} is not a prefill/decode graph name")
        _, kv_span, _ = parsed
        bucket = self.model.context_len if kv_span is None else kv_span

        is_prefill = graph in self.model.prefill_graphs
        if is_prefill:
            if call_batch != 1:
                raise DeviceContractError(
                    f"{graph} graph is compiled batch=1 (one row); got "
                    f"inputs_embeds batch={call_batch}"
                )
            rows = [self._resolve_prefill_row(graph)]
        else:
            if call_batch != self.model.decode_batch_size:
                raise DeviceContractError(
                    f"decode graph is compiled decode_batch_size={self.model.decode_batch_size}; "
                    f"got inputs_embeds batch={call_batch}"
                )
            rows = list(range(call_batch))

        slots_by_lane = [
            np.arange(positions[lane], positions[lane] + span) for lane in range(call_batch)
        ]
        for lane, slots in enumerate(slots_by_lane):
            if slots[-1] >= bucket:
                raise DeviceContractError(
                    f"write of {span} positions at seq_pos={positions[lane]} runs past "
                    f"{graph}'s attended bucket ({bucket} positions)"
                )

        # Mask first: the causal bound it declares is what rope_trig is then
        # checked against.
        visible = self._check_mask(mask, slots_by_lane, call_batch, bucket)
        self._check_rope(named["rope_trig"], slots_by_lane, call_batch)

        # KV write first, then attention: a query attends keys written by its own
        # call (that is what makes an in-chunk causal mask meaningful).
        live = np.zeros((call_batch, span), dtype=bool)  # this call's real query rows
        for lane in range(call_batch):
            row = rows[lane]
            for j, slot in enumerate(slots_by_lane[lane]):
                token = self.model.token_of(embeds[lane, j])
                self._tokens[row, slot] = _UNWRITTEN_KV if token is None else token
                self._written[row, slot] = live[lane, j] = token is not None

        # `visible` is only `bucket` keys wide (the prefix this graph attends);
        # slice the row to match rather than the row's full context_len.
        seen = np.zeros((call_batch, span), dtype=np.int64)
        for lane in range(call_batch):
            row = rows[lane]
            seen[lane] = np.where(visible[lane], self._tokens[row, :bucket][None, :], 0).sum(
                axis=1
            )

        if is_prefill:
            # Decode rows accept a placeholder (dead-row) query as a convention,
            # never a bug -- only the prefill path's own chunking can leave a
            # real live query reading a slot the fake never wrote.
            for lane in range(call_batch):
                row = rows[lane]
                self.stats.unwritten_slot_reads += int(
                    (
                        visible[lane] & ~self._written[row, :bucket][None, :] & live[lane][:, None]
                    ).sum()
                )

        out = outputs[0]
        targets = (seen % self.model.vocab_size).astype(np.int64)
        hidden = self.model.embed[targets].astype(np.float32)  # [call_batch, span, hidden]
        out[...] = hidden.reshape(out.shape)

        self.stats.queries_seen += call_batch * span
        self.stats.positions_written.append([int(p) for p in positions])
        self.stats.graphs_run.append(graph)
        if is_prefill:
            self.stats.prefill_calls += 1
        else:
            self.stats.decode_calls += 1

    def release(self) -> None:
        self._released = True

    # --- contract checks -----------------------------------------------------
    def _named(self, input_specs: list[dict], arrays: list[np.ndarray]) -> dict[str, np.ndarray]:
        if len(arrays) != len(input_specs):
            raise DeviceContractError(f"graph takes {len(input_specs)} inputs, got {len(arrays)}")
        named = {}
        for spec, arr in zip(input_specs, arrays):
            if tuple(arr.shape) != tuple(spec["shape"]):
                raise DeviceContractError(
                    f"input {spec['name']!r}: shape {arr.shape} != compiled {tuple(spec['shape'])}"
                )
            if arr.dtype != np.dtype(spec["dtype"]):
                raise DeviceContractError(
                    f"input {spec['name']!r}: dtype {arr.dtype} != compiled {spec['dtype']}"
                )
            named[spec["name"]] = arr
        return named

    def _positions_per_lane(self, seq_pos: np.ndarray, call_batch: int) -> np.ndarray:
        """Each lane's write/RoPE base position: flat lane b of the lane-packed
        `seq_pos` PWORD(s) -- mirrors axol/core/update_kv_cache.py, which reads
        lane b for batch row b and never looks past the batch.
        """
        flat = seq_pos.reshape(-1)
        if flat.size < call_batch:
            raise DeviceContractError(
                f"seq_pos has {flat.size} lanes, fewer than the call's {call_batch} rows"
            )
        return flat[:call_batch].astype(np.int64)

    def _resolve_prefill_row(self, graph: str) -> int:
        """The physical KV-cache row a prefill graph is bound to.

        `prefill` itself is row 0 (that is where the renderer binds it, split
        build or not); `prefill_slot{r}` is row `r`. On a real build the row is
        baked into the graph's cache-argument offsets; here it is read off the
        name. Rows past the cache are refused, as a real build could never
        declare such a graph (see artifact_contract in the framework).
        """
        row = _prefill_row(graph)
        assert row is not None, graph  # run_graph only asks for prefill graphs
        if row >= self.model.decode_batch_size:
            raise DeviceContractError(
                f"{graph} names row {row}, past decode_batch_size={self.model.decode_batch_size}"
            )
        return row

    def _check_rope(
        self, rope: np.ndarray, slots_by_lane: list[np.ndarray], call_batch: int
    ) -> None:
        """Each lane's RoPE positions must be exactly its own cache slots.

        No left pad any more: a row holds one sequence from position 0, so the
        cache slot IS the RoPE position (unlike the old shared-batch layout,
        where a slot had to be de-padded first).
        """
        for lane in range(call_batch):
            slots = slots_by_lane[lane]
            expected = _reference_rope_trig(slots, self.model.head_dim, self.model.rope_theta)
            if not np.allclose(rope[lane], expected, atol=1e-5):
                raise DeviceContractError(
                    f"rope_trig for lane {lane} does not match positions {slots[0]}..{slots[-1]} "
                    "implied by seq_pos"
                )

    def _check_mask(
        self, mask: np.ndarray, slots_by_lane: list[np.ndarray], call_batch: int, ctx: int
    ) -> np.ndarray:
        """Validate the mask is exactly the causal bound `seq_pos` implies.

        `ctx` is the
        graph's own attended bucket (`context_len` for the bare names, narrower for a
        `..._ctx{C}...` one) -- the mask's own width must match it exactly. Returns
        `visible`, `[call_batch, span, ctx]`.
        """
        if mask.shape[-2] * mask.shape[-1] != ctx:
            raise DeviceContractError(
                f"attn_mask is {mask.shape[-2] * mask.shape[-1]} positions wide, not this "
                f"graph's attended bucket ({ctx})"
            )
        flat = mask.reshape(mask.shape[0], mask.shape[1], mask.shape[2], ctx)
        visible = flat == 0
        keys = np.arange(ctx)
        for lane in range(call_batch):
            slots = slots_by_lane[lane]
            expected = keys[None, :] <= slots[:, None]
            for head in range(flat.shape[1]):
                if not np.array_equal(visible[lane, head], expected):
                    raise DeviceContractError(
                        f"attn_mask (lane {lane}, head {head}) is not the causal mask for "
                        f"cache slots {slots[0]}..{slots[-1]} implied by seq_pos"
                    )
        return visible[:, 0]  # heads are identical; [call_batch, span, ctx]


class Connection:
    def __init__(self, device: Device, num_sub_devices: int):
        self.device = device
        self.num_sub_devices = num_sub_devices
        self.instances: list[ModelInstance] = []
        self._released = False

    def load_model_instance(self, model: _ModelSpec) -> ModelInstance:
        if self._released:
            raise RuntimeError("connection released")
        instance = ModelInstance(model)
        self.instances.append(instance)
        return instance

    def release(self) -> None:
        for instance in self.instances:
            instance.release()
        self._released = True


@dataclass
class Device:
    name: str = "europa-fake-0"


# How many fake devices list_devices() reports. Several, by default: the
# data-parallel path (one engine per device, chosen by DP rank) is only
# exercisable with more than one, and code written for one device keeps using
# devices[0] unchanged.
NUM_DEVICES_ENV = "AXELERA_FAKE_NUM_DEVICES"
_DEFAULT_NUM_DEVICES = 4


class Context:
    """The fake ``axelera.runtime.Context``: one process-wide handle."""

    # Every live context, so a test can assert the engine released the device.
    live: list[Context] = []

    def __init__(self) -> None:
        self.connections: list[Connection] = []
        self.models: list[_ModelSpec] = []
        self.released = False
        num = int(os.environ.get(NUM_DEVICES_ENV, _DEFAULT_NUM_DEVICES))
        self._devices = [Device(f"europa-fake-{i}") for i in range(num)]
        Context.live.append(self)

    def list_devices(self) -> list[Device]:
        return list(self._devices)

    def device_connect(self, device: Device, num_sub_devices: int = 4) -> Connection:
        if self.released:
            raise RuntimeError("context released")
        # Europa is exclusive: two live connections to one device would mean two
        # runtimes silently sharing (and corrupting) one KV cache.
        for held in self.connections:
            if not held._released and held.device.name == device.name:
                raise RuntimeError(f"device {device.name} is already held by a live connection")
        connection = Connection(device, num_sub_devices)
        self.connections.append(connection)
        return connection

    def load_model(self, model_json: str) -> _ModelSpec:
        model = _ModelSpec(Path(model_json))
        self.models.append(model)
        return model

    def release(self) -> None:
        for connection in self.connections:
            connection.release()
        self.released = True
        if self in Context.live:
            Context.live.remove(self)
