from __future__ import annotations

import json
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np
import torch
from axelera.runtime import Context

from vllm_axelera.artifact_contract import bucket_graph_name, prefill_slot_graph_name
from vllm_axelera.graph_inputs import for_architecture
from vllm_axelera.host_functions import compute_logits, embed_tokens
from vllm_axelera.pipeline import Pipeline
from vllm_axelera.utils import NP_DTYPE

_LM_HEAD_GRAPH_NAME = "lm_head"
_LM_HEAD_INPUT_NAME = "head_hidden"

# additional_config key restricting the devices an engine may use (see _select_devices).
DEVICE_FILTER_KEY = "device_filter"


def _select_devices(devices: list, device_filter: str | None) -> list:
    """The DEVICES (as ``Context.list_devices()`` returns them, in its order) that DEVICE_FILTER
    names: comma-separated device names or shell-style patterns, e.g. ``"metis-0-cc-0"`` or
    ``"metis-*"``. None selects every device. On a host with several kinds of card this is
    what keeps an engine off the ones its artifact was not compiled for."""
    if not device_filter:
        return list(devices)
    patterns = [p.strip() for p in device_filter.split(",") if p.strip()]
    selected = [d for d in devices if any(fnmatchcase(d.name, p) for p in patterns)]
    if not selected:
        raise RuntimeError(
            f"no Axelera device matches device_filter={device_filter!r}; the runtime lists "
            f"{[d.name for d in devices]}"
        )
    return selected


def _prefill_chunks(n_tokens: int, span: int) -> list[tuple[int, int]]:
    """Split an `n_tokens` prompt into the [start, end) ranges ingested by successive prefill
    calls, each at most `span` (the prefill graph's compiled width) tokens long. Every call is
    right-padded to `span`, so the last one takes whatever is left: 1025 tokens at span 512 is
    512 + 512 + 1. That holds for LFM's carried conv window too, which the graph persists from
    however few real rows the call has; `artifact.resolve` refuses an artifact built by a
    compiler that does not.
    """
    return [(s, min(s + span, n_tokens)) for s in range(0, n_tokens, span)]


def _padded_extent(base_pos: int, n_tokens: int, query_len: int) -> int:
    """One past the last cache position a prefill of `n_tokens` tokens at `base_pos`
    touches, counting the last call's right padding: the prompt is run in calls of the
    graph's compiled `query_len`, each padded out to it."""
    return base_pos + -(-n_tokens // query_len) * query_len


class AxeleraRuntime:
    """Wrapper around axelera.runtime for doing jetstream style continuous batching

    One shared KV cache of ``decode_batch_size`` rows per layer (``k_out_L*``/
    ``v_out_L*``). The **decode** graph is compiled at that width and runs every
    row in lockstep (batch index b is row b), each at its own ``seq_pos``.
    A row with nothing to do is simply skipped by its caller.
    A new sequence is ingested by a **prefill** call into
    whichever row the host chooses. The prefill graph is a fixed one-row kernel
    (``prefill_batch_size`` is always 1). A split build (``decode_batch_size`` > 1) carries
    one copy of it per row in the cache, ``prefill_slot{row}``, such that one can prefill
    into an available decode row; a non-split one (p1-d1) has the one row, ingested
    through ``prefill`` itself.

    An artifact may carry several **buckets**: graphs compiled to attend a shorter prefix
    of the (always full-width) KV cache, e.g. 128/256/512/.../context_len. Every call picks
    the narrowest bucket that still covers the positions it needs (`_bucket_for`), so a
    short sequence reads far less K/V per step than one near `context_len`. Buckets only
    narrow what a graph attends: the cache is always allocated for the full `context_len`,
    and its layout and `decode_batch_size` do not depend on which bucket runs. Prefill and
    decode each have their own ladder (`prefill_context_buckets`, `context_buckets`): a
    build that buckets decode only prefills at the full `context_len`.
    """

    def __init__(
        self,
        artifact_dir: str | Path,
        num_sub_devices: int | None = None,
        device_index: int = 0,
        device_filter: str | None = None,
    ):
        # The compiled shape this artifact was frozen at (see `pipeline`), plus
        # the two files its manifest points at: the device graph spec, and the
        # host-side weights.
        self.artifact_dir = Path(artifact_dir)
        self.pipeline = Pipeline.load(self.artifact_dir)
        if self.pipeline.prefill_batch_size != 1:
            raise NotImplementedError(
                f"prefill_batch_size={self.pipeline.prefill_batch_size}: this runtime only "
                "drives one-row prefill graphs (one per decode row); build with "
                "prefill_batch_size=1"
            )

        model_json = self.artifact_dir / self.pipeline.device_model_json
        self._spec = json.loads(model_json.read_text())
        self._graph_inputs = {name: g["inputs"] for name, g in self._spec["graphs"].items()}
        # Prefill and decode each have their own ladder: a build may bucket decode only.
        self._decode_buckets = self.pipeline.context_buckets
        self._prefill_buckets = self.pipeline.prefill_context_buckets
        # Every row is ingested through its own graph, so every (row, prefill bucket) needs
        # one, and every decode bucket needs its own decode graph.
        missing_prefill = [
            self._prefill_graph(row, bucket)
            for bucket in self._prefill_buckets
            for row in range(self.pipeline.decode_batch_size)
            if self._prefill_graph(row, bucket) not in self._graph_inputs
        ]
        missing_decode = [
            self._decode_graph(bucket)
            for bucket in self._decode_buckets
            if self._decode_graph(bucket) not in self._graph_inputs
        ]
        if missing_prefill or missing_decode:
            raise ValueError(
                f"{model_json} is missing {len(missing_prefill)} per-row prefill graph(s) "
                f"for prefill buckets {self._prefill_buckets} and {len(missing_decode)} "
                f"decode graph(s) for decode buckets {self._decode_buckets}, with "
                f"decode_batch_size={self.pipeline.decode_batch_size} (e.g. "
                f"{(missing_prefill + missing_decode)[0]!r}); this runtime ingests each row "
                "through its own graph -- rebuild with a framework version that emits them"
            )
        # we still check that the artifact contains the expected lm_head graph
        self._has_device_lm_head = self.pipeline.has_device_lm_head
        if self._has_device_lm_head and _LM_HEAD_GRAPH_NAME not in self._graph_inputs:
            raise ValueError(
                f"{model_json} pipeline.json declares device_lm_head=true but the compiled "
                f"spec has no {_LM_HEAD_GRAPH_NAME!r} graph"
            )
        # The buckets whose decode graph the artifact also ships with the head fused on. Decided
        # per bucket, as the framework's own decode does: a bucket without one decodes in two
        # calls without costing the others theirs.
        self._fused_buckets = (
            frozenset(
                b
                for b in self._decode_buckets
                if self._decode_graph(b, fused=True) in self._graph_inputs
            )
            if self._has_device_lm_head
            else frozenset()
        )

        hp = np.load(self.artifact_dir / self.pipeline.host_params)
        self._embed_weight = hp["embed_weight"]  # [vocab, hidden] fp16
        self._final_norm_weight = hp["final_norm_weight"].astype(np.float32)
        self._rms_eps = float(hp["rms_eps"])
        # Only a LayerNorm final norm (Domyn-Small) exports a bias.
        self._final_norm_bias = (
            hp["final_norm_bias"].astype(np.float32) if "final_norm_bias" in hp.files else None
        )
        self._num_q_heads = int(hp["num_q_heads"])
        # Everything but the embeddings in a graph's inputs depends on the architecture.
        self._graph_inputs_builder = for_architecture(
            self.pipeline.extra.get("architecture"), hp, context_len=self.pipeline.context_len
        )
        # Whether a row left out of a decode call has its carried state corrupted (see
        # `GraphInputs.carries_state`): `RowExecutor` must then never leave one out.
        self.carries_state = self._graph_inputs_builder.carries_state
        self.vocab_size, self._hidden_size = self._embed_weight.shape

        # Connect to a device and load the compiled artifact.
        self._ctx = Context()
        devices = self._ctx.list_devices()
        if not devices:
            raise RuntimeError("no Axelera device/simulator available")
        devices = _select_devices(devices, device_filter)
        if device_index >= len(devices):
            raise RuntimeError(
                f"device_index={device_index} requested but only "
                f"{len(devices)} Axelera device(s) available"
                + (f" matching device_filter={device_filter!r}" if device_filter else "")
                + " (with data parallelism, DP rank i uses device i, so "
                "--data-parallel-size cannot exceed the device count)"
            )
        self.device_index = device_index
        self.device_name = devices[device_index].name
        self._model = self._ctx.load_model(str(model_json))
        if num_sub_devices is None:
            num_sub_devices = self.pipeline.num_cores
        self._connection = self._ctx.device_connect(
            device=devices[device_index], num_sub_devices=num_sub_devices
        )
        self._instance = self._connection.load_model_instance(self._model)

        # Untied models (Qwen3-8B, Llama-3.1-8B) export a separate lm_head; tied ones
        # reuse the embedding, as the framework's own host head does.
        lm_head = hp["lm_head_weight"] if "lm_head_weight" in hp.files else self._embed_weight
        self._lm_head_w = torch.from_numpy(np.ascontiguousarray(lm_head))  # fp16

    # --- host-side input/output construction --------------------------------------
    def _prefill_inputs(self, ids: list[int], real_len: int, base_pos: int, bucket: int) -> dict:
        """Inputs for one prefill call: `ids` (length `query_len`, the graph's
        compiled query width) written starting at cache position `base_pos`.
        `real_len` (<= query_len) is how many of those positions are real
        prompt tokens rather than zero-padding masked out of attention, and
        `bucket` sizes the causal mask
        """
        query_len = len(ids)
        live = np.zeros((1, query_len), dtype=bool)
        live[0, :real_len] = True
        embeds = embed_tokens(self._embed_weight, np.asarray(ids).reshape(1, query_len), live)
        return self._graph_inputs_builder.prefill(embeds, real_len, base_pos, kv_span=bucket)

    def _decode_inputs(self, ids: list[int], positions: list[int], bucket: int) -> dict:
        """Inputs for one decode call: one token per row, each at its own
        `positions[row]`. A lane that is not advancing still gets a write, so
        its position must be a slot the row can lose: 0 for a free row, the
        current length for a parked one (see `decode`). `bucket` is the
        attended span that covers every lane's position, parked ones included
        (see `_bucket_for`), which sizes the mask -- not necessarily
        `context_len`.
        """
        rows = self.pipeline.decode_batch_size
        embeds = embed_tokens(self._embed_weight, np.asarray(ids).reshape(rows, 1))
        return self._graph_inputs_builder.decode(embeds, positions, kv_span=bucket)

    def _compute_logits_batch(self, device_hidden: np.ndarray, position: int) -> np.ndarray:
        """Final next-token logits for every row, reading each one's hidden
        state at `position`; returns [rows, vocab].

        Goes through the artifact's own device lm_head graph when it has one
        (`pipeline.has_device_lm_head`); otherwise the host RMSNorm+lm_head gemv.
        """
        if self._has_device_lm_head:
            return self._device_lm_head_logits(device_hidden, position)
        return compute_logits(
            device_hidden,
            position,
            self._final_norm_weight,
            self._rms_eps,
            self._lm_head_w,
            self._final_norm_bias,
        )

    def _device_lm_head_logits(self, device_hidden: np.ndarray, position: int) -> np.ndarray:
        """Logits for every row via the artifact's own lm_head graph, one call
        for the single query position asked for."""
        h = np.asarray(device_hidden, dtype=np.float32)
        row = position if position >= 0 else h.shape[1] + position
        hidden_at_position = np.ascontiguousarray(h[:, row : row + 1])
        rows = hidden_at_position.shape[0]
        # One head per stack width: decode's is lm_head, a 1-row prefill's lm_head_b1.
        head = f"{_LM_HEAD_GRAPH_NAME}_b{rows}"
        if head not in self._graph_inputs:
            head = _LM_HEAD_GRAPH_NAME
        out = self._run(head, {_LM_HEAD_INPUT_NAME: hidden_at_position})
        # The device head pads the vocab to whole pwords with zero-weight rows; drop them.
        return np.asarray(out, dtype=np.float32).reshape(rows, -1)[:, : self.vocab_size]

    def _check_row(self, row: int) -> None:
        if not (0 <= row < self.pipeline.decode_batch_size):
            raise ValueError(
                f"row {row} out of range for decode_batch_size={self.pipeline.decode_batch_size}"
            )

    def _check_batch(self, n: int) -> None:
        if n != self.pipeline.decode_batch_size:
            raise ValueError(
                f"this artifact's decode graph is compiled for decode_batch_size={self.pipeline.decode_batch_size}; "
                f"got {n} rows"
            )

    # --- bucket selection ----------------------------------------------------------
    def _bucket_for(self, needed: int) -> int:
        """The narrowest compiled decode bucket that still attends `needed` positions
        (0..needed-1)."""
        for bucket in self._decode_buckets:
            if bucket >= needed:
                return bucket
        raise ValueError(
            f"{needed} positions needed but the widest compiled bucket is "
            f"{self._decode_buckets[-1]} (context_len={self.pipeline.context_len})"
        )

    def _graph_query_len(self, graph: str) -> int:
        """The query width (`inputs_embeds` shape[1]) `graph` was compiled for."""
        for spec in self._graph_inputs[graph]:
            if spec["name"] == "inputs_embeds":
                return int(spec["shape"][1])
        raise KeyError(f"{graph!r} declares no inputs_embeds input")

    def _prefill_plan(self, row: int, base: int, n_tokens: int) -> tuple[str, int, int]:
        """`(graph, query_len, bucket)` for ingesting `n_tokens` tokens into cache
        `row` starting at position `base`.

        Calculates the smallest prefill bucket that covers the last token's position,
        and the query_len the graph was compiled for.
        """
        for bucket in self._prefill_buckets:
            graph = self._prefill_graph(row, bucket)
            query_len = self._graph_query_len(graph)
            if _padded_extent(base, n_tokens, query_len) <= bucket:
                return graph, query_len, bucket
        raise ValueError(
            f"prefill of {n_tokens} tokens at position {base} fits none of the compiled "
            f"prefill buckets {self._prefill_buckets}: a chunk always runs at its graph's full query width, "
            "so the last one's padding runs past even the widest bucket "
            f"(context_len={self.pipeline.context_len})"
        )

    # --- device graph invocation -------------------------------------------------
    def _prefill_graph(self, row: int, bucket: int) -> str:
        """The device graph that ingests a sequence into KV-cache `row`, attending
        `bucket` positions: the bucket's bare prefill graph on a non-split build, whose
        one prefill graph binds every row (here, the one row), else the row's own
        per-row slot copy."""
        if self.pipeline.prefill_batch_size == self.pipeline.decode_batch_size:
            return bucket_graph_name("prefill", bucket, self.pipeline.context_len)
        return prefill_slot_graph_name(row, bucket, self.pipeline.context_len)

    def _decode_graph(self, bucket: int, fused: bool = False) -> str:
        """The decode graph attending `bucket` positions.

        When fused==True, it has the lm_head fused on.
        """
        graph = bucket_graph_name("decode", bucket, self.pipeline.context_len)
        return f"{graph}_{_LM_HEAD_GRAPH_NAME}" if fused else graph

    def _run(self, graph_name: str, named_inputs: dict) -> np.ndarray:
        """Invoke a compiled device graph: a bucket's decode graph
        (`_decode_graph`), a row's prefill graph (`_prefill_graph`), or
        `_LM_HEAD_GRAPH_NAME`.

        `named_inputs` maps graph input name -> array, as built by
        `_prefill_inputs` / `_decode_inputs` / `_device_lm_head_logits`.

        Returns the graph's single output array, as declared by the compiled
        spec.
        """
        inputs_spec = self._graph_inputs[graph_name]
        ordered = []
        for spec in inputs_spec:
            arr = np.ascontiguousarray(named_inputs[spec["name"]], dtype=NP_DTYPE[spec["dtype"]])
            if arr.shape != tuple(spec["shape"]):
                raise ValueError(
                    f"input {spec['name']!r} has shape {arr.shape}, but the "
                    f"compiled graph declares {tuple(spec['shape'])}"
                )
            ordered.append(arr)
        out_spec = self._spec["graphs"][graph_name]["outputs"][0]
        out = np.zeros(tuple(out_spec["shape"]), dtype=NP_DTYPE[out_spec["dtype"]])
        self._instance.run_graph(graph=graph_name, inputs=ordered, outputs=[out])
        return out

    # --- public interface -------------------------------------------------------------
    def reset(self) -> None:
        """Re-zero the persistent KV cache by reloading the model instance."""
        self._instance.release()
        self._instance = self._connection.load_model_instance(self._model)

    def close(self) -> None:
        """Release the context, so the device is freed and another artifact can
        connect in-process.
        """
        self._ctx.release()

    def prefill_row(self, token_ids: list[int], row: int, start_pos: int = 0) -> np.ndarray:
        """Ingest `token_ids` into KV-cache row `row` at positions `start_pos`
        onward: 0 for a fresh sequence, or the row's current length to append
        to what it already holds. Returns next-token logits for the sequence's
        new end, [vocab].

        A row needs no freeing between sequences: a new one prefilled from
        position 0 overwrites the old one's cache as far as it reads it.
        """
        hidden, real_len = self._ingest(token_ids, row, start_pos)
        # prefill is always a single-row batch (prefill_batch_size == 1), so drop
        # that axis to return this one sequence's logits, [vocab].
        return self._compute_logits_batch(hidden, real_len - 1)[0]

    def extend_row(self, token_ids: list[int], row: int, start_pos: int) -> None:
        """`prefill_row` for a prefill chunk that is not the prompt's end: the
        same cache writes, but no logits, since nothing samples from them."""
        self._ingest(token_ids, row, start_pos)

    def _ingest(self, token_ids: list[int], row: int, base: int) -> tuple[np.ndarray, int]:
        """Run `token_ids` through row `row`'s prefill graph at positions
        `base` onward, in graph-width chunks. Returns the last chunk's hidden
        state and how many of its positions are real tokens."""
        self._check_row(row)
        if not token_ids:
            raise ValueError("prefill needs at least one token")
        if base + len(token_ids) > self.pipeline.context_len:
            raise ValueError(
                f"prefill of {len(token_ids)} tokens at position {base} would exceed "
                f"context_len {self.pipeline.context_len}"
            )
        graph, query_len, bucket = self._prefill_plan(row, base, len(token_ids))
        hidden = None
        real_len = query_len
        for start, end in _prefill_chunks(len(token_ids), query_len):
            chunk = token_ids[start:end]
            real_len = len(chunk)
            if real_len < query_len:
                chunk = chunk + [0] * (query_len - real_len)
            hidden = self._run(graph, self._prefill_inputs(chunk, real_len, base + start, bucket))
        assert hidden is not None
        return hidden, real_len

    def decode(self, tokens_by_row: list[int | None], positions: list[int]) -> np.ndarray:
        """Advance rows by one token in a single lockstep decode call.

        `tokens_by_row[row]` is the next token for that row's live sequence,
        written at cache position `positions[row]` (the sequence's current
        length), or `None` for a row that is not advancing this step: free, or
        holding a prompt still being prefilled across steps. The graph writes
        every lane regardless, so a `None` row is fed token 0 at
        `positions[row]`, which must be a slot that row can lose: 0 for a free
        row, and for a part-prefilled one its current length, the slot its next
        prefill chunk overwrites (0 would clobber its first prompt token).

        One bucket covers the call: the narrowest that covers every lane's position.

        Returns next-token logits,
        [decode_batch_size, vocab] (a free row's is meaningless; the caller
        never samples from it).
        """
        self._check_batch(len(tokens_by_row))
        self._check_batch(len(positions))
        ids = [int(t) if t is not None else 0 for t in tokens_by_row]
        bucket = self._bucket_for(max(positions) + 1)
        inputs = self._decode_inputs(ids, positions, bucket)
        if bucket in self._fused_buckets:
            out = self._run(self._decode_graph(bucket, fused=True), inputs)
            # The device head pads the vocab to a multiple of 64 (Domyn's 115272 is not one).
            return np.asarray(out, dtype=np.float32).reshape(len(ids), -1)[:, : self.vocab_size]
        # decode's hidden has one position per row
        return self._compute_logits_batch(self._run(self._decode_graph(bucket), inputs), -1)
