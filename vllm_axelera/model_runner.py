# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.outputs import ModelRunnerOutput

from vllm_axelera import artifact as vllm_artifact
from vllm_axelera import metrics
from vllm_axelera.model import AxeleraModelForCausalLM
from vllm_axelera.observe import Observer
from vllm_axelera.row_executor import RowExecutor
from vllm_axelera.runtime import DEVICE_FILTER_KEY, AxeleraRuntime
from vllm_axelera.sampling import HostSampler

if TYPE_CHECKING:
    from http.server import HTTPServer

    from vllm.config import VllmConfig

logger = init_logger(__name__)


class AxeleraModelRunner:
    """Drives the compiled Europa artifact for the vLLM V1 engine.

    Uses `RowExecutor`, which continuously admits and drains requests over a
    fixed set of `decode_batch_size` KV-cache rows (see its docstring).

    *Data Parallelism* is supported with ``--data-parallel-size K``. Each
    A model runner runs from a pre-compiled artifact, set by the vllm config.

    The KV cache is managed entirely inside the compiled artifact, so vLLM's KV cache interface is unused.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.device = device
        self._runtime: AxeleraRuntime | None = None
        self._model: nn.Module | None = None
        self._executor: RowExecutor | None = None
        self._metrics_server: HTTPServer | None = None

    def _device_index(self) -> int:
        """Which Europa device this engine drives: its data-parallel rank, among the devices
        additional_config["device_filter"] selects (all of them by default).

        vLLM's non-MoE DP path makes every rank an independent engine process
        and resets ``data_parallel_rank`` to 0 in the child, but keeps the
        node-local rank (``data_parallel_rank_local``) and the original global
        rank (``data_parallel_index``). The local rank picks the local device;
        without DP both fall back to 0.
        """
        parallel_config = self.vllm_config.parallel_config
        local_rank = parallel_config.data_parallel_rank_local
        if local_rank is not None:
            return local_rank
        return parallel_config.data_parallel_index

    def load_model(self) -> None:
        # Normally the platform already pinned this in additional_config; artifact.resolve()
        # falls back to searching the artifact root so the runner also works when
        # driven directly (tests).
        artifact = vllm_artifact.resolve(self.vllm_config)
        device_index = self._device_index()
        # additional_config["device_filter"]: which of the runtime's devices this engine may use
        # (names or patterns, see runtime._select_devices); the DP rank then indexes those.
        additional = self.vllm_config.additional_config
        device_filter = additional.get(DEVICE_FILTER_KEY) if isinstance(additional, dict) else None
        logger.info(
            "Loading Axelera artifact %s (model %s) on device %d%s",
            artifact.path,
            self.model_config.model,
            device_index,
            f" of those matching {device_filter!r}" if device_filter else "",
        )
        self._runtime = AxeleraRuntime(
            artifact.path, device_index=device_index, device_filter=device_filter
        )
        self._model = AxeleraModelForCausalLM(self.vllm_config)
        sampler = HostSampler.from_vllm_config(
            self.vllm_config,
            self._runtime.pipeline.decode_batch_size,
            self._runtime.vocab_size,
            self._runtime.pipeline.context_len,
        )
        observer = Observer(self._runtime.pipeline.decode_batch_size)
        self._executor = RowExecutor(self._runtime, sampler, observer)
        parallel = self.vllm_config.parallel_config
        self._metrics_server = metrics.serve(
            observer,
            self.vllm_config.additional_config,
            engine=parallel.data_parallel_index,
            local_rank=parallel.data_parallel_rank_local or 0,
        )
        logger.info(
            "Axelera runtime ready: continuous batching (decode_batch_size=%d) on device %d (%s), "
            "context_len=%d, vocab_size=%d",
            self._runtime.pipeline.decode_batch_size,
            device_index,
            self._runtime.device_name,
            self._runtime.pipeline.context_len,
            self._runtime.vocab_size,
        )

    def get_model(self) -> nn.Module:
        assert self._model is not None, "load_model() must be called first"
        return self._model

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        # Attention-free: the KV cache is not managed by vLLM
        return {}

    def get_supported_tasks(self) -> tuple[str, ...]:
        return ("generate",)

    def execute_model(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        assert self._executor is not None, "load_model() must be called first"
        return self._executor.execute(scheduler_output)

    def close(self) -> None:
        """Release the runtime (and thus the Europa device) on engine shutdown."""
        if self._metrics_server is not None:
            self._metrics_server.shutdown()
            self._metrics_server = None
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None
        self._executor = None
