# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from vllm_axelera.model_runner import AxeleraModelRunner
from vllm_axelera.platform import disable_accelerator_cache_ops

if TYPE_CHECKING:
    import torch.nn as nn
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
    from vllm.v1.outputs import ModelRunnerOutput

logger = init_logger(__name__)


class AxeleraWorker(WorkerBase):
    """AxeleraWorker: the V1 engine worker for the Europa backend.
    Most of the lgoic lives in ``AxeleraModelRunner``"""

    model_runner: AxeleraModelRunner

    def init_device(self) -> None:
        self.device = torch.device("cpu")

        # Normally already installed by AxeleraPlatform.check_and_update_config;
        # repeated here so a worker driven directly (tests) is equally safe.
        disable_accelerator_cache_ops()

        # Single-process (tp=pp=1) group so any distributed lookups resolve.
        init_worker_distributed_environment(
            self.vllm_config,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
            current_platform.dist_backend,
        )
        set_random_seed(self.model_config.seed)

        self.model_runner = AxeleraModelRunner(self.vllm_config, self.device)

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        if load_dummy_weights:
            raise ValueError("Axelera backend does not support dummy weights.")
        self.model_runner.load_model()

    def get_model(self) -> nn.Module:
        return self.model_runner.get_model()

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return self.model_runner.get_kv_cache_spec()

    def get_supported_tasks(self) -> tuple[str, ...]:
        return self.model_runner.get_supported_tasks()

    def determine_available_memory(self) -> int:
        # Attention-free: the engine won't call this, but keep it well-defined.
        return 0

    def get_cache_block_size_bytes(self) -> int:
        return 0

    def get_supported_kv_cache_layouts(self) -> list[str]:
        # vLLM >= 0.31 asks every worker for its KV cache layouts at engine start-up. The
        # base implementation finds no attention layers in our model and falls back to
        # asking the platform for an attention backend, which AxeleraPlatform refuses. With
        # no backends there is no constraint: report vLLM's default preference instead.
        from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts

        return [layout.name for layout in get_supported_kv_cache_layouts(())]

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        # No paged KV cache to allocate; the artifact owns its own KV.
        return

    def compile_or_warm_up_model(self) -> CompilationTimes:
        # No torch.compile / cudagraph / warmup: forward runs on the Europa graph.
        return CompilationTimes(language_model=0.0, encoder=0.0)

    @torch.inference_mode()
    def execute_model(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        return self.model_runner.execute_model(scheduler_output)

    def shutdown(self) -> None:
        # Engine shutdown reaches here via collective_rpc("shutdown"); release
        # the runtime so the Europa device is freed (a fresh engine, e.g. a
        # differently-batched artifact, can then connect in the same process).
        runner = getattr(self, "model_runner", None)
        if runner is not None:
            runner.close()
