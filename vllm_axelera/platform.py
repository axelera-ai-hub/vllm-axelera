# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.platforms.interface import Platform, PlatformEnum

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.inputs import EngineInput
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams

logger = init_logger(__name__)


def disable_accelerator_cache_ops() -> None:
    """No-op torch's accelerator cache calls; safe to call repeatedly.

    We are CPU-backed (Europa is driven out-of-band via axelera.runtime), but the
    platform is OOT, so ``current_platform.is_cpu()`` is False and vLLM's
    teardown (``cleanup_dist_env_and_memory`` in
    ``vllm/distributed/parallel_state.py``) calls ``torch.accelerator``'s
    ``empty_cache()`` / ``empty_host_cache()`` for an accelerator that isn't
    there -- raising on a CPU-only host, and segfaulting on macOS, where torch
    reports MPS as the accelerator and the host allocator was never initialized.

    Installed here, at config time, rather than only in ``AxeleraWorker.
    init_device``: that teardown also runs when engine construction fails before
    a worker exists, and a crash there buries the real error.
    """
    import torch

    def _noop(*args, **kwargs) -> None:
        pass

    torch.accelerator.synchronize = _noop
    torch.accelerator.empty_cache = _noop
    # torch >= 2.9 only.
    if hasattr(torch.accelerator, "empty_host_cache"):
        torch.accelerator.empty_host_cache = _noop


class AxeleraPlatform(Platform):
    _enum = PlatformEnum.OOT
    # From torch's perspective the device IS cpu: all torch tensors are host
    # tensors and the Europa AIPU is driven out-of-band via axelera.runtime, not
    # a registered torch backend. device_name must be a torch-parseable device
    # type because the distributed GroupCoordinator builds torch.device(
    # f"{device_name}:{idx}") for OOT platforms. The "axelera" identity lives in
    # the platform class + worker, not the torch device string.
    device_name: str = "cpu"
    device_type: str = "cpu"
    dispatch_key: str = "CPU"
    # Nothing to compile host-side: the forward runs on the Europa graph.
    simple_compile_backend: str = "eager"

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        import os

        disable_accelerator_cache_ops()

        # EngineCore runs in a child process (AsyncLLM, the API server). vLLM
        # forks by default; a fork after torch has spun up its OpenMP pool
        # deadlocks the child in the first matmul (lm_head in prefill). Same
        # override as CpuPlatform.
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

        parallel_config = vllm_config.parallel_config
        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = "vllm_axelera.worker.AxeleraWorker"

        # One engine drives one device. Scale-out across devices is data
        # parallelism (--data-parallel-size K: K engine processes, DP rank i
        # on device i, requests load-balanced by vLLM), which needs nothing
        # from this platform beyond the per-rank device pick in
        # AxeleraModelRunner.
        # We do not yet support tensor or pipeline parallelism
        if parallel_config.world_size > 1:
            raise NotImplementedError(
                "tensor/pipeline parallelism is not supported: a Europa artifact "
                "runs on one device per engine. Scale out with "
                "--data-parallel-size (one engine per device) instead."
            )

        # No torch.compile / cudagraphs: the model forward dispatches to the
        # Europa runtime, not a captured PyTorch graph.
        vllm_config.model_config.enforce_eager = True

        # Which artifact serves this request is normally stated outright, as
        # additional_config["artifact_dir"]; failing that it is the widest-
        # coverage build compiled for --model, within any batch/context_len/
        # chunk_len pins. The env only says where the local
        # artifacts live. Resolve once here and record the choice back into
        # additional_config so the worker loads exactly this one.
        from vllm_axelera.artifact import ARTIFACT_DIR_KEY, PREFILL_BUDGET_KEY, resolve
        from vllm_axelera.graph_inputs import carries_state

        artifact = resolve(vllm_config)
        if isinstance(vllm_config.additional_config, dict):
            vllm_config.additional_config[ARTIFACT_DIR_KEY] = str(artifact.path)

        # The decode graph runs `batch` KV-cache rows together every step, and
        # this engine drives exactly one device, so that's the concurrent-
        # sequence cap. Under data parallelism each DP rank is its own engine
        # with this same config, so nothing here scales with dp_size -- vLLM
        # balances requests across ranks upstream of the scheduler. The
        # compiled batch is authoritative, so this can raise the requested
        # value as well as lower it. Say additional_config["batch"] to select a
        # narrower build instead.
        batch = artifact.pipeline.decode_batch_size
        scheduler_config = vllm_config.scheduler_config
        if scheduler_config.max_num_seqs != batch:
            logger.info(
                "Overriding max_num_seqs %d -> compiled decode_batch_size %d",
                scheduler_config.max_num_seqs,
                batch,
            )
        scheduler_config.max_num_seqs = batch

        # Continuous batching: `RowExecutor` admits a new request into any
        # free KV-cache row as soon as one is free, interleaved with decoding
        # the rows already running -- exactly what the default V1 scheduler
        # already offers, capped at max_num_seqs. A chunked artifact gets that
        # scheduler with chunked prefill kept on (see below).

        # The artifact owns its own KV cache rather than a reusable paged one,
        # so prefix caching (which assumes a paged cache) does not apply.
        vllm_config.cache_config.enable_prefix_caching = False

        # The runtime is stateful; overlapping in-flight steps (async
        # scheduling's batch queue) would race two execute_model calls against
        # the same KV-cache rows. Force the synchronous step path so
        # execute_model returns the sampled output directly.
        scheduler_config.async_scheduling = False

        # Pin the served context to the compiled context_len: decode positions
        # beyond it would overflow the artifact's fixed KV cache.
        context_len = artifact.pipeline.context_len
        model_config = vllm_config.model_config
        if model_config.max_model_len > context_len:
            logger.info(
                "Capping max_model_len %d -> compiled context_len %d",
                model_config.max_model_len,
                context_len,
            )
            model_config.max_model_len = context_len
        # Chunked prefill bounds how long one step (and so every running
        # row's next token) can stall behind admissions: each step decodes
        # every running row, then spends at most `prefill_budget` prompt tokens
        # on prefill, carrying the rest of a long prompt over to later steps.
        # RowExecutor resumes a row's prefill where the last prefill chunk
        # stopped. The budget is whole `chunk_len` graph calls, so every
        # prefill chunk but a prompt's last runs unpadded. An unchunked
        # artifact runs the full prompt in one prefill call.
        #
        # A hybrid model (Qwen3.5's DeltaNet, LFM's short convs) runs every
        # prompt whole in one step instead, as its `chunk_len` calls back to
        # back. Its decode graph advances every row's carried state, so a row
        # whose prompt is only part ingested would have it corrupted by each
        # decode step it sits out, and the graph has no input to hold a row's
        # state. Spreading a prompt over steps needs such an input first.
        chunk_len = artifact.pipeline.chunk_len
        additional = vllm_config.additional_config
        requested = additional.get(PREFILL_BUDGET_KEY) if isinstance(additional, dict) else None
        if chunk_len and carries_state(artifact.pipeline.extra.get("architecture")):
            logger.info(
                "%s carries state besides the KV cache: each prompt is prefilled "
                "whole in one step, as %d-token calls",
                artifact.pipeline.extra.get("architecture"),
                chunk_len,
            )
            if requested is not None:
                logger.warning(
                    "Ignoring %s=%s: a hybrid model cannot spread a prompt over steps",
                    PREFILL_BUDGET_KEY,
                    requested,
                )
            chunk_len = None
        if chunk_len:
            requested = int(requested) if requested is not None else chunk_len
            prefill_budget = max(chunk_len, requested // chunk_len * chunk_len)
            # The step budget is the decode batch plus prefill_budget (whole
            # chunks). With this on, vLLM can split a new request's prompt into
            # pieces that fit the budget. Without it, a prompt longer than the
            # budget is never split, so it never fits and is never served.
            scheduler_config.enable_chunked_prefill = True
            # vLLM's engine core switches chunked prefill off again for a model
            # that reports no KV cache layers, which this plugin does (its cache
            # is on the device); this scheduler switches it back on.
            scheduler_config.scheduler_cls = "vllm_axelera.scheduler.ChunkedPrefillScheduler"
            scheduler_config.long_prefill_token_threshold = prefill_budget
            scheduler_config.max_num_batched_tokens = batch + prefill_budget
        else:
            # The budget fits any prompt whole, so nothing needs splitting, and
            # no decoding row is ever left out of a step.
            prefill_budget = context_len
            scheduler_config.enable_chunked_prefill = False
            scheduler_config.long_prefill_token_threshold = 0
            scheduler_config.max_num_batched_tokens = batch + context_len

        logger.info(
            "AxeleraPlatform configured: artifact=%s, worker_cls=%s, "
            "mode=continuous-batching, max_num_seqs=%d, data_parallel_size=%d, "
            "enforce_eager=True, context_len=%d, prefill_budget=%d",
            artifact.path,
            parallel_config.worker_cls,
            scheduler_config.max_num_seqs,
            parallel_config.data_parallel_size,
            context_len,
            prefill_budget,
        )

    @classmethod
    def validate_request(
        cls,
        processed_inputs: EngineInput,
        params: SamplingParams | PoolingParams,
    ) -> None:
        from vllm.sampling_params import SamplingParams

        from vllm_axelera.sampling import check_supported

        # Runs in the API process before the request reaches the engine, so the
        # ValueError comes back to the caller as a 400.
        if isinstance(params, SamplingParams):
            check_supported(params)

    @classmethod
    def import_kernels(cls) -> None:
        # Platform's default imports vllm._C, which in the CPU wheel is the
        # AVX-512 build and SIGILLs on an AVX2-only host. CpuPlatform picks the
        # _C_AVX2/_C_AVX512 variant by ISA; we are host-tensor CPU, so reuse it.
        from vllm.platforms.cpu import CpuPlatform

        CpuPlatform.import_kernels()

    @classmethod
    def get_attn_backend_cls(cls, *args, **kwargs) -> str:
        # The model is attention-free from vLLM's perspective: attention runs
        # inside the compiled Europa graph, so vLLM never selects an attn backend.
        raise NotImplementedError(
            "AxeleraPlatform models are attention-free; vLLM should not request "
            "an attention backend. Attention runs inside the compiled Europa graph."
        )

    @classmethod
    def num_compute_units(cls, device_id: int = 0) -> int:
        # Asked by vLLM's Triton top-k/top-p kernel (0.34+), which runs on the
        # host CPU through Triton's CPU backend: size its grid as CpuPlatform does.
        import torch

        return torch.get_num_threads()

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        # Host RNGs are seeded by vLLM's set_random_seed; nothing device-side.
        pass

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        # Same as CpuPlatform: every torch tensor is already host memory. Pinning
        # goes through torch's accelerator host allocator, which segfaults on
        # macOS (MPS) -- hit by the sampler's logits processors (logit_bias).
        return False

    @classmethod
    def is_async_output_supported(cls, enforce_eager: bool | None) -> bool:
        return False

    @classmethod
    def inference_mode(cls):
        import torch

        return torch.inference_mode()
