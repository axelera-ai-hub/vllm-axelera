# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Out-of-tree vLLM backend for the Axelera Europa AIPU.

The `alto` compiled-artifact runtime owns its KV cache and runs prefill/decode
graphs on Europa, with embedding/lm_head/sampling on the host. vLLM consumes it
through a custom platform + worker (this package), bypassing paged attention via
`is_attention_free`.
"""

import os


def _runtime_available() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("axelera.runtime") is not None
    except ModuleNotFoundError:
        # Raised instead of returning None when the `axelera` parent package
        # isn't importable at all (e.g. axelera-runtime was never installed).
        return False


def register() -> str | None:
    """vLLM `vllm.platform_plugins` entry point.

    Returns the AxeleraPlatform class path when the Axelera runtime is importable,
    else None so vLLM can fall back to another platform.
    """
    if not _runtime_available():
        return None
    # Sampling runs on the host CPU. vLLM's CPU build ships Triton's CPU backend
    # and uses it for top-k/top-p (~5x faster than its torch fallback), but
    # Triton prefers any GPU driver it finds: on a host that also has an NVIDIA
    # driver installed, the first top-k/top-p request then fails with "Torch not
    # compiled with CUDA enabled". Pin Triton to the CPU unless the user chose.
    os.environ.setdefault("TRITON_DEFAULT_BACKEND", "cpu")
    return "vllm_axelera.platform.AxeleraPlatform"


# Architectures served by the attention-free Europa backend: those with a host input builder
# in graph_inputs.
_ARCHITECTURES = (
    "Qwen3ForCausalLM",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5ForCausalLM",
    "LlamaForCausalLM",
    "Lfm2ForCausalLM",
    "Lfm3ForCausalLM",
    "DomynEdgeForCausalLM",
    # Domyn-Small is a Nemotron checkpoint.
    "NemotronForCausalLM",
)


def register_model() -> None:
    """vLLM `vllm.general_plugins` entry point.

    Maps the target architectures to the attention-free Axelera marker model so
    `model_config.is_attention_free` is True (skips paged KV). Only registers
    when the Axelera runtime is importable, so this is inert on non-Europa hosts.
    """
    if not _runtime_available():
        return
    from vllm import ModelRegistry

    for arch in _ARCHITECTURES:
        ModelRegistry.register_model(arch, "vllm_axelera.model:AxeleraModelForCausalLM")
