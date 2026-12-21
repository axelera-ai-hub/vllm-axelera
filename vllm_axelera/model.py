# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_UNREACHABLE = (
    "AxeleraModelForCausalLM is a registry marker only; inference runs on the "
    "Europa artifact via AxeleraModelRunner, not through this module."
)


class AxeleraModelForCausalLM(nn.Module):
    """A config marker for vLLM's model registry.

    vLLM never runs this module's forward pass — the compiled Europa artifact does
    (driven by AxeleraModelRunner via the AxeleraRuntime primitive). This class
    exists only so that:

    - ``model_config.is_attention_free`` is True, tells vllm not to manage KV cache
    - the registry classifies the architecture as a *text-generation* model, which
      requires structurally matching ``VllmModelForTextGeneration``: an
      ``__init__(vllm_config, prefix)`` plus ``embed_input_ids`` / ``forward`` /
      ``compute_logits``. The method bodies are intentionally unreachable.
    """

    # Attention runs inside the compiled Europa graph, so from vLLM's view the
    # model is attention-free (no paged KV cache; zero kv-cache groups).
    is_attention_free: bool = True

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config: VllmConfig = vllm_config

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(_UNREACHABLE)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(_UNREACHABLE)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(_UNREACHABLE)
