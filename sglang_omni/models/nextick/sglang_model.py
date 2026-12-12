# SPDX-License-Identifier: Apache-2.0
"""Run the NexTick backbone on SGLang's Qwen2 model."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen2 import Qwen2ForCausalLM
from transformers import PretrainedConfig

# The exported bundle folds NexTick's control and window rows into Qwen2's own embedding and LM head.
ARCHITECTURE = "NexTickThinkerForCausalLM"


class NexTickThinkerForCausalLM(nn.Module):
    """NexTick's Qwen2 backbone, taking audio frames as prefill embeddings."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.language_model = Qwen2ForCausalLM(config, quant_config, prefix=prefix)

    @property
    def model(self) -> nn.Module:
        return self.language_model.model

    @property
    def lm_head(self) -> nn.Module:
        return self.language_model.lm_head

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def get_embed_and_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.language_model.get_embed_and_head()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        omni_prefill_rids: list[str] | tuple[str, ...] | None = None,
        **kwargs: object,
    ) -> LogitsProcessorOutput:
        # note (Junnan Li): Request ids are part of the prefill interface; NexTick's prefill does not need them.
        return self.language_model(
            input_ids, positions, forward_batch, input_embeds=input_embeds, **kwargs
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        self.language_model.load_weights(weights)


EntryClass = NexTickThinkerForCausalLM
