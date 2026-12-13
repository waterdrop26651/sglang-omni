# SPDX-License-Identifier: Apache-2.0
"""NexTick's thinker stage: SGLang's Qwen2 with NexTick's decoding rule, deciding when each window ends."""

from __future__ import annotations

from pathlib import Path

import torch
from sglang.srt.models.registry import ModelRegistry
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.nextick.bundle import NexTickBundle
from sglang_omni.models.nextick.model_runner import NexTickThinkerModelRunner
from sglang_omni.models.nextick.session_adapter import NexTickThinkerAdapter
from sglang_omni.models.nextick.sglang_model import (
    ARCHITECTURE,
    NexTickThinkerForCausalLM,
)
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.engine_factory import SGLangGenerationEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import (
    CudaGraphBackend,
    build_default_prefill_cuda_graph_bs,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor

CONTEXT_LENGTH = 16_384
# A decision's extend is its pending <|chunk_eos|>, up to 64 frames and its text input; the system prompt runs eagerly.
PREFILL_GRAPH_MAX_TOKENS = 512
REQUEST_BUILD_WORKERS = 1

EngineOverrideValue = (
    str | int | float | bool | list[int] | list[str] | dict[str, dict[str, int]] | None
)


class NexTickThinkerEngineBuilder(SGLangGenerationEngineBuilder):
    model_name: str = "NexTick thinker"
    model_arch_override: str = ARCHITECTURE
    context_length: int = CONTEXT_LENGTH
    supports_full_prefill_cuda_graph: bool = True
    adapter: NexTickThinkerAdapter
    tokenizer: PreTrainedTokenizerBase

    def __init__(self, bundle: NexTickBundle, task: str) -> None:
        self.bundle: NexTickBundle = bundle
        self.task: str = task

    def resolve_checkpoint(self, model_path: str) -> str:
        return str(self.bundle.llm_dir)

    def generation_defaults(self, *, dtype: str) -> dict[str, EngineOverrideValue]:
        return dict(
            dtype=dtype,
            # The pipeline config sizes this to its sessions plus the retained-KV reserve.
            max_running_requests=2,
            enable_streaming_session=True,
            # The speaking rule runs on the host between steps, so a step cannot be scheduled ahead of its sampling.
            disable_overlap_schedule=True,
            chunked_prefill_size=-1,
            max_prefill_tokens=CONTEXT_LENGTH,
            disable_radix_cache=True,
            enable_mixed_chunk=False,
            page_size=1,
            skip_tokenizer_init=True,
            sampling_backend="pytorch",
            enable_torch_compile=False,
            attention_backend="flashinfer",
            cuda_graph_backend_prefill=(
                CudaGraphBackend.FULL
                if current_platform.is_cuda()
                else CudaGraphBackend.DISABLED
            ),
            cuda_graph_bs_prefill=build_default_prefill_cuda_graph_bs(
                PREFILL_GRAPH_MAX_TOKENS
            ),
        )

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        # Full prefill graphs hold this many requests; SGLang's default with chunking off is one, which sends every batched extend eager.
        graph_config = overrides.get("cuda_graph_config", {})
        prefill_config = graph_config.get("prefill", {})
        overrides["cuda_graph_config"] = {
            **graph_config,
            "prefill": {
                "full_prefill_max_req": overrides["max_running_requests"],
                **prefill_config,
            },
        }

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        ModelRegistry.models[ARCHITECTURE] = NexTickThinkerForCausalLM
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> NexTickThinkerModelRunner:
        return NexTickThinkerModelRunner(model_worker, output_proc, self.bundle)

    def make_adapters(self, model: torch.nn.Module) -> tuple[None, None]:
        self.adapter = NexTickThinkerAdapter(
            self.bundle,
            model.config.vocab_size,
            prompt_ids=self.bundle.prompt_ids[self.task],
            tokenizer=self.tokenizer,
        )
        return None, None

    def extra_scheduler_kwargs(self) -> dict[str, NexTickThinkerAdapter | int | bool]:
        return {
            "session_adapter": self.adapter,
            "request_build_max_workers": REQUEST_BUILD_WORKERS,
            "wake_on_admission_ready": True,
        }


def create_thinker(
    model_path: str,
    *,
    task: str,
    dtype: str = "bfloat16",
    device: str | None = None,
    gpu_id: int | None = None,
    server_args_overrides: dict[str, EngineOverrideValue] | None = None,
) -> OmniScheduler:
    return NexTickThinkerEngineBuilder(
        NexTickBundle.load(Path(model_path)), task
    ).build(
        model_path,
        dtype=dtype,
        device=device,
        gpu_id=gpu_id,
        server_args_overrides=server_args_overrides or {},
    )
