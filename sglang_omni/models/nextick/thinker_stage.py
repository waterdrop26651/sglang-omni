# SPDX-License-Identifier: Apache-2.0
"""NexTick's thinker stage: SGLang's Qwen2 with NexTick's decoding rule, deciding when each window ends."""

from __future__ import annotations

from pathlib import Path

import torch
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.server_args import ServerArgs
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.nextick.bundle import NexTickBundle
from sglang_omni.models.nextick.decision import GRID_SECONDS
from sglang_omni.models.nextick.model_runner import NexTickThinkerModelRunner
from sglang_omni.models.nextick.session_adapter import (
    NexTickDecisionRequestData,
    NexTickThinkerAdapter,
)
from sglang_omni.models.nextick.sglang_model import (
    ARCHITECTURE,
    NexTickThinkerForCausalLM,
)
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.scheduling.engine_factory import (
    SchedulerExtras,
    SGLangGenerationEngineBuilder,
)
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


class NexTickThinkerScheduler(OmniScheduler[NexTickDecisionRequestData]):
    @torch.inference_mode()
    def warm_up_serving_thread(self) -> None:
        """Run one complete decision before the stage starts forwarding its outbox."""
        bridge = self.session_bridge
        assert bridge is not None and not bridge.sessions
        assert isinstance(self.model_runner, NexTickThinkerModelRunner)
        weight = self.model_runner.embed_tokens.weight
        free_tokens = self.token_to_kv_pool_allocator.available_size()
        free_rows = self.req_to_token_pool.available_size()
        identity = SessionIdentity("warmup")
        stages = ("thinker",)
        chunk = TimedChunk(
            "audio", 0, GRID_SECONDS * 1000, 0, b"", format="pcm16", eos=True
        )
        append = SessionOperation("append", identity, stages, chunk)
        payload = StagePayload(
            request_id="nextick-warmup-append",
            request=OmniRequest(
                None, metadata={SESSION_METADATA_KEY: append.to_dict()}
            ),
            data={
                "frames": weight.new_zeros((2, weight.shape[1])),
                "unit_end_seconds": GRID_SECONDS,
                "speech_flags": [False, False],
                "is_last": True,
                # A silent prefill would leave the first decode to compile during a live decision.
                "forced_token_ids": [self.model_runner.bundle.token_ids.pad],
            },
        )
        try:
            bridge.apply_operation(
                StagePayload("nextick-warmup-open", OmniRequest(None), {}),
                SessionOperation("open", identity, stages),
            )
            self.process_input_requests([payload])
            while self.active_session_unit(payload.request_id) is not None:
                batch = self.get_next_batch_to_run()
                self.cur_batch = batch
                if batch is None:
                    break
                else:
                    result = self.run_batch(batch)
                # A failed synchronous batch reports its exception through the outbox.
                if not isinstance(result, GenerationBatchResult):
                    break
                else:
                    self.process_batch_result(batch, result)
                    self.last_batch = batch

            completed = False
            while not self.outbox.empty():
                message = self.outbox.get_nowait()
                if message.type == "error":
                    assert isinstance(message.data, Exception)
                    raise message.data
                elif (
                    message.type == "result"
                    and message.request_id == payload.request_id
                ):
                    completed = True
                else:
                    pass
            if not completed:
                raise RuntimeError("NexTick thinker warmup ended without a decision")
            else:
                pass
        finally:
            try:
                bridge.apply_operation(
                    StagePayload("nextick-warmup-close", OmniRequest(None), {}),
                    SessionOperation("close", identity, stages),
                )
            finally:
                self.cur_batch = None
                self.last_batch = None
                while not self.outbox.empty():
                    self.outbox.get_nowait()
                self.running_batch.filter_batch()
        assert not bridge.sessions and not bridge.units_by_request_id
        assert (
            self.token_to_kv_pool_allocator.available_size() == free_tokens
        ), "NexTick warmup leaked KV tokens"
        assert (
            self.req_to_token_pool.available_size() == free_rows
        ), "NexTick warmup leaked request slots"


class NexTickSchedulerExtras(SchedulerExtras[NexTickDecisionRequestData]):
    session_adapter: NexTickThinkerAdapter


class NexTickThinkerEngineBuilder(
    SGLangGenerationEngineBuilder[NexTickDecisionRequestData]
):
    model_name: str = "NexTick thinker"
    model_arch_override: str = ARCHITECTURE
    context_length: int = CONTEXT_LENGTH
    supports_full_prefill_cuda_graph: bool = True
    adapter: NexTickThinkerAdapter
    tokenizer: PreTrainedTokenizerBase

    def __init__(
        self,
        bundle: NexTickBundle,
        task: str,
        fixed_window_seconds: float | None = None,
        delay_budget_seconds: float | None = None,
    ) -> None:
        self.bundle: NexTickBundle = bundle
        self.task: str = task
        self.fixed_window_seconds: float | None = fixed_window_seconds
        self.delay_budget_seconds: float | None = delay_budget_seconds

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
            fixed_window_seconds=self.fixed_window_seconds,
            delay_budget_seconds=self.delay_budget_seconds,
        )
        return None, None

    def extra_scheduler_kwargs(self) -> NexTickSchedulerExtras:
        return {
            "session_adapter": self.adapter,
            "request_build_max_workers": REQUEST_BUILD_WORKERS,
            "wake_on_admission_ready": True,
        }

    def make_scheduler(
        self,
        *,
        model_worker: ModelWorker,
        tree_cache: BasePrefixCache,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        server_args: ServerArgs,
        model_config: ModelConfig,
        model_runner: ModelRunner[NexTickDecisionRequestData],
        request_builder: None,
        result_adapter: None,
        extra_scheduler_kwargs: SchedulerExtras[NexTickDecisionRequestData],
    ) -> NexTickThinkerScheduler:
        return NexTickThinkerScheduler(
            tp_worker=model_worker,
            tree_cache=tree_cache,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            server_args=server_args,
            model_config=model_config,
            model_runner=model_runner,
            request_builder=request_builder,
            result_adapter=result_adapter,
            **extra_scheduler_kwargs,
        )


def create_thinker(
    model_path: str,
    *,
    task: str,
    fixed_window_seconds: float | None = None,
    delay_budget_seconds: float | None = None,
    dtype: str = "bfloat16",
    device: str | None = None,
    gpu_id: int | None = None,
    server_args_overrides: dict[str, EngineOverrideValue] | None = None,
) -> OmniScheduler[NexTickDecisionRequestData]:
    return NexTickThinkerEngineBuilder(
        NexTickBundle.load(Path(model_path)),
        task,
        fixed_window_seconds=fixed_window_seconds,
        delay_budget_seconds=delay_budget_seconds,
    ).build(
        model_path,
        dtype=dtype,
        device=device,
        gpu_id=gpu_id,
        server_args_overrides=server_args_overrides or {},
    )
