# SPDX-License-Identifier: Apache-2.0
"""NexTick's serving stages: the streaming audio encoder and the thinker that decides when its window ends."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
from sglang.srt.models.registry import ModelRegistry
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.nextick.audio import NexTickAudioEncoder, NexTickAudioFrontend, NexTickAudioStream
from sglang_omni.models.nextick.bundle import NexTickBundle
from sglang_omni.models.nextick.decision import speech_frame_flags
from sglang_omni.models.nextick.model_runner import NexTickThinkerModelRunner
from sglang_omni.models.nextick.session_adapter import NexTickThinkerAdapter
from sglang_omni.models.nextick.sglang_model import ARCHITECTURE, NexTickThinkerForCausalLM
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import ResourceUsage, SessionIdentity
from sglang_omni.scheduling.engine_factory import SGLangGenerationEngineBuilder
from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend, build_default_prefill_cuda_graph_bs
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.session import BatchedSessionHooks, SessionAppend, SessionScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.utils.device import resolve_concrete_device

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
PCM16_SAMPLE_BYTES = 2
PCM16_INPUT_SCALE = 32768.0
CONTEXT_LENGTH = 16_384
# A decision's extend is its pending <|chunk_eos|>, up to 64 frames and its text input; the system prompt runs eagerly.
PREFILL_GRAPH_MAX_TOKENS = 512
REQUEST_BUILD_WORKERS = 1

EngineOverrideValue = str | int | float | bool | list[int] | list[str] | dict[str, dict[str, int]] | None


class NexTickPerceptionHooks(BatchedSessionHooks):
    """Every ready session's 160 ms unit encoded in one batch; per unit its projected frames and speech flags."""

    def __init__(self, bundle: NexTickBundle, frontend: NexTickAudioFrontend, gather_window_ms: float) -> None:
        self.bundle = bundle
        self.frontend = frontend
        # Sessions whose units arrive out of phase wait this long to share an encoder batch.
        self.gather_window_ms = gather_window_ms
        self.streams: dict[SessionIdentity, NexTickAudioStream] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.streams[session_identity] = self.frontend.open()

    def close(self, session_identity: SessionIdentity) -> None:
        stream = self.streams.pop(session_identity, None)
        if stream is not None:
            self.frontend.close(stream)
        else:
            pass

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        stream = self.streams.get(session_identity)
        return ResourceUsage() if stream is None else ResourceUsage(bytes=stream.slot.nbytes)

    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        streams, flags = [], []
        for session_append in appends:
            chunk = session_append.chunk
            stream = self.streams[session_append.context.session_identity]
            if chunk.modality != "audio" or chunk.format != "pcm16" or not isinstance(chunk.payload, bytes):
                raise ValueError("NexTick requires mono 16 kHz PCM16 audio")
            elif len(chunk.payload) % PCM16_SAMPLE_BYTES or (not chunk.payload and not chunk.eos):
                raise ValueError("NexTick requires whole PCM16 samples; an empty unit must end the input")
            else:
                pass
            samples = torch.from_numpy(np.frombuffer(chunk.payload, dtype="<i2").astype(np.float32) / PCM16_INPUT_SCALE)
            if len(samples):
                self.frontend.push(stream, samples)
            else:
                pass
            if chunk.eos:
                self.frontend.finish(stream)
            else:
                pass
            streams.append(stream)
            flags.append(speech_frame_flags(samples, self.bundle.speech_onsets, SAMPLE_RATE))
        projected_frames = self.frontend.encode(streams)
        payloads = []
        for session_append, stream, frames, speech_flags in zip(appends, streams, projected_frames, flags, strict=True):
            payload = session_append.payload
            payload.data = {
                "frames": frames.cpu(),
                "speech_flags": speech_flags,
                "unit_end_seconds": stream.received_samples / SAMPLE_RATE,
                "is_last": session_append.chunk.eos,
            }
            payloads.append(payload)
        return payloads


def create_perception(
    model_path: str,
    *,
    max_open_sessions: int,
    graph_batch_sizes: list[int],
    gather_window_ms: float,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    bundle_dir = Path(model_path)
    concrete_device = resolve_concrete_device(device, gpu_id)
    started = time.perf_counter()
    audio_encoder = NexTickAudioEncoder(bundle_dir / "audio").to(concrete_device)
    loaded = time.perf_counter()
    frontend = NexTickAudioFrontend(
        audio_encoder,
        capacity_sessions=max_open_sessions,
        graph_backend=current_platform.get_device_graph_backend(torch.device(concrete_device)) if graph_batch_sizes else None,
        graph_batch_sizes=tuple(size for size in graph_batch_sizes if size <= max_open_sessions),
    )
    logger.info(
        f"NexTick audio encoder loaded in {loaded - started:.1f} s, graphs for {sorted(frontend.captured_batches)} sessions captured in {time.perf_counter() - loaded:.1f} s"
    )
    hooks = NexTickPerceptionHooks(NexTickBundle.load(bundle_dir), frontend, gather_window_ms)
    return SessionScheduler(hooks, max_open_sessions=max_open_sessions, max_concurrency=1)


class NexTickThinkerEngineBuilder(SGLangGenerationEngineBuilder):
    model_name: str = "NexTick thinker"
    model_arch_override: str = ARCHITECTURE
    context_length: int = CONTEXT_LENGTH
    supports_full_prefill_cuda_graph = True
    adapter: NexTickThinkerAdapter
    tokenizer: PreTrainedTokenizerBase

    def __init__(self, bundle: NexTickBundle, task: str) -> None:
        self.bundle = bundle
        self.task = task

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
            cuda_graph_backend_prefill=CudaGraphBackend.FULL if current_platform.is_cuda() else CudaGraphBackend.DISABLED,
            cuda_graph_bs_prefill=build_default_prefill_cuda_graph_bs(PREFILL_GRAPH_MAX_TOKENS),
        )

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        # Full prefill graphs hold this many requests; SGLang's default with chunking off is one, which sends every batched extend eager.
        graph_config = overrides.get("cuda_graph_config", {})
        prefill_config = graph_config.get("prefill", {})
        overrides["cuda_graph_config"] = {
            **graph_config,
            "prefill": {"full_prefill_max_req": overrides["max_running_requests"], **prefill_config},
        }

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        ModelRegistry.models[ARCHITECTURE] = NexTickThinkerForCausalLM
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)

    def make_model_runner(self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor) -> NexTickThinkerModelRunner:
        return NexTickThinkerModelRunner(model_worker, output_proc, self.bundle)

    def make_adapters(self, model: torch.nn.Module) -> tuple[None, None]:
        self.adapter = NexTickThinkerAdapter(
            self.bundle, model.config.vocab_size, prompt_ids=self.bundle.prompt_ids[self.task], tokenizer=self.tokenizer
        )
        return None, None

    def extra_scheduler_kwargs(self) -> dict[str, NexTickThinkerAdapter | int]:
        return {"session_adapter": self.adapter, "request_build_max_workers": REQUEST_BUILD_WORKERS}


def create_thinker(
    model_path: str,
    *,
    task: str,
    dtype: str = "bfloat16",
    device: str | None = None,
    gpu_id: int | None = None,
    server_args_overrides: dict[str, EngineOverrideValue] | None = None,
) -> OmniScheduler:
    return NexTickThinkerEngineBuilder(NexTickBundle.load(Path(model_path)), task).build(
        model_path, dtype=dtype, device=device, gpu_id=gpu_id, server_args_overrides=server_args_overrides or {}
    )
