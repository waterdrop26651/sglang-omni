# SPDX-License-Identifier: Apache-2.0
"""NexTick's perception stage: every ready session's 160 ms unit through the streaming audio encoder in one batch.

It imports nothing of SGLang's model registry, whose import of every SGLang model dominates a stage process's startup.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch

from sglang_omni.models.nextick.audio import NexTickAudioEncoder, NexTickAudioFrontend, NexTickAudioStream
from sglang_omni.models.nextick.bundle import NexTickBundle
from sglang_omni.models.nextick.decision import speech_frame_flags
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import ResourceUsage, SessionIdentity
from sglang_omni.scheduling.session import BatchedSessionHooks, SessionAppend, SessionScheduler
from sglang_omni.utils.device import resolve_concrete_device

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
PCM16_SAMPLE_BYTES = 2
PCM16_INPUT_SCALE = 32768.0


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
