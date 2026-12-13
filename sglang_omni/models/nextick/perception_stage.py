# SPDX-License-Identifier: Apache-2.0
"""Encode ready sessions' 160 ms audio units and pass projected frames to the local thinker."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

import numpy as np
import torch

from sglang_omni.models.nextick.audio import (
    NexTickAudioEncoder,
    NexTickAudioFrontend,
    NexTickAudioStream,
)
from sglang_omni.models.nextick.bundle import NexTickBundle
from sglang_omni.models.nextick.decision import speech_frame_flags
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import ResourceUsage, SessionIdentity
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.session import (
    BatchedSessionHooks,
    SessionAppend,
    SessionScheduler,
)
from sglang_omni.utils.device import resolve_concrete_device

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
PCM16_SAMPLE_BYTES = 2
PCM16_INPUT_SCALE = 32768.0


class NexTickPerceptionHooks(BatchedSessionHooks):
    """Every ready session's 160 ms unit encoded in one batch; per unit its projected frames and speech flags."""

    def __init__(
        self,
        bundle: NexTickBundle,
        frontend: NexTickAudioFrontend,
        gather_window_ms: float,
    ) -> None:
        self.bundle: NexTickBundle = bundle
        self.frontend: NexTickAudioFrontend = frontend
        # Sessions whose units arrive out of phase wait this long to share an encoder batch.
        self.gather_window_ms: float = gather_window_ms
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
        return (
            ResourceUsage()
            if stream is None
            else ResourceUsage(bytes=stream.slot.nbytes)
        )

    def warm_up_serving_thread(self) -> None:
        """Warm the first, steady and final encoder chunks on the scheduler thread."""
        stream = self.frontend.open()
        try:
            chunk_samples = SAMPLE_RATE * self.frontend.audio_encoder.chunk_ms // 1000
            silence = torch.zeros(chunk_samples, dtype=torch.float32)
            for _ in range(2):
                self.frontend.push(stream, silence)
                self.frontend.encode([stream])
            self.frontend.finish(stream)
            self.frontend.encode([stream])
        finally:
            self.frontend.close(stream)

    def append_batch(self, appends: list[SessionAppend]) -> list[StagePayload]:
        streams: list[NexTickAudioStream] = []
        pcm_chunks: list[bytes] = []
        for session_append in appends:
            chunk = session_append.chunk
            if (
                chunk.modality != "audio"
                or chunk.format != "pcm16"
                or not isinstance(chunk.payload, bytes)
            ):
                raise ValueError("NexTick requires mono 16 kHz PCM16 audio")
            elif len(chunk.payload) % PCM16_SAMPLE_BYTES or (
                not chunk.payload and not chunk.eos
            ):
                raise ValueError(
                    "NexTick requires whole PCM16 samples; an empty unit must end the input"
                )
            else:
                streams.append(self.streams[session_append.context.session_identity])
                pcm_chunks.append(chunk.payload)

        sample_chunks: list[torch.Tensor] = []
        nonempty_streams: list[NexTickAudioStream] = []
        nonempty_samples: list[torch.Tensor] = []
        for stream, pcm in zip(streams, pcm_chunks, strict=True):
            samples = torch.from_numpy(
                np.frombuffer(pcm, dtype="<i2").astype(np.float32) / PCM16_INPUT_SCALE
            )
            sample_chunks.append(samples)
            if len(samples):
                nonempty_streams.append(stream)
                nonempty_samples.append(samples)
            else:
                pass
        self.frontend.push_batch(nonempty_streams, nonempty_samples)
        for stream, session_append in zip(streams, appends, strict=True):
            if session_append.chunk.eos:
                self.frontend.finish(stream)
            else:
                pass
        flags = [
            speech_frame_flags(samples, self.bundle.speech_onsets, SAMPLE_RATE)
            for samples in sample_chunks
        ]
        projected_frames = self.frontend.encode(streams)
        payloads = []
        for session_append, stream, frames, speech_flags in zip(
            appends, streams, projected_frames, flags, strict=True
        ):
            payload = session_append.payload
            payload.data = {
                "frames": frames,
                "speech_flags": speech_flags,
                "unit_end_seconds": stream.received_samples / SAMPLE_RATE,
                "is_last": session_append.chunk.eos,
            }
            payloads.append(payload)
        return payloads


class NexTickPerceptionScheduler(SessionScheduler):
    def run_batch(
        self, batch: list[IncomingMessage], loop: asyncio.AbstractEventLoop
    ) -> None:
        try:
            super().run_batch(batch, loop)
        finally:
            # One out-of-phase arrival during each encode can otherwise keep every batch at size one.
            self.is_backlogged = False


def create_perception(
    model_path: str,
    *,
    max_open_sessions: int,
    graph_batch_sizes: list[int],
    gather_window_ms: float,
    device: str | None = None,
    gpu_id: int | None = None,
) -> NexTickPerceptionScheduler:
    bundle_dir = Path(model_path)
    concrete_device = resolve_concrete_device(device, gpu_id)
    started = time.perf_counter()
    audio_encoder = NexTickAudioEncoder(bundle_dir / "audio").to(concrete_device)
    loaded = time.perf_counter()
    frontend = NexTickAudioFrontend(
        audio_encoder,
        capacity_sessions=max_open_sessions,
        graph_backend=(
            current_platform.get_device_graph_backend(torch.device(concrete_device))
            if graph_batch_sizes
            else None
        ),
        graph_batch_sizes=tuple(
            size for size in graph_batch_sizes if size <= max_open_sessions
        ),
        record_encoder_frames=False,
    )
    logger.info(
        f"NexTick encoder loaded in {loaded - started:.1f} s, first and steady graphs for {sorted(frontend.captured_batches)} sessions captured in {time.perf_counter() - loaded:.1f} s"
    )
    hooks = NexTickPerceptionHooks(
        NexTickBundle.load(bundle_dir), frontend, gather_window_ms
    )
    return NexTickPerceptionScheduler(
        hooks, max_open_sessions=max_open_sessions, max_concurrency=1
    )
