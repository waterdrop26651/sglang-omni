# SPDX-License-Identifier: Apache-2.0
"""NexTick realtime text decisions or one audio and text response per spoken turn."""

from __future__ import annotations

from collections.abc import Iterable

from sglang_omni.client.client import Client
from sglang_omni.models.nextick.config import (
    NexTickPipelineConfig,
    NexTickSpeechPipelineConfig,
)
from sglang_omni.models.nextick.session_adapter import DECISION_FORMAT
from sglang_omni.models.nextick.talker_spec import OUTPUT_SAMPLE_RATE
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import OutputChunk, SessionIdentity, SessionLimits
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    OutputEvent,
    PluginChunk,
    ResponseFinished,
    ResponseStarted,
    ResponseStatus,
    TextDelta,
    TextFinished,
)
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import Capabilities, RuntimeLimits

SAMPLE_RATE = 16_000
# The encoder's chunk and NexTick's window grid.
NATIVE_UNIT_MS = 160


class NexTickOutput:
    """One response per session; each decision adds its text and a decision record clients can check against a replay."""

    def __init__(self) -> None:
        self.session_identity: SessionIdentity | None = None
        self.response_id: str | None = None
        self.transcript = ""

    def __call__(self, output: OutputChunk) -> Iterable[OutputEvent]:
        payload = output.payload
        if not isinstance(payload, dict):
            raise ValueError("invalid NexTick terminal payload")
        else:
            pass
        if self.session_identity != output.session_identity or self.response_id is None:
            self.session_identity = output.session_identity
            self.response_id = (
                f"{output.session_identity.id}-o{output.session_identity.open_index}"
            )
            self.transcript = ""
            yield ResponseStarted(self.response_id)
        else:
            pass
        response_id, item_id = self.response_id, self.response_id + "-item"
        if "token_ids" in payload:
            text = payload["text"]
            if text:
                self.transcript += text
                yield TextDelta(response_id, item_id, text)
            else:
                pass
            steps = payload["steps"]
            yield PluginChunk(
                response_id=response_id,
                modality="text",
                format=DECISION_FORMAT,
                t_start_ms=output.t_start_ms,
                duration_ms=output.duration_ms,
                payload={
                    "decision_end_seconds": payload["decision_end_seconds"],
                    "token_ids": payload["token_ids"],
                    "is_capped": payload["is_capped"],
                    "window_seconds": payload["window_seconds"],
                    "window_probabilities": payload["window_probabilities"],
                    "eos_probabilities": [step["eos_probability"] for step in steps],
                },
            )
        else:
            pass
        if output.eos:
            yield TextFinished(response_id, item_id, self.transcript)
            yield ResponseFinished(
                response_id=response_id,
                item_id=item_id,
                text=self.transcript,
                has_audio=False,
                status="completed",
                reason="audio_end",
            )
            self.response_id = None
        else:
            pass


class NexTickVoiceOutput:
    """Turn native voice chunks into a single response, including delayed vocoder audio."""

    def __init__(self) -> None:
        self.response_id: str | None = None
        self.serial: int = 0
        self.transcript: str = ""
        self.has_audio: bool = False

    def __call__(self, output: OutputChunk) -> list[OutputEvent]:
        payload = output.payload
        if output.modality != "voice":
            return []
        elif not isinstance(payload, dict):
            raise ValueError("Invalid NexTick voice payload")
        else:
            text, pcm = payload["text"], payload["pcm"]
        if not isinstance(text, str) or not isinstance(pcm, bytes) or len(pcm) % 2:
            raise ValueError("NexTick voice expects text and PCM16 bytes")
        else:
            events: list[OutputEvent] = []
        if self.response_id is None:
            if not text and not pcm:
                return []
            else:
                identity = output.session_identity
                self.response_id = (
                    f"{identity.id}-o{identity.open_index}-response-{self.serial}"
                )
                self.serial += 1
                events.append(ResponseStarted(self.response_id))
        else:
            pass
        response_id = self.response_id
        item_id = response_id + "-item"
        if text:
            self.transcript += text
            events.append(TextDelta(response_id, item_id, text))
        else:
            pass
        if pcm:
            self.has_audio = True
            events.append(AudioDelta(response_id, item_id, pcm))
        else:
            pass
        if payload["end_of_turn"] or output.eos or payload["is_speech_cut"]:
            events.append(TextFinished(response_id, item_id, self.transcript))
            if self.has_audio:
                events.append(AudioFinished(response_id, item_id))
            else:
                pass
            if payload["is_speech_cut"] and output.eos:
                status: ResponseStatus = "incomplete"
                reason = "input_end"
            elif payload["is_speech_cut"]:
                status, reason = "cancelled", "interrupted"
            else:
                status, reason = "completed", "stop"
            events.append(
                ResponseFinished(
                    response_id,
                    item_id,
                    self.transcript,
                    self.has_audio,
                    status,
                    reason,
                )
            )
            self.response_id = None
            self.transcript = ""
            self.has_audio = False
        else:
            pass
        return events


def make_adapter(
    client: Client, limits: SessionLimits, *, speech: bool = False
) -> CoordinatorAdapter:
    def request(config: SessionConfiguration) -> OmniRequest:
        if config.get("instructions"):
            return OmniRequest(inputs={"instructions": config["instructions"]})
        else:
            return OmniRequest(inputs=None)

    return CoordinatorAdapter(
        client,
        request_builder=request,
        output_converter=NexTickVoiceOutput() if speech else NexTickOutput(),
        input_sample_rate_hz=SAMPLE_RATE,
        atomic_consumption=True,
        limits=limits,
    )


def deployment(
    client: Client, pipeline_config: NexTickPipelineConfig
) -> RealtimeDeployment:
    limits = SessionLimits()
    speech = isinstance(pipeline_config, NexTickSpeechPipelineConfig)
    return RealtimeDeployment(
        Capabilities(
            interaction="native",
            input_sample_rate_hz=SAMPLE_RATE,
            output_sample_rate_hz=OUTPUT_SAMPLE_RATE if speech else SAMPLE_RATE,
            output_modalities=("audio", "text") if speech else ("text",),
            native_unit_ms=NATIVE_UNIT_MS,
            tail_policy="flush",
        ),
        lambda: make_adapter(client, limits, speech=speech),
        limits=runtime_limits_for_pipeline(
            pipeline_config, RuntimeLimits(cleanup_timeout_s=limits.operation_timeout_s)
        ),
        session_limits=limits,
        max_connections=pipeline_config.max_sessions,
    )
