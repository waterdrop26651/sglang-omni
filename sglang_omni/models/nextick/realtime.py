# SPDX-License-Identifier: Apache-2.0
"""NexTick on the shared realtime protocol: text deltas, and one decision record per decision."""

from __future__ import annotations

from collections.abc import Iterable

from sglang_omni.client.client import Client
from sglang_omni.models.nextick.config import NexTickPipelineConfig
from sglang_omni.models.nextick.session_adapter import DECISION_FORMAT
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import OutputChunk, SessionIdentity, SessionLimits
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import (
    OutputEvent,
    PluginChunk,
    ResponseFinished,
    ResponseStarted,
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


def make_adapter(client: Client, limits: SessionLimits) -> CoordinatorAdapter:
    def request(config: SessionConfiguration) -> OmniRequest:
        if config.get("instructions"):
            return OmniRequest(inputs={"instructions": config["instructions"]})
        else:
            return OmniRequest(inputs=None)

    return CoordinatorAdapter(
        client,
        request_builder=request,
        output_converter=NexTickOutput(),
        input_sample_rate_hz=SAMPLE_RATE,
        atomic_consumption=True,
        limits=limits,
    )


def deployment(
    client: Client, pipeline_config: NexTickPipelineConfig
) -> RealtimeDeployment:
    limits = SessionLimits()
    return RealtimeDeployment(
        Capabilities(
            interaction="native",
            input_sample_rate_hz=SAMPLE_RATE,
            output_modalities=("text",),
            native_unit_ms=NATIVE_UNIT_MS,
            tail_policy="flush",
        ),
        lambda: make_adapter(client, limits),
        limits=runtime_limits_for_pipeline(
            pipeline_config, RuntimeLimits(cleanup_timeout_s=limits.operation_timeout_s)
        ),
        session_limits=limits,
        max_connections=pipeline_config.max_sessions,
    )
