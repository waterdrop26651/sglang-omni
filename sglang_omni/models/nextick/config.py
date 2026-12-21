# SPDX-License-Identifier: Apache-2.0
"""NexTick realtime pipelines for text decisions and synthesized speech."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from sglang_omni.admission import REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
from sglang_omni.config.schema import (
    EngineArgs,
    EngineStageConfig,
    FactoryArgs,
    PipelineConfig,
    PlacementConfig,
    StageConfig,
)

PREFIX = "sglang_omni.models.nextick"
DEFAULT_MAX_SESSIONS = 16
THINKER_MEMORY_FRACTION = 0.75
THINKER_SPEECH_MEMORY_FRACTION = 0.45
ENCODER_GRAPH_BATCH_SIZES = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128]


def stages(*, speech: bool = False) -> list[StageConfig]:
    return [
        # Reserve the thinker's memory before the encoder captures its graphs.
        EngineStageConfig(
            name="thinker",
            process="pipeline",
            gpu=0,
            factory_path=f"{PREFIX}.thinker_stage.create_thinker",
            factory=FactoryArgs(dtype="bfloat16"),
            engine=EngineArgs(
                mem_fraction_static=(
                    THINKER_SPEECH_MEMORY_FRACTION
                    if speech
                    else THINKER_MEMORY_FRACTION
                )
            ),
            terminal=not speech,
            next="talker" if speech else None,
        ),
        StageConfig(
            name="perception",
            process="pipeline",
            gpu=0,
            factory_path=f"{PREFIX}.perception_stage.create_perception",
            next="thinker",
        ),
    ]


class NexTickPipelineConfig(PipelineConfig):
    """Stream microphone audio to a Thinker that emits text and decision records."""

    realtime_deployment_factory: ClassVar[str] = (
        "sglang_omni.models.nextick.realtime.deployment"
    )
    is_realtime_only: ClassVar[bool] = True
    architecture: ClassVar[str] = "NexTickForDuplex"
    stage_config_types: ClassVar[dict[str, type[StageConfig]]] = {
        "thinker": EngineStageConfig
    }
    model_path: str
    max_sessions: int = Field(default=DEFAULT_MAX_SESSIONS, ge=1)
    # Without session instructions, use the bundle prompt for spoken dialogue (aqa) or tool calls (delegation).
    task: str = "aqa"
    # Waiting for other sessions can batch their encoder work independently of the decision schedule.
    encoder_gather_window_ms: float = Field(default=25.0, ge=0.0)
    # A fixed interval overrides the bundle schedule and disables early wake.
    fixed_window_ms: float | None = Field(default=None, gt=0.0)
    # Only adaptive windows use this bound on expected lateness beyond the minimum window.
    delay_budget_ms: float | None = Field(default=None, ge=0.0)
    entry_stage: str = "perception"
    stages: list[StageConfig] = Field(default_factory=stages)
    placement: PlacementConfig = Field(
        default_factory=lambda: PlacementConfig(
            require_memory_fraction_for_colocation=False
        )
    )

    @classmethod
    def process_local_edges(cls) -> frozenset[tuple[str, str]]:
        return frozenset({("perception", "thinker")})

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, JsonValue]:
        if stage_name == "perception":
            return {
                "max_open_sessions": self.max_sessions,
                "graph_batch_sizes": ENCODER_GRAPH_BATCH_SIZES,
                "gather_window_ms": self.encoder_gather_window_ms,
            }
        elif stage_name == "thinker":
            return {
                "task": self.task,
                "fixed_window_seconds": (
                    None
                    if self.fixed_window_ms is None
                    else self.fixed_window_ms / 1000.0
                ),
                "delay_budget_seconds": (
                    None
                    if self.delay_budget_ms is None
                    else self.delay_budget_ms / 1000.0
                ),
                "server_args_overrides": {
                    "max_running_requests": self.max_sessions
                    + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
                },
            }
        else:
            return dict(super().stage_factory_kwargs(stage_name))


class NexTickTalkerSettings(BaseModel):
    """A missing mode or encoder path inherits the value in talker.json."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    user_audio_mode: Literal["aut", "none", "off"] | None = None
    # Relative paths resolve from the NexTick bundle directory.
    aut_path: str | None = None
    dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16"
    cuda_graph: bool = True
    gather_window_ms: float = Field(default=12.0, ge=0)
    # Turns beyond the pooled KV capacity use a dynamic cache until they end.
    max_active_turns: int | None = Field(default=None, ge=1)
    max_turn_positions: int = Field(default=2048, ge=256)
    # Separate thresholds let the first words play while later units accumulate more text.
    first_unit_min_tokens: int = Field(default=1, ge=1)
    first_unit_max_wait_seconds: float = Field(default=0.32, ge=0)
    unit_min_tokens: int = Field(default=4, ge=1)
    unit_max_wait_seconds: float = Field(default=0.48, ge=0)
    # Silent decisions use the barge-in timeout when the caller has spoken again.
    turn_silence_timeout_seconds: float = Field(default=1.28, ge=0)
    barge_in_silence_seconds: float = Field(default=0.48, ge=0)

    @field_validator("user_audio_mode", mode="before")
    @classmethod
    def normalize_audio_mode(cls, value: object) -> object:
        # Dotted CLI overrides reserve "none" for null and YAML can parse "off" as false.
        return "none" if value is False or value == "off" else value


class NexTickSpeechSettings(BaseModel):
    """Streaming token2wav options accepted by the native speech scheduler."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    reference_audio: str | None = None
    batch_sessions: bool = True
    # Listening sessions can share the reference caches until their first vocoder chunk.
    lazy_turn_caches: bool = True
    # Limit the serving thread's vocoder warmup independently of session admission.
    max_warmup_batch_size: int = Field(default=32, ge=1)
    max_state_bytes_per_session: int = Field(default=2 << 30, ge=1)
    dtype: Literal["float32", "float16", "bfloat16"] = "bfloat16"
    enable_dit_torch_compile: bool = False
    enable_hift_torch_compile: bool = False
    n_timesteps: int = Field(default=5, ge=1)
    enable_chunk_cuda_graph: bool = True
    gather_window_ms: float = Field(default=15.0, ge=0)


def speech_stages() -> list[StageConfig]:
    return [
        *stages(speech=True),
        StageConfig(
            name="talker",
            process="talker",
            gpu=0,
            factory_path=f"{PREFIX}.talker_stage.create_talker_scheduler",
            next="speech",
        ),
        StageConfig(
            name="speech",
            process="speech",
            gpu=0,
            factory_path="sglang_omni.models.minicpm_o.native_stages.create_speech_scheduler",
            terminal=True,
            env={
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT": "0",
            },
        ),
    ]


class NexTickSpeechPipelineConfig(NexTickPipelineConfig):
    """Add a Talker with optional user audio conditioning and a streaming Token2wav stage."""

    mps: Literal["off", "on", "auto"] = "auto"
    stages: list[StageConfig] = Field(default_factory=speech_stages)
    talker: NexTickTalkerSettings = Field(default_factory=NexTickTalkerSettings)
    speech: NexTickSpeechSettings = Field(default_factory=NexTickSpeechSettings)

    def stage_factory_kwargs(self, stage_name: str) -> dict[str, JsonValue]:
        if stage_name == "talker":
            return {"max_open_sessions": self.max_sessions, **self.talker.model_dump()}
        elif stage_name == "speech":
            return {"max_open_sessions": self.max_sessions, **self.speech.model_dump()}
        else:
            return super().stage_factory_kwargs(stage_name)


EntryClass = NexTickPipelineConfig
Variants = {"text": NexTickPipelineConfig, "speech": NexTickSpeechPipelineConfig}
