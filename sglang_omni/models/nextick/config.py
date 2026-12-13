# SPDX-License-Identifier: Apache-2.0
"""NexTick's realtime pipeline: the streaming audio encoder, then the thinker that decides at the end of each window."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field, JsonValue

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
ENCODER_GRAPH_BATCH_SIZES = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128]


def stages() -> list[StageConfig]:
    return [
        # Reserve the thinker's memory before the encoder captures its graphs.
        EngineStageConfig(
            name="thinker",
            process="pipeline",
            gpu=0,
            factory_path=f"{PREFIX}.thinker_stage.create_thinker",
            factory=FactoryArgs(dtype="bfloat16"),
            engine=EngineArgs(mem_fraction_static=THINKER_MEMORY_FRACTION),
            terminal=True,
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
    # The system prompt sessions open with: "aqa" for spoken dialogue, "delegation" for tool calls.
    task: str = "aqa"
    encoder_gather_window_ms: float = Field(default=25.0, ge=0.0)
    fixed_window_ms: float | None = Field(default=None, gt=0.0)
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


EntryClass = NexTickPipelineConfig
