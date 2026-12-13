# SPDX-License-Identifier: Apache-2.0
"""Read NexTick's exported bundle: token ids, decoding and window rules, prompts and the sampling mask."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from sglang_omni.models.nextick.decision import (
    DecodingRule,
    SpeechOnsetRule,
    WindowRule,
)


@dataclass(frozen=True, kw_only=True)
class NexTickTokenIds:
    chunk_eos: int
    turn_eos: int
    pad: int
    tool_call_start: int
    tool_call_end: int
    # One LM-head row per window, read at the step that picks <|chunk_eos|> and never sampled.
    window: tuple[int, ...]


@dataclass(frozen=True, kw_only=True)
class NexTickBundle:
    llm_dir: Path
    token_ids: NexTickTokenIds
    decoding: DecodingRule
    windows: WindowRule
    speech_onsets: SpeechOnsetRule
    prompt_ids: dict[str, list[int]]
    # Tokens greedy decoding may pick: text, <|chunk_eos|> and <|turn_eos|>; no other special token or padded row.
    allowed_tokens: torch.Tensor

    @classmethod
    def load(cls, bundle_dir: Path) -> NexTickBundle:
        meta = json.loads((bundle_dir / "nextick.json").read_text())
        token_ids = meta["token_ids"]
        decoding = meta["decoding"]
        schedule = meta["schedule"]
        window_ms = meta["window_ms"]
        window_token_ids = tuple(token_ids["window"])
        if decoding.get("merge_eos_write") is not True:
            raise ValueError("NexTick serving requires merge_eos_write to be true")
        elif len(window_token_ids) != len(window_ms):
            raise ValueError(
                "NexTick requires one window token ID per entry in window_ms"
            )
        elif window_ms:
            if meta["window_readout_position"] != "pre_eos":
                raise ValueError("NexTick serving reads windows before <|chunk_eos|>")
            elif (
                not schedule["early_wake"]
                or schedule["offset_wake_frames"]
                or schedule["onset_drop"]
            ):
                raise ValueError(
                    "NexTick serving wakes a long window at user speech onsets only"
                )
            else:
                pass
            windows = WindowRule(
                window_seconds=tuple(ms / 1000 for ms in window_ms),
                floor_seconds=(schedule["min_window_ms"] or window_ms[0]) / 1000,
                delay_budget_seconds=schedule["delay_budget_ms"] / 1000,
            )
            speech_onsets = SpeechOnsetRule(
                frame_seconds=schedule["vad_frame_seconds"],
                speech_dbfs=schedule["vad_dbfs"],
                speech_frames=schedule["vad_frames"],
            )
        else:
            base_milliseconds = schedule.get("base_ms")
            if type(base_milliseconds) in (int, float) and base_milliseconds > 0:
                windows = WindowRule(
                    window_seconds=(),
                    floor_seconds=base_milliseconds / 1000,
                    delay_budget_seconds=0.0,
                )
            else:
                raise ValueError(
                    "Fixed-interval NexTick bundles require a positive schedule.base_ms"
                )
            speech_onsets = SpeechOnsetRule(
                frame_seconds=schedule.get("vad_frame_seconds", 0.08),
                speech_dbfs=schedule.get("vad_dbfs", -40.0),
                speech_frames=schedule.get("vad_frames", 2),
            )
        return cls(
            llm_dir=bundle_dir / "llm",
            token_ids=NexTickTokenIds(
                chunk_eos=token_ids["chunk_eos"],
                turn_eos=token_ids["turn_eos"],
                pad=token_ids["pad"],
                tool_call_start=token_ids["tool_call_start"],
                tool_call_end=token_ids["tool_call_end"],
                window=window_token_ids,
            ),
            decoding=DecodingRule(
                chunk_eos_threshold=decoding["chunk_eos_threshold"],
                silent_run_decisions=(decoding["speak_window_decisions"] or 1) - 1,
                max_text_tokens=decoding["max_tokens_per_chunk"],
                max_tool_call_tokens=decoding["max_tool_call_tokens"],
            ),
            windows=windows,
            speech_onsets=speech_onsets,
            prompt_ids=meta["prompt_ids"],
            allowed_tokens=load_file(bundle_dir / "allowed_tokens.safetensors")[
                "allowed_tokens"
            ],
        )
