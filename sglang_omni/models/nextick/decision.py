# SPDX-License-Identifier: Apache-2.0
"""NexTick's per-step decoding rule and its choice of when to decide next."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

# Decision windows end on the encoder's 160 ms chunk grid.
GRID_SECONDS = 0.16
EVENT_ARRIVAL_TOLERANCE = 1e-9


@dataclass(frozen=True, kw_only=True)
class TimedTextInput:
    at_seconds: float
    text: str
    kind_order: int = 0
    position: int = 0
    after_call_seconds: float | None = None


def is_input_deliverable(item: TimedTextInput, window_start_seconds: float) -> bool:
    """A tool response can enter only a window that starts after its call."""
    return (
        item.after_call_seconds is None
        or item.after_call_seconds + EVENT_ARRIVAL_TOLERANCE < window_start_seconds
    )


def deliver_timed_inputs(
    pending: Sequence[TimedTextInput], start_seconds: float, end_seconds: float
) -> tuple[list[str], list[TimedTextInput]]:
    """Deliver eligible text in prompt order and leave boundary arrivals for the next window."""
    ready: list[TimedTextInput] = []
    remaining: list[TimedTextInput] = []
    for item in pending:
        if (
            item.at_seconds + EVENT_ARRIVAL_TOLERANCE < end_seconds
            and is_input_deliverable(item, start_seconds)
        ):
            ready.append(item)
        else:
            remaining.append(item)
    ready.sort(key=lambda item: (item.kind_order, item.position))
    return [item.text for item in ready], remaining


@dataclass(frozen=True, kw_only=True)
class DecodingRule:
    chunk_eos_threshold: float
    # The first step of a decision also multiplies the first-step P(<|chunk_eos|>) of up to this many preceding silent decisions.
    silent_run_decisions: int
    max_text_tokens: int
    max_tool_call_tokens: int


def stays_silent(
    first_step_probability: float,
    silent_run_probabilities: Sequence[float],
    rule: DecodingRule,
) -> bool:
    """Whether a decision's first step closes it without speaking.

    silent_run_probabilities are the first-step P(<|chunk_eos|>) of the silent decisions right before it, oldest first.
    """
    run_length = min(rule.silent_run_decisions, len(silent_run_probabilities))
    probability = first_step_probability
    for previous_probability in silent_run_probabilities[
        len(silent_run_probabilities) - run_length :
    ]:
        probability *= previous_probability
    return probability > rule.chunk_eos_threshold


@dataclass(frozen=True, kw_only=True)
class WindowRule:
    window_seconds: tuple[float, ...]
    floor_seconds: float
    delay_budget_seconds: float


@dataclass(frozen=True, kw_only=True)
class SpeechOnsetRule:
    """User speech that wakes a long window: speech_frames frames in a row whose RMS exceeds speech_dbfs."""

    frame_seconds: float
    speech_dbfs: float
    speech_frames: int


def speech_frame_flags(
    samples: torch.Tensor, rule: SpeechOnsetRule, sample_rate: int
) -> list[bool]:
    """Per whole frame of mono float samples, whether its RMS exceeds the rule's level."""
    frame_samples = round(sample_rate * rule.frame_seconds)
    frame_count = samples.shape[0] // frame_samples
    frames = (
        samples[: frame_count * frame_samples]
        .reshape(frame_count, frame_samples)
        .double()
    )
    rms = frames.pow(2).mean(1).sqrt().clamp_min(1e-10)
    return (20 * torch.log10(rms) > rule.speech_dbfs).tolist()


def expected_lateness_seconds(
    probabilities: Sequence[float], window_seconds: float, rule: WindowRule
) -> float:
    """Expected seconds a reply waits past the floor when the next decision comes after window_seconds."""
    return sum(
        probability * (window_seconds - max(safe_seconds, rule.floor_seconds))
        for safe_seconds, probability in zip(
            rule.window_seconds, probabilities, strict=True
        )
        if safe_seconds < window_seconds
    )


def choose_window_seconds(probabilities: Sequence[float], rule: WindowRule) -> float:
    """The longest window whose expected lateness stays within the budget."""
    chosen_seconds = rule.floor_seconds
    for window_seconds in rule.window_seconds:
        if window_seconds >= rule.floor_seconds - 1e-9 and (
            expected_lateness_seconds(probabilities, window_seconds, rule)
            <= rule.delay_budget_seconds + 1e-12
        ):
            chosen_seconds = window_seconds
        else:
            pass
    return chosen_seconds


def window_end_seconds(
    start_seconds: float,
    window_seconds: float,
    floor_seconds: float,
    stream_end_seconds: float,
    wake_times_seconds: Sequence[float],
) -> tuple[float, bool]:
    """End of a window and whether a wake cut it short.

    A wake inside a window longer than the floor (user speech onset, arriving input) ends it at the first grid boundary after the wake.
    """
    end_seconds = min(start_seconds + window_seconds, stream_end_seconds)
    if abs(window_seconds - floor_seconds) < 1e-9:
        return end_seconds, False
    else:
        pass
    wakes = [
        wake_seconds
        for wake_seconds in wake_times_seconds
        if start_seconds < wake_seconds < end_seconds
    ]
    if not wakes:
        return end_seconds, False
    else:
        pass
    grid_steps = int((min(wakes) - start_seconds) / GRID_SECONDS + 1e-9) + 1
    return min(start_seconds + grid_steps * GRID_SECONDS, stream_end_seconds), True
