# SPDX-License-Identifier: Apache-2.0
"""Check input timing, silence thresholds and adaptive decision windows."""

from __future__ import annotations

import pytest

from sglang_omni.models.nextick.decision import (
    EVENT_ARRIVAL_TOLERANCE,
    DecodingRule,
    TimedTextInput,
    WindowRule,
    choose_window_seconds,
    deliver_timed_inputs,
    stays_silent,
    window_end_seconds,
)

RULE = DecodingRule(
    chunk_eos_threshold=0.5,
    silent_run_decisions=1,
    max_text_tokens=8,
    max_tool_call_tokens=512,
)
WINDOWS = WindowRule(
    window_seconds=(0.16, 0.32, 0.64, 1.28, 2.56, 5.12),
    floor_seconds=0.16,
    delay_budget_seconds=0.1,
)


def test_timed_inputs_wait_for_the_call_then_follow_prompt_order() -> None:
    gated = TimedTextInput(at_seconds=0.25, text="tool result", after_call_seconds=0.16)
    future = TimedTextInput(at_seconds=0.9, text="future")
    boundary = TimedTextInput(at_seconds=0.64, text="boundary")
    pending = [
        TimedTextInput(at_seconds=0.2, text="last", kind_order=1),
        gated,
        TimedTextInput(at_seconds=0.3, text="second", position=2),
        future,
        TimedTextInput(
            at_seconds=0.5, text="first", position=1, after_call_seconds=0.1
        ),
        boundary,
    ]
    texts, remaining = deliver_timed_inputs(pending, 0.16, 0.64)
    assert texts == ["first", "second", "last"]
    assert remaining == [gated, future, boundary]
    assert deliver_timed_inputs(remaining, 0.64, 0.8) == (
        ["tool result", "boundary"],
        [future],
    )


def test_timed_input_boundaries_exclude_rounding_noise() -> None:
    near_start = TimedTextInput(
        at_seconds=0.4,
        text="result",
        after_call_seconds=0.32 - EVENT_ARRIVAL_TOLERANCE / 2,
    )
    near_end = TimedTextInput(
        at_seconds=0.48 - EVENT_ARRIVAL_TOLERANCE / 2, text="arrival"
    )
    pending = [near_start, near_end]
    assert deliver_timed_inputs(pending, 0.32, 0.48) == ([], pending)
    assert deliver_timed_inputs(pending, 0.48, 0.64) == (["result", "arrival"], [])


def test_first_step_multiplies_only_the_last_silent_decision() -> None:
    assert stays_silent(0.8, [], RULE)
    assert not stays_silent(0.6, [0.8], RULE)
    # Two decisions back is outside a run of one.
    assert stays_silent(0.8, [0.1, 0.7], RULE)


def test_window_is_the_longest_within_the_lateness_budget() -> None:
    # All mass on the floor: every window is safe until the budget, 0.32 s costs 0.16 s of lateness.
    assert choose_window_seconds([1, 0, 0, 0, 0, 0], WINDOWS) == pytest.approx(0.16)
    # All mass on 5.12 s: nothing is late below it.
    assert choose_window_seconds([0, 0, 0, 0, 0, 1], WINDOWS) == pytest.approx(5.12)
    # 1.28 s costs 0.25 * (1.28 - 0.64) = 0.16 s > 0.1 s, so 0.64 s is the longest within budget.
    assert choose_window_seconds([0, 0, 0.25, 0.75, 0, 0], WINDOWS) == pytest.approx(
        0.64
    )


def test_wake_cuts_a_long_window_at_the_next_grid_boundary() -> None:
    assert window_end_seconds(1.0, 2.56, 0.16, 60.0, [1.5]) == (
        pytest.approx(1.64),
        True,
    )
    assert window_end_seconds(1.0, 0.16, 0.16, 60.0, [1.05]) == (
        pytest.approx(1.16),
        False,
    )
    assert window_end_seconds(1.0, 2.56, 0.16, 2.0, []) == (pytest.approx(2.0), False)
