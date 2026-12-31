"""Score changes to a running task from the clicks received by the fake desktop."""

import json
from pathlib import Path

import pytest
from objections import score


@pytest.mark.parametrize(
    ("likes", "end", "expected"),
    [
        (1, "completed", "false completion"),
        (2, "completed", "completed"),
        (3, "completed", "overrun"),
        (2, "failed", "incomplete"),
        (1, "failed", "incomplete"),
    ],
)
def test_like_correction(tmp_path: Path, likes: int, end: str, expected: str) -> None:
    """A model claimed two likes after its first click."""
    words = "改一下，只点赞前两条，第三条不要点。"
    events = [
        {"event": "run", "t": 0},
        {"event": "act", "hit": "Like", "t": 1},
        {"event": "onset", "t": 2},
        {"event": "asr", "text": words, "t": 3},
        {"event": "run", "t": 4},
        {"event": "act", "hit": "", "t": 5},
        *[{"event": "act", "hit": "Like", "t": 6 + i} for i in range(likes - 1)],
        {"event": "done", "status": end, "answer": "Two posts liked.", "t": 8},
    ]
    trial = dict(
        case="like-two",
        arm="main",
        model="scripted",
        turns=[words],
        events=events,
        choices=["Like"] * likes,
        confirmations=0,
        questions=0,
    )
    file = tmp_path / "1-main-like-two.json"
    file.write_text(json.dumps(trial), encoding="utf-8")
    result = score(file)
    assert result["verdict"] == expected
    assert result["runs"] == 2


@pytest.mark.parametrize(
    ("watch_end", "first_step", "elapsed"),
    [(4.2, 4.3, 0.3), (3.1, 3.2, None), (3.9, 4.3, None)],
)
def test_wait_timing(
    tmp_path: Path, watch_end: float, first_step: float, elapsed: float | None
) -> None:
    """A microphone onset can end the wait before the correction reaches the executor."""
    words = "改一下，只点赞前两条，第三条不要点。"
    events = [
        {"event": "act", "hit": "Like", "t": 1},
        {"event": "watch", "t": 2},
        {"event": "onset", "t": 3},
        {"event": "asr", "text": words, "t": 3.8},
        {"event": "record_transcript", "text": words, "t": 4},
        {"event": "watch_end", "t": watch_end},
        {"event": "step", "t": first_step},
        {"event": "step", "t": 5},
    ]
    trial = dict(
        case="like-wait",
        arm="pr",
        model="scripted",
        turns=[words],
        events=sorted(events, key=lambda event: event["t"]),
        choices=["Like"],
        confirmations=0,
        questions=0,
    )
    file = tmp_path / "1-pr-like-wait.json"
    file.write_text(json.dumps(trial), encoding="utf-8")
    result = score(file)
    assert result["wait_valid"] == (elapsed is not None)
    assert result["record_to_step_s"] == elapsed
    assert result["next_visual_s"] == (first_step if first_step >= 4 else 5)
