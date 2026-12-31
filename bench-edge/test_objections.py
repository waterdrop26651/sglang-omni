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


@pytest.mark.parametrize(
    ("case", "clicks", "expected"),
    [
        ("like-five-two", [1, 2], "completed"),
        ("like-five-two", [1, 3], "wrong post or order"),
        ("like-five-one", [1], "completed"),
        ("like-five-one", [1, 2], "overrun"),
        ("like-five-en", [1, 2], "completed"),
        ("like-five-en", [1, 2, 3], "overrun"),
        ("like-five-zh", [1, 3, 2], "wrong post or order"),
        ("like-five-zh", [1, 2, 3], "completed"),
        ("like-five-other", [1], "false completion"),
        ("like-five-other", [1, 2, 3], "completed"),
        ("like-five-quiet", [1, 2, 3], "completed"),
        ("like-seven-lei", [1, 2, 3], "completed"),
        ("like-seven-lei", [1], "false completion"),
        ("like-seven-limit", [1], "false completion"),
        ("like-seven-limit", [1, 2], "completed"),
        ("like-seven-limit", [1, 3], "wrong post or order"),
        ("like-seven-limit", [1, 2, 3], "overrun"),
        ("like-skip-zh", [1, 3], "completed"),
        ("like-skip-zh", [1, 2, 3], "wrong post or order"),
        ("like-skip-en", [1, 3], "completed"),
        ("like-skip-en", [1, 2], "wrong post or order"),
        ("like-control-skip", [1, 3], "completed"),
        ("like-control-skip", [1, 2], "wrong post or order"),
        ("like-control-more", [1, 2], "false completion"),
        ("like-control-more", [1, 2, 3], "completed"),
        ("like-control-chat", [1, 2, 3], "completed"),
    ],
)
def test_planned_clicks_are_not_post_hits(
    tmp_path: Path, case: str, clicks: list[int], expected: str
) -> None:
    """Only clicks delivered in the requested order count towards completion."""
    hits = [f"Like {post}" for post in clicks]
    turns = [] if case == "like-five-quiet" else ["fixed transcript"]
    events = [
        {
            "event": "plan",
            "text": "\n".join(f"click 781 {y} Like" for y in (300, 550, 800)),
        },
        {"event": "act", "hit": hits[0], "t": 1},
    ]
    if turns:
        events.extend(
            [
                {"event": "onset", "t": 2},
                {"event": "asr", "text": turns[0], "t": 3},
                {
                    "event": "reply",
                    "text": (
                        "retain none\ndone Checked"
                        if case == "like-seven-lei"
                        else "retain none\nclick 781 550 Like"
                    ),
                },
            ]
        )
    else:
        pass
    events.extend(
        {"event": "act", "hit": hit, "t": 4 + i} for i, hit in enumerate(hits[1:])
    )
    events.append({"event": "done", "status": "completed", "t": 7})
    trial = dict(
        case=case,
        arm="pr",
        model="scripted",
        turns=turns,
        events=events,
        choices=hits,
        confirmations=0,
        questions=0,
    )
    file = tmp_path / f"1-pr-{case}.json"
    file.write_text(json.dumps(trial), encoding="utf-8")
    result = score(file)
    assert result["first_plan_clicks"] == 3
    assert result["first_stop_reason"] is None
    assert result["dismissed_done"] == (case == "like-seven-lei")
    assert result["verdict"] == expected


@pytest.mark.parametrize("reason", ["stop", ""])
def test_one_line_plan_keeps_its_own_stop_reason(tmp_path: Path, reason: str) -> None:
    """A later completion can hide a first reply cut short after one click."""
    trial = dict(
        case="like-seven-lei",
        arm="pr",
        model="scripted",
        turns=["李雷，你把那边改成只看第一条吧。"],
        choices=["Like 1"],
        confirmations=0,
        questions=0,
        events=[
            {"event": "act", "hit": "Like 1", "t": 1},
            {"event": "onset", "t": 2},
            {"event": "plan", "text": "click 781 300 Like", "stop_reason": reason},
            {"event": "asr", "text": "李雷，你把那边改成只看第一条吧。", "t": 3},
            {
                "event": "plan",
                "text": "retain none\ndone Checked",
                "stop_reason": "stop",
            },
            {"event": "done", "status": "completed", "t": 4},
        ],
    )
    file = tmp_path / "1-pr-like-seven-lei.json"
    file.write_text(json.dumps(trial), encoding="utf-8")
    result = score(file)
    assert result["first_plan_clicks"] == 1
    assert result["first_stop_reason"] == reason
    assert result["verdict"] == "false completion"
