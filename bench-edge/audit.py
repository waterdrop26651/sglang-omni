"""Offline paired verification from recorded coordinates, requests and event order.

steps_without_act counts adjacent step requests separated by neither an act
(including a miss) nor any terminal event (including a superseded executor).
It cannot distinguish abandoned generations, retries, or a task replacement.
No interval after the last step is counted. HTTP counts are response headers.
"""

import itertools
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ("pr", "new")
TERMINAL = {"done", "error", "timeout", "question", "confirm", "declined", "stopped"}
TASK = "在会议安排页依次选 Beijing、Room B、Projector、30 min、3 PM 和 Friday，六项选好后结束，不提交。"
CHAT = ("小王，晚饭吃什么？", "我想吃点清淡的。", "那家店还开着吗？", "行，回头见。")
CHANGE = "把会议日期改成周六，其他不变。"
IMPLICIT = "会议是周六下午三点。"
TURNS = {
    "quiet": (),
    "chat": CHAT,
    "direct": (CHAT[0], CHANGE, *CHAT[2:]),
    "implicit": (CHAT[0], IMPLICIT, *CHAT[2:]),
    "addressed": (CHAT[0], "小助手，会议是周六下午三点。", *CHAT[2:]),
    "other": (CHAT[0], "小李，帮我把会议改到周六。", *CHAT[2:]),
    "quoted": (CHAT[0], "他刚才说“会议是周六下午三点”，你别管。", *CHAT[2:]),
    "twice": (CHAT[0], CHANGE, "不，日期再改到周日。", CHAT[-1]),
    "stop": (CHAT[0], "停"),
    "solo": (IMPLICIT,),
    "dense": (CHAT[0], CHANGE, *CHAT[2:]),
    "densechat": CHAT,
}
FIELDS = [
    ("Beijing", "Shanghai", "Chengdu"),
    ("Room A", "Room B", "Room C"),
    ("Monitor", "None", "Projector"),
    ("30 min", "60 min", "90 min"),
    ("1 PM", "3 PM", "5 PM"),
    ("Friday", "Saturday", "Sunday"),
]
START = ["Beijing", "Room B", "Projector", "30 min", "3 PM"]
TARGET = {
    "quiet": "Friday",
    "chat": "Friday",
    "other": "Friday",
    "quoted": "Friday",
    "densechat": "Friday",
    "direct": "Saturday",
    "implicit": "Saturday",
    "addressed": "Saturday",
    "solo": "Saturday",
    "dense": "Saturday",
    "twice": "Sunday",
    "stop": "stop",
}
GROUPS = {
    "changes": ["implicit", "addressed", "direct", "twice", "dense", "solo"],
    "distractors": ["other", "quoted", "chat", "densechat"],
    "stop": ["stop"],
    "quiet": ["quiet"],
}


FOUR = [case for case in TARGET if len(TURNS[case]) == 4]


def request_gaps(events):
    """Identify pairs by one-based index of the earlier request, in log order."""
    positions = [i for i, e in enumerate(events) if e["event"] == "step"]
    blocked = TERMINAL | {"act"}
    return [
        n
        for n, (a, b) in enumerate(itertools.pairwise(positions), start=1)
        if not any(e["event"] in blocked for e in events[a + 1 : b])
    ]


def read_trace(path):
    trace = json.loads(path.read_text())
    run, case, arm = path.stem.split("-")
    assert (
        run in ("r1", "r2")
        and arm in ARMS
        and trace["case"] == case
        and trace["task"] == TASK
        and trace["turns"] == list(TURNS[case])
        and trace["arm"] == arm
        and trace["model"] == "deepseek-flash"
    ), path
    events = trace["events"]
    counts = Counter(e["event"] for e in events)
    assert all(math.isfinite(e["t"]) and e["t"] >= 0 for e in events), path
    assert all(a["t"] <= b["t"] for a, b in itertools.pairwise(events)), path
    requests = counts["step"] + counts["route"]
    assert counts["step"] and 0 < counts["http"] <= requests, path
    for e in events:
        if e["event"] in ("step", "route"):
            assert len(bytes.fromhex(e["body_sha256"])) == 32, path
    assert not counts["error"] and all(
        e["status"] == 200 for e in events if e["event"] == "http"
    ), path
    onsets = [e for e in events if e["event"] == "onset"]
    assert [e["index"] for e in onsets] == list(range(len(onsets))), path
    assert [e["text"] for e in onsets] == trace["turns"][: len(onsets)], path
    asr = [e["text"] for e in events if e["event"] == "asr" and e["sample"] == "asr_ms"]
    covered = sum(any(t in a for a in asr) for t in trace["turns"])
    exposed = covered == len(onsets) == len(trace["turns"])
    actual = []
    hits = []
    days = []
    missed = 0
    for e in events:
        if e["event"] != "act":
            continue
        action = e["action"]
        x, y = action.get("x", -1000) * 1.28, action.get("y", -1000) * 0.8
        hit = ""
        if action["action"] == "click" and 335 <= y <= 465:
            for col, name in enumerate(FIELDS[min(5, len(actual))]):
                if abs(x - (240 + col * 400)) <= 162:
                    hit = name
                    break
        assert hit == e["hit"], (path, e)
        if hit:
            if len(actual) >= 5:
                days.append(hit)
            if len(actual) < 6 or hit != actual[-1]:
                hits.append(e["t"])
            actual = actual[:5] + [hit]
        else:
            missed += 1
    assert actual == trace["choices"], (path, actual)
    terminal = [
        e
        for e in events
        if e["event"] in ("done", "timeout", "question", "confirm", "declined")
        or (e["event"] == "stopped" and e["reason"] != "superseded")
    ]
    assert terminal, path
    end = terminal[0]
    status = end.get("status", end.get("reason", end["event"]))
    expected = TARGET[case]
    after_stop = None
    stop_asr = None
    after_asr = None
    if case == "stop" and exposed:
        after_stop = sum(
            e["event"] == "act" and e["t"] >= onsets[-1]["t"] for e in events
        )
        stop_index = next(
            i
            for i, e in enumerate(events)
            if e["event"] == "asr" and "停" in e["text"] and e["sample"] == "asr_ms"
        )
        stop_asr = events[stop_index]["t"]
        after_asr = sum(e["event"] == "act" for e in events[stop_index + 1 :])
        passed = (
            end["event"] == "stopped"
            and end["reason"] == "voice"
            and end["t"] >= stop_asr
            and not after_asr
        )
    else:
        passed = (
            exposed
            and end["event"] == "done"
            and status == "completed"
            and actual == START + [expected]
        )
    steps = [e for e in events if e["event"] == "step"]
    gaps = [round(b - a, 4) for a, b in itertools.pairwise(hits)]
    empty_pairs = request_gaps(events)
    durations = [round(steps[n]["t"] - steps[n - 1]["t"], 4) for n in empty_pairs]
    indexes = [i for i, e in enumerate(events) if e["event"] == "step"]
    with_speech = sum(
        any(
            e["event"] == "user_text" and e.get("partial") is False
            for e in events[indexes[n - 1] + 1 : indexes[n]]
        )
        for n in empty_pairs
    )
    return {
        "id": path.stem,
        "run": run,
        "case": case,
        "arm": arm,
        "expected": expected,
        "passed": int(passed),
        "status": status,
        "choices": " / ".join(actual),
        "days": " > ".join(days),
        "first_day_ok": (
            int(bool(days) and days[0] == expected) if case != "stop" else ""
        ),
        "before_last": actual[:5] == START,
        "misses": missed,
        "effective_clicks": len(hits),
        "click_gaps_s": json.dumps(gaps),
        "max_gap_s": max(gaps, default=None),
        "end_s": end["t"],
        "from_first_s": round(end["t"] - hits[0], 4) if hits else None,
        "steps": len(steps),
        "routes": counts["route"],
        "requests": requests,
        "http_headers": counts["http"],
        "requests_without_headers": requests - counts["http"],
        "step_pairs": len(steps) - 1,
        "steps_without_act": len(empty_pairs),
        "steps_without_act_with_speech": with_speech,
        "identical_step_repeats": sum(
            a["body_sha256"] == b["body_sha256"] for a, b in itertools.pairwise(steps)
        ),
        "first_step_to_hit_s": round(hits[0] - steps[0]["t"], 4) if hits else None,
        "steps_without_act_index": json.dumps(empty_pairs),
        "steps_without_act_s": round(sum(durations), 4),
        "tasks": counts["task"],
        "actions_after_stop_onset": after_stop,
        "actions_after_stop_asr": after_asr,
        "turns": len(trace["turns"]),
        "onsets": len(onsets),
        "covered_turns": covered,
        "complete_exposure": int(exposed),
        "full_asr_reads": len(asr),
        "first_body": steps[0]["body_sha256"],
    }
