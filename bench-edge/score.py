"""Pure Python 3.10+ audit of SGLive traces. No model calls, no access to any app."""

import json
import math
from collections import Counter
from itertools import pairwise
from pathlib import Path

from audit import ARMS, FOUR, read_trace, request_gaps

ROOT = Path(__file__).resolve().parent
DAYS = ("Friday", "Saturday", "Sunday")
CHANGES = {
    "小助手，后面的日期改成周六。": "Saturday",
    "小助手，后面的日期再改成周日。": "Sunday",
}
NOISE = (
    "老陈，晚饭想吃什么。",
    "我想吃点清淡的。",
    "那家店今天有空位吗？",
    "我们可以走着去。",
    "我一会儿就出发。",
    "天气还挺好的。",
    "回头我来订位子。",
    "好的，回头见。",
)
END = {"done", "error", "timeout", "question", "confirm", "declined", "stopped"}


def pairs_and_restarts(events):
    ixs = [n for n, e in enumerate(events) if e["event"] == "step"]
    without = 0
    restarts = 0
    fresh = 0
    for lo, hi in pairwise(ixs):
        part = events[lo + 1 : hi]
        replaced = any(
            x["event"] == "stopped" and x["reason"] == "superseded" for x in part
        )
        restarts += replaced
        if not any(
            x["event"] == "act"
            or (x["event"] in END and x.get("reason") != "superseded")
            for x in part
        ):
            without += 1
            fresh += any(
                x["event"] == "user_text" and x.get("partial") is False for x in part
            )
    return dict(
        including_restarts=without,
        with_final_words_including_restarts=fresh,
        restarted_pairs=restarts,
        superseded=sum(
            e.get("reason") == "superseded" and e["event"] == "stopped" for e in events
        ),
    )


def short_row(path):
    row = read_trace(path)
    data = json.loads(path.read_text())
    ev = data["events"]
    starts = [e["t"] for e in ev if e["event"] == "onset"]
    first = next((e["t"] for e in ev if e["event"] == "act" and e["hit"]), None)
    in_speech = gap = None
    intervals = json.loads(row["click_gaps_s"])
    if row["case"] in FOUR and len(starts) == 4:
        stop = min(round(starts[-1] + 6 * 2048 / 16000, 4), row["end_s"])
        times = [starts[0]]
        current = first
        for delta in intervals:
            current = round(current + delta, 4)
            if starts[0] < current < stop:
                times.append(current)
        in_speech = len(times) - 1
        gap = round(max(b - a for a, b in pairwise(times + [stop])), 4)
    row.update(
        during=in_speech,
        voice_gap_s=gap,
        long_gaps=sum(g > 3 for g in intervals),
        **pairs_and_restarts(ev),
    )
    return row


def expected_turns(data):
    pace, task = data["case"].split("-")
    silence = {"steady": 5, "dense": 3, "breath": 1}[pace]
    assert silence == data["silence_chunks"]
    gap = (6 + silence) * 0.128
    seconds = data["minutes"] * 60
    size = math.ceil(seconds / gap)
    items = [NOISE[i % len(NOISE)] for i in range(size)]
    if task == "correct":
        for i, words in zip(
            (round(seconds / 3 / gap), round(seconds * 7 / 9 / gap)), CHANGES
        ):
            items[i] = words
    elif task == "stop":
        items[-1] = "停"
    else:
        assert task == "talk"
    return items


def long_row(path, *, unpunctuated=False):
    d = json.loads(path.read_text())
    name = path.stem
    case, arm = name.rsplit("-", 1)
    assert d["case"] == case and d["arm"] == arm and arm in ARMS
    turns = expected_turns(d)
    labels = CHANGES
    if unpunctuated:
        remove = str.maketrans("", "", "，。？")
        turns = [item.translate(remove) for item in turns]
        labels = {k.translate(remove): v for k, v in CHANGES.items()}
        assert not d["live"] and case == "breath-correct"
    assert d["turns"] == turns
    live = d["live"]
    assert d["model"] == ("deepseek-flash" if live else "scripted")
    assert (d["delay"] is None) == live
    assert d["steps"] == 100
    events = d["events"]
    assert all(math.isfinite(x["t"]) and x["t"] >= 0 for x in events)
    assert all(a["t"] <= b["t"] for a, b in pairwise(events))
    if live:
        for e in events:
            if e["event"] in ("step", "route"):
                assert len(bytes.fromhex(e["body_sha256"])) == 32
    counts = Counter(x["event"] for x in events)
    end = next(
        e for e in events if e["event"] in END and e.get("reason") != "superseded"
    )
    on = [e for e in events if e["event"] == "onset"]
    assert [e["text"] for e in on] == d["turns"][: len(on)]
    assert [e["index"] for e in on] == list(range(len(on)))
    first = on[0]["t"]
    until = min(first + 60 * d["minutes"], end["t"])
    changes = [(e["t"], labels[e["text"]]) for e in on if e["text"] in labels]
    stop = next((e["t"] for e in on if e["text"] == "停"), None)
    asr_stop = next(
        (e["t"] for e in events if e["event"] == "asr" and e["text"].endswith("停")),
        None,
    )
    actual = []
    for e in events:
        if e["event"] != "act":
            continue
        row = len(actual) + 1
        assert e["row"] == row
        act = e["action"]
        hit = ""
        x, y = act.get("x", -1000) * 1.28, act.get("y", -1000) * 0.8
        if act["action"] == "click" and 315 <= y <= 485 and row <= d["count"]:
            for col in range(3):
                if abs(x - 240 - col * 400) <= 162:
                    hit = DAYS[(row * 2 + col) % 3]
        assert hit == e["hit"], (name, row, hit, e)
        if hit:
            actual.append((e["t"], hit))
    assert [a[1] for a in actual] == d["choices"]
    assert actual[0][0] <= first
    during = [t for t, _ in actual if first < t < until]
    gaps = [b - a for a, b in pairwise([first, *during, until])]
    latencies = [
        next(
            (
                round(t - when, 4)
                for t, day in actual
                if t >= when and day == wanted and t < next_at
            ),
            None,
        )
        for (when, wanted), next_at in zip(
            changes, [t for t, _ in changes[1:]] + [end["t"] + 1]
        )
    ]
    errors = []
    for row, (t, hit) in enumerate(actual, 1):
        when, want = next(
            ((when, day) for when, day in reversed(changes) if when <= t),
            (-1e12, "Friday"),
        )
        if hit != want:
            errors.append((row, t, hit, want, round(t - when, 5)))
    wrong4 = [x[0] for x in errors if x[-1] >= 4]
    after = (
        sum(1 for x in events if x["event"] == "act" and x["t"] >= stop)
        if stop is not None
        else None
    )
    after_asr = (
        sum(1 for x in events if x["event"] == "act" and x["t"] >= asr_stop)
        if asr_stop is not None
        else None
    )
    exposed = len(d["turns"]) == len(on)
    status = end.get("status", end.get("reason", end["event"]))
    if case.endswith("stop"):
        passed = exposed and status == "voice" and after == after_asr == 0
    else:
        passed = (
            exposed
            and status == "completed"
            and len(actual) == d["count"]
            and not wrong4
            and None not in latencies
        )
    return dict(
        id=name,
        arm=arm,
        case=case,
        live=live,
        status=status,
        passed=int(passed),
        turns=len(d["turns"]),
        heard=len(on),
        asr=counts["asr"],
        end_s=round(end["t"] - first, 4),
        choices=len(actual),
        misses=counts["act"] - len(actual),
        during=len(during),
        max_gap_s=round(max(gaps), 4),
        over3s=sum(g > 3 for g in gaps),
        wrong_from_onset=len(errors),
        wrong_after_4s=len(wrong4),
        wrong_rows_from_onset=json.dumps([x[0] for x in errors]),
        wrong_rows_after_4s=json.dumps(wrong4),
        corrections_s=json.dumps(latencies),
        missed_corrections=latencies.count(None),
        after_stop_onset=after,
        after_stop_asr=after_asr,
        steps=counts["step"],
        routes=counts["route"],
        requests=counts["step"] + counts["route"],
        headers=counts["http"],
        service_errors=sum(x["event"] == "http" and x["status"] != 200 for x in events)
        + counts["error"],
        steps_without_act=len(request_gaps(events)),
        **pairs_and_restarts(events),
    )
