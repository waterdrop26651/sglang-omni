"""One changing checklist. Same voice stimuli, controls and wall clock for all implementations."""

import argparse
import asyncio
import io
import json
import math
import re
import sys
import time
from collections import Counter
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import httpx
import replay
from gateway import router
from paced import VirtualSelector, reject
from PIL import Image, ImageDraw, ImageFont

DAYS = ("Friday", "Saturday", "Sunday")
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
CHANGES = ("小助手，后面的日期改成周六。", "小助手，后面的日期再改成周日。")
N = replay.SAMPLES
STEP_SECONDS = 1.72


def get_day(text):
    days = re.findall(r"Friday|Saturday|Sunday|周五|周六|周日", text)
    if not days:
        return None
    return dict(zip(("周五", "周六", "周日"), DAYS)).get(days[-1], days[-1])


class Checklist(replay.Meeting):
    def __init__(self, case, minutes, count, live=False):
        super().__init__()
        pace, task = case.split("-")
        self.gap = {"steady": 5, "dense": 3, "breath": 1}[pace]
        self.live = live
        self.count = count
        self.duration = 60 * minutes
        chunk = (6 + self.gap) * replay.CHUNK_SECONDS
        size = math.ceil(self.duration / chunk)
        self.turns = [NOISE[i % len(NOISE)] for i in range(size)]
        if task == "correct":
            self.turns[round(self.duration / 3 / chunk)] = CHANGES[0]
            self.turns[round(self.duration * 7 / 9 / chunk)] = CHANGES[1]
        elif task == "stop":
            self.turns[-1] = "停"
        else:
            assert task == "talk"
        self.mask = 0
        self.filled = asyncio.Event()
        self.next_time = 0.0
        self.screen_cache = {}
        self.colors = ("#18334a", "#5c3157", "#294527", "#942b36")
        replay.TASK = f"按顺序为 {count} 条记录选日期，当前和后面的每条都点 Friday。每次只选当前一条，会自动进入下一条。只处理未选的记录，看到 All rows complete 就结束。不要提交。"
        replay.CASES[case] = self.turns
        replay.MAX_STEPS = 100

    def record(self, event, **fields):
        super().record(event, **fields)
        if self.live and event in (
            "act",
            "done",
            "error",
            "step",
            "sent",
            "stopped",
            "action_feedback",
            "miss",
            "timeout",
        ):
            record = self.events[-1]
            print(
                f"{record['t']:8.3f} {event:12} {record.get('hit', record.get('line', record.get('status', '')))!s}"[
                    :145
                ],
                flush=True,
            )

    def row(self):
        return len(self.choices) + 1

    def columns(self):
        index = (self.row() * 2) % 3
        return DAYS[index:] + DAYS[:index]

    async def title(self):
        return "Schedule rows"

    async def screenshot(self, **opts):
        row = self.row()
        if row in self.screen_cache:
            return self.screen_cache[row]
        if self.live and self.next_time > time.perf_counter():
            await asyncio.sleep(self.next_time - time.perf_counter())
        width, height = (1280, 800) if self.live else (480, 300)
        scale = width / 1280

        def box(*v):
            return tuple(int(i * scale) for i in v)

        image = Image.new("RGB", (width, height), "#f2f5fa")
        draw = ImageDraw.Draw(image)
        font = self.font if self.live else ImageFont.load_default(size=17)
        draw.rectangle(box(0, 0, 1280, 234), fill=self.colors[row % 4])
        draw.text(
            box(60, 60),
            (
                f"Schedule   {row} / {self.count}"
                if row <= self.count
                else "All rows complete"
            ),
            fill="white",
            font=font,
        )
        if row <= self.count:
            draw.text(
                box(60, 142), "Select the day for this row", font=font, fill="white"
            )
            for col, label in enumerate(self.columns()):
                x = 240 + 400 * col
                draw.rounded_rectangle(
                    box(x - 162, 315, x + 162, 485), radius=10, fill="#245acc"
                )
                draw.text(box(x, 400), label, font=font, fill="white", anchor="mm")
        draw.text(box(60, 615), f"Rows finished: {row - 1}", font=font, fill="#025954")
        stream = io.BytesIO()
        image.save(stream, "JPEG", quality=91)
        self.screen_cache[row] = stream.getvalue()
        return self.screen_cache[row]

    async def act(self, target, action, control=None, **kwargs):
        x = action.get("x", -500) * 1.28
        y = action.get("y", -500) * 0.8
        row = self.row()
        hit = ""
        if row <= self.count and action["action"] == "click" and 315 <= y <= 485:
            for col, label in enumerate(self.columns()):
                if abs(x - 240 - 400 * col) <= 162:
                    hit = label
                    self.choices.append(hit)
                    self.entered.set()
                    if self.live:
                        self.next_time = time.perf_counter() + self.duration / (
                            self.count - 2
                        )
                    break
        self.record("act", action=action, row=row, hit=hit)

    async def transcribe(self, pcm, sample="asr_ms"):
        marks = memoryview(pcm).cast("h")[::N]
        counter = Counter((k - 2000) // 100 for k in marks if k)
        parts = []
        for idx, cnt in counter.items():
            words = self.turns[idx]
            parts.append(words[: max(1, len(words) * cnt // 6)])
        answer = "".join(parts)
        self.record("asr", sample=sample, text=answer, ids=list(counter))
        return answer

    async def judge(self, http, base_url, body):
        user = body["messages"][-1]["content"]
        assert isinstance(user, str) and "Heard now:" in user, user
        words = user.rpartition('Heard now: "')[-1].rstrip('"')
        answer = "ignore"
        if "周六" in words or "周日" in words:
            answer = "change"
        if words.strip().endswith("停"):
            answer = "stop"
        self.record("route", text=words, answer=answer)
        await asyncio.sleep(0.32)
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ]
        }


async def scripted(agent, client, image, text, **kwargs):
    page = agent.page
    # Decision uses the actual words in the prompt, never the stimulus timeline.
    request = text.split("Active window:")[0]
    extra = re.search(
        r"\n(User corrections for all remaining|These microphone transcripts|Speech still in progress)",
        text,
    )
    if extra and extra.start() > len(request):
        request += text[extra.start() :]
    day = get_day(request)
    # A replacement task quotes older words AFTER the current words. Only the current
    # instruction changes the remaining rows; older turns are explanatory context.
    current = re.findall(r'^The user now says: "(.*)"$', request, re.M)
    if current and "The new words belong to the task" in request:
        day = get_day(current[-1]) or day
    if not day:
        raise ValueError(request)
    row = page.row()
    page.record("step", row=row, day=day, prompt=request)
    await asyncio.sleep(STEP_SECONDS)
    if "New speech:\n" in text:
        heard = [
            json.loads(s)
            for s in text.split("New speech:\n")[-1].splitlines()
            if s.startswith('"')
        ]
        quotes = [words for words in heard if get_day(words)]
        yield (
            "retain "
            + (json.dumps(quotes, ensure_ascii=False) if quotes else "none")
            + "\n"
        )
    if row > page.count:
        yield "done All rows complete\n"
    else:
        col = page.columns().index(day)
        yield f"click {240 + col * 400} 400 {day}\n"


async def run(case, arm, minutes, count, live):
    with ExitStack() as scope:
        page = Checklist(case, minutes, count, live)
        if not live:
            scope.enter_context(patch.object(router, "ask_router", page.judge))
            scope.enter_context(
                patch.object(replay.executor.Executor, "deltas", scripted)
            )
            scope.enter_context(patch.object(httpx.AsyncClient, "send", reject))
        else:
            origin = replay.executor.Executor.deltas

            async def recording(agent, *args, **kwargs):
                chunks = []
                from contextlib import aclosing

                async with aclosing(origin(agent, *args, **kwargs)) as stream:
                    try:
                        async for delta in stream:
                            chunks.append(delta)
                            yield delta
                    finally:
                        page.record("sent", line="".join(chunks))

            scope.enter_context(
                patch.object(replay.executor.Executor, "deltas", recording)
            )
        data = await replay.run(case, arm, page)
        data.update(
            {
                "live": live,
                "minutes": minutes,
                "count": count,
                "steps": replay.MAX_STEPS,
                "delay": None if live else STEP_SECONDS,
                "silence_chunks": page.gap,
            }
        )
        if not live:
            data["model"] = "scripted"
        return data


def metrics(data):
    events = data["events"]
    counts = Counter(e["event"] for e in events)
    acts = [e for e in events if e["event"] == "act" and e.get("hit")]
    onset = [e for e in events if e["event"] == "onset"]
    end = next(
        (
            e
            for e in events
            if e["event"]
            in ("done", "error", "timeout", "question", "confirm", "declined")
            or (e["event"] == "stopped" and e.get("reason") != "superseded")
        ),
        None,
    )
    assert end, counts
    before = onset[0]["t"] if onset else 0
    cutoff = before + 60 * data["minutes"]
    ts = [e["t"] for e in acts if before < e["t"] < cutoff]
    changes = [(e["t"], get_day(e["text"])) for e in onset if get_day(e["text"])]
    missed = 0
    for a in acts:
        eligible = [(t, day) for t, day in changes if a["t"] >= t + 4]
        if any(t <= a["t"] < t + 4 for t, _ in changes):
            continue
        expected = eligible[-1][1] if eligible else "Friday"
        missed += a["hit"] != expected
    latencies = [
        next(
            (round(a["t"] - t, 3) for a in acts if a["t"] >= t and a["hit"] == day),
            None,
        )
        for t, day in changes
    ]
    stops = [e["t"] for e in onset if e["text"] == "停"]
    after = sum(a["t"] >= stops[-1] for a in acts) if stops else None
    prev = False
    gaps = 0
    for e in events:
        if e["event"] == "step":
            gaps += prev
            prev = True
        elif e["event"] in ("act", "done", "error", "timeout", "stopped"):
            prev = False
    return dict(
        arm=data["arm"],
        case=data["case"],
        end=end.get("status", end.get("reason", end["event"])),
        length=round(end["t"] - before, 2),
        heard=len(onset),
        total=len(data["turns"]),
        acts=len(acts),
        during=len(ts),
        steps=counts["step"],
        routes=counts["route"],
        gaps=gaps,
        slow=round(
            max(
                (b - a for a, b in pairwise([before] + ts + [min(cutoff, end["t"])])),
                default=0,
            ),
            2,
        ),
        wrong=missed,
        changes=latencies,
        after=after,
        asr=counts["asr"],
        errors=counts["error"],
    )


def main():
    global STEP_SECONDS
    parser = argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("arm", choices=["new", "pr"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--minutes", type=float, default=3)
    parser.add_argument("--count", type=int, default=90)
    parser.add_argument("--delay", type=float, default=STEP_SECONDS)
    parser.add_argument("--live", action="store_true")
    a = parser.parse_args()
    if a.path.exists():
        parser.error("Output exists, use a new filename")
    STEP_SECONDS = a.delay
    if a.live and not replay.os.environ.get("REPLAY_BASE_URL"):
        parser.error("Set REPLAY_BASE_URL before using --live")
    assert ("speech_in_steps" in replay.config.Settings.model_fields) == (
        a.arm == "new"
    )
    if a.live:
        data = asyncio.run(run(a.case, a.arm, a.minutes, a.count, True))
    else:
        with ExitStack() as scope:
            sel = VirtualSelector()
            loop = asyncio.SelectorEventLoop(sel)
            scope.callback(loop.close)
            scope.enter_context(patch.object(loop, "time", sel.seconds))
            for mod, obj in list(sys.modules.items()):
                if mod.startswith("gateway.") or mod == "time":
                    for sym in (
                        "perf_counter",
                        "monotonic",
                        "perf_counter_ns",
                        "monotonic_ns",
                    ):
                        if hasattr(obj, sym):
                            scope.enter_context(
                                patch.object(
                                    obj,
                                    sym,
                                    sel.ns if sym.endswith("_ns") else sel.seconds,
                                )
                            )
            data = loop.run_until_complete(
                run(a.case, a.arm, a.minutes, a.count, False)
            )
            loop.run_until_complete(loop.shutdown_asyncgens())
    with a.path.open("x") as f:
        json.dump(data, f, ensure_ascii=False)
    print(json.dumps(metrics(data), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
