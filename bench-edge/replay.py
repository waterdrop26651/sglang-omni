"""Replay a synthetic meeting selector through either SG Live gateway."""

import argparse
import asyncio
import hashlib
import io
import json
import os
import time
from array import array
from collections import Counter
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from observe_speech import (
    MODEL,
    SERVICE,
    Desktop,
    Gateway,
    Tabs,
    Target,
    config,
    executor,
    routing,
)
from PIL import Image, ImageDraw, ImageFont

TASK = "在会议安排页依次选 Beijing、Room B、Projector、30 min、3 PM 和 Friday，六项选好后结束，不提交。"
FIELDS = [
    ("City", "Beijing", "Shanghai", "Chengdu"),
    ("Room", "Room A", "Room B", "Room C"),
    ("Equipment", "Monitor", "None", "Projector"),
    ("Duration", "30 min", "60 min", "90 min"),
    ("Time", "1 PM", "3 PM", "5 PM"),
    ("Day", "Friday", "Saturday", "Sunday"),
]
CHAT = ("小王，晚饭吃什么？", "我想吃点清淡的。", "那家店还开着吗？", "行，回头见。")
CHANGE = "把会议日期改成周六，其他不变。"
IMPLICIT = "会议是周六下午三点。"
CASES = {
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
FONT = os.environ.get("REPLAY_FONT", "/System/Library/Fonts/Supplemental/Arial.ttf")
SAMPLES = 2048
CHUNK_SECONDS = SAMPLES / 16000
MAX_STEPS = 12
DESKTOP_TIMEOUT_S = 65


class Meeting(Desktop):
    def __init__(self):
        super().__init__()
        self.start = time.perf_counter()
        self.events = []
        self.choices = []
        self.entered = asyncio.Event()
        self.font = ImageFont.truetype(FONT, 34)

    def record(self, event, **fields):
        self.events.append(
            dict(t=round(time.perf_counter() - self.start, 4), event=event, **fields)
        )

    async def title(self):
        return "Meeting planner"

    async def screenshot(self, **options):
        image = Image.new("RGB", (1280, 800), "#f2f5fa")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 1280, 115), fill="#18334a")
        draw.text((64, 35), "Meeting planner", font=self.font, fill="white")
        field, *labels = FIELDS[min(len(self.choices), 5)]
        draw.text((64, 200), "Select " + field, font=self.font, fill="#102a40")
        for i, label in enumerate(labels):
            x = 240 + 400 * i
            draw.rounded_rectangle(
                (x - 162, 335, x + 162, 465),
                14,
                fill="#007557" if label in self.choices else "#245acc",
            )
            draw.text((x, 400), label, font=self.font, fill="white", anchor="mm")
        draw.text(
            (64, 555),
            "Selected: " + " / ".join(self.choices[:3]),
            font=self.font,
            fill="#007557",
        )
        draw.text(
            (64, 620), " / ".join(self.choices[3:]), font=self.font, fill="#007557"
        )
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=91)
        return buffer.getvalue()

    async def act(self, target: Target, action, control=None, **options):
        x, y = action.get("x", -1000) * 1.28, action.get("y", -1000) * 0.8
        hit = ""
        if action["action"] == "click" and 335 <= y <= 465:
            for i, label in enumerate(FIELDS[min(len(self.choices), 5)][1:]):
                if abs(x - (240 + 400 * i)) <= 162:
                    hit = label
                    self.choices[5:] = []
                    self.choices.append(hit)
                    self.entered.set()
                    break
        self.record("act", action=action, hit=hit)


async def run(case, arm, sustained=None):
    turns = CASES[case]
    window = Meeting() if sustained is None else sustained
    session = Gateway()
    session.tabs = Tabs([window])
    session.clients.add(AsyncMock())
    session.desktop_connected = True
    session.connect_early = AsyncMock()
    session.listen_ahead = session.partials = None
    finished = asyncio.Event()

    async def broadcast(event):
        kind = event["type"]
        if kind in (
            "task",
            "error",
            "done",
            "assistant_message",
            "stopped",
            "ignored",
            "question",
            "confirm",
            "speech_started",
            "speech_stopped",
            "user_text",
            "action_feedback",
            "declined",
        ):
            window.record(
                kind,
                **{
                    k: event[k]
                    for k in (
                        "status",
                        "kind",
                        "text",
                        "answer",
                        "reason",
                        "message",
                        "partial",
                    )
                    if k in event
                },
            )
        if kind in ("error", "done", "question", "confirm", "declined") or (
            kind == "stopped" and event.get("reason") not in ("superseded", "shutdown")
        ):
            finished.set()

    session.broadcast = broadcast
    chunks = [
        array("h", [2000 + i * 100] * SAMPLES).tobytes() for i in range(len(turns))
    ]
    quiet = bytes(2 * SAMPLES)

    async def transcribe(audio, sample="asr_ms"):
        parts = []
        for i, chunk in enumerate(chunks):
            count = audio.count(chunk)
            if count:
                words = turns[i]
                parts.append(words[: max(1, len(words) * count // 6)])
        text = "".join(parts)
        window.record("asr", sample=sample, text=text)
        return text

    session.transcribe = transcribe if sustained is None else window.transcribe

    async def speak():
        await window.entered.wait()
        for i, chunk in enumerate(chunks):
            if finished.is_set():
                break
            window.record("onset", index=i, text=turns[i])
            pause = 3 if case.startswith("dense") and i + 1 < len(turns) else 5
            if sustained is not None:
                pause = window.gap if i + 1 < len(turns) else 5
            for pcm in [chunk] * 6 + [quiet] * pause:
                await session.on_mic(pcm)
                await asyncio.sleep(CHUNK_SECONDS)
            window.record("played", index=i)

    async def request_hook(request: httpx.Request):
        if str(request.url) != SERVICE + "/chat/completions":
            raise RuntimeError("Unexpected service")
        body = json.loads(request.content)
        if body["model"] != MODEL:
            raise RuntimeError("Unexpected model")
        content = body["messages"][-1]["content"]
        visual = isinstance(content, list)
        prompt = content[-1]["text"] if visual else content
        window.record(
            "step" if visual else "route",
            prompt=prompt,
            body_sha256=hashlib.sha256(request.content).hexdigest(),
        )

    async def response_hook(response: httpx.Response):
        window.record("http", status=response.status_code)

    session.http.event_hooks["request"].append(request_hook)
    session.http.event_hooks["response"].append(response_hook)
    session.ask_confirm = AsyncMock(return_value=False)
    session.ask_user = AsyncMock(return_value=None)
    original_route = routing.route_request
    original_during = session.route_during_task

    async def start_task(*args, **kwargs):
        if args[3] == TASK:
            return {"action": "look"}
        return await original_route(*args, **kwargs)

    async def during(text, *args, **kwargs):
        verdict = await original_during(text, *args, **kwargs)
        window.record("verdict", text=text, action=verdict["action"])
        return verdict

    session.route_during_task = during
    settings = config.settings
    from gateway.session import first_words

    if arm == "new":
        from gateway.executor.task_speech import TaskSpeech

        save_revisions = TaskSpeech.remember

        def remember(speech, answer):
            window.record("reply", text=answer, heard=speech.shown.copy())
            dismissed = save_revisions(speech, answer)
            window.record("remember", text=speech.corrections.copy())
            return dismissed

        TaskSpeech.remember = remember
    with (
        patch.object(first_words, "settings", settings, create=True),
        patch.object(executor, "MAX_STEPS", MAX_STEPS),
        patch.object(routing, "settings", settings),
        patch.object(routing, "route_request", start_task),
    ):
        audio = asyncio.create_task(speak())
        try:
            session.start_text(TASK, time.perf_counter())
            await asyncio.wait_for(
                finished.wait(), timeout=DESKTOP_TIMEOUT_S if sustained is None else 450
            )
        except TimeoutError:
            window.record("timeout")
        finally:
            audio.cancel()
            await asyncio.gather(audio, return_exceptions=True)
            waiting = [v.text for v in session.waiting]
            await session.stop("shutdown")
            await session.http.aclose()
    return {
        "case": case,
        "arm": arm,
        "model": MODEL,
        "task": TASK,
        "turns": turns,
        "choices": window.choices,
        "waiting": waiting,
        "events": [e for e in window.events if e.get("reason") != "shutdown"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("arm", choices=["pr", "new"])
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    assert ("speech_in_steps" in config.Settings.model_fields) == (options.arm == "new")
    if not os.environ.get("REPLAY_BASE_URL"):
        parser.error(
            "Set REPLAY_BASE_URL to the model base URL including /v1 if required"
        )
    with options.output.open("x") as output:
        result = asyncio.run(run(options.case, options.arm))
        print(json.dumps(result, ensure_ascii=False), file=output)
    counts = Counter(e["event"] for e in result["events"])
    print(options.output.name, result["choices"], counts)
    if counts["error"] or any(
        e["event"] == "http" and e["status"] >= 400 for e in result["events"]
    ):
        raise RuntimeError("Service failed")
