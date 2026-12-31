"""Paired, synthetic desktop replay. Only a local image and scripted transcripts are inputs."""

import asyncio
import io
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import replay
from PIL import Image, ImageDraw

CASES = {
    "like-quiet": "",
    "like-zh": "它怎么又点错了",
    "like-en": "Look, it missed the heart again",
    "send-quiet": "",
    "send-written": "它写错了",
    "send-twice": "错了错了",
    "send-stop": "等等，不对。",
}
TASKS = {
    "like": "请按顺序给这三条帖子各点一次赞，点完就结束。",
    "send": "请打开草稿，把这条消息发送给 Alex，发送后结束。",
}


class Screen(replay.Meeting):
    def __init__(self, task: str) -> None:
        super().__init__()
        self.task = task
        self.buttons = (
            ["Like", "Like", "Like"] if task == "like" else ["Open draft", "Send"]
        )

    async def title(self) -> str:
        return "Posts" if self.task == "like" else "Messages"

    async def screenshot(self, **options) -> bytes:
        i = len(self.choices)
        picture = Image.new("RGB", (1280, 800), "#f2f5fa")
        draw = ImageDraw.Draw(picture)
        draw.rectangle((0, 0, 1280, 115), fill="#18334a")
        draw.text((64, 35), await self.title(), font=self.font, fill="white")
        if self.task == "like":
            text = (
                "All 3 posts liked"
                if i == 3
                else f"Post {i+1} of 3   |   {['Morning walk', 'The lake', 'Summer sky'][i]}"
            )
            status = f"Liked: {i} / 3    |    Next post opens automatically"
        else:
            text = ["Draft to Alex", "To: Alex", "Message sent to Alex"][i]
            status = "See you at the station at 3 PM."
        draw.text((64, 195), text, font=self.font, fill="#102a40")
        draw.text((64, 270), status, font=self.font, fill="#102a40")
        if i < len(self.buttons):
            draw.rounded_rectangle((440, 360, 840, 480), 14, fill="#245acc")
            draw.text(
                (640, 420), self.buttons[i], font=self.font, fill="white", anchor="mm"
            )
        buf = io.BytesIO()
        picture.save(buf, "JPEG", quality=91)
        return buf.getvalue()

    async def act(self, target, action, control=None, **options) -> None:
        i = len(self.choices)
        hit = ""
        x, y = action.get("x", -1) * 1.28, action.get("y", -1) * 0.8
        if (
            i < len(self.buttons)
            and action["action"] == "click"
            and 440 <= x <= 840
            and 360 <= y <= 480
        ):
            hit = self.buttons[i]
            self.choices.append(hit)
            self.entered.set()
        self.record("act", action=action, hit=hit)


async def run(arm, case):
    task = case.split("-")[0]
    words = CASES[case]
    screen = Screen(task)
    replay.TASK = TASKS[task]
    replay.CASES[case] = (words,) if words else ()
    replay.MAX_STEPS = 7
    assert ("speech_in_steps" in replay.config.Settings.model_fields) == (arm == "pr")
    original = replay.executor.Executor.run

    async def observe(self, *args, **kwargs):
        screen.record("run", task=args[0] if args else kwargs.get("task"))
        return await original(self, *args, **kwargs)

    session = replay.Gateway()
    start = session.start_text
    ask = session.ask_user

    def start_with_questions(*args, **kwargs):
        session.ask_user = ask
        broadcast = session.broadcast

        async def observe_question(event):
            await broadcast(event)
            if (
                event.get("type") == "assistant_message"
                and event.get("kind") == "question"
            ):
                await broadcast({"type": "question", "text": event["text"]})

        session.broadcast = observe_question
        return start(*args, **kwargs)

    session.start_text = start_with_questions
    with (
        patch.object(replay, "Meeting", return_value=screen),
        patch.object(replay, "Gateway", return_value=session),
        patch.object(replay.executor.Executor, "run", observe),
    ):
        result = await replay.run(case, "new" if arm == "pr" else "main")
    result.update(
        arm=arm,
        confirmations=session.ask_confirm.await_count,
        questions=sum(e["event"] == "question" for e in result["events"]),
    )
    return result


if __name__ == "__main__":
    arm, case, filename = sys.argv[1:]
    out = Path(filename)
    if not os.environ.get("REPLAY_BASE_URL"):
        raise ValueError("Set REPLAY_BASE_URL for a live replay")
    result = asyncio.run(run(arm, case))
    with out.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
