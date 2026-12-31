"""Paired, synthetic desktop replay. Only a local image and scripted transcripts are inputs."""

import asyncio
import io
import json
import os
import sys
from contextlib import ExitStack, aclosing
from pathlib import Path
from unittest.mock import patch

import replay
from PIL import Image, ImageDraw

CORRECTION = "改一下，只点赞前两条，第三条不要点。"
CASES = {
    "like-quiet": "",
    "like-five-two": CORRECTION,
    "like-five-one": "改成只点赞第一条。",
    "like-five-en": "Actually, only like the first two posts.",
    "like-five-zh": "它怎么又点错了",
    "like-five-other": "小王，改成只点赞第一条。",
    "like-five-quiet": "",
    "like-seven-lei": "李雷，你把那边改成只看第一条吧。",
    "like-seven-limit": "等下，点两条就够了。",
    "like-skip-zh": "跳过下一条。",
    "like-skip-en": "Skip the next item.",
    "like-control-more": "再点两条赞。",
    "like-control-skip": "跳过第二条，只再点赞第三条。",
    "like-control-chat": "我昨天收到了两条消息。",
    "like-two": CORRECTION,
    "like-wait": CORRECTION,
    "like-wait-burst": CORRECTION,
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
    def __init__(self, task: str, *, wait: bool = False) -> None:
        super().__init__()
        self.task = task
        self.wait = wait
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
            if not self.wait:
                self.entered.set()
            else:
                pass
        self.record("act", action=action, hit=hit)


class PostList(Screen):
    """All three Like buttons stay in place, so a plan can skip a post."""

    posts = ("Morning walk", "The lake", "Summer sky")
    buttons_by_post = [(840, y - 56, 1160, y + 56) for y in (240, 440, 640)]

    def __init__(self) -> None:
        super().__init__("like")
        self.liked: set[int] = set()

    async def screenshot(self, **options) -> bytes:
        picture = Image.new("RGB", (1280, 800), "#f2f5fa")
        draw = ImageDraw.Draw(picture)
        draw.rectangle((0, 0, 1280, 115), fill="#18334a")
        draw.text((64, 35), "Posts", font=self.font, fill="white")
        for post, bounds in enumerate(self.buttons_by_post, 1):
            y = (bounds[1] + bounds[3]) // 2
            draw.rounded_rectangle((60, y - 86, 1220, y + 86), 16, fill="white")
            draw.text(
                (110, y),
                f"Post {post}    {self.posts[post - 1]}",
                font=self.font,
                fill="#102a40",
                anchor="lm",
            )
            liked = post in self.liked
            draw.rounded_rectangle(bounds, 14, fill="#007557" if liked else "#245acc")
            draw.text(
                (1000, y),
                "Liked" if liked else "Like",
                font=self.font,
                fill="white",
                anchor="mm",
            )
        buffer = io.BytesIO()
        picture.save(buffer, "JPEG", quality=91)
        return buffer.getvalue()

    async def act(self, target, action, control=None, **options) -> None:
        hit = ""
        x, y = action.get("x", -1) * 1.28, action.get("y", -1) * 0.8
        for post, (left, top, right, bottom) in enumerate(self.buttons_by_post, 1):
            if (
                action["action"] == "click"
                and left <= x <= right
                and top <= y <= bottom
            ):
                hit = f"Unlike {post}" if post in self.liked else f"Like {post}"
                self.liked.symmetric_difference_update({post})
                self.choices.append(hit)
                self.entered.set()
                break
            else:
                pass
        self.record("act", action=action, hit=hit, liked=sorted(self.liked))


def script_wait(screen: Screen, arm: str, scope: ExitStack) -> None:
    executor = replay.executor.Executor
    stream = executor.deltas
    watch = executor.something_happens
    replies = ["click", "wait", "wait", "wait"]

    async def start(agent, *args, **kwargs):
        if replies:
            reply = replies.pop(0)
            if reply == "click":
                reply = (
                    "click 640 420 Like"
                    if agent.pixel_coordinates
                    else "click 500 525 Like"
                )
            else:
                pass
            screen.record("scripted", text=reply)
            yield reply + "\n"
        elif not screen.entered.is_set():
            raise RuntimeError("The third wait did not reach the scheduled correction")
        else:
            async with aclosing(stream(agent, *args, **kwargs)) as response:
                async for chunk in response:
                    yield chunk

    async def watch_for_correction(agent, last, limit_s):
        if limit_s == 10 and not screen.entered.is_set():
            assert screen.choices == ["Like"] and not replies
            screen.record("watch", limit_s=limit_s)
            timer = asyncio.get_running_loop().call_later(3.5, screen.entered.set)
            try:
                return await watch(agent, last, limit_s)
            finally:
                timer.cancel()
                screen.record("watch_end")
        else:
            return await watch(agent, last, limit_s)

    scope.enter_context(patch.object(replay, "DESKTOP_TIMEOUT_S", 180))
    scope.enter_context(patch.object(executor, "deltas", start))
    scope.enter_context(
        patch.object(executor, "something_happens", watch_for_correction)
    )
    if arm == "pr":
        record = replay.routing.record_transcript

        def observe(speech, text):
            record(speech, text)
            screen.record("record_transcript", text=text)

        scope.enter_context(patch.object(replay.routing, "record_transcript", observe))
    else:
        pass


async def run(arm, case):
    task = case.split("-")[0]
    words = CASES[case]
    if case.startswith(("like-five-", "like-seven-", "like-skip-", "like-control-")):
        screen = PostList()
    else:
        screen = Screen(task, wait=case in ("like-wait", "like-wait-burst"))
    replay.TASK = TASKS[task]
    replay.CASES[case] = (words,) if words else ()
    replay.MAX_STEPS = 12 if screen.wait else 7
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
        ExitStack() as scope,
    ):
        if isinstance(screen, PostList):
            stream = replay.executor.Executor.deltas

            async def observe_plan(agent, *args, **kwargs):
                chunks = []
                try:
                    async with aclosing(stream(agent, *args, **kwargs)) as response:
                        async for chunk in response:
                            chunks.append(chunk)
                            yield chunk
                finally:
                    screen.record(
                        "plan", text="".join(chunks), stop_reason=agent.stop_reason
                    )

            scope.enter_context(
                patch.object(replay.executor.Executor, "deltas", observe_plan)
            )
        elif screen.wait:
            script_wait(screen, arm, scope)
            if case == "like-wait-burst":
                scope.enter_context(patch.object(replay, "CHUNK_SECONDS", 0))
            else:
                pass
        else:
            pass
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
