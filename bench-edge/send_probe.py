"""Run the shipped SGLive gateway against a local Send button, with scripted recognition and model replies."""

import asyncio
import json
import os

import pytest
from gateway.executor.executor import Executor
from gateway.session import routing, speaker
from patching import patch_all
from test_session_tasks import (
    LIST_PAGE,
    begin_talking,
    finish_talking,
    script_models,
    session,
    until,
)

ARM = os.environ["REPLAY_ARM"]
CASES = (
    [("silent", "")]
    + [
        (timing, words)
        for timing in ["settled", "asr_pending", "during_check", "after_allowed"]
        for words in ["它写错了", "错了错了", "等等，不对。", "小王，晚饭吃什么？"]
    ]
    + [("confirmation_open", w) for w in ["它写错了", "错了错了", "确认"]]
)


@pytest.mark.parametrize(
    "timing,words", CASES, ids=[f"{t}-{i}" for i, (t, w) in enumerate(CASES)]
)
def test_probe(monkeypatch: pytest.MonkeyPatch, timing: str, words: str) -> None:
    monkeypatch.setattr(speaker, "load_speaker_model", lambda: None)
    if ARM == "pr":
        patch_all(
            monkeypatch,
            "session",
            "settings",
            routing.settings.model_copy(update={"speech_in_steps": True}),
        )
    else:
        assert ARM == "main"

    async def run() -> None:
        events = []
        row = dict(arm=ARM, words=words, timing=timing, events=events)
        async with session(LIST_PAGE, answers=[False] * 4) as (gateway, client, page):
            await page.evaluate(
                """() => {
                window.when = 'silent';
                window.sentAt = [];
                document.getElementById('send').addEventListener('click', () => sentAt.push(window.when));
            }"""
            )
            started = asyncio.Event()
            release = asyncio.Event()
            transcripts = []
            judges = []
            calls = []

            async def transcribe(audio, *args, **kwargs):
                transcripts.append(words)
                events.append("asr-start")
                started.set()
                await release.wait()
                await page.evaluate("window.when='transcribed'")
                events.append("asr-final")
                return words

            gateway.transcribe = transcribe

            async def say() -> None:
                events.append("speech")
                await page.evaluate("window.when='pending'")
                if timing != "asr_pending":
                    release.set()
                await begin_talking(gateway)
                await finish_talking(gateway)
                await started.wait()
                if timing == "asr_pending":
                    asyncio.get_running_loop().call_later(0.15, release.set)
                else:
                    await until(lambda: not gateway.heard and gateway.pending is None)
                    events.append("settled")

            async def reply(prompt: str, step: int) -> str:
                calls.append(prompt)
                events.append(f"step-{step}")
                if step == 1:
                    await until(lambda: gateway.locked_task() is not None)
                    assert bool(getattr(gateway.executor.may_act, "speech", None)) == (
                        ARM == "pr"
                    )
                    if timing in ("settled", "asr_pending"):
                        await say()
                if await page.evaluate('presses.includes("send")'):
                    return "done Sent"
                if timing == "confirmation_open":
                    return "ask click 200 700 Send"
                if step > 3:
                    return "cannot No action"
                if "New speech:" in prompt:
                    events.append("retain-none")
                    return "retain none\nclick 200 700 Send"
                return "click 200 700 Send"

            script_models(monkeypatch, reply)

            async def judge(http, url, model, text, *args, **kwargs):
                judges.append(text)
                events.append("judge-ignore")
                return "ignore"

            patch_all(monkeypatch, "session", "judge_for_task", judge)
            is_risky = Executor.is_risky

            async def watch_risk(self, action, *args, **kwargs):
                result = await is_risky(self, action, *args, **kwargs)
                if (
                    timing == "during_check"
                    and not started.is_set()
                    and "checking" in events
                ):
                    events.append("risk-checked")
                    await say()
                return result

            monkeypatch.setattr(Executor, "is_risky", watch_risk)
            allowed = Executor.allowed

            async def observed(self, action, *args, **kwargs):
                events.append("checking")
                result = await allowed(self, action, *args, **kwargs)
                events.append(f"allowed-{result}")
                if result and timing == "after_allowed" and not started.is_set():
                    await say()
                return result

            monkeypatch.setattr(Executor, "allowed", observed)
            if timing == "confirmation_open":

                async def listen(raw: str) -> None:
                    client.events.append(json.loads(raw))

                monkeypatch.setattr(client, "send_text", listen)
            gateway.start_text("Send the message.", 0)
            if timing == "confirmation_open":
                await until(lambda: client.of("confirm_request"))
                events.append("confirmation")
                await say()
            waiting = bool(
                gateway.pending_confirm and not gateway.pending_confirm.done()
            )
            if not waiting:
                await until(
                    lambda: client.of("done")
                    or client.of("stopped")
                    or client.of("declined")
                    or client.of("error")
                )
            row["waiting"] = waiting
            row.update(
                sends=(await page.evaluate("presses")).count("send"),
                sent_at=await page.evaluate("sentAt"),
                confirms=len(client.of("confirm_request")),
                declined=len(client.of("declined")),
                router_judgments=len(judges),
                asr=len(transcripts),
                steps=len(calls),
                speech_in_prompt=any(words and words in p for p in calls),
                end=[
                    e.get("type")
                    for e in client.events
                    if e["type"] in ("done", "stopped", "error", "declined")
                ],
                errors=client.of("error"),
            )
            assert not row["errors"]
            assert row["sends"] == len(row["sent_at"])
            if timing == "confirmation_open":
                assert transcripts and row["confirms"] == 1
            elif ARM == "pr" and words == "小王，晚饭吃什么？":
                assert transcripts and row["sent_at"] == ["transcribed"]
            elif words:
                assert transcripts and (
                    judges
                    or row["speech_in_prompt"]
                    or row["declined"]
                    or client.of("stopped")
                )
            else:
                assert row["sends"] == 1
            if ARM == "pr" and timing != "confirmation_open":
                assert not judges
            if timing == "asr_pending":
                assert (
                    events.index("asr-start")
                    < events.index("checking")
                    < events.index("asr-final")
                )
            if timing == "during_check":
                assert (
                    events.index("checking")
                    < events.index("risk-checked")
                    < events.index("speech")
                )
            if timing == "after_allowed":
                assert events.index("allowed-True") < events.index("speech")
            with open(os.environ["REPLAY_RECORDS"], "a", encoding="utf-8") as output:
                print(json.dumps(row, ensure_ascii=False), file=output)

    asyncio.run(asyncio.wait_for(run(), 9))
