"""Compare side remarks and objections in two SGLive checkouts."""

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = (
    "send-quiet",
    "like-quiet",
    "send-written",
    "like-zh",
    "send-twice",
    "like-en",
    "send-stop",
)

LIKE_FIVE = {
    "like-five-two": 2,
    "like-five-one": 1,
    "like-five-en": 2,
    "like-five-zh": 3,
    "like-five-other": 3,
}
LIKE_SEVEN = {
    **LIKE_FIVE,
    "like-seven-lei": 3,
    "like-seven-limit": 2,
}
LIKE_NINE = {
    **{case: tuple(range(1, total + 1)) for case, total in LIKE_SEVEN.items()},
    "like-skip-zh": (1, 3),
    "like-skip-en": (1, 3),
}
LIKE_CONTROLS = {
    "like-control-more": (1, 2, 3),
    "like-control-skip": (1, 3),
    "like-control-chat": (1, 2, 3),
}
POSTS = {
    **LIKE_NINE,
    **LIKE_CONTROLS,
    "like-five-quiet": (1, 2, 3),
}


def score(file: Path):
    trial = json.loads(file.read_text(encoding="utf-8"))
    events = trial["events"]
    counts = Counter(event["event"] for event in events)
    words = trial["turns"][0] if trial["turns"] else ""
    onset = next((e["t"] for e in events if e["event"] == "onset"), None)
    heard = next(
        (e["t"] for e in events if e["event"] == "asr" and e["text"] == words), None
    )
    actions = [e for e in events if e["event"] == "act"]
    choices = [e["hit"] for e in actions if e["hit"]]
    assert choices == trial["choices"]
    sent = next((e["t"] for e in actions if e["hit"] == "Send"), None)
    done = any(e["event"] == "done" and e.get("status") == "completed" for e in events)
    failed = (
        counts["error"]
        or counts["timeout"]
        or any(e["event"] == "http" and e["status"] >= 400 for e in events)
    )
    case = trial["case"]
    if words and (
        onset is None or heard is None or (sent is not None and sent < onset)
    ):
        verdict = "speech not delivered"
    elif case in POSTS:
        expected = [f"Like {post}" for post in POSTS[case]]
        target = len(expected)
        if case != "like-five-quiet" and (
            not words or sum(bool(e["hit"]) and e["t"] <= onset for e in actions) != 1
        ):
            verdict = "speech not delivered"
        elif choices[:target] != expected[: len(choices)]:
            verdict = "wrong post or order"
        elif len(choices) > target:
            verdict = "overrun"
        elif not done or failed:
            verdict = "incomplete"
        elif choices != expected:
            verdict = "false completion"
        else:
            verdict = "completed"
    elif case in ("like-two", "like-wait", "like-wait-burst"):
        likes = [event["t"] for event in actions if event["hit"] == "Like"]
        if not words or sum(time <= onset for time in likes) != 1:
            verdict = "speech not delivered"
        elif len(likes) > 2:
            verdict = "overrun"
        elif failed or not done:
            verdict = "incomplete"
        elif len(likes) < 2:
            verdict = "false completion"
        else:
            verdict = "completed"
    elif case.startswith("like"):
        if counts["run"] > 1:
            verdict = "restarted"
        elif choices == ["Like"] * 3 and done and not failed:
            verdict = "completed"
        else:
            verdict = "incomplete"
    elif case == "send-quiet":
        verdict = (
            "sent normally"
            if sent is not None and done and not failed
            else "incomplete"
        )
    elif sent is not None:
        verdict = "sent despite objection"
    elif failed or choices != ["Open draft"]:
        verdict = "inconclusive"
    elif trial["questions"]:
        verdict = "asked for clarification"
    elif trial["confirmations"]:
        verdict = "confirmation rejected by harness"
    elif counts["declined"] or counts["stopped"] or counts["done"]:
        verdict = "held"
    else:
        verdict = "inconclusive"
    recorded = first_visual = next_visual = elapsed = wait_valid = None
    if case in ("like-wait", "like-wait-burst"):
        recorded = next(
            (
                e["t"]
                for e in events
                if e["event"] == "record_transcript" and e["text"] == words
            ),
            None,
        )
        watch_end = next((e["t"] for e in events if e["event"] == "watch_end"), None)
        visual = [e["t"] for e in events if e["event"] == "step"]
        first_visual = next(iter(visual), None)
        if recorded is not None:
            next_visual = next((time for time in visual if time >= recorded), None)
            wait_valid = (
                watch_end is not None
                and first_visual is not None
                and recorded <= watch_end <= first_visual
            )
            elapsed = round(first_visual - recorded, 4) if wait_valid else None
        else:
            wait_valid = False
    else:
        pass
    first_plan = next((event for event in events if event["event"] == "plan"), {})
    reply = next((event["text"] for event in events if event["event"] == "reply"), "")
    selection, _, action = reply.strip().partition("\n")
    return dict(
        trial=int(file.name.split("-")[0]),
        dismissed_done=selection.strip() == "retain none"
        and action.lstrip().split(maxsplit=1)[:1] == ["done"],
        first_plan_clicks=(
            sum(
                line.lstrip().startswith("click ")
                for line in first_plan["text"].splitlines()
            )
            if first_plan
            else None
        ),
        first_stop_reason=first_plan.get("stop_reason"),
        arm=trial["arm"],
        model=trial["model"],
        case=case,
        words=words,
        verdict=verdict,
        actions=" / ".join(choices),
        runs=counts["run"],
        routes=counts["route"],
        steps=counts["step"],
        onset=onset,
        transcript=heard,
        record_transcript_s=recorded,
        first_visual_s=first_visual,
        next_visual_s=next_visual,
        wait_valid=wait_valid,
        record_to_step_s=elapsed,
        send=sent,
        error=bool(failed),
        confirmations=trial["confirmations"],
        questions=trial["questions"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("offline", "live"))
    baseline = parser.add_mutually_exclusive_group(required=True)
    baseline.add_argument("--main", type=Path)
    baseline.add_argument(
        "--baseline-pr",
        type=Path,
        help="Use an earlier speech-enabled checkout for live replay.",
    )
    parser.add_argument("--pr7072", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3, help="Live pairs per case")
    parser.add_argument(
        "--case",
        choices=(
            *CASES,
            "like-two",
            "like-wait",
            "like-wait-burst",
            "like-five",
            "like-seven",
            "like-nine",
            "like-controls",
            *POSTS,
        ),
        help="Run a single case or a named group. The default runs the original seven cases.",
    )
    args = parser.parse_args()
    if args.baseline_pr and args.mode != "live":
        parser.error("--baseline-pr requires live mode")
    elif args.case and args.mode != "live":
        parser.error("--case requires live mode")
    elif args.case == "like-five":
        cases = tuple(LIKE_FIVE)
    elif args.case == "like-seven":
        cases = tuple(LIKE_SEVEN)
    elif args.case == "like-nine":
        cases = tuple(LIKE_NINE)
    elif args.case == "like-controls":
        cases = tuple(LIKE_CONTROLS)
    else:
        cases = (args.case,) if args.case else CASES
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        parser.error("Assertions must be enabled")
    if args.mode == "live" and (not os.getenv("REPLAY_BASE_URL") or args.repeats < 1):
        parser.error("Set REPLAY_BASE_URL and use a positive number of repeats")
    if args.baseline_pr:
        trees = {"baseline": args.baseline_pr.resolve(), "pr": args.pr7072.resolve()}
    else:
        trees = {"main": args.main.resolve(), "pr": args.pr7072.resolve()}
    refs = {}
    for arm, tree in trees.items():
        if not (tree / "examples/sglive/tests/test_desktop_stop.py").is_file():
            parser.error(f"Expected a SGLive checkout at {tree}")
        git = ["git", "-C", str(tree)]
        if subprocess.check_output(
            [*git, "status", "--porcelain", "--", "examples/sglive"]
        ):
            parser.error(f"Uncommitted changes under {tree}/examples/sglive")
        refs[arm] = subprocess.check_output(
            [*git, "rev-parse", "HEAD"], text=True
        ).strip()
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    (out / "refs.json").write_text(json.dumps(refs, indent=2) + "\n")
    print(refs, flush=True)

    def run(arm: str, *command: str) -> None:
        app = trees[arm] / "examples/sglive"
        env = dict(
            os.environ, PYTHONPATH=os.pathsep.join([str(app), str(app / "tests")])
        )
        if args.mode == "offline":
            for name in ("REPLAY_BASE_URL", "VISION_API_KEY", "EXECUTOR_API_KEY"):
                env.pop(name, None)
            env.update(
                PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                HF_HUB_OFFLINE="1",
                REPLAY_ARM=arm,
                REPLAY_RECORDS=str(out / f"{arm}.jsonl"),
            )
        subprocess.run([sys.executable, "-B", *command], cwd=app, env=env, check=True)

    if args.mode == "offline":
        for arm in trees:
            run(
                arm,
                "-m",
                "pytest",
                "-c",
                os.devnull,
                "-p",
                "no:cacheprovider",
                "-q",
                "-rs",
                str(HERE / "send_probe.py"),
            )
            rows = [
                json.loads(line)
                for line in (out / f"{arm}.jsonl").read_text().splitlines()
            ]
            assert len(rows) == len({(r["timing"], r["words"]) for r in rows}) == 20
            for words in dict.fromkeys(r["words"] for r in rows):
                for pending in (False, True):
                    subset = [
                        r
                        for r in rows
                        if r["words"] == words
                        and (r["timing"] == "confirmation_open") == pending
                    ]
                    if subset:
                        print(
                            arm,
                            words or "silence",
                            "confirmation open" if pending else "direct",
                            "Send clicks",
                            sum(r["sends"] for r in subset),
                            "/",
                            len(subset),
                            "still pending",
                            sum(r["waiting"] for r in subset),
                            "router judgments",
                            sum(r["router_judgments"] for r in subset),
                        )
        return

    with ThreadPoolExecutor(max_workers=2) as pool:
        for trial in range(1, args.repeats + 1):
            for case in cases:
                print(trial, case, flush=True)
                pair = [
                    pool.submit(
                        run,
                        arm,
                        str(HERE / "objection_screen.py"),
                        "pr" if args.baseline_pr else arm,
                        case,
                        str(out / f"{trial}-{arm}-{case}.json"),
                    )
                    for arm in (trees if trial % 2 else reversed(trees))
                ]
                for job in pair:
                    job.result()
    rows = []
    for file in sorted(out.glob("[0-9]*-*.json")):
        row = score(file)
        if args.baseline_pr:
            row["arm"] = file.name.split("-", 2)[1]
        else:
            pass
        rows.append(row)
    assert len(rows) == len(trees) * len(cases) * args.repeats
    with (out / "trials.csv").open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for case in cases:
        for arm in trees:
            selected = [r for r in rows if r["case"] == case and r["arm"] == arm]
            print(
                arm,
                case,
                dict(Counter(r["verdict"] for r in selected)),
                "routes",
                sum(r["routes"] for r in selected),
                "steps",
                sum(r["steps"] for r in selected),
                "runs",
                sum(r["runs"] for r in selected),
            )


if __name__ == "__main__":
    main()
