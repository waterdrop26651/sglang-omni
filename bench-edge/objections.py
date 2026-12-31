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
    return dict(
        trial=int(file.name.split("-")[0]),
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
        send=sent,
        error=bool(failed),
        confirmations=trial["confirmations"],
        questions=trial["questions"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("offline", "live"))
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--pr7072", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3, help="Live pairs per case")
    args = parser.parse_args()
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        parser.error("Assertions must be enabled")
    if args.mode == "live" and (not os.getenv("REPLAY_BASE_URL") or args.repeats < 1):
        parser.error("Set REPLAY_BASE_URL and use a positive number of repeats")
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
            for case in CASES:
                print(trial, case, flush=True)
                pair = [
                    pool.submit(
                        run,
                        arm,
                        str(HERE / "objection_screen.py"),
                        arm,
                        case,
                        str(out / f"{trial}-{arm}-{case}.json"),
                    )
                    for arm in (trees if trial % 2 else reversed(trees))
                ]
                for job in pair:
                    job.result()
    rows = [score(file) for file in sorted(out.glob("[0-9]*-*.json"))]
    assert len(rows) == len(trees) * len(CASES) * args.repeats
    with (out / "trials.csv").open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for case in CASES:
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
