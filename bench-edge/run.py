"""Run one scenario or the two-pass schedule, using a fresh gateway process per trial."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

from audit import TARGET

HERE = Path(__file__).resolve().parent
REVISIONS = {
    "pr": "842eb6ef13d04b077a541af99fa496c9a8922537",
    "new": "c92f6ae6c3e404a61a3b363bf6f8ed18c75246ff",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr6938", type=Path, help="Root of the #6938 checkout")
    parser.add_argument("--pr7072", type=Path, help="Root of the #7072 checkout")
    parser.add_argument(
        "--case", choices=[*TARGET, "all", "breath-correct", "check"], default="dense"
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    trees = {
        k: v.resolve() for k, v in [("pr", args.pr6938), ("new", args.pr7072)] if v
    }
    if not trees:
        parser.error("Supply --pr6938 or --pr7072 or both")
    if args.case != "check" and not os.environ.get("REPLAY_BASE_URL", "").strip():
        parser.error(
            "Set REPLAY_BASE_URL to a vision-capable Chat Completions API base"
        )
    if not __debug__:
        parser.error("Assertions must be enabled")
    for arm, tree in trees.items():
        if not (tree / "examples/sglive/tests/test_desktop_stop.py").is_file():
            parser.error(f"Expected a SGLang Omni checkout at {tree}")
        sha = subprocess.check_output(
            ["git", "-C", str(tree), "rev-parse", "HEAD"], text=True
        ).strip()
        if sha != REVISIONS[arm]:
            print(
                f"{arm} checkout {sha} differs from measured {REVISIONS[arm]}",
                file=sys.stderr,
            )
    if args.case == "all":
        schedule = list(csv.reader((HERE / "schedule.csv").read_text().splitlines()))
        assert len(schedule) == 48 and set(map(tuple, schedule)) == {
            (r, c, a) for r in ("r1", "r2") for c in TARGET for a in REVISIONS
        }
    else:
        schedule = [("r1", args.case, arm) for arm in trees]
    if args.case != "check":
        args.out.mkdir(exist_ok=True, parents=True)
    for rep, case, arm in schedule:
        if arm not in trees:
            continue
        app = trees[arm] / "examples/sglive"
        env = dict(
            os.environ, PYTHONPATH=os.pathsep.join([str(app), str(app / "tests")])
        )
        if case == "check":
            for key in (
                "REPLAY_BASE_URL",
                "REPLAY_MODEL",
                "EXECUTOR_API_KEY",
                "VISION_API_KEY",
            ):
                env.pop(key, None)
            for name in ("dense", "breath-correct"):
                subprocess.run(
                    [sys.executable, "-B", str(HERE / "check_input.py"), arm, name],
                    cwd=app,
                    env=env,
                    check=True,
                )
            continue
        if case == "breath-correct":
            file = args.out / f"{case}-{arm}.json"
            command = [
                str(HERE / "sustained.py"),
                case,
                arm,
                str(file.resolve()),
                "--live",
                "--minutes",
                "3",
                "--count",
                "60",
            ]
        else:
            file = args.out / f"{rep}-{case}-{arm}.json"
            command = [str(HERE / "replay.py"), case, arm, str(file.resolve())]
        if file.exists():
            parser.error(f"{file} already exists. Use a fresh output directory.")
        print(f"Running {file.name}", flush=True)
        subprocess.run([sys.executable, "-B", *command], cwd=app, env=env, check=True)


if __name__ == "__main__":
    main()
