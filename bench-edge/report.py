"""Recompute the posted counts from raw replay records. No service is used."""

import argparse
import csv
from pathlib import Path
from statistics import median

from audit import FOUR, TARGET
from score import long_row, short_row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled")
    records = []
    for arm, number in [("new", 7072), ("pr", 6938)]:
        paths = sorted(args.folder.glob(f"r[12]-*-{arm}.json"))
        rows = [short_row(f) for f in paths]
        if rows:
            total = sum(r["passed"] for r in rows)
            steps = sum(r["steps"] for r in rows)
            routes = sum(r["routes"] for r in rows)
            pairs = sum(r["including_restarts"] for r in rows)
            gaps = [
                r["max_gap_s"]
                for r in rows
                if r["case"] in FOUR and r["max_gap_s"] is not None
            ]
            if len(rows) == 24:
                assert {r["case"] for r in rows} == set(TARGET)
            print(
                f"#{number} short {total}/{len(rows)} | screen {steps} | router {routes} | requests {steps + routes} | no-action pairs {pairs}"
            )
            if gaps:
                print(
                    f"  Median longest click gap for {len(gaps)} four-utterance trials: {median(gaps):.2f} s"
                )
            for r in rows:
                if not r["passed"]:
                    print(
                        f"  {r['id']} expected {r['expected']}, observed {r['choices']}, terminal state {r['status']}"
                    )
                records.append(
                    [
                        number,
                        r["run"],
                        r["case"],
                        r["passed"],
                        r["steps"],
                        r["routes"],
                        r["including_restarts"],
                        r["actions_after_stop_onset"],
                        None,
                        None,
                    ]
                )
        path = args.folder / f"breath-correct-{arm}.json"
        if path.exists():
            r = long_row(path)
            assert r["live"]
            print(
                f"#{number} long | selected {r['choices']} | errors {r['wrong_from_onset']} | after grace {r['wrong_after_4s']} | pass {r['passed']}"
            )
            records.append(
                [
                    number,
                    "long",
                    r["case"],
                    r["passed"],
                    r["steps"],
                    r["routes"],
                    r["including_restarts"],
                    None,
                    r["wrong_from_onset"],
                    r["wrong_after_4s"],
                ]
            )
    if not records:
        parser.error("No replay files found")
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as out:
            w = csv.writer(out, lineterminator="\n")
            w.writerow(
                [
                    "pr",
                    "pass_id",
                    "case",
                    "passed",
                    "screen",
                    "router",
                    "no_action_pairs",
                    "actions_after_stop_onset",
                    "wrong_rows",
                    "wrong_rows_after_grace",
                ]
            )
            w.writerows(records)


if __name__ == "__main__":
    main()
