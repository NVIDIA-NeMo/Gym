# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""APEX-Agents Pro leaderboard score from run.py outputs.

Per row: the share of rubric criteria met (component score at or above the task's banding threshold), 0 when any core
criterion is missed. Mean over passes per task, then over tasks, with a 95% task-bootstrap CI (seed 0, 10k draws).
Masked rows (infra faults, judge timeouts) are counted and never scored: rerun run.py on the same --out to fill them.

usage: python score.py --dataset DIR OUT_DIR [OUT_DIR ...]    (one OUT_DIR per pass)
"""

import argparse
import json
import random
import statistics
from pathlib import Path


def leaderboard_score(task_dir: Path, details: Path) -> float:
    band = json.loads((task_dir / "tests/inputs/banding.json").read_text())
    comps = {c["name"]: c["detail"]["score"] for c in json.loads(details.read_text())["reward"]["components"]}
    if any(comps.get(k, 0) < band["threshold"] for k in band["core"]):
        return 0.0
    return sum(v >= band["threshold"] for v in comps.values()) / len(comps)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("out", nargs="+")
    a = p.parse_args()
    per_task, masked = {}, {}
    for out in map(Path, a.out):
        for res in sorted(out.glob("task-*/result.json")):
            r, od = json.loads(res.read_text()), res.parent
            log = od / "test_stdout.txt"
            if r.get("status") != "scored":
                masked[f"{out.name}/{od.name}"] = r.get("reason") or "unknown"
            elif (od / "reward-details.json").exists():
                per_task.setdefault(od.name, []).append(
                    leaderboard_score(Path(a.dataset) / od.name, od / "reward-details.json")
                )
            elif r.get("reward") == 0 and log.exists() and "auto-failed" in log.read_text(errors="replace"):
                per_task.setdefault(od.name, []).append(
                    0.0
                )  # no required output file: the grader fails every criterion
            else:
                masked[f"{out.name}/{od.name}"] = "scored without reward-details.json"
    xs = [statistics.mean(v) for v in per_task.values()]
    random.seed(0)
    boots = sorted(statistics.mean(random.choices(xs, k=len(xs))) for _ in range(10000))
    print(f"tasks {len(xs)}  rows {sum(map(len, per_task.values()))}  masked {len(masked)}")
    print(f"leaderboard score {100 * statistics.mean(xs):.1f} [{100 * boots[250]:.1f}, {100 * boots[9749]:.1f}]")
    for t, why in sorted(masked.items()):
        print(f"MASKED {t} {why[:160]}")


if __name__ == "__main__":
    main()
