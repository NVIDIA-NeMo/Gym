# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score Incident Arena rollouts the way the public leaderboard does.

Pass@1 is the mean over tasks of each task's success fraction. A trial whose verifier left no reward (a masked
sample, a missing or invalid reward file, a verifier timeout) is omitted, never counted as a failure, as the
leaderboard omits trials without a verifier result. Every recorded reward counts, including verifier aborts
(the task's `test.sh` writes a zero reward and exits non-zero), which are counted and printed apart. The CI is the
leaderboard's 95% percentile bootstrap that resamples tasks.

    python -m benchmarks.incident_arena.score ROLLOUTS.jsonl \\
        [--leaderboard leaderboard.json --setting "latest|GLM-5.3|high"]

``leaderboard.json`` is https://incident-arena.com/data/leaderboard.json.
"""

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path


SEED, RESAMPLES = 6400447, 10_000


def task_ci(values: list[float]) -> tuple[float, float]:
    """95% percentile bootstrap that resamples tasks with replacement, in points."""
    rng = random.Random(SEED)
    means = [statistics.fmean(rng.choices(values, k=len(values))) for _ in range(RESAMPLES)]
    cuts = statistics.quantiles(means, n=40, method="inclusive")
    return 100 * cuts[0], 100 * cuts[-1]


def score(rows: list[dict]) -> dict:
    rewards, missing, aborted = defaultdict(list), defaultdict(int), defaultdict(int)
    for row in rows:
        task = row["_ng_task_id"]["task_id"]
        if row.get("mask_sample") or row.get("verifier_rewards") is None:
            missing[task] += 1
            continue
        rewards[task].append(float(row["reward"]))
        aborted[task] += row.get("verifier_return_code") not in (0, None)
    unscored = sorted(set(missing) - set(rewards))
    if unscored:
        raise ValueError(f"Tasks with no scored trial, the leaderboard ranks only full coverage: {unscored}")
    task_means = {task: statistics.fmean(r) for task, r in sorted(rewards.items())}
    return {
        "score": 100 * statistics.fmean(task_means.values()),
        "ci": task_ci(list(task_means.values())),
        "n": sum(len(r) for r in rewards.values()),
        "successes": sum(sum(r) for r in rewards.values()),
        "missing": sum(missing.values()),
        "aborted": sum(aborted.values()),
        "missing_by_task": dict(missing),
        "aborted_by_task": {task: n for task, n in aborted.items() if n},
        "task_means": task_means,
    }


def compare(result: dict, published: dict) -> dict:
    """Paired task bootstrap of ours minus published. Reproduced when that CI holds 0 and our point is in theirs."""
    if set(published["taskMeans"]) != set(result["task_means"]):
        raise ValueError("Task sets differ from the published setting, so the scores are not comparable")
    diffs = [result["task_means"][task] - mean for task, mean in sorted(published["taskMeans"].items())]
    diff_ci = task_ci(diffs)
    lo, hi = published["ci"]
    return {
        "published_score": published["score"],
        "published_ci": (lo, hi),
        "diff": result["score"] - published["score"],
        "diff_ci": diff_ci,
        "reproduced": diff_ci[0] <= 0 <= diff_ci[1] and lo <= result["score"] <= hi,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("--leaderboard", type=Path)
    parser.add_argument("--setting", help='Leaderboard id, e.g. "latest|GLM-5.3|high"')
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.rollouts.read_text().splitlines() if line.strip()]
    result = score(rows)
    lo, hi = result["ci"]
    print(
        f"pass@1 {result['score']:.1f} [{lo:.1f}, {hi:.1f}] tasks={len(result['task_means'])} n={result['n']} "
        f"successes={result['successes']:g} missing={result['missing']} aborted={result['aborted']}"
    )
    if result["missing"] or result["aborted"]:
        print(f"WARNING missing by task {result['missing_by_task']} aborted by task {result['aborted_by_task']}")
    if args.leaderboard:
        models = json.loads(args.leaderboard.read_text())["models"]
        published = next((m for m in models if m["id"] == args.setting), None)
        if published is None:
            raise SystemExit(f"Setting {args.setting!r} not in {args.leaderboard}: {[m['id'] for m in models]}")
        result["compare"] = compare(result, published)
        c = result["compare"]
        print(
            f"published {c['published_score']:.1f} [{c['published_ci'][0]:.1f}, {c['published_ci'][1]:.1f}] "
            f"diff {c['diff']:+.1f} [{c['diff_ci'][0]:+.1f}, {c['diff_ci'][1]:+.1f}] "
            f"{'REPRODUCED' if c['reproduced'] else 'NOT_REPRODUCED'}"
        )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
