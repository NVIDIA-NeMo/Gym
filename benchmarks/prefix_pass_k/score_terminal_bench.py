# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Score Terminal-Bench prefix pass@K rollouts the way the reference did.

    python -m benchmarks.prefix_pass_k.score_terminal_bench results/<rollouts>.jsonl

Rows are points, several per task, so pass@k is computed per point (the
unbiased estimator over its graded rollouts), averaged over the task's points,
then averaged over tasks with equal weight. Masked rollouts (the verifier or
sandbox failed, not the model) are left out of n. 95% intervals come from 1,000
task bootstrap resamples (seed 0).

pass@k needs at least k graded rollouts on every point; a k some point cannot
support is reported as insufficient rather than estimated. `--clip-k` instead
uses pass@min(k, n) on such a point, the convention of the reference's tables
(where a few masked rollouts leave some points with 30 or 31 of 32). It never
goes above the run's K, the most graded rollouts on any point: on a K=16 run
pass@32 stays insufficient rather than becoming pass@16 under another name.
"""

import argparse
import json
import random
import statistics
from collections import defaultdict
from math import comb
from typing import Dict, List, Tuple


# Files Gym writes next to a rollouts file; they hold inputs and failures, not rollouts.
SIDECARS = ("_materialized_inputs.jsonl", "_failures.jsonl")


def pass_at_k(n: int, c: int, k: int) -> float:
    """The unbiased estimate from n graded rollouts, c of them passing; needs n >= k."""
    if k > n:
        raise ValueError(f"pass@{k} needs {k} graded rollouts, got {n}")
    return 1 - comb(n - c, k) / comb(n, k)


def point_key(spec: Dict) -> Tuple[str, str]:
    return spec["task_id"], spec["point"]


def agent_stats(row: Dict) -> Dict:
    """The agent's account of a rollout: `response.metadata.prefix_pass_k`, a JSON string."""
    metadata = (row.get("response") or {}).get("metadata") or {}
    stats = metadata.get("prefix_pass_k")
    return json.loads(stats) if stats else {}


def rollout_key(row: Dict, stats: Dict) -> Tuple[str, str]:
    """The rollout's point: its row's `prefix_pass_k` block when the output echoes it, otherwise the id the agent
    stamped on the rollout (`prefix_pass_k_id`)."""
    spec = row.get("prefix_pass_k") or stats.get("prefix_pass_k_id")
    if not spec:
        raise ValueError("rollout carries neither its row's prefix_pass_k block nor the agent's prefix_pass_k_id")
    return point_key(spec)


def load(paths: List[str]) -> Tuple[Dict[Tuple[str, str], List[int]], Dict[str, list]]:
    """{(task, point): [passes, graded]} and per-rollout diagnostics."""
    points: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0])
    diag: Dict[str, list] = defaultdict(list)
    for path in paths:
        if path.endswith(SIDECARS):
            continue  # what a `_c*.jsonl` glob also catches
        for line in open(path):
            row = json.loads(line)
            stats = agent_stats(row)
            key = rollout_key(row, stats)
            if row.get("mask_sample"):
                diag["masked"].append(key)
                continue
            points[key][0] += row.get("reward", 0) > 0
            points[key][1] += 1
            wait = stats.get("bg_wait") or {}
            if "waited_s" in wait:
                diag["wait_s"].append(wait["waited_s"])
                diag["wait_cap"].append(wait.get("status") == "cap")
            diag["forwards"].append(stats.get("forwards", 0))
            diag["unparsed"].append(stats.get("unparsed_forwards", 0))
    return dict(points), diag


def per_task(points: Dict[Tuple[str, str], List[int]], k: int, clip: bool = False) -> Dict[str, float]:
    by_task = defaultdict(list)
    for (task, _), (c, n) in points.items():
        by_task[task].append(pass_at_k(n, c, min(k, n) if clip else k))
    return {task: statistics.mean(values) for task, values in by_task.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rollouts", nargs="+", help="rollout JSONL files of one checkpoint (all K chunks)")
    parser.add_argument("--exclude-task", action="append", default=[], help="leave this task out (repeatable)")
    parser.add_argument(
        "--exclude-point",
        action="append",
        default=[],
        help="leave this point out, e.g. rstan-to-pystan@t46 (repeatable)",
    )
    parser.add_argument("--rows", help="with --unsolved-input: the full input rows")
    parser.add_argument("--unsolved-input", help="write the rows of --rows no rollout passed here (adaptive K)")
    parser.add_argument("-k", type=int, nargs="+", default=[1, 8, 16, 32])
    parser.add_argument(
        "--clip-k",
        action="store_true",
        help="on a point with fewer than k graded rollouts use pass@min(k, n), as the reference tables did",
    )
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args()

    points, diag = load(args.rollouts)

    def kept(key: Tuple[str, str]) -> bool:
        return key[0] not in args.exclude_task and key[1] not in args.exclude_point

    points = {key: value for key, value in points.items() if kept(key)}
    if args.unsolved_input:
        if not args.rows:
            parser.error("--unsolved-input needs --rows")
        solved = {key for key, (c, _) in points.items() if c}
        with open(args.unsolved_input, "w") as out:
            for line in open(args.rows):
                if point_key(json.loads(line)["prefix_pass_k"]) not in solved:
                    out.write(line)
    tasks = sorted({task for task, _ in points})
    rng = random.Random(0)
    boots = [[rng.choice(tasks) for _ in tasks] for _ in range(1000)]
    result = {
        "points": len(points),
        "tasks": len(tasks),
        "graded": sum(n for _, n in points.values()),
        "min_n_per_point": min(n for _, n in points.values()),
        "masked": len(diag["masked"]),
        # Every rollout masked: the point has no estimate at all and is left out.
        "points_without_graded_rollouts": sorted(key[1] for key in set(diag["masked"]) - set(points) if kept(key)),
    }
    run_k = max(n for _, n in points.values())
    for k in args.k:
        short = sum(1 for _, n in points.values() if n < k)
        if short and (not args.clip_k or k > run_k):
            result[f"pass@{k}"] = None
            result[f"pass@{k}_insufficient"] = (
                f"{short} of {len(points)} points have fewer than {k} graded rollouts"
                if k <= run_k
                else f"no point has {k} graded rollouts (at most {run_k}); run K >= {k}"
            )
            continue
        scores = per_task(points, k, args.clip_k)
        result[f"pass@{k}"] = 100 * statistics.mean(scores.values())
        resampled = sorted(100 * statistics.mean(scores[t] for t in boot) for boot in boots)
        result[f"pass@{k}_ci95"] = (resampled[25], resampled[974])
    if diag["wait_s"]:
        waits = sorted(diag["wait_s"])
        result["grade_wait"] = {
            "median_s": statistics.median(waits),
            "p90_s": waits[int(0.9 * (len(waits) - 1))],
            "share_at_cap": sum(diag["wait_cap"]) / len(waits),
        }
    if diag["forwards"]:
        result["unparsed_forward_share"] = sum(diag["unparsed"]) / max(1, sum(diag["forwards"]))

    if args.json:
        print(json.dumps(result, indent=1))
        return
    print(
        f"{result['points']} points / {result['tasks']} tasks, {result['graded']} graded rollouts "
        f"(min {result['min_n_per_point']} per point), {result['masked']} masked"
    )
    if result["points_without_graded_rollouts"]:
        print(f"  left out, every rollout masked: {', '.join(result['points_without_graded_rollouts'])}")
    for k in args.k:
        if result[f"pass@{k}"] is None:
            hint = "" if k > run_k else " (--clip-k to estimate anyway)"
            print(f"  pass@{k:<3} insufficient samples: {result[f'pass@{k}_insufficient']}{hint}")
            continue
        low, high = result[f"pass@{k}_ci95"]
        print(f"  pass@{k:<3} {result[f'pass@{k}']:6.2f}  [{low:5.2f}, {high:5.2f}]")
    if "grade_wait" in result:
        wait = result["grade_wait"]
        print(
            f"  grading wait: median {wait['median_s']:.0f} s, p90 {wait['p90_s']:.0f} s, "
            f"{100 * wait['share_at_cap']:.1f}% at the cap"
        )
    if "unparsed_forward_share" in result:
        print(f"  unparsed forwards: {100 * result['unparsed_forward_share']:.1f}%")


if __name__ == "__main__":
    main()
