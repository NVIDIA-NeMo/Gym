# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compute APEX-Agents Pro Rubric Score in the verifier and aggregate Gym rollouts.

This file also runs in the task's separate verifier image. Keep it self-contained.
"""

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path


def rubric_score(criteria: Mapping[str, float], *, critical: Collection[str]) -> float:
    """Return the fraction of binary criteria met, zeroing a rollout that misses any critical criterion."""
    if not criteria or any(value not in (0, 1) for value in criteria.values()):
        raise ValueError("Expected a non-empty rubric with binary verdicts")
    if missing := set(critical) - criteria.keys():
        raise ValueError(f"Missing critical criteria {sorted(missing)}")
    return 0.0 if any(not criteria[name] for name in critical) else statistics.fmean(criteria.values())


def _critical_criteria(banding: Mapping[str, object], names: Collection[str]) -> set[str]:
    # Core IDs cover both RewardKit criteria and Python database checks without TOML annotations.
    core = banding.get("core")
    if not isinstance(core, list) or not 1 <= len(core) <= 3 or not all(isinstance(name, str) for name in core):
        raise ValueError("Expected one to three criterion IDs in banding.json core")
    critical = set(core)
    if len(critical) != len(core):
        raise ValueError("Duplicate criterion IDs in banding.json core")
    if unknown := critical.difference(names):
        raise ValueError(f"Unknown criterion IDs in banding.json core: {sorted(unknown)}")
    return critical


def _banding(tests: Path, names: Collection[str]) -> tuple[set[str], dict[str, float]]:
    path = tests / "inputs/banding.json"
    banding = json.loads(path.read_text())
    if not isinstance(banding, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    critical = _critical_criteria(banding, names)
    shares = banding.get("shares")
    if not isinstance(shares, dict) or shares.keys() != set(names):
        raise ValueError("Expected one share per criterion in banding.json")
    if any(type(w) not in (int, float) or not 0 <= w <= 1 for w in shares.values()) or not math.isclose(
        math.fsum(shares.values()), 1.0
    ):
        raise ValueError("Expected nonnegative numeric shares summing to one in banding.json")
    return critical, shares


def _verdicts(logs: Path, names: Collection[str]) -> dict[str, float]:
    # No RewardKit call is needed when the agent missed every required deliverable.
    failed = json.loads((logs / "auto_failed.json").read_text())
    values = dict.fromkeys(failed, 0.0)
    path = logs / "reward-details.json"
    if path.exists():
        for component in json.loads(path.read_text())["reward"]["components"]:
            name = component["name"]  # Python checks can share a function name. The file identifies the criterion.
            (result,) = component["detail"]["criteria"]
            if name in values or result.get("error"):
                raise ValueError(f"Duplicate or errored verdict for {name}")
            values[name] = result["value"]
    if values.keys() != set(names):
        raise ValueError(f"Missing or unexpected verdicts for {sorted(values.keys() ^ set(names))}")
    return values


def write_reward(*, tests: Path, logs: Path) -> None:
    """Replace the weighted Harbor reward with Rubric Score only after a complete, valid grade."""
    output = logs / "reward.json"
    upstream = json.loads(output.replace(logs / "upstream-reward.json").read_text())
    names = json.loads((tests / "inputs/criteria.json").read_text())["criteria"].keys()
    critical, shares = _banding(tests, names)
    values = _verdicts(logs, names)
    score = rubric_score(values, critical=critical)
    missed = sum(not values[name] for name in critical)
    metrics = {
        "reward": score,
        "rubric_score": score,
        "weighted_rubric_score": 0.0 if missed else math.fsum(shares[name] for name in values if values[name]),
        "upstream_reward": upstream["reward"],
        "criteria_met": sum(values.values()),
        "criteria_total": len(values),
        "critical_missed": missed,
        "db_inconclusive": sum(
            json.loads(path.read_text()).get("inconclusive") is True for path in logs.glob("db_state/*.json")
        ),
    }
    pending = logs / "reward.tmp"
    pending.write_text(json.dumps(metrics, allow_nan=False))
    pending.replace(output)


def _score(row: Mapping[str, object]) -> float:
    criteria = row.get("criteria")
    if isinstance(criteria, dict):
        critical = row.get("critical")
        if not isinstance(critical, list):
            raise ValueError("Raw criteria require a list of critical criterion IDs")
        return rubric_score(criteria, critical=critical)

    rewards = row.get("verifier_rewards")
    score = rewards.get("rubric_score") if isinstance(rewards, dict) else None
    if (
        not isinstance(score, int | float)
        or isinstance(score, bool)
        or not 0 <= score <= 1
        or score != row.get("reward")
    ):
        raise ValueError("Expected a valid rubric_score matching the rollout reward")
    return float(score)


def aggregate(
    rows: Iterable[Mapping[str, object]],
    *,
    tasks: int | None = None,
    repeats: int | None = None,
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, object]:
    """Average within tasks, then across tasks. Resample whole tasks for a percentile 95% interval.

    Supply the expected task and repeat counts to require complete coverage, as the CLI does.
    """
    if resamples < 2:
        raise ValueError("At least two bootstrap resamples are required")
    runs: dict[str, dict[int | str, float]] = defaultdict(dict)
    masked = 0
    for number, row in enumerate(rows, 1):
        if row.get("mask_sample"):
            masked += 1
            continue
        name = row.get("_ng_task_id") or row.get("task_id")
        if isinstance(name, dict):
            name = name.get("task_id")
        index = row.get("_ng_rollout_index")
        if not isinstance(name, str) or not name:
            raise ValueError(f"Row {number} needs a task ID")
        episode = row.get("episode_id")
        if index is None and isinstance(episode, dict):
            index = episode.get("rollout_id")
            if not isinstance(index, str) or not index:
                raise ValueError(f"Row {number} needs an episode rollout ID")
        elif type(index) is not int or index < 0 or (repeats is not None and index >= repeats):
            raise ValueError(f"Row {number} has invalid _ng_rollout_index {index!r}")
        if index in runs[name]:
            raise ValueError(f"Duplicate rollout for {name} repeat {index}")
        runs[name][index] = _score(row)
    if not runs or (tasks is not None and len(runs) != tasks):
        raise ValueError(f"Expected {tasks or 'at least one'} tasks, found {len(runs)} ({masked} masked rollouts)")
    if repeats is not None:
        for name, scores in runs.items():
            if len(scores) != repeats:
                raise ValueError(f"Expected {repeats} repeats for {name}, found {len(scores)}")

    means = [statistics.fmean(runs[name].values()) for name in sorted(runs)]
    rng = random.Random(seed)
    draws = (statistics.fmean(rng.choices(means, k=len(means))) for _ in range(resamples))
    # The first and last boundaries of 40 equal intervals are the 2.5th and 97.5th percentiles.
    bounds = statistics.quantiles(draws, n=40, method="inclusive")
    return {
        "rubric_score": statistics.fmean(means),
        "ci95": [bounds[0], bounds[-1]],
        "tasks": len(means),
        "rollouts": sum(map(len, runs.values())),
        "masked": masked,
        "resamples": resamples,
        "seed": seed,
    }


def main() -> None:
    """Score one verifier directory inside the sandbox or summarize a complete JSONL run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path, nargs="?")
    parser.add_argument("--tasks", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verifier", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.verifier:
        write_reward(tests=Path("/tests"), logs=Path("/logs/verifier"))
        return
    if args.rollouts is None:
        parser.error("Specify the rollouts JSONL file")
    with args.rollouts.open() as stream:
        result = aggregate(
            (json.loads(line) for line in stream if line.strip()),
            tasks=args.tasks,
            repeats=args.repeats,
            resamples=args.resamples,
            seed=args.seed,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
