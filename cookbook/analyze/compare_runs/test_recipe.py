# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runs the recipe's command on the shipped runs and checks the output its README shows."""

import json
import shutil
import subprocess
from pathlib import Path


RECIPE = Path(__file__).resolve().parent


def test_compare_matches_the_readme(tmp_path: Path):
    gym = shutil.which("gym")
    assert gym, "the gym CLI is not on PATH; install NeMo Gym and activate its environment"
    # Only the aggregate files ship: the rollouts.jsonl paths are used to find them and are never opened.
    compare = subprocess.run(
        [
            gym,
            "eval",
            "compare",
            "--baseline",
            str(RECIPE / "data" / "gpt54_nano" / "rollouts.jsonl"),
            "--candidates",
            str(RECIPE / "data" / "gpt54" / "rollouts.jsonl"),
            "--agent",
            "mcqa_simple_agent",
            "--output-dir",
            str(tmp_path),
            "--report-format",
            "both",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Sample flips: 1 fail→pass, 2 pass→fail over 20 common tasks" in compare.stdout

    with open(tmp_path / "compare_report.json") as f:
        report = json.load(f)
    (comparison,) = report["comparisons"]
    metrics = {m["metric"]: m for m in comparison["metrics"]}

    # The README's mean/reward table, in the report's 4-decimal format.
    reward = metrics["mean/reward"]
    candidate = reward["candidates"][0]
    assert f"{reward['baseline']['value']:.4f}" == "0.6625"
    assert f"{candidate['value']:.4f}" == "0.6687"
    assert f"{candidate['delta']:+.4f} ({candidate['delta_pct']:+.1f}%)" == "+0.0062 (+0.9%)"
    assert f"[{candidate['delta_ci_low']:+.4f}, {candidate['delta_ci_high']:+.4f}]" == "[-0.0578, +0.0703]"
    # 106 and 107 right answers out of 160.
    assert round(reward["baseline"]["value"] * 160) == 106
    assert round(candidate["value"] * 160) == 107

    # The README's range of right answers per repeat for gpt-5.4-nano, read from the shipped aggregate file.
    with open(RECIPE / "data" / "gpt54_nano" / "rollouts_aggregate_metrics.json") as f:
        (agent,) = json.load(f)
    right_per_repeat = [round(r["mean/reward"] * 20) for r in agent["repeat_level_metrics"]]
    assert (len(right_per_repeat), min(right_per_repeat), max(right_per_repeat)) == (8, 12, 16)

    # The README's sample flips.
    (flips,) = comparison["flips"]
    assert (flips["common_task_count"], flips["unchanged_count"], flips["tied_count"]) == (20, 15, 2)
    # Task, direction, and each run's reward per repeat, as in the README's table.
    rows = [(f["task_index"], f["direction"], f["baseline_rewards"], f["candidate_rewards"]) for f in flips["flips"]]
    assert rows == [
        (11, "pass_to_fail", [1.0] * 8, [0.0] * 8),
        (15, "pass_to_fail", [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        (13, "fail_to_pass", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]),
    ]
