# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runs the recipe's command on the shipped run and checks the output its README shows."""

import json
import shutil
import subprocess
from pathlib import Path


RECIPE = Path(__file__).resolve().parent

NEVER = [3, 6, 8]
ALWAYS = [0, 1, 5, 10, 11, 12, 16, 18, 19]
SOMETIMES = [2, 4, 7, 9, 13, 14, 15, 17]


def test_profile_matches_the_readme(tmp_path: Path):
    # The README copies the run into results/ because gym eval profile writes next to --rollouts; tmp_path stands in.
    for name in ("rollouts.jsonl", "rollouts_materialized_inputs.jsonl"):
        shutil.copy(RECIPE / "data" / name, tmp_path / name)

    gym = shutil.which("gym")
    assert gym, "the gym CLI is not on PATH; install NeMo Gym and activate its environment"
    profile = subprocess.run(
        [
            gym,
            "eval",
            "profile",
            "--inputs",
            str(tmp_path / "rollouts_materialized_inputs.jsonl"),
            "--rollouts",
            str(tmp_path / "rollouts.jsonl"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Reward profile completion: 160/160 rollout rows (100.00%)" in profile.stdout
    assert "Input rows: 20 total; 20 complete; 0 partial" in profile.stdout
    assert "Masked from quality metrics: 0 rollout rows" in profile.stdout

    with open(tmp_path / "rollouts_reward_profiling.jsonl") as f:
        rows = [json.loads(line) for line in f]
    assert sorted(r["_ng_task_index"] for r in rows) == list(range(20))

    # Rewards are 0 or 1: "same reward 1" is always pass, "same reward 0" is never pass,
    # "reward varies" is sometimes pass.
    never = sorted(r["_ng_task_index"] for r in rows if r["max/reward"] == 0.0)
    always = sorted(r["_ng_task_index"] for r in rows if r["min/reward"] == 1.0)
    sometimes = sorted(r["_ng_task_index"] for r in rows if r["max/reward"] > 0.0 and r["min/reward"] < 1.0)
    assert (never, always, sometimes) == (NEVER, ALWAYS, SOMETIMES)

    # The README's example tasks (the sample row and the table): (mean, min, max) reward.
    by_task = {r["_ng_task_index"]: r for r in rows}
    for task, expected in {0: (1.0, 1.0, 1.0), 2: (0.625, 0.0, 1.0), 6: (0.0, 0.0, 0.0), 7: (0.5, 0.0, 1.0)}.items():
        row = by_task[task]
        assert (row["mean/reward"], row["min/reward"], row["max/reward"]) == expected

    # The README's sample row: task 2's standard deviation and its reward for each rollout, in file order.
    assert by_task[2]["std/reward"] == 0.5175491695067657
    assert [info["reward"] for info in by_task[2]["rollout_infos"]] == [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]
