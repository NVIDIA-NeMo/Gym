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

"""Prepare prefix pass@K rows for SWE-bench Multimodal (function-calling wire).

EVALUATION ONLY: the rows carry SWE-bench Multimodal task statements and
trajectories that solve them.

Rows come from the trajectory file `capture_swebench_multimodal.py` builds: the
resolved trajectories, one trial per task and source model, each with its decisive turn T pinned by replay (turns
1..T resolve the task, turns 1..T-1 do not). A row is the task's SWE-bench
Multimodal row, so the stock resources server seeds and grades it, with the
capture's system turn ahead of the task statement and its images.

    python -m benchmarks.prefix_pass_k.prepare_swebench_multimodal
"""

import os
from collections import Counter
from pathlib import Path
from typing import Any

from benchmarks.prefix_pass_k.capture_swebench_multimodal import (
    TRAJECTORIES_FPATH,
    load_trajectories,
    probe_turn,
    task_rows,
    trajectory_row,
)
from benchmarks.prefix_pass_k.prepare import DATA_DIR, write_rows


OUTPUT_FPATH = DATA_DIR / "prefix_pass_k_swebench_multimodal_benchmark.jsonl"

# Trials dropped from the pool, with the reason, after the validation runs (see README.md).
EXCLUDED_TRIALS: dict[str, str] = {
    # The fix is in place by turn 5, but the trajectory's own `npm test` leaves an untracked package-lock.json
    # (the repository commits none) that rides in the graded patch until turn 9 deletes it. The turn that
    # resolves the task is that cleanup, not an edit.
    "diegomura__react-pdf-471__gpt-5.6-sol": "decisive turn is the removal of a generated lock file",
}


def has_image(task_row: dict[str, Any]) -> bool:
    """Whether the task statement carries at least one image."""
    return any(
        isinstance(part, dict) and part.get("type") == "input_image"
        for message in task_row["responses_create_params"]["input"]
        if isinstance(message.get("content"), list)
        for part in message["content"]
    )


def build(trajectories_fpath: Path, output_fpath: Path) -> None:
    if not trajectories_fpath.is_file():
        raise SystemExit(
            f"trajectory file not found: {trajectories_fpath} (see benchmarks/prefix_pass_k/README.md, "
            "SWE-bench Multimodal)"
        )
    tasks = task_rows()
    rows = []
    skipped: Counter = Counter()
    for trajectory in load_trajectories(trajectories_fpath):
        instance_id = trajectory["instance_id"]
        if trajectory["trial"] in EXCLUDED_TRIALS:
            skipped["excluded_trial"] += 1
        elif instance_id not in tasks:
            skipped["task_not_in_swebench_multimodal_rows"] += 1
        elif not has_image(tasks[instance_id]):
            # The issue's images could not be fetched, or it has none: nothing here needs vision.
            skipped["task_statement_has_no_image"] += 1
        elif probe_turn(trajectory) is not None:
            skipped["decisive_turn_not_pinned"] += 1
        elif trajectory["high"] < 2:
            # Decisive at the first turn: there is no prefix to hand over from.
            skipped["decisive_at_first_turn"] += 1
        else:
            rows.append(trajectory_row(tasks[instance_id], trajectory, trajectory["high"]))
    write_rows(rows, skipped, output_fpath)


def prepare() -> Path:
    """Gym entry point (`gym eval prepare`): build the rows, return their path."""
    trajectories = Path(os.environ.get("PREFIX_PASS_K_SWEBENCH_MULTIMODAL_TRAJECTORIES", TRAJECTORIES_FPATH))
    output = Path(os.environ.get("PREFIX_PASS_K_OUTPUT", OUTPUT_FPATH))
    build(trajectories, output)
    return output


if __name__ == "__main__":
    print(prepare())
