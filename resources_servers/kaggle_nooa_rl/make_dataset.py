# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the Gym dataset (JSONL) for a list of Kaggle bank task ids, one row per task.

The NOOA worker builds the task text from the staged description.md; the row only names the
task. Window RL adds ``episode_id`` and ``after`` per rollout when it calls /run.

usage: python make_dataset.py TASK_LIST OUT.jsonl
"""

import json
import sys
from pathlib import Path

from resources_servers.kaggle_nooa_rl.task_data import TaskData


def make_rows(task_ids: list[str]) -> list[dict]:
    """One row per task; a task id the schema rejects (e.g. ``../x``) raises before anything is written."""
    rows = []
    for task_id in task_ids:
        TaskData.model_validate({"task_id": task_id})
        rows.append(
            {
                "task_id": task_id,
                "responses_create_params": {"input": [{"role": "user", "content": f"Kaggle task {task_id}"}]},
            }
        )
    return rows


def main() -> None:
    task_list, out = Path(sys.argv[1]), Path(sys.argv[2])
    tasks = [line.strip() for line in task_list.read_text().splitlines() if line.strip()]
    rows = make_rows(tasks)
    with out.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
