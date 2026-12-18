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

import json
import os
from pathlib import Path

from resources_servers.job_bench.dataset import snapshot_root


DATA_DIR = Path(__file__).parent / "data"
OUTPUT_FPATH = DATA_DIR / "job_bench.jsonl"


def prepare() -> Path:
    split = os.environ.get("JOB_BENCH_SPLIT", "main")
    source_dir = "dataset" if split == "main" else "dataset_easy"
    snapshot = snapshot_root(source_dir)
    tasks = sorted((snapshot / source_dir).glob("*/task[0-9]*"))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FPATH.open("w", encoding="utf-8") as output:
        for task in tasks:
            task_id = f"{task.parent.name}/{task.name}"
            prompt = """=== TASK FOLDER ===
/workspace/task

=== INSTRUCTIONS ===
1. Read TASK_INSTRUCTIONS.txt in the task folder
2. Read the files named in its Reference Files section
3. Complete the task as specified
4. Save only final deliverables in the output directory

=== OUTPUT DIRECTORY ===
/workspace/output

All reference files are in /workspace/task. Only access /workspace or search online for needed references.
If information conflicts, explain and justify the chosen approach. Use appropriate tools to read office files."""
            output.write(
                json.dumps(
                    {
                        "responses_create_params": {"input": [{"role": "user", "content": prompt}]},
                        "task_id": task_id,
                        "task_dir": task.relative_to(snapshot).as_posix(),
                        "rubrics_file": (task / "RUBRICS.json").relative_to(snapshot).as_posix(),
                    }
                )
                + "\n"
            )
    print(f"Wrote {len(tasks)} {split} tasks to {OUTPUT_FPATH}")
    return OUTPUT_FPATH


if __name__ == "__main__":
    prepare()
