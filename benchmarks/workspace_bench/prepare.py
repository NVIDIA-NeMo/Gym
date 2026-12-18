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
from pathlib import Path

from resources_servers.workspace_bench.dataset import snapshot_root


DATA_DIR = Path(__file__).parent / "data"
OUTPUT_PATH = DATA_DIR / "workspace_bench_lite.jsonl"


def prepare() -> Path:
    snapshot = snapshot_root("task_lite_clean_en")
    root = snapshot / "task_lite_clean_en"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as output:
        for metadata_path in sorted(root.glob("*/metadata.json"), key=lambda path: int(path.parent.name)):
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            task_id = str(metadata.get("absolute_id", metadata_path.parent.name))
            output.write(
                json.dumps(
                    {
                        "responses_create_params": {
                            "input": [
                                {
                                    "role": "user",
                                    "content": (
                                        f"{metadata['task']}\n\nRead source files from /workspace/input. "
                                        "Save every requested final deliverable in /workspace/output."
                                    ),
                                }
                            ]
                        },
                        "task_id": task_id,
                        "task_dir": metadata_path.parent.relative_to(snapshot).as_posix(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"Wrote Workspace-Bench-Lite tasks to {OUTPUT_PATH}")
    return OUTPUT_PATH


if __name__ == "__main__":
    prepare()
