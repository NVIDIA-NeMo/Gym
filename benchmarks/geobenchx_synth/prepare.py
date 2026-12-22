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
"""Write the held-out GeoBenchX-synth rows (Georgia and Colorado) as the benchmark dataset.

`tasks_dir` holds the `heldout.jsonl` that `resources_servers/geobenchx_synth/prepare/generate.py` writes.
Nothing is downloaded; the rows are built locally and are not committed.
"""

import json
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "geobenchx_synth_benchmark.jsonl"
SPLIT_FILENAME = "heldout.jsonl"
REQUIRED_KEYS = ("task_id", "task_kind", "answers", "responses_create_params")
# The held-out split of the scale-2 generation (tasks_scale2_c24).
EXPECTED_ROWS = 555


def prepare(tasks_dir: str, output: Path = OUTPUT_FPATH, expected_rows: int = EXPECTED_ROWS) -> Path:
    source = Path(tasks_dir) / SPLIT_FILENAME
    if not source.is_file():
        raise FileNotFoundError(
            f"{source} not found; build the tasks with resources_servers/geobenchx_synth/prepare/generate.py"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".jsonl.tmp")
    seen: set[str] = set()
    count = 0
    with source.open(encoding="utf-8") as stream, temporary.open("w", encoding="utf-8") as out:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [key for key in REQUIRED_KEYS if key not in row]
            if missing:
                raise ValueError(f"{source}:{line_no}: missing {missing}")
            if row.get("split") != "heldout":
                raise ValueError(f"{source}:{line_no}: expected split 'heldout', got {row.get('split')!r}")
            if row["task_id"] in seen:
                raise ValueError(f"{source}:{line_no}: duplicate task_id {row['task_id']}")
            seen.add(row["task_id"])
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1

    if count != expected_rows:
        temporary.unlink()
        raise ValueError(f"{source}: {count} held-out rows, expected {expected_rows}")
    temporary.replace(output)
    return output


if __name__ == "__main__":
    print(prepare(tasks_dir=str(Path.cwd())))
