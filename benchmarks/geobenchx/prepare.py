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
"""Write the 202 official GeoBenchX tasks as Responses API rows.

The tasks come from the upstream `tasks_and_reference_solutions.json`, pinned by commit and SHA-256 in
`resources_servers/geobenchx/prepare_data.py`. The first run downloads that file.
"""

import json
from pathlib import Path

from resources_servers.geobenchx.prepare_data import TASKS, dataset_row


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_FPATH = BENCHMARK_DIR / "data" / "geobenchx_benchmark.jsonl"


def prepare(output: Path = OUTPUT_FPATH) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for task in TASKS.values():
            stream.write(json.dumps(dataset_row(task)) + "\n")
    return output


if __name__ == "__main__":
    prepare()
