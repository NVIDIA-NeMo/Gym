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
"""Write data/example.jsonl: the first ROWS_PER_LEVEL scenarios of each level of ClusterGym's train split."""

import json
from pathlib import Path

from resources_servers.clustergym.task_data import TaskData, task_row


OUTPUT_FPATH = Path(__file__).parent / "data" / "example.jsonl"
LEVELS = ("easy", "medium", "hard")
ROWS_PER_LEVEL = 8


def prepare() -> Path:
    tasks = [TaskData(level=level, position=position) for level in LEVELS for position in range(ROWS_PER_LEVEL)]
    OUTPUT_FPATH.write_text("".join(json.dumps(task_row(task)) + "\n" for task in tasks), encoding="utf-8")
    return OUTPUT_FPATH


if __name__ == "__main__":
    print(prepare())
