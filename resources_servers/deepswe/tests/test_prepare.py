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

from resources_servers.deepswe.prepare import _write_jsonl
from resources_servers.deepswe.task_store import DeepSWETaskStore


def test_write_jsonl_uses_pinned_task_image(task_assets: Path, tmp_path: Path) -> None:
    store = DeepSWETaskStore(task_assets, expected_task_count=1)
    output_path = tmp_path / "benchmark.jsonl"

    _write_jsonl(store, output_path)

    row = json.loads(output_path.read_text(encoding="utf-8"))
    assert row["task_id"] == "example-task"
    assert row["verifier_metadata"] == {"task_id": "example-task"}
    assert row["image"] == "public.example/project/example-task:v1.1"
