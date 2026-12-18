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

from pathlib import Path

from resources_servers.deepswe.task_store import (
    DeepSWETaskStore,
    Task,
    task_collect_hook,
    task_id,
    task_image,
    task_sandbox_resources,
    task_verifier_files,
)


def test_load_task_store(task_assets: Path) -> None:
    store = DeepSWETaskStore(task_assets, expected_task_count=1)
    task = store.get("example-task")

    assert len(store) == 1
    assert isinstance(task, Task)
    assert task_id(task) == "example-task"
    assert task_image(task) == "public.example/project/example-task:v1.1"
    assert (
        task.config.metadata["base_commit_hash"]
        == "0123456789abcdef0123456789abcdef01234567"  # pragma: allowlist secret
    )
    collect = task_collect_hook(task)
    assert collect.command.endswith(
        "git diff --binary 0123456789abcdef0123456789abcdef01234567 HEAD > /logs/artifacts/model.patch"
    )
    assert collect.timeout_sec == 300
    assert task_sandbox_resources(task, phase="agent") == {"cpu": 2, "memory_mib": 8192, "disk_gib": 20}
    assert task_sandbox_resources(task, phase="verifier") == {"cpu": 3, "memory_mib": 12288, "disk_gib": 25}
    assert set(task_verifier_files(task)) == {"test.sh", "test.patch", "grader.py", "config.json"}
