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

"""Write pinned Terminal-Bench-Science identities; the resources server resolves official packages."""

import json
from pathlib import Path


BENCHMARK_DIR = Path(__file__).parent
OUTPUT_PATH = BENCHMARK_DIR / "data" / "benchmark.jsonl"
TASK_COUNT = 70
CATEGORIES = {"cpu", "compose"}
DOMAINS = {"earth-sciences", "engineering-sciences", "life-sciences", "mathematical-sciences", "physical-sciences"}


def load_manifest() -> dict:
    manifest = json.loads((BENCHMARK_DIR / "manifest.json").read_text())
    names = {task["name"] for task in manifest["tasks"]}
    if len(manifest["tasks"]) != TASK_COUNT or len(names) != TASK_COUNT:
        raise ValueError(f"Terminal-Bench-Science v0.1 must contain {TASK_COUNT} unique tasks")
    return manifest


def task_row(manifest: dict, task: dict) -> dict:
    name = f"{manifest['dataset'].split('/')[0]}/{task['name']}"
    return {
        "task_id": name,
        "task_name": name,
        "task_ref": task["ref"],
        "dataset_ref": manifest["ref"],
        "domain": task["domain"],
        "responses_create_params": {"input": []},
    }


def prepare(*, task_names: list[str] | None = None, category: str | None = None, domain: str | None = None) -> Path:
    """Write one identity row per selected task; filters combine, and no filter selects all 70 tasks."""
    manifest = load_manifest()
    tasks = select_tasks(manifest, task_names=task_names, category=category, domain=domain)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w") as output:
        for task in tasks:
            output.write(json.dumps(task_row(manifest, task)) + "\n")
    return OUTPUT_PATH


def select_tasks(
    manifest: dict, *, task_names: list[str] | None = None, category: str | None = None, domain: str | None = None
) -> list[dict]:
    """Return the manifest tasks a selection names; filters combine, and no filter selects all 70 tasks."""
    tasks = manifest["tasks"]
    if task_names is not None:
        unknown = set(task_names) - {task["name"] for task in tasks}
        if unknown:
            raise ValueError(f"Unknown Terminal-Bench-Science task names: {sorted(unknown)}")
        tasks = [task for task in tasks if task["name"] in task_names]
    if category is not None:
        if category not in CATEGORIES:
            raise ValueError(f"Unknown Terminal-Bench-Science category: {category}")
        tasks = [task for task in tasks if task["category"] == category]
    if domain is not None:
        if domain not in DOMAINS:
            raise ValueError(f"Unknown Terminal-Bench-Science domain: {domain}")
        tasks = [task for task in tasks if task["domain"] == domain]
    if not tasks:
        raise ValueError("The Terminal-Bench-Science task selection is empty")
    return tasks


if __name__ == "__main__":
    prepare()
