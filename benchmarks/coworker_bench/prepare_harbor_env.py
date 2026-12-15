# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the CoworkerBench tasks into the `coworker_bench` dataset entry for Gym's `harbor` environment server.

CoworkerBench publishes its tasks as Harbor task folders, so this script copies them unchanged from the pinned
revision of the Hugging Face dataset into `environments/harbor/coworker_bench/`, beside the entry's committed files
(the task folders are gitignored there). Run it with `python -m benchmarks.coworker_bench.prepare_harbor_env`.
"""

import shutil
from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ID = "mercor/coworker-bench"
# The dataset's main branch on 2026-12-09: 100 tasks of snapshot v1.0.0.
REVISION = "53d88d526f1fb35e160383435c4442c9ef1132e7"
ENTRY_DIR = Path(__file__).resolve().parents[2] / "environments" / "harbor" / "coworker_bench"


def write_entry(tasks_dir: Path, entry_dir: Path) -> list[str]:
    """Copy every task folder (one with a ``task.toml``) under ``tasks_dir`` into ``entry_dir``, replacing an
    earlier copy of the same task, and return the task names."""
    tasks = sorted(path for path in tasks_dir.iterdir() if (path / "task.toml").is_file())
    if not tasks:
        raise FileNotFoundError(f"No task folders with a task.toml in {tasks_dir}")
    for task in tasks:
        target = entry_dir / task.name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(task, target)
    return [task.name for task in tasks]


def prepare() -> Path:
    """Download the pinned tasks and write them into the entry."""
    snapshot = snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION, allow_patterns=["tasks/**"])
    names = write_entry(Path(snapshot) / "tasks", ENTRY_DIR)
    print(f"Prepared {len(names)} CoworkerBench tasks at {ENTRY_DIR}")
    return ENTRY_DIR


if __name__ == "__main__":
    prepare()
