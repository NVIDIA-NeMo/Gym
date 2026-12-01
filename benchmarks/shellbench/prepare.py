# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare ShellBench task folders for Gym's harbor environment server.

Copies the 20 public task folders from benchmarks/shellbench/tasks/ into
environments/harbor/shellbench/ so that `gym eval run shellbench/codex ...`
and `gym eval run shellbench/claude_code ...` can find them.

Usage:
    python -m benchmarks.shellbench.prepare
"""

from __future__ import annotations

import shutil
from pathlib import Path


GYM_ROOT = Path(__file__).parent.parent.parent
BENCHMARK_DIR = Path(__file__).parent
TASKS_DIR = BENCHMARK_DIR / "tasks"
HARBOR_ENTRY = GYM_ROOT / "environments" / "harbor" / "shellbench"
NUM_TASKS = 20


def prepare() -> None:
    task_dirs = sorted(p for p in TASKS_DIR.iterdir() if p.is_dir())
    if len(task_dirs) != NUM_TASKS:
        raise AssertionError(f"Expected {NUM_TASKS} task folders in {TASKS_DIR}, found {len(task_dirs)}")

    for task_dir in task_dirs:
        dst = HARBOR_ENTRY / task_dir.name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(task_dir, dst)

    print(f"Wrote {len(task_dirs)} ShellBench task folders to {HARBOR_ENTRY.relative_to(GYM_ROOT)}")


if __name__ == "__main__":
    prepare()
