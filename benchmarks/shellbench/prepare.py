# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare ShellBench public task folders for Gym's harbor environment server.

Clones https://github.com/ShellBench/public-tasks at the pinned revision and copies the 20
public task folders into environments/harbor/shellbench/ so that
`gym eval run shellbench/codex ...` and `gym eval run shellbench/claude_code ...` can find them.

Usage:
    python -m benchmarks.shellbench.prepare
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path


GYM_ROOT = Path(__file__).parent.parent.parent
BENCHMARK_DIR = Path(__file__).parent
HARBOR_ENTRY = GYM_ROOT / "environments" / "harbor" / "shellbench"
TASK_REPOSITORY = "https://github.com/ShellBench/public-tasks"
TASK_REVISION = "f3dcf8fa7cdfe6717cc768f4535a6a647590bcf3"
NUM_TASKS = 20
_FULL_COMMIT = re.compile(r"[0-9a-f]{40}")


def _git(repo_path: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo_path), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def prepare(*, task_revision: str = TASK_REVISION) -> None:
    """Clone ShellBench/public-tasks and write the 20 task folders into the Harbor entry.

    ``task_revision`` is the full 40-character commit hash to check out. Defaults to the
    pinned revision; override only when re-pinning the benchmark.
    """
    if not _FULL_COMMIT.fullmatch(task_revision):
        raise ValueError(f"task_revision must be a full 40-character commit hash, got {task_revision!r}")

    repo_path = BENCHMARK_DIR / "public-tasks"
    if not repo_path.exists():
        subprocess.run(["git", "clone", TASK_REPOSITORY, str(repo_path)], check=True)

    if _git(repo_path, "rev-parse", "HEAD") != task_revision:
        if (
            subprocess.run(["git", "-C", str(repo_path), "cat-file", "-e", f"{task_revision}^{{commit}}"]).returncode
            != 0
        ):
            _git(repo_path, "fetch", "--quiet", "origin", task_revision)
        _git(repo_path, "checkout", "--quiet", "--detach", task_revision)

    tasks_dir = repo_path / "tasks" / "public"
    task_dirs = sorted(p for p in tasks_dir.iterdir() if p.is_dir())
    if len(task_dirs) != NUM_TASKS:
        raise AssertionError(f"Expected {NUM_TASKS} public tasks, found {len(task_dirs)}")

    for task_dir in task_dirs:
        dst = HARBOR_ENTRY / task_dir.name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(task_dir, dst)

    print(f"Wrote {len(task_dirs)} ShellBench task folders to {HARBOR_ENTRY.relative_to(GYM_ROOT)}")


if __name__ == "__main__":
    prepare()
