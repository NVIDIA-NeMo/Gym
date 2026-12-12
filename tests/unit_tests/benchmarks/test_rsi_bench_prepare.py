# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import subprocess
from pathlib import Path

from benchmarks.rsi_bench.prepare import fetch


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def test_fetch_copies_the_pinned_commits_task_folders_and_drops_stale_ones(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tasks" / "alpha" / "tests").mkdir(parents=True)
    (repo / "tasks" / "alpha" / "task.toml").write_text("[task]\n")
    (repo / "tasks" / "alpha" / "tests" / "test.sh").write_text("exit 0\n")
    (repo / "docs").mkdir()
    (repo / "docs" / "README.md").write_text("not a task\n")
    git("init", "-q", cwd=repo)
    git("add", ".", cwd=repo)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "one", cwd=repo)
    pinned = git("rev-parse", "HEAD", cwd=repo)
    (repo / "tasks" / "beta").mkdir()
    (repo / "tasks" / "beta" / "task.toml").write_text("[task]\n")
    git("add", ".", cwd=repo)
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "two", cwd=repo)

    entry = tmp_path / "entry"
    (entry / "stale").mkdir(parents=True)
    (entry / "stale" / "task.toml").write_text("[task]\n")
    (entry / "dataset.toml").write_text("[gym]\n")

    assert fetch(entry, commit=pinned, repository=f"file://{repo}") == ["alpha"]
    assert (entry / "alpha" / "tests" / "test.sh").read_text() == "exit 0\n"
    assert not (entry / "beta").exists() and not (entry / "stale").exists() and not (entry / "docs").exists()
    assert (entry / "dataset.toml").read_text() == "[gym]\n"
