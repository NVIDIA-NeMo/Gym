# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the 20 public ShellBench tasks into Gym's `shellbench` Harbor dataset entry.

The tasks come from the official public release on the Hugging Face Hub (OpenClaw/ShellBench), pinned to one
revision. Every downloaded file is checked against the release manifest's SHA-256, and the executable bits the
Hub does not preserve are restored from the release's task-modes.json. The task folders are used as published.

Usage:
    python -m benchmarks.shellbench.prepare
"""

import hashlib
import json
import os
import shutil
import stat
from pathlib import Path

from huggingface_hub import snapshot_download


BENCHMARK_DIR = Path(__file__).parent
GYM_ROOT = BENCHMARK_DIR.parent.parent
DATA_DIR = BENCHMARK_DIR / "data"
SOURCE_DIR = DATA_DIR / "source"
# The committed dataset entry; the task folders written beside its README.md and dataset.toml are gitignored.
HARBOR_ENTRY = GYM_ROOT / "environments" / "harbor" / "shellbench"
ENTRY_FILES = ("README.md", "dataset.toml")

SOURCE_REPO = "OpenClaw/ShellBench"
# Release public-v1. The manifest digest is the one the release's review.json approves.
SOURCE_REVISION = "e823fefcd509c7767df7f63b4733b9fb3df1b5aa"
RELEASE_MANIFEST_SHA256 = "510d7d66c7c4c33a80b6df045a756dc04f86797a2bf30f706629d58af0e69195"
NUM_TASKS = 20


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_release() -> Path:
    """Download the pinned release and verify it against its manifest; returns the release's tasks/ folder."""
    print(f"Downloading {SOURCE_REPO}@{SOURCE_REVISION} into {SOURCE_DIR}")
    snapshot_download(
        repo_id=SOURCE_REPO,
        repo_type="dataset",
        revision=SOURCE_REVISION,
        local_dir=SOURCE_DIR,
        allow_patterns=["release.json", "task-modes.json", "tasks/**"],
    )
    manifest_path = SOURCE_DIR / "release.json"
    if _sha256(manifest_path) != RELEASE_MANIFEST_SHA256:
        raise ValueError(f"{manifest_path} does not match the approved ShellBench release manifest")
    manifest = json.loads(manifest_path.read_text())

    tasks_dir = SOURCE_DIR / "tasks"
    expected = {name: entry for name, entry in manifest["files"].items() if name.startswith("tasks/")}
    present = {path.relative_to(SOURCE_DIR).as_posix() for path in tasks_dir.rglob("*") if path.is_file()}
    if present != set(expected):
        missing, extra = sorted(set(expected) - present), sorted(present - set(expected))
        raise ValueError(
            f"ShellBench tasks differ from the release manifest: missing {missing[:5]}, extra {extra[:5]}"
        )
    for name, entry in expected.items():
        if _sha256(SOURCE_DIR / name) != entry["sha256"]:
            raise ValueError(f"{name} does not match its SHA-256 in the ShellBench release manifest")

    modes_path = SOURCE_DIR / "task-modes.json"
    if _sha256(modes_path) != manifest["files"]["task-modes.json"]["sha256"]:
        raise ValueError(f"{modes_path} does not match its SHA-256 in the ShellBench release manifest")
    for name, executable in json.loads(modes_path.read_text()).items():
        path = tasks_dir / name
        mode = path.stat().st_mode
        exec_bits = stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        path.chmod(mode | exec_bits if executable else mode & ~exec_bits)
    return tasks_dir


def prepare() -> Path:
    """Replace the entry's task folders with the pinned release's, keeping the entry's committed files.

    SHELLBENCH_TASKS_DIR points at an already-downloaded tasks/ folder instead, which is copied unverified.
    """
    source_override = os.environ.get("SHELLBENCH_TASKS_DIR")
    tasks_dir = Path(source_override).expanduser().resolve() if source_override else fetch_release()
    task_dirs = sorted(path for path in tasks_dir.iterdir() if (path / "task.toml").is_file())
    if len(task_dirs) != NUM_TASKS:
        raise ValueError(f"Expected {NUM_TASKS} ShellBench tasks in {tasks_dir}, found {len(task_dirs)}")

    staging = DATA_DIR / ".shellbench.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for task_dir in task_dirs:
        shutil.copytree(task_dir, staging / task_dir.name)
    for name in ENTRY_FILES:
        if (HARBOR_ENTRY / name).is_file():
            shutil.copy2(HARBOR_ENTRY / name, staging / name)
    if HARBOR_ENTRY.exists():
        shutil.rmtree(HARBOR_ENTRY)
    staging.rename(HARBOR_ENTRY)

    print(f"Wrote {len(task_dirs)} ShellBench tasks to {HARBOR_ENTRY.relative_to(GYM_ROOT)}")
    return HARBOR_ENTRY


if __name__ == "__main__":
    prepare()
