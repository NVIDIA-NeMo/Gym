# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the 20 public ShellBench tasks into Gym's `shellbench` Harbor dataset entry.

The tasks come from the official public release on the Hugging Face Hub (OpenClaw/ShellBench), pinned to one
revision. Every downloaded file is checked against the release manifest's SHA-256, and the executable bits the
Hub does not preserve are restored from the release's task-modes.json. The task folders are used as published.

Usage:
    python -m benchmarks.shellbench.prepare
"""

import fcntl
import hashlib
import json
import os
import shutil
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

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


def _folder_state(folder: Path) -> dict[str, tuple[str, bool]]:
    """Every file under ``folder`` by relative path: its SHA-256 and whether its owner may execute it."""
    return {
        path.relative_to(folder).as_posix(): (_sha256(path), bool(path.stat().st_mode & stat.S_IXUSR))
        for path in folder.rglob("*")
        if path.is_file()
    }


@contextmanager
def _prepare_lock() -> Iterator[None]:
    """Serialise preparation runs that share this checkout, so two never replace the same task folder at once."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / ".prepare.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def prepare() -> Path:
    """Bring the entry's task folders in line with the pinned release, touching only the folders that differ.

    A task folder whose files and executable bits already match the release is left in place, so an evaluation
    reading it is not disturbed. A changed task folder is staged in full, then swapped in with renames. Only the
    release's task folders are ever replaced: everything else in the entry (README.md, dataset.toml, the records
    Gym writes beside the tasks such as manifest.toml and the image records, and any other task folder) is kept.

    SHELLBENCH_TASKS_DIR points at an already-downloaded tasks/ folder instead, which is copied unverified.
    """
    with _prepare_lock():
        source_override = os.environ.get("SHELLBENCH_TASKS_DIR")
        tasks_dir = Path(source_override).expanduser().resolve() if source_override else fetch_release()
        task_dirs = sorted(path for path in tasks_dir.iterdir() if (path / "task.toml").is_file())
        if len(task_dirs) != NUM_TASKS:
            raise ValueError(f"Expected {NUM_TASKS} ShellBench tasks in {tasks_dir}, found {len(task_dirs)}")

        HARBOR_ENTRY.mkdir(parents=True, exist_ok=True)
        wanted = {task_dir.name for task_dir in task_dirs}
        changed = [
            task_dir
            for task_dir in task_dirs
            if not (HARBOR_ENTRY / task_dir.name).is_dir()
            or _folder_state(HARBOR_ENTRY / task_dir.name) != _folder_state(task_dir)
        ]
        stale = sorted(
            path for path in HARBOR_ENTRY.iterdir() if (path / "task.toml").is_file() and path.name not in wanted
        )

        if changed:
            staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=DATA_DIR))
            try:
                for task_dir in changed:
                    shutil.copytree(task_dir, staging / task_dir.name)
                for task_dir in changed:
                    target = HARBOR_ENTRY / task_dir.name
                    if target.exists():
                        target.rename(staging / f"{task_dir.name}.old")
                    (staging / task_dir.name).rename(target)
            finally:
                shutil.rmtree(staging, ignore_errors=True)

    entry = HARBOR_ENTRY.relative_to(GYM_ROOT)
    print(f"{entry}: {len(task_dirs) - len(changed)} ShellBench tasks already up to date, {len(changed)} written")
    if stale:
        print(
            f"Warning: {entry} also holds task folders the release does not have, left in place: "
            f"{', '.join(path.name for path in stale)}. Remove them by hand if they should not be evaluated."
        )
    return HARBOR_ENTRY


if __name__ == "__main__":
    prepare()
