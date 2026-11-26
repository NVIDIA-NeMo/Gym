# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Take a task's grading files out of its container before the agent runs, and put them back to grade.

Run from ``/workspace`` with the container's Python 3. ``stash`` packs the task folder's grading files
(its preprocess, evaluation and ground-truth folders and the answer files the Toolathlon checkout lists) into
one archive and deletes them; the resources server downloads the archive and deletes it too, so nothing the
agent can reach holds them. ``restore`` deletes whatever now sits at those names and unpacks the archive the
resources server uploaded back.

Which names are grading files is the checkout's own list (``scripts/containerized/task_artifact_guard.py``),
read at run time, so this file carries no copy of it.
"""

import os
import shutil
import sys
import tarfile


sys.path.insert(0, os.getcwd())
from scripts.containerized import task_artifact_guard as guard  # noqa: E402


def protected(name: str) -> bool:
    return name in guard.PROTECTED_DIRECTORIES or guard._is_protected_file_name(name)


def remove(path: str) -> None:
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.unlink(path)


def stash(task_path: str, archive: str) -> None:
    names = sorted(name for name in os.listdir(task_path) if protected(name))
    missing = sorted(set(guard.REQUIRED_DIRECTORIES) - set(names))
    if missing:
        raise SystemExit(f"task folder {task_path} has no {missing}")
    with tarfile.open(archive, "w") as tar:
        for name in names:
            tar.add(os.path.join(task_path, name), arcname=name)
    os.chmod(archive, 0o600)
    for name in names:
        remove(os.path.join(task_path, name))
    print("\n".join(names))


def restore(task_path: str, archive: str) -> None:
    for name in os.listdir(task_path):
        if protected(name):
            remove(os.path.join(task_path, name))
    with tarfile.open(archive) as tar:
        tar.extractall(task_path, filter="tar")
    os.unlink(archive)


def main() -> None:
    action, task_path, archive = sys.argv[1:4]
    {"stash": stash, "restore": restore}[action](task_path, archive)


if __name__ == "__main__":
    main()
