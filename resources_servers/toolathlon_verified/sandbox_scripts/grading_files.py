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
"""Take a task's grading files out of its container before the agent runs, and put them back to grade.

Run from ``/workspace`` with the checkout's interpreter (``uv run python``), which the checkout module imported
below needs. ``stash`` packs the task folder's grading files
(its preprocess, evaluation and ground-truth folders and the answer files the Toolathlon checkout lists) into
one archive and deletes them; the resources server downloads the archive and deletes it too, so nothing the
agent can reach holds them. ``restore`` deletes whatever now sits at those names and unpacks the archive the
resources server uploaded back. Given the archive of the task folder as the checkout has it, ``restore`` first
puts back every other file of the task folder that is gone, so an agent that deleted the folder is still graded.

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


def make_real_folders(task_path: str) -> None:
    """Make every folder from the working directory down to the task folder a folder, not a link or a file."""
    current = os.getcwd()
    for part in os.path.relpath(task_path, current).split(os.sep):
        current = os.path.join(current, part)
        if os.path.islink(current) or (os.path.lexists(current) and not os.path.isdir(current)):
            remove(current)
        os.makedirs(current, exist_ok=True)


def restore_missing(task_path: str, task_archive: str) -> None:
    """Unpack the files of the checkout's task folder that the container no longer has; keep those it has."""
    root = os.getcwd()
    prefix = os.path.relpath(task_path, root).split(os.sep)
    with tarfile.open(task_archive) as tar:
        for member in tar:
            parts = member.name.split("/")
            inside = parts[len(prefix) :]
            if parts[: len(prefix)] != prefix or not inside or protected(inside[0]):
                continue
            if os.path.lexists(os.path.join(root, member.name)):
                continue
            try:
                tar.extract(member, root, filter="tar")
            except tarfile.FilterError:
                # A folder on the way is a link that leads out of the working directory; nothing is written there.
                continue
    os.unlink(task_archive)


def restore(task_path: str, archive: str, task_archive: str | None = None) -> None:
    make_real_folders(task_path)
    if task_archive:
        restore_missing(task_path, task_archive)
    for name in os.listdir(task_path):
        if protected(name):
            remove(os.path.join(task_path, name))
    with tarfile.open(archive) as tar:
        tar.extractall(task_path, filter="tar")
    os.unlink(archive)


def main() -> None:
    action, *arguments = sys.argv[1:]
    {"stash": stash, "restore": restore}[action](*arguments)


if __name__ == "__main__":
    main()
