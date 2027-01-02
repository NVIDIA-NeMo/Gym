# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Require a committed index per taskset and a version change when its inputs or index change."""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml


def _base() -> str:
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if event_path:
        event = json.loads(Path(event_path).read_text())
        if "pull_request" in event:
            return event["pull_request"]["base"]["sha"]
        if "merge_group" in event:
            return event["merge_group"]["base_sha"]
    return "HEAD"


def _entries(base: str | None) -> dict[Path, dict[Path, bytes]]:
    # Compare Git object IDs and modes so even large task inputs never need to be read into memory.
    fmt = "--format=%(objectmode) %(objectname)%x09%(path)"
    args = ["ls-tree", "-r", "-z", fmt, base] if base else ["ls-files", "-z", fmt]
    tracked = subprocess.check_output(["git", *args, "--", "environments/"])
    entries: dict[Path, dict[Path, bytes]] = {}
    for record in tracked.split(b"\0"):
        if not record:
            continue
        identity, name = record.split(b"\t", 1)
        path = Path(os.fsdecode(name))
        depth = 3 if path.parts[1] == "harbor" else 2
        if len(path.parts) > depth:
            root = Path(*path.parts[:depth])
            entries.setdefault(root, {})[path.relative_to(root)] = identity
    return entries


def _task_inputs(files: dict[Path, bytes]) -> dict[Path, bytes]:
    """Tracked tasks, template inputs and shared Gym code, relative to the catalog entry."""
    roots = {path.parent for path in files if path.name == "task.toml"}
    # The template renderer skips these at the root.
    excluded = {
        "taskset.yaml",
        "taskset-index.json",
        "README.md",
        "manifest.toml",
        "compose-images.json",
        "built-images.json",
    }
    # The dataset checksum covers the entire TOML file, even for pulled tasks.
    shared = {Path("dataset.toml"), Path("task_data.py"), Path("verifier.py")}
    inputs = {}
    for path, identity in files.items():
        if path.parent == Path(".") and path.name in excluded:
            continue
        if path.parts[0].startswith(".") and path.name != ".gitignore":
            continue
        if path in shared or any(parent in roots for parent in path.parents):
            inputs[path] = identity
    return inputs


def _read(base: str | None, path: Path) -> bytes:
    return subprocess.check_output(["git", "show", f"{base or ''}:{path}"])


@dataclass
class _Entry:
    path: Path
    version: str
    inputs: tuple
    index: dict | None
    removed_task_ids: dict[str, str]

    def task_folders(self) -> dict[str, str]:
        """Look up folders by ID so moving a task does not count as removing it."""
        if self.index is None:
            return {}
        tasks = self.index.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError(f"{self.path}: expected a nonempty task list in taskset-index.json")
        folders = {}
        for row in tasks:
            task_id = row.get("task_id") if isinstance(row, dict) else None
            if not isinstance(task_id, str) or not task_id.strip() or task_id in folders:
                raise ValueError(f"{self.path}: missing or duplicate task ID {task_id!r}")
            folder = row.get("folder", task_id)
            if not isinstance(folder, str) or not folder.strip():
                raise ValueError(f"{self.path}: invalid folder for {task_id!r}")
            folders[task_id] = folder
        return folders


def _check_removals(entry: _Entry, previous: _Entry | None) -> None:
    current = entry.task_folders()
    if active := current.keys() & entry.removed_task_ids.keys():
        raise ValueError(f"{entry.path}: remove active IDs from removed_task_ids: {sorted(active)}")
    if previous is None:
        return
    prior = previous.task_folders()
    missing = prior.keys() - current.keys() - entry.removed_task_ids.keys()
    if not missing:
        return

    by_folder = {folder: task_id for task_id, folder in current.items()}
    changes = []
    for task_id in sorted(missing):
        folder = prior[task_id]
        replacement = by_folder.get(folder)
        hint = f" (possible rename to {replacement!r} in {folder}/)" if replacement else ""
        changes.append(f"{task_id!r}{hint}")
    raise ValueError(
        f"{entry.path}: task IDs disappeared: {', '.join(changes)}. Keep the ID for the same task, or explain "
        "each intentional removal in removed_task_ids in taskset.yaml"
    )


def _pins(base: str | None) -> dict[str, _Entry]:
    pins: dict[str, _Entry] = {}
    for root, files in _entries(base).items():
        if Path("taskset.yaml") not in files:
            continue
        path = root / "taskset.yaml"
        fields = yaml.safe_load(_read(base, path))
        if not isinstance(fields, dict) or not all(isinstance(fields.get(k), str) for k in ("name", "version")):
            raise ValueError(f"{path}: name and version must be strings")
        name, version = fields["name"].strip(), fields["version"].strip()
        if name in pins:
            raise ValueError(f"{path}: duplicate taskset name {name!r}")
        inputs = (_task_inputs(files), fields.get("source_revision"), fields.get("original_task_ids", {}))
        # The base can predate indexing. Only enforce the requirement on what will be committed.
        index_file = Path("taskset-index.json")
        index_path = root / index_file
        if base is None and index_file not in files:
            raise ValueError(
                f"{path}: commit {index_path} alongside taskset.yaml. "
                f"Generate it with gym dataset index {root} --output {index_path}"
            )
        saved = _read(base, index_path) if index_file in files else None
        index = json.loads(saved) if saved is not None else None
        if saved is not None and (
            not isinstance(index, dict) or (index.get("taskset_id"), index.get("taskset_version")) != (name, version)
        ):
            raise ValueError(f"{path}: taskset-index.json belongs to a different name or version")
        reasons = fields.get("removed_task_ids", {})
        if not isinstance(reasons, dict) or any(
            not isinstance(reason, str) or not reason.strip() for reason in reasons.values()
        ):
            raise ValueError(f"{path}: removed_task_ids must map task IDs to nonempty reasons")
        pins[name] = _Entry(path, version, inputs, index, reasons)
    return pins


def check_versions(base: str) -> None:
    """Compare tracked entries by catalog name, including entries moved between directories."""
    previous = _pins(base)
    for name, entry in _pins(None).items():
        old = previous.get(name)
        if old and entry.version == old.version:
            # An owner may record an existing version's first index without changing its inputs.
            if entry.inputs != old.inputs or (old.index is not None and entry.index != old.index):
                raise ValueError(
                    f"{entry.path}: task inputs or index changed for {name}@{entry.version}. Set a new taskset version"
                )
        _check_removals(entry, old)


if __name__ == "__main__":
    try:
        check_versions(_base())
    except (KeyError, OSError, ValueError, yaml.YAMLError) as error:
        sys.exit(str(error))
