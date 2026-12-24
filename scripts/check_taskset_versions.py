# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Require a committed index per taskset and a version change when its inputs or index change."""

import json
import os
import subprocess
import sys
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


def _pins(base: str | None) -> dict[str, tuple[str, object, object, Path]]:
    pins: dict[str, tuple[str, object, object, Path]] = {}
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
        pins[name] = (version, inputs, index, path)
    return pins


def check_versions(base: str) -> None:
    """Compare tracked entries by catalog name, including entries moved between directories."""
    previous = _pins(base)
    for name, (version, inputs, index, path) in _pins(None).items():
        if name not in previous:
            continue
        old_version, old_inputs, old_index, _ = previous[name]
        # An owner may record an existing version's first index without claiming a change to its inputs.
        if version == old_version and (inputs != old_inputs or (old_index is not None and index != old_index)):
            raise ValueError(f"{path}: task inputs or index changed for {name}@{version}. Set a new taskset version")


if __name__ == "__main__":
    try:
        check_versions(_base())
    except (KeyError, OSError, ValueError, yaml.YAMLError) as error:
        sys.exit(str(error))
