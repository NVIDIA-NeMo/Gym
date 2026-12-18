# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Require a taskset version change when an entry changes the source, Gym inputs or saved index."""

import json
import os
import subprocess
import sys
import tomllib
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


def _files(base: str | None) -> dict[Path, bytes]:
    # Only tracked entry metadata, never files under downloaded task folders.
    args = ["ls-tree", "-r", "-z", "--name-only", base] if base else ["ls-files", "-z"]
    names = subprocess.check_output(["git", *args, "--", "environments/"]).decode().split("\0")
    tracked = {Path(name) for name in names}
    files = {}
    for path in sorted(tracked):
        if path.name != "taskset.yaml" or len(path.parts) != (4 if path.parts[1] == "harbor" else 3):
            continue
        for filename in ("taskset.yaml", "dataset.toml", "task_data.py", "verifier.py", "taskset-index.json"):
            entry_file = path.with_name(filename)
            if entry_file in tracked:
                files[entry_file] = subprocess.check_output(["git", "show", f"{base or ''}:{entry_file}"])
    return files


def _pins(files: dict[Path, bytes]) -> dict[str, tuple[str, object, object, Path]]:
    pins: dict[str, tuple[str, object, object, Path]] = {}
    for path, data in files.items():
        if path.name != "taskset.yaml":
            continue
        fields = yaml.safe_load(data)
        if not isinstance(fields, dict) or not all(isinstance(fields.get(k), str) for k in ("name", "version")):
            raise ValueError(f"{path}: name and version must be strings")
        name, version = fields["name"].strip(), fields["version"].strip()
        if name in pins:
            raise ValueError(f"{path}: duplicate taskset name {name!r}")
        config = tomllib.loads(files.get(path.with_name("dataset.toml"), b"").decode())
        upstream = config.get("dataset", {})
        gym = config.get("gym", {})
        # Match GymDatasetConfig.shapes_tasks. A run's repeat count and catalog labels do not change a task.
        defaults = {key: value for key, value in gym.get("defaults", {}).items() if key != "num_repeats"}
        inputs = (
            gym.get("source"),
            defaults,
            gym.get("tasks", {}),
            files.get(path.with_name("task_data.py")),
            files.get(path.with_name("verifier.py")),
            fields.get("source_revision"),
            upstream.get("name"),
            upstream.get("version"),
        )
        saved = files.get(path.with_name("taskset-index.json"))
        index = json.loads(saved) if saved is not None else None
        if saved is not None and (
            not isinstance(index, dict) or (index.get("taskset_id"), index.get("taskset_version")) != (name, version)
        ):
            raise ValueError(f"{path}: taskset-index.json belongs to a different name or version")
        pins[name] = (version, inputs, index, path)
    return pins


def check_versions(base: str) -> None:
    """Compare tracked entries by catalog name, including entries moved between directories."""
    previous = _pins(_files(base))
    for name, (version, inputs, index, path) in _pins(_files(None)).items():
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
