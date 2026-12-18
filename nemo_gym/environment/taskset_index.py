# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record or verify the exact tasks of a catalog release without building images or running task code."""

import json
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

from nemo_gym.data.tasks.harbor.dataset_config import DATASET_FILE, read_dataset_config
from nemo_gym.data.tasks.harbor.entries import DatasetEntry
from nemo_gym.data.tasks.harbor.manifest import check_manifest
from nemo_gym.data.tasks.harbor.models import HarborTaskConfig
from nemo_gym.data.tasks.harbor.parameterized import is_harbor_name, is_template_folder, render_template_folder
from nemo_gym.data.tasks.harbor.prepare import entry_folder
from nemo_gym.data.tasks.harbor.python_verifier import python_verifier_for
from nemo_gym.data.tasks.harbor.task import TASK_FILE, effective_task_digest, iter_task_folders
from nemo_gym.environment.taskset import TasksetManifest, read_taskset


def _index(root: Path, release: TasksetManifest) -> dict[str, object]:
    dataset = read_dataset_config(root)
    manifest = check_manifest(root)
    digests = manifest.task_digests
    if not digests or manifest.unhashable or any(value is None for value in digests.values()):
        raise ValueError(f"{root}: a release needs a complete, readable set of task folders")

    tasks: dict[str, dict[str, str]] = {}
    for folder in iter_task_folders(root):
        path = folder / TASK_FILE
        if folder.is_symlink():
            raise ValueError(f"Task folder must not be a symlink: {folder}")
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        config = HarborTaskConfig.model_validate(raw)
        name = config.task.get("name") if "task" in raw else folder.name
        if not isinstance(name, str) or ("task" in raw and not is_harbor_name(name)):
            raise ValueError(f"{path}: [task].name must be org/name")
        if name in tasks:
            raise ValueError(f"{path}: duplicate Harbor task ID {name!r}")
        version = config.task.get("version")
        if version is not None and (not isinstance(version, str) or not version.strip()):
            raise ValueError(f"{path}: [task].version must be a non-empty string")
        folder_digest = digests.get(folder.name)
        if folder_digest is None:
            raise ValueError(f"Missing task digest for {folder}")
        verifier = python_verifier_for(folder, root) if not config.steps else None
        digest = effective_task_digest(folder, folder_digest, dataset, root=root, python_verifier=verifier)
        tasks[name] = {
            "gym_task_id": folder.name,
            "task_version": version or f"sha256:{digest}",
            "digest": digest,
            "folder_digest": folder_digest,
        }

    if len(tasks) != len(digests):
        raise ValueError(f"{root}: the set of task folders changed during indexing")
    index: dict[str, object] = {
        "schema_version": 1,
        "taskset_id": release.name,
        "taskset_version": release.version,
        "dataset_digest": manifest.digest,
        "tasks": [{"task_id": name, **tasks[name]} for name in sorted(tasks)],
    }
    if manifest.ref:
        index["source"] = manifest.ref
    if release.source_revision:
        index["source_revision"] = release.source_revision
    path = root / DATASET_FILE
    if path.is_file():
        upstream = tomllib.loads(path.read_text(encoding="utf-8")).get("dataset", {})
        if upstream:
            if "version" in upstream and (not isinstance(upstream["version"], str) or not upstream["version"].strip()):
                raise ValueError(f"{path}: [dataset].version must be a non-empty string")
            index["harbor_dataset"] = {key: upstream[key] for key in ("name", "version") if key in upstream}
    return index


def index_taskset(folder: Path, output: Path, *, check: bool = False) -> None:
    """Write a portable release index once, or compare the complete release with a saved index."""
    folder = folder.resolve()
    release = read_taskset(folder)
    source = read_dataset_config(folder).source
    root = entry_folder(DatasetEntry(name=folder.name, folder=folder, source=source)) if source else folder
    if output.resolve().is_relative_to(root.resolve()) or output.resolve().is_relative_to(folder):
        raise ValueError("Save the index outside the taskset so it cannot become part of a task")
    if is_template_folder(root):
        with TemporaryDirectory() as work:
            index = _index(render_template_folder(root, Path(work) / "rendered"), release)
    else:
        index = _index(root, release)
    if check:
        if json.loads(output.read_text(encoding="utf-8")) != index:
            raise ValueError(f"{release.name}@{release.version} differs from {output}. Check the inputs and version")
        return
    with output.open("x", encoding="utf-8") as stream:
        json.dump(index, stream, indent=2, sort_keys=True)
        stream.write("\n")
