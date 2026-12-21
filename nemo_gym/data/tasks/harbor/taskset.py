# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable catalog metadata for a folder of Harbor tasks."""

import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import Field, model_validator

from nemo_gym.data.catalog import (
    CatalogMetadata,
    GitHubLogin,
    License,
    ListedCapability,
    ListedDomain,
    ManifestRequirements,
    NonEmptyString,
)
from nemo_gym.data.tasks.harbor.dataset_config import DATASET_FILE, TASKSET_FILE, TRAINING_SPLITS, read_dataset_config
from nemo_gym.data.tasks.harbor.errors import HarborTaskError
from nemo_gym.data.tasks.harbor.hub import HubRef
from nemo_gym.data.tasks.harbor.parameterized import is_harbor_name, is_template_folder
from nemo_gym.data.tasks.harbor.task import TASK_FILE, iter_task_folders


_SEGMENT = r"[a-zA-Z0-9][a-zA-Z0-9._-]*"


def taskset_task_id(folder: Path, raw: Mapping[str, object]) -> str:
    """Resolve a catalog task's ID from task.toml, following Harbor's folder fallback when [task] is absent."""
    if "task" not in raw:
        return folder.name
    task = raw["task"]
    name = task.get("name") if isinstance(task, dict) else None
    if not isinstance(name, str) or not is_harbor_name(name):
        raise HarborTaskError(f"{folder / TASK_FILE}: [task].name must be org/name")
    return name


class TasksetMetadata(CatalogMetadata):
    """One version of a named taskset, independent of its checkout, agent and deployment."""

    name: Annotated[NonEmptyString, Field(pattern=rf"^{_SEGMENT}(/{_SEGMENT})*$")]
    version: Annotated[NonEmptyString, Field(pattern=rf"^{_SEGMENT}$")]
    kind: Literal["environment", "benchmark"]
    description: NonEmptyString
    maintainers: list[GitHubLogin] = Field(min_length=1)
    capabilities: list[ListedCapability] | Literal["unknown"]
    domains: list[ListedDomain] | Literal["unknown"]
    licensing: License
    requirements: ManifestRequirements
    overlaps_with: list[NonEmptyString] | None = Field(default=None, min_length=1)
    primary_metric: NonEmptyString | None = None
    data_access: Literal["public", "internal", "restricted"]
    intended_use: Literal["training", "evaluation", "both"]
    # Maps a task folder's basename to its pre-conversion ID when that ID cannot be used as a folder name.
    original_task_ids: dict[NonEmptyString, NonEmptyString] = Field(default_factory=dict)
    # A reason per ID intentionally dropped when publishing a taskset update.
    removed_task_ids: dict[NonEmptyString, NonEmptyString] = Field(default_factory=dict)
    source_revision: str | None = Field(default=None, pattern=r"^([0-9a-f]{40}|sha256:[0-9a-f]{64})$")

    @model_validator(mode="after")
    def check_selection(self) -> Self:
        if self.version.lower() == "latest":
            raise ValueError("Give the taskset a fixed version")
        if self.requirements.gpu is None or self.requirements.network is None:
            raise ValueError("Specify requirements.gpu and requirements.network, or use unknown")
        if self.kind == "benchmark" and self.intended_use == "training":
            raise ValueError("A benchmark must allow evaluation. Use kind: environment for training-only tasks")
        if self.intended_use != "training" and self.primary_metric is None:
            raise ValueError("Specify primary_metric for evaluation, or use unknown")
        if any(login.lower() == "todo" for login in self.maintainers):
            raise ValueError("Replace the TODO maintainer with a login")
        return self


def check_taskset_source(folder: Path, manifest: TasksetMetadata) -> None:
    """Check the source reference without fetching data or executing contributor code."""
    config = read_dataset_config(folder)
    path = folder / DATASET_FILE
    if path.is_file():
        dataset = tomllib.loads(path.read_text(encoding="utf-8")).get("dataset")
        if dataset is not None and (not isinstance(dataset, dict) or not is_harbor_name(dataset.get("name"))):
            raise ValueError(f"{path}: [dataset].name must be org/name")
        if dataset and "version" in dataset:
            version = dataset["version"]
            if not isinstance(version, str) or not version.strip():
                raise ValueError(f"{path}: [dataset].version must be a non-empty string")
    if config.license is not None:
        # DatasetLicense predates SPDX and spells the same licenses differently.
        spdx = {
            "Apache 2.0": "Apache-2.0",
            "MIT": "MIT",
            "Creative Commons Attribution 4.0 International": "CC-BY-4.0",
            "Creative Commons Attribution-ShareAlike 4.0 International": "CC-BY-SA-4.0",
            "CC-BY-SA-4.0 AND LicenseRef-OpenMDW-1.1": "CC-BY-SA-4.0 AND LicenseRef-OpenMDW-1.1",
            "CC BY-SA 4.0": "CC-BY-SA-4.0",
            "CC BY-NC 3.0": "CC-BY-NC-3.0",
            "GNU General Public License v3.0": "GPL-3.0-only",
        }.get(config.license)
        if spdx and manifest.licensing != spdx:
            raise ValueError(f"{path}: [gym].license requires licensing: {spdx}")
    if config.source:
        ref = HubRef.parse(config.source)
        if not ref.version or ref.version.lower() == "latest":
            raise ValueError("Pin [gym].source to a version or sha256 digest")
        if ref.version.startswith("sha256:") and not re.fullmatch(r"sha256:[0-9a-f]{64}", ref.version):
            raise ValueError("Malformed sha256 digest in [gym].source")
    elif not (manifest.source_revision or is_template_folder(folder) or iter_task_folders(folder)):
        raise ValueError("Include the task folders, pin [gym].source, or supply source_revision for generated tasks")

    # A license alone defaults to validation. Check the same split the generated run config uses.
    split = config.effective_type
    if split in TRAINING_SPLITS and (manifest.intended_use == "evaluation" or manifest.kind == "benchmark"):
        raise ValueError(
            f"An evaluation-only taskset or benchmark cannot use split {split!r}. Set [gym].type to 'benchmark'"
        )
    if split not in TRAINING_SPLITS and manifest.intended_use == "training":
        raise ValueError(f"Training-only tasks cannot use split {split!r}. Specify [gym].type and a license")


def _read_fields(path: Path) -> object:
    # PyYAML otherwise keeps the last value, silently changing an access label or version.
    text = path.read_text(encoding="utf-8")
    node = yaml.compose(text, Loader=yaml.SafeLoader)
    if isinstance(node, yaml.MappingNode):
        keys: set[str] = set()
        for key, _ in node.value:
            if not isinstance(key, yaml.ScalarNode) or key.tag != "tag:yaml.org,2002:str" or key.value in keys:
                raise ValueError(f"Invalid or duplicate field on line {key.start_mark.line + 1}")
            keys.add(key.value)
    return yaml.safe_load(text)


def read_taskset(folder: Path) -> TasksetMetadata:
    """Read and validate a taskset entry without preparing its tasks."""
    path = folder / TASKSET_FILE
    try:
        manifest = TasksetMetadata.model_validate(_read_fields(path))
        check_taskset_source(folder, manifest)
    except (ValueError, yaml.YAMLError) as error:
        raise ValueError(f"{path}: {error}") from error
    return manifest
