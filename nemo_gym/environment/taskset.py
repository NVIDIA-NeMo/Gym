# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable catalog metadata for a folder of Harbor tasks."""

import re
import tomllib
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import Field, ValidationError, model_validator

from nemo_gym.data.tasks.harbor.dataset_config import DATASET_FILE, TASKSET_FILE, read_dataset_config
from nemo_gym.data.tasks.harbor.hub import HubRef
from nemo_gym.data.tasks.harbor.parameterized import is_harbor_name, is_template_folder
from nemo_gym.data.tasks.harbor.task import iter_task_folders
from nemo_gym.environment.manifest import (
    CatalogManifest,
    GitHubLogin,
    License,
    ListedCapability,
    ListedDomain,
    ManifestRequirements,
    NonEmptyString,
    load_manifest,
)


_SEGMENT = r"[a-zA-Z0-9][a-zA-Z0-9._-]*"


class TasksetManifest(CatalogManifest):
    """One release of a named taskset, independent of its checkout, agent and deployment."""

    name: Annotated[NonEmptyString, Field(pattern=rf"^{_SEGMENT}(/{_SEGMENT})*$")]
    version: Annotated[NonEmptyString, Field(pattern=rf"^{_SEGMENT}$")]
    kind: Literal["environment", "benchmark"]
    description: NonEmptyString
    maintainers: list[GitHubLogin] = Field(min_length=1)
    capabilities: list[ListedCapability] | Literal["unknown"]
    domains: list[ListedDomain] | Literal["unknown"]
    licensing: License
    requirements: ManifestRequirements
    primary_metric: NonEmptyString | None = None
    data_access: Literal["public", "internal", "restricted"]
    intended_use: Literal["training", "evaluation", "both"]
    source_revision: str | None = Field(default=None, pattern=r"^([0-9a-f]{40}|sha256:[0-9a-f]{64})$")

    @model_validator(mode="after")
    def check_selection(self) -> Self:
        if self.version.lower() == "latest":
            raise ValueError("Give the taskset a fixed release version")
        if self.requirements.gpu is None or self.requirements.network is None:
            raise ValueError("Specify requirements.gpu and requirements.network, or use unknown")
        if self.intended_use != "training" and self.primary_metric is None:
            raise ValueError("Specify primary_metric for evaluation, or use unknown")
        if any(login.lower() == "todo" for login in self.maintainers):
            raise ValueError("Replace the TODO maintainer with a login")
        return self


def _check_source(folder: Path, manifest: TasksetManifest) -> None:
    """Check the release reference without fetching data or executing contributor code."""
    config = read_dataset_config(folder)
    path = folder / DATASET_FILE
    if path.is_file():
        dataset = tomllib.loads(path.read_text(encoding="utf-8")).get("dataset")
        if dataset is not None and (not isinstance(dataset, dict) or not is_harbor_name(dataset.get("name"))):
            raise ValueError(f"{path}: [dataset].name must be org/name")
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
    if config.type == "train" and manifest.intended_use == "evaluation":
        raise ValueError("An evaluation-only taskset cannot declare [gym] type = 'train'")
    if config.source:
        ref = HubRef.parse(config.source)
        if not ref.version or ref.version.lower() == "latest":
            raise ValueError("Pin [gym].source to a release or sha256 digest")
        if ref.version.startswith("sha256:") and not re.fullmatch(r"sha256:[0-9a-f]{64}", ref.version):
            raise ValueError("Malformed sha256 digest in [gym].source")
    elif not (manifest.source_revision or is_template_folder(folder) or iter_task_folders(folder)):
        raise ValueError("Include the task folders, pin [gym].source, or supply source_revision for generated tasks")


def _read_fields(path: Path) -> object:
    # PyYAML otherwise keeps the last value, silently changing an access label or release.
    text = path.read_text(encoding="utf-8")
    node = yaml.compose(text, Loader=yaml.SafeLoader)
    if isinstance(node, yaml.MappingNode):
        keys: set[str] = set()
        for key, _ in node.value:
            if not isinstance(key, yaml.ScalarNode) or key.tag != "tag:yaml.org,2002:str" or key.value in keys:
                raise ValueError(f"Invalid or duplicate field on line {key.start_mark.line + 1}")
            keys.add(key.value)
    return yaml.safe_load(text)


def read_taskset(folder: Path) -> TasksetManifest:
    """Read and validate a taskset entry without preparing its tasks."""
    path = folder / TASKSET_FILE
    try:
        manifest = TasksetManifest.model_validate(_read_fields(path))
        _check_source(folder, manifest)
    except (ValueError, yaml.YAMLError) as error:
        raise ValueError(f"{path}: {error}") from error
    return manifest


def create_taskset(
    folder: Path,
    source: Path,
    *,
    version: str,
    data_access: str,
    intended_use: str,
    name: str | None = None,
    source_revision: str | None = None,
) -> TasksetManifest:
    """Copy reviewed catalog fields and require explicit release, access and intended use."""
    entry = load_manifest(source)
    fields = entry.model_dump(mode="json", include=TasksetManifest.model_fields.keys() - {"version"})
    fields.update(
        name=name or entry.name,
        version=version,
        data_access=data_access,
        intended_use=intended_use,
        source_revision=source_revision,
    )
    try:
        manifest = TasksetManifest.model_validate(fields)
    except ValidationError as error:
        raise ValueError(f"Cannot create {TASKSET_FILE} from {source}: {error}") from error
    _check_source(folder, manifest)
    text = yaml.safe_dump(manifest.model_dump(mode="json", exclude_none=True), sort_keys=False, allow_unicode=True)
    with (folder / TASKSET_FILE).open("x", encoding="utf-8") as output:
        output.write(text)
    return manifest
