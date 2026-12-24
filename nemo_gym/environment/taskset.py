# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate a portable taskset entry from a reviewed environment or benchmark."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from nemo_gym.data.tasks.harbor.dataset_config import TASKSET_FILE
from nemo_gym.data.tasks.harbor.taskset import TasksetMetadata, check_taskset_source
from nemo_gym.environment.manifest import load_manifest


def create_taskset(
    folder: Path,
    source: Path,
    *,
    version: str,
    data_access: str,
    intended_use: str,
    name: str | None = None,
    source_revision: str | None = None,
) -> TasksetMetadata:
    """Copy reviewed catalog fields and require explicit version, access and intended use."""
    entry = load_manifest(source)
    if name is not None and entry.harbor_target == folder.name and name != entry.name:
        raise ValueError(f"{source} already selects this target. Keep the catalog name {entry.name!r}")
    fields = entry.model_dump(mode="json", include=TasksetMetadata.model_fields.keys() - {"version"})
    fields.update(
        name=name or entry.name,
        version=version,
        data_access=data_access,
        intended_use=intended_use,
        source_revision=source_revision,
    )
    try:
        manifest = TasksetMetadata.model_validate(fields)
    except ValidationError as error:
        raise ValueError(f"Cannot create {TASKSET_FILE} from {source}: {error}") from error
    check_taskset_source(folder, manifest)
    text = yaml.safe_dump(
        manifest.model_dump(mode="json", exclude_none=True, exclude_defaults=True), sort_keys=False, allow_unicode=True
    )
    with (folder / TASKSET_FILE).open("x", encoding="utf-8") as output:
        output.write(text)
    return manifest
