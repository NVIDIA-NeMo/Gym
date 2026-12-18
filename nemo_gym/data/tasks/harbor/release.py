# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Taskset identity shared by catalog validation and Harbor run preparation."""

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from nemo_gym.data.tasks.harbor.dataset_config import TASKSET_FILE


TASKSET_ID_KEY = "_ng_taskset_id"
TASKSET_VERSION_KEY = "_ng_taskset_version"
_SEGMENT = r"[a-zA-Z0-9][a-zA-Z0-9._-]*"


class TasksetRelease(BaseModel):
    """The part of taskset.yaml a run needs, independent of the catalog and the run's routing name."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(pattern=rf"^{_SEGMENT}(/{_SEGMENT})*$")
    version: str = Field(pattern=rf"^{_SEGMENT}$")

    @field_validator("version")
    @classmethod
    def fixed_version(cls, value: str) -> str:
        if value.lower() == "latest":
            raise ValueError("Give the taskset a fixed release version")
        return value

    @classmethod
    def read(cls, folder: Path) -> Self:
        """Read this model's fields from taskset.yaml, refusing ambiguous declarations."""
        path = folder / TASKSET_FILE
        try:
            return cls.model_validate(_read_fields(path))
        except (ValueError, yaml.YAMLError) as error:
            raise ValueError(f"{path}: {error}") from error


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
