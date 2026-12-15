# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task-data schema for blender_video rows: one film shot or rendered scene per row, under the key ``task``."""

from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ShotTask(BaseModel):
    """One film shot. Only the input frames are model-visible. Reference frames stay on the verifier host."""

    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(min_length=1, max_length=256)
    source_split: Literal["train", "validation", "example"]
    frames: list[int] = Field(min_length=1, max_length=16)
    width: int = Field(ge=16, le=1024)
    height: int = Field(ge=16, le=1024)
    reference_frames: list[str]
    reference_sha256: list[str]
    license: str
    attribution: str
    source_url: str

    @model_validator(mode="after")
    def check_references(self) -> "ShotTask":
        if not (len(self.frames) == len(self.reference_frames) == len(self.reference_sha256)):
            raise ValueError("frames, reference_frames and reference_sha256 must have the same length")
        for p in self.reference_frames:
            path = PurePosixPath(p)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Reference frames must be relative paths below reference_root")
        return self


class TaskData(BaseModel):
    """A blender_video row: the shot to recreate. The model-visible input frames are in responses_create_params."""

    model_config = ConfigDict(extra="allow")
    task: ShotTask = Field(json_schema_extra={"consumed_by": ["verify", "provenance"]})
    # Who wrote the instruction text and the run_script tool description of the row.
    instruction_author: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    tool_description_author: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
