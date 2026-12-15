# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row schema of the deck_recon resources server."""

from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DeckTask(BaseModel):
    """One deck. Only the slide images in the prompt are model-visible. Reference slides stay on the verifier host."""

    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(min_length=1, max_length=256)
    source_split: Literal["train", "validation", "example"]
    slides: int = Field(ge=1, le=40)
    width_in: float = Field(gt=0, le=60)
    height_in: float = Field(gt=0, le=60)
    reference_slides: list[str]
    reference_sha256: list[str]
    license: str
    attribution: str
    source_url: str

    @model_validator(mode="after")
    def check_references(self) -> "DeckTask":
        if not (self.slides == len(self.reference_slides) == len(self.reference_sha256)):
            raise ValueError("slides, reference_slides and reference_sha256 must agree")
        for p in self.reference_slides:
            path = PurePosixPath(p)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Reference slides must be relative paths below reference_root")
        return self


class TaskData(BaseModel):
    """A dataset row: the deck task the verifier reads, plus who wrote the row's text."""

    model_config = ConfigDict(extra="allow")
    task: DeckTask = Field(json_schema_extra={"consumed_by": ["verify", "provenance"]})
    instruction_author: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    tool_description_author: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
