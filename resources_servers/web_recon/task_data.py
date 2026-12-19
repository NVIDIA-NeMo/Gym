# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task-data schema for web_recon rows: one target image (a web page, a painting or a diagram) under the key ``task``."""

from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class WebTask(BaseModel):
    """One target image. Only the image in the prompt is model-visible. The reference stays on the verifier host."""

    model_config = ConfigDict(extra="forbid")
    task_id: str = Field(min_length=1, max_length=256)
    source_split: Literal["train", "validation", "example"]
    domain: Literal["website", "painting", "diagram"]
    mode: Literal["html", "excalidraw"]
    width: int = Field(ge=64, le=2048)
    height: int = Field(ge=64, le=2048)
    reference_image: str
    reference_sha256: str
    tier: int | None = None
    license: str
    attribution: str
    source_url: str

    @model_validator(mode="after")
    def check_reference(self) -> "WebTask":
        path = PurePosixPath(self.reference_image)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("The reference must be a relative path below reference_root")
        return self


class TaskData(BaseModel):
    """A web_recon row: the target to rebuild. The model-visible image is in responses_create_params."""

    model_config = ConfigDict(extra="allow")
    task: WebTask = Field(json_schema_extra={"consumed_by": ["verify", "provenance"]})
    # Who wrote the instruction text of the row.
    instruction_author: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
