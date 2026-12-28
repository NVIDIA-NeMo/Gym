# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task fields shared by ACI-Bench preparation, collation, and verification."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    uuid: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    task_id: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    encounter_id: str = Field(min_length=1, json_schema_extra={"consumed_by": ["verify", "provenance"]})
    test_set: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    dialogue: str = Field(min_length=1, json_schema_extra={"consumed_by": ["verify", "prompt"]})
    reference_note: str = Field(min_length=1, json_schema_extra={"consumed_by": ["verify"]})
