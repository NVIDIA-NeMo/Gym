# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task fields shared by preparation, collation, and the math correctness judge."""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    question: str = Field(json_schema_extra={"consumed_by": ["prompt", "verify"]})
    expected_answer: str = Field(json_schema_extra={"consumed_by": ["verify"]})
