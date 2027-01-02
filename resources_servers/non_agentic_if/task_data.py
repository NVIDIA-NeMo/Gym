# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pydantic import BaseModel, Field


class TaskData(BaseModel):
    task_id: str = Field(
        description="Private release identifier binding the turn to its frozen request and grading criteria.",
        json_schema_extra={"consumed_by": ["verify", "provenance"]},
    )
