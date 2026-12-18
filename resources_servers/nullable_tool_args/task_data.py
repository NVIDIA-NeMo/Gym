# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Task-data schema for the nullable_tool_args server."""

from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field


_VM = {"legacy_location": "verifier_metadata"}


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    null_args: List[str] = Field(
        description="Tool arguments that must be JSON null in the first function call.",
        json_schema_extra={"consumed_by": ["verify"], **_VM},
    )
    position: Literal["first", "mid"] = Field(
        description="'first' if the conversation has no earlier tool calls, 'mid' if it has one.",
        json_schema_extra={"consumed_by": ["metrics"], **_VM},
    )
