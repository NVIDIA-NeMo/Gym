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

"""Task-data schema for materialized NeMo UserSim rows."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


UserSimAgentRole = Literal["user", "assistant", "judge", "summary", "tool_simulation"]


class UserSimResponseCreateParams(BaseModel):
    """Dependency-light Responses API payload retained for Environment Server dispatch."""

    model_config = ConfigDict(extra="allow")


class TaskData(BaseModel):
    """Fully resolved, provenance-pinned input loaded from one prepared task row."""

    model_config = ConfigDict(extra="forbid")

    task_id: str | None = None
    resolved_row: dict[str, Any]
    role_request_params: dict[UserSimAgentRole, UserSimResponseCreateParams] = Field(default_factory=dict)
