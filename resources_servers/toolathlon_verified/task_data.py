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
"""What ``benchmarks/toolathlon_verified/prepare.py`` records for a Toolathlon task; the task itself stays upstream."""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = Field(
        description="The task's folder name in the checkout's task collection.",
        json_schema_extra={"legacy_location": "verifier_metadata", "consumed_by": ["verify", "provenance"]},
    )
    tools: list[str] = Field(
        description="The tool names the row offers the model; a call to any other is refused.",
        json_schema_extra={"legacy_location": "verifier_metadata", "consumed_by": ["verify"]},
    )
    account_lock: str | None = Field(
        default=None,
        description="Rollouts with the same value never run at once on one account set.",
        json_schema_extra={"legacy_location": "verifier_metadata", "consumed_by": ["verify"]},
    )
    mcp_servers: list[str] = Field(
        default_factory=list,
        description="The MCP servers the task's tools come from.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    local_tools: list[str] = Field(
        default_factory=list,
        description="The task's local tools, without the upstream scaffold's context tools.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    local_services: list[str] = Field(
        default_factory=list,
        description="The services the task needs deployed beside its container.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    checkout_commit: str | None = Field(
        default=None,
        description="The Toolathlon commit the row was prepared from.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
