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
"""Task-data schema for the mcp_atlas server.

The wire requires a ``verifier_metadata`` dict and reads these fields from it with fallbacks, so they are
optional here; ``benchmarks/mcp_atlas/prepare.py`` writes all of them. ``task_id`` is also a top-level key.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = Field(
        default="", json_schema_extra={"legacy_location": "verifier_metadata", "consumed_by": ["provenance"]}
    )
    enabled_tools: list[str] = Field(
        default_factory=list,
        description="The task's tools, as <server>_<tool>; every other tool name is refused.",
        json_schema_extra={"legacy_location": "verifier_metadata"},
    )
    servers: list[str] = Field(
        default_factory=list,
        description="The MCP servers the task's sandbox serves.",
        json_schema_extra={"legacy_location": "verifier_metadata"},
    )
    claims: list[str] = Field(
        default_factory=list,
        description="The ground-truth claims the judge checks one by one against the final answer.",
        json_schema_extra={"legacy_location": "verifier_metadata", "consumed_by": ["verify"]},
    )
    dropped_tools: list[str] = Field(
        default_factory=list,
        description="Distractor tools of servers the image does not ship; kept for the audit only.",
        json_schema_extra={"legacy_location": "verifier_metadata", "consumed_by": ["provenance"]},
    )
    backend: str = Field(
        default="scale_live",
        description="The backend the row was prepared for; a server running another backend refuses the row.",
        json_schema_extra={"legacy_location": "verifier_metadata", "consumed_by": ["provenance"]},
    )
    backend_metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Fields only that backend reads, such as a simulator's state identifier; empty for scale_live.",
        json_schema_extra={"legacy_location": "verifier_metadata", "consumed_by": ["provenance"]},
    )
