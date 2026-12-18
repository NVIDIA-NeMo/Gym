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
"""Task-data schema for the example_tool_call_multireward server.

Ground truth is a single top-level ``expected_call`` dict ({name, arguments}) compared against
the rollout's function calls. Typed ``dict`` with an empty default to mirror the wire
(``ToolCallMultiRewardVerifyRequest.expected_call: Dict[str, Any] = {}``); tightening it to a
required, structured model is a server-owned follow-up, not a schema-layer decision.
"""

from typing import Any, Dict

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    expected_call: Dict[str, Any] = Field(
        default_factory=dict,
        description="The one tool call the model is expected to make: {name: str, arguments: dict}.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
