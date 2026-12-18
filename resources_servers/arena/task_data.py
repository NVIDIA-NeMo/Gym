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
"""Task-data schema for Arena text and vision prompt rows."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    # Shared by lmarena_v2 and lmarena_v3.
    question_id: str
    question: str = Field(json_schema_extra={"consumed_by": ["verify"]})
    baseline_answer: str = Field(json_schema_extra={"consumed_by": ["verify"]})
    baseline_model: str | None = None
    category: str = Field(json_schema_extra={"consumed_by": ["verify", "metrics"]})
    metadata: dict[str, Any] | None = Field(default=None, json_schema_extra={"consumed_by": ["prompt"]})
    prompt_slices: dict[str, list[str]] = Field(default_factory=dict, json_schema_extra={"consumed_by": ["metrics"]})
    self_comparison: bool = Field(default=False, json_schema_extra={"consumed_by": ["verify", "metrics"]})

    # lmarena_v3 reference-length scoring and human-battle provenance.
    style_reference_token_count: int | None = Field(default=None, json_schema_extra={"consumed_by": ["metrics"]})
    is_lmarena_v2_prompt: bool = Field(default=False, json_schema_extra={"consumed_by": ["metrics"]})
    other_answer: str | None = None
    other_model: str | None = None
    winner: str | None = None
