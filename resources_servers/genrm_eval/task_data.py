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
"""Dataset fields consumed by configurable GenRM preference scorers."""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = Field(json_schema_extra={"consumed_by": ["provenance"]})
    ground_truth_label: float | None = Field(
        default=None, json_schema_extra={"consumed_by": ["verify", "metrics"], "legacy_location": "verifier_metadata"}
    )
    data_type: str | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    pair_id: str | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    source: str | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    category: str | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    subcategory: str | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    task: str | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    response_modality: str | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    label: str | None = Field(
        default=None, json_schema_extra={"consumed_by": ["verify", "metrics"], "legacy_location": "verifier_metadata"}
    )
    correct: str | None = Field(
        default=None, json_schema_extra={"consumed_by": ["verify", "metrics"], "legacy_location": "verifier_metadata"}
    )
    domain: str | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    response_1_style_value: int | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    response_2_style_value: int | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    example_id: str | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    subset: str | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    comparisons: int | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    correct_pairs: int | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
    flipped: bool | None = Field(
        default=None, json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"}
    )
