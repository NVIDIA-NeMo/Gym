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
"""Task fields shared by dataset validation and the runtime verifier."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")
    target_images: list[str] | None = Field(
        default=None, description="Target images for a coding-harness workspace seed"
    )
    reference_operations: list[str] = Field(
        default_factory=list, json_schema_extra={"legacy_location": "verifier_metadata"}
    )
    task_id: str = Field(json_schema_extra={"legacy_location": "verifier_metadata"})
    reference_step: str = Field(json_schema_extra={"legacy_location": "verifier_metadata"})
    view_mode: Literal["axis", "diagonal"] = Field(
        default="axis", json_schema_extra={"legacy_location": "verifier_metadata"}
    )
    foreground_color: Literal["blue", "green", "teal", "steel_blue", "violet", "amber"] | None = Field(
        default=None, json_schema_extra={"legacy_location": "verifier_metadata"}
    )
    input_augmentation_seed: int | None = Field(
        default=None, json_schema_extra={"legacy_location": "verifier_metadata"}
    )
    engineering_annotations: bool = Field(default=True, json_schema_extra={"legacy_location": "verifier_metadata"})
    difficulty: int | None = Field(default=None, ge=0, json_schema_extra={"legacy_location": "verifier_metadata"})
    construction_metrics: dict[str, int] | None = Field(
        default=None, json_schema_extra={"legacy_location": "verifier_metadata"}
    )
