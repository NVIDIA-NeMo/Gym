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
"""Frozen task identifiers and private-release bindings; no criteria or answers are model input."""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = Field(
        description="Frozen task identifier selecting the input and private criteria.",
        json_schema_extra={"consumed_by": ["verify", "provenance"]},
    )
    item_id: str = Field(
        description="Verifier binding to the same frozen task identifier.",
        json_schema_extra={"consumed_by": ["verify", "provenance"], "legacy_location": "verifier_metadata"},
    )
    dataset_sha256: str = Field(
        pattern="^[a-f0-9]{64}$",
        description="SHA-256 of the frozen private release manifest.",
        json_schema_extra={"consumed_by": ["verify", "provenance"], "legacy_location": "verifier_metadata"},
    )
    input_sha256: str = Field(
        pattern="^[a-f0-9]{64}$",
        description="SHA-256 of the exact model-visible request.",
        json_schema_extra={"consumed_by": ["verify", "provenance"], "legacy_location": "verifier_metadata"},
    )
