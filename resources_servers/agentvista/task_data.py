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
"""Prepared AgentVista task identities; answers and upstream assets stay external."""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = Field(
        json_schema_extra={"legacy_location": "verifier_metadata", "consumed_by": ["verify", "provenance"]}
    )
    source_sha256: str = Field(
        json_schema_extra={"legacy_location": "verifier_metadata", "consumed_by": ["verify", "provenance"]}
    )
    category_id: str = Field(json_schema_extra={"legacy_location": "verifier_metadata", "consumed_by": ["metrics"]})
    harness_version: str = Field(
        json_schema_extra={"legacy_location": "verifier_metadata", "consumed_by": ["verify", "provenance"]}
    )
