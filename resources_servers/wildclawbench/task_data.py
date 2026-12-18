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
"""Prepared native task metadata, read from verifier_metadata when the Resources session is seeded.

Keep this module dependency-light so collation can validate source-bound rows without native assets,
Docker/Enroot, or importing either server. Private episode folders are chosen by the Resources
Server from its session identity, not supplied in the dataset.
"""

from pydantic import BaseModel, ConfigDict, Field


_LEGACY = {"legacy_location": "verifier_metadata"}


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = Field(min_length=1, json_schema_extra=_LEGACY)
    task_path: str = Field(min_length=1, json_schema_extra=_LEGACY)
    source_revision: str = Field(pattern=r"^[a-f0-9]{40}$", json_schema_extra=_LEGACY)
    task_sha256: str = Field(pattern=r"^[a-f0-9]{64}$", json_schema_extra=_LEGACY)
    workspace_sha256: str = Field(pattern=r"^[a-f0-9]{64}$", json_schema_extra=_LEGACY)
    workspace: str = Field(min_length=1, json_schema_extra=_LEGACY)
    category: str = Field(min_length=1, json_schema_extra=_LEGACY)
    modality: str = Field(min_length=1, json_schema_extra=_LEGACY)
    timeout_seconds: int = Field(gt=0, json_schema_extra=_LEGACY)
