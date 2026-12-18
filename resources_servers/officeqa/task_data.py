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

"""Public OfficeQA Pro task rows; reference answers live in the trusted bundle."""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    """Task fields shared by catalog validation, session seeding and verification."""

    model_config = ConfigDict(extra="allow")

    task_id: str = Field(
        pattern=r"^officeqa_pro_[0-9a-f]{24}$", json_schema_extra={"consumed_by": ["seed_session", "verify"]}
    )
    workspace_id: str = Field(
        pattern=r"^workspace_[0-9a-f]{24}$", json_schema_extra={"consumed_by": ["seed_session", "verify"]}
    )
    prompt_version: str = Field(min_length=1, json_schema_extra={"consumed_by": ["seed_session", "verify"]})
    uid: str = Field(min_length=1, json_schema_extra={"consumed_by": ["provenance"]})
    question: str = Field(min_length=1, json_schema_extra={"consumed_by": ["provenance"]})
    source_revision: str = Field(pattern=r"^[0-9a-f]{40}$", json_schema_extra={"consumed_by": ["provenance"]})
