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

"""Task fields shared by ACI-Bench preparation, collation, and verification."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    uuid: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    task_id: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    encounter_id: str = Field(min_length=1, json_schema_extra={"consumed_by": ["verify", "provenance"]})
    test_set: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    dialogue: str = Field(min_length=1, json_schema_extra={"consumed_by": ["verify", "prompt"]})
    reference_note: str = Field(min_length=1, json_schema_extra={"consumed_by": ["verify"]})
