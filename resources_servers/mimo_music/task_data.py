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
"""Optional task provenance; music rewards depend only on the generated answer."""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    """Describe task-owned fields without requiring a reference composition."""

    model_config = ConfigDict(extra="allow")

    task_id: str | None = Field(
        default=None,
        description="Optional task identifier, retained for provenance and not scored.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    source: str | None = Field(
        default=None,
        description="Optional dataset/source label, retained for provenance and not scored.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
