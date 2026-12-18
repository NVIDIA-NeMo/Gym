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
"""Task-data schema for the Scale-SWE resources server.

Mirrors ``app.ScaleSWEInstanceRequest``: required-ness follows the wire contract, not what
``verify()`` happens to read.
"""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    """One AweAI-Team/Scale-SWE task."""

    model_config = ConfigDict(extra="allow")

    instance_id: str = Field(json_schema_extra={"consumed_by": ["verify", "provenance"]})
    repo: str = Field(default="", json_schema_extra={"consumed_by": ["provenance"]})
    language: str = Field(default="python", json_schema_extra={"consumed_by": ["verify", "provenance"]})
    workdir: str = Field(json_schema_extra={"consumed_by": ["verify"]})
    image_url: str = Field(json_schema_extra={"consumed_by": ["verify"]})
    patch: str = Field(default="", json_schema_extra={"consumed_by": ["verify"]})
    pre_commands: str = Field(default="", json_schema_extra={"consumed_by": ["verify"]})
    problem_statement: str = Field(default="", json_schema_extra={"consumed_by": ["prompt", "provenance"]})
    f2p_patch: str = Field(default="", json_schema_extra={"consumed_by": ["verify"]})
    f2p_script: str = Field(default="", json_schema_extra={"consumed_by": ["verify"]})
    # JSON-encoded strings on the wire in this dataset; kept typed str | list[str] so a row
    # round-trips unchanged either way (see verification.as_id_list).
    FAIL_TO_PASS: str | list[str] = Field(default_factory=list, json_schema_extra={"consumed_by": ["verify"]})
    PASS_TO_PASS: str | list[str] = Field(default_factory=list, json_schema_extra={"consumed_by": ["verify"]})
