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
"""Task schema for the CUA-Gym resources server's dataset rows."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CuaGymTaskInfo(BaseModel):
    """The `cuagym` extra field carried inside a task row.

    ``initial_setup`` and ``eval_reward_code`` are self-contained Python
    programs produced by the dataset converter: sid appears only as the
    ``__CUA_GYM_SID__`` placeholder and hub endpoints as
    ``__CUA_GYM_<APP>_URL__`` placeholders, both filled by the server at
    episode time. ``bundle_id`` is provenance only.

    ``external_base_url`` lets a row name the deployment of an app that is not
    part of the hub (e.g. ``webarena_map_mock``). It is only a fallback: an
    ``endpoints`` entry in ``$CUA_GYM_ENDPOINTS_YAML`` always wins, so a moved
    deployment is a config change and never a data reconversion.
    """

    model_config = ConfigDict(extra="forbid")

    bundle_id: str
    app_dir: str
    eval_reward_code: str
    initial_setup: str | None = None
    external_base_url: str | None = None


class CuaGymTask(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str
    sites: list[str]
    start_urls: list[str]
    intent: str
    eval: dict[str, Any]
    cuagym: CuaGymTaskInfo


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_payload: CuaGymTask | None = None
    task: CuaGymTask | None = Field(default=None, json_schema_extra={"legacy_location": "verifier_metadata"})

    @model_validator(mode="after")
    def require_a_task(self) -> "TaskData":
        if self.task_payload is None and self.task is None:
            raise ValueError("a row needs task_payload or verifier_metadata.task")
        return self
