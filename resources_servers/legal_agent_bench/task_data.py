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
"""Task-data schema for the legal_agent_bench server (pointer rows).

The row alone is NOT the task: it only points at a Harbor task. The actual instruction lives in
the Harbor task assets (instruction.md carrying a '<!-- lab_task_id:... -->' marker) prepared by
this server under ``config.harbor_tasks_cache_dir``/``config.harbor_tasks_dir``, and
``responses_create_params.input`` is an empty list. The server's own verify() is a stub (bare
``BaseVerifyRequest``, always reward=0.0) — Harbor executes the task-local verifier and the agent
bridge returns its reward. ``instance_id`` is required by the shared harbor agent's wire model
(``HarborRunRequest`` at responses_api_agents/harbor_agent/app.py, ``instance_id: str``), which
parses it as '<dataset_alias>::<task_name>' to select the Harbor task.
"""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    instance_id: str = Field(
        description=(
            "Harbor task pointer in the form 'legal_agent_bench::<task_name>'. Required by the harbor "
            "agent's HarborRunRequest (not by this server's stub verify wire); selects the out-of-row "
            "Harbor task whose assets supply both the instruction and the task-local verifier."
        ),
        json_schema_extra={"consumed_by": ["prompt", "verify"]},
    )
