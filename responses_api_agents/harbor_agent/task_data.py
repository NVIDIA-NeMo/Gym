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
"""Task-data schema for the self-contained harbor_agent (no resources server).

``HarborAgentRunRequest`` (app.py) wire-requires ``instance_id``; run() splits it on ``::`` to
pick the Harbor dataset alias and task, launches the Harbor trial, and names the output artifact
after it. Benchmarks that bridge through Harbor (legal_agent_bench, terminal_bench_2_1 input
sets) commit rows of exactly this shape.
"""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    instance_id: str = Field(
        description=(
            "Harbor task coordinate in the form '<dataset_alias>::<task_name>'; the alias must "
            "match a dataset configured on the agent, and the task name selects the trial."
        ),
        json_schema_extra={"consumed_by": ["run"]},
    )
