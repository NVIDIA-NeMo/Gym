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
"""Task-data schema for the terminal_bench_2_1 server.

Rows carry the three sandbox coordinates top-level (no verifier_metadata):
``TerminalBench21VerifyRequest`` (app.py:46) requires ``task_name``, ``docker_image``, and
``task_folder`` as ``str``, so this schema does too. seed_session() starts the evaluation
sandbox from ``docker_image`` (tagging it with ``task_name``); verify() uploads the task's
``tests/`` (and, when config.is_verifying_golden_patch=true, ``solution/``) from
``task_folder`` into the sandbox and runs the test script there.
"""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_name: str = Field(
        description=(
            "Terminal-Bench 2.1 task id, e.g. 'terminal-bench/path-tracing'; also keys sandbox "
            "metadata (instance_id) and is echoed in the verify response."
        ),
        json_schema_extra={"consumed_by": ["verify"]},
    )
    docker_image: str = Field(
        description="Docker image the evaluation sandbox is started from.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    task_folder: str = Field(
        description=(
            "Repo-relative path to the task directory (under benchmarks/terminal_bench_2_1/); "
            "verify() uploads its tests/ (and solution/ in golden-patch mode) into the sandbox."
        ),
        json_schema_extra={"consumed_by": ["verify"]},
    )
