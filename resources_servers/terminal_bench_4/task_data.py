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
"""Pinned task identities consumed by the TB4 resources runner.

The agent adapter supplies rollout/session identity and capture controls at run
time. Those controls are not required in dataset rows.
"""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    """Dataset-owned fields; the runner checks identities against its manifest."""

    model_config = ConfigDict(extra="allow")

    task_id: str | None = Field(
        default=None, description="Namespaced task identity, such as terminal-bench/ks-solver-cpp."
    )
    task_name: str = Field(description="Namespaced task name, such as terminal-bench/ks-solver-cpp.")
    task_ref: str = Field(description="Pinned task package digest from the benchmark manifest.")
    dataset_ref: str = Field(description="Pinned dataset digest from the benchmark manifest.")
    domain: str | None = Field(
        default=None, description="Benchmark-defined task domain, such as life-sciences for Terminal-Bench-Science."
    )
