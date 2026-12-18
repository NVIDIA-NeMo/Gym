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
"""Task-data schema for the self-contained osworld_agent (no resources server).

Committed rows (benchmarks/osworld) nest everything inside ``verifier_metadata``, but the agent
accepts both placements (``metadata.get("osworld_task") or body.model_extra.get(...)`` in
app.py), so no field carries a ``legacy_location`` marker. ``osworld_task`` is the full OSWorld
task spec handed to the runner; ``task_id``/``domain`` label logs and provenance and fall back to
values inside the spec when absent.
"""

from typing import Any, Dict

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = Field(
        description="OSWorld task UUID; log/provenance label (falls back to osworld_task.id).",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    domain: str = Field(
        description="OSWorld task domain (e.g. 'chrome'); log/provenance label.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    osworld_task: Dict[str, Any] = Field(
        description=(
            "Full OSWorld task spec (id, snapshot, instruction, config, evaluator, ...) passed "
            "verbatim to the OSWorld runner."
        ),
        json_schema_extra={"consumed_by": ["run"]},
    )
