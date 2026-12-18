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
"""Task-data schema for the nl2repobench server.

Pointer rows: the row names a task and pins its sandbox image, and everything else (spec text,
test commands, expected test-case count) lives OUT of the row in an on-disk task store resolved
from ``config.tasks_dir`` (one flat directory per task, typed by task_schema.py's ``Task``), keyed
by ``task_id``. Required-ness mirrors ``NL2RepoBenchInstanceRequest`` (app.py, ``extra="allow"``):
``image`` required, ``task_id`` wire-Optional even though ``_resolve_task`` errors when it is
absent from both the top level and ``verifier_metadata``. Committed rows duplicate ``task_id`` in
both places with equal values; the flat schema keeps the single top-level field (``verify()``
errors when the two copies conflict). ``sandbox_handle`` (NL2RepoBenchVerifyRequest) is injected by
seed_session at verify time and is not a task field.
"""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    image: str = Field(
        description=(
            "Sandbox image reference; wire-required. verify()/seed_session validate it against the pinned "
            "image recorded in the on-disk task store for this task_id (app.py's _resolve_task) and reject "
            "mismatches."
        ),
        json_schema_extra={"consumed_by": ["verify"]},
    )
    task_id: Optional[str] = Field(
        default=None,
        description=(
            "Key into the on-disk NL2RepoBench task store (e.g. 'aiofiles'). Wire-Optional because today's "
            "rows also duplicate it inside verifier_metadata (_resolve_task accepts either placement and "
            "errors on conflict or on both missing)."
        ),
        json_schema_extra={"consumed_by": ["verify"]},
    )
    split: Optional[str] = Field(
        default=None,
        description="Source split (e.g. 'test'); pass-through provenance via extra='allow', never read.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    subset: Optional[str] = Field(
        default=None,
        description="Source subset (e.g. 'nl2repobench-v1'); pass-through provenance via extra='allow', never read.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    test_commands: Optional[list[str]] = Field(
        default=None,
        description=(
            "The task's test commands, copied from the task store by prepare.py as provenance; verify() reads the "
            "task store, never this field."
        ),
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    test_case_count: Optional[int] = Field(
        default=None,
        description=(
            "The task's expected passing-test count, copied from the task store by prepare.py as provenance; "
            "verify() reads the task store, never this field."
        ),
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    test_files: Optional[list[str]] = Field(
        default=None,
        description=(
            "Paths of the task's held-out test files, copied from the task store by prepare.py as provenance; "
            "verify() reads the task store, never this field."
        ),
        json_schema_extra={"consumed_by": ["provenance"]},
    )
