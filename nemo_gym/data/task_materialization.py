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

"""Wrap flat dataset rows with environment-neutral task identity."""

import logging
from collections.abc import Mapping
from functools import cache

from pydantic import JsonValue

from nemo_gym.config.global_config import (
    AGENT_REF_KEY_NAME,
    SKILLS_REF_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    TASK_SOURCE_KEY_NAME,
)
from nemo_gym.core.episode_types import TaskId
from nemo_gym.data.taskset_renames import RENAMED_TASKSETS


logger = logging.getLogger(__name__)

# Row fields that hold a task's own id, in precedence order.
TASK_ID_FIELDS = ("task_id", "problem_id", "instance_id")


def require_row_in_taskset(row: Mapping[str, JsonValue], taskset: str, *, source: str) -> dict[str, JsonValue]:
    """The ``task_id`` of an already materialized row, which must name the taskset its dataset declares.

    A row prepared under a taskset that was since renamed is accepted when the dataset's taskset is one of the old
    name's new names (``RENAMED_TASKSETS``): its ``task_id`` names the dataset's taskset, and a warning names
    ``source``, the old taskset and the new one. A row that names any other taskset is refused.
    """
    task_id = dict(row["task_id"])
    named = task_id.get("taskset")
    if named == taskset:
        return task_id
    if isinstance(named, str) and taskset in RENAMED_TASKSETS.get(named, ()):
        _warn_renamed_taskset(source, named, taskset)
        return task_id | {"taskset": taskset}
    raise ValueError(f"task_id.taskset {named!r} differs from the dataset taskset {taskset!r}")


@cache
def _warn_renamed_taskset(source: str, old: str, new: str) -> None:
    # Once per file and name: a prepared file holds many rows under the same old name.
    logger.warning(
        f"{source}: its rows name taskset {old!r}, which was renamed to {new!r}; they run as {new!r}. Prepare the "
        "file again to record the new name."
    )


def materialize_task(
    row: Mapping[str, JsonValue], *, taskset: str, task_index: int | None = None
) -> dict[str, JsonValue]:
    """Preserve legacy task identity and task fields without embedding runtime routing.

    Rows without an explicit ID use the collector's ``_ng_task_index``, or a source-row
    index across all datasets of the same type in the collation, before repeats.
    Adding or reordering other datasets shifts these positional IDs; editing prompt text does not.
    Prepared source files are never modified by this conversion.
    """
    if "task_input" in row or isinstance(row.get("task_id"), Mapping):
        raise ValueError("Expected a flat dataset row, not an already materialized task")
    task_id = next(
        (str(row[key]) for key in TASK_ID_FIELDS if row.get(key) is not None),
        None,
    )
    if task_id is None:
        index = row.get(TASK_INDEX_KEY_NAME, task_index)
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError("A flat row without a task ID requires a non-negative task_index")
        task_id = str(index)
    excluded = {AGENT_REF_KEY_NAME, TASK_SOURCE_KEY_NAME, SKILLS_REF_KEY_NAME, "_rowidx"}
    return {
        "task_id": TaskId(taskset=taskset, task_id=task_id).model_dump(mode="json"),
        "task_input": {key: value for key, value in row.items() if key not in excluded and not key.startswith("_ng_")},
    }
