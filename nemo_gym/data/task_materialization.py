# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wrap flat dataset rows with environment-neutral task identity."""

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache

from pydantic import JsonValue

from nemo_gym.config.global_config import (
    AGENT_REF_KEY_NAME,
    SKILLS_REF_KEY_NAME,
    TASK_ID_STAMP_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    TASK_SOURCE_KEY_NAME,
)
from nemo_gym.core.episode_types import TaskId, is_materialized_task_row
from nemo_gym.data.taskset_renames import RENAMED_TASKSETS


logger = logging.getLogger(__name__)

# Row fields that hold a task's own id, in precedence order.
TASK_ID_FIELDS = ("task_id", "problem_id", "instance_id")
# Top-level row fields that route a row or count its rollouts, not part of the task.
ROUTING_FIELDS = (AGENT_REF_KEY_NAME, TASK_SOURCE_KEY_NAME, SKILLS_REF_KEY_NAME, "_rowidx")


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


def canonical_json(value: JsonValue) -> bytes:
    """A JSON value as bytes that depend only on its content: sorted keys, no whitespace, UTF-8."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _digest(value: JsonValue) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _task_input(row: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """A flat row's task fields: everything but routing and Gym's ``_ng_*`` bookkeeping."""
    return {key: value for key, value in row.items() if key not in ROUTING_FIELDS and not key.startswith("_ng_")}


def task_digest(row: Mapping[str, JsonValue]) -> str:
    """The SHA-256, in hex, of a flat row's task fields as canonical JSON (sorted keys, no whitespace, UTF-8).

    Every task field counts, the answer key and other verifier fields included, so the digest changes whenever the
    task does; routing fields and Gym's ``_ng_*`` bookkeeping do not. It checks a task's version and does not name
    the task. Collation takes it before a prompt template fills in the prompt, so one task keeps its digest under
    another template.
    """
    return _digest(_task_input(row))


def _is_position(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def carried_task_id(row: Mapping[str, JsonValue]) -> str | None:
    """The task ID a flat row carries, or None when it carries none.

    In order: the ``_ng_task_id`` collation recorded on it, its first of ``TASK_ID_FIELDS``, its ``_ng_task_index``.

    Raises:
        ValueError: The row would be named by an ``_ng_task_index`` that is not a non-negative integer, null included.
            Such a row is malformed, not a row without an ID: rollout collection keeps the index as it is.
    """
    recorded = row.get(TASK_ID_STAMP_KEY_NAME)
    if isinstance(recorded, Mapping) and isinstance(recorded.get("task_id"), str) and recorded["task_id"]:
        return recorded["task_id"]
    task_id = next((str(row[key]) for key in TASK_ID_FIELDS if row.get(key) is not None), None)
    if task_id is not None:
        return task_id
    if TASK_INDEX_KEY_NAME not in row:
        return None
    index = row[TASK_INDEX_KEY_NAME]
    if not _is_position(index):
        raise ValueError(f"{TASK_INDEX_KEY_NAME} must be a non-negative integer, not {index!r}")
    return str(index)


def flat_row_task_id(row: Mapping[str, JsonValue], *, task_index: int | None = None) -> str:
    """The task ID of a flat row: the one it carries (``carried_task_id``), else ``task_index``.

    Collation passes the row's position in its own source file, counted before repeats, and records the result on a
    taskset's row as ``_ng_task_id``. Rollout collection, the trajectory, agents and recovery call this without a
    position, so they read the recorded ID instead of deriving another.

    Raises:
        ValueError: The row carries an invalid ``_ng_task_index`` (``carried_task_id``), or no task ID and
            ``task_index`` is not a non-negative integer.
    """
    task_id = carried_task_id(row)
    if task_id is not None:
        return task_id
    if not _is_position(task_index):
        raise ValueError("A flat row without a task ID requires a non-negative task_index")
    return str(task_index)


def materialize_task(
    row: Mapping[str, JsonValue], *, taskset: str, task_index: int | None = None
) -> dict[str, JsonValue]:
    """Preserve legacy task identity and task fields without embedding runtime routing.

    The task ID is ``flat_row_task_id``. Collation passes the row's position in its own source file, counted before
    repeats, so a row without an ID of its own keeps its ID when other datasets are added, removed or reordered;
    reordering its own file changes it. Prepared source files are never modified by this conversion.
    """
    if "task_input" in row or isinstance(row.get("task_id"), Mapping):
        raise ValueError("Expected a flat dataset row, not an already materialized task")
    task_id = flat_row_task_id(row, task_index=task_index)
    return {
        "task_id": TaskId(taskset=taskset, task_id=task_id).model_dump(mode="json"),
        "task_input": _task_input(row),
    }


@dataclass
class TaskIdCheck:
    """Checks that each task ID of a taskset names one task.

    Copies of one row, such as a prepared benchmark's repeats, share their ID. Two different rows that share one (the
    same row number in two files of one taskset without IDs of their own, say) are reported, as is a row without an
    ID, and copies of one row that their line numbers give different IDs (``add_numbered``). Rows are compared by
    their task fields, without routing and ``_ng_*`` bookkeeping; a materialized row by its task input. Collation
    reports what the check finds as a warning and never refuses the datasets.
    """

    # (taskset, task ID) -> digest of the task's fields and the (source, line) of its first row.
    _first_rows: dict[tuple[str, str], tuple[str, tuple[str, int]]] = field(default_factory=dict)
    # (taskset, digest of the task's fields) -> (source, line, task ID) of its first row numbered by its line.
    _first_numbered: dict[tuple[str, str], tuple[str, int, str]] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    split_copies: list[str] = field(default_factory=list)

    def add(
        self, row: Mapping[str, JsonValue], *, taskset: str, source: str, line: int, digest: str | None = None
    ) -> None:
        """Record one row of ``taskset``, read from line ``line`` (1-based) of ``source``.

        ``digest`` is the row's ``task_digest`` when the caller took it from the task fields the row has now, so they
        are not hashed again. Without it, the row's task fields are hashed here.
        """
        if is_materialized_task_row(row):
            task_id, task = row["task_id"].get("task_id"), row["task_input"]
        else:
            task_id, task = carried_task_id(row), _task_input(row)
        if not isinstance(task_id, str) or not task_id:
            self.missing.append(f"taskset {taskset!r}: {source} line {line} has no task ID")
            return
        if digest is None:
            digest = _digest(task)
        first_digest, (first_source, first_line) = self._first_rows.setdefault(
            (taskset, task_id), (digest, (source, line))
        )
        if first_digest != digest:
            self.conflicts.append(
                f"taskset {taskset!r}: task ID {task_id!r} names different rows, "
                f"{first_source} line {first_line} and {source} line {line}"
            )

    def add_numbered(
        self, row: Mapping[str, JsonValue], *, taskset: str, source: str, line: int, task_id: str
    ) -> None:
        """Record a flat row of ``taskset`` that has no ID of its own and is numbered ``task_id`` by its line.

        Each file numbers its rows alone, so copies of one row in two files can get different numbers and count as
        two tasks. Copies are compared by their task fields, as ``add`` compares rows.
        """
        digest = _digest(_task_input(row))
        first_source, first_line, first_id = self._first_numbered.setdefault(
            (taskset, digest), (source, line, task_id)
        )
        if first_id != task_id:
            self.split_copies.append(
                f"taskset {taskset!r}: {first_source} line {first_line} is task ID {first_id!r} and its copy at "
                f"{source} line {line} is task ID {task_id!r}"
            )

    def report(self, *, limit: int = 10) -> str | None:
        """What the check found, at most ``limit`` cases of each kind, or None when every task ID names one task."""
        if not self.conflicts and not self.missing and not self.split_copies:
            return None
        lines = []
        if self.conflicts:
            lines.append(
                f"{len(self.conflicts)} task ID(s) name more than one task, so their results share an ID and a "
                "reader that joins runs on it mixes these tasks. A row without an ID of its own is numbered by its "
                "line in its own file, so files of one taskset share numbers: give the rows a task_id, or drop the "
                "duplicate."
            )
            lines.extend(f"  {conflict}" for conflict in self.conflicts[:limit])
        if self.split_copies:
            lines.append(
                "Some copies of a row received different task IDs and will count as separate tasks "
                f"({len(self.split_copies)} affected). For multiple rollouts per task, prepare one row with an "
                "explicit task_id and set num_repeats on its dataset. A shared ID alone does not group different "
                "collated lines."
            )
            lines.extend(f"  {copy}" for copy in self.split_copies[:limit])
        if self.missing:
            lines.append(f"{len(self.missing)} row(s) have no task ID.")
            lines.extend(f"  {missing}" for missing in self.missing[:limit])
        return "\n".join(lines)
