# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select input rows by the task id each row carries."""

import hashlib
import json
from collections.abc import Mapping, Sequence

from pydantic import JsonValue

from nemo_gym.config.config_types import ConfigError
from nemo_gym.core.episode_types import TaskId, is_materialized_task_row
from nemo_gym.data.task_materialization import TASK_ID_FIELDS
from nemo_gym.utils.task_ids import task_ids_digest  # noqa: F401  (re-exported: the selection's digest)


def row_task_id(row: Mapping[str, JsonValue]) -> str | None:
    """The id a row carries itself: a materialized row's TaskId, else its first of ``TASK_ID_FIELDS``."""
    if is_materialized_task_row(row):
        return TaskId.model_validate(row["task_id"]).task_id
    return next((str(row[key]) for key in TASK_ID_FIELDS if row.get(key) is not None), None)


def select_tasks(rows: Sequence[Mapping[str, JsonValue]], task_ids: Sequence[str]) -> list[int]:
    """Indices of the rows to run: the first row of each selected task, in input order.

    Each task is returned once even when the input repeats its row, so the caller's repeat count alone
    decides the number of samples. Rows are selected only by an id stored in the row, never by position.
    Every row must carry an id; only the selected tasks' rows must agree with each other, so a caller that
    selects one task per call does not re-check the whole input each time.

    For example, a collated input that already repeats each task four times (``a, a, a, a, b, b, b, b``)
    with ``task_ids=["a"]`` gives one index, ``[0]``. Run with ``num_repeats=2``, that is two rollouts
    of ``a``, not eight.
    """
    _require_task_id_in_every_row(rows)
    first_row_of_task = _first_row_of_each_task(rows)
    _require_task_ids_in_input(task_ids, first_row_of_task)
    _require_repeated_rows_to_be_identical(rows, first_row_of_task, set(task_ids))
    return sorted(first_row_of_task[task_id] for task_id in set(task_ids))


def select_task_rows(rows: Sequence[Mapping[str, JsonValue]], task_ids: Sequence[str]) -> list[int]:
    """Indices of every row of the selected tasks, in input order, chosen like ``select_tasks``.

    Unlike ``select_tasks``, each selected task keeps every copy the input holds: a prepared benchmark writes its own
    repeat count as copies of each row, and a run of part of the benchmark keeps that count. Rows are selected only
    by an id stored in the row, never by position, and an id the input does not hold is an error.
    """
    _require_task_id_in_every_row(rows)
    _require_task_ids_in_input(task_ids, _first_row_of_each_task(rows))
    selected = set(task_ids)
    _require_repeated_rows_to_be_identical(rows, _first_row_of_each_task(rows), selected)
    return [index for index, row in enumerate(rows) if row_task_id(row) in selected]


def sample_tasks(rows: Sequence[Mapping[str, JsonValue]], *, count: int, seed: int) -> list[str]:
    """The ids of ``count`` of the input's tasks, in input order, chosen by a seeded hash of each id.

    Tasks are ranked by ``sha256(json([seed, task_id]))`` and the first ``count`` kept, so the sample depends only on
    the seed and the ids, not on row order, and a larger count with the same seed contains the smaller sample.
    """
    task_ids = _task_ids_in_input_order(rows)
    if not 1 <= count <= len(task_ids):
        raise ConfigError(f"Cannot sample {count} tasks from {len(task_ids)}")
    kept = set(sorted(task_ids, key=lambda task_id: _sample_rank(seed, task_id))[:count])
    return [task_id for task_id in task_ids if task_id in kept]


def shard_tasks(rows: Sequence[Mapping[str, JsonValue]], *, index: int, count: int) -> list[str]:
    """The ids of shard ``index`` (1-based) of ``count``: the input's tasks, in input order, cut into ``count``
    contiguous parts whose sizes differ by at most one. The shards of one input are disjoint and cover every task."""
    task_ids = _task_ids_in_input_order(rows)
    if not 1 <= index <= count:
        raise ConfigError(f"A shard index runs from 1 to the shard count; got {index}/{count}")
    if count > len(task_ids):
        raise ConfigError(f"Cannot split {len(task_ids)} tasks into {count} shards")
    return [task_id for position, task_id in enumerate(task_ids) if position * count // len(task_ids) == index - 1]


def parse_task_shard(text: str) -> tuple[int, int]:
    """A shard written ``INDEX/COUNT`` (``2/8``), with INDEX from 1 to COUNT, as (index, count)."""
    index, sep, count = str(text).partition("/")
    try:
        parts = (int(index), int(count)) if sep else None
    except ValueError:
        parts = None
    if parts is None or not 1 <= parts[0] <= parts[1]:
        raise ConfigError(f"A shard is INDEX/COUNT with INDEX from 1 to COUNT, e.g. 2/8; got {text!r}")
    return parts


def selected_task_ids(
    rows: Sequence[Mapping[str, JsonValue]],
    task_ids: Sequence[str] | None = None,
    *,
    sample: tuple[int, int] | None = None,
    shard: tuple[int, int] | None = None,
) -> list[str] | None:
    """The ids of the tasks a run of ``rows`` selects, in input order: ``task_ids``, then a seeded ``sample``
    (count, seed) of them, then one ``shard`` (index, count). None when nothing is selected: every task runs."""
    if task_ids is None and sample is None and shard is None:
        return None
    if task_ids is not None:
        rows = [rows[index] for index in select_task_rows(rows, task_ids)]
    kept = _task_ids_in_input_order(rows)
    if sample is not None:
        kept = sample_tasks(rows, count=sample[0], seed=sample[1])
    if shard is not None:
        kept_set = set(kept)
        kept = shard_tasks([row for row in rows if row_task_id(row) in kept_set], index=shard[0], count=shard[1])
    return kept


def _task_ids_in_input_order(rows: Sequence[Mapping[str, JsonValue]]) -> list[str]:
    _require_task_id_in_every_row(rows)
    return list(_first_row_of_each_task(rows))


def _sample_rank(seed: int, task_id: str) -> str:
    return hashlib.sha256(json.dumps([seed, task_id], separators=(",", ":")).encode()).hexdigest()


def _require_task_id_in_every_row(rows: Sequence[Mapping[str, JsonValue]]) -> None:
    rows_without_id = [index for index, row in enumerate(rows) if row_task_id(row) is None]
    if rows_without_id:
        raise ConfigError(
            f"{len(rows_without_id)} of {len(rows)} input rows have no task id (none of {list(TASK_ID_FIELDS)}), "
            f"e.g. rows {rows_without_id[:5]}; tasks can only be selected by an id stored in the row."
        )


def _first_row_of_each_task(rows: Sequence[Mapping[str, JsonValue]]) -> dict[str, int]:
    first_row_of_task: dict[str, int] = {}
    for index, row in enumerate(rows):
        first_row_of_task.setdefault(row_task_id(row), index)
    return first_row_of_task


def _require_repeated_rows_to_be_identical(
    rows: Sequence[Mapping[str, JsonValue]], first_row_of_task: Mapping[str, int], task_ids: set[str]
) -> None:
    first_row_content = {
        task_id: _content_without_bookkeeping(rows[first_row_of_task[task_id]]) for task_id in task_ids
    }
    rows_of_selected_tasks = [(row_task_id(row), row) for row in rows if row_task_id(row) in task_ids]
    tasks_with_differing_rows = {
        task_id
        for task_id, row in rows_of_selected_tasks
        if _content_without_bookkeeping(row) != first_row_content[task_id]
    }
    if tasks_with_differing_rows:
        raise ConfigError(f"Different rows share a task id: {sorted(tasks_with_differing_rows)[:10]}")


def _require_task_ids_in_input(task_ids: Sequence[str], first_row_of_task: Mapping[str, int]) -> None:
    unknown = sorted(set(task_ids) - first_row_of_task.keys())
    if unknown:
        raise ConfigError(f"No input rows for task ids {unknown[:10]}")


def _content_without_bookkeeping(row: Mapping[str, JsonValue]) -> str:
    """The row as canonical JSON without Gym's per-rollout bookkeeping (``_ng_*``), which differs between repeats."""
    return json.dumps(
        {k: v for k, v in row.items() if not k.startswith("_ng_")}, sort_keys=True, separators=(",", ":")
    )
