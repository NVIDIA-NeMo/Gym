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
"""Pool independent repeat observations without averaging run-level estimates."""

from collections import defaultdict
from math import isfinite, sqrt
from statistics import fmean, stdev
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, TypeGuard

from scipy.stats import t

from nemo_gym.config.config_types import ConfigError
from nemo_gym.config.global_config import (
    AGENT_REF_KEY_NAME,
    REWARD_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    ROLLOUT_INFOS_KEY_NAME,
    TASK_INDEX_KEY_NAME,
)
from nemo_gym.eval.comparison.loading import LoadedRun, is_token_accounting_only
from nemo_gym.eval.comparison.task_digests import TaskId, TaskRecord, task_ids_by_index
from nemo_gym.metrics.metrics_config import COMPLETION_TOKEN_METRIC_NAMES, Stat, is_primary_metric


_MAX_OMITTED_METRIC_NAMES = 5


def _finite_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _validated_rows(run: LoadedRun, label: str) -> List[Dict[str, Any]]:
    """Validate the observation structure before collecting any metric samples."""
    rows = run.repeat_level_metrics
    if not isinstance(rows, list) or not rows:
        raise ConfigError(
            f"Cannot pool '{label}' for agent '{run.agent_name}': no repeat-level observations were recorded. "
            "Single-repeat aggregates do not store quality repeat-level estimates. "
            "Collect at least two scored repeats per source and regenerate aggregate metrics; "
            "pooling requires stored repeat_level_metrics in every source."
        )
    indices = set()
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ConfigError(f"Cannot pool '{label}': repeat row {position} is not an object.")
        index = row.get(ROLLOUT_INDEX_KEY_NAME)
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ConfigError(
                f"Cannot pool '{label}': repeat row {position} requires a nonnegative integer "
                f"{ROLLOUT_INDEX_KEY_NAME}."
            )
        if index in indices:
            raise ConfigError(f"Cannot pool '{label}': duplicate local repeat index {index}.")
        indices.add(index)
        for name in ("sample_count", "missing_count"):
            if name in row and (isinstance(row[name], bool) or not isinstance(row[name], int) or row[name] < 0):
                raise ConfigError(f"Cannot pool '{label}': repeat {index} has an invalid {name}.")
    return rows


def _quality_rows(
    run: LoadedRun, rows: List[Dict[str, Any]], label: str, *, omit_unavailable: bool
) -> List[Dict[str, Any]]:
    """Keep scored metric estimates while recognizing accounting-only producer rows."""
    scored_indices = set()
    for group in run.group_level_metrics:
        infos = group.get(ROLLOUT_INFOS_KEY_NAME) if isinstance(group, dict) else None
        if not isinstance(infos, list):
            continue
        for info in infos:
            index = info.get(ROLLOUT_INDEX_KEY_NAME) if isinstance(info, dict) else None
            if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
                scored_indices.add(index)
    token_rows = [row for row in rows if is_token_accounting_only(row)]
    if any(row[ROLLOUT_INDEX_KEY_NAME] in scored_indices for row in token_rows):
        if omit_unavailable:
            return []
        raise ConfigError(
            f"Cannot pool '{label}': scored repeats have no stored quality repeat-level estimates. "
            "Single-repeat aggregates do not store those estimates. "
            "Collect at least two scored repeats per source and regenerate aggregate metrics; "
            "whole-run point estimates cannot replace missing repeat observations."
        )
    return [row for row in rows if not is_token_accounting_only(row)]


def _pooled_metric_samples(
    name: str, rows_by_source: Sequence[List[Dict[str, Any]]], source_labels: Sequence[str], *, omit_unavailable: bool
) -> Tuple[List[float], List[str]]:
    """Require complete quality samples and retain explicitly available token accounting."""
    values = []
    notes = []
    token_metric = name in COMPLETION_TOKEN_METRIC_NAMES
    for label, rows in zip(source_labels, rows_by_source, strict=True):
        missing = []
        for row in rows:
            if token_metric and name not in row:
                missing.append(row[ROLLOUT_INDEX_KEY_NAME])
                continue
            value = row.get(name)
            if not _finite_number(value):
                if omit_unavailable:
                    return [], [
                        f"Metric '{name}' is unavailable in source '{label}', repeat {row[ROLLOUT_INDEX_KEY_NAME]}."
                    ]
                raise ConfigError(
                    f"Cannot pool metric '{name}': source '{label}', repeat "
                    f"{row[ROLLOUT_INDEX_KEY_NAME]} has a missing or nonfinite numeric value. "
                    "Every constituent must provide every pooled metric for all its scored repeats; "
                    "only absent token accounting may be skipped."
                )
            values.append(float(value))
        if missing:
            notes.append(
                f"Source '{label}': metric '{name}' has no token accounting for local repeats {sorted(missing)}. "
                "Its pooled estimate uses available observations only."
            )
    return values, notes


def _pooled_task_ids(
    runs: Sequence[LoadedRun], source_labels: Sequence[str]
) -> Tuple[Optional[List[Dict[int, TaskId]]], Optional[str]]:
    """Each source's task ID by task index when every source records them, None when none does, and why the sources'
    tasks cannot be matched otherwise."""
    task_ids = []
    for run, label in zip(runs, source_labels, strict=True):
        ids, problem = task_ids_by_index(run.task_records, side=f"source '{label}'")
        if problem is not None:
            return None, f"tasks cannot be matched by task ID: {problem}."
        task_ids.append(ids)
    if not any(task_ids):
        return None, None
    if not all(task_ids):
        return None, "some pooled sources record task IDs and others do not, so their tasks cannot be matched."
    return task_ids, None


def _pooled_task_records(
    runs: Sequence[LoadedRun], task_ids: Optional[Sequence[Dict[int, TaskId]]]
) -> Tuple[Dict[int, FrozenSet[TaskRecord]], Dict[TaskId, int]]:
    """The pooled side's task records by the task index each pooled task takes, and that index for each task ID.

    Matched by task ID, a task takes the task index of the first source that records it (a free one if another task
    took it) and gathers every source's records of it. Otherwise a task index gathers every source's records there.
    """
    records: Dict[int, Set[TaskRecord]] = defaultdict(set)
    index_of: Dict[TaskId, int] = {}
    # The task indexes taken so far and the first one past them, kept across sources so each task costs O(1).
    taken: Set[int] = set()
    next_index = 0
    for position, run in enumerate(runs):
        for task_index, versions in sorted(run.task_records.items()):
            if task_ids is not None:
                task = task_ids[position][task_index]
                if task not in index_of:
                    assigned = task_index if task_index not in taken else next_index
                    index_of[task] = assigned
                    taken.add(assigned)
                    next_index = max(next_index, assigned + 1)
                task_index = index_of[task]
            records[task_index] |= versions
    return {task_index: frozenset(versions) for task_index, versions in records.items()}, index_of


def _pooled_groups(
    runs: Sequence[LoadedRun], task_ids: Optional[Sequence[Dict[int, TaskId]]], index_of: Dict[TaskId, int]
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Recompute per-task rewards from observations; never average task summaries.

    Matched by task ID (``task_ids``), a task's repeats pool under the task index ``index_of`` gives it, whatever index
    each source ran it at; otherwise they pool by task index.
    """
    by_task: Dict[int, List[Dict[str, Any]]] = {}
    task_sets = []
    for position, run in enumerate(runs):
        seen_tasks = set()
        seen_keys: Set[Any] = set()
        if not run.group_level_metrics:
            return [], "a pooled source recorded no per-task rollout summaries."
        for group in run.group_level_metrics:
            if not isinstance(group, dict):
                return [], "a pooled source contains malformed per-task summaries."
            task_index = group.get(TASK_INDEX_KEY_NAME)
            infos = group.get(ROLLOUT_INFOS_KEY_NAME)
            if (
                isinstance(task_index, bool)
                or not isinstance(task_index, int)
                or task_index < 0
                or task_index in seen_tasks
                or not isinstance(infos, list)
                or not infos
            ):
                return [], "pooling task flips requires unique task indices and stored rollout_infos in every source."
            seen_tasks.add(task_index)
            pooled_index = task_index
            if task_ids is not None:
                if task_index not in task_ids[position]:
                    return [], (
                        f"a pooled source records no task ID for task index {task_index}, so its tasks cannot be "
                        "matched by task ID."
                    )
                seen_keys.add(task_ids[position][task_index])
                pooled_index = index_of[task_ids[position][task_index]]
            else:
                seen_keys.add(task_index)
            seen_repeats = set()
            for info in infos:
                if not isinstance(info, dict) or not _finite_number(info.get(REWARD_KEY_NAME)):
                    return [], "pooling task flips requires finite reward observations in every source."
                repeat_index = info.get(ROLLOUT_INDEX_KEY_NAME)
                if (
                    isinstance(repeat_index, bool)
                    or not isinstance(repeat_index, int)
                    or repeat_index < 0
                    or repeat_index in seen_repeats
                    or info.get(TASK_INDEX_KEY_NAME, task_index) != task_index
                ):
                    return [], "pooling task flips requires distinct local repeats with consistent task indices."
                seen_repeats.add(repeat_index)
                collected = by_task.setdefault(pooled_index, [])
                pooled = {**info, ROLLOUT_INDEX_KEY_NAME: len(collected)}
                if TASK_INDEX_KEY_NAME in info:
                    pooled[TASK_INDEX_KEY_NAME] = pooled_index
                collected.append(pooled)
        task_sets.append(seen_keys)
    if any(tasks != task_sets[0] for tasks in task_sets[1:]):
        covered = "task IDs" if task_ids is not None else "task indices"
        return [], f"pooled sources cover different {covered}, so their task summaries cannot be combined safely."
    groups = []
    for task_index, infos in sorted(by_task.items()):
        rewards = [info[REWARD_KEY_NAME] for info in infos]
        groups.append(
            {
                TASK_INDEX_KEY_NAME: task_index,
                f"{Stat.MEAN.prefix}{REWARD_KEY_NAME}": fmean(rewards),
                f"{Stat.MIN.prefix}{REWARD_KEY_NAME}": min(rewards),
                f"{Stat.MAX.prefix}{REWARD_KEY_NAME}": max(rewards),
                ROLLOUT_INFOS_KEY_NAME: infos,
            }
        )
    return groups, None


def pool_loaded_runs(
    runs: Sequence[LoadedRun], *, source_labels: Sequence[str], omit_unavailable: bool = False
) -> LoadedRun:
    """Pool repeat estimates and looping counts across independent sources.

    Repeat metrics give each repeat equal weight and recompute means and 95% intervals.
    Looping diagnostics instead sum completed, assessed, and flagged counts, requiring all
    three counts from every source. Their ratios are derived from those totals without
    repeat confidence intervals; the looping/ namespace is reserved for this calculation.
    Other whole-run-only metrics (including pass@k summaries) are omitted. A repeat metric
    other than token accounting must be finite in every scored row of every source.
    Token metrics use the observations that record them, including accounting-only rows
    from unscored repeats, without inventing a zero quality or token estimate.
    With omit_unavailable, incomplete quality metrics are left out so a checkpoint can
    still compete on metrics it measured throughout.
    """
    if not runs or len(runs) != len(source_labels):
        raise ValueError("Pooling requires one source label per nonempty run collection.")
    # Automatic selection can exclude a checkpoint missing its metric, while ordinary pooling remains strict.
    rows_by_source = [
        [] if omit_unavailable and not run.repeat_level_metrics else _validated_rows(run, label)
        for run, label in zip(runs, source_labels, strict=True)
    ]
    token_names = set(COMPLETION_TOKEN_METRIC_NAMES)
    quality_rows = [
        _quality_rows(run, rows, label, omit_unavailable=omit_unavailable)
        for run, rows, label in zip(runs, rows_by_source, source_labels, strict=True)
    ]
    repeat_metric_names = sorted(
        {
            name
            for rows in rows_by_source
            for row in rows
            for name in row
            if name != AGENT_REF_KEY_NAME and is_primary_metric(name) and not name.startswith("looping/")
        }
    )
    if not repeat_metric_names and not omit_unavailable:
        raise ConfigError("Cannot pool runs: their repeat rows contain no primary metrics.")
    quality_names = set(repeat_metric_names) - token_names
    if (
        not omit_unavailable
        and not quality_names
        and any(
            is_primary_metric(name) and name not in token_names
            for run in runs
            for name in (*run.agent_metrics, *run.key_metrics)
        )
    ):
        raise ConfigError(
            "Cannot pool runs: no stored quality repeat-level estimates are available; "
            "token accounting cannot replace them. Collect at least two scored repeats per source "
            "and regenerate aggregate metrics."
        )
    if quality_names and not omit_unavailable:
        for label, rows in zip(source_labels, quality_rows, strict=True):
            if not rows:
                raise ConfigError(
                    f"Cannot pool '{label}': no stored quality repeat-level estimates are available. "
                    "Every constituent must provide scored repeat observations."
                )

    metrics: Dict[str, float] = {}
    looping_counts = ("looping/completed_total", "looping/assessed_total", "looping/flagged_total")
    if all(all(name in run.agent_metrics for name in looping_counts) for run in runs):
        metrics.update({name: sum(run.agent_metrics[name] for run in runs) for name in looping_counts})
        if metrics["looping/completed_total"]:
            metrics["looping/coverage"] = metrics["looping/assessed_total"] / metrics["looping/completed_total"]
        if metrics["looping/assessed_total"]:
            metrics["looping/rate"] = metrics["looping/flagged_total"] / metrics["looping/assessed_total"]
    accounting_notes = []
    for name in repeat_metric_names:
        observations = rows_by_source if name in token_names else quality_rows
        if omit_unavailable and not all(observations):
            continue
        values, missing_notes = _pooled_metric_samples(
            name, observations, source_labels, omit_unavailable=omit_unavailable
        )
        accounting_notes.extend(missing_notes)
        if not values:
            continue
        mean = fmean(values)
        metrics[name] = metrics[f"{Stat.MEAN.across_repeats_prefix}{name}"] = mean
        if len(values) > 1:
            se = stdev(values) / sqrt(len(values))
            margin = float(t.isf(0.025, len(values) - 1)) * se
            metrics[f"{Stat.SE.across_repeats_prefix}{name}"] = se
            metrics[f"{Stat.CI_LOW_95.across_repeats_prefix}{name}"] = mean - margin
            metrics[f"{Stat.CI_HIGH_95.across_repeats_prefix}{name}"] = mean + margin

    rows = [row for source_rows in rows_by_source for row in source_rows]
    rows = [{**row, ROLLOUT_INDEX_KEY_NAME: index} for index, row in enumerate(rows)]
    # Matched by task ID when every source records them, so sources may order their tasks differently.
    task_ids, flip_reason = _pooled_task_ids(runs, source_labels)
    task_records, index_of = _pooled_task_records(runs, task_ids)
    groups: List[Dict[str, Any]] = []
    if flip_reason is None:
        groups, flip_reason = _pooled_groups(runs, task_ids, index_of)
    task_sets = [
        {
            task_ids[position].get(group[TASK_INDEX_KEY_NAME], group[TASK_INDEX_KEY_NAME])
            if task_ids is not None
            else group[TASK_INDEX_KEY_NAME]
            for group in run.group_level_metrics
            if isinstance(group, dict)
            and isinstance(group.get(TASK_INDEX_KEY_NAME), int)
            and not isinstance(group[TASK_INDEX_KEY_NAME], bool)
            and group[TASK_INDEX_KEY_NAME] >= 0
        }
        for position, run in enumerate(runs)
    ]
    task_indices = set().union(*task_sets)
    known_task_sets = [tasks for tasks in task_sets if tasks]
    omitted = sorted(
        {
            name
            for run in runs
            for name in (*run.agent_metrics, *run.key_metrics)
            if is_primary_metric(name) and name not in metrics
        }
    )
    sample_rows_by_source = quality_rows if quality_names else rows_by_source
    sample_count = sum(map(len, sample_rows_by_source))
    notes = [
        f"Pooled {len(runs)} independent sources ({', '.join(str(len(rows)) for rows in sample_rows_by_source)} "
        f"repeats; {sample_count} total). For repeat-based metrics, each repeat is an independent, "
        "equally weighted observation; "
        "local repeat indices in different sources are independent."
    ]
    if "looping/completed_total" in metrics:
        notes.append(
            "Looping diagnostics sum counts across all sources; their ratios have no repeat confidence intervals."
        )
    notes.extend(accounting_notes)
    if any(run.agent_metrics.get("coverage/masked_rollouts", 0) for run in runs) or any(
        len(scored) != len(recorded) for scored, recorded in zip(quality_rows, rows_by_source, strict=True)
    ):
        notes.append(
            "Unscored repeats and masked task observations are excluded from quality estimates; "
            "available token accounting is retained. Quality confidence intervals describe the scored observations "
            "and may be affected by incomplete task coverage."
        )
    if quality_names:
        for run, label, source_rows in zip(runs, source_labels, rows_by_source, strict=True):
            skipped = sorted(row[ROLLOUT_INDEX_KEY_NAME] for row in source_rows if is_token_accounting_only(row))
            if skipped:
                notes.append(
                    f"Source '{label}' for agent '{run.agent_name}': local repeats {skipped} contain only "
                    "token accounting and are excluded from quality estimates."
                )
    if omitted:
        names = ", ".join(f"`{name}`" for name in omitted[:_MAX_OMITTED_METRIC_NAMES])
        ending = ", ..." if len(omitted) > _MAX_OMITTED_METRIC_NAMES else "."
        notes.append(
            "Metrics without complete observations or required counts were omitted from the pooled side: "
            f"{names}{ending}"
        )
    if any(tasks != known_task_sets[0] for tasks in known_task_sets[1:]):
        notes.append(
            f"Pooled sources cover different {'task IDs' if task_ids is not None else 'task indices'}; repeat "
            "confidence intervals may mix task-difficulty differences with repeat variance."
        )
    return LoadedRun(
        agent_name=", ".join(dict.fromkeys(run.agent_name for run in runs)),
        agent_metrics=metrics,
        key_metrics={name: metrics[name] for run in runs for name in run.key_metrics if name in metrics},
        group_level_metrics=groups,
        repeat_level_metrics=rows,
        num_tasks=len(task_indices) if task_indices else max(run.num_tasks for run in runs),
        num_repeats=sample_count,
        has_repeat_cis=len(rows) > 1,
        pooled=True,
        notes=tuple(notes),
        flip_unavailable_reason=flip_reason,
        task_records=task_records,
    )
