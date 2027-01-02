# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How `gym eval compare` pairs the two sides' tasks, and when a task it pairs is not one task in the two runs.

The aggregate metrics of a run record, for each task index of its scored results, the task ID (`_ng_task_id`) and,
when the result has one, the digest of the task's content (`_ng_digest`) (`task_digests`): collation gives both to
every row of a dataset that declares a taskset, a Harbor task carries its digest, and a supplied episode request keeps
its digest only if one was provided. When both sides record a task ID for each task index, the comparison pairs tasks
by task ID (`pair_tasks`), so the runs may order their tasks differently. A task whose ID only one side records pairs
with the task of the same digest on the other side, when that known digest names one such task on each side: a renamed
task. Matching renamed tasks by digest applies across the two sides; pooling by ID requires the same set of task IDs
in each source. When a side records no task IDs, as one aggregated before aggregates recorded them, tasks pair by task
index even if the other side records them, which assumes both runs ordered their tasks alike; the reports say so.

For each pair, the check compares the task IDs and the digests the sides record; a missing digest proves nothing:

- One task ID with more than one known digest: the task's content differs between the runs, or a side pools runs of
  different dataset versions. A warning.
- Different task IDs, without one known digest for both, which only pairing by task index gives: the pairing joins
  different tasks. A warning.
- Different task IDs with one digest: the task was renamed, and its results still compare one task. A note.

When both sides ran tasks that pair with none on the other side, the runs used different tasks: a warning.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from nemo_gym.config.global_config import (
    TASK_DIGEST_KEY_NAME,
    TASK_DIGESTS_KEY_NAME,
    TASK_ID_STAMP_KEY_NAME,
    TASK_INDEX_KEY_NAME,
)


# Tasks a message names; it counts the rest.
EXAMPLE_LIMIT = 3

# A task ID: its taskset and its ID in that taskset.
TaskId = tuple[str, str]
# A task a side records at a task index: its taskset, its task ID and its digest, None when the result had none.
TaskRecord = tuple[str, str, str | None]
# What a side records for each task index. A side that pools runs of different dataset versions records more than one
# digest for a task.
TaskRecords = Mapping[int, frozenset[TaskRecord]]
# Two tasks the comparison pairs: the baseline's task index and task IDs, then the candidate's.
TaskPair = tuple[int, tuple[TaskId, ...], int, tuple[TaskId, ...]]


def entry_task_records(entry: Mapping[str, object]) -> dict[int, frozenset[TaskRecord]]:
    """The tasks an aggregate entry records (`task_digests`), by task index.

    An entry that records no tasks, such as one aggregated before aggregates recorded them, gives none, and a malformed
    record is skipped. A record without a digest keeps its task ID, with None for the digest.
    """
    tasks: dict[int, set[TaskRecord]] = defaultdict(set)
    recorded = entry.get(TASK_DIGESTS_KEY_NAME)
    for record in recorded if isinstance(recorded, list) else ():
        if not isinstance(record, Mapping):
            continue
        index, task, digest = (
            record.get(TASK_INDEX_KEY_NAME),
            record.get(TASK_ID_STAMP_KEY_NAME),
            record.get(TASK_DIGEST_KEY_NAME),
        )
        if type(index) is not int or not isinstance(task, Mapping) or not isinstance(digest, (str, type(None))):
            continue
        taskset, task_id = task.get("taskset"), task.get("task_id")
        if isinstance(taskset, str) and isinstance(task_id, str):
            tasks[index].add((taskset, task_id, digest))
    return {index: frozenset(versions) for index, versions in tasks.items()}


def _name(task: TaskId) -> str:
    taskset, task_id = task
    return f"{task_id!r} of {taskset!r}"


def task_ids_by_index(records: TaskRecords, *, side: str) -> tuple[dict[int, TaskId], str | None]:
    """Each task index's task ID, or why ``records`` do not give one task ID per task index and one task index per
    task ID. ``side`` names the records in that reason."""
    task_ids: dict[int, TaskId] = {}
    indexes: dict[TaskId, int] = {}
    for index, versions in sorted(records.items()):
        tasks = sorted({(taskset, task_id) for taskset, task_id, _ in versions})
        if len(tasks) > 1:
            return (
                {},
                f"the {side} records more than one task ID at task index {index}: {', '.join(map(_name, tasks))}",
            )
        [task] = tasks
        if task in indexes:
            return {}, f"the {side} records task ID {_name(task)} at task indexes {indexes[task]} and {index}"
        indexes[task] = index
        task_ids[index] = task
    return task_ids, None


@dataclass(frozen=True)
class TaskPairing:
    """How the comparison pairs two sides' tasks: by task ID, or by task index when a side records no task IDs.

    For pairing by task ID, ``pairs`` maps each paired baseline task index to its candidate task index. ``problem``
    says why the tasks cannot be paired, as when a side records one task ID at two task indexes.
    """

    by_task_id: bool = False
    pairs: dict[int, int] = field(default_factory=dict)
    problem: str | None = None


def _single_digests(records: TaskRecords, indexes: Iterable[int]) -> dict[str, list[int]]:
    """The task indexes of ``indexes`` that record one digest and no record without one, by that digest."""
    by_digest: dict[str, list[int]] = defaultdict(list)
    for index in sorted(indexes):
        digests = {digest for _, _, digest in records[index]}
        if len(digests) == 1 and None not in digests:
            by_digest[digests.pop()].append(index)
    return by_digest


def pair_tasks(baseline: TaskRecords, candidate: TaskRecords) -> TaskPairing:
    """Pair the two sides' tasks by task ID when both record one for each task index, else by task index, as when
    only one side records task IDs.

    A task whose ID only one side records pairs with the task of the same digest on the other side, when that digest
    names one such task on each side, as when tasks were renamed. A side whose task IDs do not name one task index
    each cannot be paired either way, even when the other side records none.
    """
    baseline_ids, problem = task_ids_by_index(baseline, side="baseline")
    candidate_ids, candidate_problem = task_ids_by_index(candidate, side="candidate")
    if problem or candidate_problem:
        return TaskPairing(problem=problem or candidate_problem)
    if not baseline or not candidate:
        return TaskPairing()
    candidate_indexes = {task: index for index, task in candidate_ids.items()}
    pairs = {index: candidate_indexes[task] for index, task in baseline_ids.items() if task in candidate_indexes}
    renamed = _single_digests(candidate, candidate.keys() - set(pairs.values()))
    for digest, indexes in _single_digests(baseline, baseline.keys() - pairs.keys()).items():
        if len(indexes) == 1 and len(renamed.get(digest, ())) == 1:
            pairs[indexes[0]] = renamed[digest][0]
    return TaskPairing(by_task_id=True, pairs=dict(sorted(pairs.items())))


@dataclass
class TaskPairCheck:
    """What the check found over the tasks the comparison pairs; ``|`` joins the findings of two checks."""

    # Task IDs that name more than one task content across the two sides.
    changed: set[TaskId] = field(default_factory=set)
    # Pairs whose task IDs and contents both differ: the pairing joins different tasks.
    mismatched: set[TaskPair] = field(default_factory=set)
    # Pairs whose task IDs differ but whose content is one.
    renamed: set[TaskPair] = field(default_factory=set)
    # Tasks of each side that pair with none on the other side, when both sides have such tasks.
    baseline_only: set[TaskId] = field(default_factory=set)
    candidate_only: set[TaskId] = field(default_factory=set)

    def __or__(self, other: "TaskPairCheck") -> "TaskPairCheck":
        return TaskPairCheck(
            self.changed | other.changed,
            self.mismatched | other.mismatched,
            self.renamed | other.renamed,
            self.baseline_only | other.baseline_only,
            self.candidate_only | other.candidate_only,
        )


def _task_ids(versions: frozenset[TaskRecord]) -> tuple[TaskId, ...]:
    return tuple(sorted({(taskset, task_id) for taskset, task_id, _ in versions}))


def check_task_pairs(baseline: TaskRecords, candidate: TaskRecords) -> TaskPairCheck:
    """Compare the task IDs and digests of each pair of tasks the comparison pairs (`pair_tasks`).

    A side that records more than one version of a task, because it pools runs of different dataset versions, is
    compared with all of them. When the tasks cannot be paired by task ID, as when a side records one task ID at two
    task indexes, the check pairs them by task index.
    """
    pairing = pair_tasks(baseline, candidate)
    shared = sorted(baseline.keys() & candidate.keys())
    pairs = pairing.pairs.items() if pairing.by_task_id else zip(shared, shared, strict=True)
    check = TaskPairCheck()
    for baseline_index, candidate_index in pairs:
        versions = baseline[baseline_index] | candidate[candidate_index]
        task_ids = {(taskset, task_id) for taskset, task_id, _ in versions}
        # Only the recorded digests are compared: a missing one says nothing about the content.
        digests = {digest for _, _, digest in versions if digest is not None}
        if len(task_ids) == 1:
            if len(digests) > 1:
                check.changed |= task_ids
            continue
        pair = (
            baseline_index,
            _task_ids(baseline[baseline_index]),
            candidate_index,
            _task_ids(candidate[candidate_index]),
        )
        unknown = any(digest is None for _, _, digest in versions)
        (check.renamed if len(digests) == 1 and not unknown else check.mismatched).add(pair)
    if pairing.by_task_id:
        baseline_only = baseline.keys() - pairing.pairs.keys()
        candidate_only = candidate.keys() - set(pairing.pairs.values())
        if baseline_only and candidate_only:
            check.baseline_only = {task for index in baseline_only for task in _task_ids(baseline[index])}
            check.candidate_only = {task for index in candidate_only for task in _task_ids(candidate[index])}
    return check


def _examples(names: list[str]) -> str:
    examples = ", ".join(names[:EXAMPLE_LIMIT])
    if len(names) > EXAMPLE_LIMIT:
        examples += f" and {len(names) - EXAMPLE_LIMIT} more"
    return examples


def _pair_names(pairs: set[TaskPair]) -> list[str]:
    names = []
    for baseline_index, baseline, candidate_index, candidate in sorted(pairs):
        at = (
            f"index {baseline_index}"
            if baseline_index == candidate_index
            else f"index {baseline_index} vs {candidate_index}"
        )
        names.append(f"{at} ({' + '.join(map(_name, baseline))} vs {' + '.join(map(_name, candidate))})")
    return names


def task_pair_messages(
    check: TaskPairCheck, *, baseline_label: str, candidate_label: str
) -> tuple[list[str], str | None]:
    """The warnings and the note of a check: a warning for changed, mismatched and unpaired tasks, a note for renamed
    ones."""
    sides = f"the baseline ({baseline_label}) and the candidate ({candidate_label})"
    warnings = []
    if check.changed:
        warnings.append(
            f"{len(check.changed)} task ID(s) name more than one task content (`{TASK_DIGEST_KEY_NAME}`) across "
            f"{sides}, so their results may not compare one task: "
            f"{_examples(list(map(_name, sorted(check.changed))))}. "
            "Check for an edited task (a corrected answer counts), reordered rows without an ID of their own, or a "
            "changed file URL: a digest covers a file's URL, not the file, so a file replaced at the same path keeps "
            "its digest. A side that pools runs of different dataset versions also records more than one digest for "
            "a task ID."
        )
    if check.mismatched:
        warnings.append(
            f"{len(check.mismatched)} task index(es) pair different task IDs with differing or missing content "
            f"digests (`{TASK_DIGEST_KEY_NAME}`) across {sides}: {_examples(_pair_names(check.mismatched))}. "
            "The check used task indexes because one ID names multiple indexes or one index has multiple IDs. "
            "Sample flips are unavailable for the affected comparison."
        )
    if check.baseline_only and check.candidate_only:
        warnings.append(
            f"{len(check.baseline_only)} task(s) of the baseline and {len(check.candidate_only)} of the candidate "
            f"could not be paired by task ID or a unique recorded digest (`{TASK_DIGEST_KEY_NAME}`) across {sides}. "
            "The comparison leaves them out of the per-task results. Baseline "
            f"{_examples(list(map(_name, sorted(check.baseline_only))))}, candidate "
            f"{_examples(list(map(_name, sorted(check.candidate_only))))}. Check for different tasks, changed IDs, "
            "or missing or ambiguous digests."
        )
    note = None
    if check.renamed:
        note = (
            f"{len(check.renamed)} task pair(s) carry different task IDs across {sides} but the same content "
            f"(`{TASK_DIGEST_KEY_NAME}`), so their results still compare one task: "
            f"{_examples(_pair_names(check.renamed))}."
        )
    return warnings, note
