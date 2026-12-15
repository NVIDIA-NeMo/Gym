# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tell when a task `gym eval compare` pairs is not the same task in the two runs.

The comparison pairs the two sides' tasks by task index (`_ng_task_index`), as its per-task flips do. The aggregate
metrics of a run record, for each task index of its scored results, the task ID (`_ng_task_id`) and the digest of the
task's content (`_ng_digest`) (`task_digests`), when the results record both: collation gives them to every row of a
dataset that declares a taskset, and a Harbor task carries its folder's digest. For each task index both sides record,
the check compares them:

- One task ID with more than one digest: the task's content differs between the runs, or a side pools runs of
  different dataset versions. A warning.
- Different task IDs and digests: the pairing joins different tasks. A warning.
- Different task IDs with one digest: the task was renamed, and its results still compare one task. A note.

A run whose aggregate records no digests, such as one aggregated before aggregates recorded them or one whose episode
requests were supplied without a digest, is not checked.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from nemo_gym.config.global_config import (
    TASK_DIGEST_KEY_NAME,
    TASK_DIGESTS_KEY_NAME,
    TASK_ID_STAMP_KEY_NAME,
    TASK_INDEX_KEY_NAME,
)
from nemo_gym.eval.comparison.schema import RunFile


# Tasks a message names; it counts the rest.
EXAMPLE_LIMIT = 3

# A task ID: its taskset and its ID in that taskset.
TaskId = tuple[str, str]
# A task index the comparison pairs, with the task IDs the baseline and the candidate record for it.
TaskPair = tuple[int, tuple[TaskId, ...], tuple[TaskId, ...]]


def read_task_digests(sources: Sequence[RunFile], agents: Sequence[str]) -> dict[int, set[tuple[str, str, str]]]:
    """The tasks the selected aggregate entries record, by task index: each one's taskset, task ID and digest.

    ``agents`` names the aggregate entry compared from each source, in the order of ``sources``; a side that pools
    sources gets the tasks of all of them. An entry that records no tasks, such as one aggregated before aggregates
    recorded them, adds none, and a malformed record is skipped.
    """
    tasks: dict[int, set[tuple[str, str, str]]] = defaultdict(set)
    for source, agent in zip(sources, agents, strict=True):
        recorded = (source.entries_by_agent.get(agent) or {}).get(TASK_DIGESTS_KEY_NAME)
        for record in recorded if isinstance(recorded, list) else ():
            if not isinstance(record, Mapping):
                continue
            index, task, digest = (
                record.get(TASK_INDEX_KEY_NAME),
                record.get(TASK_ID_STAMP_KEY_NAME),
                record.get(TASK_DIGEST_KEY_NAME),
            )
            if type(index) is not int or not isinstance(task, Mapping) or not isinstance(digest, str):
                continue
            taskset, task_id = task.get("taskset"), task.get("task_id")
            if isinstance(taskset, str) and isinstance(task_id, str):
                tasks[index].add((taskset, task_id, digest))
    return dict(tasks)


@dataclass
class TaskPairCheck:
    """What the check found over the task indexes both sides record; ``|`` joins the findings of two checks."""

    # Task IDs that name more than one task content across the two sides.
    changed: set[TaskId] = field(default_factory=set)
    # Pairs whose task IDs and contents both differ: the pairing joins different tasks.
    mismatched: set[TaskPair] = field(default_factory=set)
    # Pairs whose task IDs differ but whose content is one.
    renamed: set[TaskPair] = field(default_factory=set)

    def __or__(self, other: "TaskPairCheck") -> "TaskPairCheck":
        return TaskPairCheck(
            self.changed | other.changed, self.mismatched | other.mismatched, self.renamed | other.renamed
        )


def check_task_pairs(
    baseline: Mapping[int, set[tuple[str, str, str]]], candidate: Mapping[int, set[tuple[str, str, str]]]
) -> TaskPairCheck:
    """Compare the task IDs and digests the two sides record for each task index they share.

    A side that records more than one version for a task index, because it pools runs of different dataset versions,
    is compared with all of them.
    """
    check = TaskPairCheck()
    for index in baseline.keys() & candidate.keys():
        versions = baseline[index] | candidate[index]
        task_ids = {(taskset, task_id) for taskset, task_id, _ in versions}
        digests = {digest for _, _, digest in versions}
        if len(task_ids) == 1:
            if len(digests) > 1:
                check.changed |= task_ids
            continue
        pair = (index, _task_ids(baseline[index]), _task_ids(candidate[index]))
        (check.mismatched if len(digests) > 1 else check.renamed).add(pair)
    return check


def _task_ids(versions: set[tuple[str, str, str]]) -> tuple[TaskId, ...]:
    return tuple(sorted({(taskset, task_id) for taskset, task_id, _ in versions}))


def _name(task: TaskId) -> str:
    taskset, task_id = task
    return f"{task_id!r} of {taskset!r}"


def _examples(names: list[str]) -> str:
    examples = ", ".join(names[:EXAMPLE_LIMIT])
    if len(names) > EXAMPLE_LIMIT:
        examples += f" and {len(names) - EXAMPLE_LIMIT} more"
    return examples


def _pair_names(pairs: set[TaskPair]) -> list[str]:
    return [
        f"index {index} ({' + '.join(map(_name, baseline))} vs {' + '.join(map(_name, candidate))})"
        for index, baseline, candidate in sorted(pairs)
    ]


def task_pair_messages(
    check: TaskPairCheck, *, baseline_label: str, candidate_label: str
) -> tuple[list[str], str | None]:
    """The warnings and the note of a check: a warning for changed and for mismatched tasks, a note for renamed ones."""
    sides = f"the baseline ({baseline_label}) and the candidate ({candidate_label})"
    warnings = []
    if check.changed:
        warnings.append(
            f"{len(check.changed)} task ID(s) name more than one task content (`{TASK_DIGEST_KEY_NAME}`) across "
            f"{sides}, so their results may not compare one task: {_examples(list(map(_name, sorted(check.changed))))}. "
            "Check for an edited task (a corrected answer counts), reordered rows without an ID of their own, or a "
            "changed file URL: a digest covers a file's URL, not the file, so a file replaced at the same path keeps "
            "its digest. A side that pools runs of different dataset versions also records more than one digest for "
            "a task ID."
        )
    if check.mismatched:
        warnings.append(
            f"{len(check.mismatched)} task index(es) pair tasks whose task IDs and contents (`{TASK_DIGEST_KEY_NAME}`) "
            f"both differ across {sides}, so their per-task results may compare different tasks: "
            f"{_examples(_pair_names(check.mismatched))}. The runs used different datasets, ordered or selected "
            "their tasks differently, or renamed and edited a task."
        )
    note = None
    if check.renamed:
        note = (
            f"{len(check.renamed)} task index(es) carry different task IDs across {sides} but the same content "
            f"(`{TASK_DIGEST_KEY_NAME}`), so their results still compare one task: "
            f"{_examples(_pair_names(check.renamed))}."
        )
    return warnings, note
