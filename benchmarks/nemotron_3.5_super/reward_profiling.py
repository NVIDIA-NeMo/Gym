# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""Filter a source dataset by mean reward from repeated Gym rollouts.

Example (run from Gym):
    python benchmarks/nemotron_3.5_super/reward_profiling.py \
        --input-jsonl data/swe_8n-11.jsonl \
        --rollouts-jsonl results/eval/rollouts.jsonl \
        --output-dir results/reward_filtered \
        --low-threshold 0.125 --high-threshold 0.75

Outputs filtered_inputs.jsonl (original rows, in original order),
reward_profile.jsonl (one decision per task), and summary.json. Bounds are
exclusive, as in RL dynamic sampling; arbitrary finite numeric rewards work.

Use the exact original input file used for collection, before repeat expansion.
Gym's _ng_task_index identifies tasks; rollout order and dataset 'idx' do not.
Completeness is checked against the adjacent *_materialized_inputs.jsonl when
available, otherwise --num-repeats is required. --allow-partial-rollouts opts
into means over available measured results, which can bias task selection.
Masked or evaluation_completed=false results never contribute rewards.

--max-zero-reward-tasks caps retained tasks whose measured mean reward is exactly
zero, sampling reproducibly with --zero-reward-seed (default: 0). Thresholds still
apply: use a negative --low-threshold to make zero-reward tasks eligible. The cap
counts distinct tasks, not duplicate input rows or individual rollouts.

Use --workers 8 to parse independent byte ranges in parallel. Workers return
only profiling fields; results are consumed in file order. The rollout file
must remain unchanged while it is read.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import random
import sys
from bisect import bisect_right
from collections import Counter, deque
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import TypedDict

import orjson
from pydantic import ConfigDict, TypeAdapter, ValidationError
from tqdm import tqdm


TASK_INDEX = "_ng_task_index"
ROLLOUT_INDEX = "_ng_rollout_index"
_READ_CHUNK_BYTES = 64 * 1024 * 1024


class _RolloutFields(TypedDict, total=False):
    # Keep the original scalar types: the filtering code validates identities,
    # rewards, and flags. Unknown fields (including trajectories) are skipped.
    __pydantic_config__ = ConfigDict(cache_strings=False)

    _ng_task_index: object
    _ng_rollout_index: object
    agent_ref: object
    reward: object
    mask_sample: object
    evaluation_completed: object


_ROLLOUT_FIELDS = TypeAdapter(_RolloutFields)


@dataclass
class Task:
    """Source input and observed/expected repeat results for one Gym task."""

    source: str
    expected: set[int] = field(default_factory=set)
    seen: set[int] = field(default_factory=set)
    rewards: list[float] = field(default_factory=list)
    excluded: int = 0
    agents: set[str] = field(default_factory=set)


def _read_jsonl(path: Path) -> Iterator[tuple[int, str, dict[str, object]]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = orjson.loads(line)
            except orjson.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield line_number, line, row


def _parse_rollout_fields(line: bytes) -> dict[str, object]:
    try:
        row = _ROLLOUT_FIELDS.validate_json(line)
    except ValidationError:
        # Keep the full-parser fallback and diagnostics for unusual records.
        try:
            row = orjson.loads(line)
        except orjson.JSONDecodeError as error:
            raise ValueError(f"invalid JSON: {error}") from error
        if not isinstance(row, dict):
            raise ValueError("expected a JSON object")
    return dict(row)


def _read_rollout_range(path: Path, start: int, stop: int) -> tuple[list[dict[str, object]], str | None]:
    """Own each line whose first byte lies in [start, stop), even if it crosses stop."""
    rows = []
    with path.open("rb", buffering=8 * 1024 * 1024) as handle:
        if start:
            handle.seek(start - 1)
            if handle.read(1) != b"\n":
                handle.readline()
        while handle.tell() < stop:
            line = handle.readline()
            if not line:
                break
            try:
                rows.append(_parse_rollout_fields(line))
            except ValueError as error:
                # The parent knows preceding chunks' row counts and supplies
                # the original file/line location without rereading the prefix.
                return rows, str(error)
    return rows, None


def _read_parallel_rollout_fields(
    path: Path, *, workers: int, stop: int | None = None
) -> Iterator[tuple[int, dict[str, object]]]:
    before = path.stat()
    size = before.st_size if stop is None else min(stop, before.st_size)
    if not size:
        return
    ranges = iter((start, min(start + _READ_CHUNK_BYTES, size)) for start in range(0, size, _READ_CHUNK_BYTES))
    # Spawn avoids inheriting the parent's large source-input dataset and
    # progress-bar thread. Bound pending work to keep IPC memory small and
    # let validation failures cancel work without scanning the remaining file.
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
    pending = deque()
    line_number = 0
    try:
        for _ in range(workers * 2):
            if (bounds := next(ranges, None)) is None:
                break
            pending.append(executor.submit(_read_rollout_range, path, *bounds))
        while pending:
            rows, error = pending.popleft().result()
            if (bounds := next(ranges, None)) is not None:
                pending.append(executor.submit(_read_rollout_range, path, *bounds))
            for row in rows:
                line_number += 1
                yield line_number, row
            if error is not None:
                raise ValueError(f"{path}:{line_number + 1}: {error}")
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise ValueError(f"{path}: file changed while reading; profile a stopped collection")
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _read_rollout_fields(path: Path, *, workers: int = 1) -> Iterator[tuple[int, dict[str, object]]]:
    """Read profiling fields, keeping trajectories out of memory and worker IPC."""
    if workers > 1:
        yield from _read_parallel_rollout_fields(path, workers=workers)
        return
    with path.open("rb", buffering=8 * 1024 * 1024) as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                yield line_number, _parse_rollout_fields(line)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error


def _index(row: dict[str, object], key: str, location: str) -> int:
    value = row.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"{location}: {key} must be a nonnegative integer")
    return value


def _load_inputs(path: Path) -> tuple[list[tuple[int, str]], dict[int, Task]]:
    rows: list[tuple[int, str]] = []
    tasks: dict[int, Task] = {}
    unstamped: dict[str, int] = {}
    for line_number, line, row in tqdm(_read_jsonl(path), desc="Loading inputs", unit="rows"):
        location = f"{path}:{line_number}"
        if ROLLOUT_INDEX in row:
            raise ValueError(f"{location}: use the original input dataset, not repeated materialized inputs")
        # Match Gym's file-based collector: explicit task IDs take precedence;
        # otherwise identical source lines share an ID in first-occurrence order.
        task_index = (
            _index(row, TASK_INDEX, location) if TASK_INDEX in row else unstamped.setdefault(line, len(unstamped))
        )
        if task_index in tasks and orjson.loads(tasks[task_index].source) != row:
            raise ValueError(f"{location}: conflicting inputs share {TASK_INDEX}={task_index}")
        tasks.setdefault(task_index, Task(source=line))
        rows.append((task_index, line))
    if not rows:
        raise ValueError(f"{path}: input dataset is empty")
    return rows, tasks


def _record_agent(task: Task, row: dict[str, object], location: str) -> None:
    agent = row.get("agent_ref")
    if isinstance(agent, dict) and isinstance(name := agent.get("name"), str):
        task.agents.add(name)
        if len(task.agents) > 1:
            raise ValueError(f"{location}: multiple agents evaluated one task; filter each agent's run separately")


def _rollout_task(row: dict[str, object], tasks: dict[int, Task], location: str) -> tuple[Task, int]:
    task_index = _index(row, TASK_INDEX, location)
    rollout_index = _index(row, ROLLOUT_INDEX, location)
    if task_index not in tasks:
        raise ValueError(f"{location}: task {task_index} is absent from the input dataset")
    task = tasks[task_index]
    _record_agent(task, row, location)
    return task, rollout_index


def _mean_reward(task: Task) -> float | None:
    return math.fsum(reward / len(task.rewards) for reward in task.rewards) if task.rewards else None


def filter_inputs(
    input_jsonl: Path,
    rollouts_jsonl: Path,
    output_dir: Path,
    *,
    low_threshold: float = 0.2,
    high_threshold: float = 0.8,
    num_repeats: int | None = None,
    allow_partial_rollouts: bool = False,
    max_zero_reward_tasks: int | None = None,
    zero_reward_seed: int = 0,
    workers: int = 1,
) -> dict[str, object]:
    """Write a filtered dataset and audit reports, returning counts and mean reward.

    A task with no measured rewards is excluded, never treated as reward zero.
    Duplicate rollout identities, invalid rewards, and unknown tasks are errors.
    The rollout file is streamed; full trajectories are not retained in memory.
    The filtered mean weights each measured rollout from retained tasks equally.
    An optional cap samples eligible zero-mean tasks with the given seed; output
    order and the eligibility of nonzero-mean tasks are unchanged.
    """
    if not math.isfinite(low_threshold) or not math.isfinite(high_threshold) or low_threshold >= high_threshold:
        raise ValueError("thresholds must be finite and low_threshold < high_threshold")
    if num_repeats is not None and num_repeats < 1:
        raise ValueError("num_repeats must be positive")
    if max_zero_reward_tasks is not None and (type(max_zero_reward_tasks) is not int or max_zero_reward_tasks < 0):
        raise ValueError("max_zero_reward_tasks must be a nonnegative integer")
    if workers < 1:
        raise ValueError("workers must be positive")
    materialized = rollouts_jsonl.with_name(f"{rollouts_jsonl.stem}_materialized_inputs.jsonl")
    outputs = [output_dir / name for name in ("filtered_inputs.jsonl", "reward_profile.jsonl", "summary.json")]
    sources = {path.resolve() for path in (input_jsonl, rollouts_jsonl, materialized)}
    if any(path.resolve() in sources for path in outputs):
        raise ValueError("output files must not overwrite inputs, rollouts, or materialized inputs")

    print(f"[1/5] Loading source inputs from {input_jsonl}", file=sys.stderr, flush=True)
    inputs, tasks = _load_inputs(input_jsonl)
    print(f"Loaded {len(inputs):,} input rows covering {len(tasks):,} tasks", file=sys.stderr, flush=True)
    print("[2/5] Determining expected rollouts", file=sys.stderr, flush=True)
    expected_known = materialized.is_file() or num_repeats is not None
    if materialized.is_file():
        print(f"Using materialized inputs: {materialized}", file=sys.stderr, flush=True)
        with closing(_read_rollout_fields(materialized, workers=workers)) as rows:
            for line_number, row in tqdm(rows, desc="Reading expected rollouts", unit="rollouts"):
                location = f"{materialized}:{line_number}"
                task, rollout_index = _rollout_task(row, tasks, location)
                if rollout_index in task.expected:
                    raise ValueError(f"{location}: duplicate materialized rollout identity")
                task.expected.add(rollout_index)
        if num_repeats is not None and any(len(task.expected) != num_repeats for task in tasks.values()):
            raise ValueError("--num-repeats disagrees with the materialized inputs")
    elif num_repeats is not None:
        print(f"Expecting {num_repeats} repeats per task", file=sys.stderr, flush=True)
        for task in tasks.values():
            task.expected = set(range(num_repeats))
    elif not allow_partial_rollouts:
        raise ValueError(
            f"No materialized inputs at {materialized}; supply --num-repeats to verify completeness "
            "or explicitly use --allow-partial-rollouts"
        )

    expected_total = sum(len(task.expected) for task in tasks.values()) if expected_known else None
    print(f"[3/5] Reading rewards from {rollouts_jsonl}", file=sys.stderr, flush=True)
    print(
        "kept_tasks_provisional counts tasks within the reward bounds so far, before any zero-reward cap; "
        "remaining repeats can change it.",
        file=sys.stderr,
        flush=True,
    )
    provisional_kept: set[int] = set()
    excluded_rollouts = 0
    next_progress_update = monotonic()
    with (
        closing(_read_rollout_fields(rollouts_jsonl, workers=workers)) as rows,
        tqdm(rows, desc="Reading rollouts", total=expected_total, unit="rollouts") as progress,
    ):
        for line_number, row in progress:
            location = f"{rollouts_jsonl}:{line_number}"
            task, rollout_index = _rollout_task(row, tasks, location)
            if rollout_index in task.seen:
                raise ValueError(f"{location}: duplicate rollout identity")
            if expected_known and rollout_index not in task.expected:
                raise ValueError(f"{location}: rollout identity is absent from the expected collection")
            task.seen.add(rollout_index)
            if row.get("mask_sample") or row.get("evaluation_completed") is False:
                task.excluded += 1
                excluded_rollouts += 1
            else:
                reward = row.get("reward")
                if not isinstance(reward, (int, float)) or not math.isfinite(reward):
                    raise ValueError(
                        f"{location}: reward must be a finite number for an unmasked, completed evaluation"
                    )
                task.rewards.append(float(reward))
                task_index = _index(row, TASK_INDEX, location)
                mean = _mean_reward(task)
                if mean is not None and low_threshold < mean < high_threshold:
                    provisional_kept.add(task_index)
                else:
                    provisional_kept.discard(task_index)
            now = monotonic()
            if now >= next_progress_update:
                progress.set_postfix(
                    kept_tasks_provisional=len(provisional_kept), excluded_rollouts=excluded_rollouts, refresh=False
                )
                next_progress_update = now + 0.2

    print("[4/5] Validating completeness and filtering tasks", file=sys.stderr, flush=True)
    missing_tasks = [index for index, task in tasks.items() if not task.seen or task.expected - task.seen]
    if missing_tasks and not allow_partial_rollouts:
        raise ValueError(
            f"Incomplete rollouts for {len(missing_tasks)} tasks (first: {missing_tasks[:10]}). "
            "Use --allow-partial-rollouts to filter using available measured rewards."
        )

    task_means = {task_index: _mean_reward(task) for task_index, task in tasks.items()}
    zero_reward_tasks = [
        task_index for task_index, mean in task_means.items() if mean == 0 and low_threshold < mean < high_threshold
    ]
    selected_zero_reward_tasks = set(zero_reward_tasks)
    if max_zero_reward_tasks is not None:
        if len(zero_reward_tasks) > max_zero_reward_tasks:
            selected_zero_reward_tasks = set(
                random.Random(zero_reward_seed).sample(zero_reward_tasks, max_zero_reward_tasks)
            )
        print(
            f"Zero-reward tasks: retaining {len(selected_zero_reward_tasks):,}/{len(zero_reward_tasks):,} "
            f"eligible tasks (limit={max_zero_reward_tasks:,}, seed={zero_reward_seed})",
            file=sys.stderr,
            flush=True,
        )

    profiles: list[dict[str, object]] = []
    kept: set[int] = set()
    decisions: Counter[str] = Counter()
    reward_bucket_edges = [index / 10 for index in range(1, 10)]
    reward_buckets: Counter[int] = Counter()
    kept_reward_buckets: Counter[int] = Counter()
    progress = tqdm(tasks.items(), desc="Filtering tasks", unit="tasks")
    for task_index, task in progress:
        mean = task_means[task_index]
        if mean is None:
            decision = "no_measured_rewards"
        elif mean <= low_threshold:
            decision = "rejected_low"
        elif mean >= high_threshold:
            decision = "rejected_high"
        elif mean == 0 and task_index not in selected_zero_reward_tasks:
            decision = "rejected_zero_reward_limit"
        else:
            decision = "kept"
        decisions[decision] += 1
        if decision == "kept":
            kept.add(task_index)
        if mean is not None:
            # Keep arbitrary numeric rewards visible without stretching the 0–1 bins.
            bucket = -1 if mean < 0 else 10 if mean > 1 else bisect_right(reward_bucket_edges, mean)
            reward_buckets[bucket] += 1
            if decision == "kept":
                kept_reward_buckets[bucket] += 1
        progress.set_postfix(
            kept_tasks=len(kept),
            rejected_low=decisions["rejected_low"],
            rejected_high=decisions["rejected_high"],
            rejected_zero_reward_limit=decisions["rejected_zero_reward_limit"],
            no_measured_rewards=decisions["no_measured_rewards"],
            refresh=False,
        )
        profiles.append(
            {
                TASK_INDEX: task_index,
                "agent": next(iter(task.agents), None),
                "expected_rollouts": len(task.expected) if expected_known else None,
                "observed_rollouts": len(task.seen),
                "measured_rollouts": len(task.rewards),
                "excluded_rollouts": task.excluded,
                "missing_rollouts": len(task.expected - task.seen) if expected_known else None,
                "mean_reward": mean,
                "decision": decision,
            }
        )

    kept_measured_rollouts = sum(len(tasks[task_index].rewards) for task_index in kept)
    filtered_mean_reward = (
        math.fsum(reward / kept_measured_rollouts for task_index in kept for reward in tasks[task_index].rewards)
        if kept_measured_rollouts
        else None
    )
    summary: dict[str, object] = {
        "input_jsonl": str(input_jsonl.resolve()),
        "rollouts_jsonl": str(rollouts_jsonl.resolve()),
        "materialized_inputs_jsonl": str(materialized.resolve()) if materialized.is_file() else None,
        "low_threshold": low_threshold,
        "high_threshold": high_threshold,
        "num_repeats": num_repeats,
        "allow_partial_rollouts": allow_partial_rollouts,
        "max_zero_reward_tasks": max_zero_reward_tasks,
        "zero_reward_seed": zero_reward_seed,
        "eligible_zero_reward_tasks": len(zero_reward_tasks),
        "kept_zero_reward_tasks": len(selected_zero_reward_tasks),
        "rejected_zero_reward_limit_tasks": decisions["rejected_zero_reward_limit"],
        "input_rows": len(inputs),
        "input_tasks": len(tasks),
        "kept_rows": sum(task_index in kept for task_index, _ in inputs),
        "kept_tasks": decisions["kept"],
        "filtered_mean_reward": filtered_mean_reward,
        "rejected_low_tasks": decisions["rejected_low"],
        "rejected_high_tasks": decisions["rejected_high"],
        "no_measured_reward_tasks": decisions["no_measured_rewards"],
        "tasks_with_missing_rollouts": len(missing_tasks) if expected_known else None,
        "excluded_rollouts": sum(task.excluded for task in tasks.values()),
    }
    # Validate everything before creating/truncating any output file.
    print(f"[5/5] Writing filtered inputs, reward profiles, and summary to {output_dir}", file=sys.stderr, flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    with outputs[0].open("w", encoding="utf-8") as handle:
        for task_index, line in tqdm(inputs, desc="Writing filtered inputs", unit="rows"):
            if task_index in kept:
                handle.write(line if line.endswith("\n") else line + "\n")
    with outputs[1].open("wb") as handle:
        for profile in tqdm(profiles, desc="Writing reward profiles", unit="tasks"):
            handle.write(orjson.dumps(profile, option=orjson.OPT_APPEND_NEWLINE))
    outputs[2].write_bytes(orjson.dumps(summary, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE))
    print(
        f"Done: kept {summary['kept_rows']:,}/{len(inputs):,} input rows ({len(kept):,}/{len(tasks):,} tasks)",
        file=sys.stderr,
        flush=True,
    )
    mean_display = f"{filtered_mean_reward:.6f}" if filtered_mean_reward is not None else "N/A (no retained rewards)"
    print(f"Average reward after filtering (measured rollouts): {mean_display}", file=sys.stderr, flush=True)
    print(
        "Task mean reward buckets (percentages within each column; tasks without measured rewards excluded):",
        file=sys.stderr,
    )
    print(f"{'Reward bucket':<16} {'All tasks':>12} {'Pct':>8} {'Kept tasks':>12} {'Pct':>8}", file=sys.stderr)
    measured_tasks = reward_buckets.total()
    for bucket in range(-1, 11):
        if bucket in (-1, 10) and not reward_buckets[bucket]:
            continue
        if bucket == -1:
            label = "< 0.0"
        elif bucket == 10:
            label = "> 1.0"
        else:
            right_bracket = "]" if bucket == 9 else ")"
            label = f"[{bucket / 10:.1f}, {(bucket + 1) / 10:.1f}{right_bracket}"
        count = reward_buckets[bucket]
        kept_count = kept_reward_buckets[bucket]
        pct = f"{100 * count / measured_tasks:.2f}%" if measured_tasks else "N/A"
        kept_pct = f"{100 * kept_count / len(kept):.2f}%" if kept else "N/A"
        print(f"{label:<16} {count:>12,} {pct:>8} {kept_count:>12,} {kept_pct:>8}", file=sys.stderr)
    return summary


def main() -> None:
    """Filter completed reward-profiling results from sbatch_external_vllm.sh."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-jsonl", type=Path, required=True, help="Original, unexpanded collection input")
    parser.add_argument("--rollouts-jsonl", type=Path, required=True, help="Gym rollout results, in any order")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for filtered inputs and reports")
    parser.add_argument(
        "--low-threshold", type=float, default=0.2, help="Reject mean reward <= this value (default: 0.2)"
    )
    parser.add_argument(
        "--high-threshold", type=float, default=0.8, help="Reject mean reward >= this value (default: 0.8)"
    )
    parser.add_argument(
        "--num-repeats", type=int, help="Expected repeats per task if the materialized companion is absent"
    )
    parser.add_argument(
        "--allow-partial-rollouts", action="store_true", help="Allow missing results; omit unscored tasks"
    )
    parser.add_argument(
        "--max-zero-reward-tasks",
        type=int,
        help="Cap retained zero-mean-reward tasks after threshold filtering (default: no cap; 0 drops all)",
    )
    parser.add_argument(
        "--zero-reward-seed", type=int, default=0, help="Random seed for zero-reward task selection (default: 0)"
    )
    parser.add_argument("--workers", type=int, default=1, help="Parallel JSONL parsing processes (default: 1)")
    args = parser.parse_args()
    try:
        summary = filter_inputs(**vars(args))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(orjson.dumps(summary, option=orjson.OPT_INDENT_2).decode("utf-8"))
    print(f"Filtered dataset: {args.output_dir / 'filtered_inputs.jsonl'}")


if __name__ == "__main__":
    main()
