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

"""Capture the trajectories the SWE-bench Multimodal prefix pass@K pool is built from.

The other SWE pools replay trajectories an external harness captured. This one
captures its own with the prefix pass@K agent itself: a row with an empty prefix
hands the first turn to a source model, which works the task to submission on
the agent's function-calling wire. What it did is exactly what the agent can
replay, so no second harness has to be matched.

    # 1. Rows with an empty prefix, one per SWE-bench Multimodal task.
    python -m benchmarks.prefix_pass_k.capture_swebench_multimodal rows

    # 2. Run them with the capture agent (see README.md), then collect the
    #    resolved trajectories. Repeat with other source models: a task keeps one trial per model.
    python -m benchmarks.prefix_pass_k.capture_swebench_multimodal collect results/capture.jsonl

    # 3. Locate each trajectory's decisive turn: `probe` writes one gold-check
    #    row per trajectory at the turn under test, `narrow` reads the result.
    python -m benchmarks.prefix_pass_k.capture_swebench_multimodal probe
    python -m benchmarks.prefix_pass_k.capture_swebench_multimodal narrow results/probe.jsonl
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from benchmarks.prefix_pass_k.prepare import DATA_DIR, write_rows


TASK_ROWS_FPATH = Path(__file__).parent.parent / "swebench" / "data" / "swebench_multimodal_benchmark.jsonl"
CAPTURE_ROWS_FPATH = DATA_DIR / "prefix_pass_k_swebench_multimodal_capture.jsonl"
PROBE_ROWS_FPATH = DATA_DIR / "prefix_pass_k_swebench_multimodal_probe.jsonl"
# The pool's source: one line per resolved trajectory, with its search state.
TRAJECTORIES_FPATH = DATA_DIR / "swebench_multimodal_trajectories.jsonl"

# The harness's side of the wire, as the system turn. The task statement that
# follows is the SWE-bench Multimodal row's own, images included.
SYSTEM_PROMPT = """\
You are a software engineer fixing an issue in a repository. You work only through the `bash` tool.

How the tool behaves:
- Every response must call `bash` at least once. A response without a tool call is rejected.
- Each command runs in a fresh, non-interactive shell that starts in the repository root. Directory changes and \
environment variables do not carry over to the next command, so chain what belongs together with `&&`.
- A command that runs longer than {step_timeout} seconds is stopped. Run focused tests, not whole suites, and \
never start a watcher, a dev server or an editor.
- Long output is cut in the middle. Read files in parts with `sed -n`, `head` or `grep`.
- Edit files with shell commands (`sed -i`, a heredoc, or a short script).

The issue's images are attached to the task statement below. You cannot open image files from the shell, so read \
what they show before you start.

When your change is complete, submit it by running exactly this command, alone, as the only call of the turn:

echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT

After that you cannot continue working on the task.
"""
STEP_TIMEOUT = 120


def task_rows() -> dict[str, dict[str, Any]]:
    """The SWE-bench Multimodal task rows by instance id."""
    task_rows_fpath = TASK_ROWS_FPATH
    if not task_rows_fpath.is_file():
        raise SystemExit(
            f"SWE-bench Multimodal rows not found: {task_rows_fpath} "
            "(run `python benchmarks/swebench/multimodal/prepare.py`)"
        )
    rows = map(json.loads, task_rows_fpath.read_text().splitlines())
    return {row["instance_id"]: row for row in rows}


def prompt_messages(task_row: dict[str, Any]) -> list[dict[str, Any]]:
    """The system turn and the task's own statement, images included."""
    system = {"role": "system", "content": SYSTEM_PROMPT.format(step_timeout=STEP_TIMEOUT)}
    return [system, *task_row["responses_create_params"]["input"]]


def prefix_row(
    task_row: dict[str, Any], turns: list[dict[str, Any]], target_turn: int, **block: Any
) -> dict[str, Any]:
    """The task row with a `prefix_pass_k` block that hands over at `target_turn` of `turns`.

    `target_turn` one past the last turn (or 1 of none) leaves the target empty: there is nothing captured to replay
    there, only a candidate to run.
    """
    steps = [
        {"turn": index, "content": turn.get("content") or "", "tool_calls": turn.get("tool_calls") or []}
        for index, turn in enumerate(turns, start=1)
    ]
    row = dict(task_row)
    row["responses_create_params"] = {"input": prompt_messages(task_row)}
    row["prefix_pass_k"] = {
        "instance_id": task_row["instance_id"],
        "target_turn": target_turn,
        "n_prefix_turns": target_turn - 1,
        "n_turns": len(steps),
        **block,
        "prefix": steps[: target_turn - 1],
        "target": steps[target_turn - 1] if target_turn <= len(steps) else {},
    }
    return row


def write_capture_rows(output_fpath: Path = CAPTURE_ROWS_FPATH, instances: set[str] | None = None) -> Path:
    rows = [
        prefix_row(task_row, [], 1)
        for instance_id, task_row in task_rows().items()
        if instances is None or instance_id in instances
    ]
    write_rows(rows, Counter(), output_fpath)
    return output_fpath


def captured_turns(stats: dict[str, Any]) -> list[dict[str, Any]]:
    """A capture rollout's turns as the agent kept them in its transcript.

    A turn with no usable call stays (the agent answered it with the tool-call error and went on); a turn the model
    never produced (a context overflow) does not.
    """
    return [
        {"content": turn.get("content") or "", "tool_calls": turn.get("tool_calls") or []}
        for turn in stats.get("candidate_turns") or []
        if not turn.get("context_overflow")
    ]


def rollout_stats(rollout: dict[str, Any]) -> dict[str, Any]:
    metadata = (rollout.get("response") or {}).get("metadata") or {}
    return json.loads(metadata.get("prefix_pass_k") or "{}")


def trial_name(instance_id: str, source_model: str) -> str:
    """A trajectory's name: its task and the model that produced it. A task may have one trial per source model."""
    return f"{instance_id}__{source_model.rsplit('/', 1)[-1]}"


def collect(rollouts_fpath: Path, source_model: str, output_fpath: Path = TRAJECTORIES_FPATH) -> None:
    """Append the resolved, submitted capture rollouts to the trajectory file, one trial per task and source model."""
    known = {trajectory["trial"] for trajectory in load_trajectories(output_fpath)}
    outcomes: Counter = Counter()
    with output_fpath.open("a") as handle:
        for line in rollouts_fpath.read_text().splitlines():
            rollout = json.loads(line)
            stats = rollout_stats(rollout)
            trial = trial_name(rollout["instance_id"], source_model)
            if rollout.get("reward") != 1.0:
                outcomes["unresolved"] += 1
            elif not stats.get("submitted"):
                # Resolved by running out of turns: there is no turn the trajectory itself ends on.
                outcomes["resolved_without_submitting"] += 1
            elif trial in known:
                outcomes["already_collected"] += 1
            else:
                turns = captured_turns(stats)
                handle.write(
                    json.dumps(
                        {
                            "trial": trial,
                            "instance_id": rollout["instance_id"],
                            "source_model": source_model,
                            "turns": turns,
                            # The search for the decisive turn: it lies in (low, high].
                            "low": 0,
                            "high": len(turns),
                        }
                    )
                    + "\n"
                )
                known.add(trial)
                outcomes["collected"] += 1
    print(dict(outcomes), "->", output_fpath)


def load_trajectories(fpath: Path = TRAJECTORIES_FPATH) -> list[dict[str, Any]]:
    if not fpath.is_file():
        return []
    return [json.loads(line) for line in fpath.read_text().splitlines() if line.strip()]


def save_trajectories(trajectories: list[dict[str, Any]], fpath: Path) -> None:
    fpath.write_text("".join(json.dumps(trajectory) + "\n" for trajectory in trajectories))


def probe_turn(trajectory: dict[str, Any]) -> int | None:
    """The turn to test next, or None once the decisive turn is pinned."""
    low, high = trajectory["low"], trajectory["high"]
    return None if high - low <= 1 else (low + high) // 2


def trajectory_row(
    task_row: dict[str, Any], trajectory: dict[str, Any], target_turn: int, **block: Any
) -> dict[str, Any]:
    """A row that hands over at `target_turn` of a collected trajectory, naming its trial and source model."""
    return prefix_row(
        task_row,
        trajectory["turns"],
        target_turn,
        trial=trajectory["trial"],
        source_model=trajectory["source_model"],
        **block,
    )


def write_probe_rows(output_fpath: Path = PROBE_ROWS_FPATH, trajectories_fpath: Path = TRAJECTORIES_FPATH) -> Path:
    """One gold-check row per unfinished trajectory: replay turns 1..probe, nothing after.

    A rollout names its task and the index of the row it ran, not the trial, and a task may have several trials.
    Each trajectory therefore records the round's probe as `probing`: the turn under test and its row's index.
    """
    tasks = task_rows()
    trajectories = load_trajectories(trajectories_fpath)
    rows = []
    for trajectory in trajectories:
        turn = probe_turn(trajectory)
        trajectory.pop("probing", None)
        if turn is not None:
            trajectory["probing"] = {"turn": turn, "row": len(rows)}
            rows.append(trajectory_row(tasks[trajectory["instance_id"]], trajectory, turn, probe_turn=turn))
    write_rows(rows, Counter(), output_fpath)
    save_trajectories(trajectories, trajectories_fpath)
    return output_fpath


def narrow(rollouts_fpath: Path, trajectories_fpath: Path = TRAJECTORIES_FPATH) -> None:
    """Fold one round of probe results into the search state.

    A probe that resolves moves `high` down to it, one that does not moves `low` up. A masked or ungraded rollout
    says nothing and leaves the trajectory for the next round. Each result is read once: the round's `probing`
    mark is cleared as it is used, so reading the same file again changes nothing.
    """
    resolved = {}
    for line in rollouts_fpath.read_text().splitlines():
        rollout = json.loads(line)
        if rollout.get("reward") is not None and not rollout.get("mask_sample"):
            resolved[rollout["_ng_task_index"]] = (rollout["instance_id"], rollout["reward"] == 1.0)
    trajectories = load_trajectories(trajectories_fpath)
    read = 0
    for trajectory in trajectories:
        probing = trajectory.get("probing")
        if probing is None or probing["row"] not in resolved:
            continue
        instance_id, passed = resolved[probing["row"]]
        if instance_id != trajectory["instance_id"]:
            raise SystemExit(
                f"{rollouts_fpath} is not a run of the current probe rows: row {probing['row']} is {instance_id}"
            )
        trajectory["high" if passed else "low"] = trajectory.pop("probing")["turn"]
        read += 1
    save_trajectories(trajectories, trajectories_fpath)
    left = sum(probe_turn(trajectory) is not None for trajectory in trajectories)
    print(f"{read} probes read; {left} of {len(trajectories)} trajectories still open")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    rows = commands.add_parser("rows", help="write the empty-prefix capture rows")
    rows.add_argument("--instances", type=Path, help="a file of instance ids, one per line; default every task")
    collect_parser = commands.add_parser("collect", help="collect resolved capture rollouts")
    collect_parser.add_argument("rollouts", type=Path)
    collect_parser.add_argument("--source-model", required=True)
    commands.add_parser("probe", help="write the next round of decisive-turn probe rows")
    narrow_parser = commands.add_parser("narrow", help="read a round of probe results")
    narrow_parser.add_argument("rollouts", type=Path)
    args = parser.parse_args()
    if args.command == "rows":
        instances = set(args.instances.read_text().split()) if args.instances else None
        print(write_capture_rows(instances=instances))
    elif args.command == "collect":
        collect(args.rollouts, args.source_model)
    elif args.command == "probe":
        print(write_probe_rows())
    else:
        narrow(args.rollouts)


if __name__ == "__main__":
    main()
