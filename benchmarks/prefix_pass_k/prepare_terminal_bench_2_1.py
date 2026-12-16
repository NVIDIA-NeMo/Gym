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
"""Prepare prefix pass@K rows for Terminal-Bench 2.1 (fence wire, D2 points).

A row is a POINT: one step of a GLM-5.3 trajectory, captured by Gym's
mini_swe_agent_sandboxed_agent in function-calling mode, at which a set of the
task's tests first passes and stays passing (the D2 set: 87 points over 65
tasks, one trajectory per task). A rollout replays steps 1..T-1 and the
candidate produces T onward; it passes when every test in the row's
`target_tests` and `no_break_tests` passes. A task can have several points, so
score per task (score_terminal_bench.py), not per row.

Reads the Terminal-Bench inputs, which live outside the repo (terminal-bench.md,
"Inputs"):

    PREFIX_PASS_K_TB_ROOT=/path/to/prefix-pass-k-tb-inputs python -m benchmarks.prefix_pass_k.prepare_terminal_bench_2_1

The point set is v3 by default: the inputs' points with the edits in
`data/terminal_bench_points_v3.json` applied (points the 8-repeat screen
flagged, dropped or moved). `PREFIX_PASS_K_TB_POINTS=v2` builds the inputs'
points unchanged, as the reference's v2 runs used them.

Each row's prefix goes to its own file beside the rows
(`data/prefix_pass_k_terminal_bench_2_1_benchmark_prefixes/`), named in the
row's `agent_context`, as for the other arms. The rows carry absolute
`task_folder` paths into the inputs, so build them where the resources server
runs.
"""

import gzip
import json
import os
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from benchmarks.prefix_pass_k.prepare import DATA_DIR, write_rows


OUTPUT_FPATH = DATA_DIR / "prefix_pass_k_terminal_bench_2_1_benchmark.jsonl"
DEFAULT_TB_ROOT = Path.home() / "prefix-pass-k" / "prefix-pass-k-tb-inputs"
POINTS_V3_FPATH = DATA_DIR / "terminal_bench_points_v3.json"
BENCHMARK = "terminal_bench_2_1"

# mini-swe-agent's submission: a command echoing it ends the episode, so the
# harness never ran it as an action of the trajectory.
SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

# The reference's verifier timeout: the task's [verifier] timeout_sec, at least
# 180 s and at most 12000 s.
VERIFIER_TIMEOUT_FLOOR_S = 180
VERIFIER_TIMEOUT_CAP_S = 12000


def point_id(point: Dict[str, Any]) -> str:
    return f"{point['task_id']}@t{point['turn']}"


def select_points(points: List[Dict[str, Any]], benchmark: str, point_set: str) -> List[Dict[str, Any]]:
    """The points to build: "v2" is the inputs' set as is; "v3" applies the
    drops and moves in POINTS_V3_FPATH's `benchmark` section. A moved point keeps its target and
    no-break tests; only the turn the candidate takes over at changes."""
    if point_set == "v2":
        return points
    if point_set != "v3":
        raise SystemExit(f"unknown point set {point_set!r} (PREFIX_PASS_K_TB_POINTS: v3 or v2)")
    edits = json.loads(POINTS_V3_FPATH.read_text())[benchmark]
    drop, move = edits.get("drop", {}), edits.get("move", {})
    unknown = (set(drop) | set(move)) - {point_id(p) for p in points}
    if unknown:
        raise SystemExit(f"{POINTS_V3_FPATH.name} names points the inputs do not have: {sorted(unknown)}")
    return [
        point | {"turn": move[point_id(point)]["turn"]} if point_id(point) in move else point
        for point in points
        if point_id(point) not in drop
    ]


def chat_messages(traj: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[int, int]]:
    """The trajectory as the chat transcript the reference candidates read, and the
    index in it of each turn's assistant message (turns are 1-based).

    The system prompt, the task, then per model response: the assistant message
    (its text, and its tool calls verbatim) and the tool message answering each
    call. Format-error turns keep their assistant message and nothing after it:
    the reference rebuilt the transcript from the responses and their tool
    outputs only, so the harness's format-error reply never appeared in it.
    """
    msgs = traj["messages"]
    out: List[Dict[str, Any]] = [
        {"role": "system", "content": msgs[0]["content"]},
        {"role": "user", "content": msgs[1]["content"]},
    ]
    outputs = {m.get("call_id"): m.get("output") for m in msgs if m.get("type") == "function_call_output"}
    index: Dict[int, int] = {}
    turn = 0
    for m in msgs:
        if m.get("object") != "response":
            continue
        turn += 1
        text, calls = [], []
        for item in m.get("output") or []:
            if item.get("type") == "message":
                for part in item.get("content") or []:
                    if isinstance(part, dict) and part.get("text"):
                        text.append(part["text"])
            elif item.get("type") == "function_call":
                calls.append(
                    {
                        "id": item.get("call_id"),
                        "type": "function",
                        "function": {"name": item.get("name"), "arguments": item.get("arguments")},
                    }
                )
        message: Dict[str, Any] = {"role": "assistant", "content": "\n".join(text)}
        if calls:
            message["tool_calls"] = calls
        index[turn] = len(out)
        out.append(message)
        for call in calls:
            if call["id"] in outputs:
                out.append({"role": "tool", "tool_call_id": call["id"], "content": outputs[call["id"]]})
    return out, index


def executed_commands(traj: Dict[str, Any]) -> Dict[int, List[Dict[str, str]]]:
    """Per turn, the commands the harness ran, as {"call_id", "command"}: a call
    it answered, other than the submission."""
    answered = {m.get("call_id") for m in traj["messages"] if m.get("type") == "function_call_output"}
    out: Dict[int, List[Dict[str, str]]] = {}
    turn = 0
    for m in traj["messages"]:
        if m.get("object") != "response":
            continue
        turn += 1
        actions = (m.get("extra") or {}).get("actions") or []
        out[turn] = [
            {"call_id": action.get("tool_call_id"), "command": action["command"]}
            for action in actions
            if action.get("tool_call_id") in answered and SUBMIT_SENTINEL not in action["command"]
        ]
    return out


def step(
    messages: List[Dict[str, Any]], index: Dict[int, int], commands: Dict[int, list], turn: int
) -> Dict[str, Any]:
    """One captured turn, replayable either way (the agent's `prefix_transcript`)."""
    end = index.get(turn + 1, len(messages))
    captured = messages[index[turn] : end]
    assistant = captured[0]
    tool_calls = assistant.get("tool_calls") or []
    observations = {m["tool_call_id"]: m["content"] for m in captured[1:]}
    entry: Dict[str, Any] = {
        "turn": turn,
        # prefix_transcript: captured
        "captured_messages": captured,
        "commands": commands[turn],
        # prefix_transcript: live
        "tool_calls": tool_calls,
        "action": commands[turn][0]["command"] if commands[turn] else None,
        "content": assistant.get("content") or "",
    }
    if tool_calls:
        entry["captured_observations"] = [observations.get(call["id"], "") for call in tool_calls]
    return entry


def task_settings(task_dir: Path) -> Dict[str, Any]:
    """Per-task sandbox limits and verifier timeout, as task.toml declares them."""
    toml = tomllib.loads((task_dir / "task.toml").read_text())
    environment, verifier = toml.get("environment") or {}, toml.get("verifier") or {}
    declared = float(verifier.get("timeout_sec", 600))
    return {
        "task_name": toml["task"]["name"],
        "sandbox_resources": {
            "cpu": environment.get("cpus", 1),
            "memory_mib": environment.get("memory_mb", 2048),
            "disk_gib": max(1, int(environment.get("storage_mb", 10240)) // 1024),
        },
        "verifier_timeout_s": max(VERIFIER_TIMEOUT_FLOOR_S, min(declared, VERIFIER_TIMEOUT_CAP_S)),
    }


def build(tb_root: Path, output_fpath: Path, point_set: str = "v3") -> None:
    root = tb_root / BENCHMARK
    if not root.is_dir():
        raise SystemExit(f"Terminal-Bench inputs not found: {root} (set PREFIX_PASS_K_TB_ROOT; see terminal-bench.md)")
    spec = json.loads((root / "points_d2.json").read_text())
    images = json.loads((root / "images.json").read_text())
    rows = []
    for point in select_points(spec["points"], BENCHMARK, point_set):
        task_id, turn = point["task_id"], point["turn"]
        with gzip.open(root / point["run"] / "agent.traj.json.gz", "rt") as handle:
            traj = json.load(handle)
        messages, index = chat_messages(traj)
        commands = executed_commands(traj)
        if set(index) != set(commands) or turn not in index:
            raise SystemExit(f"{point['run']}: turn {turn} is not a captured turn of the trajectory")
        prefix = [step(messages, index, commands, t) for t in range(1, turn)]
        task_dir = (root / "tasks" / task_id).resolve()
        rows.append(
            {
                "responses_create_params": {"input": messages[:2]},
                **task_settings(task_dir),
                "docker_image": images[task_id],
                "task_folder": str(task_dir),
                "target_tests": point["target_tests"],
                "no_break_tests": point["no_break_tests"],
                "prefix_pass_k": {
                    "benchmark": "terminal-bench-2.1",
                    "point_set": point_set,
                    "task_id": task_id,
                    "trial": point["run"],
                    "point": point_id(point | {"turn": turn}),
                    "target_turn": turn,
                    "n_turns": len(index),
                    "n_prefix_turns": len(prefix),
                    "n_prefix_actions": sum(len(s["commands"]) for s in prefix),
                    "is_D1": point.get("is_D1"),
                    "prefix": prefix,
                    "target": step(messages, index, commands, turn),
                },
            }
        )
    output_fpath.parent.mkdir(parents=True, exist_ok=True)
    write_rows(rows, Counter(), output_fpath)
    print(f"{len({r['prefix_pass_k']['task_id'] for r in rows})} tasks, point set {point_set}")


def prepare() -> Path:
    """Gym entry point (`gym eval prepare`): build the rows, return their path."""
    tb_root = Path(os.environ.get("PREFIX_PASS_K_TB_ROOT", DEFAULT_TB_ROOT)).expanduser()
    output = Path(os.environ.get("PREFIX_PASS_K_OUTPUT", OUTPUT_FPATH))
    build(tb_root, output, os.environ.get("PREFIX_PASS_K_TB_POINTS", "v3"))
    return output


if __name__ == "__main__":
    print(prepare())
