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
"""Row construction shared by the Terminal-Bench prefix pass@K arms (prepare_terminal_bench_2_1.py,
prepare_terminal_bench_4_1.py).

A row is a POINT: one step T of a captured mini-swe-agent trajectory (function-calling mode) at which a set of the
task's tests first passes. These helpers apply a point set's edits to the inputs' points and turn a trajectory into
the transcript, the replayable steps 1..T-1 and the target step T that the row's `prefix_pass_k` block carries.
"""

import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


# mini-swe-agent's submission: a command echoing it ends the episode, so the
# harness never ran it as an action of the trajectory.
SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def point_id(point: Dict[str, Any]) -> str:
    return f"{point['task_id']}@t{point['turn']}"


def apply_point_edits(points: List[Dict[str, Any]], edits: Dict[str, Any], source: str) -> List[Dict[str, Any]]:
    """The points with a point set's edits applied (`source` names the edits' file in errors).

    `drop` removes points; `move` changes the turn the candidate takes over at, keeping the tests; `tests`
    replaces each named point's `target_tests` and `no_break_tests`. Every edit must name a point of `points`.
    """
    drop, move, tests = edits.get("drop", {}), edits.get("move", {}), edits.get("tests", {})
    unknown = (set(drop) | set(move) | set(tests)) - {point_id(p) for p in points}
    if unknown:
        raise SystemExit(f"{source} names points the inputs do not have: {sorted(unknown)}")
    out = []
    for point in points:
        key = point_id(point)
        if key in drop:
            continue
        if key in tests:
            point = point | {name: tests[key][name] for name in ("target_tests", "no_break_tests")}
        if key in move:
            point = point | {"turn": move[key]["turn"]}
        out.append(point)
    return out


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


def prefix_block(
    point: Dict[str, Any], traj_fpath: Path, **fields: Any
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The row's model input (the system prompt and the task) and its `prefix_pass_k` block for a point of the
    trajectory at `traj_fpath`: the replayed steps 1..T-1 and the target step T, after `fields` (the benchmark,
    the point set)."""
    turn = point["turn"]
    with gzip.open(traj_fpath, "rt") as handle:
        traj = json.load(handle)
    messages, index = chat_messages(traj)
    commands = executed_commands(traj)
    if set(index) != set(commands) or turn not in index:
        raise SystemExit(f"{point['run']}: turn {turn} is not a captured turn of the trajectory")
    prefix = [step(messages, index, commands, t) for t in range(1, turn)]
    return messages[:2], {
        **fields,
        "task_id": point["task_id"],
        "trial": point["run"],
        "point": point_id(point),
        "target_turn": turn,
        "n_turns": len(index),
        "n_prefix_turns": len(prefix),
        "n_prefix_actions": sum(len(s["commands"]) for s in prefix),
        "is_D1": point.get("is_D1"),
        "prefix": prefix,
        "target": step(messages, index, commands, turn),
    }
