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
"""Turn a Gym rollout into the trajectory log a Toolathlon task's evaluation script reads.

A task's evaluation script receives ``--res_log_file``: a JSON object whose ``status`` says how the agent
ended and whose ``messages`` hold the conversation as chat messages. Most scripts only check the workspace
and the external accounts; some read the final answer or the tool calls from ``messages``.
"""

from typing import Any

from nemo_gym.core import NeMoGymResponse


CLAIM_DONE_TOOL = "local_claim_done"
STATUS_SUCCESS = "success"
STATUS_MAX_TURNS = "max_turns_reached"
STATUS_FAILED = "failed"


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts = [getattr(part, "text", None) or (part.get("text") if isinstance(part, dict) else None) for part in content]
    return "".join(part for part in parts if part)


def agent_status(response: NeMoGymResponse) -> str:
    """How the agent ended, in the upstream harness's terms.

    The agent ended the task itself when its last model reply called no tool, or called ``local_claim_done``.
    A rollout that ends on any other tool call ran out of steps, and one whose reply was cut off or failed
    did not end the task.
    """
    if response.status == "failed" or response.error is not None:
        return STATUS_FAILED
    if response.status == "incomplete" or response.incomplete_details:
        return STATUS_MAX_TURNS
    # Walk back over the final model reply: everything after the last tool output.
    final_reply: list[Any] = []
    for item in reversed(response.output):
        if item.type == "function_call_output":
            if final_reply:
                break
            continue
        if item.type in ("function_call", "message"):
            final_reply.append(item)
    if not final_reply:
        return STATUS_FAILED
    calls = [item for item in final_reply if item.type == "function_call"]
    if not calls or any(call.name == CLAIM_DONE_TOOL for call in calls):
        return STATUS_SUCCESS
    return STATUS_MAX_TURNS


def trajectory_log(task_prompt: str, response: NeMoGymResponse, *, status: str) -> dict[str, Any]:
    """The ``traj_log.json`` object for one rollout. The evaluator overwrites ``config`` with its own."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": task_prompt}]
    assistant: dict[str, Any] | None = None
    for item in response.output:
        if item.type == "message" and getattr(item, "role", None) == "assistant":
            if assistant is None or assistant.get("tool_calls"):
                assistant = {"role": "assistant", "content": ""}
                messages.append(assistant)
            assistant["content"] += _text(item.content)
        elif item.type == "function_call":
            if assistant is None:
                assistant = {"role": "assistant", "content": ""}
                messages.append(assistant)
            assistant.setdefault("tool_calls", []).append(
                {
                    "id": item.call_id,
                    "type": "function",
                    "function": {"name": item.name, "arguments": item.arguments},
                }
            )
        elif item.type == "function_call_output":
            messages.append({"role": "tool", "content": _text(item.output), "tool_call_id": item.call_id})
            assistant = None
    tool_calls = sum(len(message.get("tool_calls", [])) for message in messages)
    return {
        "config": {},
        "status": status,
        "messages": messages,
        "key_stats": {"tool_calls": tool_calls, "total_messages": len(messages)},
    }
