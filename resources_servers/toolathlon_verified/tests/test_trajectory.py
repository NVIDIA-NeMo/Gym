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

from typing import Any

import pytest

from nemo_gym.core import NeMoGymResponse
from resources_servers.toolathlon_verified.trajectory import agent_status, trajectory_log


def response(output: list[dict[str, Any]], **update: Any) -> NeMoGymResponse:
    return NeMoGymResponse.model_validate(
        {
            "id": "response-1",
            "object": "response",
            "created_at": 0,
            "model": "policy_model",
            "output": output,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
        | update
    )


def message(text: str) -> dict[str, Any]:
    return {
        "id": "message-1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def call(name: str, call_id: str, arguments: str = "{}") -> dict[str, Any]:
    return {"type": "function_call", "id": f"fc-{call_id}", "call_id": call_id, "name": name, "arguments": arguments}


def output(call_id: str, text: str = "ok") -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": text}


REASONING = {"type": "reasoning", "id": "reasoning-1", "summary": []}


@pytest.mark.parametrize(
    ("items", "update", "expected"),
    [
        ([message("Done.")], {}, "success"),
        ([call("filesystem_read_file", "1"), output("1"), REASONING, message("Done.")], {}, "success"),
        ([call("local_claim_done", "1"), output("1")], {}, "success"),
        (
            [
                message("Finishing."),
                call("filesystem_read_file", "1"),
                call("local_claim_done", "2"),
                output("1"),
                output("2"),
            ],
            {},
            "success",
        ),
        ([call("filesystem_read_file", "1"), output("1")], {}, "max_turns_reached"),
        (
            [call("local_claim_done", "1"), output("1"), call("filesystem_read_file", "2"), output("2")],
            {},
            "max_turns_reached",
        ),
        (
            [message("Cut off")],
            {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
            "max_turns_reached",
        ),
        ([message("Done.")], {"status": "failed"}, "failed"),
        ([message("Done.")], {"error": {"code": "server_error", "message": "boom"}}, "failed"),
        ([], {}, "failed"),
        ([REASONING], {}, "failed"),
    ],
)
def test_agent_status_follows_how_the_last_model_reply_ended(items, update, expected) -> None:
    assert agent_status(response(items, **update)) == expected


def test_the_trajectory_log_groups_each_model_reply_with_its_tool_calls_and_results() -> None:
    items = [
        message("Reading."),
        call("filesystem_read_file", "1", '{"path": "a.txt"}'),
        call("filesystem_read_file", "2", '{"path": "b.txt"}'),
        output("1", "alpha"),
        output("2", "beta"),
        REASONING,
        message("Both "),
        message("read."),
    ]
    log = trajectory_log("Read the files.", response(items), status="success")
    assert log["status"] == "success" and log["config"] == {}
    assert log["key_stats"] == {"tool_calls": 2, "total_messages": 5}
    assert log["messages"] == [
        {"role": "user", "content": "Read the files."},
        {
            "role": "assistant",
            "content": "Reading.",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "filesystem_read_file", "arguments": '{"path": "a.txt"}'},
                },
                {
                    "id": "2",
                    "type": "function",
                    "function": {"name": "filesystem_read_file", "arguments": '{"path": "b.txt"}'},
                },
            ],
        },
        {"role": "tool", "content": "alpha", "tool_call_id": "1"},
        {"role": "tool", "content": "beta", "tool_call_id": "2"},
        {"role": "assistant", "content": "Both read."},
    ]


def test_a_reply_that_only_calls_tools_becomes_an_assistant_message_with_empty_content() -> None:
    log = trajectory_log("Go.", response([call("local_claim_done", "1"), output("1")]), status="success")
    assert log["messages"][1]["content"] == "" and log["messages"][1]["tool_calls"][0]["id"] == "1"
