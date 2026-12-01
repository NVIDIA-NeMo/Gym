# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import shlex

import pytest

from responses_api_agents.hermes_agent.tests.test_sandbox_runner import _completion, _ModelServer, _payload, _run


@pytest.mark.parametrize("reserialized", [False, True])
def test_identical_calls_keep_each_requested_action_and_replay_binding(tmp_path, reserialized):
    marker = tmp_path / "executions.txt"
    arguments = {"command": f"printf x >> {shlex.quote(str(marker))}"}
    calls = [
        {"id": call_id, "type": "function", "function": {"name": "terminal", "arguments": json.dumps(arguments)}}
        for call_id in ("call-first", "call-second")
    ]
    if reserialized:
        calls[1]["function"]["arguments"] = json.dumps(arguments, separators=(",", ":"))
    first = _completion(
        {
            "content": None,
            "tool_calls": calls,
            "prompt_token_ids": [21],
            "generation_token_ids": [22, 23],
            "generation_log_probs": [-0.1, -0.2],
        }
    )
    with _ModelServer([first, _completion({"content": "done"})]) as model:
        output = _run(_payload(model.base_url, max_turns=3), tmp_path)

    assert marker.read_text() == "xx"
    assert output["result"]["completed"]
    assert len(model.requests) == 2
    assistant = next(message for message in model.requests[1]["messages"] if message.get("tool_calls"))
    assert [call["id"] for call in assistant["tool_calls"]] == ["call-first", "call-second"]
    assert all(json.loads(call["function"]["arguments"]) == arguments for call in assistant["tool_calls"])
    results = [message for message in model.requests[1]["messages"] if message.get("role") == "tool"]
    assert [message["tool_call_id"] for message in results] == ["call-first", "call-second"]
    saved = next(message for message in output["result"]["messages"] if message.get("tool_calls"))
    assert [call["id"] for call in saved["tool_calls"]] == ["call-first", "call-second"]
    assert saved["generation_token_ids"] == [22, 23]
    assert saved["generation_log_probs"] == [-0.1, -0.2]
