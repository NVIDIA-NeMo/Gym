# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import shlex

import pytest

from responses_api_agents.hermes_agent.tests.test_sandbox_runner import _completion, _ModelServer, _payload, _run


@pytest.mark.parametrize("emitted_name", ["termnal", "TERMINAL"])
def test_repaired_tool_executes_without_rewriting_model_history(tmp_path, emitted_name):
    marker = tmp_path / "executed.txt"
    arguments = json.dumps({"command": f"printf repaired > {shlex.quote(str(marker))}"})
    call = {"id": "call-repair", "type": "function", "function": {"name": emitted_name, "arguments": arguments}}
    first = _completion(
        {
            "content": None,
            "tool_calls": [call],
            "prompt_token_ids": [11, 12],
            "generation_token_ids": [13],
            "generation_log_probs": [-0.25],
        }
    )
    with _ModelServer([first, _completion({"content": "done"})]) as model:
        output = _run(_payload(model.base_url, max_turns=3), tmp_path)

    assert marker.read_text() == "repaired"
    assert output["result"]["completed"]
    assert len(model.requests) == 2
    assistant = next(message for message in model.requests[1]["messages"] if message.get("tool_calls"))
    assert assistant["tool_calls"][0]["function"]["name"] == emitted_name
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == json.loads(arguments)
    assert assistant["tool_calls"][0]["id"] == call["id"]
    assert any(message.get("tool_call_id") == call["id"] for message in model.requests[1]["messages"])
    saved = next(message for message in output["result"]["messages"] if message.get("tool_calls"))
    assert saved["tool_calls"][0]["function"]["name"] == emitted_name
    assert json.loads(saved["tool_calls"][0]["function"]["arguments"]) == json.loads(arguments)
    assert saved["prompt_token_ids"] == [11, 12]
    assert saved["generation_token_ids"] == [13]
    assert saved["generation_log_probs"] == [-0.25]
