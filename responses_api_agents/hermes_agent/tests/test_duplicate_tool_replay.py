# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import shlex

import pytest

from responses_api_agents.hermes_agent.tests.test_sandbox_runner import _completion, _ModelServer, _payload, _run
from responses_api_agents.hermes_agent.tests.test_tool_name_replay import (
    _export_response,
    _run_vanilla,
    _select_worker_samples,
)


@pytest.mark.parametrize("reserialized", [False, True])
@pytest.mark.parametrize("provider_ids", [False, True])
def test_identical_calls_collapse_exactly_as_pinned_hermes(tmp_path, reserialized, provider_ids):
    marker = tmp_path / "executions.txt"
    arguments = {"command": f"printf x >> {shlex.quote(str(marker))}", "timeout": 10}
    source_ids = ("chatcmpl-tool-a", "chatcmpl-tool-b") if provider_ids else ("call-first", "call-second")
    calls = [
        {"id": call_id, "type": "function", "function": {"name": "terminal", "arguments": json.dumps(arguments)}}
        for call_id in source_ids
    ]
    if reserialized:
        calls[1]["function"]["arguments"] = json.dumps(dict(reversed(list(arguments.items()))), separators=(",", ":"))
    first = _completion(
        {
            "content": None,
            "tool_calls": calls,
            "prompt_token_ids": [21],
            "generation_token_ids": [22, 23],
            "generation_log_probs": [-0.1, -0.2],
        }
    ) | {"id": "sample-duplicate"}
    final = _completion({"content": "done"}) | {"id": "sample-final"}
    histories = []
    for run in (_run_vanilla, _run):
        with _ModelServer([first, final]) as model:
            output = run(_payload(model.base_url, max_turns=3), tmp_path)
        assert marker.read_text() == "x"
        marker.unlink()
        assert output["result"]["completed"]
        assert len(model.requests) == 2
        histories.append([request["messages"] for request in model.requests])
    assert histories[0] == histories[1]
    assistant = next(message for message in histories[1][1] if message.get("tool_calls"))
    assert len(assistant["tool_calls"]) == 1
    retained_id = assistant["tool_calls"][0]["id"]
    if provider_ids:
        assert retained_id != source_ids[0]
    else:
        assert retained_id == source_ids[0]
    results = [message for message in histories[1][1] if message.get("role") == "tool"]
    assert [message["tool_call_id"] for message in results] == [retained_id]
    saved = next(message for message in output["result"]["messages"] if message.get("tool_calls"))
    assert len(saved["tool_calls"]) == 1
    assert not any(key in saved for key in ("generation_token_ids", "generation_log_probs"))
    sample = output["result"]["sampled_responses"][0]
    assert sample["sampled_message"]["tool_calls"] == calls
    assert sample["training"]["generation_token_ids"] == [22, 23]
    assert sample["training"]["generation_log_probs"] == [-0.1, -0.2]
    assert sample["history_tool_call_indices"] == [[0]]
    assert sample["contributed_to_history"]
    assert sample["tool_calls_rewritten"]
    response = _export_response(output["result"])
    assert len([item for item in response.output if item.type == "function_call"]) == 1
    assert len([item for item in response.output if item.type == "function_call_output"]) == 1
    selected, _ = _select_worker_samples(output, [first, final])
    assert len(selected[0].output_items) == 2
