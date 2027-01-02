# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import shlex
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.rollouts import enrich_run_result
from nemo_gym.trajectory import ToolCallObservation
from responses_api_agents.hermes_agent.app import HermesAgent, HermesAgentConfig
from responses_api_agents.hermes_agent.runtime import host_python
from responses_api_agents.hermes_agent.tests.test_sandbox_runner import _completion, _ModelServer, _payload, _run


pytestmark = pytest.mark.usefixtures("isolated_working_directory")


def _run_vanilla(payload: dict, session: Path) -> dict:
    """Use the pinned worker with Gym's model-response hooks disabled, retaining identical runtime settings."""
    input_path, output_path = session / "vanilla-input.json", session / "vanilla-output.json"
    input_path.write_text(json.dumps(payload))
    probe = """
import pathlib, sys
sys.path.insert(0, sys.argv[1])
import model_kwargs
class RuntimeChildren(list):
    pass
def configure_runtime(agent, **kwargs):
    agent._disable_streaming = agent._disable_streaming_seed = True
    children = RuntimeChildren(agent._active_children)
    children._gym_prepare_child = configure_runtime
    agent._active_children = children
model_kwargs.configure_model_calls = configure_runtime
import sandbox_runner
raise SystemExit(sandbox_runner._run_worker(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])))
"""
    completed = subprocess.run(
        [str(host_python()), "-I", "-c", probe, str(Path(__file__).parents[1]), str(input_path), str(output_path)],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(output_path.read_text())


def _adapter() -> HermesAgent:
    return HermesAgent(
        config=HermesAgentConfig(
            host="127.0.0.1",
            port=0,
            name="hermes",
            entrypoint="app.py",
            model_server={"type": "responses_api_models", "name": "model"},
            resources_server={"type": "resources_servers", "name": "resources"},
        ),
        server_client=MagicMock(spec=ServerClient),
    )


def _export_response(result: dict) -> NeMoGymResponse:
    return _adapter()._response_from_result(
        body=NeMoGymResponseCreateParamsNonStreaming(input=[]), result=result, model_name="model", n_input=1
    )


def test_inline_tokens_survive_before_and_after_a_repaired_tool_turn(monkeypatch):
    agent = _adapter()
    agent.config.enabled_toolsets = ["terminal"]
    agent.config.terminal_backend = "local"
    agent.config.max_turns = 5
    agent.server_client.global_config_dict = {
        "model": {"responses_api_models": {"vllm_model": {"return_token_id_information": True}}}
    }
    replies = []
    for index, name in enumerate(("terminal", "termnal", "terminal", None), start=1):
        message = {
            "content": "done" if name is None else None,
            "prompt_token_ids": [10] + list(range(1, index)),
            "generation_token_ids": [index],
            "generation_log_probs": [-0.125 * index],
        }
        if name is not None:
            message["tool_calls"] = [
                {
                    "id": f"call-{index}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps({"command": f"printf {index}"})},
                }
            ]
        replies.append(_completion(message))
    with _ModelServer(replies) as model:
        monkeypatch.setattr(HermesAgent, "resolve_model_base_url", lambda *args, **kwargs: model.base_url)
        with TestClient(agent.setup_webserver()) as client:
            response = client.post("/v1/responses", json={"input": "Run the tools and finish."})
        assert response.status_code == 200, response.text
        assert len(model.requests) == 4
    # Verify both sides of the skipped turn: the worker must render the full repaired history on request 3,
    # then it can splice from the newly sampled turn on request 4. The exported trajectory keeps turn 1 below.
    before, repaired, resumed = (request["messages"] for request in model.requests[1:])
    assert next(m for m in before if m["role"] == "assistant")["generation_token_ids"] == [1]
    assert [m["role"] for m in repaired[-4:]] == ["assistant", "tool", "assistant", "tool"]
    assert [m["tool_calls"][0]["id"] for m in repaired[-4::2]] == ["call-1", "call-2"]
    assert [m["tool_call_id"] for m in repaired[-3::2]] == ["call-1", "call-2"]
    assert not any("prompt_token_ids" in m for m in repaired)
    assert [m["generation_token_ids"] for m in resumed if "prompt_token_ids" in m] == [[3]]
    items = response.json()["output"]
    assert [item["name"] for item in items if item["type"] == "function_call"] == ["terminal"] * 3
    turns = [item for item in items if item["type"] == "message"]
    assert [t["generation_token_ids"] for t in turns] == [[1], [], [3], [4]]
    assert [t["generation_log_probs"] for t in turns] == [[-0.125], [], [-0.375], [-0.5]]


@pytest.mark.parametrize("emitted_name", ["termnal", "TERMINAL"])
def test_repaired_tool_matches_pinned_history_without_misattributed_tokens(tmp_path, emitted_name):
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
    first["id"] = "sample-repair"
    final = _completion({"content": "done"})
    final["id"] = "sample-final"
    histories = []
    for run in (_run_vanilla, _run):
        with _ModelServer([first, final]) as model:
            output = run(_payload(model.base_url, max_turns=3), tmp_path)
        assert marker.read_text() == "repaired"
        marker.unlink()
        assert output["result"]["completed"]
        assert len(model.requests) == 2
        histories.append([request["messages"] for request in model.requests])
    assert histories[0] == histories[1]
    assistant = next(row for row in histories[1][1] if row.get("tool_calls"))
    assert assistant["tool_calls"][0]["function"]["name"] == "terminal"
    assert assistant["tool_calls"][0]["id"] == call["id"]
    assert [row["tool_call_id"] for row in histories[1][1] if row.get("role") == "tool"] == [call["id"]]
    saved = next(message for message in output["result"]["messages"] if message.get("tool_calls"))
    assert saved["tool_calls"][0]["function"]["name"] == "terminal"
    assert not any(key in saved for key in ("prompt_token_ids", "generation_token_ids", "generation_log_probs"))
    response = _export_response(output["result"])
    calls = [item for item in response.output if item.type == "function_call"]
    assert [item.name for item in calls] == ["terminal"]
    assert all(not item.generation_token_ids for item in response.output if item.type == "message")


@pytest.mark.parametrize(
    "source_ids,first_name,retain_tokens,content",
    [
        (("chatcmpl-tool-a", "chatcmpl-tool-b"), "terminal", False, None),
        (("chatcmpl-tool-a", "chatcmpl-tool-b"), "terminal", True, None),
        (("chatcmpl-tool-a", "chatcmpl-tool-b"), "terminal", True, "[memory]"),
        (("chatcmpl-tool-a", "chatcmpl-tool-b"), "terminal", True, "  Calling tools.  "),
        (("chatcmpl-tool-a", "chatcmpl-tool-b"), "terminal", True, "Calling tools."),
        (("chatcmpl-tool-a", "chatcmpl-tool-b"), "termnal", True, None),
        (("same", "same"), "termnal", True, None),
    ],
)
def test_repaired_parallel_calls_keep_upstream_aliases_and_duplicate_id_repair(
    tmp_path, source_ids, first_name, retain_tokens, content
):
    calls = [
        {
            "id": source_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps({"command": f"printf {index}"})},
        }
        for index, (source_id, name) in enumerate(zip(source_ids, (first_name, "terminal"), strict=True))
    ]
    tokens = {"prompt_token_ids": [30], "generation_token_ids": [31, 32], "generation_log_probs": [-0.1, -0.2]}
    first = _completion({"content": content, "tool_calls": calls, **tokens})
    first["id"] = "sample-batch"
    final = _completion({"content": "done"})
    final["id"] = "sample-final"
    histories = []
    for run in (_run_vanilla, _run):
        with _ModelServer([first, final]) as model:
            output = run(
                _payload(model.base_url, max_turns=3, retain_inline_tokens_on_tool_id_change=retain_tokens), tmp_path
            )
        assert output["result"]["completed"]
        assert len(model.requests) == 2
        histories.append([request["messages"] for request in model.requests])
    expect_tokens = first_name == "terminal" and retain_tokens and content in (None, "Calling tools.")
    if expect_tokens:
        # Gym echoes the original model tokens alongside the retained tool calls for inline training.
        expected = next(message for message in histories[0][1] if message.get("tool_calls"))
        expected.update(tokens)
    assert histories[0] == histories[1]
    assistant = next(row for row in histories[1][1] if row.get("tool_calls"))
    observed_ids = [call["id"] for call in assistant["tool_calls"]]
    assert len(set(observed_ids)) == 2
    assert observed_ids != list(source_ids)
    results = [row for row in histories[1][1] if row.get("role") == "tool"]
    assert [row["tool_call_id"] for row in results] == observed_ids
    assert [json.loads(row["content"])["output"] for row in results] == ["0", "1"]
    response = _export_response(output["result"])
    calls = [item for item in response.output if item.type == "function_call"]
    assert [item.call_id for item in calls] == observed_ids
    tool_message = next(item for item in response.output if item.type == "message")
    assert tool_message.generation_token_ids == ([31, 32] if expect_tokens else [])


@pytest.mark.parametrize(
    "batches",
    # Hermes renames both: a repeated ID gets a suffix, and a parallel vLLM batch gets hashed IDs.
    [[["call_0"], ["call_0"], ["call_0"]], [["chatcmpl-tool-a", "chatcmpl-tool-b"], ["chatcmpl-tool-c"]]],
    ids=["repeated", "parallel"],
)
async def test_renamed_tool_calls_link_to_the_response_that_requested_them(tmp_path, batches):
    answers = []
    for index, call_ids in enumerate(batches):
        calls = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "terminal", "arguments": json.dumps({"command": f"echo {index}-{position}"})},
            }
            for position, call_id in enumerate(call_ids)
        ]
        answers.append(_completion({"content": None, "tool_calls": calls}) | {"id": f"r{index}"})
        answers[-1]["choices"][0]["finish_reason"] = "tool_calls"
    answers.append(_completion({"content": "done"}) | {"id": "final"})
    with _ModelServer(answers) as model:
        output = _run(_payload(model.base_url, max_turns=5), tmp_path)

    adapter = _adapter()
    bundle = adapter._sandbox_observations(
        output["result"], output["observations"], runtime_info=None, agent_instance="hermes.session"
    )
    calls = [
        {
            "model_call_id": f"captured-{answer['id']}",
            "client_session_id": "root",
            "model_ref": adapter.config.model_server.model_dump(),
            "response_id": answer["id"],
            "response": answer,
        }
        for answer in answers
    ]
    result = {"ng_agent_observations": bundle.model_dump(mode="json"), "ng_model_call_capture": {"calls": calls}}
    await enrich_run_result(
        {"task_id": "task", "_ng_rollout_id": "0-0-a1"},
        result,
        capture_dirs=[],
        observability_enabled=True,
        trajectory_schema_version="2.0",
    )
    trajectory = result["ng_trajectory"]
    expected = [f"captured-r{index}" for index, call_ids in enumerate(batches) for _ in call_ids]
    assert sorted(tool["model_call_id"] for tool in trajectory["tool_calls"]) == expected
    assert not [gap for gap in trajectory["gaps"] if gap["code"].startswith("tool_")]


def test_delegated_tool_repair_keeps_child_history_and_observations_scoped(tmp_path):
    delegate = {
        "id": "call-delegate",
        "type": "function",
        "function": {"name": "delegate_task", "arguments": json.dumps({"goal": "Run printf child in terminal."})},
    }
    repaired = {
        "id": "call-child",
        "type": "function",
        "function": {"name": "termnal", "arguments": json.dumps({"command": "printf child"})},
    }
    answers = [
        _completion({"content": None, "tool_calls": [delegate]}) | {"id": "parent-start"},
        _completion({"content": None, "tool_calls": [repaired], "generation_token_ids": [41]}) | {"id": "child-tool"},
        _completion({"content": "child done"}) | {"id": "child-final"},
        _completion({"content": "parent done"}) | {"id": "parent-final"},
    ]
    histories = []
    for run in (_run_vanilla, _run):
        with _ModelServer(answers) as model:
            output = run(_payload(model.base_url, enabled_toolsets=["delegation", "terminal"], max_turns=4), tmp_path)
        assert output["result"]["completed"]
        assert len(model.requests) == 4
        histories.append([request["messages"] for request in model.requests[1:3]])
    assert histories[0] == histories[1]
    assistant = next(row for row in histories[1][1] if row.get("tool_calls"))
    assert assistant["tool_calls"][0]["function"]["name"] == "terminal"
    invocations = {row["invocation_id"]: row for row in output["observations"]["invocations"]}
    assert set(invocations) == {"root", "root.child-1"}
    assert invocations["root.child-1"]["model_response_ids"] == ["child-tool", "child-final"]
    child_turn = next(row for row in invocations["root.child-1"]["messages"] if row.get("tool_calls"))
    assert child_turn["tool_calls"][0]["function"]["name"] == "terminal"
    assert "generation_token_ids" not in child_turn
    assert invocations["root.child-1"]["spawned_by_tool_call_id"] == "call-delegate"
    bundle = _adapter()._sandbox_observations(
        output["result"], output["observations"], runtime_info=None, agent_instance="hermes.session"
    )
    parent, child = [tool for tool in bundle.records if isinstance(tool, ToolCallObservation)]
    assert parent.model_call_ref.response_id == "parent-start"
    assert child.model_call_ref.response_id == "child-tool"
    assert parent.span_id and child.parent_span_id == parent.span_id
    assert child.invocation_id == "root.child-1"
    response = _export_response(output["result"])
    assert [item.name for item in response.output if item.type == "function_call"] == ["delegate_task"]
    assert output["result"]["terminal_response_id"] == "parent-final"
    assert response.id == "parent-final"


@pytest.mark.parametrize("reserialized", [False, True])
@pytest.mark.parametrize("provider_ids", [False, True])
def test_duplicate_calls_keep_pinned_collapse_without_misattributed_tokens(tmp_path, reserialized, provider_ids):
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
    results = [message for message in histories[1][1] if message.get("role") == "tool"]
    assert [message["tool_call_id"] for message in results] == [retained_id]
    saved = next(message for message in output["result"]["messages"] if message.get("tool_calls"))
    assert len(saved["tool_calls"]) == 1
    assert not any(key in saved for key in ("prompt_token_ids", "generation_token_ids", "generation_log_probs"))
    response = _export_response(output["result"])
    assert len([item for item in response.output if item.type == "function_call"]) == 1
    assert len([item for item in response.output if item.type == "function_call_output"]) == 1
    assert response.id == "sample-final"
