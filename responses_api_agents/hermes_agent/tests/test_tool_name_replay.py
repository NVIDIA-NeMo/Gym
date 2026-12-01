# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import shlex
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.models import completion_items
from nemo_gym.models.token_capture import assistant_fingerprint, select_hermes_sampled_calls
from nemo_gym.models.token_capture.staging import CallRecord
from responses_api_agents.hermes_agent.app import HermesAgent, HermesAgentConfig
from responses_api_agents.hermes_agent.runtime import host_python
from responses_api_agents.hermes_agent.tests.test_sandbox_runner import _completion, _ModelServer, _payload, _run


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


def _select_worker_samples(output: dict, answers: list[dict]) -> tuple[list[CallRecord], str]:
    """Use actual worker/export/observation evidence against an independently built synthetic capture ledger."""
    records = []
    for answer in answers:
        items = completion_items(answer)
        records.append(
            CallRecord(
                model_call_id=answer["id"] + "-call",
                response_id=answer["id"],
                model_ref={"name": "model"},
                mode="text",
                prev_len=0,
                delta_len=3,
                cum_len=3,
                weight_version=7,
                digest="1" * 64,
                extras_digest="2" * 64,
                chain_hash="3" * 64,
                cumulative_hash="4" * 64,
                staging_key="owner/" + answer["id"],
                output_items=[{"id": item.get("id"), "fingerprint": assistant_fingerprint([item])} for item in items],
                response_status="completed",
                finish_reason="stop",
                last_output_item={"type": items[-1]["type"]},
            )
        )
    bundle = _adapter()._sandbox_observations(output["result"], output["observations"], runtime_info=None)
    selected, terminal = select_hermes_sampled_calls(
        records,
        {
            "response": _export_response(output["result"]).model_dump(mode="json", exclude_none=True),
            "ng_agent_observations": bundle.model_dump(mode="json", exclude_none=True),
            "terminal_response_id": answers[-1]["id"],
        },
    )
    assert {id(record) for record in selected} == {id(record) for record in records}
    assert terminal == answers[-1]["id"]
    return selected, terminal


@pytest.mark.parametrize("emitted_name", ["termnal", "TERMINAL"])
def test_repaired_tool_matches_pinned_history_and_keeps_sample_separate(tmp_path, emitted_name):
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
        assert all(
            request["metadata"]["ng_capture_parent_resolution"] == "source_history" for request in model.requests
        )
        histories.append([request["messages"] for request in model.requests])
    assert histories[0] == histories[1]
    assistant = next(row for row in histories[1][1] if row.get("tool_calls"))
    assert assistant["tool_calls"][0]["function"]["name"] == "terminal"
    assert assistant["tool_calls"][0]["id"] == call["id"]
    assert [row["tool_call_id"] for row in histories[1][1] if row.get("role") == "tool"] == [call["id"]]
    saved = next(message for message in output["result"]["messages"] if message.get("tool_calls"))
    assert saved["tool_calls"][0]["function"]["name"] == "terminal"
    assert not any(key in saved for key in ("prompt_token_ids", "generation_token_ids", "generation_log_probs"))
    sample = output["result"]["sampled_responses"][0]
    assert sample["response_id"] == first["id"]
    assert sample["invocation_id"] == "root"
    assert sample["sampled_message"]["tool_calls"] == [call]
    assert sample["training"] == {
        "prompt_token_ids": [11, 12],
        "generation_token_ids": [13],
        "generation_log_probs": [-0.25],
    }
    assert sample["tool_calls_rewritten"]
    assert sample["contributed_to_history"]
    assert sample["history_tool_call_indices"] == [[0]]
    assert sample["history_messages"][0]["tool_calls"] == saved["tool_calls"]

    response = _export_response(output["result"])
    calls = [item for item in response.output if item.type == "function_call"]
    assert [item.name for item in calls] == ["terminal"]
    exported = json.loads(response.metadata["hermes_sampled_responses"])
    assert len(exported) == 2
    assert exported[0]["sampled_output"][0]["name"] == emitted_name
    assert any(item.get("name") == "terminal" for item in exported[0]["history_output"])
    assert all(record["contributed_to_history"] for record in exported)
    assert "generation_token_ids" not in response.metadata["hermes_sampled_responses"]
    _select_worker_samples(output, [first, final])


@pytest.mark.parametrize("source_ids", [("chatcmpl-tool-a", "chatcmpl-tool-b"), ("same", "same")])
def test_repaired_parallel_calls_keep_upstream_aliases_and_duplicate_id_repair(tmp_path, source_ids):
    calls = [
        {
            "id": source_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps({"command": f"printf {index}"})},
        }
        for index, (source_id, name) in enumerate(zip(source_ids, ("termnal", "terminal"), strict=True))
    ]
    first = _completion({"content": None, "tool_calls": calls, "generation_token_ids": [31, 32]})
    first["id"] = "sample-batch"
    final = _completion({"content": "done"})
    final["id"] = "sample-final"
    histories = []
    for run in (_run_vanilla, _run):
        with _ModelServer([first, final]) as model:
            output = run(_payload(model.base_url, max_turns=3), tmp_path)
        assert output["result"]["completed"]
        assert len(model.requests) == 2
        assert all(
            request["metadata"]["ng_capture_parent_resolution"] == "source_history" for request in model.requests
        )
        histories.append([request["messages"] for request in model.requests])
    assert histories[0] == histories[1]
    assistant = next(row for row in histories[1][1] if row.get("tool_calls"))
    observed_ids = [call["id"] for call in assistant["tool_calls"]]
    assert len(set(observed_ids)) == 2
    assert observed_ids != list(source_ids)
    results = [row for row in histories[1][1] if row.get("role") == "tool"]
    assert [row["tool_call_id"] for row in results] == observed_ids
    assert [json.loads(row["content"])["output"] for row in results] == ["0", "1"]
    sample = output["result"]["sampled_responses"][0]
    assert [call["id"] for call in sample["sampled_message"]["tool_calls"]] == list(source_ids)
    assert sample["history_tool_call_indices"] == [[0, 1]]
    assert sample["contributed_to_history"]
    assert sample["tool_calls_rewritten"]
    if len(set(source_ids)) == len(source_ids):
        _select_worker_samples(output, [first, final])
    else:
        with pytest.raises(ValueError, match="ambiguous sampled"):
            _select_worker_samples(output, [first, final])


def test_delegated_tool_repair_keeps_child_history_and_provenance_scoped(tmp_path):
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
        assert all(
            request["metadata"]["ng_capture_parent_resolution"] == "source_history" for request in model.requests
        )
        histories.append([request["messages"] for request in model.requests[1:3]])
    assert histories[0] == histories[1]
    assistant = next(row for row in histories[1][1] if row.get("tool_calls"))
    assert assistant["tool_calls"][0]["function"]["name"] == "terminal"
    samples = output["result"]["sampled_responses"]
    child = next(sample for sample in samples if sample["response_id"] == "child-tool")
    assert child["invocation_id"] == "root.child-1"
    assert child["sampled_message"]["tool_calls"] == [repaired]
    assert child["history_tool_call_indices"] == [[0]]
    assert child["contributed_to_history"]
    assert {sample["invocation_id"] for sample in samples} == {"root", "root.child-1"}

    _select_worker_samples(output, answers)
