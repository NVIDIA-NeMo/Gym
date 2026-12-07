# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture mode remains a run choice while unsupported inline-token use is rejected."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from nemo_gym.client import NeMoGymAsyncOpenAI, ServerClient
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming, skip_token_capture_context
from nemo_gym.models.token_capture import UNRESOLVED_PARENT_REASON, assistant_fingerprint
from responses_api_agents.hermes_agent.app import HermesAgent, HermesAgentConfig
from responses_api_models.vllm_model.tests.test_framework_context import make_capture_harness


def _agent(tmp_path, *, inline_tokens=False, capture_mode=None, selected=True):
    config = {"policy": {"responses_api_models": {"vllm_model": {"return_token_id_information": inline_tokens}}}}
    if capture_mode is not None:
        capture = {"enabled": True, "all_agents": selected, "parent_resolution": capture_mode, "dir": str(tmp_path)}
        if capture_mode == "source_history":
            capture.update(external_staging=True, rebuild_response=False)
        config["token_id_capture"] = capture
    return HermesAgent(
        config=HermesAgentConfig(
            host="127.0.0.1",
            port=0,
            entrypoint="",
            name="hermes",
            model_server={"type": "responses_api_models", "name": "policy"},
            enabled_toolsets=[],
        ),
        server_client=MagicMock(spec=ServerClient, global_config_dict=OmegaConf.create(config)),
    )


def _payload(agent, rollout_id="rollout"):
    with patch.object(type(agent), "resolve_model_base_url", return_value="http://policy.test/v1"):
        return agent._worker_payload(
            NeMoGymResponseCreateParamsNonStreaming(input="task"),
            agent_session_id="session",
            rollout_id=rollout_id,
            mcp_accesses=[],
        )


@pytest.mark.parametrize(
    "mode,inline_tokens", [(None, False), ("fingerprint", False), ("fingerprint", True), ("source_history", False)]
)
def test_capture_mode_is_a_run_choice(tmp_path, mode, inline_tokens):
    agent = _agent(tmp_path, capture_mode=mode, inline_tokens=inline_tokens)
    assert _payload(agent)["model_base_url"] == "http://policy.test/v1"


@pytest.mark.parametrize("inline_tokens", [True, "true", "yes", 1, False, "false", "off", 0])
@pytest.mark.parametrize("rollout_id,selected", [(None, True), ("rollout", False), ("rollout", True)])
def test_inline_tokens_need_correlated_capture(tmp_path, inline_tokens, rollout_id, selected):
    agent = _agent(tmp_path, inline_tokens=inline_tokens, capture_mode="fingerprint", selected=selected)
    if inline_tokens in (True, "true", "yes", 1) and not (rollout_id and selected):
        with pytest.raises(HTTPException, match="inline model token arrays") as rejected:
            _payload(agent, rollout_id)
        assert rejected.value.status_code == 422
    else:
        assert _payload(agent, rollout_id)["model_base_url"]


def test_request_capture_opt_out_cannot_qualify_inline_tokens(tmp_path):
    agent = _agent(tmp_path, inline_tokens=True, capture_mode="fingerprint")
    with skip_token_capture_context(True), pytest.raises(HTTPException, match="inline model token arrays"):
        _payload(agent)


def test_quoted_agent_opt_out_cannot_qualify_inline_tokens(tmp_path):
    agent = _agent(tmp_path, inline_tokens=True, capture_mode="fingerprint")
    agent.server_client.global_config_dict["token_id_capture"]["all_agents"] = "false"
    with pytest.raises(HTTPException, match="inline model token arrays"):
        _payload(agent)


@pytest.mark.parametrize("trained", [False, True])
def test_http_capture_tag_controls_inline_token_admission(tmp_path, trained):
    agent = _agent(tmp_path, inline_tokens=True, capture_mode="fingerprint")
    worker = AsyncMock(
        return_value=({"result": {"messages": [{"role": "assistant", "content": "done"}], "completed": True}}, False)
    )
    path = "/ng-rollout/rollout/" + ("training-token-capture/" if trained else "") + "v1/responses"
    with (
        patch.object(agent, "_run_host_worker", worker),
        patch.object(type(agent), "resolve_model_base_url", return_value="http://policy.test/v1"),
        TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client,
    ):
        response = client.post(path, json={"input": "task"})
    assert response.status_code == (200 if trained else 422), response.text
    assert worker.await_count == int(trained)


@pytest.mark.parametrize("mode", ["fingerprint", "source_history"])
def test_tool_repair_keeps_original_sample_and_respects_capture_mode(monkeypatch, tmp_path, mode):
    harness = make_capture_harness(monkeypatch, tmp_path, parent_resolution_mode=mode)
    worker = NeMoGymAsyncOpenAI.create_chat_completion

    async def replies(client, **body):
        payload = await worker(client, **body)
        if len(harness.worker_calls) == 1:
            payload["choices"][0].update(
                finish_reason="tool_calls",
                message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call-1", "type": "function", "function": {"name": "trmnl", "arguments": "{}"}}
                    ],
                },
            )
        return payload

    monkeypatch.setattr(NeMoGymAsyncOpenAI, "create_chat_completion", replies)
    path = "/ng-rollout/rollout/training-token-capture/v1/chat/completions"
    history = [{"role": "user", "content": "task"}]
    first = harness.client.post(path, json={"messages": history})
    assert first.status_code == 200, first.text
    message = first.json()["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["name"] == "trmnl"
    original = {"type": "function_call", "call_id": "call-1", "name": "trmnl", "arguments": "{}"}
    assert harness.manifest("rollout").records[0].output_fingerprint == assistant_fingerprint([original])
    repaired = {
        **message,
        "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
    }
    second = harness.client.post(
        path, json={"messages": [*history, repaired, {"role": "tool", "tool_call_id": "call-1", "content": "done"}]}
    )
    manifest = harness.manifest("rollout")
    if mode == "source_history":
        assert second.status_code == 200, second.text
        assert len(manifest.records) == len(harness.worker_calls) == 2
        assert not manifest.failures and not manifest.pending_call_ids
        assert manifest.records[1].parent_call_id is None
        assert manifest.records[1].root_reason == "no_prefix_match"
    else:
        assert second.status_code == 200, second.text
        assert len(manifest.records) == 1 and len(harness.worker_calls) == 2
        assert any(failure.reason == UNRESOLVED_PARENT_REASON for failure in manifest.failures)
