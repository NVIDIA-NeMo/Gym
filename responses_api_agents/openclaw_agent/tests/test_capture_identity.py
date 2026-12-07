# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Faithful OpenClaw replay retains capture roots and an unambiguous terminal identity."""

import json
from copy import deepcopy
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.models.token_capture import TokenEntry, resolve_terminal
from responses_api_agents.openclaw_agent.app import parse_openclaw_session_items
from responses_api_agents.openclaw_agent.tests.test_app import _make_agent
from responses_api_agents.openclaw_agent.tests.test_sandbox import close_body, seed, setup  # noqa: F401


def native_reply(response_id: str, text: str = "Done") -> dict:
    return {
        "type": "message",
        "message": {
            "role": "assistant",
            "api": "openai-completions",
            "responseId": response_id,
            "stopReason": "stop",
            "content": [{"type": "text", "text": text}],
        },
    }


async def response_from_events(events: list[dict], *, changed_output: bool = False):
    agent = _make_agent(model_server=ModelServerRef(type="responses_api_models", name="policy"))
    output = parse_openclaw_session_items(events)
    if changed_output:
        output[-1].content[0].text = "Adapter fallback"

    async def run(*args, observation_collector=None, **kwargs):
        if observation_collector is not None:
            observation_collector("native-session", events, [], [])
        return output, {"input_tokens": 1, "output_tokens": 1}, "model"

    with patch.object(agent, "_run_openclaw", run):
        return await agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="task"))


async def test_retained_native_id_disambiguates_equal_text_capture_roots():
    events = [
        native_reply("response-before-rewrite"),
        {"type": "message", "message": {"role": "user", "content": "Continue after tool replay"}},
        native_reply("response-retained"),
    ]
    response = await response_from_events(events)
    assert response.id == "response-retained"
    entries = [
        TokenEntry(
            capture_key="r",
            model_call_id=call_id,
            response_id=response_id,
            prompt_token_ids=[10 + index],
            generation_token_ids=[20 + index],
            generation_log_probs=[-0.1],
            output_items=[
                {
                    "id": f"served-{index}",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Done", "annotations": []}],
                }
            ],
        )
        for index, (call_id, response_id) in enumerate(
            [("earlier", "response-before-rewrite"), ("retained", "response-retained")]
        )
    ]
    scored = response.model_dump(mode="json")
    assert resolve_terminal(entries, scored).model_call_id == "retained"
    scored["id"] = "aggregate-without-provider-identity"
    assert not resolve_terminal(entries, scored).attributed


@pytest.mark.parametrize("case", ["missing-id", "cli-only", "error", "conflict", "user-tail", "branch", "changed"])
async def test_capture_identity_does_not_promote_unconfirmed_finals(case):
    events = [native_reply("retained")]
    if case == "missing-id":
        events[0]["message"].pop("responseId")
    elif case == "cli-only":
        events[0]["message"]["api"] = "cli"
    elif case == "error":
        events[0]["message"]["stopReason"] = "error"
    elif case == "conflict":
        events.insert(0, native_reply("retained", "Other sampled reply"))
    elif case == "user-tail":
        events.append({"type": "message", "message": {"role": "user", "content": "Next activation"}})
    elif case == "branch":
        events.insert(0, {**native_reply("stale"), "parentId": "fork"})
        events[-1]["parentId"] = "fork"
    response = await response_from_events(events, changed_output=case == "changed")
    assert response.id.startswith("resp_")
    assert response.id != "retained"


async def test_cli_mirror_does_not_replace_the_native_provider_identity():
    events = [native_reply("retained"), native_reply("invented-cli-id")]
    events[-1]["message"]["api"] = "cli"
    response = await response_from_events(events)
    assert response.id == "retained"


def test_sandbox_response_keeps_the_native_final_id_and_reasoning(setup):
    agent, sandbox = setup
    native_events = [json.loads(line) for line in sandbox.events.splitlines()]
    for event in native_events:
        message = event.get("message", {})
        if message.get("role") == "assistant":
            message["api"] = "openai-completions"
    native_events[-2]["message"]["content"].insert(0, {"type": "thinking", "thinking": "Conclude carefully"})
    sandbox.events = "\n".join(json.dumps(event) for event in native_events)
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["id"] == "call-2"
        assert body["output"][-2]["summary"][0]["text"] == "Conclude carefully"
        assert body["output"][-1]["content"][0]["text"] == "Fixed"
        assert (
            client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).status_code
            == 200
        )


@pytest.mark.parametrize("mode", [None, "fingerprint", "source_history"])
def test_capture_mode_is_a_run_choice(mode, tmp_path):
    agent = _make_agent(model_server=ModelServerRef(type="responses_api_models", name="policy"))
    capture = {"enabled": True, "all_agents": True, "dir": str(tmp_path)}
    if mode is not None:
        capture["parent_resolution"] = mode
    if mode == "source_history":
        capture.update(external_staging=True, rebuild_response=False)
    agent.server_client.global_config_dict = {"token_id_capture": capture}
    baseline = {"tools": {"deny": ["message"]}}
    original = deepcopy(baseline)
    with patch.object(type(agent), "resolve_model_base_url", return_value="http://policy/v1"):
        config = agent._build_openclaw_config(baseline, "rollout")
        assert config["models"]["providers"]["nemo"]["baseUrl"] == "http://policy/v1"
        # An uncorrelated inference request does not participate in rollout capture.
        assert agent._build_openclaw_config(baseline)["models"]["providers"]["nemo"]["baseUrl"]
    assert baseline == original


@pytest.mark.parametrize("inline_tokens", [False, True, "false", "true", "off", "yes", 0, 1])
@pytest.mark.parametrize("rollout_id", [None, "rollout"])
def test_bound_model_inline_tokens_cannot_silently_disappear_from_openclaw_replay(inline_tokens, rollout_id):
    agent = _make_agent(model_server=ModelServerRef(type="responses_api_models", name="policy"))
    agent.server_client.global_config_dict = OmegaConf.create(
        {
            "policy": {"responses_api_models": {"vllm_model": {"return_token_id_information": inline_tokens}}},
        }
    )
    with patch.object(type(agent), "resolve_model_base_url", return_value="http://policy/v1"):
        if inline_tokens in (True, "true", "yes", 1):
            with pytest.raises(HTTPException, match="inline model token arrays") as rejected:
                agent._build_openclaw_config({}, rollout_id)
            assert rejected.value.status_code == 422
        else:
            assert agent._build_openclaw_config({}, rollout_id)["models"]["providers"]["nemo"]["models"]


@pytest.mark.parametrize("external_provider", [False, True])
def test_capture_guard_allows_requests_without_bound_model_capture(external_provider, tmp_path):
    agent = _make_agent(
        model_server=None if external_provider else ModelServerRef(type="responses_api_models", name="policy")
    )
    agent.server_client.global_config_dict = {
        "token_id_capture": {
            "enabled": True,
            "all_agents": True,
            "parent_resolution": "fingerprint",
            "dir": str(tmp_path),
        },
        "policy": {"responses_api_models": {"vllm_model": {"return_token_id_information": False}}},
    }
    observed = []

    async def run(*args, rollout_id=None, **kwargs):
        observed.append((rollout_id, agent._token_id_capture_enabled()))
        agent._build_openclaw_config({}, rollout_id)
        return (
            parse_openclaw_session_items([native_reply("served-final")]),
            {"input_tokens": 1, "output_tokens": 1},
            agent.config.model,
        )

    path = "/ng-rollout/r/" + ("training-token-capture/" if external_provider else "") + "v1/responses"
    with (
        patch.object(agent, "_run_openclaw", run),
        patch.object(type(agent), "resolve_model_base_url", return_value="http://policy/v1"),
        TestClient(agent.setup_webserver()) as client,
    ):
        response = client.post(path, json={"input": "task"})
    assert response.status_code == 200, response.text
    assert observed == [("r", external_provider)]
    assert response.json()["output"][-1]["content"][0]["text"] == "Done"


def test_uncorrelated_inline_call_is_not_qualified_by_global_source_history_settings():
    agent = _make_agent(model_server=ModelServerRef(type="responses_api_models", name="policy"))
    agent.server_client.global_config_dict = {
        "policy": {"responses_api_models": {"vllm_model": {"return_token_id_information": True}}},
        "token_id_capture": {
            "enabled": True,
            "all_agents": True,
            "parent_resolution": "source_history",
            "external_staging": True,
            "rebuild_response": False,
        },
    }
    with pytest.raises(HTTPException, match="inline model token arrays"):
        agent._build_openclaw_config({})


@pytest.mark.parametrize("inline_tokens", [True, "true"])
def test_fingerprint_capture_retains_inline_samples_without_forcing_forest(tmp_path, inline_tokens):
    agent = _make_agent(model_server=ModelServerRef(type="responses_api_models", name="policy"))
    agent.server_client.global_config_dict = OmegaConf.create(
        {
            "policy": {"responses_api_models": {"vllm_model": {"return_token_id_information": inline_tokens}}},
            "token_id_capture": {"enabled": True, "all_agents": True, "dir": str(tmp_path)},
        }
    )
    with patch.object(type(agent), "resolve_model_base_url", return_value="http://policy/v1"):
        config = agent._build_openclaw_config({}, "rollout")
    assert config["models"]["providers"]["nemo"]["baseUrl"] == "http://policy/v1"


def test_capture_guard_does_not_infer_inline_training_from_an_unlisted_model():
    agent = _make_agent(model_server=ModelServerRef(type="responses_api_models", name="policy"))
    agent.server_client.global_config_dict = {"other": {"responses_api_models": {"vllm_model": {}}}}
    with patch.object(type(agent), "resolve_model_base_url", return_value="http://policy/v1"):
        assert agent._build_openclaw_config({}, "rollout")["models"]["providers"]["nemo"]["models"]


def test_capture_guard_preserves_a_quoted_agent_opt_out(tmp_path):
    agent = _make_agent(model_server=ModelServerRef(type="responses_api_models", name="policy"))
    agent.server_client.global_config_dict = OmegaConf.create(
        {"token_id_capture": {"enabled": True, "all_agents": "false", "dir": str(tmp_path)}}
    )
    with patch.object(type(agent), "resolve_model_base_url", return_value="http://policy/v1"):
        assert agent._build_openclaw_config({}, "rollout")["models"]["providers"]["nemo"]["models"]
