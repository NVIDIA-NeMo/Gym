# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Faithful OpenClaw replay retains capture roots and an unambiguous terminal identity."""

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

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


def test_uncaptured_evaluation_with_inline_tokens_keeps_final_id_and_reasoning(setup):
    agent, sandbox = setup
    agent.server_client.global_config_dict["policy"]["responses_api_models"] = {
        "vllm_model": {"host": "model.example", "port": 9000, "return_token_id_information": True}
    }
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
        assert body["status"] == "completed"
        assert body["id"] == "call-2"
        assert body["output"][-2]["summary"][0]["text"] == "Conclude carefully"
        assert body["output"][-1]["content"][0]["text"] == "Fixed"
        assert (
            client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).status_code
            == 200
        )
