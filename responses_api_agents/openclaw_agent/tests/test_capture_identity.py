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
"""Faithful OpenClaw replay retains capture roots and an unambiguous terminal identity."""

import json

import pytest
from fastapi.testclient import TestClient

from nemo_gym.models.token_capture import TokenEntry, resolve_terminal
from responses_api_agents.openclaw_agent.app import _retained_model_response_id, parse_openclaw_session_items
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


def test_retained_native_id_disambiguates_equal_text_capture_roots():
    events = [
        native_reply("response-before-rewrite"),
        {"type": "message", "message": {"role": "user", "content": "Continue after tool replay"}},
        native_reply("response-retained"),
    ]
    output = parse_openclaw_session_items(events)
    terminal_id = _retained_model_response_id(events, output, session_id="session", include_reasoning=False)
    assert terminal_id == "response-retained"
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
    scored = {"id": terminal_id, "output": [item.model_dump(mode="json") for item in output]}
    assert resolve_terminal(entries, scored).model_call_id == "retained"
    scored["id"] = "aggregate-without-provider-identity"
    assert not resolve_terminal(entries, scored).attributed


@pytest.mark.parametrize("case", ["missing-id", "cli-only", "error", "conflict", "user-tail", "branch", "changed"])
def test_capture_identity_does_not_promote_unconfirmed_finals(case):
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
    output = parse_openclaw_session_items(events)
    if case == "changed":
        output[-1].content[0].text = "Adapter fallback"
    assert _retained_model_response_id(events, output, session_id="session", include_reasoning=False) is None


@pytest.mark.parametrize("mirror_text,expected", [("Done", "retained"), ("Changed", None)])
def test_reasoning_reply_followed_by_cli_text_mirror(mirror_text, expected):
    events = [native_reply("retained"), native_reply("invented-cli-id", mirror_text)]
    events[0]["message"]["content"].insert(0, {"type": "thinking", "thinking": "Checked."})
    events[1]["message"]["api"] = "cli"
    output = parse_openclaw_session_items(events, include_input=True)
    assert _retained_model_response_id(events, output, session_id="session", include_reasoning=True) == expected


@pytest.mark.parametrize("stale_session", [False, True])
def test_uncaptured_evaluation_preserves_output_and_only_attributes_its_own_session(setup, stale_session):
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
    if stale_session:
        native_events.insert(0, {"type": "session", "id": "other-session"})
    sandbox.events = "\n".join(json.dumps(event) for event in native_events)
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "completed"
        if stale_session:
            assert body["id"].startswith("resp_")
        else:
            assert body["id"] == "call-2"
        assert body["output"][-2]["summary"][0]["text"] == "Conclude carefully"
        assert body["output"][-1]["content"][0]["text"] == "Fixed"
        assert (
            client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).status_code
            == 200
        )
