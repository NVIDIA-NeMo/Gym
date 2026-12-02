# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from responses_api_agents.direct_text_agent.app import DirectTextAgent, DirectTextAgentConfig


SEED = {
    "agent_session_id": "s1",
    "episode_id": {"rollout_id": "r1", "attempt": 0},
    "task_id": {"taskset": "text", "task_id": "example"},
    "sandbox_access": {
        "connection": {"kind": "direct", "provider_config_ref": "sandbox", "descriptor": {"id": "borrowed"}},
        "workdir": "/task",
    },
    "agent_timeout_sec": 100,
}


def _agent(*, tool_call: bool = False) -> tuple[DirectTextAgent, MagicMock]:
    message = {"role": "assistant", "content": "[ANSWER_START]True[ANSWER_END]"}
    if tool_call:
        message["tool_calls"] = [{"id": "call1", "type": "function", "function": {"name": "shell", "arguments": "{}"}}]
    result = {
        "id": "chat-1",
        "created": 1,
        "object": "chat.completion",
        "model": "text-model",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    server = MagicMock(spec=ServerClient)
    server.post = AsyncMock(
        return_value=SimpleNamespace(ok=True, status=200, read=AsyncMock(return_value=json.dumps(result).encode()))
    )
    config = DirectTextAgentConfig(
        name="direct_text_agent",
        host="127.0.0.1",
        port=18001,
        entrypoint="app.py",
        model_server={"type": "responses_api_models", "name": "policy_model"},
    )
    return DirectTextAgent(config=config, server_client=server), server


def test_harbor_instruction_is_the_only_input_and_the_call_is_reused():
    agent, server = _agent()
    body = {
        "input": [{"role": "user", "content": "Is the step correct?"}],
        "max_output_tokens": 128,
        "temperature": 0,
    }
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/responses", json=body).status_code == 409
        assert client.post("/v1/agent_sessions", json=SEED).status_code == 200
        response = client.post("/v1/responses", json=body)
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["usage"]["input_tokens"] == 10
        assert data["output"][-1]["content"][0]["text"] == "[ANSWER_START]True[ANSWER_END]"
        assert client.post("/v1/responses", json=body).json() == data
        close = client.post(
            "/v1/agent_sessions/close", json={"agent_session_id": "s1", "episode_id": SEED["episode_id"]}
        )
        assert close.status_code == 200
        assert client.post("/v1/responses", json=body).status_code == 409

    server.post.assert_awaited_once()
    call = server.post.call_args.kwargs
    assert call["url_path"] == "/v1/chat/completions"
    assert call["json"]["messages"] == [{"role": "user", "content": "Is the step correct?"}]
    assert call["json"]["tool_choice"] == "none" and "tools" not in call["json"]
    assert call["json"]["max_completion_tokens"] == 128
    assert call["json"]["temperature"] == 0


def test_tool_grants_are_rejected_before_inference():
    agent, server = _agent()
    grant = {
        "kind": "mcp",
        "name": "tool",
        "required": True,
        "connection": {"transport": "streamable_http", "url": "http://tools.example/mcp"},
    }
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=SEED | {"tool_accesses": [grant]}).status_code == 422
    server.post.assert_not_awaited()


@pytest.mark.parametrize(
    "body",
    [
        {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}]}]},
        {"input": " "},
        {"input": "Question", "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}}]},
    ],
)
def test_media_empty_input_and_tools_are_rejected(body):
    agent, server = _agent()
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=SEED).status_code == 200
        assert client.post("/v1/responses", json=body).status_code == 422
    server.post.assert_not_awaited()


def test_tool_reply_is_rejected():
    agent, server = _agent(tool_call=True)
    with TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client:
        assert client.post("/v1/agent_sessions", json=SEED).status_code == 200
        assert client.post("/v1/responses", json={"input": "Question"}).status_code == 500
    server.post.assert_awaited_once()
