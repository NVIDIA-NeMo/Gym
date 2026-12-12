# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from nemo_gym.agents import AgentCloseSessionRequest, AgentSeedSessionRequest, AgentSessionConflictError
from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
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
        "top_p": 0.75,
    }
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/responses", json=body).status_code == 409
        assert client.post("/v1/agent_sessions", json=SEED).status_code == 200
        response = client.post("/v1/responses", json=body)
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["usage"]["input_tokens"] == 10
        assert data["output"][-1]["content"][0]["text"] == "[ANSWER_START]True[ANSWER_END]"
        assert client.post("/v1/responses", json=body | {"input": "Is the step correct?"}).json() == data
        for change in ({"input": "A different question"}, {"temperature": 1}):
            assert client.post("/v1/responses", json=body | change).status_code == 409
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
    assert call["json"]["top_p"] == 0.75


def test_prefixed_activation_checks_the_rollout_attempt_before_inference_and_replay():
    agent, server = _agent()
    seed = SEED | {"episode_id": {"rollout_id": "r1", "attempt": 2}}
    body = {"input": "Question"}
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=seed).status_code == 200
        assert client.post("/ng-rollout/r1/v1/responses", json=body).status_code == 409
        server.post.assert_not_awaited()
        response = client.post("/ng-rollout/r1-a2/v1/responses", json=body)
        assert response.status_code == 200, response.text
        assert client.post("/ng-rollout/wrong/v1/responses", json=body).status_code == 409
        assert client.post("/v1/responses", json=body).json() == response.json()
    server.post.assert_awaited_once()
    assert server.post.call_args.kwargs["url_path"] == "/ng-rollout/r1-a2/v1/chat/completions"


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
        {"input": "Question", "instructions": "Answer in French"},
        {"input": "Question", "reasoning": {"effort": "high"}},
        {"input": "Question", "text": {"format": {"type": "json_object"}}},
        {"input": "Question", "previous_response_id": "resp_1"},
        {"input": "Question", "tool_choice": "required"},
    ],
)
def test_unsupported_requests_are_rejected_before_inference(body):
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


@pytest.mark.parametrize("close_during_inference", [False, True])
async def test_waiters_share_inference_and_close_cancels_it(close_during_inference):
    agent, server = _agent()
    request = Request({"type": "http", "path": "/v1/responses", "headers": [], "session": {}})
    seed = AgentSeedSessionRequest.model_validate(SEED)
    await agent.seed_agent_session(request, seed)
    close = AgentCloseSessionRequest(agent_session_id=seed.agent_session_id, episode_id=seed.episode_id)
    body = NeMoGymResponseCreateParamsNonStreaming(input="Question")
    entered = asyncio.Event()
    release = asyncio.Event()
    settled = asyncio.Event()

    async def complete(**kwargs):
        entered.set()
        try:
            await release.wait()
            return server.post.return_value
        finally:
            settled.set()

    server.post.side_effect = complete
    async with asyncio.timeout(2):
        async with asyncio.TaskGroup() as waiters:
            first = waiters.create_task(agent.responses(request, body))
            await entered.wait()
            joined = waiters.create_task(_wait_for_response(agent, request, body))
            await asyncio.sleep(0)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert not settled.is_set()
            if close_during_inference:
                assert (await agent.close_agent_session(request, close)).agent_session_id == seed.agent_session_id
                assert settled.is_set()
                assert isinstance(await joined, AgentSessionConflictError)
                with pytest.raises(AgentSessionConflictError):
                    await agent.responses(request, body)
            else:
                release.set()
                assert (await joined).usage.input_tokens == 10
                assert (await agent.close_agent_session(request, close)).agent_session_id == seed.agent_session_id
    server.post.assert_awaited_once()


async def _wait_for_response(agent, request, body):
    try:
        return await agent.responses(request, body)
    except AgentSessionConflictError as error:
        return error


@pytest.mark.parametrize(("seed_budget", "metadata_budget"), [(0.02, "1"), (1, "0.02")])
async def test_task_budget_bounds_response_body_and_is_not_restarted(seed_budget, metadata_budget):
    agent, server = _agent()
    request = Request({"type": "http", "path": "/v1/responses", "headers": [], "session": {}})
    seed = AgentSeedSessionRequest.model_validate(SEED | {"agent_timeout_sec": seed_budget})
    await agent.seed_agent_session(request, seed)
    body = NeMoGymResponseCreateParamsNonStreaming(input="Question", metadata={"agent_timeout_sec": metadata_budget})
    interrupted = asyncio.Event()

    async def stalled_body():
        try:
            await asyncio.sleep(2)
        finally:
            interrupted.set()

    server.post.return_value.read.side_effect = stalled_body
    with pytest.raises(TimeoutError):
        await agent.responses(request, body)
    assert interrupted.is_set()
    with pytest.raises(TimeoutError):
        await agent.responses(request, body)
    server.post.assert_awaited_once()
    assert server.post.call_args.kwargs["timeout"] == 0.02
    await agent.close_agent_session(
        request, AgentCloseSessionRequest(agent_session_id=seed.agent_session_id, episode_id=seed.episode_id)
    )
