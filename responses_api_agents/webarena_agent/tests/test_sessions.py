# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import Response
from fastapi.testclient import TestClient

from nemo_gym.agents import (
    AGENT_SESSION_COOKIE_KEY,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    check_agent_seed_rejected,
)
from nemo_gym.client import ServerClient
from nemo_gym.core import EpisodeId, NeMoGymResponse, TaskId
from nemo_gym.server_runtime import AgentContext, DirectHTTPToolAccess
from resources_servers.cuagym.schemas import WebArenaNeMoGymResponse, WebArenaResponseCreateParams
from responses_api_agents.webarena_agent.app import WebAgent, WebAgentConfig
from responses_api_agents.webarena_agent.tests.test_app import FakeResponse, _call, _env_obs, _model_response


def _agent():
    return WebAgent(
        config=WebAgentConfig(
            name="agent",
            host="0.0.0.0",
            port=8080,
            entrypoint="app.py",
            model_server={"type": "responses_api_models", "name": "model"},
            max_steps=3,
        ),
        server_client=MagicMock(spec=ServerClient),
    )


def _seed():
    return AgentSeedSessionRequest(
        agent_session_id="browser-agent",
        episode_id=EpisodeId(rollout_id="browser", attempt=0),
        task_id=TaskId(taskset="cuagym", task_id="task"),
        tool_accesses=[
            DirectHTTPToolAccess(
                name="browser.direct_http",
                required=True,
                base_url="http://browser.test",
                cookies={"resource": "seed"},
                headers={"X-Episode": "one"},
            )
        ],
        agent_context=AgentContext(values={"env_id": "env-one", "group_id": "task", "seed_obs_count": 1}),
    )


def test_session_routes_seed_once_activate_once_and_close_without_owning_browser(monkeypatch):
    agent = _agent()
    models = AsyncMock(
        return_value=(NeMoGymResponse.model_validate(_model_response("r1", [_call("c1", "terminate")])), {})
    )
    monkeypatch.setattr(WebAgent, "_call_model", models)
    step = AsyncMock(return_value=FakeResponse({"obs": [], "done": True}, cookies={"resource": "updated"}))
    monkeypatch.setattr("responses_api_agents.webarena_agent.app.http_request", step)
    seed = _seed()
    params = {
        "input": [_env_obs(0, "SEED")],
        "tools": [
            {
                "type": "function",
                "name": "terminate",
                "strict": False,
                "parameters": {"type": "object", "properties": {}},
            }
        ],
    }
    with TestClient(agent.setup_webserver()) as client:
        for _ in range(2):
            reply = client.post("/v1/agent_sessions", json=seed.model_dump(mode="json"))
            assert reply.status_code == 200, reply.text
        route = f"/ng-rollout/{seed.episode_id.capture_key}/v1/responses"
        first = client.post(route, json=params)
        assert first.status_code == 200, first.text
        assert first.json()["env_id"] == "env-one"
        assert client.post(route, json=params).json() == first.json()
        assert models.await_count == 1
        assert step.await_count == 1
        assert step.call_args.kwargs["url"] == "http://browser.test/step"
        assert step.call_args.kwargs["headers"] == {"X-Episode": "one"}
        assert client.post(route, json=params | {"temperature": 0.5}).status_code == 409
        assert client.post("/ng-rollout/wrong/v1/responses", json=params).status_code == 409
        close_body = {"agent_session_id": seed.agent_session_id, "episode_id": seed.episode_id.model_dump()}
        closed = client.post("/v1/agent_sessions/close", json=close_body)
        assert closed.status_code == 200, closed.text
        assert closed.json()["cleanup_confirmed"] is True
        assert closed.json()["resources_cookies"] == {"resource": "updated"}
        assert closed.json()["agent_observations"]["gaps"][0]["code"] == "observation_capture_failed"
        assert client.post("/v1/agent_sessions/close", json=close_body).json() == closed.json()
        assert client.post(route, json=params).status_code == 409
    # Only /step uses the Resources endpoint. Seed, finalize and close belong to the environment.
    assert step.await_count == 1


@pytest.mark.asyncio
async def test_close_cancels_pending_activation_and_keeps_observation_gap():
    agent = _agent()
    state = await agent._seed_agent_session_state(_seed())
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def activate():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    state.task = asyncio.create_task(activate())
    await asyncio.wait_for(started.wait(), 1)
    closed = await asyncio.wait_for(agent._close_agent_session_state(state), 1)
    assert cancelled.is_set()
    assert state.task.cancelled()
    assert closed.cleanup_confirmed
    assert closed.agent_observations.gaps


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["missing_grant", "context", "continuation"])
async def test_unsupported_seed_is_terminal_and_creates_no_browser(change):
    agent = _agent()
    seed = _seed()
    if change == "missing_grant":
        seed = seed.model_copy(update={"tool_accesses": []})
    elif change == "context":
        seed = seed.model_copy(update={"agent_context": AgentContext(values={"env_id": "one"})})
    else:
        seed = seed.model_copy(update={"continuation": {"unexpected": True}})
    with pytest.raises(AgentSeedRejectedError) as error:
        await agent._seed_agent_session_state(seed)
    assert error.value.status_code == 422
    agent.server_client.post.assert_not_called()


@pytest.mark.asyncio
async def test_unbound_agent_rejects_sessionless_request():
    agent = _agent()
    request = SimpleNamespace(cookies={}, path_params={})
    from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming

    with pytest.raises(AgentSessionConflictError):
        await agent.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input=[]))
    request.session = {AGENT_SESSION_COOKIE_KEY: "unknown"}
    with pytest.raises(AgentSessionConflictError):
        await agent.responses(request, Response(), NeMoGymResponseCreateParamsNonStreaming(input=[]))


def test_route_rejects_unsupported_seed_before_any_external_effect():
    agent = _agent()
    seed = _seed().model_copy(update={"tool_accesses": []})
    assert "exactly one direct_http" in check_agent_seed_rejected(agent.setup_webserver(), seed)
    assert not agent._session_records
    agent.server_client.post.assert_not_called()


@pytest.mark.asyncio
async def test_activation_revalidates_typed_seed_observation_without_losing_browser_fields(monkeypatch):
    agent = _agent()
    state = await agent._seed_agent_session_state(_seed())
    observation = _env_obs(3, "SEED", task_image="TASK") | {"tab_context": {"active_tab": "tab-one"}}
    tool = {
        "type": "function",
        "name": "terminate",
        "parameters": {"type": "object", "properties": {}},
        "strict": False,
    }
    params = WebArenaResponseCreateParams(
        input=[{"role": "user", "content": "instruction"}, observation], tools=[tool]
    )
    params = WebArenaResponseCreateParams.model_validate_json(params.model_dump_json())
    result = NeMoGymResponse.model_validate(_model_response("r1", []))
    interact = AsyncMock(return_value=(result, {"resource": "updated"}))
    monkeypatch.setattr(WebAgent, "_interact", interact)

    assert await agent._activate_browser_session(state, params) is result

    forwarded, _, seed, _ = interact.call_args.args
    assert [message.content for message in forwarded.input] == ["instruction"]
    assert len(params.input) == 2
    seed_observation = seed.obs[0].model_dump(mode="json")
    assert seed_observation["is_env_state"] is True
    assert seed_observation["is_browser_screenshot"] is True
    assert seed_observation["step"] == 3
    assert seed_observation["tab_context"] == {"active_tab": "tab-one"}
    assert [item["image_url"] for item in seed_observation["content"] if item["type"] == "input_image"] == [
        "data:image/png;base64,SEED",
        "data:image/png;base64,TASK",
    ]
    assert seed_observation["content"][1]["_webarena_task_input_image"] is True
    assert seed.tools == [tool]
    assert state.resources_cookies == {"resource": "updated"}
    assert interact.call_args.kwargs["manage_cleanup"] is False


def test_browser_observation_fields_survive_the_session_http_route(monkeypatch):
    agent = _agent()
    observed = []

    async def activate(self, state, params):
        observed.append(params.model_dump(mode="json"))
        return WebArenaNeMoGymResponse.model_validate(
            _model_response("r1", []) | {"env_id": state.env_id, "group_id": state.group_id, "seed_obs": []}
        )

    monkeypatch.setattr(WebAgent, "_activate_browser_session", activate)
    observation = _env_obs(3, "SCREEN", task_image="TASK") | {"tab_context": {"active_tab": "tab-one"}}
    with TestClient(agent.setup_webserver()) as client:
        seed = _seed()
        assert client.post("/v1/agent_sessions", json=seed.model_dump(mode="json")).status_code == 200
        route = f"/ng-rollout/{seed.episode_id.capture_key}/v1/responses"
        assert client.post(route, json={"input": [observation]}).status_code == 200
        assert client.post(route, json={"input": [observation | {"step": 4}]}).status_code == 409
    assert observed[0]["input"][0]["step"] == 3
    assert observed[0]["input"][0]["tab_context"] == {"active_tab": "tab-one"}
    assert observed[0]["input"][0]["content"][1]["_webarena_task_input_image"] is True
