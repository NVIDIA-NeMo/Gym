# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agent's sessions through the single-agent-turn Environment Server: what gets graded."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest
from fastapi import Request
from omegaconf import OmegaConf

from environment_servers.single_agent_turn.app import (
    SingleAgentTurnEnvironmentServer,
    SingleAgentTurnEnvironmentServerConfig,
)
from nemo_gym.agents import AgentCloseSessionRequest, AgentSeedSessionRequest
from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_runtime import SingleAgentTurnRequest
from responses_api_agents.nooa_agent import app as app_module
from responses_api_agents.nooa_agent.app import NOOAAgent, NOOAAgentConfig
from responses_api_agents.nooa_agent.tests.test_app import POLICY_MODEL, _episode, _Provider, _Sandbox, _Session


class _Response:
    ok = True

    def __init__(self, body: dict, *, cookies: dict[str, str] | None = None) -> None:
        self.body = body
        self.headers: dict[str, str] = {}
        self.cookies = {key: SimpleNamespace(value=value) for key, value in (cookies or {}).items()}

    async def read(self) -> bytes:
        return orjson.dumps(self.body)


def _http_request() -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "headers": [],
            "path": "/ng-rollout/rollout-a2/v1/responses",
            "path_params": {"rollout_id": "rollout-a2"},
            "session": {},
        }
    )


def _episode_request() -> SingleAgentTurnRequest:
    return SingleAgentTurnRequest.model_validate(
        {
            "episode_id": {"rollout_id": "rollout", "attempt": 2},
            "task": {
                "task_id": {"taskset": "tests", "task_id": "task"},
                "task_input": {"responses_create_params": {"input": "task"}, "task_data": {"instance_id": "task"}},
            },
        }
    )


def _paths(client: MagicMock) -> list[str]:
    return [call.kwargs["url_path"] for call in client.post.call_args_list]


@pytest.fixture
def episode(monkeypatch):
    """An Environment Server bound to a sandboxed agent whose sandbox, session and worker are stand-ins.

    `box.result` is what the worker leaves behind; `box.timed_out` is whether the supervisor stopped it at
    its budget.
    """
    box = SimpleNamespace(result=_episode().to_json(), timed_out=False)
    sandbox = _Sandbox()

    class _FakeAsyncSandbox:
        def __init__(self, provider):
            self.provider = provider

        async def start(self, spec, *, take_ownership=None):
            take_ownership(sandbox)
            return sandbox

    def session(**kwargs):
        return _Session(kwargs["sandbox"], session_dir=kwargs["session_dir"], timed_out=box.timed_out)

    async def staged(*args, **kwargs):
        return "/runtime/python3"

    async def upload_text(sandbox, *, path, text):
        pass

    async def read_text(sandbox, *, path):
        return box.result

    async def no_sources(sandbox, sources, directory):
        return []

    monkeypatch.setattr(app_module, "resolve_provider_config", lambda ref, cfg: {"opensandbox": {}})
    monkeypatch.setattr(app_module, "resolve_provider_metadata", lambda ref, cfg: {})
    monkeypatch.setattr(app_module, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(app_module, "create_provider", lambda cfg: _Provider())
    monkeypatch.setattr(app_module, "AsyncSandbox", _FakeAsyncSandbox)
    monkeypatch.setattr(app_module, "SandboxSession", session)
    monkeypatch.setattr(app_module, "stage_runtime", staged)
    monkeypatch.setattr(app_module, "stage_import_paths", no_sources)
    monkeypatch.setattr(app_module, "upload_text", upload_text)
    monkeypatch.setattr(app_module, "read_text", read_text)
    monkeypatch.setattr(
        NOOAAgent, "resolve_model_base_url", lambda self, name, rollout_id=None, **kwargs: "http://10.1.2.3:8000/v1"
    )

    agent = NOOAAgent(
        config=NOOAAgentConfig(
            **POLICY_MODEL,
            host="127.0.0.1",
            port=1,
            entrypoint="app.py",
            name="nooa_agent",
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
            sandbox_provider="opensandbox",
            artifacts_dir=None,
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = OmegaConf.create(
        {"agent": {"responses_api_agents": {"nooa_agent": {"entrypoint": "app.py"}}}}
    )
    client._resolve_base_url.return_value = "http://resources:8000"
    request = _http_request()

    async def post(*, server_name: str, url_path: str, **kwargs) -> _Response:
        body = kwargs["json"]
        if server_name == "agent":
            if url_path == "/v1/agent_sessions":
                response = await agent.seed_agent_session(request, AgentSeedSessionRequest.model_validate(body))
            elif url_path.endswith("/v1/responses"):
                response = await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming.model_validate(body))
            else:
                assert url_path == "/v1/agent_sessions/close"
                response = await agent.close_agent_session(request, AgentCloseSessionRequest.model_validate(body))
            return _Response(response.model_dump(mode="json"), cookies={"agent": "seed"})
        assert server_name == "resources"
        if url_path == "/seed_session":
            return _Response({"resources_session_id": body["resources_session_id"]}, cookies={"resource": "seed"})
        if url_path == "/verify":
            return _Response({**body, "reward": 1.0})
        assert url_path == "/close_session"
        return _Response({"resources_session_id": body["resources_session_id"]})

    client.post = AsyncMock(side_effect=post)
    environment = SingleAgentTurnEnvironmentServer(
        config=SingleAgentTurnEnvironmentServerConfig(
            name="nooa_environment",
            host="localhost",
            port=8002,
            entrypoint="app.py",
            resources_server={"type": "resources_servers", "name": "resources"},
            agent_server={"type": "responses_api_agents", "name": "agent"},
            cleanup_timeout_seconds=1,
        ),
        server_client=client,
    )
    box.environment, box.client, box.sandbox = environment, client, sandbox
    return box


async def test_a_completed_run_is_verified(episode):
    response = await episode.environment.run_request(_episode_request())
    assert response.failure is None
    assert "/verify" in _paths(episode.client)
    assert response.result.reward == 1.0


async def test_a_worker_that_ended_without_a_final_result_is_not_verified(episode):
    """The worker was killed without warning after a model call: its last checkpoint is all there is.

    The sandbox may hold a finished answer or half of one. Verifying it would record a score for a rollout
    that did not run to its end; the Environment Server must apply its failure policy instead.
    """
    episode.result = _episode(stop_reason="checkpoint", calls=2).to_json()
    response = await episode.environment.run_request(_episode_request())
    assert "/verify" not in _paths(episode.client)
    assert response.result is None
    assert response.failure is not None
    assert _paths(episode.client)[-2:] == ["/v1/agent_sessions/close", "/close_session"]


async def test_a_worker_stopped_at_its_budget_is_still_verified(episode):
    """A budget stop is the task's own limit: what the agent left in the sandbox is graded."""
    episode.result = _episode(stop_reason="checkpoint", calls=2).to_json()
    episode.timed_out = True
    response = await episode.environment.run_request(_episode_request())
    assert "/verify" in _paths(episode.client)
    assert response.failure is None
    assert response.result.reward == 1.0


async def test_an_agent_error_the_worker_reported_is_not_verified(episode):
    episode.result = _episode(stop_reason="error", calls=1, error="RuntimeError: boom").to_json()
    response = await episode.environment.run_request(_episode_request())
    assert "/verify" not in _paths(episode.client)
    assert response.result is None and response.failure is not None
