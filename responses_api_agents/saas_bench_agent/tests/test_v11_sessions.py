# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise session HTTP routing, repeat activation and cancellation cleanup."""

import asyncio
import json
import sys
from http.cookies import SimpleCookie
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from environment_servers.saas_bench import app as environment
from nemo_gym.agents import AgentSeedSessionRequest
from nemo_gym.client import ServerClient
from nemo_gym.core import current_rollout_skips_token_capture
from responses_api_agents.saas_bench_agent.tests.test_v11 import configuration
from responses_api_agents.saas_bench_agent.tests.test_v11_rewards import body
from responses_api_agents.saas_bench_agent.v11_app import SaasV11Agent
from responses_api_agents.saas_bench_agent.v11_runtime import RELEASE


@pytest.fixture
def session_agent(tmp_path, monkeypatch):
    for name in list(sys.modules):
        if name == "saas_bench" or name.startswith("saas_bench."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(RELEASE))
    monkeypatch.setattr(SaasV11Agent, "_prepare_runtime", lambda self: None)
    return SaasV11Agent(config=configuration(tmp_path), server_client=MagicMock(spec=ServerClient))


def seed():
    request = body()
    request.verifier_metadata["purpose"] = "evaluation"
    row = request.model_dump(mode="json")
    return {
        "agent_session_id": "session-1",
        "episode_id": {"rollout_id": "rollout-1"},
        "task_id": {"taskset": "saas", "task_id": "fixture"},
        "agent_context": {"values": {"row": row}},
    }


def test_http_sessions_activate_once_and_close_fences_retries(session_agent, monkeypatch):
    execute = AsyncMock(return_value={"agent_output": "done", "native_trajectory": []})
    monkeypatch.setattr(SaasV11Agent, "_execute", execute)
    client = TestClient(session_agent.setup_webserver())
    assert client.post("/run", json={}).status_code == 404
    assert client.post("/v1/agent_sessions", json=seed()).status_code == 200
    assert client.post("/v1/agent_sessions", json=seed()).status_code == 200
    params = body().responses_create_params.model_dump(mode="json")
    path = "/ng-rollout/rollout-1/v1/responses"
    first = client.post(path, json=params)
    second = client.post(path, json=params)
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert execute.await_count == 1
    wrong = dict(params, input="Different task")
    assert client.post(path, json=wrong).status_code == 409
    assert client.post("/ng-rollout/other/v1/responses", json=params).status_code == 409
    closed = client.post(
        "/v1/agent_sessions/close",
        json={
            "agent_session_id": "session-1",
            "episode_id": {"rollout_id": "rollout-1"},
        },
    )
    assert closed.status_code == 200 and closed.json()["cleanup_confirmed"]
    assert closed.json()["agent_observations"]["gaps"]
    assert client.post(path, json=params).status_code == 409


def test_activation_without_seed_and_unknown_context_are_rejected(session_agent):
    client = TestClient(session_agent.setup_webserver())
    assert client.post("/ng-rollout/rollout-1/v1/responses", json={"input": "task"}).status_code == 409
    data = seed()
    data["agent_context"]["values"]["unsupported"] = "must not be ignored"
    assert client.post("/v1/agent_sessions", json=data).status_code == 422


@pytest.mark.parametrize("skip", [False, True])
def test_session_preserves_validation_capture_suppression(session_agent, monkeypatch, skip):
    observed = []

    async def execute(self, row):
        observed.append(current_rollout_skips_token_capture())
        return {"agent_output": "done", "native_trajectory": []}

    monkeypatch.setattr(SaasV11Agent, "_execute", execute)
    client = TestClient(session_agent.setup_webserver())
    data = seed()
    data["agent_context"]["values"]["row"]["_ng_skip_token_capture"] = skip
    assert client.post("/v1/agent_sessions", json=data).status_code == 200
    response = client.post(
        "/ng-rollout/rollout-1/v1/responses", json=body().responses_create_params.model_dump(mode="json")
    )
    assert response.status_code == 200
    assert observed == [skip]


@pytest.mark.asyncio
async def test_close_waits_for_cancelled_worker_cleanup(session_agent):
    state = await session_agent._seed_agent_session_state(AgentSeedSessionRequest.model_validate(seed()))
    ready = asyncio.Event()
    cleaned = asyncio.Event()

    async def worker():
        try:
            ready.set()
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    state.activation = asyncio.create_task(worker())
    await ready.wait()
    result = await session_agent._close_agent_session_state(state)
    assert cleaned.is_set() and result.cleanup_confirmed


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_environment_closes_session_after_activation_even_on_failure(tmp_path, monkeypatch, failure):
    server = environment.SaasBenchEnvironmentServer(
        config=configuration(tmp_path),
        server_client=MagicMock(spec=ServerClient),
    )
    calls = []
    (tmp_path / "result.json").write_text(json.dumps({"agent_output": "done"}))

    async def post(**kwargs):
        calls.append(kwargs)
        if kwargs["url_path"].endswith("/v1/responses") and failure:
            raise RuntimeError("model transport unavailable")
        return SimpleNamespace(cookies=SimpleCookie(), payload={"cleanup_confirmed": True})

    async def get_json(response):
        return response.payload

    server.server_client.post = post
    monkeypatch.setattr(environment, "raise_for_status", AsyncMock())
    monkeypatch.setattr(environment, "get_response_json", get_json)
    if failure:
        with pytest.raises(RuntimeError, match="transport"):
            await server._invoke_worker(body(), tmp_path, "rollout-1")
    else:
        assert (await server._invoke_worker(body(), tmp_path, "rollout-1"))["agent_output"] == "done"
    assert [call["url_path"] for call in calls] == [
        "/v1/agent_sessions",
        "/ng-rollout/rollout-1/v1/responses",
        "/v1/agent_sessions/close",
    ]
    row = calls[0]["json"]["agent_context"]["values"]["row"]
    assert row["_ng_model_sampling"]["max_output_tokens"] == 16384


@pytest.mark.asyncio
async def test_environment_reuses_completed_artifacts_and_rejects_changed_binding(tmp_path, monkeypatch):
    server = environment.SaasBenchEnvironmentServer(
        config=configuration(tmp_path),
        server_client=MagicMock(spec=ServerClient),
    )
    calls = []

    async def invoke(self, request, output, rollout_id):
        calls.append(rollout_id)
        result = {"status": "completed", "agent_output": "done"}
        (output / "result.json").write_text(json.dumps(result))
        (output / "session-closed.json").write_text(json.dumps({"rollout_id": rollout_id}))
        return result

    monkeypatch.setattr(environment.SaasBenchEnvironmentServer, "_invoke_worker", invoke)
    output = tmp_path / "episode"
    first = await server._episode(body(), output, "original", "rollout-1")
    assert await server._episode(body(), output, "original", "rollout-1") == first
    assert calls == ["rollout-1"]
    with pytest.raises(ValueError, match="different environment inputs"):
        await server._episode(body(), output, "changed", "rollout-1")


def test_environment_rejects_malformed_http_request(tmp_path):
    server = environment.SaasBenchEnvironmentServer(
        config=configuration(tmp_path),
        server_client=MagicMock(spec=ServerClient),
    )
    assert TestClient(server.setup_webserver()).post("/run", json={}).status_code == 422
