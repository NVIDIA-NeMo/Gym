# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise session HTTP routing, repeat activation and cancellation cleanup."""

import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.agents import AgentSeedSessionRequest
from nemo_gym.client import ServerClient
from nemo_gym.core import current_rollout_skips_token_capture
from responses_api_agents.saas_bench_agent.schemas import SaasBenchRunRequest
from responses_api_agents.saas_bench_agent.tests.test_v11 import configuration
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


def body():
    return SaasBenchRunRequest.model_validate(
        {
            "responses_create_params": {"input": "Complete the task"},
            "_ng_rollout_id": "rollout-1",
            "verifier_metadata": {
                "task_id": "fixture",
                "category_id": "Fixture",
                "source_sha256": "source",
                "purpose": "evaluation",
                "benchmark_version": "v1.1",
            },
        }
    )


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
    assert observed == [True]  # This untagged activation suppresses capture regardless of seed context.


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
async def test_failed_activation_does_not_poison_session_close(session_agent):
    state = await session_agent._seed_agent_session_state(AgentSeedSessionRequest.model_validate(seed()))

    async def failure():
        raise RuntimeError("worker crashed")

    state.activation = asyncio.create_task(failure())
    await asyncio.gather(state.activation, return_exceptions=True)
    assert (await session_agent._close_agent_session_state(state)).cleanup_confirmed


@pytest.mark.parametrize("failure", ["worker", "no_evidence", "missing_capture"])
def test_grpo_unavailable_actor_returns_untyped_503_and_close_succeeds(session_agent, monkeypatch, tmp_path, failure):
    from nemo_gym.core import ModelCallSampling, encode_model_sampling

    session_agent.config.purpose = "grpo"
    session_agent.config.training_capture_root = str(tmp_path / "capture")
    worker = (
        AsyncMock(side_effect=RuntimeError("worker unavailable"))
        if failure == "worker"
        else AsyncMock(
            return_value={
                "agent_output": "done",
                "native_trajectory": [],
                "training_judge_pending": failure == "missing_capture",
            }
        )
    )
    monkeypatch.setattr(SaasV11Agent, "_execute", worker)
    client = TestClient(session_agent.setup_webserver())
    assert client.post("/v1/agent_sessions", json=seed()).status_code == 200
    segment = encode_model_sampling(ModelCallSampling(temperature=1, top_p=1, max_output_tokens=4096))
    path = f"/ng-rollout/rollout-1/ng-sampling/{segment}/v1/responses"
    response = client.post(path, json=body().responses_create_params.model_dump(mode="json"))
    assert response.status_code == 503, response.text
    assert "failure_kind" not in response.json()
    closed = client.post(
        "/v1/agent_sessions/close", json={"agent_session_id": "session-1", "episode_id": {"rollout_id": "rollout-1"}}
    )
    assert closed.status_code == 200 and closed.json()["cleanup_confirmed"]


def test_sampling_binding_rejects_changes_before_saved_episode_reuse(session_agent, tmp_path):
    from nemo_gym.agents import AgentSessionConflictError
    from nemo_gym.core import ModelCallSampling

    session_agent.config.purpose = "grpo"
    session_agent.config.training_capture_root = str(tmp_path)
    first = ModelCallSampling(temperature=1, top_p=1, max_output_tokens=4096)
    session_agent._bind_sampling("rollout-1", first)
    session_agent._bind_sampling("rollout-1", first)
    with pytest.raises(AgentSessionConflictError, match="Sampling changed"):
        session_agent._bind_sampling("rollout-1", ModelCallSampling(temperature=1, top_p=1, max_output_tokens=8192))
