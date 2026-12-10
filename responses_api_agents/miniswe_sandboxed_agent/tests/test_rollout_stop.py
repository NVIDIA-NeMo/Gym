# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Budget expiry uses the same process supervisor as other episode harnesses."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_gym.agents import AgentCloseSessionRequest, AgentSeedSessionRequest, RolloutStopRequest, SandboxSession
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.sandbox import SandboxExecResult
from responses_api_agents.miniswe_sandboxed_agent.harness import HarnessContext, MiniSWEConfig, MiniSWEHarness
from responses_api_agents.miniswe_sandboxed_agent.tests.test_sessions import (
    CLOSE_BODY,
    FakeHarness,
    capture_path,
    make_agent,
    response_stub,
    seed_body,
)


def test_stop_endpoint_before_activation_is_idempotent(tmp_path, monkeypatch):
    agent, client, sandbox, _, _ = make_agent(tmp_path, monkeypatch)
    assert client.post("/v1/agent_sessions", json=seed_body()).status_code == 200
    rollout = capture_path().split("/")[2]
    assert client.post(f"/rollouts/{rollout}/stop", json={"reason": "budget"}).json()["stopped"]
    assert not client.post(f"/rollouts/{rollout}/stop", json={"reason": "again"}).json()["stopped"]
    session = agent._session_records["ag-1"].state.session
    assert session.expire_reason == "budget"
    sandbox.disconnect.assert_not_awaited()
    assert client.post("/rollouts/unknown/stop", json={}).status_code == 404


@pytest.mark.parametrize("completed", [False, True])
def test_stop_response_preserves_completed_semantics(tmp_path, monkeypatch, completed):
    from responses_api_agents.miniswe_sandboxed_agent.harness import HarnessOutcome

    async def stopped(self, budget):
        session = self.kwargs["session"]
        assert session.expire_reason == "budget"
        assert session.expire_completed is completed
        # The harness boundary supplies the supervisor's timeout receipt.
        # Real process cleanup is exercised separately below.
        session.cleanup = {"timed_out": True, "return_code": None, "error": None}
        response = response_stub()
        response.status = "incomplete"
        return response, HarnessOutcome(reason="timeout"), {}

    agent, client, _, _, _ = make_agent(tmp_path, monkeypatch)
    monkeypatch.setattr(FakeHarness, "execute", stopped)
    assert client.post("/v1/agent_sessions", json=seed_body()).status_code == 200
    episode_cookies = dict(client.cookies)
    rollout = capture_path().split("/")[2]
    assert client.post(f"/rollouts/{rollout}/stop", json={"reason": "budget", "completed": completed}).json()[
        "stopped"
    ]
    # Stop is an out-of-band caller; the environment keeps its seeded cookie.
    client.cookies.update(episode_cookies)
    result = client.post(capture_path(), json={"input": "Do it"})
    assert result.status_code == 200, result.text
    response = result.json()
    assert response["status"] == ("completed" if completed else "incomplete")
    assert response["metadata"]["miniswe_termination"] == ("completed" if completed else "timeout")
    expected = {"reason": "budget", **({"completed": True} if completed else {})}
    assert json.loads(response["metadata"]["ng_rollout_stop"]) == expected
    assert client.post(capture_path(), json={"input": "Do it"}).json() == response
    assert client.post("/v1/agent_sessions/close", json=CLOSE_BODY).status_code == 200


def test_failed_close_retains_transport_for_retry(tmp_path, monkeypatch):
    agent, client, sandbox, provider, _ = make_agent(tmp_path, monkeypatch)
    assert client.post("/v1/agent_sessions", json=seed_body()).status_code == 200
    state = agent._session_records["ag-1"].state
    original_close = state.session.close
    monkeypatch.setattr(state.session, "close", AsyncMock(side_effect=RuntimeError("release failed")))
    with pytest.raises(RuntimeError, match="release failed"):
        client.post("/v1/agent_sessions/close", json=CLOSE_BODY)
    provider.aclose.assert_not_awaited()
    sandbox.disconnect.assert_not_awaited()
    assert agent._sessions[state.key] is state.state
    monkeypatch.setattr(state.session, "close", original_close)
    assert client.post("/v1/agent_sessions/close", json=CLOSE_BODY).status_code == 200
    provider.aclose.assert_awaited_once()
    assert state.key not in agent._sessions


async def test_stop_during_seed_is_delivered_before_activation(tmp_path, monkeypatch):
    agent, _, sandbox, _, connect = make_agent(tmp_path, monkeypatch)
    entered, release = asyncio.Event(), asyncio.Event()

    async def blocked_connect(*args, **kwargs):
        entered.set()
        await release.wait()
        return sandbox

    connect.side_effect = blocked_connect
    request = MagicMock(session={})
    seeding = asyncio.create_task(
        agent.seed_agent_session(request, AgentSeedSessionRequest.model_validate(seed_body()))
    )
    await asyncio.wait_for(entered.wait(), 5)
    rollout = capture_path().split("/")[2]
    assert (await agent.stop_rollout(rollout, RolloutStopRequest(reason="budget"))).stopped
    assert not (await agent.stop_rollout(rollout, RolloutStopRequest(reason="again"))).stopped
    release.set()
    await asyncio.wait_for(seeding, 5)
    state = agent._session_records["ag-1"].state
    assert state.session.expire_reason == "budget"
    assert not state.session.launch_started
    await agent.close_agent_session(request, AgentCloseSessionRequest.model_validate(CLOSE_BODY))


async def test_provider_error_during_auxiliary_process_cleanup_is_not_success(tmp_path):
    sandbox = SimpleNamespace(exec=AsyncMock(return_value=SandboxExecResult("", "", 0, error_type="timeout")))
    harness = MiniSWEHarness(
        sandbox=sandbox,
        context=HarnessContext(session_id="cleanup", instruction="inspect"),
        config=MiniSWEConfig(),
        params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        model_base_url="http://model/v1",
        model_name="model",
        directory=tmp_path,
    )
    with pytest.raises(RuntimeError, match="process cleanup failed: timeout"):
        await harness.close()


async def test_unconfirmed_supervisor_cleanup_refuses_capture(tmp_path):
    failure = RuntimeError("termination unconfirmed")
    sandbox = SimpleNamespace(
        exec=AsyncMock(return_value=SandboxExecResult("", "", 0)), upload=AsyncMock(), download=AsyncMock()
    )
    session = SimpleNamespace(
        execute=AsyncMock(side_effect=failure), cleanup_confirmed=False, termination_error=failure
    )
    harness = MiniSWEHarness(
        sandbox=sandbox,
        session=session,
        context=HarnessContext(session_id="cleanup", instruction="inspect"),
        config=MiniSWEConfig(),
        params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        model_base_url="http://model/v1",
        model_name="model",
        directory=tmp_path,
    )
    with pytest.raises(RuntimeError, match="termination unconfirmed") as raised:
        await harness.execute(30)
    assert raised.value is failure
    sandbox.download.assert_not_awaited()


@pytest.mark.parametrize("mode", ["before_launch", "running", "completed", "timeout"])
async def test_real_supervisor_keeps_sandbox_and_trajectory(tmp_path, runner_factory, mode):
    entered = asyncio.Event()
    calls = 0

    async def query(params):
        nonlocal calls
        calls += 1
        if calls == 1:
            return NeMoGymResponse(
                id="first",
                created_at=0,
                object="response",
                model="model",
                parallel_tool_calls=False,
                tools=[],
                tool_choice="auto",
                output=[
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "bash",
                        "arguments": json.dumps(
                            {
                                "command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
                                if mode == "completed"
                                else "echo preserved > preserved.txt"
                            }
                        ),
                        "status": "completed",
                    }
                ],
            )
        entered.set()
        await asyncio.Event().wait()

    harness = await runner_factory(
        context=HarnessContext(session_id="expiry-test", instruction="inspect"),
        config=MiniSWEConfig(),
        params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        query=query,
        model_name="model",
        directory=tmp_path / "artifacts",
        observability_enabled=True,
    )
    session = harness.session = SandboxSession(
        sandbox=harness.sandbox,
        session_dir=str(tmp_path / "supervisor"),
        workdir=harness.context.workdir,
        harness="mini-SWE",
    )
    if mode == "before_launch":
        assert await session.expire(timeout=5, reason="budget")
    task = asyncio.create_task(harness.execute(8 if mode == "timeout" else 120))
    if mode == "running":
        await asyncio.wait_for(entered.wait(), 30)
        assert await session.expire(timeout=5, reason="budget")
    response, outcome, extra = await asyncio.wait_for(task, 40)
    assert outcome.reason == ("completed" if mode == "completed" else "timeout"), outcome
    if mode != "completed":
        assert response.status == "incomplete"
    if mode in {"before_launch", "running"}:
        assert json.loads(response.metadata["ng_rollout_stop"]) == {"reason": "budget"}
    else:
        assert "ng_rollout_stop" not in (response.metadata or {})
    assert session.cleanup_confirmed
    assert not await session.expire(timeout=5, reason="again")
    assert harness.sandbox.directory.exists()
    assert entered.is_set() is (mode in {"running", "timeout"})
    if mode in {"running", "timeout"}:
        assert (harness.sandbox.directory / "preserved.txt").read_text().strip() == "preserved"
        assert extra["mini_swe_trajectory"]["messages"]
        assert len(response.output) == 2
