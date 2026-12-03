# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``report_agent_sandbox_oom``: the base agent answers a sandbox killed at its memory limit with a failed reply."""

import asyncio
import json
from dataclasses import dataclass
from itertools import chain, repeat
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import Body, Request
from fastapi.testclient import TestClient

from nemo_gym.agents.agent_outcome import AGENT_OUTCOME_METADATA_KEY, AgentOutcome, OutcomeAction, agent_outcome_policy
from nemo_gym.agents.base_responses_api_agent import (
    AgentCloseSessionResponse,
    AgentSeedSessionRequest,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    SimpleResponsesAPIAgent,
    report_sandbox_oom_close,
)
from nemo_gym.agents.utils import supervisor_client
from nemo_gym.agents.utils.sandbox_session import SandboxCommand, SandboxSession, observe_sandbox_oom
from nemo_gym.client.server_client import ServerClient
from nemo_gym.core.failure_kinds import (
    AGENT_ROUTE_FAILED,
    PROVIDER_IO_TIMEOUT,
    PROVIDER_OOM_KILLED,
    PROVIDER_STATUS_UNAVAILABLE,
)
from nemo_gym.core.failure_records import FailureReport
from nemo_gym.core.failure_transport import FailureHeader, RequestFailureLog
from nemo_gym.core.responses_api_types import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.failures import sandbox_failure
from nemo_gym.sandbox.providers.base import SandboxExecResult
from nemo_gym.trajectory.trajectory_record import (
    NG_AGENT_SANDBOX_OBSERVATION_KEY,
    AgentInvocation,
    AgentObservationBundle,
    SandboxObservation,
)


SEED = {
    "agent_session_id": "agent-session",
    "episode_id": {"rollout_id": "rollout"},
    "task_id": {"taskset": "test", "task_id": "task"},
}
CLOSE = {"agent_session_id": "agent-session", "episode_id": {"rollout_id": "rollout"}}
ACTIVATION = {"input": "Fix the code", "model": "policy"}
# The sandbox that every failure of these tests names.
SANDBOX = {"provider": "opensandbox", "sandbox_id": "task-5"}
OK = SandboxExecResult(stdout="", stderr="", return_code=0)
# The answer to the check a session runs after its launch command raised: the launch's supervisor never started.
NOT_STARTED = SandboxExecResult(stdout="", stderr="", return_code=1)


@pytest.fixture(autouse=True)
def confirmed_cleanup(monkeypatch):
    """The supervisor's receipt that a launch which ran has ended, for the sessions whose sandbox still answers."""
    receipt = {"cleanup_confirmed": True, "return_code": 0, "timed_out": False, "error": None}
    monkeypatch.setattr(supervisor_client, "read_text", AsyncMock(return_value=json.dumps(receipt)))


@dataclass
class _State(AgentSessionState):
    session: SandboxSession[str]
    task: asyncio.Task[NeMoGymResponse] | None = None
    observations: AgentObservationBundle | None = None


class _Agent(SimpleResponsesAPIAgent):
    """Runs each session's one activation in a ``SandboxSession`` and raises what the run failed with, as the
    adapters of sandboxed harnesses do. It tells the base nothing about its sandbox session."""

    sandbox: Any = None
    stage_activation: Any = None

    async def run(self, body):
        raise NotImplementedError

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> _State:
        session = SandboxSession(sandbox=self.sandbox, session_dir="/session", workdir="/app", harness="test")
        return _State(request=body, session=session)

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        state = self._require_agent_session(self._agent_session_id_from_request(request))
        if state.task is None:
            state.task = asyncio.create_task(self._activation(state))
        return (await asyncio.shield(state.task)).model_copy(deep=True)

    async def _activation(self, state: _State) -> NeMoGymResponse:
        rollout_id = state.request.episode_id.capture_key
        try:
            await state.session.execute(
                stage_activation=self.stage_activation or AsyncMock(return_value=SandboxCommand(argv=["harness"])),
                collect=AsyncMock(return_value="transcript"),
                timeout=10,
                close_timeout=1,
            )
        except BaseException:
            # An interrupted run and the subagent it started stay `incomplete`.
            state.observations = AgentObservationBundle(
                source="test",
                records=[
                    AgentInvocation(invocation_id=rollout_id, status="incomplete"),
                    AgentInvocation(invocation_id="child", parent_invocation_id=rollout_id, status="incomplete"),
                ],
            )
            raise
        raise AssertionError("these tests end every launch with a failure")

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        await state.session.close(timeout=1)
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id, agent_observations=state.observations
        )


class _StoppableAgent(_Agent):
    """An agent that returns its sandbox session for rollout stops."""

    def _rollout_sandbox_session(self, state: AgentSessionState) -> SandboxSession:
        return state.session


class _UnstoppableAgent(_Agent):
    """An agent that cannot stop a rollout and returns its sandbox session for the kill report alone."""

    def _sandbox_session(self, state: AgentSessionState) -> SandboxSession:
        return state.session


class _FailsAfterTheKill(_StoppableAgent):
    """Its activation ends with another failure than the kill that its sandbox session recorded."""

    async def _activation(self, state: _State) -> NeMoGymResponse:
        try:
            return await super()._activation(state)
        except NgFailureEvent as kill:
            raise sandbox_failure(operation="collect", failure_kind=PROVIDER_IO_TIMEOUT, **SANDBOX) from kill


def serve(agent_class: type[_Agent], *, report: bool, exec_results: list, stage_activation=None) -> TestClient:
    """A client of an agent of ``agent_class``. The agent's sandbox answers its commands with ``exec_results`` in
    turn, and every later command with success."""
    sandbox = AsyncMock(spec=AsyncSandbox)
    sandbox.exec.side_effect = chain(exec_results, repeat(OK))
    agent = agent_class(
        config=BaseResponsesAPIAgentConfig(
            host="", port=0, entrypoint="", name="agent", report_agent_sandbox_oom=report
        ),
        server_client=MagicMock(spec=ServerClient),
        sandbox=sandbox,
        stage_activation=stage_activation,
    )
    app = agent.setup_webserver()
    agent.setup_exception_middleware(app)
    return TestClient(app, raise_server_exceptions=False)


def confirmed_kill(confirmation: str) -> tuple[NgFailureEvent, list]:
    """The provider's confirmation of the kill, and the answers of the sandbox's commands that lead to it."""
    kill = sandbox_failure(operation="exec", failure_kind=PROVIDER_OOM_KILLED, **SANDBOX)
    if confirmation == "launch":
        return kill, [kill]
    # The launch's status becomes unavailable, and the provider confirms the kill on every ask of the start check.
    lost = sandbox_failure(operation="command status", failure_kind=PROVIDER_STATUS_UNAVAILABLE, **SANDBOX)
    return kill, [lost, kill, kill, kill]


def test_the_setting_is_off_by_default() -> None:
    config = BaseResponsesAPIAgentConfig(host="", port=0, entrypoint="", name="agent")
    assert config.report_agent_sandbox_oom is False


@pytest.mark.parametrize("agent_class", [_StoppableAgent, _UnstoppableAgent])
@pytest.mark.parametrize("confirmation", ["launch", "next command"])
def test_a_sandbox_killed_at_its_memory_limit_is_a_failed_reply_of_that_kind(
    monkeypatch, agent_class, confirmation
) -> None:
    """With the setting, the activation of a sandbox that the provider confirms killed at its memory limit answers
    `failed` with the failure kind provider_oom_killed, which the default `agent_outcome_policy` verifies. That holds
    when the launch command reports the kill and when the provider confirms it on the session's next command. The
    reply and the close hold the sandbox's `oom` observation, and every reply to the activation is the same."""
    monkeypatch.setattr("nemo_gym.agents.utils.setup_retry.asyncio.sleep", AsyncMock())
    kill, exec_results = confirmed_kill(confirmation)
    client = serve(agent_class, report=True, exec_results=exec_results)
    with client:
        assert client.post("/v1/agent_sessions", json=SEED).status_code == 200
        reply = client.post("/v1/responses", json=ACTIVATION)
        assert reply.status_code == 200, reply.text
        retried = client.post("/v1/responses", json=ACTIVATION)
        assert retried.status_code == 200, retried.text
        closed = client.post("/v1/agent_sessions/close", json=CLOSE)
        assert closed.status_code == 200, closed.text

    response = NeMoGymResponse.model_validate(reply.json())
    assert (response.status, response.output, response.usage, response.model) == ("failed", [], None, "policy")
    observation = SandboxObservation(role="agent", outcome="oom", stage="agent", failure_id=kill.event_id, **SANDBOX)
    assert response.metadata == {
        NG_AGENT_SANDBOX_OBSERVATION_KEY: observation.model_dump_json(exclude_none=True),
        AGENT_OUTCOME_METADATA_KEY: AgentOutcome(failure_kind=PROVIDER_OOM_KILLED).model_dump_json(exclude_none=True),
    }
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY
    assert retried.json() == reply.json()
    # Both replies carry the kill as an observed failure that they do not select, in the body and in the header.
    for report in (
        FailureReport.model_validate(reply.json()["failure_report"]),
        *map(FailureHeader.decode, (reply.headers, retried.headers)),
    ):
        assert report.failure_id is None
        assert report.events[kill.event_id].failure_kind == PROVIDER_OOM_KILLED
    records = closed.json()["agent_observations"]["records"]
    assert records[2:] == [observation.model_dump(mode="json")]
    # The run's own record says what the reply says; the subagent's record keeps its status.
    assert [(record["invocation_id"], record["status"], record["error_type"]) for record in records[:2]] == [
        ("rollout", "failed", "server_error"),
        ("child", "incomplete", None),
    ]


def test_without_the_setting_the_kill_is_the_activations_error() -> None:
    kill = sandbox_failure(operation="exec", failure_kind=PROVIDER_OOM_KILLED, **SANDBOX)
    client = serve(_StoppableAgent, report=False, exec_results=[kill])
    with client:
        assert client.post("/v1/agent_sessions", json=SEED).status_code == 200
        reply = client.post("/v1/responses", json=ACTIVATION)
        closed = client.post("/v1/agent_sessions/close", json=CLOSE)

    assert reply.status_code == 500 and reply.json() == repr(kill)
    report = FailureHeader.decode(reply.headers)
    route_failure = report.events[report.failure_id]
    assert (route_failure.failure_kind, route_failure.cause_id) == (AGENT_ROUTE_FAILED, kill.event_id)
    records = closed.json()["agent_observations"]["records"]
    assert [(record["kind"], record["status"]) for record in records] == [("agent_invocation", "incomplete")] * 2


@pytest.mark.parametrize("case", ["another kind", "kill while staging", "no sandbox session"])
def test_with_the_setting_other_failures_stay_the_activations_error(case) -> None:
    """The reply is only for the kill that the agent's sandbox session recorded while the harness ran. A sandbox
    failure of another kind, a kill before the launch, and the kill of an agent that returns no sandbox session to
    the base all end the activation with the failure, as without the setting."""
    kind = PROVIDER_IO_TIMEOUT if case == "another kind" else PROVIDER_OOM_KILLED
    failure = sandbox_failure(operation="exec", failure_kind=kind, **SANDBOX)
    staging = case == "kill while staging"
    client = serve(
        _Agent if case == "no sandbox session" else _StoppableAgent,
        report=True,
        exec_results=[] if staging else [failure, NOT_STARTED],
        stage_activation=AsyncMock(side_effect=failure) if staging else None,
    )
    with client:
        assert client.post("/v1/agent_sessions", json=SEED).status_code == 200
        reply = client.post("/v1/responses", json=ACTIVATION)
        closed = client.post("/v1/agent_sessions/close", json=CLOSE)

    assert reply.status_code == 500 and reply.json() == repr(failure)
    report = FailureHeader.decode(reply.headers)
    assert report.events[report.failure_id].cause_id == failure.event_id
    assert all(record["kind"] == "agent_invocation" for record in closed.json()["agent_observations"]["records"])


def test_with_the_setting_a_failure_after_the_recorded_kill_stays_the_activations_error() -> None:
    """The reply is only for the failure that the sandbox session recorded as the kill. An activation that ends with
    another failure, raised from that kill, ends with that other failure, although the session holds a kill."""
    kill = sandbox_failure(operation="exec", failure_kind=PROVIDER_OOM_KILLED, **SANDBOX)
    client = serve(_FailsAfterTheKill, report=True, exec_results=[kill])
    with client:
        assert client.post("/v1/agent_sessions", json=SEED).status_code == 200
        reply = client.post("/v1/responses", json=ACTIVATION)

    assert reply.status_code == 500, reply.text
    report = FailureHeader.decode(reply.headers)
    raised = report.events[report.events[report.failure_id].cause_id]
    assert (raised.failure_kind, raised.cause_id) == (PROVIDER_IO_TIMEOUT, kill.event_id)


def test_report_sandbox_oom_adds_the_outcome_and_the_observation_to_a_failed_reply() -> None:
    """An adapter that builds its own reply gets the same fields: its metadata is kept, and the report holds the
    failures observed for the request."""
    agent = _Agent(
        config=BaseResponsesAPIAgentConfig(host="", port=0, entrypoint="", name="agent"),
        server_client=MagicMock(spec=ServerClient),
    )
    kill = sandbox_failure(operation="exec", failure_kind=PROVIDER_OOM_KILLED, **SANDBOX)
    response = NeMoGymResponse(
        id="resp_1",
        created_at=0,
        model="policy",
        object="response",
        output=[],
        status="failed",
        tool_choice="auto",
        tools=[],
        parallel_tool_calls=True,
        metadata={"harness_execution": "sandbox"},
    )

    with RequestFailureLog.capture():
        observation = observe_sandbox_oom(kill)
        reported = agent.report_sandbox_oom(response, observation)

    assert reported.metadata == {
        "harness_execution": "sandbox",
        NG_AGENT_SANDBOX_OBSERVATION_KEY: observation.model_dump_json(exclude_none=True),
        AGENT_OUTCOME_METADATA_KEY: '{"failure_kind":"provider_oom_killed"}',
    }
    report = FailureReport.model_validate(reported.model_dump(mode="json")["failure_report"])
    assert report.failure_id is None and list(report.events) == [kill.event_id]
    assert response.metadata == {"harness_execution": "sandbox"}


@pytest.mark.parametrize("own", ["oom", "failed", None])
def test_the_close_adds_no_second_oom_observation_of_the_agent_sandbox(own) -> None:
    """An adapter whose own bundle already reports its sandbox's `oom` outcome keeps that observation alone. Another
    outcome of the agent sandbox, and a verifier's sandbox, do not stand for the kill."""
    observation = SandboxObservation(role="agent", outcome="oom", stage="agent", failure_id="kill")
    records = [SandboxObservation(role="verifier", outcome="oom")]
    if own is not None:
        records.append(SandboxObservation(role="agent", outcome=own, **SANDBOX))
    result = AgentCloseSessionResponse(
        agent_session_id="agent-session", agent_observations=AgentObservationBundle(source="test", records=records)
    )

    reported = report_sandbox_oom_close(result, observation).agent_observations.records

    assert reported == (records if own == "oom" else [*records, observation])
    assert result.agent_observations.records == records


def test_the_close_marks_only_the_top_level_invocations_that_the_kill_left_incomplete() -> None:
    """An earlier activation's completed invocation and a subagent's invocation keep their status."""
    records = [
        AgentInvocation(invocation_id="first", status="completed"),
        AgentInvocation(invocation_id="second", status="incomplete", error_type="timeout"),
        AgentInvocation(invocation_id="child", parent_invocation_id="second", status="incomplete"),
    ]
    result = AgentCloseSessionResponse(
        agent_session_id="agent-session", agent_observations=AgentObservationBundle(source="test", records=records)
    )
    observation = SandboxObservation(role="agent", outcome="oom", stage="agent", failure_id="kill")

    reported = report_sandbox_oom_close(result, observation).agent_observations.records

    assert [(record.status, record.error_type) for record in reported[:3]] == [
        ("completed", None),
        ("failed", "server_error"),
        ("incomplete", None),
    ]
    assert records[1].status == "incomplete"


def test_a_close_without_observations_stays_without_them() -> None:
    result = AgentCloseSessionResponse(agent_session_id="agent-session")
    observation = SandboxObservation(role="agent", outcome="oom", stage="agent", failure_id="kill")
    assert report_sandbox_oom_close(result, observation) is result
