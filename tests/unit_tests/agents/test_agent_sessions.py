# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, ValidationError

from nemo_gym.agents.agent_activation_types import AgentContinuationCapabilities
from nemo_gym.agents.base_responses_api_agent import (
    AGENT_OWNED_SANDBOX_ID_HEADER,
    ROLLOUT_STOP_METADATA_KEY,
    ROLLOUT_STOP_TIMEOUT_SECONDS,
    AgentCloseSessionRequest,
    AgentCloseSessionResponse,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSeedSessionResponse,
    AgentSessionCapabilitiesResponse,
    AgentSessionConflictError,
    AgentSessionState,
    RolloutStopRequest,
    RolloutStopResponse,
    SimpleResponsesAPIAgent,
)
from nemo_gym.agents.testing.agent_session_conformance import check_agent_seed_rejected
from nemo_gym.agents.utils.sandbox_session import ExpiryUnsupportedError, SandboxSession
from nemo_gym.core.episode_types import EpisodeId, TaskId
from nemo_gym.core.responses_api_types import NeMoGymResponse
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.providers.base import SandboxHandle, SandboxSpec
from nemo_gym.sandbox.providers.docker.provider import DockerProvider
from nemo_gym.sandbox.providers.registry import get_provider_class
from nemo_gym.server_runtime.agent_context import AgentContext, AgentContextArtifact
from nemo_gym.server_runtime.tool_access import DirectHTTPToolAccess, MCPStreamableHTTPConnection, MCPToolAccess
from nemo_gym.trajectory.trajectory_record import (
    AgentInvocation,
    AgentObservationBundle,
    SandboxObservation,
    TrajectoryRecord,
    TrajectoryTurn,
)


class _Agent(SimpleResponsesAPIAgent):
    async def responses(self, body):
        raise NotImplementedError

    async def run(self, body):
        raise NotImplementedError


def _seed_request(*, tool_accesses=None, agent_context=None) -> AgentSeedSessionRequest:
    return AgentSeedSessionRequest(
        agent_session_id="agent-session",
        episode_id=EpisodeId(rollout_id="rollout", attempt=2),
        task_id=TaskId(taskset="test", task_id="task"),
        tool_accesses=tool_accesses or [],
        agent_context=agent_context,
    )


def test_agent_session_rejects_duplicate_tool_names() -> None:
    duplicate = [
        MCPToolAccess(
            name="tools",
            required=True,
            connection=MCPStreamableHTTPConnection(url="http://resources:8000/mcp"),
        ),
        DirectHTTPToolAccess(
            name="tools",
            required=False,
            base_url="http://resources:8000",
        ),
    ]

    with pytest.raises(ValidationError, match="names must be unique"):
        _seed_request(tool_accesses=duplicate)


def test_episode_tool_access_overrides_configured_access_by_name() -> None:
    configured = DirectHTTPToolAccess(
        name="memory",
        required=True,
        base_url="http://configured:8000",
    )
    episode = MCPToolAccess(
        name="memory",
        required=True,
        connection=MCPStreamableHTTPConnection(url="http://episode:8000/mcp"),
    )
    agent = _Agent.model_construct(
        config=MagicMock(tool_accesses=[configured]),
        server_client=MagicMock(),
    )

    assert agent.effective_tool_accesses(_seed_request(tool_accesses=[episode])) == [episode]


def test_base_agent_exposes_unimplemented_session_routes() -> None:
    agent = _Agent.model_construct(config=MagicMock(num_workers=1), server_client=MagicMock())
    request = MagicMock()
    # A configuration that routes episodes to an agent without sessions fails each episode once, not on retry.
    detail = check_agent_seed_rejected(agent.setup_webserver(), _seed_request())
    assert detail == "This agent does not implement episode sessions"
    assert agent._session_records == {}
    with pytest.raises(NotImplementedError, match="does not implement"):
        asyncio.run(
            agent.close_agent_session(
                request,
                AgentCloseSessionRequest(
                    agent_session_id="agent-session",
                    episode_id=EpisodeId(rollout_id="rollout", attempt=2),
                ),
            )
        )

    paths = agent.setup_webserver().openapi()["paths"]
    assert "/v1/agent_sessions" in paths
    assert "/v1/agent_sessions/close" in paths
    assert "/v1/agent_sessions/capabilities" in paths


def test_the_capabilities_route_declares_continuation_without_seeding() -> None:
    """An environment server asks before provisioning: a multi-step run that must continue one harness session
    is refused up front for an adapter that answers without ``continuation``, as Harbor refuses
    ``resume_trajectory`` for an agent without ``SUPPORTS_RESUME`` before any environment spend."""

    class _Continues(_Agent):
        def supports_task_tool_context(self) -> bool:
            return True

        def _agent_continuation_capabilities(self):
            return AgentContinuationCapabilities(observations=["trajectory", "timing"])

    for agent_cls, expected in (
        (_Agent, AgentSessionCapabilitiesResponse()),
        (
            _Continues,
            AgentSessionCapabilitiesResponse(
                supports_task_tool_context=True,
                continuation=AgentContinuationCapabilities(observations=["trajectory", "timing"]),
            ),
        ),
    ):
        agent = agent_cls.model_construct(config=MagicMock(num_workers=1), server_client=MagicMock())
        reply = TestClient(agent.setup_webserver()).get("/v1/agent_sessions/capabilities")
        assert reply.status_code == 200
        assert AgentSessionCapabilitiesResponse.model_validate(reply.json()) == expected
        # Asking seeds nothing.
        assert agent._session_records == {}


class _GrantCheckingAgent(_Agent):
    """Serves sessions without tool grants and refuses a seed that requires one."""

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> AgentSessionState:
        if body.tool_accesses:
            raise AgentSeedRejectedError("this agent cannot use tool grants")
        return AgentSessionState(request=body)


class _PlainValueErrorAgent(_Agent):
    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> AgentSessionState:
        raise ValueError("this agent cannot use tool grants")


_REQUIRED_GRANT = [
    MCPToolAccess(
        name="resources",
        required=True,
        connection=MCPStreamableHTTPConnection(url="http://resources:8000/mcp"),
    )
]


def test_a_rejected_seed_is_still_a_value_error() -> None:
    rejected = AgentSeedRejectedError("unsupported")

    assert isinstance(rejected, ValueError)
    assert rejected.status_code == 422
    assert rejected.detail == "unsupported"


def test_an_agent_session_conflict_is_a_409_and_still_a_value_error() -> None:
    conflict = AgentSessionConflictError("episode_id does not match the seeded agent session")

    assert isinstance(conflict, HTTPException) and isinstance(conflict, ValueError)
    assert conflict.status_code == 409
    assert conflict.detail == "episode_id does not match the seeded agent session"


def test_an_unsupported_seed_fails_with_a_terminal_422_and_keeps_no_session() -> None:
    agent = _GrantCheckingAgent.model_construct(config=MagicMock(num_workers=1), server_client=MagicMock())
    app = agent.setup_webserver()

    detail = check_agent_seed_rejected(app, _seed_request(tool_accesses=_REQUIRED_GRANT))

    assert detail == "this agent cannot use tool grants"
    assert agent._session_records == {}
    # The refusal bound nothing, so the same ID can still be seeded with a request the agent supports.
    assert TestClient(app).post("/v1/agent_sessions", json=_seed_request().model_dump(mode="json")).status_code == 200


@pytest.mark.parametrize(
    ("agent_class", "detail"),
    [
        (_Agent, "This agent does not implement episode sessions"),
        (_GrantCheckingAgent, "this agent cannot use tool grants"),
    ],
)
def test_a_refused_seed_logs_its_reason_once(caplog, agent_class, detail) -> None:
    """FastAPI answers the 422 inside the router, so the exception middleware never logs the refusal."""
    agent = agent_class.model_construct(config=MagicMock(num_workers=1), server_client=MagicMock())

    with caplog.at_level(logging.WARNING, logger="nemo_gym.agents.base_responses_api_agent"):
        check_agent_seed_rejected(agent.setup_webserver(), _seed_request(tool_accesses=_REQUIRED_GRANT))

    [record] = [record for record in caplog.records if record.name == "nemo_gym.agents.base_responses_api_agent"]
    assert record.levelno == logging.WARNING
    assert record.getMessage() == f"Refused agent session seed agent-session: {detail}"


def test_the_check_catches_a_seed_refusal_that_would_be_retried() -> None:
    agent = _PlainValueErrorAgent.model_construct(config=MagicMock(num_workers=1), server_client=MagicMock())

    with pytest.raises(AssertionError, match="terminal 422 from AgentSeedRejectedError, got 500"):
        check_agent_seed_rejected(agent.setup_webserver(), _seed_request(tool_accesses=_REQUIRED_GRANT))


def test_the_check_requires_a_422_with_a_string_detail() -> None:
    # An app without the session route answers 404, which is final but is not a refusal.
    with pytest.raises(AssertionError, match="terminal 422 from AgentSeedRejectedError, got 404"):
        check_agent_seed_rejected(FastAPI(), _seed_request())

    # A request validation error is also 422, but its detail is a list of errors, not the agent's reason.
    invalid = FastAPI()

    @invalid.post("/v1/agent_sessions")
    async def seed() -> JSONResponse:
        return JSONResponse({"detail": [{"msg": "field required"}]}, status_code=422)

    with pytest.raises(AssertionError, match="must carry a string detail"):
        check_agent_seed_rejected(invalid, _seed_request())


def test_close_response_carries_the_harness_trajectory() -> None:
    """The close returns the harness's own turns next to its observations; an older harness's reply still validates."""
    trajectory = TrajectoryRecord(
        task_id="task",
        rollout_id="rollout",
        turns=[
            TrajectoryTurn(
                invocation_id="root", task_id="task", rollout_id="rollout", turn_no=1, timestamp=1.0, step_count=2
            )
        ],
    )
    close = AgentCloseSessionResponse(agent_session_id="agent-session", trajectory=trajectory)
    wire = close.model_dump(mode="json")
    assert wire["trajectory"]["turns"][0]["step_count"] == 2
    assert AgentCloseSessionResponse.model_validate(wire) == close
    assert AgentCloseSessionResponse.model_validate({"agent_session_id": "agent-session"}).trajectory is None


def test_seed_response_carries_the_harness_task_tool_context_declaration() -> None:
    """The environment server refuses a task with MCP servers or skills to a harness that answers False here."""

    class _Seeded(_Agent):
        async def _seed_agent_session_state(self, body):
            return AgentSessionState(request=body)

    class _ReadsTaskTools(_Seeded):
        def supports_task_tool_context(self) -> bool:
            return True

    for agent_cls, declared in ((_Seeded, False), (_ReadsTaskTools, True)):
        agent = agent_cls.model_construct(config=MagicMock(num_workers=1), server_client=MagicMock())
        response = asyncio.run(agent.seed_agent_session(MagicMock(session={}), _seed_request()))
        assert response == AgentSeedSessionResponse(
            agent_session_id="agent-session", supports_task_tool_context=declared
        )
    # The field has a default so an older harness's reply still validates, as not supporting it.
    assert AgentSeedSessionResponse.model_validate({"agent_session_id": "x"}).supports_task_tool_context is False


@pytest.mark.parametrize(
    "provider_name, owned, started, controller_on_state, reports_id",
    [
        ("docker", True, True, False, True),
        ("docker", True, True, True, True),
        ("local", True, True, True, False),
        ("custom", True, True, True, False),
        ("docker", False, True, False, False),
        ("docker", True, False, False, False),
    ],
    ids=["rollout controller", "seeded controller", "local", "custom Docker wrapper", "borrowed", "unstarted"],
)
async def test_agent_seed_identifies_its_own_isolated_harness_sandbox(
    monkeypatch: pytest.MonkeyPatch,
    provider_name: str,
    owned: bool,
    started: bool,
    controller_on_state: bool,
    reports_id: bool,
) -> None:
    monkeypatch.setattr("nemo_gym.sandbox.providers.docker.provider._require_docker", lambda: "docker")

    class WrappedDocker(DockerProvider):
        pass

    provider = WrappedDocker() if provider_name == "custom" else get_provider_class(provider_name)()
    sandbox = AsyncSandbox(provider)
    if started:
        # Return a concrete provider handle without invoking Docker or launching a process.
        handle = SandboxHandle(provider_name=provider_name, sandbox_id="id/1", raw=None)
        monkeypatch.setattr(provider, "create", AsyncMock(return_value=handle))
        await sandbox.start(SandboxSpec())
    session = SandboxSession(
        sandbox=sandbox, owns_sandbox=owned, workdir="/app", session_dir="/session", harness="test"
    )

    class Agent(_GrantCheckingAgent):
        def _rollout_sandbox_session(self, state: AgentSessionState) -> SandboxSession:
            return session

    @dataclass
    class SandboxState(AgentSessionState):
        session: SandboxSession

    class AgentWithoutRolloutStop(_GrantCheckingAgent):
        calls_model_from_sandbox = True

        async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> AgentSessionState:
            return SandboxState(request=body, session=session)

    agent_class = AgentWithoutRolloutStop if controller_on_state else Agent
    agent = agent_class.model_construct(config=MagicMock(num_workers=1), server_client=MagicMock())
    request = MagicMock(session={})
    for _ in range(2):
        response = Response()
        await agent.seed_agent_session(request, _seed_request(), response)
        assert response.headers.get(AGENT_OWNED_SANDBOX_ID_HEADER) == ("id%2F1" if reports_id else None)


def test_agent_session_seed_carries_the_tasks_agent_timeout() -> None:
    """The environment server hands the task's `[agent].timeout_sec` to the harness in the seed."""
    seed = _seed_request()
    assert seed.agent_timeout_sec is None and "agent_timeout_sec" in seed.model_dump(mode="json")
    timed = AgentSeedSessionRequest.model_validate({**seed.model_dump(mode="json"), "agent_timeout_sec": 900.0})
    assert timed.agent_timeout_sec == 900.0
    with pytest.raises(ValidationError):
        AgentSeedSessionRequest.model_validate({**seed.model_dump(mode="json"), "agent_timeout_sec": 0})


class _MediaContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    media: AgentContextArtifact
    tag: str = ""


@dataclass
class _MediaState(AgentSessionState):
    context: _MediaContext | None = None


class _MediaAgent(_Agent):
    """Declares the context it reads: a required media artifact and an optional tag."""

    agent_context_model = _MediaContext

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> AgentSessionState:
        return _MediaState(request=body, context=self.parse_agent_context(body))


def _context_agent(agent_class: type[_Agent]) -> _Agent:
    return agent_class.model_construct(config=MagicMock(num_workers=1), server_client=MagicMock())


def test_a_seed_without_agent_context_keeps_its_wire_form() -> None:
    without_context = _seed_request().model_dump(mode="json")
    assert "agent_context" not in without_context
    # An agent server that predates agent_context forbids the key, so an empty context is sent as none.
    assert _seed_request(agent_context=AgentContext()).model_dump(mode="json") == without_context
    seed = _seed_request(agent_context=AgentContext(values={"tag": "figqa2"}))
    assert AgentSeedSessionRequest.model_validate(seed.model_dump(mode="json")) == seed


def test_an_agent_that_declares_no_context_refuses_one() -> None:
    agent = _context_agent(_GrantCheckingAgent)
    app = agent.setup_webserver()

    detail = check_agent_seed_rejected(
        app, _seed_request(agent_context=AgentContext(artifacts={"media": {"path": "figs/1"}}))
    )

    assert detail == "This agent does not accept agent_context; it was sent ['media']"
    assert agent._session_records == {}
    # An empty context sends nothing, so the agent still seeds.
    seed = _seed_request(agent_context=AgentContext())
    assert TestClient(app).post("/v1/agent_sessions", json=seed.model_dump(mode="json")).status_code == 200


def test_an_agent_reads_the_context_it_declares() -> None:
    agent = _context_agent(_MediaAgent)
    seed = _seed_request(agent_context=AgentContext(values={"tag": "figqa2"}, artifacts={"media": {"path": "figs/1"}}))

    response = TestClient(agent.setup_webserver()).post("/v1/agent_sessions", json=seed.model_dump(mode="json"))

    assert response.status_code == 200
    state = agent._session_state("agent-session")
    assert state.context == _MediaContext(media=AgentContextArtifact(path="figs/1"), tag="figqa2")


def test_sessions_in_one_episode_keep_their_own_context() -> None:
    agent = _context_agent(_MediaAgent)
    client = TestClient(agent.setup_webserver())
    seeds = [
        _seed_request(
            agent_context=AgentContext(values={"tag": role}, artifacts={"media": {"path": f"figs/{role}"}})
        ).model_copy(update={"agent_session_id": role})
        for role in ("user", "assistant")
    ]
    for seed in seeds:
        assert client.post("/v1/agent_sessions", json=seed.model_dump(mode="json")).status_code == 200

    # Seeding another participant must not replace the first participant's context or break its retry.
    assert client.post("/v1/agent_sessions", json=seeds[0].model_dump(mode="json")).status_code == 200
    for seed in seeds:
        state = agent._session_state(seed.agent_session_id)
        assert state.request.episode_id == seeds[0].episode_id
        assert state.context == _MediaContext(
            media=AgentContextArtifact(path=f"figs/{seed.agent_session_id}"), tag=seed.agent_session_id
        )
    changed = seeds[0].model_copy(update={"agent_context": seeds[1].agent_context})
    assert client.post("/v1/agent_sessions", json=changed.model_dump(mode="json")).status_code == 409
    assert agent._session_state("user").context.tag == "user"
    assert agent._session_state("assistant").context.tag == "assistant"


@pytest.mark.parametrize(
    ("context", "detail"),
    [
        (None, "agent_context does not satisfy _MediaContext: media: Field required"),
        (
            AgentContext(values={"tag": "figqa2"}),
            "agent_context does not satisfy _MediaContext: media: Field required",
        ),
        (
            AgentContext(values={"dpi": 170}, artifacts={"media": {"path": "figs/1"}}),
            "This agent does not accept agent_context keys ['dpi']",
        ),
        (
            AgentContext(values={"tag": 123}, artifacts={"media": {"path": "figs/1"}}),
            "agent_context does not satisfy _MediaContext: tag: Input should be a valid string",
        ),
        (
            AgentContext(values={"media": "figs/1"}),
            "agent_context field 'media' must be supplied through artifacts",
        ),
    ],
)
def test_an_agent_refuses_missing_unknown_or_mistyped_context(context, detail) -> None:
    agent = _context_agent(_MediaAgent)

    assert check_agent_seed_rejected(agent.setup_webserver(), _seed_request(agent_context=context)) == detail
    assert agent._session_records == {}


@pytest.mark.parametrize(
    "annotation", [AgentContextArtifact, AgentContextArtifact | None, Optional[AgentContextArtifact]]
)
def test_artifact_fields_require_the_artifacts_channel(annotation) -> None:
    class Context(BaseModel):
        media: annotation = None

    class Agent(_MediaAgent):
        agent_context_model = Context

    agent = _context_agent(Agent)
    assert agent.parse_agent_context(_seed_request()).media is None
    seed = _seed_request(agent_context=AgentContext(artifacts={"media": {"path": "figs/1"}}))
    assert agent.parse_agent_context(seed).media == AgentContextArtifact(path="figs/1")
    detail = check_agent_seed_rejected(
        agent.setup_webserver(),
        _seed_request(agent_context=AgentContext(values={"media": {"path": "figs/1"}})),
    )
    assert detail == "agent_context field 'media' must be supplied through artifacts"
    assert agent._session_records == {}


def test_inline_json_keeps_its_channel_and_cannot_mutate_the_saved_seed() -> None:
    class Context(BaseModel):
        payload: Any

    class Agent(_MediaAgent):
        agent_context_model = Context

    agent = _context_agent(Agent)
    client = TestClient(agent.setup_webserver())
    seed = _seed_request(agent_context=AgentContext(values={"payload": {"path": "ordinary-json", "items": [1]}}))
    assert client.post("/v1/agent_sessions", json=seed.model_dump(mode="json")).status_code == 200
    state = agent._session_state("agent-session")
    state.context.payload["items"].append(2)
    assert state.request.agent_context == seed.agent_context
    assert client.post("/v1/agent_sessions", json=seed.model_dump(mode="json")).status_code == 200

    other = _context_agent(Agent)
    detail = check_agent_seed_rejected(
        other.setup_webserver(), _seed_request(agent_context=AgentContext(artifacts={"payload": {"path": "figs/1"}}))
    )
    assert detail == "agent_context field 'payload' must be supplied through values"
    assert other._session_records == {}


def test_mixed_artifact_value_unions_are_rejected() -> None:
    class Context(BaseModel):
        media: AgentContextArtifact | str

    class Agent(_MediaAgent):
        agent_context_model = Context

    agent = _context_agent(Agent)
    detail = check_agent_seed_rejected(
        agent.setup_webserver(), _seed_request(agent_context=AgentContext(artifacts={"media": {"path": "figs/1"}}))
    )
    assert "cannot mix artifact and value types" in detail
    assert agent._session_records == {}


class _StoppableAgent(_Agent):
    """Hands each session one fake sandbox session; seeding waits for ``installed``."""

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> AgentSessionState:
        await self._installed.wait()
        return AgentSessionState(request=body)

    async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
        return AgentCloseSessionResponse(agent_session_id=state.request.agent_session_id)

    def _rollout_sandbox_session(self, state: AgentSessionState):
        return self._sandbox_session


def _stoppable_agent(expired: list[bool]) -> _StoppableAgent:
    agent = _StoppableAgent.model_construct(config=MagicMock(num_workers=1), server_client=MagicMock())
    agent._installed = asyncio.Event()
    agent._sandbox_session = MagicMock(
        expire=AsyncMock(side_effect=lambda *, timeout, reason, completed: expired.pop(0))
    )
    return agent


def test_rollout_stop_answers_501_for_an_agent_without_sandbox_sessions() -> None:
    agent = _Agent.model_construct(config=MagicMock(num_workers=1), server_client=MagicMock())
    response = TestClient(agent.setup_webserver()).post("/rollouts/rollout-a2/stop")
    assert response.status_code == 501


def test_rollout_stop_expires_the_running_harness_once() -> None:
    async def scenario():
        agent = _stoppable_agent([True, False])
        agent._installed.set()
        await agent.seed_agent_session(MagicMock(session={}), _seed_request())
        with pytest.raises(HTTPException) as unknown:
            await agent.stop_rollout("other-rollout")
        assert unknown.value.status_code == 404
        first = await agent.stop_rollout("rollout-a2", RolloutStopRequest(reason="budget"))
        second = await agent.stop_rollout("rollout-a2")
        return agent, first, second

    agent, first, second = asyncio.run(scenario())
    assert first == RolloutStopResponse(rollout_id="rollout-a2", stopped=True)
    assert second == RolloutStopResponse(rollout_id="rollout-a2", stopped=False)
    assert [call.kwargs["reason"] for call in agent._sandbox_session.expire.await_args_list] == ["budget", None]
    assert [call.kwargs["completed"] for call in agent._sandbox_session.expire.await_args_list] == [False, False]


@pytest.mark.parametrize("during_install", [False, True])
def test_a_stop_for_an_ended_task_reaches_the_harness_as_completed(during_install: bool) -> None:
    """An environment server that ends an episode once its task has ended stops the run as completed, whether the
    harness runs or still installs."""

    async def scenario():
        agent = _stoppable_agent([True])
        seeding = asyncio.create_task(agent.seed_agent_session(MagicMock(session={}), _seed_request()))
        if not during_install:
            agent._installed.set()
            await seeding
        else:
            await asyncio.sleep(0)
        stop = await agent.stop_rollout("rollout-a2", RolloutStopRequest(reason="task_ended", completed=True))
        agent._installed.set()
        await seeding
        return agent, stop

    agent, stop = asyncio.run(scenario())
    assert stop.stopped
    agent._sandbox_session.expire.assert_awaited_once()
    assert agent._sandbox_session.expire.await_args.kwargs == {
        "timeout": ROLLOUT_STOP_TIMEOUT_SECONDS,
        "reason": "task_ended",
        "completed": True,
    }


def test_rollout_stop_answers_501_when_the_sandbox_cannot_stop_a_running_harness() -> None:
    async def scenario():
        agent = _stoppable_agent([])
        unsupported = ExpiryUnsupportedError("the test sandbox's provider cannot stop a running harness")
        agent._sandbox_session.expire = AsyncMock(side_effect=unsupported)
        agent._installed.set()
        await agent.seed_agent_session(MagicMock(session={}), _seed_request())
        with pytest.raises(HTTPException) as refused:
            await agent.stop_rollout("rollout-a2", RolloutStopRequest(reason="budget"))
        return refused.value

    refused = asyncio.run(scenario())
    assert refused.status_code == 501
    assert refused.detail == (
        "Cannot stop rollout rollout-a2: the test sandbox's provider cannot stop a running harness"
    )


def test_rollout_stop_during_install_expires_the_harness_at_launch() -> None:
    async def scenario():
        agent = _stoppable_agent([True])
        seeding = asyncio.create_task(agent.seed_agent_session(MagicMock(session={}), _seed_request()))
        await asyncio.sleep(0)
        first = await agent.stop_rollout("rollout-a2", RolloutStopRequest(reason="budget"))
        second = await agent.stop_rollout("rollout-a2", RolloutStopRequest(reason="operator"))
        agent._sandbox_session.expire.assert_not_awaited()
        agent._installed.set()
        await seeding
        return agent, first, second

    agent, first, second = asyncio.run(scenario())
    assert (first.stopped, second.stopped) == (True, False)
    # The first stop's reason is the one the harness's launch carries.
    agent._sandbox_session.expire.assert_awaited_once()
    assert agent._sandbox_session.expire.await_args.kwargs["reason"] == "budget"


def test_rollout_stop_after_close_is_unknown() -> None:
    async def scenario():
        agent = _stoppable_agent([])
        agent._installed.set()
        await agent.seed_agent_session(MagicMock(session={}), _seed_request())
        await agent.close_agent_session(
            MagicMock(session={}),
            AgentCloseSessionRequest(
                agent_session_id="agent-session", episode_id=EpisodeId(rollout_id="rollout", attempt=2)
            ),
        )
        with pytest.raises(HTTPException) as closed:
            await agent.stop_rollout("rollout-a2")
        return closed.value.status_code

    assert asyncio.run(scenario()) == 404


@pytest.mark.parametrize(("expired", "completed", "root"), [(True, True, "completed"), (True, False, "incomplete")])
def test_the_close_of_a_run_stopped_as_completed_says_its_invocation_completed(
    expired: bool, completed: bool, root: str
) -> None:
    """A run whose stop said its task had ended answers as completed (report_rollout_stop), and its close says the same
    of its top-level invocation; the sandbox keeps the supervisor's timeout, and a child invocation its own status."""
    observations = AgentObservationBundle(
        source="harness",
        records=[
            AgentInvocation(invocation_id="rollout-a2", status="incomplete", error_type="timeout"),
            AgentInvocation(invocation_id="child", parent_invocation_id="rollout-a2", status="incomplete"),
            SandboxObservation(role="agent", provider="local", sandbox_id="box", outcome="timeout"),
        ],
    )

    class Agent(_StoppableAgent):
        async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
            return AgentCloseSessionResponse(
                agent_session_id=state.request.agent_session_id, agent_observations=observations
            )

    async def scenario() -> AgentCloseSessionResponse:
        agent = Agent.model_construct(config=MagicMock(num_workers=1), server_client=MagicMock())
        agent._installed = asyncio.Event()
        agent._installed.set()
        agent._sandbox_session = MagicMock(expired=expired, expire_completed=completed)
        await agent.seed_agent_session(MagicMock(session={}), _seed_request())
        return await agent.close_agent_session(
            MagicMock(session={}),
            AgentCloseSessionRequest(
                agent_session_id="agent-session", episode_id=EpisodeId(rollout_id="rollout", attempt=2)
            ),
        )

    records = asyncio.run(scenario()).agent_observations.records
    assert [(record.status, record.error_type) for record in records[:2]] == [
        (root, None if root == "completed" else "timeout"),
        ("incomplete", None),
    ]
    assert records[2].outcome == "timeout"


@pytest.mark.parametrize(
    "status, expired, marked",
    [("incomplete", True, True), ("incomplete", False, False), ("failed", True, False), ("completed", True, False)],
)
def test_rollout_stop_marks_only_the_timeout_shaped_response_it_ended(status: str, expired: bool, marked: bool):
    agent = _Agent.model_construct(config=MagicMock(num_workers=1), server_client=MagicMock())
    response = NeMoGymResponse(
        id="response",
        created_at=0,
        model="model",
        object="response",
        output=[],
        tool_choice="auto",
        parallel_tool_calls=True,
        tools=[],
        status=status,
        metadata={"existing": "retained"},
    )
    reported = agent.report_rollout_stop(
        response, MagicMock(expired=expired, expire_reason="budget", expire_completed=False)
    )
    if marked:
        # A stop is not a failure: the marker replaces any failure kind, and the status stays ``incomplete``.
        assert reported.metadata == {"existing": "retained", ROLLOUT_STOP_METADATA_KEY: '{"reason":"budget"}'}
        assert reported.model_dump(exclude={"metadata"}) == response.model_dump(exclude={"metadata"})
    else:
        assert reported is response


@pytest.mark.parametrize("status, expired, completed", [("incomplete", True, True), ("failed", True, False)])
def test_a_stop_for_an_ended_task_answers_as_completed(status: str, expired: bool, completed: bool):
    """A run stopped because its task had ended answers as completed, marked, with no incomplete details; a run the
    stop did not end as a timeout keeps its answer."""
    agent = _Agent.model_construct(config=MagicMock(num_workers=1), server_client=MagicMock())
    response = NeMoGymResponse(
        id="response",
        created_at=0,
        model="model",
        object="response",
        output=[],
        tool_choice="auto",
        parallel_tool_calls=True,
        tools=[],
        status=status,
        incomplete_details={"reason": "max_output_tokens"} if status == "incomplete" else None,
        metadata={"existing": "retained"},
    )
    session = MagicMock(expired=expired, expire_reason="task_ended", expire_completed=True)
    reported = agent.report_rollout_stop(response, session)
    if completed:
        assert (reported.status, reported.incomplete_details) == ("completed", None)
        assert reported.metadata == {
            "existing": "retained",
            ROLLOUT_STOP_METADATA_KEY: '{"reason":"task_ended","completed":true}',
        }
    else:
        assert reported is response


def test_session_detection_distinguishes_base_stubs_and_inherited_implementations():
    class LegacyAgent(SimpleResponsesAPIAgent):
        pass

    class SeedOnlyAgent(LegacyAgent):
        async def _seed_agent_session_state(self, body):
            raise RuntimeError("setup failed")

    class SessionAgent(SeedOnlyAgent):
        async def _close_agent_session_state(self, state):
            raise RuntimeError("cleanup failed")

    class InheritedSessionAgent(SessionAgent):
        pass

    class PublicSessionAgent(LegacyAgent):
        async def seed_agent_session(self, body, request):
            raise RuntimeError("setup failed")

        async def close_agent_session(self, body, request):
            raise RuntimeError("cleanup failed")

    assert not LegacyAgent.supports_agent_sessions()
    assert not SeedOnlyAgent.supports_agent_sessions()
    assert SessionAgent.supports_agent_sessions()
    assert InheritedSessionAgent.supports_agent_sessions()
    assert PublicSessionAgent.supports_agent_sessions()


def test_a_session_close_names_the_mcp_server_and_tool_of_every_observed_call() -> None:
    """A subagent's calls and an earlier activation's calls appear only in the session's observations."""
    from nemo_gym.agents.mcp_tool_names import MCPToolNaming
    from nemo_gym.trajectory.trajectory_record import ToolCallObservation

    observations = AgentObservationBundle(
        source="harness",
        records=[
            ToolCallObservation(invocation_id="activation-1", tool_call_id="c1", tool_name="weather__get_weather"),
            ToolCallObservation(invocation_id="child", tool_call_id="c2", tool_name="weather__forecast"),
            ToolCallObservation(invocation_id="activation-2", tool_call_id="c3", tool_name="exec"),
            ToolCallObservation(invocation_id="activation-2", tool_call_id="c4", tool_name="other__get_weather"),
        ],
    )

    class Agent(_StoppableAgent):
        mcp_tool_naming = MCPToolNaming(separator="__")

        async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
            return AgentCloseSessionResponse(
                agent_session_id=state.request.agent_session_id, agent_observations=observations
            )

    async def scenario() -> AgentCloseSessionResponse:
        agent = Agent.model_construct(config=MagicMock(num_workers=1, tool_accesses=[]), server_client=MagicMock())
        agent._installed = asyncio.Event()
        agent._installed.set()
        agent._sandbox_session = MagicMock(expired=False, expire_completed=False)
        grant = MCPToolAccess(
            name="weather", required=True, connection=MCPStreamableHTTPConnection(url="http://resources:8000/mcp")
        )
        await agent.seed_agent_session(MagicMock(session={}), _seed_request(tool_accesses=[grant]))
        return await agent.close_agent_session(
            MagicMock(session={}),
            AgentCloseSessionRequest(
                agent_session_id="agent-session", episode_id=EpisodeId(rollout_id="rollout", attempt=2)
            ),
        )

    records = asyncio.run(scenario()).agent_observations.records
    assert [(record.tool_name, record.mcp_server, record.mcp_tool) for record in records] == [
        ("weather__get_weather", "weather", "get_weather"),
        ("weather__forecast", "weather", "forecast"),
        ("exec", None, None),
        # A server the session was not granted is not one of its MCP servers.
        ("other__get_weather", None, None),
    ]


def test_a_session_close_resolves_observed_calls_with_the_lists_its_responses_used() -> None:
    """A granted server the harness skipped is not one the session ran with."""
    from nemo_gym.agents.mcp_tool_names import MCPToolNaming
    from nemo_gym.core.mcp_tool_identities import recorded_mcp_tool_identities
    from nemo_gym.trajectory.trajectory_record import ToolCallObservation

    observations = AgentObservationBundle(
        source="harness",
        records=[
            ToolCallObservation(invocation_id="child", tool_call_id="c1", tool_name="weather_b_get"),
            ToolCallObservation(invocation_id="child", tool_call_id="c2", tool_name="static_lookup"),
        ],
    )
    responses: list[NeMoGymResponse] = []

    class Agent(_StoppableAgent):
        mcp_tool_naming = MCPToolNaming(separator="_")

        async def _close_agent_session_state(self, state: AgentSessionState) -> AgentCloseSessionResponse:
            response = NeMoGymResponse(
                id="response",
                created_at=0,
                model="model",
                object="response",
                output=[{"type": "function_call", "name": "weather_b_get", "arguments": "{}", "call_id": "c0"}],
                tool_choice="auto",
                parallel_tool_calls=True,
                tools=[],
            )
            # The harness skipped the optional grant `weather` and ran with `weather_b` and its own `static`.
            self.record_mcp_tool_identities(state, response, ["static", "weather_b"])
            responses.append(response)
            return AgentCloseSessionResponse(
                agent_session_id=state.request.agent_session_id, agent_observations=observations
            )

    async def scenario() -> AgentCloseSessionResponse:
        agent = Agent.model_construct(config=MagicMock(num_workers=1, tool_accesses=[]), server_client=MagicMock())
        agent._installed = asyncio.Event()
        agent._installed.set()
        agent._sandbox_session = MagicMock(expired=False, expire_completed=False)
        grants = [
            MCPToolAccess(
                name=name, required=False, connection=MCPStreamableHTTPConnection(url=f"http://resources:8000/{name}")
            )
            for name in ("weather", "weather_b")
        ]
        await agent.seed_agent_session(MagicMock(session={}), _seed_request(tool_accesses=grants))
        return await agent.close_agent_session(
            MagicMock(session={}),
            AgentCloseSessionRequest(
                agent_session_id="agent-session", episode_id=EpisodeId(rollout_id="rollout", attempt=2)
            ),
        )

    closed = asyncio.run(scenario()).agent_observations
    # With the grants alone `weather_b_get` could be `b_get` of `weather`, and `static` would be unknown.
    assert [(record.tool_name, record.mcp_server, record.mcp_tool) for record in closed.records] == [
        ("weather_b_get", "weather_b", "get"),
        ("static_lookup", "static", "lookup"),
    ]
    assert not [gap for gap in closed.gaps if gap.code == "mcp_tool_name_unresolved"]
    assert recorded_mcp_tool_identities(responses[0]) == {"weather_b_get": ("weather_b", "get")}
