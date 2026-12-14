# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import json
import re
import runpy
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock

import httpx
import orjson
import pytest
from aiohttp import ClientConnectionError, ClientPayloadError, ClientResponseError
from fastapi import Response
from pydantic import BaseModel, Field, ValidationError

from environment_servers.single_agent_turn.app import (
    SessionHandles,
    SingleAgentTurnEnvironmentServer,
    SingleAgentTurnEnvironmentServerConfig,
    SingleAgentTurnResult,
)
from environment_servers.single_agent_turn_legacy.app import SingleAgentTurnLegacyEnvironmentServer
from nemo_gym.agents import (
    AGENT_OUTCOME_METADATA_KEY,
    AgentCloseSessionRequest,
    AgentOutcome,
    AgentOutcomePolicyConfig,
    AgentSeedSessionRequest,
)
from nemo_gym.client import ServerClient
from nemo_gym.config import (
    AGENT_REF_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    AggregateMetrics,
    AggregateMetricsRequest,
    ResourcesServerRef,
)
from nemo_gym.core import (
    MODEL_TRANSPORT_ERROR,
    EpisodeId,
    ModelCallSampling,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NgFailureEvent,
    RequestFailureLog,
    TaskId,
    encode_model_sampling,
)
from nemo_gym.metrics import compute_aggregate_metrics
from nemo_gym.server_runtime import (
    NG_SANDBOX_ACCESS_KEY,
    AgentContext,
    BaseVerifyRequest,
    ResourcesCloseSessionRequest,
    ResourcesSeedSessionRequest,
    SimpleServer,
    SingleAgentTurnRequest,
    SingleAgentTurnResponse,
    SingleAgentTurnTaskInput,
    is_retryable_dependency_error,
)
from nemo_gym.trajectory import AgentObservationBundle, TrajectoryRecord
from tests.helpers.single_agent_turn import _agent_response, _Client, _environment_server, _request, _Response


def test_module_exports_app_for_multi_worker_import(monkeypatch: pytest.MonkeyPatch) -> None:
    worker_app = object()
    monkeypatch.setattr("nemo_gym.utils.server_process.is_nemo_gym_fastapi_entrypoint", lambda _: True)
    monkeypatch.setattr(SimpleServer, "run_webserver", classmethod(lambda _: worker_app))

    namespace = runpy.run_path(
        str(Path(__file__).parents[1] / "app.py"),
        run_name="environment_servers.single_agent_turn.worker_test",
    )

    assert namespace["app"] is worker_app


@pytest.mark.parametrize("token_capture", [False, True])
def test_the_trained_agents_activation_carries_the_episodes_sampling_values(token_capture: bool) -> None:
    environment_server, _ = _environment_server(token_capture=token_capture)
    sampling = ModelCallSampling(temperature=0.6, top_p=0.95, max_output_tokens=64)
    capture = "/training-token-capture" if token_capture else ""

    path = environment_server._agent_responses_path(_request().model_copy(update={"model_sampling": sampling}))

    assert path == f"/ng-rollout/rollout-a2{capture}/ng-sampling/{encode_model_sampling(sampling)}/v1/responses"
    # Gym-only evaluation sends no values and gets the path it always had.
    assert environment_server._agent_responses_path(_request()) == f"/ng-rollout/rollout-a2{capture}/v1/responses"


async def test_an_episode_with_sampling_values_runs_and_its_agent_carries_them() -> None:
    environment_server, client = _environment_server(resources_tool_transports=["direct_http"])
    sampling = ModelCallSampling(temperature=0.6, top_p=0.95, max_output_tokens=64)

    result = await environment_server.run_request(_request().model_copy(update={"model_sampling": sampling}))

    assert result.failure is None, result.failure
    assert result.result.reward == 1.0
    assert client.calls[2][1] == f"/ng-rollout/rollout-a2/ng-sampling/{encode_model_sampling(sampling)}/v1/responses"


async def test_single_agent_turn_with_direct_resources_tools() -> None:
    environment_server, client = _environment_server(resources_tool_transports=["direct_http"])
    result = await environment_server.run_request(_request())

    assert result.result is not None
    assert result.result.reward == 1.0
    assert result.result.model_dump()["benchmark_field"] == "preserved"
    # The verify response is the result itself, so stored rollout records keep the flat verify-response shape.
    assert "verification" not in result.result.model_dump()
    assert result.result.model_dump()["response"]["id"] == "response"
    assert [path for _, path, _ in client.calls] == [
        "/seed_session",
        "/v1/agent_sessions",
        "/ng-rollout/rollout-a2/v1/responses",
        "/v1/agent_sessions/close",
        "/verify",
        "/close_session",
    ]
    # /verify gets the Resources Server's own flat body, the one an Agent's /run sends, under the session cookie.
    verify_call = client.calls[4][2]
    verify_body = BaseVerifyRequest.model_validate(verify_call["json"])
    assert verify_call["json"]["instance_id"] == "task"
    assert verify_body.responses_create_params.input == "task"
    assert verify_body.response.id == "response"
    assert not {"episode_id", "task_id", "verification_input"} & verify_call["json"].keys()
    assert verify_call["cookies"] == {"session": "updated-cookie"}
    resources_seed_body = ResourcesSeedSessionRequest.model_validate(client.calls[0][2]["json"])
    create_body = AgentSeedSessionRequest.model_validate(client.calls[1][2]["json"])
    agent_close_body = AgentCloseSessionRequest.model_validate(client.calls[3][2]["json"])
    resources_close_body = ResourcesCloseSessionRequest.model_validate(client.calls[5][2]["json"])
    assert resources_seed_body.resources_session_id == resources_close_body.resources_session_id
    assert create_body.agent_session_id == agent_close_body.agent_session_id
    assert create_body.task_id == TaskId(taskset="test:source", task_id="task")
    [tool_access] = create_body.tool_accesses
    assert tool_access.name == "resources.direct_http"
    assert str(tool_access.base_url) == "http://resources:8000/"
    assert tool_access.cookies == {"session": "cookie-value"}
    assert client.calls[1][2]["json"]["tool_accesses"][0]["kind"] == "direct_http"
    assert client.calls[2][2]["cookies"] == {"session": "cookie-value"}
    assert client.calls[3][2]["cookies"] == {"session": "cookie-value"}
    assert agent_close_body.episode_id == EpisodeId(rollout_id="rollout", attempt=2)
    assert client.calls[4][2]["cookies"] == {"session": "updated-cookie"}
    assert client.calls[5][2]["cookies"] == {"session": "updated-cookie"}
    assert resources_close_body.episode_id == EpisodeId(rollout_id="rollout", attempt=2)


async def test_the_tasks_agent_context_reaches_the_agent_seed_and_not_the_resources_server() -> None:
    environment_server, client = _environment_server()
    request = _request()
    request.task.task_input = SingleAgentTurnTaskInput.model_validate(
        {
            "responses_create_params": {"input": "task"},
            "instance_id": "task",
            "agent_context": {"agent": {"values": {"tag": "figqa2"}, "artifacts": {"media": {"path": "figs/1"}}}},
        }
    )

    await environment_server.run_request(request)

    create_body = AgentSeedSessionRequest.model_validate(client.calls[1][2]["json"])
    assert create_body.agent_context == AgentContext(values={"tag": "figqa2"}, artifacts={"media": {"path": "figs/1"}})
    resources_bodies = [call["json"] for _, path, call in client.calls if path in ("/seed_session", "/verify")]
    assert len(resources_bodies) == 2
    assert all("agent_context" not in json.dumps(body) for body in resources_bodies)

    # A task without context seeds the agent with the same body as before.
    environment_server, client = _environment_server()
    await environment_server.run_request(_request())
    assert "agent_context" not in client.calls[1][2]["json"]


# The server's own name, and names a resources server's mcp_server_name takes.
@pytest.mark.parametrize("listed_as", ["resources", "company", "company_x", "company-x"])
async def test_single_agent_turn_translates_resources_mcp_metadata_to_canonical_tool_access(listed_as: str) -> None:
    environment_server, client = _environment_server(resources_tool_transports=["direct_http", "mcp"])
    client.responses[0] = _Response(
        {
            "resources_session_id": "resources-session",
            "resources_tools": {
                "server_name": listed_as,
                "headers": {"Authorization": "Bearer scoped"},
            },
        }
    )

    result = await environment_server.run_request(_request())

    assert result.failure is None, result.failure
    create_body = AgentSeedSessionRequest.model_validate(client.calls[1][2]["json"])
    direct_access, mcp_access = create_body.tool_accesses
    assert direct_access.name == "resources.direct_http"
    assert mcp_access.name == listed_as
    assert mcp_access.required is True
    assert mcp_access.connection.transport == "streamable_http"
    assert str(mcp_access.connection.url) == "http://resources:8000/mcp"
    assert mcp_access.connection.headers == {"Authorization": "Bearer scoped"}
    assert client.calls[1][2]["json"]["tool_accesses"][1]["kind"] == "mcp"
    assert client.calls[1][2]["json"]["tool_accesses"][1]["connection"]["transport"] == "streamable_http"


_SEARCH = {"type": "resources_servers", "name": "search"}


def _search_environment_server(
    *,
    agent_tool_servers: list[dict] | None = None,
    own_tool_servers: list[dict] | None = None,
    search_seed: dict | None = None,
) -> tuple[SingleAgentTurnEnvironmentServer, _Client]:
    """An environment server whose episodes may also seed a `search` tool server, granted as `tavily`."""
    configured, client = _environment_server()
    client.global_config_dict["search"] = {
        "resources_servers": {
            "tavily_search": {"host": "search", "port": 8000, "entrypoint": "app.py", "expose_tools_over_mcp": True}
        }
    }
    if agent_tool_servers is not None:
        client.global_config_dict.agent.responses_api_agents.test.update({"tool_servers": agent_tool_servers})
    config = SingleAgentTurnEnvironmentServerConfig.model_validate(
        {**configured.config.model_dump(), "tool_servers": own_tool_servers}
    )
    # The search seed and close replies; the fake client echoes each request's session ID.
    client.responses.insert(
        1,
        _Response(
            search_seed
            or {
                "resources_session_id": "search-session",
                "resources_tools": {"server_name": "tavily", "headers": {"Authorization": "Bearer search-token"}},
            }
        ),
    )
    client.responses.append(_Response({"resources_session_id": "search-session"}))
    return SingleAgentTurnEnvironmentServer(config=config, server_client=client), client


def _agent_seed_body(client: _Client) -> AgentSeedSessionRequest:
    return AgentSeedSessionRequest.model_validate(
        next(kwargs["json"] for _, path, kwargs in client.calls if path == "/v1/agent_sessions")
    )


async def test_the_agents_tool_servers_are_seeded_granted_and_closed() -> None:
    # An agent moved off the legacy_agent relay keeps the tool servers its /run seeded.
    environment_server, client = _search_environment_server(agent_tool_servers=[_SEARCH])

    result = await environment_server.run_request(_request())

    assert result.result.reward == 1.0
    search_calls = [(path, kwargs) for server, path, kwargs in client.calls if server == "search"]
    assert [path for path, _ in search_calls] == ["/seed_session", "/close_session"]
    seed_body = ResourcesSeedSessionRequest.model_validate(search_calls[0][1]["json"])
    close_body = ResourcesCloseSessionRequest.model_validate(search_calls[1][1]["json"])
    resources_seed_body = ResourcesSeedSessionRequest.model_validate(client.calls[0][2]["json"])
    assert seed_body.resources_session_id == close_body.resources_session_id
    assert seed_body.resources_session_id != resources_seed_body.resources_session_id
    # The tool server sees the episode's task, as its Resources server does.
    assert seed_body.task_data == {"instance_id": "task"}
    # Only the Resources server's seed carries the task's responses_create_params, as its /verify gets them. The tool
    # server's seed leaves the key out, so its wire shape is unchanged.
    assert "responses_create_params" not in search_calls[0][1]["json"]
    assert (
        resources_seed_body.responses_create_params
        == _request().task.task_input.responses_create_params.model_dump(mode="json", exclude_unset=True)
    )
    assert search_calls[1][1]["cookies"] == {"session": "cookie-value"}
    [access] = _agent_seed_body(client).tool_accesses
    assert access.name == "tavily"
    assert access.required is True
    assert str(access.connection.url) == "http://search:8000/mcp"
    assert access.connection.headers == {"Authorization": "Bearer search-token"}


async def test_tool_server_grants_follow_the_resources_servers_own() -> None:
    environment_server, client = _search_environment_server(own_tool_servers=[_SEARCH])
    environment_server.config.resources_tool_transports = ["direct_http"]

    await environment_server.run_request(_request())

    assert [access.name for access in _agent_seed_body(client).tool_accesses] == ["resources.direct_http", "tavily"]


async def test_the_environment_servers_own_tool_servers_override_the_agents() -> None:
    environment_server, client = _search_environment_server(agent_tool_servers=[_SEARCH], own_tool_servers=[])
    del client.responses[1], client.responses[-1]

    result = await environment_server.run_request(_request())

    assert result.result.reward == 1.0
    assert not [server for server, _, _ in client.calls if server == "search"]
    assert _agent_seed_body(client).tool_accesses == []


async def test_a_tool_server_without_mcp_tools_fails_the_episode_and_closes_its_session() -> None:
    environment_server, client = _search_environment_server(
        agent_tool_servers=[_SEARCH], search_seed={"resources_session_id": "search-session"}
    )

    result = await environment_server.run_request(_request())

    assert result.failure is not None
    assert result.failure.stage == "seed"
    assert result.failure.terminal is True
    assert "'search' did not return requested MCP metadata" in result.failure.failure_reason
    assert ("search", "/close_session") in [(server, path) for server, path, _ in client.calls]
    assert "/v1/agent_sessions" not in [path for _, path, _ in client.calls]


async def test_an_episode_that_grants_tool_server_tools_is_a_restart() -> None:
    environment_server, client = _search_environment_server(agent_tool_servers=[_SEARCH])
    restarts: list[list[str]] = []

    async def record_restart(request: object) -> None:
        restarts.append([path for _, path, _ in client.calls])

    object.__setattr__(environment_server, "checkpoint_restart", record_restart)
    await environment_server.run_request(_request())

    # Marked before the agent receives the token, as for the Resources Server's own MCP grant.
    assert restarts == [["/seed_session", "/seed_session"]]


def test_a_server_that_grants_an_unknown_tool_server_does_not_start() -> None:
    configured, client = _environment_server()
    client.global_config_dict.agent.responses_api_agents.test.update({"tool_servers": [_SEARCH]})

    with pytest.raises(ValueError, match="unknown server 'search'"):
        SingleAgentTurnEnvironmentServer(config=configured.config, server_client=client)


@pytest.mark.parametrize("listed_by", ["environment", "agent"])
@pytest.mark.parametrize(
    ("name", "block", "error"),
    [
        (
            "policy_model",
            {"responses_api_models": {"vllm_model": {"host": "model", "port": 8000}}},
            "'policy_model', which is not a Resources server",
        ),
        (
            "other_agent",
            {"responses_api_agents": {"simple_agent": {"host": "agent", "port": 8000}}},
            "'other_agent', which is not a Resources server",
        ),
        (
            "search",
            {"resources_servers": {"tavily_search": {"host": "search", "port": 8000}}},
            "'search', which does not serve them; set expose_tools_over_mcp: true",
        ),
        ("resources", None, "lists its Resources server 'resources' as a tool server"),
    ],
)
def test_a_server_that_grants_tools_no_resources_server_serves_does_not_start(
    listed_by: str, name: str, block: dict | None, error: str
) -> None:
    configured, client = _environment_server()
    if block is not None:
        client.global_config_dict[name] = block
    ref = {"type": "resources_servers", "name": name}
    config = configured.config
    if listed_by == "environment":
        config = SingleAgentTurnEnvironmentServerConfig.model_validate({**config.model_dump(), "tool_servers": [ref]})
    else:
        client.global_config_dict.agent.responses_api_agents.test.update({"tool_servers": [ref]})

    with pytest.raises(ValueError, match=re.escape(error)):
        SingleAgentTurnEnvironmentServer(config=config, server_client=client)


@pytest.mark.parametrize("listed_by", ["environment", "agent"])
def test_a_server_that_grants_an_mcp_resources_servers_tools_starts(listed_by: str) -> None:
    own_tool_servers = [_SEARCH] if listed_by == "environment" else None
    agent_tool_servers = [_SEARCH] if listed_by == "agent" else None

    environment_server, _ = _search_environment_server(
        own_tool_servers=own_tool_servers, agent_tool_servers=agent_tool_servers
    )

    assert environment_server.tool_server_names == ["search"]


@pytest.mark.parametrize(
    ("resources_listed_as", "search_listed_as", "transports", "collides"),
    [
        # Both endpoints are granted over MCP under one name.
        ("company", "company", ["direct_http", "mcp"], True),
        # The tool server takes the resources server's own name.
        (None, "resources", ["mcp"], True),
        # The resources server's endpoint is not granted over MCP, so only the tool server's is listed.
        ("company", "company", ["direct_http"], False),
        ("company", "search_tools", ["mcp"], False),
    ],
)
def test_a_pairing_that_grants_two_mcp_endpoints_listed_under_one_name_does_not_start(
    resources_listed_as: str | None, search_listed_as: str, transports: list, collides: bool
) -> None:
    configured, client = _environment_server()
    resources = client.global_config_dict.resources.resources_servers.test
    resources.update({"expose_tools_over_mcp": True, "mcp_server_name": resources_listed_as})
    client.global_config_dict["search"] = {
        "resources_servers": {
            "tavily_search": {
                "host": "search",
                "port": 8000,
                "entrypoint": "app.py",
                "expose_tools_over_mcp": True,
                "mcp_server_name": search_listed_as,
            }
        }
    }
    config = SingleAgentTurnEnvironmentServerConfig.model_validate(
        {**configured.config.model_dump(), "tool_servers": [_SEARCH], "resources_tool_transports": transports}
    )

    if collides:
        with pytest.raises(ValueError, match="'resources' and 'search', which both list themselves as"):
            SingleAgentTurnEnvironmentServer(config=config, server_client=client)
    else:
        assert SingleAgentTurnEnvironmentServer(config=config, server_client=client).tool_server_names == ["search"]


async def test_token_capture_keeps_prefixed_twin_route() -> None:
    environment_server, client = _environment_server(token_capture=True)

    await environment_server.run_request(_request())

    assert client.calls[2][1] == "/ng-rollout/rollout-a2/training-token-capture/v1/responses"


async def test_a_request_that_skips_token_capture_activates_the_agent_without_the_training_tag() -> None:
    environment_server, client = _environment_server(token_capture=True)

    await environment_server.run_request(_request().model_copy(update={"skip_token_capture": True}))

    assert client.calls[2][1] == "/ng-rollout/rollout-a2/v1/responses"


async def test_lost_resources_seed_response_closes_caller_assigned_session() -> None:
    environment_server, client = _environment_server()
    client.fail_path = "/seed_session"

    result = await environment_server.run_request(_request())

    assert result.failure is not None
    assert result.failure.stage == "seed"
    assert [path for _, path, _ in client.calls] == ["/seed_session", "/close_session"]
    seed_body = ResourcesSeedSessionRequest.model_validate(client.calls[0][2]["json"])
    close_body = ResourcesCloseSessionRequest.model_validate(client.calls[1][2]["json"])
    assert seed_body.resources_session_id == close_body.resources_session_id


async def test_lost_agent_seed_response_closes_both_caller_assigned_sessions() -> None:
    environment_server, client = _environment_server()
    client.fail_path = "/v1/agent_sessions"

    result = await environment_server.run_request(_request())

    assert result.failure is not None
    assert result.failure.stage == "agent"
    assert [path for _, path, _ in client.calls] == [
        "/seed_session",
        "/v1/agent_sessions",
        "/v1/agent_sessions/close",
        "/close_session",
    ]
    agent_seed_body = AgentSeedSessionRequest.model_validate(client.calls[1][2]["json"])
    agent_close_body = AgentCloseSessionRequest.model_validate(client.calls[2][2]["json"])
    assert agent_seed_body.agent_session_id == agent_close_body.agent_session_id


async def test_lost_agent_close_response_is_a_retryable_failure_before_verification() -> None:
    environment_server, client = _environment_server()
    client.fail_path = "/v1/agent_sessions/close"

    result = await environment_server.run_request(_request())

    assert result.failure is not None
    assert result.failure.stage == "cleanup"
    assert result.failure.terminal is False
    assert "/verify" not in [path for _, path, _ in client.calls]


async def test_hung_agent_close_still_closes_resources_without_verifying() -> None:
    environment_server, client = _environment_server()
    environment_server.config.cleanup_timeout_seconds = 0.02
    client.slow_path = "/v1/agent_sessions/close"
    # Neither timed-out agent close consumes a response; Resources closes next.
    client.responses[3:] = [_Response({"resources_session_id": "resources-session"})]

    result = await environment_server.run_request(_request())

    assert result.failure is not None
    assert result.failure.stage == "cleanup"
    assert [path for _, path, _ in client.calls] == [
        "/seed_session",
        "/v1/agent_sessions",
        "/ng-rollout/rollout-a2/v1/responses",
        "/v1/agent_sessions/close",
        "/v1/agent_sessions/close",
        "/close_session",
    ]


async def test_resources_close_failure_after_verification_keeps_result() -> None:
    environment_server, client = _environment_server()
    client.fail_path = "/close_session"

    result = await environment_server.run_request(_request())

    assert result.result is not None
    assert result.result.reward == 1.0
    assert [path for _, path, _ in client.calls].count("/close_session") == 2


async def test_slow_resources_close_after_verification_keeps_result() -> None:
    environment_server, client = _environment_server()
    environment_server.config.default_episode_timeout_seconds = 0.1
    client.slow_path = "/close_session"

    result = await environment_server.run_request(_request())

    assert result.failure is None
    assert result.result.reward == 1.0
    assert client.calls[-1][1] == "/close_session"


async def test_every_downstream_call_carries_the_attempt_rollout_id() -> None:
    environment_server, client = _environment_server()

    await environment_server.run_request(_request())

    assert [path for _, path, _ in client.calls][-2:] == ["/verify", "/close_session"]
    assert client.rollout_ids == ["rollout-a2"] * len(client.calls)


def test_dependency_failure_reasons_are_bounded() -> None:
    environment_server, _ = _environment_server()
    error = environment_server._failure(stage="agent", failure_reason="x" * 3000, terminal=False)
    assert len(error.event.failure_reason) == 2000


def test_retry_requires_a_transient_dependency_error() -> None:
    assert is_retryable_dependency_error(TimeoutError()) is True
    assert is_retryable_dependency_error(ClientPayloadError("response body interrupted")) is True
    assert is_retryable_dependency_error(ValueError("invalid response")) is False


@pytest.mark.parametrize(("status", "retryable"), [(422, False), (409, False), (429, True), (500, True)])
def test_an_agent_seed_refusal_is_final_but_a_server_error_is_retried(status: int, retryable: bool) -> None:
    # An agent refuses a seed it cannot serve with AgentSeedRejectedError, which answers 422.
    refusal = ClientResponseError(
        request_info=SimpleNamespace(real_url="http://agent/v1/agent_sessions"), history=(), status=status
    )

    assert is_retryable_dependency_error(refusal) is retryable


async def test_an_agent_seed_refusal_fails_the_episode_once_with_the_agents_reason() -> None:
    environment, client = _environment_server()
    # What raise_for_status raises for an agent's AgentSeedRejectedError.
    refusal = ClientResponseError(
        request_info=SimpleNamespace(real_url="http://agent:8001/v1/agent_sessions"),
        history=(),
        status=422,
        message="Unprocessable Content",
    )
    refusal.response_content = b'{"detail":"Simple Agent does not support required MCP tool access: resources"}'
    responses = client.responses
    client.responses = [responses[0], refusal, responses[3], responses[5]]

    result = await environment.run_request(_request())

    assert result.result is None
    assert result.failure.stage == "agent"
    assert result.failure.terminal is True
    assert "Simple Agent does not support required MCP tool access: resources" in result.failure.failure_reason
    assert [path for _, path, _ in client.calls] == [
        "/seed_session",
        "/v1/agent_sessions",
        "/v1/agent_sessions/close",
        "/close_session",
    ]


async def test_a_resources_seed_refusal_fails_the_episode_once_with_the_servers_reason() -> None:
    environment, client = _environment_server()
    # What raise_for_status raises for a resources server's ResourcesSessionConflictError.
    refusal = ClientResponseError(
        request_info=SimpleNamespace(real_url="http://resources:8000/seed_session"),
        history=(),
        status=409,
        message="Conflict",
    )
    refusal.response_content = b'{"detail":"resources_session_id is already bound to another episode or task"}'
    responses = client.responses
    client.responses = [refusal, responses[5]]

    result = await environment.run_request(_request())

    assert result.result is None
    assert result.failure.stage == "seed"
    assert result.failure.terminal is True
    assert "already bound to another episode or task" in result.failure.failure_reason
    # The close registered before the seed still runs, so a seed whose reply was a refusal leaks nothing.
    assert [path for _, path, _ in client.calls] == ["/seed_session", "/close_session"]


@pytest.mark.parametrize(
    ("stage", "path", "status", "detail"),
    [
        ("agent", "/ng-rollout/rollout-a2/v1/responses", 422, "Agent turn refused: unsupported tool_choice"),
        ("cleanup", "/v1/agent_sessions/close", 409, "Agent session is no longer available"),
        ("verification", "/verify", 422, "verify refused: task_data is missing expected_answer"),
    ],
)
async def test_every_dependency_refusal_carries_the_servers_reason(
    stage: str, path: str, status: int, detail: str
) -> None:
    environment, client = _environment_server()
    refusal = ClientResponseError(
        request_info=SimpleNamespace(real_url=f"http://dependency:8000{path}"), history=(), status=status
    )
    refusal.response_content = orjson.dumps({"detail": detail})
    responses = client.responses
    client.responses = {
        "agent": [responses[0], responses[1], refusal, responses[3], responses[5]],
        # The final unwind retries the refused agent close once before closing resources.
        "cleanup": [responses[0], responses[1], responses[2], refusal, responses[3], responses[5]],
        "verification": [responses[0], responses[1], responses[2], responses[3], refusal, responses[5]],
    }[stage]

    result = await environment.run_request(_request())

    assert result.result is None
    assert result.failure.stage == stage
    assert result.failure.terminal is True
    assert detail in result.failure.failure_reason


async def test_verifier_only_episode_does_not_expose_resource_tools() -> None:
    environment, client = _environment_server()
    seed = orjson.loads(client.responses[0].body)
    seed["sandbox_access"] = {
        "connection": {"kind": "direct", "provider_config_ref": "runtime", "descriptor": {"sandbox_id": "task"}},
        "workdir": "/app",
    }
    client.responses[0] = _Response(seed)
    result = await environment.run_request(_request())

    assert result.result.reward == 1.0
    assert client.calls[1][2]["json"]["tool_accesses"] == []
    assert client.calls[1][2]["json"]["sandbox_access"] is not None


def _skipping_environment_server(
    *, environment: dict[str, Any], agent: dict[str, Any]
) -> tuple[SingleAgentTurnEnvironmentServer, _Client]:
    environment_server, client = _environment_server()
    client.global_config_dict.agent.responses_api_agents.test.update(agent)
    environment_server.config = SingleAgentTurnEnvironmentServerConfig.model_validate(
        {**environment_server.config.model_dump(), **environment}
    )
    # No /verify reply is consumed.
    del client.responses[4]
    return environment_server, client


@pytest.mark.parametrize(
    ("environment", "agent", "reward"),
    [
        ({"skip_verification": True, "skip_verification_reward": 0.5}, {}, 0.5),
        ({"skip_verification": True}, {}, 0.0),
        # Unset here, the bound agent's setting applies; Gym copies the global flag into it.
        ({}, {"skip_verification": True, "skip_verification_reward": -1.5}, -1.5),
        ({"skip_verification": True}, {"skip_verification_reward": 2.0}, 2.0),
        ({"skip_verification_reward": 3.0}, {"skip_verification": True, "skip_verification_reward": 0.25}, 3.0),
        # Strings, as a quoted override or an ${oc.env:...} interpolation leaves them, parse as the agent parses them.
        ({}, {"skip_verification": "true", "skip_verification_reward": "0.5"}, 0.5),
    ],
)
async def test_skip_verification_returns_the_fixed_reward_and_still_closes_both_sessions(
    environment: dict[str, Any], agent: dict[str, Any], reward: float
) -> None:
    environment_server, client = _skipping_environment_server(environment=environment, agent=agent)

    request = _request()
    request.task.task_input.task_data[NG_SANDBOX_ACCESS_KEY] = "task metadata"
    result = await environment_server.run_request(request)

    assert result.failure is None
    assert [path for _, path, _ in client.calls] == [
        "/seed_session",
        "/v1/agent_sessions",
        "/ng-rollout/rollout-a2/v1/responses",
        "/v1/agent_sessions/close",
        "/close_session",
    ]
    dumped = result.result.model_dump()
    assert dumped["reward"] == reward
    assert dumped["verification_skipped"] is True
    assert NG_SANDBOX_ACCESS_KEY not in dumped
    # The same flat shape a verified result has: the verify body plus the reward.
    assert dumped["instance_id"] == "task"
    assert dumped["response"]["id"] == "response"
    assert dumped["responses_create_params"]["input"] == "task"


async def test_the_environment_servers_own_setting_overrides_the_agents() -> None:
    environment_server, client = _environment_server()
    client.global_config_dict.agent.responses_api_agents.test.update({"skip_verification": True})
    environment_server.config = SingleAgentTurnEnvironmentServerConfig.model_validate(
        {**environment_server.config.model_dump(), "skip_verification": False}
    )

    result = await environment_server.run_request(_request())

    assert result.result.reward == 1.0
    assert "verification_skipped" not in result.result.model_dump()
    assert "/verify" in [path for _, path, _ in client.calls]


@pytest.mark.parametrize("agent_skip", [False, "false"])
async def test_an_agent_that_does_not_skip_keeps_verifying(agent_skip: bool | str) -> None:
    environment_server, client = _environment_server()
    client.global_config_dict.agent.responses_api_agents.test.update(
        {"skip_verification": agent_skip, "skip_verification_reward": 0.5}
    )

    result = await environment_server.run_request(_request())

    assert result.result.reward == 1.0
    assert "verification_skipped" not in result.result.model_dump()
    assert "/verify" in [path for _, path, _ in client.calls]


async def test_skip_verification_still_applies_the_agent_outcome_policy() -> None:
    environment_server, client = _skipping_environment_server(environment={"skip_verification": True}, agent={})
    failed = _agent_response().model_dump(mode="json")
    failed.update(
        status="failed",
        metadata={AGENT_OUTCOME_METADATA_KEY: AgentOutcome(failure_kind=MODEL_TRANSPORT_ERROR).model_dump_json()},
    )
    client.responses[2] = _Response(failed)

    result = await environment_server.run_request(_request())

    # A retryable agent failure stays a retryable failure, not a fixed reward.
    assert result.result is None
    assert result.failure.stage == "agent"
    assert result.failure.terminal is False
    assert [path for _, path, _ in client.calls][-1] == "/close_session"


@pytest.mark.parametrize(
    ("environment", "agent"),
    [({"skip_verification": True}, {}), ({}, {"skip_verification": True})],
)
async def test_skip_verification_returns_empty_aggregate_metrics_without_calling_resources(
    environment: dict[str, Any], agent: dict[str, Any]
) -> None:
    environment_server, client = _skipping_environment_server(environment=environment, agent=agent)

    metrics = await environment_server.aggregate_metrics(AggregateMetricsRequest(verify_responses=[]))

    assert metrics == AggregateMetrics()
    assert client.calls == []


@pytest.mark.parametrize(
    ("skip_verification", "masked"),
    # Masking is never read when verification is skipped, so that case needs no masked twin.
    [(False, False), (False, True), (True, False)],
)
async def test_aggregation_reports_execution_metrics_with_or_without_valid_scores(
    skip_verification: bool, masked: bool
) -> None:
    environment_server, client = _skipping_environment_server(
        environment={"skip_verification": skip_verification}, agent={}
    )
    rows = [
        {
            TASK_INDEX_KEY_NAME: 0,
            ROLLOUT_INDEX_KEY_NAME: repeat,
            "reward": 0.0,
            "mask_sample": masked,
            "ng_perf": {"completion_tokens": tokens, "num_turns": 2},
        }
        for repeat, tokens in enumerate((10, 30))
    ]
    benchmark_rows = [{k: v for k, v in row.items() if k != "ng_perf"} for row in rows]
    benchmark = compute_aggregate_metrics(benchmark_rows)
    client.responses = [_Response(benchmark.model_dump())]

    result = await environment_server.aggregate_metrics(AggregateMetricsRequest(verify_responses=rows))

    assert result.perf_summary["total_completion_tokens"] == 40
    assert [row["mean_completion_tokens"] for row in result.repeat_level_metrics] == [10, 30]
    assert all(AGENT_REF_KEY_NAME not in row for row in result.repeat_level_metrics)
    assert result.agent_metrics["mean_across_repeats/mean_completion_tokens"] == 20
    assert result.agent_metrics["ci_low_95_across_repeats/mean_completion_tokens"] < 20
    assert result.agent_metrics["ci_high_95_across_repeats/mean_completion_tokens"] > 20
    if skip_verification:
        assert client.calls == []
        assert result.key_metrics == {}
        assert result.group_level_metrics == []
    else:
        assert client.calls[0][2]["json"] == {"verify_responses": benchmark_rows}
        assert result.key_metrics == benchmark.key_metrics
    if skip_verification or masked:
        assert "mean/reward" not in result.agent_metrics


async def test_aggregation_preserves_benchmark_hooks_and_existing_execution_statistics() -> None:
    environment_server, client = _environment_server()
    rows = [
        {
            TASK_INDEX_KEY_NAME: task,
            ROLLOUT_INDEX_KEY_NAME: repeat,
            "reward": float(task == repeat),
            "response": {"usage": {"output_tokens": 1000}, "metrics": {"latency": 42}},
            "num_steps_passed": int(task == repeat),
            "num_steps_total": task + 1,
            "ng_perf": {"completion_tokens": tokens, "num_turns": turns},
        }
        for task, repeat, tokens, turns in ((0, 0, 4, 1), (1, 0, 8, 2), (0, 1, 12, 2), (1, 1, 20, 4))
    ]

    def subtask_metrics(tasks: list[list[dict[str, Any]]]) -> dict[str, float]:
        passed = sum(row["num_steps_passed"] for task in tasks for row in task)
        total = sum(row["num_steps_total"] for task in tasks for row in task)
        return {"subtask_accuracy": passed / total}

    hooks = {
        "compute_metrics_fn": subtask_metrics,
        "compute_repeat_metrics_fn": subtask_metrics,
        "get_key_metrics_fn": lambda metrics: {"subtask_accuracy": metrics["subtask_accuracy"]},
    }
    benchmark_rows = [{k: v for k, v in row.items() if k != "ng_perf"} for row in rows]
    benchmark = compute_aggregate_metrics(benchmark_rows, **hooks)
    assert benchmark.perf_summary is None
    body = AggregateMetricsRequest(verify_responses=rows)
    original = body.model_dump_json()
    for _ in range(2):
        client.responses = [_Response(benchmark.model_dump())]
        result = await environment_server.aggregate_metrics(body)
        assert result == compute_aggregate_metrics(rows, **hooks)
        assert result.key_metrics == {"subtask_accuracy": pytest.approx(1 / 3)}
        assert [row["mean_completion_tokens"] for row in result.repeat_level_metrics] == [6, 16]
        assert result.perf_summary["total_completion_tokens"] == 44
        assert body.model_dump_json() == original
        assert client.calls[-1][0:2] == ("resources", "/aggregate_metrics")
        assert client.calls[-1][2]["json"] == {"verify_responses": benchmark_rows}


@pytest.mark.parametrize("indexed", [False, True])
async def test_aggregation_preserves_custom_repeat_rows_without_indices(indexed: bool) -> None:
    environment_server, client = _environment_server()
    repeat_rows = [{"sample_count": 2, "mean/reward": 0.5}]
    if indexed:
        repeat_rows.append({ROLLOUT_INDEX_KEY_NAME: 1, "sample_count": 1})
    benchmark = AggregateMetrics(repeat_level_metrics=repeat_rows, key_metrics={"custom_score": 0.5})
    client.responses = [_Response(benchmark.model_dump())]
    rows = [{ROLLOUT_INDEX_KEY_NAME: 0, "ng_perf": {"completion_tokens": 10}}]

    result = await environment_server.aggregate_metrics(AggregateMetricsRequest(verify_responses=rows))

    assert result.repeat_level_metrics == repeat_rows
    assert result.key_metrics == benchmark.key_metrics
    assert result.perf_summary["total_completion_tokens"] == 10
    assert "mean_across_repeats/mean_completion_tokens" not in result.agent_metrics


async def test_aggregation_counts_execution_before_resources_filters_quality() -> None:
    environment_server, client = _environment_server()
    # A resources server override may select a stage with repeated task/repeat identities.
    rows = [
        {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": reward, "ng_perf": perf}
        for reward, perf in ((0.0, {"completion_tokens": 10}), (1.0, {"completion_tokens": 30}))
    ]
    benchmark = compute_aggregate_metrics([{k: v for k, v in rows[1].items() if k != "ng_perf"}])
    client.responses = [_Response(benchmark.model_dump())]

    result = await environment_server.aggregate_metrics(AggregateMetricsRequest(verify_responses=rows))

    assert result.group_level_metrics == benchmark.group_level_metrics
    assert result.key_metrics == benchmark.key_metrics
    assert result.agent_metrics["mean/reward"] == 1.0
    assert result.perf_summary["total_completion_tokens"] == 40
    assert result.repeat_level_metrics[0]["mean_completion_tokens"] == 20


async def test_aggregation_withholds_observations_of_any_type_from_resources() -> None:
    environment_server, client = _environment_server()
    rows = [
        {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 1.0, "ng_perf": None},
        {TASK_INDEX_KEY_NAME: 1, ROLLOUT_INDEX_KEY_NAME: 0, "reward": 0.0, "ng_perf": "not-a-summary"},
        {
            TASK_INDEX_KEY_NAME: 2,
            ROLLOUT_INDEX_KEY_NAME: 0,
            "reward": 1.0,
            "ng_perf": {"completion_tokens": 12, "num_turns": 3},
        },
    ]
    benchmark_rows = [{k: v for k, v in row.items() if k != "ng_perf"} for row in rows]
    client.responses = [_Response(compute_aggregate_metrics(benchmark_rows).model_dump())]

    result = await environment_server.aggregate_metrics(AggregateMetricsRequest(verify_responses=rows))

    assert client.calls[-1][2]["json"] == {"verify_responses": benchmark_rows}
    assert result.perf_summary["overall_observability_coverage"] == pytest.approx(1 / 3)
    assert result.perf_summary["total_completion_tokens"] == 12
    assert result.key_metrics["mean/reward"] == pytest.approx(2 / 3)


async def test_aggregation_returns_resources_repeat_rows_as_published_when_nothing_was_observed() -> None:
    environment_server, client = _environment_server()
    published = AggregateMetrics(
        agent_metrics={"mean/reward": 1.0},
        key_metrics={"mean/reward": 1.0},
        repeat_level_metrics=[{"mean/reward": 1.0}],
    )
    client.responses = [_Response(published.model_dump())]

    result = await environment_server.aggregate_metrics(
        AggregateMetricsRequest(verify_responses=[{TASK_INDEX_KEY_NAME: 0, "reward": 1.0}])
    )

    assert result == published


async def test_environment_resources_binding_is_independent_of_the_agents() -> None:
    environment_server, client = _environment_server(resources_tool_transports=["direct_http"])
    client.global_config_dict.agent.responses_api_agents.test.update(
        {"resources_server": {"type": "resources_servers", "name": "agents_resources"}}
    )

    result = await environment_server.run_request(_request())

    assert result.result.reward == 1.0
    resources_calls = [path for server, path, _ in client.calls if server == "resources"]
    assert resources_calls == ["/seed_session", "/verify", "/close_session"]
    assert not any(server == "agents_resources" for server, _, _ in client.calls)
    create_body = AgentSeedSessionRequest.model_validate(client.calls[1][2]["json"])
    assert [access.name for access in create_body.tool_accesses] == ["resources.direct_http"]


@pytest.mark.parametrize("resources", [{}, {"resources_server": None}])
def test_environment_requires_its_own_resources_binding(resources: dict) -> None:
    configured, _ = _environment_server()
    config = configured.config.model_dump(exclude={"resources_server"})

    with pytest.raises(ValidationError, match="resources_server"):
        SingleAgentTurnEnvironmentServerConfig.model_validate({**config, **resources})


@pytest.mark.parametrize("close_cookies", [{}, None])
async def test_agent_without_a_resources_cookie_jar_keeps_the_seed_cookie_for_verify(
    close_cookies: dict[str, str] | None,
) -> None:
    # An agent with no direct HTTP grant never sees the Resources cookie, so it closes with no jar or an empty jar.
    # Verify and close must still carry the seed's cookie, which is how a stateful Resources Server finds the episode.
    environment, client = _environment_server()
    close = {"agent_session_id": "agent-session"}
    if close_cookies is not None:
        close["resources_cookies"] = close_cookies
    client.responses[3] = _Response(close)

    result = await environment.run_request(_request())

    assert result.result.reward == 1.0
    verify_call, resources_close_call = client.calls[4], client.calls[5]
    assert (verify_call[1], resources_close_call[1]) == ("/verify", "/close_session")
    assert verify_call[2]["cookies"] == {"session": "cookie-value"}
    assert resources_close_call[2]["cookies"] == {"session": "cookie-value"}


@pytest.mark.parametrize("reward", [0.0, 1.0])
@pytest.mark.parametrize("mask_sample", [False, True])
async def test_failed_agent_response_still_reaches_verification(reward: float, mask_sample: bool) -> None:
    environment, client = _environment_server()
    failed_response = _agent_response().model_dump(mode="json")
    failed_response.update(
        status="failed",
        error={"code": "server_error", "message": "Model generated invalid tool call: finish"},
        metadata={"partial": "true", "turns": "26"},
    )
    client.responses[2] = _Response(failed_response)
    verification = orjson.loads(client.responses[4].body)
    verification.update(response=failed_response, reward=reward, mask_sample=mask_sample)
    client.responses[4] = _Response(verification)

    result = await environment.run_request(_request())

    assert result.failure is None
    assert [path for _, path, _ in client.calls][-3:] == [
        "/v1/agent_sessions/close",
        "/verify",
        "/close_session",
    ]
    forwarded = NeMoGymResponse.model_validate(client.calls[4][2]["json"]["response"])
    assert forwarded == NeMoGymResponse.model_validate(failed_response)
    assert client.calls[4][2]["cookies"] == {"session": "updated-cookie"}
    assert result.result.response == forwarded
    assert result.result.reward == reward
    assert result.result.mask_sample is mask_sample
    assert result.result.response.status == "failed"


@pytest.mark.parametrize("forward_agent_evidence", [None, False, True])
@pytest.mark.parametrize("mask_sample", [False, True])
@pytest.mark.parametrize("result_path", ["episode-request", "flat-adapter"])
async def test_results_preserve_verification_and_observations(
    mask_sample: bool, result_path: str, forward_agent_evidence: bool | None
) -> None:
    environment, client = _environment_server()
    if forward_agent_evidence is not None:
        environment.config.forward_agent_evidence = forward_agent_evidence
    observations = {
        "source": "hermes",
        "records": [
            {
                "kind": "agent_invocation",
                "invocation_id": "root",
                "status": "completed",
                "model_calls": [{"model_call_id": "model-call-1"}],
            }
        ],
    }
    trajectory = {
        "task_id": "task",
        "rollout_id": "rollout",
        "turns": [
            {
                "invocation_id": "root",
                "task_id": "task",
                "rollout_id": "rollout",
                "turn_no": 1,
                "timestamp": 1.0,
                "step_count": 2,
                "model_calls": [{"model_call_id": "model-call-1"}],
            }
        ],
    }
    close_body = orjson.loads(client.responses[3].body)
    close_body["agent_observations"] = observations
    close_body["trajectory"] = trajectory
    client.responses[3] = _Response(close_body)
    verification_body = orjson.loads(client.responses[4].body)
    verification_body.update(mask_sample=mask_sample, grader_output={"resolved": True})
    client.responses[4] = _Response(verification_body)

    result = await environment.run_request(_request())
    result = SingleAgentTurnResponse.model_validate_json(result.model_dump_json())
    assert result.result.mask_sample is mask_sample
    assert result.result.reward == 1.0
    assert result.result.model_extra["benchmark_field"] == "preserved"
    assert result.result.model_extra["grader_output"] == {"resolved": True}
    assert result.result.response == _agent_response()
    assert result.result.ng_agent_observations == AgentObservationBundle.model_validate(observations)
    # The harness's own turns from the close reach the result in the slot rollout collection reads.
    assert result.result.ng_trajectory == TrajectoryRecord.model_validate(trajectory)
    verify_body = next(kwargs["json"] for _, path, kwargs in client.calls if path == "/verify")
    if forward_agent_evidence:
        assert verify_body["ng_trajectory"] == TrajectoryRecord.model_validate(trajectory).model_dump(mode="json")
        assert verify_body["ng_agent_observations"] == AgentObservationBundle.model_validate(observations).model_dump(
            mode="json"
        )
    else:
        assert "ng_trajectory" not in verify_body
        assert "ng_agent_observations" not in verify_body
    if result_path != "flat-adapter":
        return
    adapter = SingleAgentTurnLegacyEnvironmentServer(config=environment.config, server_client=client)
    legacy = adapter._legacy_result(result)
    assert legacy["mask_sample"] is mask_sample
    assert legacy["reward"] == 1.0
    assert legacy["benchmark_field"] == "preserved"
    assert legacy["grader_output"] == {"resolved": True}
    assert legacy["response"] == _agent_response().model_dump(mode="json")
    assert legacy["ng_agent_observations"] == AgentObservationBundle.model_validate(observations).model_dump(
        mode="json"
    )
    assert legacy["ng_trajectory"] == TrajectoryRecord.model_validate(trajectory).model_dump(mode="json")


@pytest.mark.parametrize("stage", ["agent", "verification"])
@pytest.mark.parametrize(
    "error",
    [
        ClientConnectionError("connection lost"),
        ValueError("invalid payload"),
        ClientResponseError(
            request_info=SimpleNamespace(real_url="http://agent/v1/responses"),
            history=(),
            status=500,
            message="Hermes agent failed: HTTP 429 Too Many Requests",
        ),
    ],
)
async def test_dependency_failure_closes_sessions(stage: str, error: Exception) -> None:
    environment, client = _environment_server()
    observations = {
        "source": "hermes",
        "records": [{"kind": "agent_invocation", "invocation_id": "root", "status": "failed", "model_calls": []}],
    }
    # One decision taken before the failure: the collector keeps it only if the failure row carries it.
    trajectory = {
        "task_id": "t",
        "rollout_id": "r",
        "turns": [
            {
                "invocation_id": "root",
                "task_id": "t",
                "rollout_id": "r",
                "turn_no": 1,
                "timestamp": 1.0,
                "question": "do it",
                "answer": [],
                "step_count": 2,
                "model_calls": [
                    {"model_ref": {"type": "responses_api_models", "name": "policy"}, "response_id": "resp_0"}
                ],
            }
        ],
    }
    close_body = orjson.loads(client.responses[3].body)
    close_body["agent_observations"] = observations
    close_body["trajectory"] = trajectory
    client.responses[3] = _Response(close_body)
    responses = client.responses
    if stage == "agent":
        client.responses = [*responses[:2], error, responses[3], responses[5]]
    else:
        client.responses = [*responses[:4], error, responses[5]]

    result = await environment.run_request(_request())

    assert result.result is None
    assert result.failure.stage == stage
    assert result.failure.failure_reason == str(error)
    assert result.failure.terminal is isinstance(error, ValueError)
    assert result.failure.partial_response == (_agent_response() if stage == "verification" else None)
    # The closed agent session's evidence survives the failure, including in the legacy flat reply: the
    # observations and the decisions taken before the failure, with their model-call references and step counts.
    assert result.failure.agent_observations == AgentObservationBundle.model_validate(observations)
    assert result.failure.trajectory == TrajectoryRecord.model_validate(trajectory)
    [turn] = result.failure.trajectory.turns
    assert (turn.step_count, turn.model_calls[0].response_id) == (2, "resp_0")
    assert result.model_dump(mode="json")["failure"]["trajectory"]["turns"][0]["step_count"] == 2
    legacy = SingleAgentTurnLegacyEnvironmentServer(config=environment.config, server_client=client)._legacy_result(
        result
    )
    assert legacy["ng_agent_observations"] == AgentObservationBundle.model_validate(observations).model_dump(
        mode="json"
    )
    assert legacy["ng_trajectory"] == TrajectoryRecord.model_validate(trajectory).model_dump(mode="json")
    paths = [path for _, path, _ in client.calls]
    assert paths == [
        "/seed_session",
        "/v1/agent_sessions",
        "/ng-rollout/rollout-a2/v1/responses",
        "/v1/agent_sessions/close",
        *(["/verify"] if stage == "verification" else []),
        "/close_session",
    ]
    assert not client.responses


async def test_admission_timeout_is_retryable_without_starting_sessions() -> None:
    environment, client = _environment_server()
    environment = SingleAgentTurnEnvironmentServer(
        config=environment.config.model_copy(update={"max_concurrent_episodes": 1, "queue_timeout_seconds": 0.01}),
        server_client=client,
    )
    async with environment._admission:
        result = await environment.run_request(_request())

    assert result.result is None
    assert result.failure.failure_reason == "Episode admission timed out"
    assert result.failure.terminal is False
    assert client.calls == []


@pytest.mark.parametrize("cancel", [False, True], ids=["episode-timeout", "caller-cancellation"])
async def test_interrupted_activation_closes_agent_before_resources(
    monkeypatch: pytest.MonkeyPatch, *, cancel: bool
) -> None:
    environment, client = _environment_server()
    environment.config.default_episode_timeout_seconds = 0.05
    responses = client.responses
    client.responses = [*responses[:2], responses[3], responses[5]]
    activation_started = asyncio.Event()
    original_post = _Client.post

    async def post(self, server_name: str, url_path: str, **kwargs) -> _Response:
        if url_path.endswith("/v1/responses"):
            self.calls.append((server_name, url_path, kwargs))
            activation_started.set()
            await asyncio.Event().wait()
            raise AssertionError("Activation must be interrupted")
        return await original_post(self, server_name, url_path, **kwargs)

    monkeypatch.setattr(_Client, "post", post)
    run_task = asyncio.create_task(environment.run_request(_request()))
    await asyncio.wait_for(activation_started.wait(), timeout=1)
    if cancel:
        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run_task
    else:
        result = await asyncio.wait_for(run_task, timeout=1)
        assert result.result is None
        assert result.failure.failure_reason == "Episode timed out"
        assert result.failure.terminal is False

    assert [path for _, path, _ in client.calls] == [
        "/seed_session",
        "/v1/agent_sessions",
        "/ng-rollout/rollout-a2/v1/responses",
        "/v1/agent_sessions/close",
        "/close_session",
    ]
    assert not client.responses


@pytest.mark.parametrize("reported, expected", [({"x-ng-checkpoint-verify": "replay"}, "replay"), ({}, "wait")])
async def test_verify_step_mode_comes_from_the_resources_seed_reply(reported: dict, expected: str) -> None:
    environment_server, client = _environment_server()
    client.responses[0] = _Response({"resources_session_id": "resources-session"}, reported)
    modes: list[str] = []

    def record_step(request: object, mode: str) -> contextlib.AbstractAsyncContextManager[None]:
        modes.append(mode)
        return contextlib.nullcontext()

    object.__setattr__(environment_server, "checkpoint_step", record_step)
    await environment_server.run_request(_request())

    # Seeding and the agent invocation replay; closing the agent waits; verification follows the seed reply.
    assert modes == ["replay", "replay", "wait", expected]


@pytest.mark.parametrize("restarting_seed", [None, 0, 1], ids=["neither", "resources", "agent"])
async def test_a_seed_reply_that_cannot_be_captured_makes_the_episode_a_restart(restarting_seed: int | None) -> None:
    environment_server, client = _environment_server()
    if restarting_seed is not None:
        # Response 0 answers the resources seed, response 1 the agent seed.
        reply = client.responses[restarting_seed]
        client.responses[restarting_seed] = _Response(orjson.loads(reply.body), {"x-ng-checkpoint-restart": "1"})
    restarts: list[object] = []

    async def record_restart(request: object) -> None:
        restarts.append(request)

    object.__setattr__(environment_server, "checkpoint_restart", record_restart)
    await environment_server.run_request(_request())

    assert len(restarts) == (0 if restarting_seed is None else 1)


@pytest.mark.parametrize("lends_sandbox", [False, True], ids=["agent_owns_sandbox", "agent_borrows_sandbox"])
@pytest.mark.parametrize("rebinds", [False, True], ids=["agent_keeps_grants", "agent_rebinds_grants"])
@pytest.mark.parametrize("transports", [["direct_http"], ["mcp"], ["direct_http", "mcp"]])
async def test_an_episode_that_grants_mcp_access_restarts_unless_its_agent_borrows_a_sandbox_and_rebinds_grants(
    transports: list[Literal["direct_http", "mcp"]], rebinds: bool, lends_sandbox: bool
) -> None:
    environment_server, client = _environment_server(resources_tool_transports=transports)
    seed: dict[str, Any] = {
        "resources_session_id": "resources-session",
        "resources_tools": {"server_name": "resources", "headers": {"X-NeMo-Gym-Session-Token": "token"}},
    }
    if lends_sandbox:
        seed["sandbox_access"] = _sandbox_access("lent")
    client.responses[0] = _Response(seed)
    if rebinds:
        client.responses[1] = _Response(
            {"agent_session_id": "agent-session"}, {"x-ng-checkpoint-rebinds-tool-accesses": "1"}
        )
    restarts: list[list[str]] = []

    async def record_restart(request: object) -> None:
        restarts.append([path for _, path, _ in client.calls])

    object.__setattr__(environment_server, "checkpoint_restart", record_restart)
    await environment_server.run_request(_request())

    # The MCP token names this attempt, and only a restore's re-seed carries the replacement attempt's token.
    # A restore re-seeds only an episode whose agent borrows a sandbox, so without one the episode restarts,
    # marked before the agent seed creates a session any checkpoint could export.
    # An agent that keeps its token restarts too, as its own seed reply says;
    # the reply is checked again here for an agent whose own check misses it.
    expected = []
    if "mcp" in transports and not lends_sandbox:
        expected.append(["/seed_session"])
    if "mcp" in transports and not rebinds:
        expected.append(["/seed_session", "/v1/agent_sessions"])
    assert restarts == expected


async def test_an_agent_that_returns_during_a_checkpoint_parks_at_close_agent_and_stays_ready() -> None:
    from nemo_gym.server_runtime import CheckpointRequest, EnvironmentParticipant, ParticipantControlPlane

    environment_server, client = _environment_server()
    participant = EnvironmentParticipant(mode="exported")
    environment_server._checkpoint = participant
    controller = ParticipantControlPlane(participant, instance_name="environment", lease_grace_seconds=60)
    client.slow_path = environment_server._agent_responses_path(_request())
    running = asyncio.create_task(environment_server.run_request(_request()))
    # The agent call is under way before the checkpoint opens.
    async with asyncio.timeout(5):
        while not any(path == client.slow_path for _, path, _ in client.calls):
            await asyncio.sleep(0.01)
    checkpoint = {"checkpoint_id": "c1", "deadline_ts": time.time() + 5}
    prepared = await controller.prepare(CheckpointRequest(**checkpoint))

    def parked_at_close_agent() -> bool:
        records = participant.export_records(None)
        return len(records) == 1 and (records[0].boundary or {}).get("next") == "close_agent"

    # The agent returns while the checkpoint is open, and the episode parks at its next boundary.
    async with asyncio.timeout(5):
        while not parked_at_close_agent():
            await asyncio.sleep(0.01)
    report = participant.readiness()
    [record] = participant.export_records(None)
    await controller.resume(CheckpointRequest(**checkpoint))
    response = await running

    assert prepared["phase"] == "prepared"
    assert report.ready, report.blockers
    assert record.boundary["next"] == "close_agent"
    assert response.result.reward == 1.0


async def test_an_episode_restored_at_close_agent_closes_and_verifies_without_invoking_the_agent() -> None:
    from nemo_gym.server_runtime import EnvironmentParticipant, EpisodeRecord, task_digest

    environment_server, client = _environment_server()
    participant = EnvironmentParticipant(mode="exported")
    environment_server._checkpoint = participant
    request = _request()
    handles = {"resources_session_id": "resources-session", "agent_session_id": "agent-session"}
    participant.restore_records(
        [
            EpisodeRecord(
                episode_id=request.episode_id.model_copy(update={"attempt": request.episode_id.attempt - 1}),
                task_digest=task_digest(request.task.model_dump(mode="json")),
                boundary={
                    "next": "close_agent",
                    "handles": handles,
                    "response": _agent_response().model_dump(mode="json"),
                },
            )
        ]
    )
    # Only the close, the verification, and the final resources close remain.
    del client.responses[:3]
    response = await environment_server.run_request(request)

    assert [path for _, path, _ in client.calls] == ["/v1/agent_sessions/close", "/verify", "/close_session"]
    assert response.result.reward == 1.0


async def test_an_episode_restored_at_verify_with_skip_on_closes_without_verifying() -> None:
    from nemo_gym.server_runtime import EnvironmentParticipant, EpisodeRecord, task_digest

    environment_server, client = _skipping_environment_server(
        environment={"skip_verification": True, "skip_verification_reward": 0.5}, agent={}
    )
    participant = EnvironmentParticipant(mode="exported")
    environment_server._checkpoint = participant
    request = _request()
    participant.restore_records(
        [
            EpisodeRecord(
                episode_id=request.episode_id.model_copy(update={"attempt": request.episode_id.attempt - 1}),
                task_digest=task_digest(request.task.model_dump(mode="json")),
                boundary={
                    "next": "verify",
                    "handles": {"resources_session_id": "resources-session", "agent_session_id": "agent-session"},
                    "response": _agent_response().model_dump(mode="json"),
                },
            )
        ]
    )
    # Only the final resources close remains.
    del client.responses[:4]
    response = await environment_server.run_request(request)

    assert [path for _, path, _ in client.calls] == ["/close_session"]
    assert response.result.reward == 0.5
    assert response.result.model_dump()["verification_skipped"] is True


class _HoldingClient(_Client):
    """Holds every call until ``released`` is set, and records which calls started before then."""

    released: asyncio.Event = Field(default_factory=asyncio.Event)
    started: list[str] = []

    async def post(self, server_name: str, url_path: str, **kwargs) -> _Response:
        self.started.append(url_path)
        await self.released.wait()
        return await super().post(server_name, url_path, **kwargs)


@pytest.mark.parametrize("stage", ["close_agent", "return"])
async def test_a_restored_replacement_admitted_during_a_second_checkpoint_parks_before_its_stage(
    stage: str, tmp_path: Path
) -> None:
    from environment_servers.single_agent_turn.app import SessionHandles
    from nemo_gym.server_runtime import (
        CheckpointRequest,
        CommitRequest,
        EnvironmentParticipant,
        EpisodeRecord,
        ParticipantControlPlane,
        RestoreRequest,
        task_digest,
        write_participant_state,
    )

    environment_server, client = _environment_server(client_type=_HoldingClient)
    participant = EnvironmentParticipant(mode="exported")
    environment_server._checkpoint = participant
    controller = ParticipantControlPlane(participant, instance_name="environment", lease_grace_seconds=60)
    request = _request()
    first_attempt = request.episode_id.model_copy(update={"attempt": request.episode_id.attempt - 1})
    handles = SessionHandles(resources_session_id="resources-session", agent_session_id="agent-session").model_dump()
    response = _agent_response().model_dump(mode="json")
    result = SingleAgentTurnResult.model_validate(
        {"responses_create_params": {"input": "task"}, "response": response, "reward": 1.0}
    ).model_dump(mode="json")
    if stage == "close_agent":
        boundary = {"next": "close_agent", "handles": handles, "response": response}
        remaining = ["/v1/agent_sessions/close", "/verify", "/close_session"]
    else:
        boundary = {
            "next": "return",
            "handles": handles,
            "result": result,
            "observations": None,
            "trajectory": None,
        }
        remaining = ["/close_session"]
    record = EpisodeRecord(
        episode_id=first_attempt, task_digest=task_digest(request.task.model_dump(mode="json")), boundary=boundary
    )
    write_participant_state(
        tmp_path / "c0",
        kind="environment",
        instance="environment",
        checkpoint_id="c0",
        records=[record.to_json_record()],
    )
    deadline = time.time() + 30
    await controller.restore(
        RestoreRequest(
            checkpoint_id="r1", deadline_ts=deadline, checkpoint_dir=str(tmp_path / "c0"), episode_ids=[first_attempt]
        )
    )
    await controller.resume(CheckpointRequest(checkpoint_id="r1", deadline_ts=deadline))
    # A second checkpoint prepares before the replacement arrives.
    second = CheckpointRequest(checkpoint_id="c2", deadline_ts=deadline)
    prepared = await controller.prepare(second)
    del client.responses[: len(client.responses) - len(remaining)]
    running = asyncio.create_task(environment_server.run_request(request))

    def parked() -> bool:
        live = request.episode_id.capture_key in participant.steps.keys()
        return live and len(participant.export_records(None)) == 1

    async with asyncio.timeout(5):
        while not (parked() or client.started or running.done()):
            await asyncio.sleep(0.01)
    ready = participant.readiness().ready
    started_before_resume = list(client.started)
    replied_before_resume = running.done()

    assert prepared["phase"] == "prepared"
    # The replacement parks at its restored boundary before it closes anything or ends.
    assert (ready, started_before_resume, replied_before_resume) == (True, [], False)
    committed = await controller.commit(
        CommitRequest(**second.model_dump(), checkpoint_dir=str(tmp_path / "c2"), episode_ids=[request.episode_id])
    )
    [exported] = participant.export_records([request.episode_id])
    await controller.resume(second)
    client.released.set()
    reply = await running

    assert committed["episode_ids"] == [request.episode_id.capture_key]
    assert exported.boundary == boundary
    assert [path for _, path, _ in client.calls] == remaining
    assert reply.result.reward == 1.0


class _AgentGateClient(_Client):
    """Holds the agent call until ``released`` is set."""

    released: asyncio.Event = Field(default_factory=asyncio.Event)

    async def post(self, server_name: str, url_path: str, **kwargs) -> _Response:
        if url_path.endswith("/v1/responses"):
            self.calls.append((server_name, url_path, kwargs))
            await self.released.wait()
            raise ClientConnectionError("agent connection lost")
        return await super().post(server_name, url_path, **kwargs)


async def test_an_agent_failure_during_a_checkpoint_closes_the_agent_only_after_resume() -> None:
    from nemo_gym.server_runtime import CheckpointRequest, EnvironmentParticipant, ParticipantControlPlane

    environment_server, client = _environment_server(client_type=_AgentGateClient)
    participant = EnvironmentParticipant(mode="exported")
    environment_server._checkpoint = participant
    controller = ParticipantControlPlane(participant, instance_name="environment", lease_grace_seconds=60)
    observations = {
        "source": "hermes",
        "records": [{"kind": "agent_invocation", "invocation_id": "root", "status": "failed", "model_calls": []}],
    }
    close_body = orjson.loads(client.responses[3].body)
    close_body["agent_observations"] = observations
    # The agent call takes no scripted reply; the close and the final resources close follow it.
    client.responses = [*client.responses[:2], _Response(close_body), client.responses[5]]
    running = asyncio.create_task(environment_server.run_request(_request()))
    agent_path = environment_server._agent_responses_path(_request())
    async with asyncio.timeout(5):
        while not any(path == agent_path for _, path, _ in client.calls):
            await asyncio.sleep(0.01)
    checkpoint = CheckpointRequest(checkpoint_id="c1", deadline_ts=time.time() + 30)
    prepared = await controller.prepare(checkpoint)
    client.released.set()
    # The failed activation leaves the episode with no boundary, parked until resume.
    async with asyncio.timeout(5):
        while [record.boundary for record in participant.export_records(None)] != [None]:
            await asyncio.sleep(0.01)
    ready = participant.readiness().ready
    paths_before_resume = [path for _, path, _ in client.calls]
    replied_before_resume = running.done()
    await controller.resume(checkpoint)
    result = await running

    assert prepared["phase"] == "prepared" and ready and not replied_before_resume
    assert "/v1/agent_sessions/close" not in paths_before_resume
    # After resume the agent is closed at once, and its evidence travels with the failure.
    assert [path for _, path, _ in client.calls][-2:] == ["/v1/agent_sessions/close", "/close_session"]
    assert result.failure.stage == "agent"
    assert result.failure.agent_observations == AgentObservationBundle.model_validate(observations)


async def test_boundary_payloads_are_not_built_without_checkpointing(monkeypatch: pytest.MonkeyPatch) -> None:
    environment_server, _ = _environment_server()
    dumps: list[str] = []
    original = SingleAgentTurnResult.model_dump

    def counting(self: SingleAgentTurnResult, *args: Any, **kwargs: Any) -> dict:
        dumps.append("result")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SingleAgentTurnResult, "model_dump", counting)
    await environment_server.run_request(_request())

    # The return boundary's payload is the only dump of the verification result, and nothing records it here.
    assert dumps == []


class _ForwardedResponse:
    """An agent server's reply, as the environment server's HTTP client presents it."""

    def __init__(self, reply: httpx.Response) -> None:
        self.ok = reply.is_success
        self.status = reply.status_code
        self.headers = reply.headers
        self.cookies = {name: SimpleNamespace(value=value) for name, value in reply.cookies.items()}
        self.body = reply.content

    async def read(self) -> bytes:
        return self.body


class _AgentForwardingClient(_Client):
    """Sends the environment server's agent calls to a real agent server; scripts every other call."""

    agent: Any = None

    async def post(self, server_name: str, url_path: str, **kwargs) -> Any:
        if server_name != "agent":
            return await super().post(server_name, url_path, **kwargs)
        self.calls.append((server_name, url_path, kwargs))
        body = kwargs.get("json")
        if isinstance(body, BaseModel):
            body = body.model_dump(mode="json", exclude_unset=True)
        headers = dict(kwargs.get("headers") or {})
        cookies = kwargs.get("cookies") or {}
        if cookies:
            headers["cookie"] = "; ".join(f"{name}={value}" for name, value in cookies.items())
        reply = await self.agent.post(url_path, json=body, headers=headers)
        # The environment server keeps the agent's cookies in its handles, as a checkpoint records them.
        self.agent.cookies.clear()
        return _ForwardedResponse(reply)


def _checkpointed_agent(model_calls: list[str]) -> tuple[Any, httpx.AsyncClient]:
    """A Simple Agent with checkpointing on, whose model replies at once and records each call."""
    from responses_api_agents.simple_agent.app import ModelServerRef, SimpleAgent, SimpleAgentConfig

    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {
        "observability_enabled": True,
        "checkpoint": {"enabled": True, "control_auth_token": "t"},
    }

    async def model(*, url_path: str, **kwargs: Any) -> Any:
        model_calls.append(url_path)
        reply = MagicMock(status=200, cookies={}, ok=True)
        reply.read = AsyncMock(return_value=orjson.dumps(_agent_response().model_dump(mode="json")))
        return reply

    client.post = AsyncMock(side_effect=model)
    agent = SimpleAgent(
        config=SimpleAgentConfig(
            host="agent",
            port=8001,
            entrypoint="app.py",
            name="agent",
            model_server=ModelServerRef(type="responses_api_models", name="model"),
        ),
        server_client=client,
    )
    return agent, httpx.AsyncClient(
        transport=httpx.ASGITransport(app=agent.setup_webserver()), base_url="http://agent"
    )


async def test_an_agent_reply_lost_to_a_restore_is_given_again_without_running_the_activation() -> None:
    from environment_servers.single_agent_turn.app import SessionHandles
    from nemo_gym.server_runtime import (
        EnvironmentParticipant,
        EpisodeRecord,
        ResourcesSeedSessionResponse,
        task_digest,
    )

    request = _request()
    first_attempt = request.model_copy(update={"episode_id": request.episode_id.model_copy(update={"attempt": 1})})
    model_calls: list[str] = []
    handles = SessionHandles(resources_session_id="resources-session", agent_session_id="agent-session")

    # Before the crash, the agent finishes the activation and its checkpoint follows the reply,
    # while the environment server's checkpoint precedes the reply: its episode is still at invoke_agent.
    agent, agent_http = _checkpointed_agent(model_calls)
    environment, client = _environment_server(client_type=_AgentForwardingClient)
    client.agent = agent_http
    async with agent_http:
        await environment._seed_agent(
            first_attempt, handles, ResourcesSeedSessionResponse(resources_session_id="resources-session")
        )
        environment_boundary = {"next": "invoke_agent", "handles": handles.model_dump()}
        await environment._invoke_agent(first_attempt, handles)
        agent_records = await agent.checkpoint_participant.export(None, checkpoint_id="c")
    observations = agent._session_state("agent-session").observations

    # Both are restored, and the environment server invokes the activation again.
    restored_agent, restored_http = _checkpointed_agent(model_calls)
    await restored_agent.checkpoint_participant.install(agent_records, [first_attempt.episode_id])
    environment, client = _environment_server(client_type=_AgentForwardingClient)
    client.agent = restored_http
    # Only the verification and the resources close are scripted; the agent answers the rest.
    del client.responses[:4]
    participant = EnvironmentParticipant(mode="exported")
    environment._checkpoint = participant
    participant.restore_records(
        [
            EpisodeRecord(
                episode_id=first_attempt.episode_id,
                task_digest=task_digest(request.task.model_dump(mode="json")),
                boundary=environment_boundary,
            )
        ]
    )
    async with restored_http:
        response = await environment.run_request(request)

    assert [path for _, path, _ in client.calls] == [
        "/ng-rollout/rollout-a2/v1/responses",
        "/v1/agent_sessions/close",
        "/verify",
        "/close_session",
    ]
    # The agent gave the reply it already gave, without calling the model again.
    assert model_calls == ["/ng-rollout/rollout-a1/v1/responses"]
    assert response.result.reward == 1.0
    assert response.result.ng_agent_observations == observations


async def test_with_checkpointing_on_a_direct_http_grant_names_the_seeding_attempt() -> None:
    from nemo_gym.server_runtime import EnvironmentParticipant

    environment_server, client = _environment_server(resources_tool_transports=["direct_http"])
    environment_server._checkpoint = EnvironmentParticipant(mode="exported")
    await environment_server.run_request(_request())

    [tool_access] = AgentSeedSessionRequest.model_validate(client.calls[1][2]["json"]).tool_accesses
    # The Resources Server refuses a tool call that names no attempt, so the grant carries the rollout prefix.
    assert str(tool_access.base_url) == "http://resources:8000/ng-rollout/rollout-a2"


async def test_verify_says_that_the_resources_session_is_closed_afterwards() -> None:
    environment_server, client = _environment_server()
    await environment_server.run_request(_request())

    [verify_call] = [call for _, path, call in client.calls if path == "/verify"]
    paths = [path for _, path, _ in client.calls]
    # So the Resources Server keeps the session tracked until the close, which then runs its close handler.
    assert verify_call["headers"]["x-ng-checkpoint-close-follows"] == "1"
    assert paths.index("/close_session") > paths.index("/verify")


def _lookup_reply() -> MagicMock:
    response = MagicMock(status=200, cookies={}, ok=True)
    response.content.read = AsyncMock(return_value=b"42")
    return response


def _tool_calling_agent() -> Any:
    """A Simple Agent with capture on whose model calls the ``lookup`` tool once, then answers."""
    from responses_api_agents.simple_agent.app import ModelServerRef, SimpleAgent, SimpleAgentConfig

    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {"observability_enabled": True}
    agent = SimpleAgent(
        config=SimpleAgentConfig(
            host="agent",
            port=8001,
            entrypoint="app.py",
            name="agent",
            model_server=ModelServerRef(type="responses_api_models", name="model"),
            resources_server=ResourcesServerRef(type="resources_servers", name="resources"),
        ),
        server_client=client,
    )
    tool_call = NeMoGymResponse.model_validate(
        _agent_response().model_dump(mode="json")
        | {
            "id": "response-tool",
            "output": [
                {
                    "type": "function_call",
                    "id": "function-call",
                    "call_id": "call-1",
                    "name": "lookup",
                    "arguments": '{"q": "x"}',
                    "status": "completed",
                }
            ],
        }
    )
    model_replies = iter((tool_call, _agent_response()))

    def reply(body: dict) -> MagicMock:
        response = MagicMock(status=200, cookies={}, ok=True)
        response.read = AsyncMock(return_value=orjson.dumps(body))
        return response

    async def post(*, server_name: str, url_path: str, **kwargs: Any) -> Any:
        if server_name == "model":
            return reply(next(model_replies).model_dump(mode="json"))
        if server_name == "agent":
            # /run dispatches its episode to the agent's own /v1/responses.
            rollout_id = url_path.split("/")[2]
            request = MagicMock(cookies=kwargs.get("cookies") or {}, path_params={"rollout_id": rollout_id})
            return reply((await agent.responses(request, Response(), kwargs["json"])).model_dump(mode="json"))
        if url_path == "/lookup":
            return _lookup_reply()
        if url_path == "/seed_session":
            return reply({})
        assert url_path == "/verify"
        return reply(kwargs["json"] | {"reward": 1.0})

    client.post = AsyncMock(side_effect=post)
    return agent


async def test_a_session_reports_the_tools_the_agent_executed_as_run_does(monkeypatch: pytest.MonkeyPatch) -> None:
    from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME
    from nemo_gym.rollouts.rollout_perf import _build_ng_perf
    from nemo_gym.rollouts.trajectory_builder import _attach_trajectory_record
    from responses_api_agents.simple_agent import app as simple_agent_app
    from responses_api_agents.simple_agent.app import SimpleAgentRunRequest

    row = {TASK_INDEX_KEY_NAME: 0, ROLLOUT_INDEX_KEY_NAME: 0, "instance_id": "task"}

    def collected(result: dict) -> tuple[list[tuple], int]:
        _attach_trajectory_record(row, result)
        trajectory = TrajectoryRecord.model_validate(result["ng_trajectory"])
        tools = [(tool.invocation_id, tool.tool_name, tool.status, tool.output) for tool in trajectory.tool_calls]
        return tools, _build_ng_perf(result, rollout_latency_ms=None)["num_tool_calls"]

    run_agent = _tool_calling_agent()
    run_result = await run_agent.run(
        MagicMock(cookies={}),
        SimpleAgentRunRequest.model_validate(
            {"responses_create_params": {"input": "task"}, "instance_id": "task", **row}
        ),
    )
    run_tools = collected(run_result.model_dump(mode="json"))

    session_agent = _tool_calling_agent()
    tool_calls: list[str] = []

    async def tool_request(*, url: str, **kwargs: Any) -> Any:
        tool_calls.append(url)
        return _lookup_reply()

    monkeypatch.setattr(simple_agent_app, "http_request", tool_request)
    environment, client = _environment_server(
        client_type=_AgentForwardingClient, resources_tool_transports=["direct_http"]
    )
    # The agent answers its own calls; the Resources Server's seed, verification, and close are scripted.
    del client.responses[1:4]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=session_agent.setup_webserver()), base_url="http://agent"
    ) as agent_http:
        client.agent = agent_http
        response = await environment.run_request(_request())
    legacy = SingleAgentTurnLegacyEnvironmentServer(config=environment.config, server_client=client)._legacy_result(
        response
    )

    assert tool_calls == ["http://resources:8000/lookup"]
    assert collected(legacy) == run_tools == ([("root", "lookup", "completed", "42")], 1)


@pytest.mark.parametrize(
    "outcome, verifiable, retryable",
    [
        ({"failure_kind": "agent_invalid_output"}, True, False),
        ({"failure_kind": "agent_limit"}, True, False),
        ({"failure_kind": "model_request_error", "status_code": 400}, True, False),
        ({"failure_kind": "model_request_error", "status_code": 413}, True, False),
        ({"failure_kind": "model_request_error", "status_code": 422}, True, False),
        ({"failure_kind": "model_request_error", "status_code": 401}, False, False),
        ({"failure_kind": "model_request_error", "status_code": 403}, False, False),
        ({"failure_kind": "model_request_error", "status_code": 404}, False, False),
        ({"failure_kind": "model_request_error", "status_code": 429}, False, True),
        ({"failure_kind": "model_request_error", "status_code": 500}, False, True),
        ({"failure_kind": "model_request_error", "status_code": 503}, False, True),
        ({"failure_kind": "model_transport_error"}, False, True),
        ({"failure_kind": "unknown"}, False, True),
        ({"failure_kind": "model_request_error", "status_code": 402}, False, False),
        ({"failure_kind": "model_request_error", "status_code": 409}, False, False),
        ({"failure_kind": "agent_run_error"}, False, False),
    ],
)
async def test_classified_agent_failure_policy(outcome: dict, verifiable: bool, retryable: bool) -> None:
    await _assert_classified_agent_failure_policy(outcome, verifiable, retryable)


@pytest.mark.parametrize(
    "config, outcome, verifiable, retryable",
    [
        (
            {"by_failure_kind": {"model_request_error": "retry", "unknown": "retry"}},
            {"failure_kind": "model_request_error", "status_code": 401},
            False,
            True,
        ),
        (
            {"by_failure_kind": {"model_request_error": "retry", "unknown": "retry"}},
            {"failure_kind": "unknown"},
            False,
            True,
        ),
        (
            {"by_failure_kind": {"model_request_error": "retry"}},
            {"failure_kind": "model_request_error", "status_code": 400},
            True,
            False,
        ),
        ({"by_status_code": {400: "retry"}}, {"failure_kind": "model_request_error", "status_code": 400}, False, True),
        ({"by_status_code": {503: "fail"}}, {"failure_kind": "model_request_error", "status_code": 503}, False, False),
        ({"by_status_code": {404: "retry"}}, {"failure_kind": "model_request_error", "status_code": 404}, False, True),
        ({"by_status_code": {404: "retry"}}, {"failure_kind": "model_request_error", "status_code": 429}, False, True),
        ({"by_status_code": {404: "retry"}}, {"failure_kind": "model_request_error", "status_code": 503}, False, True),
        ({"by_status_code": {404: "retry"}}, {"failure_kind": "model_request_error", "status_code": 400}, True, False),
        (
            {"by_status_code": {"503": "fail"}},
            {"failure_kind": "model_request_error", "status_code": 503},
            False,
            False,
        ),
        ({"by_failure_kind": {"unknown": "retry"}}, {"failure_kind": "model_transport_error"}, False, True),
        ({"by_failure_kind": {"unknown": "retry"}}, {"failure_kind": "agent_invalid_output"}, True, False),
        ({"by_failure_kind": {"unknown": "verify"}}, {"failure_kind": "unknown"}, True, False),
        ({"by_failure_kind": {"unknown": "fail"}}, {"failure_kind": "unknown"}, False, False),
        ({"default_action": "retry"}, {"failure_kind": "agent_run_error"}, False, True),
        ({"by_failure_kind": {}, "by_status_code": {}}, {"failure_kind": "model_transport_error"}, False, True),
    ],
)
async def test_configured_agent_failure_policy(config: dict, outcome: dict, verifiable: bool, retryable: bool) -> None:
    await _assert_classified_agent_failure_policy(outcome, verifiable, retryable, config=config)


@pytest.mark.parametrize(
    "config",
    [
        {"by_failure_kind": {"typo": "retry"}},
        {"by_failure_kind": {"unknown": "typo"}},
        {"by_status_code": {399: "retry"}},
        {"by_status_code": {600: "retry"}},
        {"default_action": "typo"},
        {"typo": "retry"},
    ],
)
def test_invalid_agent_policy_config_rejected(config: dict) -> None:
    with pytest.raises(ValidationError):
        AgentOutcomePolicyConfig.model_validate(config)


async def _assert_classified_agent_failure_policy(
    outcome: dict, verifiable: bool, retryable: bool, *, config: dict | None = None
):
    from nemo_gym.agents import AGENT_OUTCOME_METADATA_KEY, AgentOutcome

    environment, client = _environment_server()
    if config is not None:
        environment.config = SingleAgentTurnEnvironmentServerConfig.model_validate(
            {**environment.config.model_dump(), "agent_outcome_policy": config}
        )
    response = _agent_response().model_dump(mode="json")
    response.update(
        status="failed",
        error={"code": "server_error", "message": "Native failure details"},
        metadata={AGENT_OUTCOME_METADATA_KEY: AgentOutcome.model_validate(outcome).model_dump_json()},
    )
    client.responses[2] = _Response(response)
    observations = {
        "source": "agent",
        "records": [{"kind": "agent_invocation", "invocation_id": "root", "status": "failed"}],
    }
    close = orjson.loads(client.responses[3].body)
    close["agent_observations"] = observations
    client.responses[3] = _Response(close)
    if not verifiable:
        del client.responses[4]

    result = await environment.run_request(_request())

    assert ("/verify" in [path for _, path, _ in client.calls]) is verifiable
    assert not client.responses
    if verifiable:
        assert result.failure is None
        assert result.result.reward == 1.0
    else:
        assert result.result is None
        assert result.failure.stage == "agent"
        assert result.failure.terminal is not retryable
        assert result.failure.failure_reason == "Native failure details"
        assert result.failure.partial_response.model_dump(mode="json") == response
        assert result.failure.agent_observations == AgentObservationBundle.model_validate(observations)
        legacy = SingleAgentTurnLegacyEnvironmentServer(
            config=environment.config, server_client=client
        )._legacy_result(result)
        assert legacy["_ng_failure_terminal"] is not retryable
        assert legacy["_ng_failure_partial_response"] == response
        assert legacy["ng_agent_observations"] == result.failure.agent_observations.model_dump(mode="json")
        assert "reward" not in legacy
    assert [path for _, path, _ in client.calls][-1] == "/close_session"
    return result


@pytest.mark.parametrize(
    "status_code, rejected",
    [(401, True), (403, True), (404, False), (429, False), (500, False)],
)
async def test_a_model_endpoint_that_refuses_the_credentials_stops_the_evaluation(
    status_code: int, rejected: bool
) -> None:
    from nemo_gym.core.failure_kinds import PROVIDER_CREDENTIALS_REJECTED
    from nemo_gym.rollouts.rollout_collection import _credentials_rejected_stop

    outcome = {"failure_kind": "model_request_error", "status_code": status_code}
    result = await _assert_classified_agent_failure_policy(outcome, False, status_code in (429, 500))
    assert (result.failure.failure_kind == PROVIDER_CREDENTIALS_REJECTED) is rejected
    if rejected:
        # The row the collector reads makes it stop with the recover hint, and no retry is left.
        assert result.failure.terminal is True
        stop = _credentials_rejected_stop([{"failure_kind": result.failure.failure_kind}])
        assert stop is not None and "gym eval resubmit --recover" in str(stop)


async def test_a_spent_key_stated_as_429_by_the_model_client_stays_retryable(monkeypatch) -> None:
    """A provider's 422 spent key reaches the agent as 429, and the selected failure agrees, so it is not terminal."""
    from nemo_gym.agents import AGENT_OUTCOME_METADATA_KEY, AgentOutcome
    from nemo_gym.client import NeMoGymAsyncOpenAI, PermanentEndpointError
    from nemo_gym.core import failure_report_for

    body = b'{"error":{"message":"Budget has been exceeded!","type":"budget_exceeded","code":"422"}}'
    provider = SimpleNamespace(status=422, headers={}, content=SimpleNamespace(read=AsyncMock(return_value=body)))
    monkeypatch.setattr("nemo_gym.client.openai_client.request", AsyncMock(return_value=provider))
    with pytest.raises(PermanentEndpointError) as tripped:
        await NeMoGymAsyncOpenAI(api_key="k", base_url="http://model.test/v1").create_response(input="x")

    environment, client = _environment_server()
    response = _agent_response().model_dump(mode="json")
    response.update(
        status="failed",
        error={"code": "server_error", "message": f"Model HTTP {tripped.value.status}: {body.decode()}"},
        metadata={
            AGENT_OUTCOME_METADATA_KEY: AgentOutcome(
                failure_kind="model_request_error", status_code=tripped.value.status
            ).model_dump_json()
        },
        failure_report=failure_report_for(tripped.value).model_dump(mode="json"),
    )
    client.responses[2] = _Response(response)
    del client.responses[4]

    result = await environment.run_request(_request())

    assert result.result is None and result.failure.stage == "agent"
    assert result.failure.terminal is False


@pytest.mark.parametrize("status", ["completed", "incomplete", None])
async def test_nonfailed_outcomes_still_reach_verification(status: str | None) -> None:
    environment, client = _environment_server()
    response = _agent_response().model_copy(update={"status": status})
    client.responses[2] = _Response(response.model_dump(mode="json"))

    result = await environment.run_request(_request())

    assert result.result.reward == 1.0
    assert result.failure is None
    verify = next(kwargs for _, path, kwargs in client.calls if path == "/verify")
    assert verify["json"]["response"]["status"] == status


@pytest.mark.parametrize("action", ["fail", "retry"])
async def test_incomplete_context_limit_verifies_partial_work(action: str) -> None:
    from nemo_gym.agents import AGENT_OUTCOME_METADATA_KEY, AgentOutcome

    environment, client = _environment_server()
    environment.config.agent_outcome_policy = AgentOutcomePolicyConfig(default_action=action)
    response = (
        _agent_response()
        .model_copy(
            update={
                "status": "incomplete",
                "metadata": {
                    AGENT_OUTCOME_METADATA_KEY: AgentOutcome(failure_kind="model_context_limit").model_dump_json()
                },
            }
        )
        .model_dump(mode="json")
    )
    client.responses[2] = _Response(response)

    result = await environment.run_request(_request())

    assert result.failure is None
    assert result.result.reward == 1.0
    verify = next(kwargs for _, path, kwargs in client.calls if path == "/verify")
    assert verify["json"]["response"] == response


@pytest.mark.parametrize("action", ["fail", "retry"])
async def test_a_stopped_run_is_verified_and_its_result_keeps_the_stop_marker(action: str) -> None:
    from nemo_gym.agents import ROLLOUT_STOP_METADATA_KEY

    environment, client = _environment_server()
    environment.config.agent_outcome_policy = AgentOutcomePolicyConfig(default_action=action)
    stopped = _agent_response().model_dump(mode="json")
    stopped.update(status="incomplete", metadata={ROLLOUT_STOP_METADATA_KEY: '{"reason":"budget"}'})
    client.responses[2] = _Response(stopped)
    verification = orjson.loads(client.responses[4].body)
    verification.update(response=stopped)
    client.responses[4] = _Response(verification)

    result = await environment.run_request(_request())

    # A stop is not a failure: no failure policy applies, and the graded result carries the marker.
    assert result.failure is None
    assert result.result.reward == 1.0
    verify = next(kwargs for _, path, kwargs in client.calls if path == "/verify")
    assert verify["json"]["response"] == stopped
    assert result.result.response.status == "incomplete"
    assert result.result.response.metadata == {ROLLOUT_STOP_METADATA_KEY: '{"reason":"budget"}'}


@pytest.mark.parametrize("raw", ["not valid JSON", '{"failure_kind":"unregistered_error"}'])
async def test_invalid_outcome_is_retained_without_grading_or_retry(raw: str) -> None:
    from nemo_gym.agents import AGENT_OUTCOME_METADATA_KEY

    environment, client = _environment_server()
    response = _agent_response().model_dump(mode="json")
    response.update(status="failed", metadata={AGENT_OUTCOME_METADATA_KEY: raw})
    client.responses[2] = _Response(response)
    del client.responses[4]

    result = await environment.run_request(_request())

    assert result.result is None
    assert result.failure.terminal is True
    assert result.failure.partial_response.model_dump(mode="json") == response
    assert "/verify" not in [path for _, path, _ in client.calls]
    assert [path for _, path, _ in client.calls][-1] == "/close_session"


@pytest.mark.parametrize(
    "authored, prefix",
    [
        ("Authored task", [{"role": "user", "content": "Authored task"}]),
        ("", []),
        ([], []),
        ([{"role": "system", "content": "Policy"}], [{"role": "system", "content": "Policy"}]),
        (
            [
                {"role": "system", "content": "Policy"},
                {"type": "reasoning", "id": "rs_history", "summary": []},
                {"type": "function_call", "call_id": "call_history", "name": "shell", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_history", "output": "Done"},
                {"role": "user", "content": "Authored task"},
            ],
            [
                {"role": "system", "content": "Policy"},
                {"type": "reasoning", "id": "rs_history", "summary": []},
                {"type": "function_call", "call_id": "call_history", "name": "shell", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_history", "output": "Done"},
                {"role": "user", "content": "Authored task"},
            ],
        ),
    ],
    ids=["string", "empty-string", "empty-list", "system-list", "mixed-list"],
)
@pytest.mark.parametrize(
    "seed_fields",
    [{}, {"observation": None}, {"observation": ""}, {"observation": " \nReset prompt\t"}],
    ids=["missing", "null", "empty", "text"],
)
@pytest.mark.parametrize("seed_observation", [None, "append_to_input", "replace_input"])
async def test_seed_observation_reaches_only_the_agent_request(
    authored, prefix: list, seed_fields: dict, seed_observation: str | None
) -> None:
    environment, client = _environment_server()
    if seed_observation is not None:
        environment.config = environment.config.model_validate(
            environment.config.model_dump() | {"seed_observation": seed_observation}
        )
    client.responses[0] = _Response({"resources_session_id": "resources-session", **seed_fields})
    request = _request()
    params = NeMoGymResponseCreateParamsNonStreaming(
        input=authored,
        model="authored-model",
        temperature=0.5,
        max_output_tokens=42,
        tools=[{"type": "function", "name": "shell", "parameters": {"type": "object"}, "strict": False}],
    )
    request.task.task_input.responses_create_params = params
    original = deepcopy(request.model_dump(mode="json", exclude_unset=True))
    expected = params.model_dump(mode="json", exclude_unset=True)
    observation = seed_fields.get("observation")
    if observation:
        # The observation follows the row's input, or stands alone under replace_input.
        kept = [] if seed_observation == "replace_input" else prefix
        expected["input"] = [*kept, {"role": "user", "content": observation}]

    result = await environment.run_request(request)

    assert result.failure is None
    agent_call = next(kwargs for _, path, kwargs in client.calls if path.endswith("/v1/responses"))
    assert agent_call["json"] == expected
    verify_call = next(kwargs for _, path, kwargs in client.calls if path == "/verify")
    assert verify_call["json"] == {
        **request.task.task_input.task_data,
        "responses_create_params": params.model_dump(mode="json", exclude_unset=True),
        "response": _agent_response().model_dump(mode="json"),
        "failure_report": None,
    }
    assert verify_call["cookies"] == {"session": "updated-cookie"}
    assert request.task.task_input.responses_create_params is params
    assert request.model_dump(mode="json", exclude_unset=True) == original


@pytest.mark.parametrize("retain_observation", [True, False], ids=["observation", "checkpoint-without-field"])
async def test_serialized_invoke_boundary_preserves_the_seed_observation(
    monkeypatch: pytest.MonkeyPatch, retain_observation: bool
) -> None:
    from nemo_gym.server_runtime import EnvironmentParticipant, EpisodeRecord

    environment, client = _environment_server()
    participant = EnvironmentParticipant(mode="exported")
    environment._checkpoint = participant
    client.responses[0] = _Response({"resources_session_id": "resources-session", "observation": "Reset prompt"})
    request = _request()
    request.task.task_input.responses_create_params = NeMoGymResponseCreateParamsNonStreaming(input="")
    saved: list[str] = []
    invoke = environment._invoke_agent

    async def export_before_invoke(request: SingleAgentTurnRequest, handles: SessionHandles) -> NeMoGymResponse:
        [record] = participant.export_records(None)
        assert record.boundary["next"] == "invoke_agent"
        assert record.boundary["handles"]["observation"] == "Reset prompt"
        saved.append(record.model_dump_json())
        return await invoke(request, handles)

    monkeypatch.setattr(environment, "_invoke_agent", export_before_invoke)
    assert (await environment.run_request(request)).failure is None

    record = EpisodeRecord.model_validate_json(saved[0])
    if not retain_observation:
        del record.boundary["handles"]["observation"]
    restored, restored_client = _environment_server()
    restored_participant = EnvironmentParticipant(mode="exported")
    restored_participant.restore_records([EpisodeRecord.model_validate_json(record.model_dump_json())])
    restored._checkpoint = restored_participant
    del restored_client.responses[:2]
    replacement = request.model_copy(
        update={"episode_id": request.episode_id.model_copy(update={"attempt": request.episode_id.attempt + 1})}
    )

    result = await restored.run_request(replacement)

    assert result.failure is None
    assert [path for _, path, _ in restored_client.calls] == [
        "/ng-rollout/rollout-a3/v1/responses",
        "/v1/agent_sessions/close",
        "/verify",
        "/close_session",
    ]
    assert restored_client.calls[0][2]["json"] == {
        "input": [{"role": "user", "content": "Reset prompt"}] if retain_observation else ""
    }
    verify = restored_client.calls[2][2]["json"]
    assert verify["responses_create_params"] == {"input": ""}
    assert replacement.task.task_input.responses_create_params.input == ""


@pytest.mark.parametrize(
    "seed_fields",
    [
        {"observation": []},
        {"observation": "Untrusted", "extra": True},
        {"resources_session_id": "different", "observation": "Untrusted"},
    ],
)
async def test_unvalidated_seed_observations_do_not_enter_session_handles(
    monkeypatch: pytest.MonkeyPatch, seed_fields: dict
) -> None:
    environment, client = _environment_server()
    handles = SessionHandles.new()

    async def reply(self: _Client, **kwargs) -> _Response:
        return _Response({"resources_session_id": handles.resources_session_id, **seed_fields})

    monkeypatch.setattr(_Client, "post", reply)
    with pytest.raises(NgFailureEvent) as error:
        await environment._seed_resources(_request(), handles)
    assert error.value.stage == "seed"
    assert handles.observation is None


@pytest.mark.parametrize("action", ["retry", "fail", "count_as_zero"])
async def test_environment_verifier_timeout_applies_to_any_resources_server(action):
    environment, client = _environment_server()
    environment.config = SingleAgentTurnEnvironmentServerConfig.model_validate(
        environment.config.model_dump()
        | {
            "verifier_timeout_seconds": 0.01,
            "verifier_retries": 2,
            "outcome_policy": {"by_stage": {"verification": {"by_failure_kind": {"verifier_timeout": action}}}},
        }
    )
    client.slow_path = "/verify"
    with RequestFailureLog.capture() as log:
        episode = await environment.run_request(_request())
    [origin] = [e for e in log.report.events.values() if e.is_verifier_timeout]
    assert origin.failure_kind == "verifier_timeout" and origin.boundary == "environment"
    assert origin.details.configured_s == 0.01
    assert sum(path == "/verify" for _, path, _ in client.calls) == 1  # seed did not promise replay
    if action == "count_as_zero":
        assert episode.result.reward == 0 and not episode.result.mask_sample
        assert episode.failure_report.failure_id == origin.event_id
    else:
        assert episode.failure.failure_outcome_action == action
        assert episode.failure.terminal is (action == "fail")
        assert episode.failure.partial_response.id == "response"
        assert origin.event_id in episode.failure_report.events


async def test_replayable_verification_retries_the_same_answer_and_keeps_the_first_timeout(monkeypatch):
    from nemo_gym.rollouts import read_rollout_timing, summarize_timeouts
    from nemo_gym.rollouts.rollout_collection import _episode_record

    environment, client = _environment_server()
    environment.config.verifier_retries = 1
    environment.config.verifier_timeout_seconds = 0.01
    client.responses[0].headers["x-ng-checkpoint-verify"] = "replay"
    original_post = type(client).post
    bodies = []

    async def post(self, server_name, url_path, **kwargs):
        if url_path == "/verify":
            bodies.append(kwargs["json"])
            if len(bodies) == 1:
                await asyncio.sleep(10)
        return await original_post(self, server_name, url_path, **kwargs)

    monkeypatch.setattr(type(client), "post", post)
    with RequestFailureLog.capture() as log:
        episode = await environment.run_request(_request())
    assert len(bodies) == 2 and bodies[0]["response"] == bodies[1]["response"]
    assert episode.result.reward == 1 and episode.failure is None
    [origin] = [e for e in log.report.events.values() if e.is_verifier_timeout]
    assert origin.failure_kind == "verifier_timeout"
    assert episode.failure_report.failure_id is None
    row = _episode_record(episode.model_dump(mode="json"))
    assert origin.event_id in row["_ng_failure_events"]
    summary = summarize_timeouts([read_rollout_timing(row)])
    assert (summary.observed_events, summary.timed_out) == (1, 0)


@pytest.mark.parametrize(
    "step,action,delegated",
    [("wait", "retry", 3), ("replay", "retry", 0), ("wait", "fail", 0), ("wait", "count_as_zero", 0)],
)
async def test_verifier_timeout_retries_are_spent_at_one_boundary(step, action, delegated):
    from nemo_gym.core import StageOutcomePolicyConfig
    from nemo_gym.server_runtime import VERIFIER_TIMEOUT_RETRIES_HEADER

    environment, client = _environment_server()
    client.responses[0].headers["x-ng-checkpoint-verify"] = step
    environment.config.verifier_retries = 3
    environment.config.outcome_policy = StageOutcomePolicyConfig(
        by_stage={"verification": {"by_failure_kind": {"verifier_timeout": action}}}
    )
    await environment.run_request(_request())
    [verify] = [kwargs for _, path, kwargs in client.calls if path == "/verify"]
    assert verify["headers"][VERIFIER_TIMEOUT_RETRIES_HEADER] == str(delegated)


async def test_a_transport_timeout_before_the_verification_deadline_keeps_its_own_cause():
    environment, client = _environment_server()
    environment.config.verifier_timeout_seconds = 10
    client.fail_path = "/verify"
    episode = await environment.run_request(_request())
    assert episode.failure.stage == "verification"
    assert all(e.failure_kind != "verifier_timeout" for e in episode.failure_report.events.values())


async def test_counted_resources_timeout_reaches_collection_as_a_grade():
    from nemo_gym.core import VERIFIER_TIMEOUT, FailureReportRow, StageOutcomePolicyConfig, failure_report_for
    from nemo_gym.rollouts.rollout_collection import _episode_record

    environment, client = _environment_server()
    environment.config.outcome_policy = StageOutcomePolicyConfig(
        by_stage={"verification": {"by_failure_kind": {VERIFIER_TIMEOUT: "count_as_zero"}}}
    )
    timeout = NgFailureEvent(
        boundary="resources_server",
        stage="verification",
        operation="verify",
        failure_kind=VERIFIER_TIMEOUT,
        failure_reason="tests exceeded the limit",
    )
    report = failure_report_for(timeout)
    client.responses[4] = _Response(
        json.loads(client.responses[4].body)
        | {
            "reward": 0,
            "mask_sample": True,
            "evaluation_completed": False,
            "failure_kind": VERIFIER_TIMEOUT,
            "failure_outcome_action": "retry",
            "failure_outcome_attribution": "model",
            "_ng_failure_class": VERIFIER_TIMEOUT,
            "_ng_failure_stage": "verification",
            "_ng_failure_terminal": False,
            **FailureReportRow.fields(report),
            "failure_report": report.model_dump(mode="json"),
        }
    )
    episode = await environment.run_request(_request())
    row = _episode_record(episode.model_dump(mode="json"))
    assert row["reward"] == 0 and not row["mask_sample"] and row["evaluation_completed"]
    assert (row["failure_outcome_action"], row["failure_outcome_attribution"]) == ("count_as_zero", "evaluation")
    assert row["_ng_failure_id"] == timeout.event_id
    assert "_ng_failure_class" not in row


@pytest.mark.parametrize("final_action", ["success", "count_as_zero", "fail", "retry", "dependency_error"])
async def test_replayed_verify_keeps_invocation_evidence_and_respects_settled_outcomes(final_action):
    from nemo_gym.core import VERIFIER_TIMEOUT, failure_report_for
    from nemo_gym.rollouts.rollout_collection import _episode_record

    environment, client = _environment_server()
    client.responses[0].headers["x-ng-checkpoint-verify"] = "replay"
    base = json.loads(client.responses[4].body)

    def verify_reply(invocation_id, action):
        invocation = {
            "invocation_id": invocation_id,
            "status": "incomplete",
            "failure_kind": VERIFIER_TIMEOUT,
            "sandbox_observations": [{"role": "verifier", "sandbox_id": invocation_id, "outcome": "timeout"}],
        }
        if action == "success":
            return {**base, "ng_verifier_invocations": [{"invocation_id": invocation_id, "status": "completed"}]}
        timeout = NgFailureEvent(
            boundary="resources_server",
            stage="verification",
            operation="verify",
            operation_id=invocation_id,
            failure_kind=VERIFIER_TIMEOUT,
            failure_reason="limit expired",
        )
        return {
            **base,
            "reward": 0.0,
            "mask_sample": action != "count_as_zero",
            "evaluation_completed": action == "count_as_zero",
            "failure_kind": VERIFIER_TIMEOUT,
            "failure_outcome_action": action,
            "failure_outcome_attribution": "model",
            "failure_report": failure_report_for(timeout).model_dump(mode="json"),
            "ng_verifier_invocations": [invocation],
        }

    first = verify_reply("verify-first", "retry")
    client.responses[4] = _Response(first)
    if final_action == "dependency_error":
        client.responses.insert(5, RuntimeError("verifier unavailable"))
    else:
        last = verify_reply("verify-second", final_action)
        if final_action == "retry":
            # A verifier may repeat earlier evidence in its response.
            last["ng_verifier_invocations"] += first["ng_verifier_invocations"]
        client.responses.insert(5, _Response(last))

    episode = await environment.run_request(_request())
    row = _episode_record(episode.model_dump(mode="json"))
    invocations = row["ng_verifier_invocations"]
    ids = [invocation["invocation_id"] for invocation in invocations]
    assert ids == (["verify-first"] if final_action == "dependency_error" else ["verify-first", "verify-second"])
    assert invocations[0]["sandbox_observations"][0]["sandbox_id"] == "verify-first"
    if final_action == "success":
        assert row["reward"] == 1.0 and episode.failure is None
    elif final_action == "count_as_zero":
        assert row["reward"] == 0.0 and not row["mask_sample"] and row["evaluation_completed"]
        assert row["failure_outcome_attribution"] == "model" and episode.failure is None
    elif final_action == "fail":
        assert episode.failure.terminal and row["failure_outcome_action"] == "fail"
        assert row["failure_outcome_attribution"] == "model"
    elif final_action == "retry":
        assert not episode.failure.terminal and row["failure_outcome_action"] == "retry"
    else:
        assert episode.failure.stage == "verification"


@pytest.mark.parametrize("action", ["count_as_zero", "fail"])
async def test_settled_verifier_decision_skips_replay_even_when_retries_remain(action):
    from nemo_gym.core import VERIFIER_TIMEOUT, failure_report_for

    environment, client = _environment_server()
    client.responses[0].headers["x-ng-checkpoint-verify"] = "replay"
    cause = NgFailureEvent(
        boundary="resources_server",
        operation="verify",
        stage="verification",
        failure_kind=VERIFIER_TIMEOUT,
        failure_reason="limit expired",
    )
    client.responses[4] = _Response(
        json.loads(client.responses[4].body)
        | {
            "reward": 0,
            "failure_kind": VERIFIER_TIMEOUT,
            "failure_outcome_action": action,
            "failure_outcome_attribution": "model",
            "mask_sample": action == "fail",
            "evaluation_completed": action == "count_as_zero",
            "failure_report": failure_report_for(cause).model_dump(mode="json"),
        }
    )
    episode = await environment.run_request(_request())
    assert sum(path == "/verify" for _, path, _ in client.calls) == 1
    outcome = episode.result if action == "count_as_zero" else episode.failure
    assert outcome.failure_outcome_action == action and outcome.failure_outcome_attribution == "model"


async def test_exhausted_verification_reaches_the_rollout_budget_and_health(tmp_path):
    from nemo_gym.core import VerifierTimeoutDetails, failure_report_for
    from nemo_gym.rollouts import RolloutStore, RunManifest, run_health_checks

    environment, client = _environment_server()
    kind = "verifier_timeout"
    event = NgFailureEvent(
        boundary="resources_server",
        stage="verification",
        operation="verify",
        failure_kind=kind,
        failure_reason="deadline",
        details=VerifierTimeoutDetails(limit="verifier_timeout_s", enforcer="deepswe"),
    )
    report = failure_report_for(event)
    client.responses[4] = _Response(
        {
            "responses_create_params": {"input": "task"},
            "response": _agent_response().model_dump(mode="json"),
            "reward": 0.0,
            "mask_sample": True,
            "evaluation_completed": False,
            "failure_kind": kind,
            "failure_report": report.model_dump(mode="json"),
        }
    )
    episode = await environment.run_request(_request())
    assert episode.failure.stage == "verification" and episode.failure.terminal is False
    legacy = SingleAgentTurnLegacyEnvironmentServer(config=environment.config, server_client=client)._legacy_result(
        episode
    )
    assert legacy["_ng_failure_class"] == episode.failure.failure_kind == kind
    assert event.event_id in legacy["_ng_failure_events"]
    identity = {"_ng_task_index": 0, "_ng_rollout_index": 0}
    source = tmp_path / "source.jsonl"
    source.write_text("{}\n")
    output = tmp_path / "rollouts.jsonl"
    manifest = RunManifest.create(source, [identity], {}, {}).model_copy(update={"max_rollout_attempts": 2})
    with RolloutStore.start_or_resume(output, lambda: ([identity], manifest), resume=False) as store:
        for attempt in range(2):
            [row] = store.pending(2)
            store.record_dispatch(row)
            store.record_outcome(row | legacy)
            health = run_health_checks(output, workers=1)
            assert health.summary["run"]["stats"]["timeouts"]["timed_out"] == 1
            if attempt == 0:
                assert health.rollouts == []
            else:
                assert store.pending(2) == []
                [digest] = health.rollouts
                assert digest.verdict == "unhealthy"
                assert [f.check for f in digest.findings] == ["rollout_verifier_timeout_exhausted"]
                assert digest.unobserved == []
                run = health.summary["run"]
                assert run["verdicts"]["unhealthy"] == 1
                assert run["artifacts"]["scored"] == run["artifacts"]["records"] == 0
                assert run["stats"]["responses"]["rollouts"] == 0
                assert run["artifacts"]["coverage"]["record_unreadable"]["evaluated"] == 0
                ignored = run_health_checks(output, workers=1, ignored_checks=["rollout_verifier_timeout_exhausted"])
                assert ignored.rollouts == []


@pytest.mark.parametrize("outcome", ["completed", "judge_failure", "exception", "timeout", "verifier_timeout"])
async def test_verifier_evidence_reaches_collector_through_result_or_failure(outcome, tmp_path):
    from fastapi.testclient import TestClient

    from nemo_gym.core import VERIFIER_TIMEOUT, VerifierTimeoutDetails
    from nemo_gym.rollouts.rollout_collection import _episode_record
    from nemo_gym.rollouts.trajectory_builder import _attach_trajectory_record
    from nemo_gym.server_runtime import BaseResourcesServerConfig, BaseVerifyResponse, SimpleResourcesServer
    from nemo_gym.verification import JudgeError

    class Resources(SimpleResourcesServer):
        async def verify(self, body: BaseVerifyRequest) -> BaseVerifyResponse:
            if outcome == "judge_failure":
                raise JudgeError("judge unavailable")
            if outcome == "exception":
                raise RuntimeError("scoring broke")
            if outcome == "timeout":
                raise TimeoutError("grading deadline")
            if outcome == "verifier_timeout":
                raise NgFailureEvent(
                    boundary="resources_server",
                    stage="verification",
                    operation="verify",
                    failure_kind=VERIFIER_TIMEOUT,
                    failure_reason="verification exceeded its limit",
                    details=VerifierTimeoutDetails(limit="grading_timeout", enforcer="resources", configured_s=3),
                )
            return BaseVerifyResponse(**body.model_dump(), reward=0.0)

    environment, client = _environment_server()
    resources_client = MagicMock(spec=ServerClient)
    resources_client.global_config_dict = {
        "observability_enabled": True,
        "model_call_capture_dir": str(tmp_path),
    }
    resources = Resources(
        config=BaseResourcesServerConfig(name="resources", host="resources", port=8000, entrypoint="app.py"),
        server_client=resources_client,
    )
    http_response = TestClient(resources.setup_webserver()).post(
        "/ng-rollout/rollout-a2/verify",
        json={"responses_create_params": {"input": "task"}, "response": _agent_response().model_dump(mode="json")},
    )

    class VerifyResponse(_Response):
        ok = http_response.is_success
        status = http_response.status_code
        content = SimpleNamespace(read=AsyncMock(return_value=http_response.content))

        def raise_for_status(self):
            if not self.ok:
                raise ClientResponseError(
                    request_info=SimpleNamespace(
                        url="http://resources/verify", real_url="http://resources/verify", method="POST", headers={}
                    ),
                    headers=http_response.headers,
                    history=(),
                    status=self.status,
                    message="verification failed",
                )

    client.responses[4] = VerifyResponse(http_response.json())
    episode = await environment.run_request(_request())
    assert (episode.failure is not None) == (outcome in {"exception", "timeout", "verifier_timeout"})
    if episode.result is not None:
        assert episode.result.reward == 0.0
        assert episode.result.mask_sample == (outcome == "judge_failure")
    else:
        assert episode.failure.stage == "verification"
        assert episode.failure.terminal is False  # HTTP 500 remains retryable.

    record = _episode_record(episode.model_dump(mode="json"))
    if outcome == "verifier_timeout":
        assert record["failure_outcome_action"] == "retry"
        [origin] = [e for e in record["_ng_failure_events"].values() if e.get("operation") == "verify"]
        assert origin["details"] == {"limit": "grading_timeout", "enforcer": "resources", "configured_s": 3.0}
    legacy_record = SingleAgentTurnLegacyEnvironmentServer(
        config=environment.config, server_client=client
    )._legacy_result(episode)
    assert legacy_record["ng_verifier_invocations"] == record["ng_verifier_invocations"]
    _attach_trajectory_record({"_ng_task_index": 0, "_ng_rollout_index": 0}, record)
    (invocation,) = record["ng_trajectory"]["verifier_invocations"]
    expected_status = {
        "completed": "completed",
        "judge_failure": "failed",
        "exception": "failed",
        "timeout": "incomplete",
        "verifier_timeout": "incomplete",
    }
    assert invocation["status"] == expected_status[outcome]
    expected_kind = {
        "completed": None,
        "judge_failure": "judge_failed",
        "exception": "verifier_error",
        "timeout": "transport_timeout",
        "verifier_timeout": VERIFIER_TIMEOUT,
    }
    assert invocation["failure_kind"] == expected_kind[outcome]
    assert invocation["model_calls"] == []
    assert "ng_verifier_invocations" not in record  # Only the canonical trajectory is persisted.
    assert list(tmp_path.iterdir()) == []  # Resources never writes verifier sidecars.


# -- continuing a checkpoint after a restore -------------------------------------------------------------------


def _sandbox_access(sandbox_id: str) -> dict:
    return {
        "connection": {
            "kind": "direct",
            "provider_config_ref": "opensandbox",
            "descriptor": {"sandbox_id": sandbox_id},
        },
        "workdir": "/testbed",
    }


def _restore_into(
    environment: SingleAgentTurnEnvironmentServer, boundary: dict, *, elapsed_s: float = 0.0
) -> SingleAgentTurnRequest:
    """Restore ``environment`` as a fresh process would, from a checkpoint of attempt 1 at ``boundary``."""
    from nemo_gym.server_runtime import EnvironmentParticipant, EpisodeRecord, task_digest

    request = _request()
    participant = EnvironmentParticipant(mode="exported")
    environment._checkpoint = participant
    participant.restore_records(
        [
            EpisodeRecord(
                episode_id=request.episode_id.model_copy(update={"attempt": 1}),
                task_digest=task_digest(request.task.model_dump(mode="json")),
                boundary=boundary,
                elapsed_s=elapsed_s,
            )
        ]
    )
    return request


def _restored_handles(**extra: Any) -> dict:
    return {
        "resources_session_id": "resources-session",
        "resources_cookies": {"session": "old-cookie"},
        "agent_session_id": "agent-session",
        "agent_cookies": {"session": "old-agent-cookie"},
        **extra,
    }


@pytest.mark.parametrize("server_type", [SingleAgentTurnEnvironmentServer, SingleAgentTurnLegacyEnvironmentServer])
async def test_a_restore_at_invoke_agent_re_seeds_both_sessions_onto_the_forked_sandbox(server_type: type) -> None:
    environment, client = _environment_server(resources_tool_transports=["direct_http"])
    environment = server_type(config=environment.config, server_client=client)
    request = _restore_into(environment, {"next": "invoke_agent", "handles": _restored_handles(borrowed_sandbox=True)})
    # The resources server answers the re-seed with the sandbox its restore forked.
    client.responses[0] = _Response(
        {"resources_session_id": "resources-session", "sandbox_access": _sandbox_access("forked")}
    )

    episode = await environment.run_request(request)

    assert episode.result is not None and episode.result.reward == 1.0
    assert [path for _, path, _ in client.calls] == [
        "/seed_session",
        "/v1/agent_sessions",
        "/ng-rollout/rollout-a2/v1/responses",
        "/v1/agent_sessions/close",
        "/verify",
        "/close_session",
    ]
    reseed = ResourcesSeedSessionRequest.model_validate(client.calls[0][2]["json"])
    rebind = AgentSeedSessionRequest.model_validate(client.calls[1][2]["json"])
    # Same sessions, under the replacement attempt, with the forked sandbox and this attempt's grants.
    assert reseed.resources_session_id == "resources-session" and reseed.episode_id.attempt == 2
    assert rebind.agent_session_id == "agent-session" and rebind.episode_id.attempt == 2
    assert rebind.sandbox_access.connection.descriptor == {"sandbox_id": "forked"}
    [grant] = rebind.tool_accesses
    assert grant.cookies == {"session": "cookie-value"}
    # The re-seed set the resources cookie again, and the activation used the agent cookie it returned.
    assert client.calls[2][2]["cookies"] == {"session": "cookie-value"}


async def test_a_restore_at_close_agent_re_seeds_then_closes_from_the_forked_sandbox() -> None:
    environment, client = _environment_server()
    response = _agent_response().model_dump(mode="json")
    request = _restore_into(
        environment,
        {"next": "close_agent", "handles": _restored_handles(borrowed_sandbox=True), "response": response},
    )
    client.responses[0] = _Response(
        {"resources_session_id": "resources-session", "sandbox_access": _sandbox_access("forked")}
    )
    del client.responses[2]  # The agent already replied before the checkpoint.

    episode = await environment.run_request(request)

    assert episode.result is not None and episode.result.reward == 1.0
    assert [path for _, path, _ in client.calls] == [
        "/seed_session",
        "/v1/agent_sessions",
        "/v1/agent_sessions/close",
        "/verify",
        "/close_session",
    ]
    assert AgentSeedSessionRequest.model_validate(client.calls[1][2]["json"]).sandbox_access is not None


@pytest.mark.parametrize("handles", [_restored_handles(), _restored_handles(borrowed_sandbox=False)])
async def test_a_restore_without_a_borrowed_sandbox_seeds_nothing_again(handles: dict) -> None:
    # The first is a bookmark written before borrowed_sandbox existed; it still loads.
    environment, client = _environment_server()
    request = _restore_into(environment, {"next": "invoke_agent", "handles": handles})
    del client.responses[:2]

    episode = await environment.run_request(request)

    assert episode.result is not None
    assert [path for _, path, _ in client.calls] == [
        "/ng-rollout/rollout-a2/v1/responses",
        "/v1/agent_sessions/close",
        "/verify",
        "/close_session",
    ]


async def test_a_restored_episode_that_skips_verification_still_re_seeds_and_closes_both_sessions() -> None:
    environment, client = _environment_server()
    environment = SingleAgentTurnEnvironmentServer(
        config=environment.config.model_copy(update={"skip_verification": True, "skip_verification_reward": 0.5}),
        server_client=client,
    )
    request = _restore_into(environment, {"next": "invoke_agent", "handles": _restored_handles(borrowed_sandbox=True)})
    client.responses[0] = _Response(
        {"resources_session_id": "resources-session", "sandbox_access": _sandbox_access("forked")}
    )
    del client.responses[4]  # No verification.

    episode = await environment.run_request(request)

    assert episode.result.reward == 0.5 and episode.result.verification_skipped
    assert [path for _, path, _ in client.calls] == [
        "/seed_session",
        "/v1/agent_sessions",
        "/ng-rollout/rollout-a2/v1/responses",
        "/v1/agent_sessions/close",
        "/close_session",
    ]


async def test_a_re_seed_the_agent_cannot_capture_turns_the_episode_into_a_restart() -> None:
    environment, client = _environment_server()
    request = _restore_into(environment, {"next": "invoke_agent", "handles": _restored_handles(borrowed_sandbox=True)})
    client.responses[0] = _Response(
        {"resources_session_id": "resources-session", "sandbox_access": _sandbox_access("forked")}
    )
    client.responses[1] = _Response({"agent_session_id": "agent-session"}, {"x-ng-checkpoint-restart": "1"})
    restarts: list[object] = []

    async def record_restart(request: object) -> None:
        restarts.append(request)

    object.__setattr__(environment, "checkpoint_restart", record_restart)
    episode = await environment.run_request(request)

    assert episode.result is not None
    assert len(restarts) == 1


async def test_a_replacement_attempt_has_only_what_is_left_of_the_episode_budget() -> None:
    environment, client = _environment_server()
    environment = SingleAgentTurnEnvironmentServer(
        config=environment.config.model_copy(update={"default_episode_timeout_seconds": 30}), server_client=client
    )
    client.slow_path = "/ng-rollout/rollout-a2/v1/responses"
    request = _restore_into(environment, {"next": "invoke_agent", "handles": _restored_handles()}, elapsed_s=29.9)
    del client.responses[:2]

    episode = await environment.run_request(request)

    # The earlier attempt spent all but 0.1 s of the budget; the slow activation runs past it.
    assert episode.failure is not None and episode.failure.failure_reason == "Episode timed out"


class _AgentHoldClient(_Client):
    """Holds the agent call until ``released`` is set, then answers it as scripted."""

    released: asyncio.Event = Field(default_factory=asyncio.Event)
    holding: bool = False

    async def post(self, server_name: str, url_path: str, **kwargs) -> _Response:
        if url_path.endswith("/v1/responses"):
            self.holding = True
            await self.released.wait()
        return await super().post(server_name, url_path, **kwargs)


async def _until(condition: Any) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


async def test_a_checkpoint_while_the_agent_runs_records_the_budget_it_spent_without_parked_time() -> None:
    from nemo_gym.server_runtime import CheckpointRequest, EnvironmentParticipant, ParticipantControlPlane

    environment, client = _environment_server(client_type=_AgentHoldClient)
    environment = SingleAgentTurnEnvironmentServer(
        config=environment.config.model_copy(update={"default_episode_timeout_seconds": 60}), server_client=client
    )
    participant = EnvironmentParticipant(mode="exported")
    environment._checkpoint = participant
    controller = ParticipantControlPlane(participant, instance_name="environment", lease_grace_seconds=60)
    running = asyncio.create_task(environment.run_request(_request()))
    await _until(lambda: client.holding)
    # The agent works for a while after its boundary was recorded.
    await asyncio.sleep(0.3)
    first = CheckpointRequest(checkpoint_id="c1", deadline_ts=time.time() + 30)
    await controller.prepare(first)
    [at_first] = participant.export_records(None)
    await asyncio.sleep(1.0)
    [while_parked] = participant.export_records(None)
    await controller.resume(first)
    second = CheckpointRequest(checkpoint_id="c2", deadline_ts=time.time() + 30)
    await controller.prepare(second)
    [at_second] = participant.export_records(None)
    await controller.resume(second)
    client.released.set()
    episode = await running

    assert at_first.boundary["next"] == "invoke_agent" and "elapsed_s" not in at_first.boundary["handles"]
    assert 0.3 <= at_first.elapsed_s < 1.0
    assert while_parked.elapsed_s == at_first.elapsed_s
    # The second checkpoint counts the agent's time since, but not the second the first one held it.
    assert at_first.elapsed_s <= at_second.elapsed_s < at_first.elapsed_s + 1.0
    assert episode.result.reward == 1.0


@pytest.mark.parametrize("server_type", [SingleAgentTurnEnvironmentServer, SingleAgentTurnLegacyEnvironmentServer])
@pytest.mark.parametrize("lends_sandbox", [True, False], ids=["lent", "not_lent"])
async def test_the_seed_records_whether_the_agent_borrows_a_sandbox_and_only_then_does_a_restore_re_seed(
    server_type: type, lends_sandbox: bool
) -> None:
    from nemo_gym.server_runtime import CheckpointRequest, EnvironmentParticipant, ParticipantControlPlane

    environment, client = _environment_server(client_type=_AgentHoldClient)
    environment = server_type(config=environment.config, server_client=client)
    participant = EnvironmentParticipant(mode="exported")
    environment._checkpoint = participant
    controller = ParticipantControlPlane(participant, instance_name="environment", lease_grace_seconds=60)
    if lends_sandbox:
        client.responses[0] = _Response(
            {"resources_session_id": "resources-session", "sandbox_access": _sandbox_access("lent")}
        )
    running = asyncio.create_task(environment.run_request(_request()))
    await _until(lambda: client.holding)
    checkpoint = CheckpointRequest(checkpoint_id="c1", deadline_ts=time.time() + 30)
    await controller.prepare(checkpoint)
    [record] = participant.export_records(None)
    await controller.resume(checkpoint)
    client.released.set()
    await running

    # The restore, in a fresh process, continues that record.
    restored, restored_client = _environment_server()
    restored = server_type(config=restored.config, server_client=restored_client)
    request = _restore_into(restored, record.boundary)
    if lends_sandbox:
        restored_client.responses[0] = _Response(
            {"resources_session_id": "resources-session", "sandbox_access": _sandbox_access("forked")}
        )
    else:
        del restored_client.responses[:2]
    episode = await restored.run_request(request)

    assert record.boundary["next"] == "invoke_agent"
    assert record.boundary["handles"]["borrowed_sandbox"] is lends_sandbox
    assert episode.result is not None and episode.result.reward == 1.0
    paths = [path for _, path, _ in restored_client.calls]
    reseeded = ["/seed_session", "/v1/agent_sessions"] if lends_sandbox else []
    assert paths == [
        *reseeded,
        "/ng-rollout/rollout-a2/v1/responses",
        "/v1/agent_sessions/close",
        "/verify",
        "/close_session",
    ]
    if lends_sandbox:
        rebind = AgentSeedSessionRequest.model_validate(restored_client.calls[1][2]["json"])
        assert rebind.sandbox_access.connection.descriptor == {"sandbox_id": "forked"}


async def test_a_checkpoint_does_not_wait_for_a_replacement_s_re_seed() -> None:
    from nemo_gym.server_runtime import CheckpointRequest, ParticipantControlPlane

    environment, client = _environment_server(client_type=_HoldingClient)
    request = _restore_into(environment, {"next": "invoke_agent", "handles": _restored_handles(borrowed_sandbox=True)})
    participant = environment._checkpoint
    controller = ParticipantControlPlane(participant, instance_name="environment", lease_grace_seconds=60)
    client.responses[0] = _Response(
        {"resources_session_id": "resources-session", "sandbox_access": _sandbox_access("forked")}
    )
    running = asyncio.create_task(environment.run_request(request))
    await _until(lambda: client.started == ["/seed_session"])
    # The re-seed is held in flight; a crash during it would re-seed again, so the checkpoint does not wait for it.
    checkpoint = CheckpointRequest(checkpoint_id="c1", deadline_ts=time.time() + 2)
    prepared = await controller.prepare(checkpoint)
    [record] = participant.export_records(None)
    await controller.resume(checkpoint)
    client.released.set()
    episode = await running

    assert prepared["phase"] == "prepared", prepared
    assert record.boundary["next"] == "invoke_agent"
    assert episode.result is not None and episode.result.reward == 1.0
    assert [path for _, path, _ in client.calls][:2] == ["/seed_session", "/v1/agent_sessions"]
