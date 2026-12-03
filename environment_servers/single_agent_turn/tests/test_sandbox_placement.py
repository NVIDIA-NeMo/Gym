# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent placement under the attempt sandbox configuration and verifier placement under verifier_mode."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest

from environment_servers.single_agent_turn.tests.test_app import _SEARCH, _search_environment_server
from environment_servers.single_agent_turn.tests.test_attempt_sandbox import MODEL_HOST, _lending_server
from environment_servers.single_agent_turn.tests.test_attempt_sandbox import _Provider as _ModelOnlyProvider
from nemo_gym.agents import AGENT_OWNED_SANDBOX_ID_HEADER, AgentSeedSessionRequest
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.core.failure_kinds import PROVIDER_SETUP_FAILED
from nemo_gym.sandbox import SandboxAccess, SandboxCapabilities, SandboxCreateError, SandboxHandle, SandboxSpec
from nemo_gym.server_runtime import NG_SANDBOX_ACCESS_KEY, PREPARE_SANDBOX_PATH, ResourcesPrepareSandboxRequest
from tests.helpers.single_agent_turn import _agent_response, _environment_server, _request, _Response, _sandbox_access


AGENT_PATH = "/ng-rollout/rollout-a2/v1/responses"
FUNCTION_TOOL = {"type": "function", "name": "run_python", "parameters": {}, "strict": True}
CODE_INTERPRETER = {"type": "code_interpreter", "container": {"type": "auto"}}


class _Provider(_ModelOnlyProvider):
    """The attempt sandbox provider, which can also cut all egress of a separate verifier's group."""

    capabilities = SandboxCapabilities(network_rules=frozenset({"inherit", "model_only", "no_network"}))


def _recording(client: Any, provider: _Provider) -> list[tuple[str, list[str]]]:
    """Record, at each call the server makes, the sandboxes then running."""
    seen: list[tuple[str, list[str]]] = []
    post = type(client).post

    async def recording_post(self: Any, server_name: str, url_path: str, **kwargs: Any) -> Any:
        seen.append((url_path, provider.running()))
        return await post(self, server_name, url_path, **kwargs)

    object.__setattr__(client, "post", recording_post.__get__(client))
    return seen


def _seed_reply(**fields: Any) -> _Response:
    return _Response({"resources_session_id": "resources-session"} | fields)


def _verify_body(client: Any) -> dict[str, Any]:
    return next(kwargs["json"] for _, path, kwargs in client.calls if path == "/verify")


def _agent_seed(client: Any) -> AgentSeedSessionRequest:
    return AgentSeedSessionRequest.model_validate(client.calls[1][2]["json"])


def _paths(client: Any) -> list[str]:
    return [path for _, path, _ in client.calls]


def _with_tools(request: Any) -> Any:
    request.task.task_input.responses_create_params = NeMoGymResponseCreateParamsNonStreaming.model_validate(
        {"input": "task", "tools": [FUNCTION_TOOL]}
    )
    return request


def _bind_agent(client: Any, agent_type: str = "simple_agent", **settings: Any) -> None:
    agents = client.global_config_dict.agent.responses_api_agents
    config = agents.pop("simple_agent")
    config.update(settings)
    agents[agent_type] = config


def _assert_refused_before_agent(result: Any, client: Any) -> None:
    assert result.result is None
    assert (result.failure.stage, result.failure.terminal) == ("seed", True)
    assert "sandbox" in result.failure.failure_reason.lower()
    assert "/v1/agent_sessions" not in _paths(client)
    assert AGENT_PATH not in _paths(client)
    assert "/verify" not in _paths(client)


@pytest.mark.parametrize("tools", [False, True], ids=["no tools", "with tools"])
async def test_a_separate_verifier_gets_a_fresh_group_after_the_agent_group_stops(tools: bool) -> None:
    provider = _Provider()
    server, client = _lending_server(provider)
    client.responses[0] = _seed_reply(verifier_mode="separate")
    seen = _recording(client, provider)

    result = await server.run_request(_with_tools(_request()) if tools else _request())

    assert result.failure is None, result.failure
    assert _agent_seed(client).sandbox_access.connection.descriptor["sandbox_id"] == "sb-1"
    assert dict(seen)[AGENT_PATH] == ["sb-1"]
    # The agent's group is gone by /verify, which borrows a second group of its own with no egress.
    assert dict(seen)["/verify"] == ["sb-2"]
    lent = SandboxAccess.model_validate(_verify_body(client)[NG_SANDBOX_ACCESS_KEY])
    assert (lent.connection.descriptor["sandbox_id"], lent.workdir) == ("sb-2", "/workspace")
    assert provider.rules == [("model_only", [MODEL_HOST]), ("no_network", [])]
    assert provider.running() == []


@pytest.mark.parametrize("tools", [False, True], ids=["no tools", "with tools"])
async def test_a_separate_verifiers_group_stops_when_verify_fails(tools: bool) -> None:
    provider = _Provider()
    server, client = _lending_server(provider)
    client.responses[0] = _seed_reply(verifier_mode="separate")
    client.responses[4] = ConnectionResetError("resources went away during /verify")
    seen = _recording(client, provider)

    result = await server.run_request(_with_tools(_request()) if tools else _request())

    assert result.result is None
    assert result.failure.stage == "verification"
    assert dict(seen)["/verify"] == ["sb-2"]
    assert list(provider.boxes) == ["sb-1", "sb-2"]
    assert provider.running() == []


async def test_a_separate_verifiers_group_stops_when_the_episode_is_cancelled_during_verify() -> None:
    provider = _Provider()
    server, client = _lending_server(provider)
    client.responses[0] = _seed_reply(verifier_mode="separate")
    client.slow_path = "/verify"

    async with asyncio.TaskGroup() as tasks:
        episode = tasks.create_task(server.run_request(_request()))
        async with asyncio.timeout(5):
            while "/verify" not in _paths(client):
                await asyncio.sleep(0.01)
        assert provider.running() == ["sb-2"]
        episode.cancel()
    assert episode.cancelled()

    assert provider.running() == []


@pytest.mark.parametrize("tools", [False, True], ids=["no tools", "with tools"])
async def test_a_shared_verifier_borrows_the_group_the_agent_borrowed(tools: bool) -> None:
    provider = _Provider()
    server, client = _lending_server(provider)
    client.responses[0] = _seed_reply(verifier_mode="shared")

    result = await server.run_request(_with_tools(_request()) if tools else _request())

    assert result.failure is None, result.failure
    seed = _agent_seed(client)
    lent = SandboxAccess.model_validate(_verify_body(client)[NG_SANDBOX_ACCESS_KEY])
    assert lent.connection.descriptor == seed.sandbox_access.connection.descriptor
    assert list(provider.boxes) == ["sb-1"]
    assert provider.running() == []


@pytest.mark.parametrize("tools", [False, True], ids=["no tools", "with tools"])
async def test_a_verifier_in_resources_is_lent_nothing_after_the_agent_group_stops(
    tools: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _Provider()
    server, client = _lending_server(provider)
    # Placement is fixed by configuration even for a no-tool Simple Agent. It needs no capability lookup.
    _bind_agent(client)
    monkeypatch.setattr(type(client), "get", AsyncMock(side_effect=AssertionError("unexpected placement lookup")))
    seen = _recording(client, provider)

    result = await server.run_request(_with_tools(_request()) if tools else _request())

    assert result.failure is None, result.failure
    assert _agent_seed(client).sandbox_access.connection.descriptor["sandbox_id"] == "sb-1"
    assert dict(seen)[AGENT_PATH] == ["sb-1"]
    # Undeclared means none: /verify runs in the Resources Server, after the agent's group has stopped.
    assert dict(seen)["/verify"] == []
    assert NG_SANDBOX_ACCESS_KEY not in _verify_body(client)


@pytest.mark.parametrize(
    "seed_fields, reason",
    [
        ({"verifier_mode": "shared"}, "declares verifier_mode 'shared' at seed, but environment sets no"),
        ({"verifier_mode": "separate"}, "declares verifier_mode 'separate' at seed, but environment sets no"),
        ({"sandbox_group": {"image": "verifier:1"}}, "declares a sandbox group at seed, but environment sets no"),
    ],
)
async def test_a_declaration_that_needs_a_group_without_a_sandbox_provider_fails_the_attempt_for_good(
    seed_fields: dict[str, Any], reason: str
) -> None:
    server, client = _environment_server()
    client.responses[0] = _seed_reply(**seed_fields)

    result = await server.run_request(_request())

    assert result.result is None
    assert (result.failure.stage, result.failure.terminal) == ("seed", True)
    assert reason in result.failure.failure_reason
    assert _paths(client) == ["/seed_session", "/close_session"]


async def test_a_pure_model_task_can_run_without_a_sandbox() -> None:
    server, client = _environment_server()
    _bind_agent(client)

    result = await server.run_request(_request())

    assert result.failure is None, result.failure
    assert result.result.reward == 1.0
    assert _agent_seed(client).sandbox_access is None
    assert NG_SANDBOX_ACCESS_KEY not in _verify_body(client)
    assert server._owned_sandboxes == {}


@pytest.mark.parametrize(
    "tool, execute_tools",
    [(FUNCTION_TOOL, True), (CODE_INTERPRETER, True), (CODE_INTERPRETER, False)],
    ids=["executable function", "hosted code", "hosted code with function execution disabled"],
)
async def test_a_row_with_executable_tools_requires_a_sandbox(tool: dict, execute_tools: bool) -> None:
    server, client = _environment_server()
    _bind_agent(client, execute_tools=execute_tools)
    request = _request()
    request.task.task_input.responses_create_params = NeMoGymResponseCreateParamsNonStreaming.model_validate(
        {"input": "task", "tools": [tool]}
    )

    result = await server.run_request(request)

    _assert_refused_before_agent(result, client)
    assert _paths(client) == ["/seed_session", "/close_session"]
    assert server._owned_sandboxes == {}


@pytest.mark.parametrize(
    "agent_type, settings",
    [
        ("langchain_deepagents_agent", {"entrypoint": "app.py", "tool_profile": "tavily_search"}),
        ("langchain_deepagents_agent", {"entrypoint": "reasoning_search_agent.py"}),
        ("agentic_mme_agent", {"entrypoint": "app.py"}),
        ("agentvista_agent", {"entrypoint": "app.py"}),
        ("custom_agent", {"entrypoint": "app.py"}),
        ("simple_agent", {"entrypoint": "custom.py", "execute_tools": False}),
    ],
    ids=["Tavily", "Tavily compatibility", "Agentic-MME", "AgentVista", "unknown agent", "unknown entrypoint"],
)
async def test_unreviewed_agents_require_a_sandbox_even_without_row_tools(
    agent_type: str, settings: dict[str, Any]
) -> None:
    server, client = _environment_server()
    _bind_agent(client, agent_type, **settings)

    result = await server.run_request(_request())

    _assert_refused_before_agent(result, client)
    assert _paths(client) == ["/seed_session", "/close_session"]


@pytest.mark.parametrize("source", ["none", "environment", "resources"])
async def test_embedded_nooa_is_refused_even_when_a_sandbox_is_available(source: str) -> None:
    provider = _Provider()
    server, client = _lending_server(provider) if source == "environment" else _environment_server()
    if source == "resources":
        client.responses[0] = _seed_reply(sandbox_access=_sandbox_access("task-sandbox"))
    # An omitted execution_mode selects embedded CodeAct.
    _bind_agent(client, "nooa_agent", nooa={} if source == "none" else {"execution_mode": "embedded"})

    result = await server.run_request(_request())

    _assert_refused_before_agent(result, client)
    assert "nooa.execution_mode to sandboxed" in result.failure.failure_reason
    assert _paths(client) == ["/seed_session", "/close_session"]
    assert provider.boxes == {}


async def test_sandboxed_nooa_receives_the_resources_sandbox() -> None:
    server, client = _environment_server()
    access = _sandbox_access("nooa-task")
    client.responses[0] = _seed_reply(sandbox_access=access)
    _bind_agent(client, "nooa_agent", nooa={"execution_mode": "sandboxed"})

    result = await server.run_request(_request())

    assert result.failure is None, result.failure
    assert _agent_seed(client).sandbox_access == SandboxAccess.model_validate(access)
    assert AGENT_PATH in _paths(client)


async def test_model_only_simple_agent_warns_once_and_omits_only_that_turns_http_grant(
    caplog: pytest.LogCaptureFixture,
) -> None:
    server, client = _environment_server(resources_tool_transports=["direct_http"])
    _bind_agent(client, model_server={"type": "responses_api_models", "name": "policy_model"})
    client.global_config_dict.policy_model = {"responses_api_models": {"vllm_model": {}}}
    replies = list(client.responses)
    for attempt in (1, 2):
        client.responses = list(replies)
        client.calls.clear()
        request = _request()
        request.episode_id = request.episode_id.model_copy(update={"attempt": attempt})
        result = await server.run_request(request)
        assert result.failure is None, result.failure
        assert result.result.reward == 1.0
        assert _agent_seed(client).sandbox_access is None
        assert _agent_seed(client).tool_accesses == []
    assert sum("omitting the direct_http grant" in message for message in caplog.messages) == 1

    # A subsequent tool-using row in the same deployment still needs a sandbox.
    client.calls.clear()
    client.responses = list(replies)
    result = await server.run_request(_with_tools(_request()))
    _assert_refused_before_agent(result, client)

    client.calls.clear()
    client.responses = [_seed_reply(sandbox_access=_sandbox_access("borrowed")), *replies[1:]]
    result = await server.run_request(_with_tools(_request()))
    assert result.failure is None, result.failure
    assert [grant.name for grant in _agent_seed(client).tool_accesses] == ["resources.direct_http"]


@pytest.mark.parametrize("transports", [[], ["direct_http"]], ids=["no grant", "legacy HTTP grant"])
async def test_unsandboxed_model_only_turn_refuses_hosted_tools_from_the_model_config(
    transports: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    server, client = _environment_server(resources_tool_transports=transports)
    _bind_agent(client, model_server={"type": "responses_api_models", "name": "policy_model"})
    client.global_config_dict.policy_model = {
        "responses_api_models": {"openai_model": {"request_overrides": {"tools": [CODE_INTERPRETER]}}}
    }
    result = await server.run_request(_request())

    _assert_refused_before_agent(result, client)
    assert "policy_model.request_overrides" in result.failure.failure_reason
    assert "omitting the direct_http grant" not in caplog.text


async def test_predicting_a_function_call_refuses_hosted_tools_in_model_request_metadata() -> None:
    server, client = _environment_server()
    _bind_agent(client, execute_tools=False)
    request = _with_tools(_request())
    request.task.task_input.responses_create_params.metadata = {
        "extra_body": '{"tools":[{"type":"code_interpreter","container":{"type":"auto"}}]}'
    }

    result = await server.run_request(request)

    _assert_refused_before_agent(result, client)
    assert "metadata.extra_body" in result.failure.failure_reason


@pytest.mark.parametrize("transport", ["direct_http", "mcp"])
async def test_a_resources_tool_grant_requires_a_sandbox_even_without_row_tools(transport: str) -> None:
    server, client = _environment_server(resources_tool_transports=[transport])
    client.responses[0] = _seed_reply(resources_tools={"server_name": "resources", "headers": {}})

    result = await server.run_request(_request())

    _assert_refused_before_agent(result, client)
    assert _paths(client) == ["/seed_session", "/close_session"]


@pytest.mark.parametrize("sandbox_id", ["sb-1", None], ids=["isolated harness", "no confirmation"])
@pytest.mark.parametrize("external_tools", [True, False], ids=["resource grant and row tools", "builtin tools only"])
async def test_agent_owned_sandbox_must_be_identified_at_seed_before_using_tools(
    sandbox_id: str | None, external_tools: bool
) -> None:
    server, client = _environment_server(resources_tool_transports=["direct_http"] if external_tools else [])
    _bind_agent(client, "codex_agent", sandbox_provider="harness_provider")
    if sandbox_id:
        client.responses[1].headers[AGENT_OWNED_SANDBOX_ID_HEADER] = sandbox_id
    else:
        # Without the receipt, cleanup follows the seed immediately.
        client.responses.pop(2)

    result = await server.run_request(_with_tools(_request()) if external_tools else _request())

    assert _agent_seed(client).sandbox_access is None
    assert "/v1/agent_sessions/close" in _paths(client)
    assert server._owned_sandboxes == {}
    if sandbox_id:
        assert result.failure is None, result.failure
        assert AGENT_PATH in _paths(client)
        assert result.result.reward == 1.0
    else:
        assert result.result is None
        assert (result.failure.stage, result.failure.terminal) == ("seed", True)
        assert "seed did not identify an isolated sandbox" in result.failure.failure_reason
        assert AGENT_PATH not in _paths(client)
        assert "/verify" not in _paths(client)


async def test_a_static_agent_tool_grant_requires_a_sandbox_even_without_row_tools() -> None:
    server, client = _environment_server()
    _bind_agent(
        client,
        tool_accesses=[{"kind": "direct_http", "name": "search", "required": True, "base_url": "http://search:8000"}],
    )

    result = await server.run_request(_request())

    _assert_refused_before_agent(result, client)
    assert _paths(client) == ["/seed_session", "/close_session"]


async def test_a_tool_server_grant_requires_a_sandbox_even_without_row_tools() -> None:
    server, client = _search_environment_server(agent_tool_servers=[_SEARCH])
    client.responses[0] = _seed_reply()

    result = await server.run_request(_request())

    _assert_refused_before_agent(result, client)
    for server_name, path, _ in client.calls:
        if path == "/seed_session":
            assert any(name == server_name and p == "/close_session" for name, p, _ in client.calls)


async def test_a_resources_lent_sandbox_reaches_the_agent_for_a_tool_task() -> None:
    server, client = _environment_server(resources_tool_transports=["direct_http"])
    access = _sandbox_access("task-sandbox")
    client.responses[0] = _seed_reply(sandbox_access=access)

    result = await server.run_request(_with_tools(_request()))

    assert result.failure is None, result.failure
    seed = _agent_seed(client)
    assert seed.sandbox_access == SandboxAccess.model_validate(access)
    assert [grant.name for grant in seed.tool_accesses] == ["resources.direct_http"]
    assert AGENT_PATH in _paths(client)
    assert result.result.reward == 1.0
    assert server._owned_sandboxes == {}


@pytest.mark.parametrize(
    "tool",
    [
        FUNCTION_TOOL,
        {"type": "custom", "name": "edit"},
        {"type": "namespace", "name": "coding", "description": "Coding tools", "tools": [FUNCTION_TOOL]},
    ],
    ids=["function", "custom", "namespace"],
)
async def test_simple_agent_can_predict_tool_calls_without_a_sandbox(tool: dict) -> None:
    server, client = _environment_server()
    _bind_agent(client, execute_tools=False)
    request = _request()
    request.task.task_input.responses_create_params = NeMoGymResponseCreateParamsNonStreaming.model_validate(
        {"input": "task", "tools": [tool]}
    )

    result = await server.run_request(request)

    assert result.failure is None, result.failure
    assert _agent_seed(client).sandbox_access is None
    activation = next(kwargs["json"] for _, path, kwargs in client.calls if path == AGENT_PATH)
    assert [schema["name"] for schema in activation["tools"]] == [tool["name"]]
    assert _agent_seed(client).tool_accesses == []
    assert server._owned_sandboxes == {}


async def test_the_separate_verifier_verifies_in_the_group_its_resources_server_declared() -> None:
    provider = _Provider()
    server, client = _lending_server(provider)
    client.responses[0] = _seed_reply(
        verifier_mode="separate", sandbox_group={"image": "verifier:1", "files": {"tests/test_task.py": "assert True"}}
    )

    result = await server.run_request(_request())

    assert result.failure is None, result.failure
    verifier_access = SandboxAccess.model_validate(_verify_body(client)[NG_SANDBOX_ACCESS_KEY])
    assert verifier_access.connection.descriptor["sandbox_id"] == "sb-2"
    spec = provider.boxes["sb-2"]["spec"]
    assert (spec.image, spec.files) == ("verifier:1", {"tests/test_task.py": "assert True"})
    assert provider.running() == []


async def test_a_separate_group_that_cannot_start_fails_the_attempt_for_a_retry_with_the_agents_evidence() -> None:
    class FailingVerifierProvider(_Provider):
        async def create(self, spec: SandboxSpec) -> SandboxHandle:
            if self.boxes:
                raise SandboxCreateError("provider unreachable")
            return await super().create(spec)

    provider = FailingVerifierProvider()
    server, client = _lending_server(provider)
    client.responses[0] = _seed_reply(verifier_mode="separate")

    result = await server.run_request(_request())

    # An infrastructure failure: masked and retried, never a reward of 0, and never verified on this host.
    assert result.result is None
    assert (result.failure.stage, result.failure.terminal) == ("verification", False)
    assert "provider unreachable" in result.failure.failure_reason
    assert "/verify" not in _paths(client)
    assert result.failure.partial_response is not None
    assert provider.running() == []


async def test_a_separate_verifier_on_a_provider_that_cannot_cut_egress_is_refused_before_the_agents_turn() -> None:
    provider = _ModelOnlyProvider()
    server, client = _lending_server(provider)
    client.responses[0] = _seed_reply(verifier_mode="separate")

    result = await server.run_request(_request())

    assert (result.failure.stage, result.failure.terminal) == ("seed", True)
    assert "cannot apply network 'no_network'" in result.failure.failure_reason
    assert _paths(client) == ["/seed_session", "/close_session"]
    assert provider.boxes == {}


@pytest.mark.parametrize("verifier_mode", ["shared", "separate"])
async def test_the_resources_server_prepares_the_agent_group_before_lending_it(verifier_mode: str) -> None:
    provider = _Provider()
    server, client = _lending_server(provider)
    client.responses[0] = _seed_reply(
        verifier_mode=verifier_mode, sandbox_group={"prepare": True, "env": {"TASK": "1"}}
    )
    client.responses.insert(1, _Response({"resources_session_id": "resources-session"}))
    seen = _recording(client, provider)

    result = await server.run_request(_request())

    assert result.failure is None, result.failure
    paths = [path for path, _ in seen]
    assert paths.count(PREPARE_SANDBOX_PATH) == 1
    assert paths.index(PREPARE_SANDBOX_PATH) < paths.index("/v1/agent_sessions")
    assert dict(seen)[PREPARE_SANDBOX_PATH] == ["sb-1"]
    _, _, kwargs = client.calls[paths.index(PREPARE_SANDBOX_PATH)]
    prepare = ResourcesPrepareSandboxRequest.model_validate(kwargs["json"])
    assert prepare.resources_session_id.startswith("resources-session-")
    assert prepare.task_data == {"instance_id": "task"}
    assert prepare.sandbox_access.connection.descriptor["sandbox_id"] == "sb-1"
    assert kwargs["cookies"] == {"session": "cookie-value"}
    assert provider.boxes["sb-1"]["spec"].env["TASK"] == "1"
    assert provider.running() == []


async def test_a_group_no_attempt_can_start_is_refused_at_seed_before_the_agents_turn() -> None:
    provider = _Provider()
    server, client = _lending_server(provider)
    client.responses[0] = _seed_reply(verifier_mode="separate", sandbox_group={"image": "verifier:1"})
    server.config.sandbox_config.workdir = None

    result = await server.run_request(_request())

    assert (result.failure.stage, result.failure.terminal) == ("seed", True)
    assert "has no workdir" in result.failure.failure_reason
    assert _paths(client) == ["/seed_session", "/close_session"]
    assert provider.boxes == {}


def _verifier_only_server(provider: _Provider | None) -> tuple[Any, Any]:
    server, client = _lending_server(
        provider,
        sandbox_provider=None,
        sandbox_config=None,
        verifier_sandbox={"provider": "attempt_sandboxes", "ttl_s": 25200, "resources": {"memory_mib": 6144}},
    )
    _bind_agent(client, model_server={"type": "responses_api_models", "name": "policy_model"})
    client.responses[0] = _seed_reply(
        verifier_mode="separate", sandbox_group={"image": "grader:1", "workdir": "/grade"}
    )
    return server, client


async def test_verifier_only_starts_one_offline_group_at_verification() -> None:
    provider = _Provider()
    server, client = _verifier_only_server(provider)
    seen = _recording(client, provider)
    result = await server.run_request(_request())

    assert result.failure is None, result.failure
    assert _agent_seed(client).sandbox_access is None
    assert dict(seen)[AGENT_PATH] == []
    assert dict(seen)["/verify"] == ["sb-1"]
    access = SandboxAccess.model_validate(_verify_body(client)[NG_SANDBOX_ACCESS_KEY])
    assert (access.connection.descriptor["sandbox_id"], access.workdir) == ("sb-1", "/grade")
    assert provider.boxes["sb-1"]["spec"].image == "grader:1"
    assert provider.rules == [("no_network", [])]
    assert provider.running() == []


@pytest.mark.parametrize(
    "seed",
    [
        {"verifier_mode": "none"},
        {"verifier_mode": "shared"},
        {"verifier_mode": "separate", "sandbox_group": {"prepare": True}},
        {"sandbox_access": _sandbox_access("resources-sandbox")},
    ],
)
async def test_verifier_only_refuses_incompatible_resources_before_agent_seed(seed: dict) -> None:
    provider = _Provider()
    server, client = _verifier_only_server(provider)
    client.responses[0] = _seed_reply(**seed)
    result = await server.run_request(_request())
    _assert_refused_before_agent(result, client)
    assert provider.boxes == {}


@pytest.mark.parametrize("stage", ["seed", "verification"])
async def test_invalid_e2b_provider_option_is_terminal(stage: str) -> None:
    if stage == "seed":
        server, client = _lending_server(None)
        config = server.config.sandbox_config
    else:
        server, client = _verifier_only_server(None)
        config = server.config.verifier_sandbox
    client.global_config_dict["attempt_sandboxes"] = {"e2b": {}}
    config.provider_options = {"resource_requests": 123}

    result = await server.run_request(_request())

    assert result.result is None
    assert (result.failure.stage, result.failure.terminal, result.failure.failure_kind) == (
        stage,
        True,
        PROVIDER_SETUP_FAILED,
    )
    assert "resource_requests" in result.failure.failure_reason
    assert "/verify" not in _paths(client)
    if stage == "seed":
        assert AGENT_PATH not in _paths(client)
    else:
        assert result.failure.partial_response == _agent_response()


@pytest.mark.parametrize(
    "cause", [SandboxCreateError("grader unavailable"), TimeoutError("provider timed out"), TypeError("bad response")]
)
async def test_verifier_only_provider_failure_never_dispatches_host_verification(cause: Exception) -> None:
    provider = _Provider()
    server, client = _verifier_only_server(provider)
    provider.fail_create = cause

    result = await server.run_request(_request())

    assert _agent_seed(client).sandbox_access is None
    assert result.result is None
    assert (result.failure.stage, result.failure.terminal) == ("verification", False)
    assert str(cause) in result.failure.failure_reason
    assert "/verify" not in _paths(client)
    assert provider.running() == []


def test_verifier_only_provider_must_support_restricted_egress_at_startup() -> None:
    server, client = _verifier_only_server(_Provider())
    client.global_config_dict.attempt_sandboxes = {"local": {}}
    with pytest.raises(ValueError, match="no_network"):
        server.check_sandbox_provider()


def test_verifier_only_cannot_disable_a_configured_agent_sandbox() -> None:
    with pytest.raises(ValueError, match="choose either"):
        _lending_server(None, verifier_sandbox={"provider": "attempt_sandboxes", "ttl_s": 25200})
    with pytest.raises(ValueError, match="no_network"):
        _lending_server(
            None,
            sandbox_provider=None,
            sandbox_config=None,
            verifier_sandbox={"provider": "attempt_sandboxes", "ttl_s": 25200, "network": "inherit"},
        )


@pytest.mark.parametrize("agent", ["opencode_agent", "pi_agent"])
@pytest.mark.parametrize("acknowledged", [True, False])
async def test_agent_owned_group_requires_an_id_before_activation_then_lends_only_the_grader(
    agent: str, acknowledged: bool
) -> None:
    provider = _Provider()
    server, client = _lending_server(
        provider,
        sandbox_config=None,
        sandbox_provider=None,
        require_agent_owned_sandbox=True,
        verifier_sandbox={"provider": "attempt_sandboxes", "ttl_s": 25200},
    )
    _bind_agent(client, agent, sandbox_provider="science")
    client.responses[0] = _seed_reply(
        verifier_mode="separate", verifier_group={"image": "grader:1", "workdir": "/grade"}
    )
    if acknowledged:
        client.responses[1].headers[AGENT_OWNED_SANDBOX_ID_HEADER] = "science-container"
    else:
        client.responses.pop(2)
    result = await server.run_request(_with_tools(_request()))
    assert _agent_seed(client).sandbox_access is None
    if acknowledged:
        assert result.failure is None, result.failure
        assert _verify_body(client)[NG_SANDBOX_ACCESS_KEY]["workdir"] == "/grade"
        assert provider.rules == [("no_network", [])]
    else:
        assert (result.failure.stage, result.failure.terminal) == ("seed", True)
        assert AGENT_PATH not in _paths(client)
        assert "/verify" not in _paths(client)
        assert provider.boxes == {}


async def test_a_dedicated_verifier_image_gets_its_own_inputs_and_workdir() -> None:
    provider = _Provider()
    server, client = _lending_server(provider)
    client.responses[0] = _seed_reply(
        verifier_mode="separate",
        sandbox_group={"image": "agent:1", "workdir": "/agent", "env": {"AGENT_ONLY": "1"}},
        verifier_group={"image": "grader:2", "workdir": "/grade", "env": {"GRADE_ONLY": "1"}},
    )
    result = await server.run_request(_request())
    assert result.failure is None, result.failure
    agent = provider.boxes["sb-1"]["spec"]
    grader = provider.boxes["sb-2"]["spec"]
    assert (agent.image, agent.workdir, agent.env) == ("agent:1", "/agent", {"AGENT_ONLY": "1"})
    assert (grader.image, grader.workdir, grader.env) == ("grader:2", "/grade", {"GRADE_ONLY": "1"})
    assert _agent_seed(client).sandbox_access.workdir == "/agent"
    assert _verify_body(client)[NG_SANDBOX_ACCESS_KEY]["workdir"] == "/grade"
    assert provider.rules == [("model_only", [MODEL_HOST]), ("no_network", [])]
    assert provider.running() == []
