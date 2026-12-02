# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A task's own MCP servers and skills directory in a borrowed-sandbox OpenCode session."""

import asyncio
import json
import shlex
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from environment_servers.harbor.session import HarborSessionMixin
from nemo_gym.core import AGENT_ROUTE_FAILED, PROVIDER_UNAVAILABLE, FailureHeader, NgFailureEvent
from nemo_gym.data.tasks.harbor import HarborComposeOverlay, HarborEnvironment
from nemo_gym.server_runtime import MCPToolAccess
from responses_api_agents.opencode_agent.app import (
    TASK_CONTEXT_FILE,
    OpenCodeAgent,
    _task_mcp_servers,
    _task_skills_dir,
)
from responses_api_agents.opencode_agent.runtime import OPENCODE_V2_VERSION
from responses_api_agents.opencode_agent.tests.test_mcp_grants import grant, read_params
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import seed, setup  # noqa: F401


def declare(sandbox, context, *, return_code=0, error_type=None) -> None:
    """Make the sandbox answer the read of the task context file with ``context`` (text as written, or JSON)."""
    stdout = context if isinstance(context, str) else json.dumps(context)
    run_exec = sandbox.run_exec

    async def with_task_context(command, **kwargs):
        if TASK_CONTEXT_FILE in command:
            return SimpleNamespace(return_code=return_code, stdout=stdout, stderr="", error_type=error_type)
        return await run_exec(command, **kwargs)

    sandbox.exec.side_effect = with_task_context


def connect(sandbox, names) -> None:
    """Stand in for required_mcp.mjs: record every named server as connected before the run exits."""
    wait_exit = sandbox.wait_exit

    async def record_then_exit():
        sandbox.files[f"{sandbox.directory}/mcp-status.json"] = json.dumps(
            {name: {"status": "connected"} for name in names}
        )
        return await wait_exit()

    sandbox.wait_exit = record_then_exit


def served(agent) -> FastAPI:
    """The agent's app as a running server serves it: every reply carries the request's failure report."""
    app = agent.setup_webserver()
    agent.setup_exception_middleware(app)
    return app


def launched_config(sandbox) -> dict:
    return json.loads(read_params(sandbox.files[f"{sandbox.directory}/params.sh"])["env"]["OPENCODE_CONFIG_CONTENT"])


def test_task_mcp_servers_and_skills_reach_opencode(setup):  # noqa: F811
    agent, sandbox = setup
    agent.config.opencode_config = {"permission": {"*": "allow", "skill": "deny", "bash": {"*": "allow"}}}
    declare(
        sandbox,
        {
            "mcp_servers": [
                {"name": "playwright", "transport": "sse", "url": "http://playwright-mcp:3080/sse", "args": []},
                {"name": "files", "transport": "stdio", "command": "npx", "args": ["-y", "files-server"]},
            ],
            "skills_dir": "/app/site/.agents/skills",
        },
    )
    connect(sandbox, ["playwright", "files"])
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        assert created.json()["supports_task_tool_context"] is True
        result = client.post("/ng-rollout/opencode-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 200, result.text
    config = launched_config(sandbox)
    assert config["mcp"] == {
        # OpenCode's remote entry tries streamable HTTP and then SSE, so it serves the task's sse server.
        "playwright": {"type": "remote", "url": "http://playwright-mcp:3080/sse", "enabled": True, "oauth": False},
        "files": {"type": "local", "command": ["npx", "-y", "files-server"], "enabled": True},
    }
    # The task's own servers are required: the plugin stops the run when one did not connect.
    assert json.loads(sandbox.files[f"{sandbox.directory}/mcp-grants.json"]) == {
        "required": ["playwright", "files"],
        "optional": [],
    }
    assert config["skills"] == {"paths": ["/app/site/.agents/skills"]}
    # The allow follows the profile's other rules, and the configured profile itself is left as it was.
    assert list(config["permission"])[-1] == "skill"
    assert config["permission"]["skill"] == "allow"
    assert agent.config.opencode_config["permission"]["skill"] == "deny"


def test_a_task_without_declarations_changes_nothing(setup):  # noqa: F811
    agent, sandbox = setup
    agent.config.opencode_config = {"permission": {"*": "allow", "skill": "deny"}}
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        assert client.post("/ng-rollout/opencode-smoke-a2/v1/responses", json={"input": "task"}).status_code == 200
    config = launched_config(sandbox)
    assert "mcp" not in config and "skills" not in config
    assert config["permission"] == {"*": "allow", "skill": "deny"}


def test_a_granted_task_server_keeps_the_grant_and_becomes_required(setup):  # noqa: F811
    agent, sandbox = setup
    declare(sandbox, {"mcp_servers": [{"name": "task_tools", "transport": "sse", "url": "http://sidecar:1/sse"}]})
    connect(sandbox, ["task_tools"])
    body = seed().model_dump(mode="json")
    body["tool_accesses"] = [grant("task_tools", required=False)]
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=body).status_code == 200
        assert client.post("/ng-rollout/opencode-smoke-a2/v1/responses", json={"input": "task"}).status_code == 200
    granted = launched_config(sandbox)["mcp"]["task_tools"]
    assert granted["url"] == "http://resources.example:8000/task_tools/mcp"
    assert granted["headers"] == {"x-session": "token"}
    assert json.loads(sandbox.files[f"{sandbox.directory}/mcp-grants.json"]) == {
        "required": ["task_tools"],
        "optional": [],
    }


def test_a_task_server_that_does_not_connect_fails_the_run(setup):  # noqa: F811
    agent, sandbox = setup
    declare(sandbox, {"mcp_servers": [{"name": "playwright", "transport": "sse", "url": "http://sidecar:1/sse"}]})
    wait_exit = sandbox.wait_exit

    async def fail_then_exit():
        sandbox.files[f"{sandbox.directory}/mcp-status.json"] = json.dumps(
            {"playwright": {"status": "failed", "error": "connection refused"}}
        )
        return await wait_exit()

    sandbox.wait_exit = fail_then_exit
    with TestClient(served(agent)) as client:
        assert client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).status_code == 200
        result = client.post("/ng-rollout/opencode-smoke-a2/v1/responses", json={"input": "task"})
    assert result.status_code == 502
    assert result.json()["detail"] == (
        "Required Gym MCP tools could not be initialized: playwright: failed (connection refused)"
    )
    # The reply selects a harness failure for the activation, with what the connection check saw.
    report = FailureHeader.decode(result.headers)
    failure = report.events[report.failure_id]
    assert (failure.boundary, failure.failure_kind, failure.stage, failure.operation) == (
        "harness",
        AGENT_ROUTE_FAILED,
        "agent",
        "opencode.mcp_connect",
    )
    assert failure.failure_reason == result.json()["detail"]


@pytest.mark.parametrize(
    "context, reason",
    [
        ("{not json", "is not JSON"),
        (["playwright"], "is not a JSON object"),
        ({"mcp_servers": {"name": "playwright"}}, "mcp_servers is not a list"),
        ({"mcp_servers": [{"transport": "sse", "url": "http://sidecar:1/sse"}]}, "without a name"),
        ({"mcp_servers": [{"name": "playwright", "transport": "sse"}]}, "needs a url"),
        ({"mcp_servers": [{"name": "files", "transport": "stdio"}]}, "needs a command"),
        (
            {"mcp_servers": [{"name": "a", "url": "http://sidecar:1/sse"}, {"name": "a", "url": "http://b:1/sse"}]},
            "more than once",
        ),
        ({"skills_dir": "skills"}, "skills_dir must be an absolute"),
    ],
)
def test_a_declaration_opencode_cannot_be_given_refuses_the_seed(setup, context, reason):  # noqa: F811
    agent, sandbox = setup
    declare(sandbox, context)
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
    assert response.status_code == 422, response.text
    assert reason in response.json()["detail"]
    sandbox.launch.assert_not_awaited()


@pytest.mark.parametrize(
    "declared, granted, configured",
    [
        pytest.param(["company", "company_files"], [], [], id="task-task-prefix"),
        pytest.param(["a.b", "a_b"], [], [], id="task-task-written-alike"),
        pytest.param(["company_files"], ["company"], [], id="task-request-grant-prefix"),
        pytest.param(["a.b"], ["a_b"], [], id="task-request-grant-written-alike"),
        pytest.param(["company.files"], [], ["company"], id="task-configured-grant-prefix"),
    ],
)
def test_task_servers_whose_tools_opencode_could_name_alike_refuse_the_seed(  # noqa: F811
    setup, declared, granted, configured
):
    """The seed checks the grants before it can read the task's servers, so the merged servers are checked too."""
    agent, sandbox = setup
    agent.config.tool_accesses = [MCPToolAccess.model_validate(grant(name, required=False)) for name in configured]
    declare(
        sandbox,
        {
            "mcp_servers": [
                {"name": name, "url": f"http://{index}.sidecar:1/sse"} for index, name in enumerate(declared)
            ]
        },
    )
    body = seed().model_dump(mode="json")
    body["tool_accesses"] = [grant(name, required=True) for name in granted]
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/agent_sessions", json=body)
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert all(repr(name) in detail for name in [*declared, *granted, *configured]), detail
    sandbox.launch.assert_not_awaited()


def test_task_servers_whose_tools_cannot_share_a_name_are_kept_beside_the_grants(setup):  # noqa: F811
    agent, sandbox = setup
    agent.config.tool_accesses = [MCPToolAccess.model_validate(grant("store", required=False))]
    declare(sandbox, {"mcp_servers": [{"name": "company-files", "url": "http://sidecar:1/sse"}]})
    connect(sandbox, ["company", "company-files", "store"])
    body = seed().model_dump(mode="json")
    body["tool_accesses"] = [grant("company", required=True)]
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=body).status_code == 200
        assert client.post("/ng-rollout/opencode-smoke-a2/v1/responses", json={"input": "task"}).status_code == 200
    assert list(launched_config(sandbox)["mcp"]) == ["store", "company", "company-files"]


@pytest.mark.parametrize("action", ["deny", "ask"])
def test_a_bare_permission_action_still_allows_the_task_skills(setup, action):  # noqa: F811
    """OpenCode reads a bare action as the rule for every tool, so the skill allowance needs it as a rule map."""
    agent, sandbox = setup
    agent.config.opencode_config = {"permission": action}
    declare(sandbox, {"skills_dir": "/app/site/.agents/skills"})
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).status_code == 200
        assert client.post("/ng-rollout/opencode-smoke-a2/v1/responses", json={"input": "task"}).status_code == 200
    config = launched_config(sandbox)
    assert config["skills"] == {"paths": ["/app/site/.agents/skills"]}
    # The profile's action stays the rule for every other tool, and the allowance follows it.
    assert list(config["permission"].items()) == [("*", action), ("skill", "allow")]
    assert agent.config.opencode_config == {"permission": action}


def test_a_bare_permission_action_is_left_as_written_without_task_skills(setup):  # noqa: F811
    agent, sandbox = setup
    agent.config.opencode_config = {"permission": "deny"}
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).status_code == 200
        assert client.post("/ng-rollout/opencode-smoke-a2/v1/responses", json={"input": "task"}).status_code == 200
    config = launched_config(sandbox)
    assert "skills" not in config
    assert config["permission"] == "deny"


def test_a_task_context_read_that_recovers_still_reports_the_provider_failure(setup, monkeypatch):  # noqa: F811
    """The retry replaces the failed read, and the seed's reply keeps the provider's event for the environment."""
    agent, sandbox = setup
    outage = NgFailureEvent(
        boundary="sandbox", failure_kind=PROVIDER_UNAVAILABLE, failure_reason="The sandbox could not be reached"
    )
    reads = []
    run_exec = sandbox.run_exec

    async def unreachable_once(command, **kwargs):
        if TASK_CONTEXT_FILE not in command:
            return await run_exec(command, **kwargs)
        reads.append(command)
        if len(reads) == 1:
            raise outage
        stdout = json.dumps({"mcp_servers": [{"name": "playwright", "url": "http://sidecar:1/sse"}]})
        return SimpleNamespace(return_code=0, stdout=stdout, stderr="", error_type=None)

    sandbox.exec.side_effect = unreachable_once
    # The wait between the two attempts is not what this test measures.
    monkeypatch.setattr(
        "nemo_gym.agents.utils.setup_retry.asyncio", SimpleNamespace(sleep=AsyncMock(), timeout=asyncio.timeout)
    )
    with TestClient(served(agent)) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
    assert created.status_code == 200, created.text
    assert len(reads) == 2
    report = FailureHeader.decode(created.headers)
    assert list(report.events) == [outage.event_id]
    assert report.events[outage.event_id].failure_kind == PROVIDER_UNAVAILABLE
    # The seed succeeded: the event is an observation, not the reply's own failure.
    assert report.failure_id is None


async def test_the_file_harbor_writes_reaches_opencode_as_its_servers_and_skills():
    """Harbor's own writer produces the file this adapter reads, so a change on either side fails here."""
    task_environment = HarborEnvironment.model_validate(
        {
            "mcp_servers": [
                {"name": "browser", "url": "http://browser-mcp:3080/sse"},
                {"name": "search", "transport": "http", "url": "http://search-mcp:8000/mcp"},
                {"name": "files", "transport": "stdio", "command": "npx", "args": ["-y", "files-server"]},
            ],
            "skills_dir": ".agents/skills",
        }
    )
    overlay = HarborComposeOverlay.model_validate(
        {"mcp_servers": [{"name": "search", "transport": "streamable-http", "url": "http://overlay-mcp:9000/mcp"}]}
    )
    written = []

    async def record(command, **kwargs):
        written.append(command)
        return SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None)

    class Writer(HarborSessionMixin):
        config = SimpleNamespace(compose_overlay=overlay)

    task = SimpleNamespace(config=SimpleNamespace(environment=task_environment))
    await Writer()._write_task_context(SimpleNamespace(exec=record), task, "/app")
    (command,) = written
    words = shlex.split(command)
    # ``printf %s <payload> > <file>``: the payload is the file's bytes.
    assert words[words.index("printf") + 3 : words.index("printf") + 5] == [">", TASK_CONTEXT_FILE]
    payload = words[words.index("printf") + 2]

    async def read(command, **kwargs):
        assert TASK_CONTEXT_FILE in command
        return SimpleNamespace(return_code=0, stdout=payload, stderr="", error_type=None)

    context = await OpenCodeAgent._read_task_context(SimpleNamespace(exec=read))
    assert _task_mcp_servers(context, None) == {
        # Harbor's default transport is sse; OpenCode's remote entry tries streamable HTTP and then SSE.
        "browser": {"type": "remote", "url": "http://browser-mcp:3080/sse", "enabled": True, "oauth": False},
        # The job-level overlay's entry replaces the task's of the same name, in the task entry's position.
        "search": {"type": "remote", "url": "http://overlay-mcp:9000/mcp", "enabled": True, "oauth": False},
        "files": {"type": "local", "command": ["npx", "-y", "files-server"], "enabled": True},
    }
    # A relative skills_dir is written resolved against the working directory.
    assert _task_skills_dir(context) == "/app/.agents/skills"


@pytest.mark.parametrize("failure", [{"return_code": 1}, {"error_type": "sandbox"}])
async def test_an_unreadable_task_context_fails_the_seed_without_running(setup, failure):  # noqa: F811
    """Running the task without the tools it declares would score a silent zero, so the seed fails instead."""
    agent, sandbox = setup
    declare(sandbox, "", **failure)
    request = Request({"type": "http", "session": {}})
    with pytest.raises(NgFailureEvent, match=f"could not read {TASK_CONTEXT_FILE}") as failed:
        await agent.seed_agent_session(request, seed())
    assert failed.value.boundary == "harness"
    assert failed.value.operation == "opencode.setup"
    assert failed.value.stage == "seed"
    assert not request.session
    sandbox.launch.assert_not_awaited()
    assert not any(record.state is not None for record in agent._session_records.values())


def test_opencode_2_does_not_declare_task_tool_context(setup):  # noqa: F811
    agent, _ = setup
    assert agent.supports_task_tool_context()
    agent.config.opencode_version = OPENCODE_V2_VERSION
    assert not agent.supports_task_tool_context()


def test_task_servers_take_the_configured_mcp_timeout():
    servers = _task_mcp_servers(
        {
            "mcp_servers": [
                {"name": "remote", "transport": "streamable-http", "url": "http://sidecar:1/mcp"},
                {"name": "local", "transport": "stdio", "command": "server", "args": [1]},
            ]
        },
        900000,
    )
    assert servers == {
        "remote": {
            "type": "remote",
            "url": "http://sidecar:1/mcp",
            "enabled": True,
            "oauth": False,
            "timeout": 900000,
        },
        "local": {"type": "local", "command": ["server", "1"], "enabled": True, "timeout": 900000},
    }
    assert _task_mcp_servers({}, None) == {}
