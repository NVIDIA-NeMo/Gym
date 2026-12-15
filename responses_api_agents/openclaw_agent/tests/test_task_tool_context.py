# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A task's own MCP servers and skills directory in a borrowed-sandbox OpenClaw session."""

import json
import os
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from environment_servers.harbor.app import HarborEnvironmentServer
from nemo_gym.agents import AgentSeedRejectedError
from nemo_gym.core import FailureEvent, FailureHeader, NgFailureEvent, rebuild_failure
from nemo_gym.data.tasks.harbor import HarborMCPServer
from nemo_gym.sandbox import SandboxExecResult
from responses_api_agents.openclaw_agent.app import OpenClawAgent
from responses_api_agents.openclaw_agent.task_context import TASK_CONTEXT_FILE, task_mcp_servers, task_skill_names
from responses_api_agents.openclaw_agent.tests.test_mcp_grants import grant, install_probe_fake
from responses_api_agents.openclaw_agent.tests.test_sandbox import close_body, seed, setup  # noqa: F401


CONTEXT = {
    "mcp_servers": [
        {"name": "playwright", "transport": "sse", "url": "http://playwright-mcp:3080/sse", "args": []},
        {"name": "file-tools", "transport": "stdio", "command": "npx", "args": ["-y", 1]},
        {"name": "search", "url": "http://search:1/mcp"},
    ],
    "skills_dir": "/app/site/.agents/skills",
}
SERVERS = {
    # OpenClaw reaches a URL with no transport over SSE.
    "playwright": {"url": "http://playwright-mcp:3080/sse"},
    "file-tools": {"command": "npx", "args": ["-y", "1"]},
    "search": {"url": "http://search:1/mcp", "transport": "streamable-http"},
}


# The endpoint ``grant("task_tools", ...)`` names.
GRANT_URL = "http://resources.example:8000/task_tools/mcp"


def declare(sandbox, context, *, skills=(), return_code=0, error_type=None, skills_return_code=0) -> None:
    """Make the sandbox answer the read of the task context file with ``context`` and list ``skills``."""
    stdout = context if isinstance(context, str) else json.dumps(context)
    run_exec = sandbox.run_exec

    async def with_task_context(command, **kwargs):
        if TASK_CONTEXT_FILE in command:
            return SandboxExecResult(stdout=stdout, stderr="", return_code=return_code, error_type=error_type)
        if "SKILL.md" in command:
            listed = "".join(f"{name}\n" for name in skills)
            return SandboxExecResult(stdout=listed, stderr="", return_code=skills_return_code)
        return await run_exec(command, **kwargs)

    sandbox.run_exec = with_task_context
    sandbox.exec.side_effect = with_task_context


class ShellSandbox:
    """Runs a command in this host's shell, as a sandbox would, so a test exercises the command itself."""

    async def exec(self, command: str, **_kwargs) -> SandboxExecResult:
        done = subprocess.run(["sh", "-c", command], capture_output=True, text=True, errors="replace", timeout=30)
        return SandboxExecResult(stdout=done.stdout, stderr=done.stderr, return_code=done.returncode)


def _skill(folder, front_matter: str = "") -> None:
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(front_matter + "Use this skill.\n")


async def test_skills_are_listed_from_the_directory_itself(tmp_path):
    skills = tmp_path / "skills"
    _skill(skills / "pdf-forms", '---\nname: "fill-forms"\n---\n')
    _skill(skills / "claims")
    (skills / "notes").mkdir()
    assert await task_skill_names(ShellSandbox(), str(skills)) == ["claims", "fill-forms"]
    # A directory the task leaves empty declares no skill; it is not an error.
    (tmp_path / "empty").mkdir()
    assert await task_skill_names(ShellSandbox(), str(tmp_path / "empty")) == []


@pytest.mark.parametrize("kind", ["missing", "file", "unlistable"])
async def test_a_skills_dir_that_cannot_be_listed_refuses_the_seed(tmp_path, kind):
    path = tmp_path / "skills"
    if kind == "file":
        path.write_text("not a directory")
    elif kind == "unlistable":
        if os.geteuid() == 0:
            pytest.skip("root can list any directory")
        _skill(path / "claims")
        path.chmod(0o000)
    try:
        with pytest.raises(AgentSeedRejectedError, match="not a directory the sandbox can list"):
            await task_skill_names(ShellSandbox(), str(path))
    finally:
        if kind == "unlistable":
            path.chmod(0o755)


async def test_a_skill_file_that_cannot_be_read_fails_the_listing(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root can read any file")
    _skill(tmp_path / "skills/claims")
    (tmp_path / "skills/claims/SKILL.md").chmod(0o000)
    with pytest.raises(RuntimeError, match="could not list the task's skills"):
        await task_skill_names(ShellSandbox(), str(tmp_path / "skills"))


def test_a_skills_dir_missing_from_the_image_stops_the_seed_before_any_run(setup):  # noqa: F811
    agent, sandbox = setup
    declare(sandbox, {"skills_dir": "/app/skills"}, skills_return_code=3)
    with TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
    assert created.status_code == 422, created.text
    assert "skills_dir is not a directory the sandbox can list: /app/skills" in created.text
    sandbox.launch.assert_not_awaited()


def test_a_declaration_becomes_an_openclaw_server_entry():
    assert task_mcp_servers(CONTEXT) == SERVERS
    assert task_mcp_servers({}) == {}


@pytest.mark.parametrize(
    "context, reason",
    [
        ({"mcp_servers": {"name": "playwright"}}, "mcp_servers is not a list"),
        ({"mcp_servers": [{"transport": "sse", "url": "http://sidecar:1/sse"}]}, "without a name"),
        ({"mcp_servers": [{"name": "playwright", "transport": "sse"}]}, "needs a url"),
        ({"mcp_servers": [{"name": "files", "transport": "stdio"}]}, "needs a command"),
        (
            {"mcp_servers": [{"name": "a", "url": "http://a:1/sse"}, {"name": "a", "url": "http://b:1/sse"}]},
            "more than once",
        ),
    ],
)
def test_a_declaration_openclaw_cannot_be_given_is_refused(context, reason):
    with pytest.raises(AgentSeedRejectedError, match=reason):
        task_mcp_servers(context)


def test_task_mcp_servers_and_skills_reach_openclaw(setup):  # noqa: F811
    agent, sandbox = setup
    declare(sandbox, CONTEXT, skills=["pdf-forms", "claims"])
    body = seed().model_dump(mode="json")
    body["tool_accesses"] = [grant("task_tools", required=True)]
    probes = install_probe_fake(sandbox, set(), "exit")
    with _client(agent) as client:
        created = client.post("/v1/agent_sessions", json=body)
        assert created.status_code == 200, created.text
        assert created.json()["supports_task_tool_context"] is True
        session_id = created.json()["agent_session_id"]
        state = agent._session_records[session_id].state
        assert state.task_skills == ["claims", "pdf-forms"]
        result = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 200, result.text
        assert FailureHeader.decode(result.headers) is None
        # Every server the task declares is probed before the agent runs, as a required grant is.
        assert [probe["name"] for probe in probes] == ["task_tools", "playwright", "file-tools", "search"]
        config = json.loads(sandbox.files[f"{state.session.session_dir}/home/.openclaw/openclaw.json"])
        assert {name: config["mcp"]["servers"][name] for name in SERVERS} == SERVERS
        assert "bundle-mcp" in config["tools"]["allow"]
        # The task's skills are loaded from their directory, and only they are shown to the agent.
        assert config["skills"] == {"load": {"extraDirs": ["/app/site/.agents/skills"], "watch": False}}
        assert config["agents"]["defaults"]["skills"] == ["claims", "pdf-forms"]
        closed = client.post("/v1/agent_sessions/close", json=close_body(session_id))
        assert closed.status_code == 200, closed.text


@pytest.mark.parametrize(
    ("server", "added", "entry"),
    [
        (
            {"transport": "streamable-http", "url": GRANT_URL},
            {"headers": {"x-session": "token"}},
            {"url": GRANT_URL, "transport": "streamable-http", "headers": {"x-session": "token"}},
        ),
        (
            {"transport": "sse", "url": "http://playwright-mcp:3080/sse"},
            {"headers": {"x-session": "token"}},
            {"url": "http://playwright-mcp:3080/sse", "headers": {"x-session": "token"}},
        ),
        (
            {"transport": "stdio", "command": "npx", "args": ["-y", "file-tools"]},
            {"env": {"FILE_ROOT": "/app"}},
            {"command": "npx", "args": ["-y", "file-tools"], "env": {"FILE_ROOT": "/app"}},
        ),
    ],
    ids=["streamable-http", "sse", "stdio"],
)
def test_a_task_server_the_environment_also_grants_is_one_server(setup, server, added, entry):  # noqa: F811
    """A Harbor environment server writes the task's servers to the task file and grants each over its own
    transport."""
    harbor = SimpleNamespace(config=SimpleNamespace(compose_overlay=None))
    declared = [HarborMCPServer(name="task_tools", **server)]
    # The environment server's own conversion of the declaration into a grant.
    granted = HarborEnvironmentServer._task_tool_accesses(harbor, SimpleNamespace(task_id="task"), declared)
    assert [(access.name, access.required) for access in granted] == [("task_tools", True)]

    agent, sandbox = setup
    agent.config.mcp_tool_timeout_seconds = 900
    declare(sandbox, {"mcp_servers": [server.model_dump(mode="json") for server in declared], "skills_dir": None})
    body = seed().model_dump(mode="json")
    body["tool_accesses"] = [access.model_dump(mode="json") for access in granted]
    # The grant carries what the declaration cannot: the headers of the session it was made for, or an environment.
    body["tool_accesses"][0]["connection"] |= added
    probes = install_probe_fake(sandbox, set(), "exit")
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=body)
        assert created.status_code == 200, created.text
        state = agent._session_records[created.json()["agent_session_id"]].state
        result = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 200, result.text
        assert [probe["name"] for probe in probes] == ["task_tools"]
        config = json.loads(sandbox.files[f"{state.session.session_dir}/home/.openclaw/openclaw.json"])
        assert config["mcp"]["servers"] == {"task_tools": {**entry, "requestTimeoutMs": 900_000}}
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))


def test_a_task_server_granted_as_optional_must_still_connect(setup):  # noqa: F811
    agent, sandbox = setup
    declare(sandbox, {"mcp_servers": [{"name": "task_tools", "transport": "streamable-http", "url": GRANT_URL}]})
    body = seed().model_dump(mode="json")
    body["tool_accesses"] = [grant("task_tools", required=False)]
    install_probe_fake(sandbox, {"task_tools"}, "diagnostic")
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=body)
        assert created.status_code == 200, created.text
        result = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        # The task declares the server, so the run needs it, whatever the grant says.
        assert result.status_code == 502
        assert "task_tools" in result.json()["detail"]
        sandbox.launch.assert_not_awaited()
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))


def _client(agent) -> TestClient:
    """The agent's routes behind the server's failure middleware, so a reply carries its failure report."""
    webserver = agent.setup_webserver()
    agent.setup_exception_middleware(webserver)
    return TestClient(webserver, raise_server_exceptions=False)


def _selected_failure(reply) -> FailureEvent:
    """The event a reply's failure report selects as its cause, as the caller's client rebuilds it."""
    report = FailureHeader.decode(reply.headers)
    assert report is not None and report.failure_id is not None, reply.headers
    assert rebuild_failure(report).event_id == report.failure_id
    return report.events[report.failure_id]


@pytest.mark.parametrize("operation", ["mcp_probe", "mcp_startup"])
def test_a_required_task_server_failure_names_the_operation(setup, operation):  # noqa: F811
    agent, sandbox = setup
    declare(sandbox, {"mcp_servers": [CONTEXT["mcp_servers"][0]]})
    install_probe_fake(sandbox, {"playwright"} if operation == "mcp_probe" else set(), "diagnostic")
    if operation == "mcp_startup":
        # OpenClaw can log a startup failure and exit 0 despite running without the required tools.
        wait_exit = sandbox.wait_exit

        async def run_without_the_server():
            result = await wait_exit()
            sandbox.files[f"{sandbox.directory}/stderr.log"] = (
                'bundle-mcp: failed to start server "playwright" (http://playwright-mcp:3080/sse)\n'
            )
            return result

        sandbox.wait_exit = run_without_the_server
    with _client(agent) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        result = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 502
        assert "playwright" in result.json()["detail"]
        if operation == "mcp_probe":
            sandbox.launch.assert_not_awaited()
        else:
            sandbox.launch.assert_awaited_once()
            assert result.json()["detail"] == "Required Gym MCP tools did not connect in the agent run: playwright"
        failure = _selected_failure(result)
        assert (failure.boundary, failure.failure_kind, failure.stage, failure.operation) == (
            "harness",
            "agent_route_failed",
            "agent",
            f"openclaw.{operation}",
        )
        assert failure.failure_reason == result.json()["detail"]
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))


def test_a_provider_failure_below_the_probe_stays_the_cause(setup):  # noqa: F811
    agent, sandbox = setup
    declare(sandbox, {"mcp_servers": [CONTEXT["mcp_servers"][0]]})
    provider = NgFailureEvent(
        boundary="sandbox", failure_kind="provider_unavailable", failure_reason="the sandbox did not answer"
    )
    lost = SandboxExecResult(stdout=None, stderr=str(provider), return_code=-1, error_type="sandbox")
    with (
        patch.object(OpenClawAgent, "_run_mcp_probe", AsyncMock(return_value=(lost, provider))),
        _client(agent) as client,
    ):
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        result = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 502
        failure = _selected_failure(result)
        assert failure.operation == "openclaw.mcp_probe"
        # The provider's own event, under its original ID, is what the harness failure is caused by.
        assert failure.cause_id == provider.event_id
        cause = FailureHeader.decode(result.headers).events[provider.event_id]
        assert (cause.boundary, cause.failure_kind) == ("sandbox", "provider_unavailable")
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))


def test_a_task_without_declarations_changes_nothing(setup):  # noqa: F811
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        state = agent._session_records[created.json()["agent_session_id"]].state
        assert state.task_context == {} and state.task_skills == []
        result = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": "task"})
        assert result.status_code == 200, result.text
        config = json.loads(sandbox.files[f"{state.session.session_dir}/home/.openclaw/openclaw.json"])
        assert "skills" not in config and "mcp" not in config
        assert config["agents"]["defaults"]["skills"] == []
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))


@pytest.mark.parametrize(
    "context, grants, reason",
    [
        ("{not json", [], "is not JSON"),
        ({"skills_dir": "skills"}, [], "skills_dir must be an absolute"),
        # A grant of the same name is the task's server only when both reach one streamable HTTP endpoint.
        (
            {"mcp_servers": [{"name": "task_tools", "transport": "streamable-http", "url": "http://a:1/mcp"}]},
            ["task_tools"],
            "MCP tool grants for another endpoint: task_tools",
        ),
        (
            {"mcp_servers": [{"name": "task_tools", "transport": "sse", "url": GRANT_URL}]},
            ["task_tools"],
            "MCP tool grants for another endpoint: task_tools",
        ),
        (
            {"mcp_servers": [{"name": "task_tools", "transport": "stdio", "command": "npx"}]},
            ["task_tools"],
            "MCP tool grants for another endpoint: task_tools",
        ),
    ],
)
def test_a_seed_openclaw_cannot_serve_is_refused(setup, context, grants, reason):  # noqa: F811
    agent, sandbox = setup
    declare(sandbox, context)
    body = seed().model_dump(mode="json")
    body["tool_accesses"] = [grant(name, required=True) for name in grants]
    with TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client:
        created = client.post("/v1/agent_sessions", json=body)
    assert created.status_code == 422, created.text
    assert reason in created.text


@pytest.mark.parametrize(
    ("server", "connection"),
    [
        # Another command, or other arguments, is another stdio server.
        ({"transport": "stdio", "command": "npx"}, {"transport": "stdio", "command": "uvx"}),
        (
            {"transport": "stdio", "command": "npx", "args": ["-y", "a"]},
            {"transport": "stdio", "command": "npx", "args": ["-y", "b"]},
        ),
        # Another URL, or the same URL over the other transport.
        ({"transport": "sse", "url": "http://a:1/sse"}, {"transport": "sse", "url": "http://b:1/sse"}),
        ({"transport": "streamable-http", "url": "http://a:1/mcp"}, {"transport": "sse", "url": "http://a:1/mcp"}),
        # A command under the name of a server the task reaches by URL, and a URL under a stdio server's name.
        ({"transport": "streamable-http", "url": "http://a:1/mcp"}, {"transport": "stdio", "command": "npx"}),
        ({"transport": "stdio", "command": "npx"}, {"transport": "sse", "url": "http://a:1/sse"}),
    ],
    ids=["command", "args", "url", "transport", "stdio_for_url", "url_for_stdio"],
)
def test_a_grant_for_another_server_than_the_task_declares_is_refused(setup, server, connection):  # noqa: F811
    agent, sandbox = setup
    declare(sandbox, {"mcp_servers": [{"name": "task_tools", **server}]})
    body = seed().model_dump(mode="json")
    body["tool_accesses"] = [{"kind": "mcp", "name": "task_tools", "required": True, "connection": connection}]
    with TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client:
        created = client.post("/v1/agent_sessions", json=body)
    assert created.status_code == 422, created.text
    assert "MCP tool grants for another endpoint: task_tools" in created.text


@pytest.mark.parametrize("failure", [{"return_code": 1}, {"error_type": "sandbox"}])
def test_an_unreadable_task_context_fails_the_seed_without_running(setup, failure):  # noqa: F811
    """Running the task without the tools it declares would score a silent zero, so the seed fails instead."""
    agent, sandbox = setup
    declare(sandbox, "", **failure)
    with TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
    assert created.status_code == 500, created.text
