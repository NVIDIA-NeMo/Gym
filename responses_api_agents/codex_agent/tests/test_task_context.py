# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Harbor task's own MCP servers and skills directory reach Codex."""

import json
import tomllib
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from nemo_gym.agents import AgentSeedRejectedError
from responses_api_agents.codex_agent.app import _codex_mcp_server_name
from responses_api_agents.codex_agent.task_context import (
    SSE_BRIDGE_FILE,
    TASK_CONTEXT_FILE,
    needs_sse_bridge,
    task_mcp_servers,
    task_skills_dir,
)
from responses_api_agents.codex_agent.tests.test_sandbox_sessions import (  # noqa: F401  (setup is a fixture)
    close_body,
    mcp_grant,
    seed,
    setup,
)


BRIDGE = ["/runtime/node/bin/node", f"/session/{SSE_BRIDGE_FILE}"]
DECLARED = [
    {"name": "files", "transport": "stdio", "command": "python3", "args": ["/srv/files.py", 7]},
    {"name": "browser", "url": "http://mcp:3080/sse"},
    {"name": "ledger", "transport": "sse", "url": "http://127.0.0.1:8765/sse"},
    {"name": "search", "transport": "streamable-http", "url": "http://mcp:8000/mcp"},
]


def servers(task_context, **overrides):
    arguments = {"accepts_name": _codex_mcp_server_name, "sse_bridge_command": BRIDGE} | overrides
    return task_mcp_servers(task_context, **arguments)


def declare(sandbox, task_context, *, skills_code=0):
    """Make the borrowed sandbox hold ``task_context`` as the task's context file; record the skills copy."""
    execute = sandbox.execute
    copies = []

    async def run(command, **kwargs):
        if TASK_CONTEXT_FILE in command:
            return SimpleNamespace(return_code=0, error_type=None, stdout=json.dumps(task_context), stderr="")
        if "cp -R" in command:
            copies.append(command)
            return SimpleNamespace(return_code=skills_code, error_type=None, stdout="", stderr="")
        return await execute(command, **kwargs)

    sandbox.exec.side_effect = run
    return copies


def test_task_servers_become_config_entries():
    # Each is required: a run without the task's own tools fails instead of being graded.
    assert servers({"mcp_servers": DECLARED}, tool_timeout_seconds=300) == {
        "files": {"command": "python3", "args": ["/srv/files.py", "7"], "required": True, "tool_timeout_sec": 300.0},
        # Codex has no SSE client: a URL without a transport, or with SSE, is served by the stdio relay.
        "browser": {"command": BRIDGE[0], "args": [BRIDGE[1], "http://mcp:3080/sse"], "required": True}
        | {"tool_timeout_sec": 300.0},
        "ledger": {"command": BRIDGE[0], "args": [BRIDGE[1], "http://127.0.0.1:8765/sse"], "required": True}
        | {"tool_timeout_sec": 300.0},
        "search": {"url": "http://mcp:8000/mcp", "required": True, "tool_timeout_sec": 300.0},
    }
    assert servers({}) == {}
    assert "tool_timeout_sec" not in servers({"mcp_servers": DECLARED[:1]})["files"]


def test_the_relay_is_needed_only_for_a_server_it_serves():
    assert needs_sse_bridge(servers({"mcp_servers": DECLARED}), BRIDGE)
    assert not needs_sse_bridge(servers({"mcp_servers": [DECLARED[0], DECLARED[3]]}), BRIDGE)
    # A task's own stdio server that happens to run the same Node is not the relay.
    own_node = [{"name": "own", "transport": "stdio", "command": BRIDGE[0], "args": ["/srv/server.mjs"]}]
    assert not needs_sse_bridge(servers({"mcp_servers": own_node}), BRIDGE)


@pytest.mark.parametrize(
    ("declared", "grants", "message"),
    [
        ({"name": "files"}, [], "not a list"),
        ([{"url": "http://mcp/sse"}], [], "cannot name"),
        ([{"name": "my server", "url": "http://mcp/sse"}], [], "cannot name"),
        ([DECLARED[1], DECLARED[1]], [], "more than once"),
        ([DECLARED[1]], ["browser"], "name of an MCP tool grant"),
        ([{"name": "files", "transport": "stdio"}], [], "needs a command"),
        ([{"name": "files", "transport": "stdio", "command": "python3", "args": "x"}], [], "needs a command"),
        ([{"name": "browser"}], [], "needs a url"),
        ([{"name": "browser", "transport": "streamable-http", "url": ""}], [], "needs a url"),
    ],
)
def test_declaration_codex_cannot_be_given_is_refused(declared, grants, message):
    with pytest.raises(AgentSeedRejectedError, match=message):
        servers({"mcp_servers": declared}, grant_names=grants)


@pytest.mark.parametrize("skills_dir", ["skills", "/opt/../etc", "/opt/skills\x00", 7])
def test_skills_dir_must_be_an_absolute_normalized_path(skills_dir):
    with pytest.raises(AgentSeedRejectedError, match="absolute, normalized"):
        task_skills_dir({"skills_dir": skills_dir})


def test_task_servers_and_skills_reach_codex(setup):
    agent, sandbox = setup
    copies = declare(sandbox, {"mcp_servers": DECLARED, "skills_dir": "/opt/task-skills"})
    body = seed().model_dump(mode="json")
    body["tool_accesses"] = [mcp_grant()]
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=body)
        assert created.status_code == 200, created.text
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert result.status_code == 200, result.text
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
    session = sandbox.directory
    runtime = "/tmp/nemo-gym-codex-node-22.19.0-0.144.4"
    relay = [f"{runtime}/node/bin/node", f"{session}/{SSE_BRIDGE_FILE}"]
    config = tomllib.loads(sandbox.files[f"{session}/home/.codex/config.toml"])
    # The grant and the task's own servers, side by side.
    assert config["mcp_servers"] == {
        "gdpval_resources_server": {
            "url": "http://resources.example:7000/mcp",
            "http_headers": {"X-NeMo-Gym-Session-Token": "token-gdpval_resources_server"},
            "required": True,
        },
        "files": {"command": "python3", "args": ["/srv/files.py", "7"], "required": True},
        "browser": {"command": relay[0], "args": [relay[1], "http://mcp:3080/sse"], "required": True},
        "ledger": {"command": relay[0], "args": [relay[1], "http://127.0.0.1:8765/sse"], "required": True},
        "search": {"url": "http://mcp:8000/mcp", "required": True},
    }
    # The relay is in the session directory, and the skills are a copy in the session's CODEX_HOME.
    assert "text/event-stream" in sandbox.files[relay[1]]
    [copy] = copies
    assert copy.endswith(f" sh /opt/task-skills {session}/home/.codex/skills")


def test_task_without_tools_stages_none(setup):
    agent, sandbox = setup
    copies = declare(sandbox, {})
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        assert created.status_code == 200, created.text
        result = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert result.status_code == 200, result.text
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
    config = tomllib.loads(sandbox.files[f"{sandbox.directory}/home/.codex/config.toml"])
    assert "mcp_servers" not in config
    assert copies == []
    assert not any(path.endswith(SSE_BRIDGE_FILE) for path in sandbox.files)


@pytest.mark.parametrize(
    ("task_context", "skills_code", "message"),
    [
        ({"mcp_servers": [{"name": "browser"}]}, 0, "needs a url"),
        ({"skills_dir": "/opt/missing"}, 3, "not a directory the sandbox can list"),
    ],
)
def test_seed_is_refused_and_releases_the_session_without_the_declared_tools(
    setup, task_context, skills_code, message
):
    agent, sandbox = setup
    declare(sandbox, task_context, skills_code=skills_code)
    with TestClient(agent.setup_webserver(), raise_server_exceptions=False) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
    assert created.status_code == 422, created.text
    assert message in created.text
    sandbox.disconnect.assert_awaited()
    sandbox.stop.assert_not_awaited()


def test_environment_server_is_told_codex_takes_task_tools(setup):
    agent, _ = setup
    assert agent.supports_task_tool_context() is True
