# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Harbor task's own MCP servers and skills directory reach Pi."""

import json
import re
from types import SimpleNamespace

import pytest

from nemo_gym.agents import AgentCloseSessionRequest, AgentSeedRejectedError
from responses_api_agents.pi_agent.task_context import TASK_CONTEXT_FILE, task_mcp_servers, task_skills_dir
from responses_api_agents.pi_agent.tests.test_sandbox import (  # noqa: F401  (setup is a fixture)
    activate,
    close_body,
    mcp_grant,
    seed,
    seed_with_tools,
    setup,
    staged,
)


def declare(sandbox, task_context, *, skills_code=0):
    """Make the borrowed sandbox hold ``task_context`` as the task's context file."""
    execute = sandbox.execute

    async def run(command, **kwargs):
        if TASK_CONTEXT_FILE in command:
            return SimpleNamespace(return_code=0, error_type=None, stdout=json.dumps(task_context), stderr="")
        if command.endswith("|| exit 3"):
            # The check of the task's skills directory.
            return SimpleNamespace(return_code=skills_code, error_type=None, stdout="", stderr="")
        return await execute(command, **kwargs)

    sandbox.exec.side_effect = run


def test_task_servers_become_gym_mcp_entries():
    declared = [
        {"name": "files", "transport": "stdio", "command": "python3", "args": ["/srv/files.py", 7]},
        {"name": "browser", "url": "http://mcp:3080/sse"},
        {"name": "search", "transport": "streamable-http", "url": "http://mcp:8000/mcp"},
    ]
    # Each is required: a run without the task's own tools fails instead of being graded.
    common = {"timeout": 120000, "required": True}
    assert task_mcp_servers({"mcp_servers": declared}, timeout_ms=120000) == {
        "files": {"transport": "stdio", "command": "python3", "args": ["/srv/files.py", "7"], **common},
        "browser": {"transport": "sse", "url": "http://mcp:3080/sse", **common},
        "search": {"transport": "streamable-http", "url": "http://mcp:8000/mcp", **common},
    }
    assert task_mcp_servers({}, timeout_ms=1) == {}


@pytest.mark.parametrize(
    ("declared", "grants", "message"),
    [
        ({"name": "files"}, [], "not a list"),
        ([{"url": "http://mcp/sse"}], [], "1 to 62 letters"),
        ([{"name": "my server", "url": "http://mcp/sse"}], [], "1 to 62 letters"),
        ([{"name": "a", "url": "http://mcp/sse"}, {"name": "a", "url": "http://other/sse"}], [], "more than once"),
        ([{"name": "files", "transport": "stdio"}], [], "needs a command"),
        ([{"name": "browser", "transport": "sse"}], [], "needs a url"),
        # gym_mcp.mjs names each tool `<server>_<tool>`: these names could not be told apart in a tool name.
        ([{"name": "web", "url": "http://mcp/sse"}], ["web"], "cannot tell the tools of .*: web$"),
        ([{"name": "web", "url": "http://mcp/sse"}], ["web_search"], "cannot tell the tools of .*: web$"),
        (
            [{"name": "web", "url": "http://mcp/sse"}, {"name": "web_search", "url": "http://mcp/sse"}],
            [],
            "cannot tell the tools of .*: web, web_search$",
        ),
    ],
)
def test_declaration_pi_cannot_be_given_is_refused(declared, grants, message):
    with pytest.raises(AgentSeedRejectedError, match=message):
        task_mcp_servers({"mcp_servers": declared}, timeout_ms=1, grant_names=grants)


@pytest.mark.parametrize("skills_dir", ["skills", "/app/../etc", 7])
def test_skills_dir_must_be_an_absolute_normalized_path(skills_dir):
    with pytest.raises(AgentSeedRejectedError, match="absolute, normalized sandbox path"):
        task_skills_dir({"skills_dir": skills_dir})
    assert task_skills_dir({}) is None
    assert task_skills_dir({"skills_dir": "/app/skills"}) == "/app/skills"


async def test_task_servers_and_skills_reach_pi(setup):
    agent, sandbox = setup
    agent.config.sandbox_mcp_timeout_seconds = 120
    declare(
        sandbox,
        {"mcp_servers": [{"name": "browser", "url": "http://mcp:3080/sse"}], "skills_dir": "/opt/task skills"},
    )
    request, session_id, task = await activate(agent, sandbox, seed_with_tools(mcp_grant("resources")))
    response = await task
    assert response.status == "completed"
    payload = staged(sandbox)
    command = payload["command"]
    # Pi discovers no skills; the task's own directory is the one it is told to load.
    assert command[command.index("--no-skills") : command.index("--no-skills") + 5] == [
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--skill",
        "/opt/task skills",
    ]
    assert f"{sandbox.directory}/gym_mcp.mjs" in command
    servers = json.loads(sandbox.files[f"{sandbox.directory}/mcp-servers.json"])
    # The task's own server joins the session's grant.
    assert list(servers) == ["resources", "browser"]
    assert servers["browser"] == {
        "transport": "sse",
        "url": "http://mcp:3080/sse",
        "timeout": 120000,
        "required": True,
    }
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))


async def test_task_without_tools_stages_none(setup):
    agent, sandbox = setup
    request, session_id, task = await activate(agent, sandbox)
    await task
    command = staged(sandbox)["command"]
    assert "--skill" not in command
    assert not any(path.endswith(("gym_mcp.mjs", "mcp-servers.json")) for path in [*command, *sandbox.files])
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))


@pytest.mark.parametrize(
    ("task_context", "skills_code", "error", "message"),
    [
        ({"skills_dir": "/opt/skills"}, 3, AgentSeedRejectedError, "not a directory the sandbox can list"),
        ({"skills_dir": "/opt/skills"}, 1, RuntimeError, "could not check the task's skills"),
        ({"mcp_servers": [{"name": "browser"}]}, 0, AgentSeedRejectedError, "needs a url"),
        ({"mcp_servers": [{"name": "resources", "url": "http://mcp/sse"}]}, 0, AgentSeedRejectedError, "cannot tell"),
        ([], 0, AgentSeedRejectedError, "not a JSON object"),
    ],
)
async def test_seed_fails_and_releases_the_session_without_the_declared_tools(
    setup, task_context, skills_code, error, message
):
    agent, sandbox = setup
    declare(sandbox, task_context, skills_code=skills_code)
    with pytest.raises(error, match=message):
        await agent._seed_agent_session_state(seed_with_tools(mcp_grant("resources")))
    sandbox.disconnect.assert_awaited_once()


async def test_run_without_a_task_server_fails_with_its_cause(setup):
    # gym_mcp.mjs exits 78 before any model call when a required server does not connect.
    agent, sandbox = setup
    declare(sandbox, {"mcp_servers": [{"name": "browser", "url": "http://mcp:3080/sse"}]})
    sandbox.result["return_code"] = 78
    cause = "browser: Gym MCP event stream: ECONNREFUSED at http://mcp:3080"
    sandbox.events = json.dumps([0.0, {"type": "ng_gym_mcp_setup_failed", "error": cause}])
    request, session_id, task = await activate(agent, sandbox, seed())
    with pytest.raises(RuntimeError, match=f"Required Gym MCP tools could not be initialized: {re.escape(cause)}"):
        await task
    await agent.close_agent_session(request, AgentCloseSessionRequest(**close_body(session_id)))


def test_environment_server_is_told_pi_takes_task_tools(setup):
    agent, _ = setup
    assert agent.supports_task_tool_context() is True
