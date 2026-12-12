# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Harbor task's own MCP servers and skills directory reach Claude Code."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from nemo_gym.agents import AgentSeedRejectedError
from responses_api_agents.claude_code_agent import app
from responses_api_agents.claude_code_agent import sandbox as adapter
from responses_api_agents.claude_code_agent.parsing import parse_stream_json
from responses_api_agents.claude_code_agent.task_context import (
    TASK_CONTEXT_FILE,
    task_mcp_servers,
    task_skills_dir,
    unconnected_mcp_servers,
)
from responses_api_agents.claude_code_agent.tests.test_sandbox import agent, result, seed
from responses_api_agents.claude_code_agent.tests.test_task_container_sessions import RESULT, launch, sandbox_session


def init_event(**statuses):
    """The ``system/init`` event of a run whose MCP servers have ``statuses``."""
    servers = [{"name": name, "status": status} for name, status in statuses.items()]
    return json.dumps({"type": "system", "subtype": "init", "mcp_servers": servers})


def test_task_servers_become_claude_code_entries():
    declared = [
        {"name": "files", "transport": "stdio", "command": "python3", "args": ["/srv/files.py", 7]},
        {"name": "browser", "transport": "sse", "url": "http://mcp:3080/sse"},
        {"name": "search", "transport": "streamable-http", "url": "http://mcp:8000/mcp"},
    ]
    assert task_mcp_servers({"mcp_servers": declared}) == {
        "files": {"type": "stdio", "command": "python3", "args": ["/srv/files.py", "7"], "alwaysLoad": True},
        "browser": {"type": "sse", "url": "http://mcp:3080/sse", "alwaysLoad": True},
        "search": {"type": "http", "url": "http://mcp:8000/mcp", "alwaysLoad": True},
    }
    assert task_mcp_servers({}) == {}


@pytest.mark.parametrize(
    ("declared", "message"),
    [
        ({"name": "files"}, "not a list"),
        ([{"url": "http://mcp/sse"}], "without a name"),
        ([{"name": "a", "url": "http://mcp/sse"}, {"name": "a", "url": "http://other/sse"}], "more than once"),
        ([{"name": "files", "transport": "stdio"}], "needs a command"),
        ([{"name": "browser", "transport": "sse"}], "needs a url"),
    ],
)
def test_declaration_claude_code_cannot_be_given_is_refused(declared, message):
    with pytest.raises(AgentSeedRejectedError, match=message):
        task_mcp_servers({"mcp_servers": declared})


@pytest.mark.parametrize("skills_dir", ["skills", "/app/../etc", 7])
def test_skills_dir_must_be_an_absolute_normalized_path(skills_dir):
    with pytest.raises(AgentSeedRejectedError, match="absolute, normalized sandbox path"):
        task_skills_dir({"skills_dir": skills_dir})
    assert task_skills_dir({}) is None
    assert task_skills_dir({"skills_dir": "/app/skills"}) == "/app/skills"


def seeded(monkeypatch, task_context, *, copy_code=0):
    """A borrowed sandbox whose task context file holds ``task_context``, and the seed's close."""

    async def run(command, **kwargs):
        if TASK_CONTEXT_FILE in command:
            return result(json.dumps(task_context) if task_context is not None else "")
        return result(code=copy_code) if "cp -R" in command else result()

    remote = SimpleNamespace(sandbox_id="sandbox-actual", exec=AsyncMock(side_effect=run), upload=AsyncMock())
    monkeypatch.setattr(app.AsyncSandbox, "connect", AsyncMock(return_value=remote))
    monkeypatch.setattr(app, "create_provider", lambda config: object())
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())
    close = AsyncMock()
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "close", close)
    return remote, close


@pytest.mark.asyncio
async def test_seed_reads_the_task_servers_and_copies_the_task_skills(monkeypatch):
    task_context = {"mcp_servers": [{"name": "browser", "url": "http://mcp:3080/sse"}], "skills_dir": "/app/my skills"}
    remote, _ = seeded(monkeypatch, task_context)
    state = await agent()._seed_agent_session_state(seed())
    assert state.task_mcp_servers == {"browser": {"type": "sse", "url": "http://mcp:3080/sse", "alwaysLoad": True}}
    assert state.task_skills is True
    copy = next(call.args[0] for call in remote.exec.await_args_list if "cp -R" in call.args[0])
    # The copy lands where Claude Code discovers skills: the skills directory of the session's own config.
    assert copy.endswith(f" sh '/app/my skills' {state.session.session_dir}/config/skills")


@pytest.mark.asyncio
async def test_seed_of_a_task_without_tools_stages_none(monkeypatch):
    remote, _ = seeded(monkeypatch, None)
    state = await agent()._seed_agent_session_state(seed())
    assert state.task_mcp_servers == {}
    assert state.task_skills is False
    assert all("cp -R" not in call.args[0] for call in remote.exec.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task_context", "copy_code", "error", "message"),
    [
        ({"skills_dir": "/app/skills"}, 3, AgentSeedRejectedError, "not a directory the sandbox can list"),
        ({"skills_dir": "/app/skills"}, 1, RuntimeError, "could not copy the task's skills"),
        ({"mcp_servers": [{"name": "browser"}]}, 0, AgentSeedRejectedError, "needs a url"),
        ([], 0, AgentSeedRejectedError, "not a JSON object"),
    ],
)
async def test_seed_fails_and_releases_the_session_without_the_declared_tools(
    monkeypatch, task_context, copy_code, error, message
):
    _, close = seeded(monkeypatch, task_context, copy_code=copy_code)
    with pytest.raises(error, match=message):
        await agent()._seed_agent_session_state(seed())
    close.assert_awaited_once()


@pytest.mark.asyncio
async def test_task_servers_and_skills_reach_the_launch(monkeypatch, tmp_path):
    configured = tmp_path / "mcp.json"
    configured.write_text(json.dumps({"mcpServers": {"browser": {"type": "http", "url": "http://configured/mcp"}}}))
    state = sandbox_session()
    state.task_mcp_servers = {
        "browser": {"type": "sse", "url": "http://mcp:3080/sse"},
        "files": {"type": "stdio", "command": "python3", "args": []},
    }
    state.task_skills = True
    events = init_event(browser="connected", files="connected") + "\n" + RESULT
    payload, response = await launch(monkeypatch, agent(mcp_config=str(configured)), result=events, state=state)
    # A configured server keeps its name; the task's other servers join it.
    assert payload["mcp_config"] == {
        "mcpServers": {
            "browser": {"type": "http", "url": "http://configured/mcp"},
            "files": {"type": "stdio", "command": "python3", "args": []},
        }
    }
    command = payload["command"]
    assert command[command.index("--mcp-config") + 1] == "/tmp/session/mcp.json"
    # Claude Code discovers the copied skills only without --bare.
    assert "--bare" not in command
    assert response.status == "completed"


@pytest.mark.asyncio
async def test_launch_without_task_tools_passes_no_mcp_config(monkeypatch):
    payload, _ = await launch(monkeypatch, agent())
    assert payload["mcp_config"] is None
    assert "--mcp-config" not in payload["command"]
    assert "--bare" in payload["command"]


@pytest.mark.asyncio
@pytest.mark.parametrize("events", [init_event(browser="failed"), init_event()])
async def test_run_without_a_task_server_fails_instead_of_being_graded(monkeypatch, events):
    # Claude Code exits 0 without a server that did not connect, or that it skipped when it validated the file.
    state = sandbox_session()
    state.task_mcp_servers = {"browser": {"type": "sse", "url": "http://mcp:3080/sse"}}
    with pytest.raises(HTTPException, match="did not connect in the Claude Code run: browser") as raised:
        await launch(monkeypatch, agent(), result=events + "\n" + RESULT, state=state)
    assert raised.value.status_code == 502


def test_init_event_states_each_server_status():
    events = init_event(browser="connected", files="failed") + "\n" + RESULT
    _, metadata = parse_stream_json(events)
    assert metadata["mcp_servers"] == {"browser": "connected", "files": "failed"}
    assert unconnected_mcp_servers(metadata, {"browser", "files"}) == ["files"]
    # A run that ended before the event states no server status; its own failure says why.
    _, metadata = parse_stream_json(RESULT)
    assert "mcp_servers" not in metadata
    assert unconnected_mcp_servers(metadata, {"browser"}) == []


def test_environment_server_is_told_claude_code_takes_task_tools():
    assert agent().supports_task_tool_context() is True
