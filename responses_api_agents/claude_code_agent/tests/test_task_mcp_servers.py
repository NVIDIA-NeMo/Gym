# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Harbor task's own MCP servers reach Claude Code in a borrowed task sandbox."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_gym.agents import AgentSeedRejectedError
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming, NgFailureEvent
from responses_api_agents.claude_code_agent import app
from responses_api_agents.claude_code_agent import sandbox as adapter
from responses_api_agents.claude_code_agent.task_context import (
    TASK_CONTEXT_FILE,
    task_mcp_servers,
    unconnected_servers,
)
from responses_api_agents.claude_code_agent.tests.test_sandbox import agent, result, seed


TASK_SERVER = {"name": "app-tools", "transport": "streamable-http", "url": "http://127.0.0.1:18765/mcp"}


def test_the_harness_declares_it_takes_the_tasks_own_tools():
    assert agent().supports_task_tool_context() is True


@pytest.mark.parametrize(
    "declared,entry",
    [
        (TASK_SERVER, {"type": "http", "url": "http://127.0.0.1:18765/mcp"}),
        (
            {"name": "app-tools", "url": "http://127.0.0.1:18765/mcp"},
            {"type": "http", "url": "http://127.0.0.1:18765/mcp"},
        ),
        (
            {"name": "app-tools", "transport": "sse", "url": "http://127.0.0.1:18765/sse"},
            {"type": "sse", "url": "http://127.0.0.1:18765/sse"},
        ),
        (
            {"name": "app-tools", "transport": "stdio", "command": "tools", "args": ["--port", 1]},
            {"type": "stdio", "command": "tools", "args": ["--port", "1"]},
        ),
    ],
)
def test_each_declared_transport_becomes_a_claude_code_entry(declared, entry):
    assert task_mcp_servers({"mcp_servers": [declared]}) == {"app-tools": entry}


@pytest.mark.parametrize(
    "context,message",
    [
        ({"mcp_servers": [{"url": "http://x/mcp"}]}, "without a name"),
        ({"mcp_servers": [TASK_SERVER, TASK_SERVER]}, "more than once"),
        ({"mcp_servers": [{"name": "app-tools"}]}, "needs a url"),
        ({"mcp_servers": [{"name": "app-tools", "transport": "stdio"}]}, "needs a command"),
        ({"mcp_servers": {"app-tools": TASK_SERVER}}, "not a list"),
        ({"mcp_servers": [], "skills_dir": "/skills"}, "skills directory"),
    ],
)
def test_a_declaration_claude_code_cannot_run_is_refused(context, message):
    with pytest.raises(AgentSeedRejectedError, match=message):
        task_mcp_servers(context)


def _sandbox(monkeypatch, task_context):
    """A borrowed or owned sandbox whose task.json holds ``task_context``; every other command succeeds."""

    async def execute(command, **kwargs):
        return result(json.dumps(task_context) if TASK_CONTEXT_FILE in command else "")

    remote = SimpleNamespace(
        sandbox_id="sandbox-actual", exec=AsyncMock(side_effect=execute), upload=AsyncMock(), start=AsyncMock()
    )
    constructor = MagicMock(return_value=remote)
    constructor.connect = AsyncMock(return_value=remote)
    monkeypatch.setattr(app, "AsyncSandbox", constructor)
    monkeypatch.setattr(app, "create_provider", lambda config: SimpleNamespace(name="local", aclose=AsyncMock()))
    monkeypatch.setattr(app, "install_sandbox_runtime", AsyncMock())
    return remote


@pytest.mark.asyncio
async def test_a_borrowed_sandbox_session_reads_the_tasks_servers_at_seed(monkeypatch):
    _sandbox(monkeypatch, {"mcp_servers": [TASK_SERVER], "skills_dir": None})
    state = await agent()._seed_agent_session_state(seed(borrowed=True))
    assert state.task_mcp_servers == {"app-tools": {"type": "http", "url": "http://127.0.0.1:18765/mcp"}}


@pytest.mark.asyncio
async def test_an_owned_sandbox_session_reads_no_task_file(monkeypatch):
    remote = _sandbox(monkeypatch, {"mcp_servers": [TASK_SERVER]})
    state = await agent(sandbox_provider="sandbox", sandbox_config={"workdir": "/app"})._seed_agent_session_state(
        seed(borrowed=False)
    )
    assert state.task_mcp_servers == {}
    assert not any(TASK_CONTEXT_FILE in call.args[0] for call in remote.exec.await_args_list)


@pytest.mark.asyncio
async def test_a_task_server_named_like_a_configured_one_is_refused(monkeypatch, tmp_path):
    static = tmp_path / "mcp.json"
    static.write_text(json.dumps({"mcpServers": {"app-tools": {"type": "http", "url": "http://other/mcp"}}}))
    _sandbox(monkeypatch, {"mcp_servers": [TASK_SERVER]})
    close = AsyncMock()
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "close", close)
    install = AsyncMock()
    monkeypatch.setattr(app, "install_sandbox_runtime", install)
    with pytest.raises(AgentSeedRejectedError, match="collide with the configured mcp_config: app-tools"):
        await agent(mcp_config=str(static))._seed_agent_session_state(seed(borrowed=True))
    # The refused session is released, and no runtime was uploaded for it.
    close.assert_awaited_once()
    install.assert_not_awaited()


def _state(task_servers):
    return adapter.ClaudeCodeSandboxSession(
        request=seed(),
        runtime="/runtime",
        sandbox_id="sandbox-actual",
        session=SimpleNamespace(
            session_dir="/tmp/session",
            workdir="/app",
            cleanup={"timed_out": False, "return_code": 0, "cleanup_confirmed": True},
            artifacts=None,
            expired=False,
        ),
        task_mcp_servers=task_servers,
    )


def _events(*mcp_servers):
    return "\n".join(
        map(
            json.dumps,
            [
                {"type": "system", "subtype": "init", "mcp_servers": list(mcp_servers)},
                {"type": "assistant", "message": {"id": "served", "content": [{"type": "text", "text": "done"}]}},
                {"type": "result", "subtype": "success", "is_error": False, "usage": {"input_tokens": 1}},
            ],
        )
    )


BODY = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Question"}])


@pytest.mark.asyncio
async def test_the_cli_gets_the_configured_and_the_tasks_servers(monkeypatch, tmp_path):
    static = tmp_path / "mcp.json"
    static.write_text(json.dumps({"mcpServers": {"search": {"type": "http", "url": "http://search/mcp"}}}))
    instance = agent(mcp_config=str(static), anthropic_base_url="https://model.example")
    entry = {"type": "http", "url": "http://127.0.0.1:18765/mcp"}
    execute = AsyncMock(
        return_value=adapter.ClaudeCodeArtifacts(
            _events({"name": "search", "status": "connected"}, {"name": "app-tools", "status": "connected"})
        )
    )
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    response = await instance._sandbox_response(_state({"app-tools": entry}), BODY, prompt="Question", system=None)
    payload = execute.await_args.args[0]
    assert payload["mcp_config"] == {
        "mcpServers": {"search": {"type": "http", "url": "http://search/mcp"}, "app-tools": entry}
    }
    flag = payload["command"].index("--mcp-config")
    assert payload["command"][flag + 1] == "/tmp/session/mcp.json"
    assert response.status == "completed"
    # The configured file is read once and cached; a session's servers never leak into it.
    assert instance._get_static_mcp_config() == {
        "mcpServers": {"search": {"type": "http", "url": "http://search/mcp"}}
    }


@pytest.mark.asyncio
async def test_a_session_without_servers_passes_no_mcp_config(monkeypatch):
    execute = AsyncMock(return_value=adapter.ClaudeCodeArtifacts(_events()))
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    await agent(anthropic_base_url="https://model.example")._sandbox_response(
        _state({}), BODY, prompt="Question", system=None
    )
    payload = execute.await_args.args[0]
    assert payload["mcp_config"] is None
    assert "--mcp-config" not in payload["command"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reported", [[{"name": "app-tools", "status": "failed"}], [{"name": "app-tools", "status": "needs-auth"}], []]
)
async def test_a_run_without_the_tasks_tools_is_a_harness_failure_not_a_score(monkeypatch, reported):
    execute = AsyncMock(return_value=adapter.ClaudeCodeArtifacts(_events(*reported)))
    monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", execute)
    with pytest.raises(NgFailureEvent, match="did not connect the task's MCP servers: app-tools"):
        await agent(anthropic_base_url="https://model.example")._sandbox_response(
            _state({"app-tools": {"type": "http", "url": "http://127.0.0.1:18765/mcp"}}),
            BODY,
            prompt="Question",
            system=None,
        )


def test_a_pending_server_or_a_run_without_an_init_event_reports_nothing():
    assert unconnected_servers(_events({"name": "app-tools", "status": "pending"}), ["app-tools"]) == []
    assert unconnected_servers('{"type": "result", "subtype": "success"}', ["app-tools"]) == []
