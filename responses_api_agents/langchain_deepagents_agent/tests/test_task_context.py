# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Harbor task's own MCP servers and skills directory, as the sandbox runner receives them."""

import json
from types import SimpleNamespace

import pytest

from nemo_gym.agents import AgentSeedRejectedError
from responses_api_agents.langchain_deepagents_agent.task_context import (
    TASK_CONTEXT_FILE,
    read_task_context,
    task_mcp_servers,
    task_skills_dir,
)
from responses_api_agents.langchain_deepagents_agent.tests.test_sandbox_agent import _agent


class _Sandbox:
    """Answers each command with the next result and records the commands."""

    def __init__(self, *results: SimpleNamespace) -> None:
        self.results = list(results)
        self.commands: list[str] = []

    async def exec(self, command: str, **kwargs) -> SimpleNamespace:
        self.commands.append(command)
        return self.results.pop(0)


def _result(return_code: int = 0, stdout: str = "", error_type: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(return_code=return_code, error_type=error_type, stdout=stdout, stderr="")


def test_task_servers_become_runner_entries():
    declared = [
        {"name": "files", "transport": "stdio", "command": "python3", "args": ["/srv/files.py", 7]},
        {"name": "browser", "url": "http://mcp:3080/sse"},
        {"name": "ledger", "transport": "sse", "url": "http://127.0.0.1:8765/sse"},
        {"name": "search", "transport": "streamable-http", "url": "http://mcp:8000/mcp"},
    ]
    assert task_mcp_servers({"mcp_servers": declared}) == [
        {"name": "files", "transport": "stdio", "command": "python3", "args": ["/srv/files.py", "7"]},
        # A Harbor declaration that names no transport is reached over SSE.
        {"name": "browser", "transport": "sse", "url": "http://mcp:3080/sse"},
        {"name": "ledger", "transport": "sse", "url": "http://127.0.0.1:8765/sse"},
        {"name": "search", "transport": "streamable-http", "url": "http://mcp:8000/mcp"},
    ]
    assert task_mcp_servers({}) == [] and task_mcp_servers({"mcp_servers": None}) == []


@pytest.mark.parametrize(
    ("declared", "reason"),
    [
        ("files", "mcp_servers is not a list"),
        (["files"], "needs the name"),
        ([{"name": "has space", "url": "http://mcp/sse"}], "needs the name"),
        ([{"name": "x" * 63, "url": "http://mcp/sse"}], "needs the name"),
        ([{"name": "files", "url": "http://a/sse"}, {"name": "files", "url": "http://b/sse"}], "more than once"),
        ([{"name": "files", "transport": "stdio"}], "needs a command"),
        ([{"name": "files", "transport": "stdio", "command": "python3", "args": "x"}], "needs a command"),
        ([{"name": "files", "transport": "sse"}], "needs a url"),
    ],
)
def test_a_declaration_the_runner_cannot_be_given_refuses_the_seed(declared, reason):
    with pytest.raises(AgentSeedRejectedError, match=reason):
        task_mcp_servers({"mcp_servers": declared})


async def test_the_task_context_is_read_from_the_file_harbor_writes():
    context = {"mcp_servers": [], "skills_dir": "/opt/skills"}
    sandbox = _Sandbox(_result(stdout=json.dumps(context)))
    assert await read_task_context(sandbox) == context
    assert TASK_CONTEXT_FILE in sandbox.commands[0]
    # No file, as in a sandbox no Harbor environment server prepared, is a task that declares nothing.
    assert await read_task_context(_Sandbox(_result())) == {}
    for stdout in ("not json", "[1]"):
        with pytest.raises(AgentSeedRejectedError):
            await read_task_context(_Sandbox(_result(stdout=stdout)))
    # A read that did not run is retried rather than taken for a task without tools.
    with pytest.raises(RuntimeError, match="could not read"):
        await read_task_context(_Sandbox(_result(error_type="timeout")))


async def test_the_skills_directory_must_be_one_the_sandbox_can_list():
    sandbox = _Sandbox(_result())
    assert await task_skills_dir(sandbox, {"skills_dir": "/opt/task skills"}) == "/opt/task skills"
    assert "'/opt/task skills'" in sandbox.commands[0]
    assert await task_skills_dir(_Sandbox(), {}) is None
    assert await task_skills_dir(_Sandbox(), {"skills_dir": ""}) is None
    for skills_dir in ("skills", "/opt/../etc", 7):
        with pytest.raises(AgentSeedRejectedError, match="absolute, normalized"):
            await task_skills_dir(_Sandbox(), {"skills_dir": skills_dir})
    with pytest.raises(AgentSeedRejectedError, match="not a directory"):
        await task_skills_dir(_Sandbox(_result(return_code=1)), {"skills_dir": "/opt/skills"})
    with pytest.raises(RuntimeError, match="could not check"):
        await task_skills_dir(_Sandbox(_result(error_type="timeout")), {"skills_dir": "/opt/skills"})


def test_only_the_sandbox_profile_takes_a_task_with_its_own_tools():
    assert _agent().supports_task_tool_context() is True
    assert _agent(tool_profile="tavily_search", tavily_api_key="key").supports_task_tool_context() is False
