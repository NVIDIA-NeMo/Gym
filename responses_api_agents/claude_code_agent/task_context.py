# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Harbor task's own MCP servers, as Claude Code ``--mcp-config`` entries."""

import json
from collections.abc import Mapping
from shlex import quote

from pydantic import JsonValue

from nemo_gym.agents import AgentSeedRejectedError
from nemo_gym.sandbox import AsyncSandbox


# Where a Harbor environment server leaves the task's own MCP servers and skills directory in the agent's sandbox.
TASK_CONTEXT_FILE = "/tmp/.nemo-gym/task.json"

# The statuses Claude Code's `init` event gives a server it could not connect. A `pending` server can still connect.
_UNCONNECTED = {"failed", "needs-auth"}


async def read_task_context(sandbox: AsyncSandbox) -> dict[str, JsonValue]:
    """The task's own tool declarations, from the file a Harbor environment server writes.

    A read that ran and found nothing returns ``{}``. A provider failure raises, because running the task without the
    tools it declares would score a silent zero. A file that is not a JSON object is the task's own error, so the seed
    is refused rather than retried.
    """
    path = quote(TASK_CONTEXT_FILE)
    # A file that exists but cannot be read fails the read instead of passing for an absent one.
    result = await sandbox.exec(f"if [ -e {path} ]; then cat {path}; fi", cwd="/", timeout_s=30)
    if result.error_type is not None or result.return_code != 0:
        raise RuntimeError(
            f"The sandbox could not read {TASK_CONTEXT_FILE}: {result.error_type or result.return_code}"
        )
    text = (result.stdout or "").strip()
    if not text:
        return {}
    try:
        context = json.loads(text)
    except json.JSONDecodeError as error:
        raise AgentSeedRejectedError(f"{TASK_CONTEXT_FILE} is not JSON") from error
    if not isinstance(context, dict):
        raise AgentSeedRejectedError(f"{TASK_CONTEXT_FILE} is not a JSON object")
    return context


def task_mcp_servers(task_context: Mapping[str, JsonValue]) -> dict[str, dict[str, JsonValue]]:
    """Claude Code ``mcpServers`` entries for the MCP servers the task declares, by name.

    A server with a URL is reached over streamable HTTP, or over SSE when the task says so; a ``stdio`` server is
    started by Claude Code in the sandbox. Claude Code does not load a task's skills directory, so a task that
    declares one is refused rather than run without it. A declaration that is none of these is the task's own error.
    """
    if task_context.get("skills_dir"):
        raise AgentSeedRejectedError("Claude Code does not load a task's skills directory")
    declared = task_context.get("mcp_servers") or []
    if not isinstance(declared, list):
        raise AgentSeedRejectedError(f"{TASK_CONTEXT_FILE}: mcp_servers is not a list")
    servers: dict[str, dict[str, JsonValue]] = {}
    for server in declared:
        name = server.get("name") if isinstance(server, Mapping) else None
        if not isinstance(name, str) or not name:
            raise AgentSeedRejectedError("The task declares an MCP server without a name")
        if name in servers:
            raise AgentSeedRejectedError(f"The task declares the MCP server {name!r} more than once")
        url, command, args = server.get("url"), server.get("command"), server.get("args") or []
        transport = server.get("transport")
        if transport == "stdio":
            if not isinstance(command, str) or not command or not isinstance(args, list):
                raise AgentSeedRejectedError(
                    f"The task's stdio MCP server {name!r} needs a command and a list of args"
                )
            servers[name] = {"type": "stdio", "command": command, "args": [str(arg) for arg in args]}
        elif isinstance(url, str) and url:
            servers[name] = {"type": "sse" if transport == "sse" else "http", "url": url}
        else:
            raise AgentSeedRejectedError(f"The task's MCP server {name!r} needs a url")
    return servers


def unconnected_servers(events: str, names: list[str]) -> list[str]:
    """Of ``names``, the servers Claude Code's ``init`` event reports it could not connect, or does not list.

    ``events`` is the run's ``stream-json`` output. A run with no ``init`` event reports nothing here: it made no
    model call, and its own failure explains it.
    """
    for line in events.split("\n"):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("type") != "system" or event.get("subtype") != "init":
            continue
        reported = event.get("mcp_servers")
        statuses = {
            server.get("name"): server.get("status")
            for server in (reported if isinstance(reported, list) else [])
            if isinstance(server, dict)
        }
        return [name for name in names if name not in statuses or statuses[name] in _UNCONNECTED]
    return []
