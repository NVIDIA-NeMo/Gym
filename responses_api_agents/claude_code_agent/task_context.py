# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Harbor task's own MCP servers and skills directory, as Claude Code configuration."""

import json
from collections.abc import Mapping
from pathlib import PurePosixPath
from shlex import quote
from typing import Any

from pydantic import JsonValue

from nemo_gym.agents import AgentSeedRejectedError
from nemo_gym.sandbox import AsyncSandbox


# Where a Harbor environment server leaves the task's own MCP servers and skills directory in the agent's sandbox.
TASK_CONTEXT_FILE = "/tmp/.nemo-gym/task.json"
# The status with which Claude Code's ``system/init`` event reports an MCP server whose tools the run has.
_CONNECTED = "connected"


async def read_task_context(sandbox: AsyncSandbox) -> dict[str, JsonValue]:
    """The task's own MCP servers and skills directory, from the file a Harbor environment server writes.

    A read that ran and found nothing returns ``{}``. A provider failure raises, because running the task without
    the tools it declares would score a silent zero. A file that is not a JSON object is the task's own error, so
    the seed is refused rather than retried.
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


def task_mcp_servers(task_context: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Claude Code ``mcpServers`` entries for the MCP servers the task itself declares, by name.

    A ``stdio`` server is started by Claude Code in the sandbox. A server with a URL is reached over SSE, the
    transport of a Harbor declaration that names none, or over streamable HTTP when the task says so. Each
    server's tools load with the session rather than through Claude Code's tool search. A declaration that is
    neither is the task's own error, so the seed is refused rather than retried.
    """
    declared = task_context.get("mcp_servers") or []
    if not isinstance(declared, list):
        raise AgentSeedRejectedError(f"{TASK_CONTEXT_FILE}: mcp_servers is not a list")
    servers: dict[str, dict[str, Any]] = {}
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
            servers[name] = {"type": "http" if transport == "streamable-http" else "sse", "url": url}
        else:
            raise AgentSeedRejectedError(f"The task's MCP server {name!r} needs a url")
        # Claude Code otherwise defers MCP tools behind its tool search; the task's own tools are in every request.
        servers[name]["alwaysLoad"] = True
    return servers


def task_skills_dir(task_context: Mapping[str, Any]) -> str | None:
    """The task's skills directory, an absolute sandbox path, or ``None`` when the task declares none."""
    skills_dir = task_context.get("skills_dir")
    if skills_dir is None or skills_dir == "":
        return None
    if (
        not isinstance(skills_dir, str)
        or "\x00" in skills_dir
        or not PurePosixPath(skills_dir).is_absolute()
        or ".." in PurePosixPath(skills_dir).parts
    ):
        raise AgentSeedRejectedError(
            f"The task's skills_dir must be an absolute, normalized sandbox path: {skills_dir!r}"
        )
    return skills_dir


# Copies the directory $1 into the directory $2, which it creates. Exits 3 when $1 is not a directory this user can
# list; a file that cannot be copied fails the copy.
_COPY_SKILLS = (
    'if ! [ -d "$1" ] || ! [ -r "$1" ] || ! [ -x "$1" ]; then exit 3; fi; mkdir -p "$2" && cp -R "$1"/. "$2"/'
)


async def copy_task_skills(sandbox: AsyncSandbox, skills_dir: str, target: str) -> None:
    """Copy the task's skills directory to ``target``, the skills directory of the session's Claude Code config.

    Claude Code discovers the skills there, so the task's own directory stays as the task left it. A path that is
    not a directory the sandbox user can list is the task's or its image's own error: the seed is refused rather
    than run without the skills the task declares.
    """
    command = f"sh -c {quote(_COPY_SKILLS)} sh {quote(skills_dir)} {quote(target)}"
    result = await sandbox.exec(command, cwd="/", timeout_s=120)
    if result.error_type is None and result.return_code == 3:
        raise AgentSeedRejectedError(f"The task's skills_dir is not a directory the sandbox can list: {skills_dir}")
    if result.error_type is not None or result.return_code != 0:
        raise RuntimeError(
            f"The sandbox could not copy the task's skills from {skills_dir}: "
            f"{result.error_type or result.return_code}: {(result.stderr or '')[-2000:]}"
        )


def unconnected_mcp_servers(run_metadata: Mapping[str, Any], names: set[str]) -> list[str]:
    """The servers in ``names`` whose tools the Claude Code run did not have, sorted.

    Claude Code reports each MCP server's status in its ``system/init`` event, after it has waited for the servers
    of ``--mcp-config`` to connect. It runs on without a server that did not connect and exits 0. A run that ended
    before the event reports none, and its own failure says why.
    """
    statuses = run_metadata.get("mcp_servers")
    if statuses is None:
        return []
    return sorted(name for name in names if statuses.get(name) != _CONNECTED)
