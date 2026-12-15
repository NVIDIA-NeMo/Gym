# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a task itself declares for its agent: its own MCP servers and its skills directory.

A Harbor environment server writes both to a file in the task sandbox it lends. Codex gets the MCP servers as
``mcp_servers`` entries of its config.toml and the skills as a copy in its ``CODEX_HOME``.
"""

import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import PurePosixPath
from shlex import quote
from typing import Any

from nemo_gym.agents import AgentSeedRejectedError
from nemo_gym.sandbox import AsyncSandbox


# Where a Harbor environment server leaves the task's own MCP servers and skills directory in the agent's sandbox.
TASK_CONTEXT_FILE = "/tmp/.nemo-gym/task.json"
# The relay that serves a task's SSE MCP server to Codex over stdio, beside this module and in the session directory.
SSE_BRIDGE_FILE = "mcp_sse_bridge.mjs"
# Copies the directory $1 into the directory $2, which it creates. Exits 3 when $1 is not a directory this user can
# list; a file that cannot be copied fails the copy.
_COPY_SKILLS = (
    'if ! [ -d "$1" ] || ! [ -r "$1" ] || ! [ -x "$1" ]; then exit 3; fi; mkdir -p "$2" && cp -R "$1"/. "$2"/'
)


async def read_task_context(sandbox: AsyncSandbox) -> dict[str, Any]:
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


def task_mcp_servers(
    task_context: Mapping[str, Any],
    *,
    accepts_name: Callable[[str], bool],
    sse_bridge_command: list[str],
    tool_timeout_seconds: float | None = None,
    grant_names: Iterable[str] = (),
) -> dict[str, dict[str, Any]]:
    """config.toml ``mcp_servers`` entries for the MCP servers the task itself declares, by name.

    Codex starts a ``stdio`` server in the sandbox and connects to a streamable HTTP URL itself. It has no SSE
    client, so a server with a URL and any other transport, SSE being the transport of a Harbor declaration that
    names none, is started as ``sse_bridge_command`` followed by the URL: a stdio relay to that server. Each server
    is required: Codex fails the activation before its first model call when one does not connect, so a run without
    the task's own tools fails instead of being graded. A declaration Codex cannot be given is the task's own error,
    so the seed is refused rather than retried. That includes a name ``accepts_name`` refuses and one equal to a
    name in ``grant_names``, the session's MCP tool grants.
    """
    declared = task_context.get("mcp_servers") or []
    if not isinstance(declared, list):
        raise AgentSeedRejectedError(f"{TASK_CONTEXT_FILE}: mcp_servers is not a list")
    taken = set(grant_names)
    servers: dict[str, dict[str, Any]] = {}
    for server in declared:
        name = server.get("name") if isinstance(server, Mapping) else None
        if not isinstance(name, str) or not accepts_name(name):
            raise AgentSeedRejectedError(f"Codex cannot name the task's MCP server {name!r}")
        if name in servers:
            raise AgentSeedRejectedError(f"The task declares the MCP server {name!r} more than once")
        if name in taken:
            raise AgentSeedRejectedError(f"The task's MCP server {name!r} has the name of an MCP tool grant")
        url, command, args = server.get("url"), server.get("command"), server.get("args") or []
        transport = server.get("transport")
        if transport == "stdio":
            if not isinstance(command, str) or not command or not isinstance(args, list):
                raise AgentSeedRejectedError(
                    f"The task's stdio MCP server {name!r} needs a command and a list of args"
                )
            entry: dict[str, Any] = {"command": command, "args": [str(arg) for arg in args]}
        elif not isinstance(url, str) or not url:
            raise AgentSeedRejectedError(f"The task's MCP server {name!r} needs a url")
        elif transport == "streamable-http":
            entry = {"url": url}
        else:
            entry = {"command": sse_bridge_command[0], "args": [*sse_bridge_command[1:], url]}
        entry["required"] = True
        if tool_timeout_seconds is not None:
            entry["tool_timeout_sec"] = float(tool_timeout_seconds)
        servers[name] = entry
    return servers


def needs_sse_bridge(servers: Mapping[str, Mapping[str, Any]], sse_bridge_command: list[str]) -> bool:
    """Whether one of ``servers``, as ``task_mcp_servers`` returns them, is started as the SSE relay."""
    return any(
        server.get("command") == sse_bridge_command[0]
        and server.get("args", [])[: len(sse_bridge_command) - 1] == sse_bridge_command[1:]
        for server in servers.values()
    )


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


async def copy_task_skills(sandbox: AsyncSandbox, skills_dir: str, target: str) -> None:
    """Copy the task's skills directory to ``target``, the skills directory of the session's ``CODEX_HOME``.

    Codex discovers the skills there, so the task's own directory stays as the task left it. A path that is not a
    directory the sandbox user can list is the task's or its image's own error: the seed is refused rather than
    run without the skills the task declares.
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
