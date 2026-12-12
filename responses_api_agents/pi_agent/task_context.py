# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Harbor task's own MCP servers and skills directory, as Pi configuration."""

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath
from shlex import quote
from typing import Any

from pydantic import JsonValue

from nemo_gym.agents import AgentSeedRejectedError
from nemo_gym.sandbox import AsyncSandbox


# Where a Harbor environment server leaves the task's own MCP servers and skills directory in the agent's sandbox.
TASK_CONTEXT_FILE = "/tmp/.nemo-gym/task.json"
# gym_mcp.mjs names each tool `<server>_<tool>` in at most 64 characters, of which a tool name takes at least two.
_SERVER_NAME = re.compile(r"[A-Za-z0-9_-]{1,62}")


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


def task_mcp_servers(
    task_context: Mapping[str, Any], *, timeout_ms: int, grant_names: Iterable[str] = ()
) -> dict[str, dict[str, Any]]:
    """gym_mcp.mjs entries for the MCP servers the task itself declares, by name.

    A ``stdio`` server is started by gym_mcp.mjs in the sandbox. A server with a URL is reached over SSE, the
    transport of a Harbor declaration that names none, or over streamable HTTP when the task says so. Each server
    is required: a run without the task's own tools fails instead of being graded. A declaration Pi cannot be
    given is the task's own error, so the seed is refused rather than retried. That includes a name that
    gym_mcp.mjs cannot tell from another server's in a tool name: one equal to a name in ``grant_names``, the
    session's MCP tool grants, or one that differs from another server's by a ``_<suffix>``.
    """
    declared = task_context.get("mcp_servers") or []
    if not isinstance(declared, list):
        raise AgentSeedRejectedError(f"{TASK_CONTEXT_FILE}: mcp_servers is not a list")
    servers: dict[str, dict[str, Any]] = {}
    for server in declared:
        name = server.get("name") if isinstance(server, Mapping) else None
        if not isinstance(name, str) or not _SERVER_NAME.fullmatch(name):
            raise AgentSeedRejectedError(
                f"Pi needs the name of a task's MCP server to be 1 to 62 letters, digits, '-' and '_': {name!r}"
            )
        if name in servers:
            raise AgentSeedRejectedError(f"The task declares the MCP server {name!r} more than once")
        url, command, args = server.get("url"), server.get("command"), server.get("args") or []
        transport = server.get("transport")
        if transport == "stdio":
            if not isinstance(command, str) or not command or not isinstance(args, list):
                raise AgentSeedRejectedError(
                    f"The task's stdio MCP server {name!r} needs a command and a list of args"
                )
            entry = {"transport": "stdio", "command": command, "args": [str(arg) for arg in args]}
        elif isinstance(url, str) and url:
            entry = {"transport": "streamable-http" if transport == "streamable-http" else "sse", "url": url}
        else:
            raise AgentSeedRejectedError(f"The task's MCP server {name!r} needs a url")
        servers[name] = {**entry, "timeout": timeout_ms, "required": True}
    others = [*grant_names, *servers]
    ambiguous = sorted(
        name
        for name in servers
        if others.count(name) > 1
        or any(other.startswith(name + "_") or name.startswith(other + "_") for other in others)
    )
    if ambiguous:
        raise AgentSeedRejectedError(
            "Pi cannot tell the tools of these MCP servers of the task from another server's: " + ", ".join(ambiguous)
        )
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


async def check_task_skills_dir(sandbox: AsyncSandbox, skills_dir: str) -> None:
    """Refuse the seed when the task's skills directory is not a directory the sandbox user can list.

    Pi loads no skill from such a path and runs on, so the task would run without the skills it declares. That is
    the task's or its image's own error, not one a retry mends.
    """
    path = quote(skills_dir)
    result = await sandbox.exec(f"[ -d {path} ] && [ -r {path} ] && [ -x {path} ] || exit 3", cwd="/", timeout_s=30)
    if result.error_type is None and result.return_code == 3:
        raise AgentSeedRejectedError(f"The task's skills_dir is not a directory the sandbox can list: {skills_dir}")
    if result.error_type is not None or result.return_code != 0:
        raise RuntimeError(
            f"The sandbox could not check the task's skills in {skills_dir}: {result.error_type or result.return_code}"
        )
