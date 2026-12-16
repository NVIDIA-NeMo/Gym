# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a task itself declares for its agent: its own MCP servers and its skills directory.

A Harbor environment server writes both to a file in the task sandbox it lends. The sandbox runner connects to the MCP
servers and offers their tools to the graph, and deepagents reads the skills from the task's own directory.
"""

import json
import re
from collections.abc import Mapping
from pathlib import PurePosixPath
from shlex import quote
from typing import Any

from nemo_gym.agents import AgentSeedRejectedError
from nemo_gym.sandbox import AsyncSandbox


# Where a Harbor environment server leaves the task's own MCP servers and skills directory in the agent's sandbox.
TASK_CONTEXT_FILE = "/tmp/.nemo-gym/task.json"
# The runner names each tool `<server>_<tool>` in at most 64 characters, of which a tool name takes at least two.
_SERVER_NAME = re.compile(r"[A-Za-z0-9_-]{1,62}")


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


def task_mcp_servers(task_context: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The MCP servers the task itself declares, as the sandbox runner's ``task_mcp_servers``.

    The runner starts a ``stdio`` server in the sandbox. It reaches a server with a URL over streamable HTTP when the
    task says so, and otherwise over SSE, the transport of a Harbor declaration that names none. A declaration the
    runner cannot be given is the task's own error, so the seed is refused rather than retried.
    """
    declared = task_context.get("mcp_servers") or []
    if not isinstance(declared, list):
        raise AgentSeedRejectedError(f"{TASK_CONTEXT_FILE}: mcp_servers is not a list")
    servers: dict[str, dict[str, Any]] = {}
    for server in declared:
        name = server.get("name") if isinstance(server, Mapping) else None
        if not isinstance(name, str) or not _SERVER_NAME.fullmatch(name):
            raise AgentSeedRejectedError(
                "DeepAgents needs the name of a task's MCP server to be 1 to 62 letters, digits, '-' and '_': "
                f"{name!r}"
            )
        if name in servers:
            raise AgentSeedRejectedError(f"The task declares the MCP server {name!r} more than once")
        url, command, args = server.get("url"), server.get("command"), server.get("args") or []
        if server.get("transport") == "stdio":
            if not isinstance(command, str) or not command or not isinstance(args, list):
                raise AgentSeedRejectedError(
                    f"The task's stdio MCP server {name!r} needs a command and a list of args"
                )
            servers[name] = {"name": name, "transport": "stdio", "command": command, "args": [str(a) for a in args]}
        elif not isinstance(url, str) or not url:
            raise AgentSeedRejectedError(f"The task's MCP server {name!r} needs a url")
        else:
            transport = "streamable-http" if server.get("transport") == "streamable-http" else "sse"
            servers[name] = {"name": name, "transport": transport, "url": url}
    return list(servers.values())


async def task_skills_dir(sandbox: AsyncSandbox, task_context: Mapping[str, Any]) -> str | None:
    """The task's skills directory, an absolute sandbox path, or ``None`` when the task declares none.

    A path that is not a directory the sandbox user can list is the task's or its image's own error: the seed is
    refused rather than run without the skills the task declares.
    """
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
    path = quote(skills_dir)
    result = await sandbox.exec(f"[ -d {path} ] && [ -r {path} ] && [ -x {path} ]", cwd="/", timeout_s=30)
    if result.error_type is not None:
        raise RuntimeError(f"The sandbox could not check the task's skills_dir {skills_dir}: {result.error_type}")
    if result.return_code != 0:
        raise AgentSeedRejectedError(f"The task's skills_dir is not a directory the sandbox can list: {skills_dir}")
    return skills_dir
