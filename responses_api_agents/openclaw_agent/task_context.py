# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A Harbor task's own MCP servers and skills directory, as OpenClaw configuration."""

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
    """OpenClaw ``mcp.servers`` entries for the MCP servers the task itself declares, by name.

    A server with a URL is reached over streamable HTTP, or over SSE when the task says so (OpenClaw's transport
    for a URL with no ``transport``); a ``stdio`` server is started by OpenClaw in the sandbox. A declaration that
    is neither is the task's own error, so the seed is refused rather than retried.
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
            servers[name] = {"command": command, "args": [str(arg) for arg in args]}
        elif isinstance(url, str) and url:
            servers[name] = {"url": url} if transport == "sse" else {"url": url, "transport": "streamable-http"}
        else:
            raise AgentSeedRejectedError(f"The task's MCP server {name!r} needs a url")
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


# Prints one skill name per line: the ``name`` of each SKILL.md's front matter, or its folder's name without one.
# Exits 3 when the path is not a directory this user can list; a SKILL.md that cannot be read fails the listing.
_SKILL_NAMES = r"""
set -e
if ! [ -d "$1" ] || ! [ -r "$1" ] || ! [ -x "$1" ]; then exit 3; fi
for file in "$1"/*/SKILL.md; do
  [ -f "$file" ] || continue
  name=$(awk 'NR == 1 && $0 !~ /^---[[:space:]]*$/ { exit }
              NR > 1 && /^---[[:space:]]*$/ { exit }
              NR > 1 && /^name:/ { sub(/^name:[[:space:]]*/, ""); sub(/[[:space:]]+$/, ""); print; exit }' "$file")
  name=${name%\"}; name=${name#\"}; name=${name%\'}; name=${name#\'}
  [ -n "$name" ] || name=$(basename "$(dirname "$file")")
  printf '%s\n' "$name"
done
"""


async def task_skill_names(sandbox: AsyncSandbox, skills_dir: str) -> list[str]:
    """The names of the skills in the task's skills directory, for OpenClaw's skill allow list.

    OpenClaw shows an agent only the skills its allow list names, and the session's list is otherwise empty so
    that none of OpenClaw's bundled skills reach the model. A directory that holds no skill lists none. A path that
    is not a directory the sandbox user can list is the task's or its image's own error: the seed is refused
    rather than run without the skills the task declares.
    """
    result = await sandbox.exec(f"sh -c {quote(_SKILL_NAMES)} sh {quote(skills_dir)}", cwd="/", timeout_s=30)
    if result.error_type is None and result.return_code == 3:
        raise AgentSeedRejectedError(f"The task's skills_dir is not a directory the sandbox can list: {skills_dir}")
    if result.error_type is not None or result.return_code != 0:
        raise RuntimeError(
            f"The sandbox could not list the task's skills in {skills_dir}: {result.error_type or result.return_code}"
        )
    return sorted({line.strip() for line in (result.stdout or "").splitlines() if line.strip()})
