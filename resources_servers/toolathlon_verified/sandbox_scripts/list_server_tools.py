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
"""List the tools of every MCP server and local tool the Toolathlon checkout configures.

Run from ``/workspace`` in a task container with the checkout's interpreter:

    python list_server_tools.py <agent workspace> <output.json>

Each server is connected in a process of its own, with the workspace path tasks use, and its tools are written
as the model sees them. A server that does not list its tools within the time limit (missing credentials, or a local
service this host does not run) is killed and recorded under ``errors``; the tasks that need it cannot be
prepared.
"""

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor


sys.path.insert(0, os.getcwd())

from utils.mcp.tool_servers import MCPServerManager  # noqa: E402
from utils.openai_agents_monkey_patch.custom_mcp_util import *  # noqa: E402, F403
from utils.openai_agents_monkey_patch.tool_name_aliases import alias_function_tools  # noqa: E402
from utils.roles.task_agent import local_tool_mappings  # noqa: E402


CONTEXT_TOOLS = frozenset({"manage_context", "history", "handle_overlong_tool_outputs"})
SERVER_TIMEOUT_S = 240
CONCURRENT_SERVERS = 6


def _entry(tool) -> dict:
    return {"name": tool.name, "description": tool.description, "parameters": tool.params_json_schema}


async def list_one(workspace: str, name: str) -> list[dict]:
    manager = MCPServerManager(agent_workspace=workspace, config_dir="configs/mcp_servers", debug=False)
    await manager.connect_servers([name])
    server = manager.connected_servers[name]
    return [_entry(MCPUtil.to_function_tool(tool, server, False)) for tool in await server.list_tools()]  # noqa: F405


async def print_one(workspace: str, name: str) -> None:
    """Print one server's tools and exit inside the event loop.

    Leaving the loop first would wait for the server's connection to close, and some servers never close it.
    """
    print(json.dumps({"tools": await list_one(workspace, name)}), flush=True)
    os._exit(0)


def list_in_subprocess(workspace: str, name: str) -> tuple[str, list[dict] | None, str]:
    """One server's tools, or why they could not be listed.

    The output goes to files and the wait is on the process itself: a server can outlive the process that
    started it and keep a pipe open, which would look like a listing that never ends. The whole process group
    is killed afterwards.
    """
    with tempfile.TemporaryFile("w+") as stdout, tempfile.TemporaryFile("w+") as stderr:
        process = subprocess.Popen(
            [sys.executable, __file__, "--server", workspace, name],
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        try:
            process.wait(timeout=SERVER_TIMEOUT_S)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        if timed_out:
            return name, None, f"did not connect within {SERVER_TIMEOUT_S}s"
        stdout.seek(0)
        stderr.seek(0)
        output, errors = stdout.read(), stderr.read()
    try:
        return name, json.loads(output.strip().splitlines()[-1])["tools"], ""
    except (ValueError, IndexError, KeyError):
        return name, None, (errors.strip() or output.strip() or f"exit {process.returncode}")[-500:]


def main(workspace: str, output: str) -> None:
    os.makedirs(workspace, exist_ok=True)
    catalog: dict = {"servers": {}, "local_tools": {}, "local_tool_aliases": {}, "errors": {}}
    names = sorted(
        MCPServerManager(agent_workspace=workspace, config_dir="configs/mcp_servers").get_available_servers()
    )
    with ThreadPoolExecutor(CONCURRENT_SERVERS) as pool:
        for name, tools, error in pool.map(lambda name: list_in_subprocess(workspace, name), names):
            if tools is None:
                catalog["errors"][name] = error
            else:
                catalog["servers"][name] = tools
            print(f"{name}: {'not served: ' + error[-200:] if tools is None else f'{len(tools)} tools'}", flush=True)
    for name, local in local_tool_mappings.items():
        aliased, aliases = alias_function_tools(local if isinstance(local, list) else [local])
        # System prompts name local tools by their raw names; the dataset rewrites them with these aliases.
        catalog["local_tool_aliases"].update(aliases)
        if name not in CONTEXT_TOOLS:
            catalog["local_tools"][name] = [_entry(tool) for tool in aliased]
    with open(output, "w", encoding="utf-8") as output_file:
        json.dump(catalog, output_file, ensure_ascii=False, indent=1, sort_keys=True)


if __name__ == "__main__":
    if sys.argv[1] == "--server":
        asyncio.run(print_one(sys.argv[2], sys.argv[3]))
    main(sys.argv[1], sys.argv[2])
