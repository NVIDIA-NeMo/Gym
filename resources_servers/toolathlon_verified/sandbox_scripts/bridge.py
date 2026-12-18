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
"""Serve one Toolathlon task's tools inside its task container.

Runs with the Toolathlon checkout's own interpreter (``uv run python``) from ``/workspace``, after the
checkout's preprocess wrote the task bundle. It builds the task's tools with the checkout's own wrappers, so
the model sees the names, schemas, output text and overlong-output truncation of the upstream scaffold, and
serves them on a Unix socket in the container's filesystem:

- ``GET /health`` answers once every MCP server of the task is connected.
- ``POST /list-tools`` returns ``{"tools": [{"name", "description", "parameters"}]}``.
- ``POST /call-tool`` takes ``{"name", "arguments"}`` and returns ``{"output", "is_error"}``.

The context tools (``manage_context``, ``history``, ``handle_overlong_tool_outputs``) edit the upstream
scaffold's own conversation state, which a Gym agent does not have, so they are left out, as the checkout's
decoupled host loop leaves them out.
"""

import argparse
import asyncio
import json
import os
import sys
from typing import Any


# The checkout's packages are imported from the working directory, /workspace.
sys.path.insert(0, os.getcwd())

from agents.tool import FunctionTool, RunContextWrapper  # noqa: E402
from aiohttp import web  # noqa: E402

# Importing these modules installs the checkout's patches on the Agents SDK's MCP wrappers.
from utils.mcp.tool_servers import MCPServerManager  # noqa: E402
from utils.openai_agents_monkey_patch.custom_mcp_util import *  # noqa: E402, F403
from utils.openai_agents_monkey_patch.custom_run_impl import _truncate_overlong_tool_output  # noqa: E402
from utils.openai_agents_monkey_patch.tool_name_aliases import alias_function_tools  # noqa: E402
from utils.roles.task_agent import local_tool_mappings  # noqa: E402


CONTEXT_TOOLS = frozenset({"manage_context", "history", "handle_overlong_tool_outputs"})
# The Agents SDK's default text for a tool that raised, which the upstream scaffold shows the model.
TOOL_ERROR_TEMPLATE = "An error occurred while running the tool. Please try again. Error: {error}"


class Bridge:
    def __init__(self, bundle_file: str) -> None:
        with open(bundle_file, encoding="utf-8") as bundle_handle:
            self.bundle = json.load(bundle_handle)
        os.unlink(bundle_file)
        self.workspace = self.bundle["container_paths"]["agent_workspace"]
        self.context = RunContextWrapper(context={"_agent_workspace": self.workspace})
        self.manager: MCPServerManager | None = None
        self.tools: dict[str, FunctionTool] = {}
        self.mcp_tool_names: set[str] = set()
        self.error: str | None = None
        self.ready = asyncio.Event()

    async def connect(self) -> None:
        """Connect the task's MCP servers and wrap every tool; record why when that fails."""
        try:
            self.manager = MCPServerManager(
                agent_workspace=self.workspace,
                config_dir=self.bundle["eval_config"]["mcp"]["server_config_path"],
                debug=True,
                local_token_key_session=self.bundle.get("local_token_key_session"),
            )
            await self.manager.connect_servers(self.bundle.get("needed_mcp_servers") or [])
            tools: list[FunctionTool] = []
            for server_name in self.manager.get_connected_server_names():
                server = self.manager.connected_servers[server_name]
                for mcp_tool in await server.list_tools():
                    tool = MCPUtil.to_function_tool(mcp_tool, server, False)  # noqa: F405
                    self.mcp_tool_names.add(tool.name)
                    tools.append(tool)
            for local_name in self.bundle.get("needed_local_tools") or []:
                if local_name in CONTEXT_TOOLS:
                    continue
                local = local_tool_mappings[local_name]
                tools.extend(local if isinstance(local, list) else [local])
            aliased, _ = alias_function_tools(tools)
            self.tools = {tool.name: tool for tool in aliased}
        except Exception as error:  # reported through /health; the process stays up so the log can be read
            self.error = f"{type(error).__name__}: {error}"
        self.ready.set()

    async def health(self, request: web.Request) -> web.Response:
        if not self.ready.is_set():
            return web.json_response({"ready": False}, status=503)
        if self.error is not None:
            return web.json_response({"ready": False, "error": self.error}, status=500)
        return web.json_response({"ready": True, "tool_count": len(self.tools)})

    async def list_tools(self, request: web.Request) -> web.Response:
        tools = [
            {"name": tool.name, "description": tool.description, "parameters": tool.params_json_schema}
            for tool in self.tools.values()
        ]
        return web.json_response({"tools": tools})

    async def call_tool(self, request: web.Request) -> web.Response:
        body: dict[str, Any] = await request.json()
        tool = self.tools.get(body.get("name"))
        if tool is None:
            return web.json_response({"error": f"unknown tool {body.get('name')!r}"}, status=404)
        arguments = json.dumps(body.get("arguments") or {})
        try:
            output = await tool.on_invoke_tool(self.context, arguments)
            if tool.name not in self.mcp_tool_names:
                # The MCP wrapper truncates its own output; the upstream runner truncates the other tools'.
                output = _truncate_overlong_tool_output(output, self.context)
            is_error = False
        except Exception as error:
            output = TOOL_ERROR_TEMPLATE.format(error=error)
            is_error = True
        return web.json_response({"output": output if isinstance(output, str) else str(output), "is_error": is_error})

    async def on_startup(self, app: web.Application) -> None:
        app["connect"] = asyncio.create_task(self.connect())

    async def on_cleanup(self, app: web.Application) -> None:
        app["connect"].cancel()
        if self.manager is not None:
            await self.manager.ensure_all_disconnected()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle_file", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    bridge = Bridge(args.bundle_file)
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_get("/health", bridge.health)
    app.router.add_post("/list-tools", bridge.list_tools)
    app.router.add_post("/call-tool", bridge.call_tool)
    app.on_startup.append(bridge.on_startup)
    app.on_cleanup.append(bridge.on_cleanup)
    web.run_app(app, path=args.socket, print=None)


if __name__ == "__main__":
    main()
