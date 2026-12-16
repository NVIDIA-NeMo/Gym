# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A task's own MCP servers as tools of the deepagents graph, inside the task sandbox.

Runs in the sandbox runner, which has no Gym. A server is the ``name`` and ``transport`` of a task's declaration, with
the ``command`` and ``args`` of a ``stdio`` server or the ``url`` of one reached over SSE or streamable HTTP. Each
server keeps one MCP session for the whole run, so a ``stdio`` server the runner starts keeps its state between calls.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from langchain_core.tools import StructuredTool
from mcp import ClientSession, MCPError, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, PaginatedRequestParams


class TaskToolsError(RuntimeError):
    """A task's MCP server did not connect or list its tools, or its tools cannot be offered to the model."""


@asynccontextmanager
async def _session(server: Mapping[str, Any], env: Mapping[str, str]) -> AsyncIterator[ClientSession]:
    if server["transport"] == "stdio":
        # The task's server runs in the task's environment, as the commands of the graph's shell tool do.
        parameters = StdioServerParameters(
            command=server["command"], args=list(server["args"]), env={**os.environ, **env}
        )
        transport = stdio_client(parameters)
    elif server["transport"] == "streamable-http":
        transport = streamable_http_client(server["url"])
    else:
        transport = sse_client(server["url"])
    async with transport as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            yield session


def _text(result: object) -> str:
    """A tool result as the text the model reads; content that is not text is named, not sent."""
    if not isinstance(result, CallToolResult):
        return f"Error: the MCP server answered with {type(result).__name__}, not a tool result"
    parts = [
        block.text if isinstance(getattr(block, "text", None), str) else f"[{block.type} content omitted]"
        for block in result.content
    ]
    if not parts and result.structured_content is not None:
        parts.append(json.dumps(result.structured_content))
    text = "\n".join(parts) or "<no output>"
    return f"Error: {text}" if result.is_error else text


def _tool(session: ClientSession, name: str, tool: Any, timeout_seconds: float) -> StructuredTool:
    async def call(**arguments: Any) -> str:
        try:
            return _text(await session.call_tool(tool.name, arguments, read_timeout_seconds=timeout_seconds))
        except MCPError as error:
            # A JSON-RPC error, such as invalid arguments or a call past its deadline: the model reads it and goes on.
            return f"Error: {error}"

    return StructuredTool(
        name=name, description=tool.description or tool.name, args_schema=tool.input_schema, coroutine=call
    )


@asynccontextmanager
async def task_mcp_tools(
    servers: Sequence[Mapping[str, Any]],
    *,
    env: Mapping[str, str],
    timeout_seconds: float,
    reserved_names: Sequence[str] = (),
) -> AsyncIterator[list[StructuredTool]]:
    """Connect to every server and yield its tools, each named ``<server>_<tool>``; the sessions close on exit.

    A server that does not connect or list its tools within ``timeout_seconds``, and a tool whose name another tool
    or one of ``reserved_names`` already has, raises ``TaskToolsError``: the run fails instead of going on without
    the tools the task declares. ``timeout_seconds`` is also the deadline of each tool call.
    """
    failure: TaskToolsError | None = None
    async with AsyncExitStack() as stack:
        tools: dict[str, StructuredTool] = {}
        for server in servers:
            try:
                async with asyncio.timeout(timeout_seconds):
                    session = await stack.enter_async_context(_session(server, env))
                    listed, page = [], await session.list_tools()
                    listed.extend(page.tools)
                    while page.next_cursor is not None:
                        page = await session.list_tools(params=PaginatedRequestParams(cursor=page.next_cursor))
                        listed.extend(page.tools)
            except Exception as error:
                failure = TaskToolsError(
                    f"The task's MCP server {server['name']!r} did not start: {type(error).__name__}: {error}"
                )
                break
            names = [f"{server['name']}_{tool.name}" for tool in listed]
            taken = [name for name in names if name in tools or name in reserved_names or names.count(name) > 1]
            if taken:
                failure = TaskToolsError(f"Two tools would have the name {taken[0]!r}")
                break
            tools.update({name: _tool(session, name, tool, timeout_seconds) for name, tool in zip(names, listed)})
        if failure is None:
            yield list(tools.values())
    # Raised after the sessions close: inside them, the MCP SDK's task groups would wrap it in an ExceptionGroup.
    if failure is not None:
        raise failure
