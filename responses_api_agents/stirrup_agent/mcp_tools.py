# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Streamable HTTP MCP grants for Stirrup's isolated sandbox runtime."""

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from typing import TypedDict

import httpx2
from httpx_aiohttp.httpx2 import Httpx2AiohttpClient
from mcp import ClientSession, MCPError, types
from mcp.client.streamable_http import streamable_http_client
from stirrup.core.models import Tool, ToolResult, ToolUseCountMetadata

from responses_api_agents.stirrup_agent.stirrup_utils import RemoteParams, remote_parameters


LOGGER = logging.getLogger(__name__)
# Leave time for the runner to exit within the supervisor's termination grace period.
_DISCONNECT_TIMEOUT_S = 5


class _Connection(TypedDict):
    url: str
    headers: dict[str, str]


class _Grant(TypedDict):
    name: str
    required: bool
    connection: _Connection


def _matches_json(text: str, encoded: str) -> bool:
    """Ignore JSON formatting and key order without equating booleans and numbers as Python does."""
    if text == encoded:
        return True
    try:
        return json.dumps(json.loads(text), sort_keys=True, ensure_ascii=False) == encoded
    except (ValueError, RecursionError):
        return False


def _tool(name: str, spec: types.Tool, session: ClientSession) -> Tool:
    async def execute(arguments: RemoteParams) -> ToolResult:
        try:
            result = await session.call_tool(spec.name, arguments.model_dump())
        except Exception as error:
            # The model can correct invalid arguments. Avoid leaking connection details from transport errors.
            if isinstance(error, MCPError) and error.code == types.INVALID_PARAMS:
                return ToolResult(content=error.message, success=False, metadata=ToolUseCountMetadata())
            raise RuntimeError(f"MCP tool {name!r} failed ({type(error).__name__})") from None

        # A text block can be a summary or a full copy of the structured result.
        parts = [block.text for block in result.content if isinstance(block, types.TextContent)]
        if result.structured_content is not None:
            encoded = json.dumps(result.structured_content, sort_keys=True, ensure_ascii=False)
            if not any(_matches_json(part, encoded) for part in parts):
                parts.append(encoded)
        success = not result.is_error
        if any(not isinstance(block, types.TextContent) for block in result.content):
            success = success and bool(parts)
            parts.append("This tool returned non-text content. Use a text or file-based tool instead.")
        return ToolResult(content="\n".join(parts), success=success, metadata=ToolUseCountMetadata())

    return Tool(
        name=name,
        description=spec.description or "",
        parameters=remote_parameters(spec.input_schema),
        executor=execute,
    )


async def _discover(
    stack: AsyncExitStack,
    connection: _Connection,
    *,
    timeout: float,
    limit_delete: Callable[[httpx2.Request], Awaitable[None]],
) -> tuple[ClientSession, list[types.Tool]]:
    # The runner has no Gym installation. Keep the SDK on aiohttp, with a separate cookie jar per grant.
    http = await stack.enter_async_context(
        Httpx2AiohttpClient(
            headers=connection["headers"], timeout=timeout, trust_env=False, event_hooks={"request": [limit_delete]}
        )
    )
    streams = await stack.enter_async_context(streamable_http_client(connection["url"], http_client=http))
    session = await stack.enter_async_context(ClientSession(*streams, read_timeout_seconds=timeout))
    await session.initialize()
    page = await session.list_tools()
    tools = list(page.tools)
    cursors: set[str] = set()
    while page.next_cursor is not None:
        if page.next_cursor in cursors:
            raise ValueError("Repeated MCP tool list cursor")
        cursors.add(page.next_cursor)
        page = await session.list_tools(params=types.PaginatedRequestParams(cursor=page.next_cursor))
        tools.extend(page.tools)
    if not tools:
        raise ValueError("Empty MCP tool list")
    return session, tools


async def connect_mcp_tools(
    stack: AsyncExitStack, grants: list[_Grant], *, reserved: set[str], timeout: float
) -> tuple[list[Tool], list[str]]:
    """Keep each server's session open through the run. Discover all required tools before inference."""
    tools: dict[str, Tool] = {}
    skipped = []
    loop = asyncio.get_running_loop()
    deadline: float | None = None

    async def limit_delete(request: httpx2.Request) -> None:
        if request.method != "DELETE":
            return
        # The SDK can start its DELETE in a finally block after consuming cancellation.
        # Split the budget across serial requests and reserve one share for local cleanup.
        budget = min(timeout, _DISCONNECT_TIMEOUT_S / (len(grants) + 1))
        if deadline is not None:
            budget = min(budget, deadline - loop.time())
        if budget <= 0:
            raise TimeoutError("MCP disconnect deadline expired")
        request.extensions["timeout"] = httpx2.Timeout(budget).as_dict()

    async def disconnect(server: str, session: AsyncExitStack) -> None:
        nonlocal deadline
        # Start one budget at teardown. Re-arm it for each server even if the previous DELETE timed out.
        if deadline is None:
            deadline = loop.time() + _DISCONNECT_TIMEOUT_S
        try:
            # The SDK's task groups must exit in the same task that entered them.
            async with asyncio.timeout_at(deadline):
                await session.aclose()
        except Exception as error:
            # Transport errors can contain credentials. Keep the completed report.
            LOGGER.warning("Failed to close MCP server %r (%s)", server, type(error).__name__)

    # An optional grant cannot claim a name that a required server needs.
    for grant in sorted(grants, key=lambda g: not g["required"]):
        server = grant["name"]
        pending = AsyncExitStack()
        failure = None
        try:
            try:
                async with asyncio.timeout(60):
                    session, specs = await _discover(
                        pending, grant["connection"], timeout=timeout, limit_delete=limit_delete
                    )
                names = [re.sub(r"[^A-Za-z0-9_-]", "_", f"{server}_{spec.name}") for spec in specs]
                if len(set(names)) != len(names) or (reserved | tools.keys()).intersection(names):
                    failure = f"Tool name collision for MCP server {server!r}"
                else:
                    discovered = {name: _tool(name, spec, session) for name, spec in zip(names, specs, strict=True)}
                    stack.push_async_callback(disconnect, server, pending.pop_all())
                    tools.update(discovered)
                    continue
            finally:
                # A failed SDK task group can cancel tools/list and only raise its transport error on exit.
                # Close rejected sessions inside the discovery error boundary, before deciding whether to skip.
                async with asyncio.timeout(_DISCONNECT_TIMEOUT_S):
                    await pending.aclose()
        except Exception as error:
            # AnyIO withdraws its own cancellations on exit. A supervisor stop must still propagate.
            if (task := asyncio.current_task()) and task.cancelling():
                raise asyncio.CancelledError from None
            failure = failure or f"Cannot discover required MCP server {server!r} ({type(error).__name__})"
        if grant["required"]:
            raise RuntimeError(failure)
        skipped.append(server)
    return list(tools.values()), skipped
