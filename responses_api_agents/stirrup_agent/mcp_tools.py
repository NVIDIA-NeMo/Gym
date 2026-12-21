# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Streamable HTTP MCP grants for Stirrup's isolated sandbox runtime."""

import asyncio
import json
import re
from contextlib import AsyncExitStack
from typing import TypedDict

from httpx_aiohttp.httpx2 import Httpx2AiohttpClient
from mcp import ClientSession, MCPError, types
from mcp.client.streamable_http import streamable_http_client
from stirrup.core.models import Tool, ToolResult, ToolUseCountMetadata

from responses_api_agents.stirrup_agent.stirrup_utils import RemoteParams, remote_parameters


class _Connection(TypedDict):
    url: str
    headers: dict[str, str]


class _Grant(TypedDict):
    name: str
    required: bool
    connection: _Connection


def _tool(name: str, spec: types.Tool, session: ClientSession) -> Tool:
    async def execute(arguments: RemoteParams) -> ToolResult:
        try:
            result = await session.call_tool(spec.name, arguments.model_dump())
        except Exception as error:
            # The model can correct invalid arguments. Avoid leaking connection details from transport errors.
            if isinstance(error, MCPError) and error.code == types.INVALID_PARAMS:
                return ToolResult(content=error.message, success=False, metadata=ToolUseCountMetadata())
            raise RuntimeError(f"MCP tool {name!r} failed ({type(error).__name__})") from None

        # Keep the transcript text-only. Structured tools often return the same information twice.
        parts = [block.text for block in result.content if isinstance(block, types.TextContent)]
        if not parts and result.structured_content is not None:
            parts.append(json.dumps(result.structured_content, ensure_ascii=False))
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
    stack: AsyncExitStack, connection: _Connection, *, timeout: float
) -> tuple[ClientSession, list[types.Tool]]:
    # The runner has no Gym installation. Keep the SDK on aiohttp, with a separate cookie jar per grant.
    http = await stack.enter_async_context(
        Httpx2AiohttpClient(headers=connection["headers"], timeout=timeout, trust_env=False)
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
    # An optional grant cannot claim a name that a required server needs.
    for grant in sorted(grants, key=lambda g: not g["required"]):
        server = grant["name"]
        pending = AsyncExitStack()
        try:
            try:
                async with asyncio.timeout(60):
                    session, specs = await _discover(pending, grant["connection"], timeout=timeout)
            except Exception as error:
                # SDK exceptions can include request details. Only identify the failing grant.
                if grant["required"]:
                    raise RuntimeError(
                        f"Cannot discover required MCP server {server!r} ({type(error).__name__})"
                    ) from None
                skipped.append(server)
                continue
            names = [re.sub(r"[^A-Za-z0-9_-]", "_", f"{server}_{spec.name}") for spec in specs]
            if len(set(names)) != len(names) or (reserved | tools.keys()).intersection(names):
                if grant["required"]:
                    raise RuntimeError(f"Tool name collision for MCP server {server!r}")
                skipped.append(server)
                continue
            tools.update((name, _tool(name, spec, session)) for name, spec in zip(names, specs, strict=True))
            stack.push_async_callback(pending.pop_all().aclose)
        finally:
            # Close rejected sessions without passing the discovery error into the SDK's task group.
            await pending.aclose()
    return list(tools.values()), skipped
