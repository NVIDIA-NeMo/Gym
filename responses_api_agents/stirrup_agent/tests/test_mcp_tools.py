# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Protocol edge cases beyond the stateful MCP sessions exercised in test_sessions."""

import inspect
import json
from contextlib import AsyncExitStack, nullcontext
from unittest.mock import AsyncMock

import pytest
from mcp import MCPError, types

from responses_api_agents.stirrup_agent import mcp_tools


_SCHEMA = {"type": "object", "properties": {"folder": {"type": ["string", "null"]}}}
_SPEC = types.Tool(name="list.files", input_schema=_SCHEMA)
_GRANT: mcp_tools._Grant = {
    "name": "work.docs",
    "connection": {"url": "http://localhost/mcp", "headers": {}},
    "required": True,
}


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    client = AsyncMock()
    monkeypatch.setattr(mcp_tools, "streamable_http_client", lambda *a, **kw: nullcontext((None, None)))
    monkeypatch.setattr(mcp_tools, "ClientSession", lambda *a, **kw: nullcontext(client))
    return client


async def test_pagination_preserves_remote_names_schemas_and_structured_results(session: AsyncMock) -> None:
    session.list_tools.side_effect = [
        types.ListToolsResult(tools=[], next_cursor="more"),
        types.ListToolsResult(tools=[_SPEC]),
    ]
    session.call_tool.return_value = types.CallToolResult(content=[], structured_content={"files": ["résumé"]})
    async with AsyncExitStack() as stack:
        (tool,), skipped = await mcp_tools.connect_mcp_tools(stack, [_GRANT], reserved=set(), timeout=5)
        session.initialize.assert_awaited_once()
        assert session.list_tools.await_args.kwargs["params"].cursor == "more"
        assert not skipped and tool.name == "work_docs_list_files"
        assert tool.parameters.model_json_schema() == _SCHEMA
        assert inspect.iscoroutinefunction(tool.executor)
        result = await tool.executor(tool.parameters.model_validate({"folder": None}))
        session.call_tool.assert_awaited_once_with("list.files", {"folder": None})
        assert result.success and json.loads(result.content) == {"files": ["résumé"]}


@pytest.mark.parametrize("failure", ["empty", "loop", "collision"])
async def test_unusable_required_server_never_silently_loses_tools(session: AsyncMock, failure: str) -> None:
    session.list_tools.return_value = {
        "empty": types.ListToolsResult(tools=[]),
        "loop": types.ListToolsResult(tools=[_SPEC], next_cursor="same"),
        "collision": types.ListToolsResult(tools=[_SPEC, _SPEC.model_copy(update={"name": "list_files"})]),
    }[failure]
    async with AsyncExitStack() as stack:
        with pytest.raises(RuntimeError, match="work.docs"):
            await mcp_tools.connect_mcp_tools(stack, [_GRANT], reserved=set(), timeout=5)
    assert session.list_tools.await_count == (2 if failure == "loop" else 1)


async def test_tool_errors_are_correctable_but_transport_failures_abort(session: AsyncMock) -> None:
    tool = mcp_tools._tool("work_docs_list_files", _SPEC, session)
    assert inspect.iscoroutinefunction(tool.executor)
    params = tool.parameters.model_validate({})
    session.call_tool.side_effect = [
        MCPError(types.INVALID_PARAMS, "Missing folder"),
        types.CallToolResult(content=[types.TextContent(type="text", text="Unknown folder")], is_error=True),
        types.CallToolResult(content=[types.ImageContent(type="image", mime_type="image/png", data="aW1hZ2U=")]),
        ConnectionError("sensitive connection details"),
    ]
    for expected in ("Missing folder", "Unknown folder", "non-text content"):
        result = await tool.executor(params)
        assert not result.success and expected in result.content
    with pytest.raises(RuntimeError, match="work_docs_list_files") as caught:
        await tool.executor(params)
    assert "sensitive" not in str(caught.value)
