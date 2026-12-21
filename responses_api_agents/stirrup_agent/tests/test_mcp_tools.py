# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Protocol edge cases beyond the stateful MCP sessions exercised in test_sessions."""

import asyncio
import inspect
import json
from contextlib import AsyncExitStack, nullcontext
from unittest.mock import AsyncMock

import httpx2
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
    client.__aenter__.return_value = client
    monkeypatch.setattr(mcp_tools, "streamable_http_client", lambda *a, **kw: nullcontext((None, None)))
    monkeypatch.setattr(mcp_tools, "ClientSession", lambda *a, **kw: client)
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


@pytest.mark.parametrize(
    ("text", "structured", "expected"),
    [
        ("Found a file", {"files": ["résumé"]}, 'Found a file\n{"files": ["résumé"]}'),
        ('{"count":1}', {"count": 2}, '{"count":1}\n{"count": 2}'),
        ('{"values":[1]}', {"values": [True]}, '{"values":[1]}\n{"values": [true]}'),
        ("0", False, "0\nfalse"),
        ("1", "1", '1\n"1"'),
        ("[1, 2]", [1, 2], "[1, 2]"),
    ],
)
async def test_mixed_results_keep_distinct_json_values(
    session: AsyncMock, text: str, structured: object, expected: str
) -> None:
    tool = mcp_tools._tool("work_docs_list_files", _SPEC, session)
    assert inspect.iscoroutinefunction(tool.executor)
    session.call_tool.return_value = types.CallToolResult(
        content=[types.TextContent(type="text", text=text)], structured_content=structured
    )
    result = await tool.executor(tool.parameters.model_validate({}))
    assert result.success and result.content == expected


async def test_structured_result_already_in_one_text_block_is_not_repeated(session: AsyncMock) -> None:
    tool = mcp_tools._tool("work_docs_list_files", _SPEC, session)
    assert inspect.iscoroutinefunction(tool.executor)
    parts = ["Files", r'{ "name": "r\u00e9sum\u00e9", "count":1 }', "End"]
    session.call_tool.return_value = types.CallToolResult(
        content=[types.TextContent(type="text", text=part) for part in parts],
        structured_content={"count": 1, "name": "résumé"},
    )
    result = await tool.executor(tool.parameters.model_validate({}))
    assert result.success and result.content == "\n".join(parts)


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


@pytest.mark.parametrize("required", [True, False])
async def test_disconnect_during_tools_list(monkeypatch: pytest.MonkeyPatch, required: bool) -> None:
    # Exercise real SDK task groups. A transport failure cancels the caller of list_tools,
    # then surfaces as an ExceptionGroup when the transport exits.
    requests: list[tuple[str, str]] = []
    timeouts: dict[tuple[str, str], float] = {}

    async def respond(request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        timeouts[path, request.method] = request.extensions["timeout"]["read"]
        if request.method != "POST":
            requests.append((path, request.method))
            return httpx2.Response(405)
        body = json.loads(request.content)
        method = body["method"]
        requests.append((path, method))
        if method == "initialize":
            result = {
                "protocolVersion": body["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "files", "version": "1"},
            }
        elif method == "notifications/initialized":
            return httpx2.Response(202)
        elif method == "tools/list":
            if path == "/offline":
                raise httpx2.ReadError("private transport details")
            result = {"tools": [_SPEC.model_dump(mode="json", by_alias=True, exclude_none=True)]}
        else:
            assert method == "tools/call" and body["params"]["name"] == "list.files"
            result = {"content": [{"type": "text", "text": "report.csv"}]}
        return httpx2.Response(
            200, headers={"mcp-session-id": "files"}, json={"jsonrpc": "2.0", "id": body["id"], "result": result}
        )

    monkeypatch.setattr(
        mcp_tools,
        "Httpx2AiohttpClient",
        lambda **kw: httpx2.AsyncClient(transport=httpx2.MockTransport(respond), **kw),
    )
    offline: mcp_tools._Grant = {
        "name": "archive",
        "connection": {"url": "http://localhost/offline", "headers": {}},
        "required": required,
    }
    async with AsyncExitStack() as stack:
        connect = mcp_tools.connect_mcp_tools(stack, [_GRANT, offline], reserved=set(), timeout=900)
        if required:
            with pytest.raises(RuntimeError, match="Cannot discover required MCP server 'archive'") as caught:
                await connect
            assert "private" not in str(caught.value)
        else:
            (tool,), skipped = await connect
            assert skipped == ["archive"] and tool.name == "work_docs_list_files"
            assert inspect.iscoroutinefunction(tool.executor)
            result = await tool.executor(tool.parameters.model_validate({}))
            assert result.success and result.content == "report.csv"
        assert ("/offline", "tools/list") in requests
        assert ("/mcp", "DELETE") not in requests
    assert [path for path, method in requests if method == "DELETE"] == ["/offline", "/mcp"]
    for path in ("/offline", "/mcp"):
        assert timeouts[path, "POST"] == 900
        assert 0 < timeouts[path, "DELETE"] <= mcp_tools._DISCONNECT_TIMEOUT_S / 2


@pytest.mark.parametrize("required", [True, False])
async def test_cleanup_failure_does_not_mask_name_collision(session: AsyncMock, required: bool) -> None:
    session.__aexit__.side_effect = ExceptionGroup("cleanup", [ConnectionError("private transport details")])
    session.list_tools.return_value = types.ListToolsResult(tools=[_SPEC])
    grant: mcp_tools._Grant = {**_GRANT, "required": required}
    async with AsyncExitStack() as stack:
        connect = mcp_tools.connect_mcp_tools(stack, [grant], reserved={"work_docs_list_files"}, timeout=5)
        if required:
            with pytest.raises(RuntimeError, match="Tool name collision"):
                await connect
        else:
            assert await connect == ([], ["work.docs"])
    session.__aexit__.assert_awaited_once()


@pytest.mark.parametrize("cancel_during", ["discovery", "cleanup"])
async def test_optional_grant_does_not_swallow_cancellation(session: AsyncMock, cancel_during: str) -> None:
    started = asyncio.Event()

    async def block(*args: object) -> None:
        started.set()
        await asyncio.Event().wait()

    if cancel_during == "discovery":
        session.initialize.side_effect = block
        session.__aexit__.side_effect = ConnectionError("private transport details")
    else:
        session.initialize.side_effect = TimeoutError()
        session.__aexit__.side_effect = block
    async with asyncio.timeout(5), AsyncExitStack() as stack:
        task = asyncio.create_task(
            mcp_tools.connect_mcp_tools(stack, [{**_GRANT, "required": False}], reserved=set(), timeout=5)
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    session.__aexit__.assert_awaited_once()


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
