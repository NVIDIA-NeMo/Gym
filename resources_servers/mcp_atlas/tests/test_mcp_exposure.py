# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task tools over MCP (expose_tools_over_mcp), for harnesses that take their tools from an MCP grant."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from resources_servers.mcp_atlas.app import BUNDLED_TOOL_CATALOG, MCPAtlasResourcesServerConfig, tool_catalog_file
from resources_servers.mcp_atlas.backends.base import ToolOutcome, ToolResult
from resources_servers.mcp_atlas.tests.test_app import META, TOOLS, judge_client, make_server, typed_seed


TOKEN_HEADER = "X-NeMo-Gym-Session-Token"
RPC_HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
# A result that MCP clients would turn into a number if it were sent as structured JSON.
NUMERIC_LOOKING = '{"expression":"56e7","result":"560000000.0"}'


class FakeBackend:
    """Serves the task's tools in memory: no sandbox, no network."""

    name = "scale_live"

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def start(self, session_id: str, task: Any) -> SimpleNamespace:
        return SimpleNamespace(missing_tools=[])

    async def reset(self, handle: Any, task: Any) -> None:
        pass

    async def call_tool(self, handle: Any, task: Any, tool_name: str, arguments: dict, *, timeout_s: float):
        self.calls.append((tool_name, arguments))
        if tool_name == "github_get_repository":
            return ToolResult(500, {"detail": "Failed to call tool: Not Found"})
        return ToolResult(200, [{"type": "text", "text": NUMERIC_LOOKING}, {"type": "text", "text": "second block"}])

    def classify_tool_error(self, handle: Any, task: Any, tool_name: str, status: int, diagnostic: str):
        return ToolOutcome.MODEL_RESULT

    def provenance(self, handle: Any) -> dict[str, Any]:
        return {"backend": self.name}

    async def stop(self, session_id: str) -> bool:
        return True

    async def reap_expired(self) -> int:
        return 0

    async def close(self) -> None:
        pass


def _catalog(tmp_path: Path) -> Path:
    tools = [
        {"name": name, "server": name.split("_")[0], "description": f"{name} tool", "inputSchema": {"type": "object"}}
        for name in [*TOOLS, "fetch_fetch"]
    ]
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"servers": sorted({t["server"] for t in tools}), "tools": tools}))
    return path


@pytest.fixture
def client(tmp_path: Path):
    from nemo_gym.server_runtime import maybe_auto_expose

    server = make_server(
        "http://127.0.0.1:1", judge_client(), expose_tools_over_mcp=True, tool_catalog_path=str(_catalog(tmp_path))
    )
    backend = FakeBackend()
    server._backend = backend
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    with TestClient(app, base_url="http://127.0.0.1:8000") as test_client:
        yield test_client, backend


def _rpc(client: TestClient, method: str, params: dict | None = None, token: str | None = None) -> dict:
    headers = {**RPC_HEADERS, **({TOKEN_HEADER: token} if token else {})}
    body = {"jsonrpc": "2.0", "id": 1, "method": method, **({"params": params} if params is not None else {})}
    return client.post("/mcp", headers=headers, json=body).json()


def _seed(client: TestClient) -> str:
    response = client.post("/seed_session", json={"responses_create_params": {"input": []}, "verifier_metadata": META})
    assert response.status_code == 200, response.text
    _rpc(
        client,
        "initialize",
        {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}},
    )
    return response.json()["mcp"]["headers"][TOKEN_HEADER]


def test_a_rollout_lists_only_its_task_tools_with_the_catalog_schema(client) -> None:
    pytest.importorskip("mcp")
    test_client, _ = client
    token = _seed(test_client)
    tools = _rpc(test_client, "tools/list", token=token)["result"]["tools"]
    assert sorted(tool["name"] for tool in tools) == sorted(TOOLS)
    assert {tool["description"] for tool in tools} == {f"{name} tool" for name in TOOLS}


def test_a_tool_result_reaches_the_model_as_the_tool_text(client) -> None:
    pytest.importorskip("mcp")
    test_client, backend = client
    token = _seed(test_client)
    result = _rpc(
        test_client, "tools/call", {"name": "calculator_calculate", "arguments": {"expression": "56e7"}}, token=token
    )["result"]
    assert result.get("isError") is not True, result
    # The text blocks, joined, as one text block: not a JSON list of blocks, and nothing re-parsed as a number.
    assert result["content"] == [{"type": "text", "text": f"{NUMERIC_LOOKING}\nsecond block"}]
    assert not result.get("structuredContent")
    assert backend.calls == [("calculator_calculate", {"expression": "56e7"})]
    # A tool's own error is its text too, as over HTTP.
    error = _rpc(test_client, "tools/call", {"name": "github_get_repository", "arguments": {}}, token=token)["result"]
    assert "Not Found" in error["content"][0]["text"]


def test_an_environment_server_seed_grants_the_rows_tools(client) -> None:
    """The presets' environment server seeds with the row as task_data and reads the grant from resources_tools."""
    pytest.importorskip("mcp")
    test_client, backend = client
    response = test_client.post("/seed_session", json=typed_seed().model_dump(mode="json"))
    assert response.status_code == 200, response.text
    token = response.json()["resources_tools"]["headers"][TOKEN_HEADER]
    _rpc(
        test_client,
        "initialize",
        {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}},
    )
    tools = _rpc(test_client, "tools/list", token=token)["result"]["tools"]
    assert sorted(tool["name"] for tool in tools) == sorted(TOOLS)
    result = _rpc(
        test_client, "tools/call", {"name": "calculator_calculate", "arguments": {"expression": "1"}}, token=token
    )["result"]
    assert result.get("isError") is not True, result
    assert backend.calls == [("calculator_calculate", {"expression": "1"})]


def test_a_tool_outside_the_task_is_refused(client) -> None:
    pytest.importorskip("mcp")
    test_client, backend = client
    token = _seed(test_client)
    result = _rpc(test_client, "tools/call", {"name": "fetch_fetch", "arguments": {"url": "x"}}, token=token)
    assert result.get("error") or result["result"].get("isError") is True
    assert backend.calls == []


@pytest.mark.parametrize(
    ("content", "headers"),
    [
        (b"{not json", {"content-type": "application/json"}),
        (b'{"expression": "1"}', {"content-type": "text/plain"}),
        (b"[1, 2]", {"content-type": "application/json"}),
    ],
)
def test_an_unreadable_tool_body_is_refused_with_422(client, content: bytes, headers: dict) -> None:
    test_client, backend = client
    _seed(test_client)
    response = test_client.post("/calculator_calculate", content=content, headers=headers)
    assert response.status_code == 422, response.text
    assert backend.calls == []


def test_a_deeply_nested_tool_body_is_not_a_server_error(client) -> None:
    test_client, _ = client
    _seed(test_client)
    depth = 100_000
    response = test_client.post(
        "/calculator_calculate", content=b'{"a":' + b"[" * depth + b"]" * depth + b"}", headers=RPC_HEADERS
    )
    assert 400 <= response.status_code < 500, response.status_code


def test_a_blank_catalog_path_is_the_bundled_catalog_and_a_wrong_one_fails_at_startup(tmp_path: Path) -> None:
    config = MCPAtlasResourcesServerConfig(
        host="0.0.0.0",
        port=0,
        entrypoint="app.py",
        name="mcp_atlas",
        judge_model_server={"type": "responses_api_models", "name": "judge"},
        tool_catalog_path="  ",
    )
    assert config.tool_catalog_path is None
    assert tool_catalog_file(config.tool_catalog_path) == BUNDLED_TOOL_CATALOG
    # Relative paths are the checkout's, whatever the server's working directory.
    assert tool_catalog_file("resources_servers/mcp_atlas/tool_catalog.json") == BUNDLED_TOOL_CATALOG
    with pytest.raises(ValueError, match="is not a file"):
        tool_catalog_file(str(tmp_path))
