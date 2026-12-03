# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCP tool grants: seeding, routing to the runner, and the agent's view of the servers."""

import asyncio
import socket
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import uvicorn
from mcp.server.fastmcp import FastMCP

from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_runtime import DirectHTTPToolAccess, MCPToolAccess
from responses_api_agents.nooa_agent import mcp_tools
from responses_api_agents.nooa_agent.app import NOOAAgent
from responses_api_agents.nooa_agent.runner import InProcessNOOARunner, NOOARunRequest
from responses_api_agents.nooa_agent.tests.test_app import close, open_session, request, result
from responses_api_agents.nooa_agent.tests.test_config import agent_config
from responses_api_agents.nooa_agent.tests.test_runner import make_runner


LOOKUP_TOOL = [
    {"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}, "strict": False}
]


def mcp_grant(name: str = "tools", *, required: bool = True, url: str = "http://resources/mcp") -> dict[str, Any]:
    return {
        "kind": "mcp",
        "name": name,
        "required": required,
        "connection": {"transport": "streamable_http", "url": url, "headers": {"X-Episode-Token": "secret"}},
    }


def direct_grant(name: str = "tools.direct_http", *, required: bool = False) -> dict[str, Any]:
    return {"kind": "direct_http", "name": name, "required": required, "base_url": "http://resources/"}


def agent_with_runner(monkeypatch: pytest.MonkeyPatch) -> tuple[NOOAAgent, AsyncMock]:
    run = AsyncMock(return_value=result())
    monkeypatch.setattr(InProcessNOOARunner, "run", run)
    return NOOAAgent(config=agent_config(), server_client=MagicMock(spec=ServerClient)), run


async def test_a_required_mcp_grant_is_seeded_and_reaches_the_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    instance, run = agent_with_runner(monkeypatch)
    req = await open_session(instance, tool_accesses=[mcp_grant()])
    state = instance._require_agent_session("session")
    assert [grant.name for grant in state.mcp_servers] == ["tools"]
    assert state.tool_access is None

    # The request's function tools are the MCP server's: no direct grant is needed for them.
    body = NeMoGymResponseCreateParamsNonStreaming(input="task", tools=LOOKUP_TOOL)
    await instance.responses(request(session_id="session"), body)
    sent: NOOARunRequest = run.await_args.args[0]
    assert [grant.name for grant in sent.mcp_servers] == ["tools"]
    assert sent.mcp_servers[0].required
    assert str(sent.mcp_servers[0].connection.url) == "http://resources/mcp"
    assert req is not None
    await close(instance)


async def test_an_optional_mcp_twin_of_the_direct_grant_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """An environment serving both transports grants each optionally; NOOA keeps the direct one only."""
    instance, _ = agent_with_runner(monkeypatch)
    await open_session(
        instance, tool_accesses=[direct_grant(), mcp_grant(required=False), mcp_grant("other", required=False)]
    )
    state = instance._require_agent_session("session")
    assert state.tool_access is not None
    assert [grant.name for grant in state.mcp_servers] == ["other"]
    await close(instance)


def test_grant_selection_keeps_required_grants_and_unrelated_servers() -> None:
    direct = DirectHTTPToolAccess.model_validate(direct_grant())
    twin_required = MCPToolAccess.model_validate(mcp_grant(required=True))
    twin_optional = MCPToolAccess.model_validate(mcp_grant(required=False))
    assert mcp_tools.select_mcp_grants([twin_required], direct) == [twin_required]
    assert mcp_tools.select_mcp_grants([twin_optional], direct) == []
    assert mcp_tools.select_mcp_grants([twin_optional], None) == [twin_optional]


def test_agents_that_take_mcp_servers_get_definitions_under_attribute_names() -> None:
    class ConnectsItself:
        def __init__(self, *, llm: Any, mcp_servers: dict | None = None) -> None: ...

    class Plain:
        def __init__(self, *, llm: Any) -> None: ...

    assert mcp_tools.accepts_mcp_servers(ConnectsItself)
    assert not mcp_tools.accepts_mcp_servers(Plain)

    kwargs: dict[str, Any] = {"mcp_servers": {"docs": {"url": "http://docs/mcp"}}}
    mcp_tools.merge_mcp_definitions(kwargs, [MCPToolAccess.model_validate(mcp_grant("terminal.tools"))])
    assert kwargs["mcp_servers"]["terminal_tools"] == {
        "url": "http://resources/mcp",
        "headers": {"X-Episode-Token": "secret"},
        "transport": "streamable-http",
        "required": True,
    }
    assert "docs" in kwargs["mcp_servers"]
    with pytest.raises(ValueError, match="collides"):
        mcp_tools.merge_mcp_definitions(kwargs, [MCPToolAccess.model_validate(mcp_grant("docs"))])
    with pytest.raises(ValueError, match="public Python attribute"):
        mcp_tools.mcp_attribute_name("9tools")


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
async def mcp_server() -> AsyncIterator[str]:
    """A real streamable-HTTP MCP server with one tool, on a free local port."""
    server = FastMCP("resources")

    @server.tool()
    def lookup(city: str) -> str:
        """Look up the weather in a city."""
        return f"cold in {city}"

    port = _free_port()
    config = uvicorn.Config(server.streamable_http_app(), host="127.0.0.1", port=port, log_level="warning")
    web = uvicorn.Server(config)
    serving = asyncio.create_task(web.serve())
    while not web.started:
        await asyncio.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        web.should_exit = True
        await serving


async def test_a_plain_nooa_agent_calls_the_granted_server_as_self_attribute(mcp_server: str) -> None:
    runner, _ = make_runner()

    class PlainAgent:
        def __init__(self, *, llm: Any, label: str) -> None:
            self.llm = llm

    runner._agent_class = PlainAgent
    seen: dict[str, Any] = {}

    async def call_tool(agent: Any, body: NeMoGymResponseCreateParamsNonStreaming) -> Any:
        seen["doc"] = type(agent).__annotations__
        return await agent.resources.lookup(city="Zurich")

    runner._invocation_adapter = call_tool
    outcome = await runner.run(
        NOOARunRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="task", tools=LOOKUP_TOOL),
            model_url_path="/v1/responses",
            mcp_servers=[MCPToolAccess.model_validate(mcp_grant("resources", url=mcp_server))],
        )
    )
    assert "cold in Zurich" in str(outcome.return_value)
    # Without a direct grant the request's tools are not turned into resource methods.
    assert not hasattr(type(outcome), "lookup")
    assert "resources" in seen["doc"]


async def test_a_required_server_that_cannot_connect_fails_without_leaking_headers() -> None:
    runner, _ = make_runner()
    runner._agent_class = type("PlainAgent", (), {"__init__": lambda self, *, llm, label: None})
    unreachable = f"http://127.0.0.1:{_free_port()}/mcp"
    with pytest.raises(Exception) as failure:
        await runner.run(
            NOOARunRequest(
                responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="task"),
                model_url_path="/v1/responses",
                mcp_servers=[MCPToolAccess.model_validate(mcp_grant("resources", url=unreachable))],
            )
        )
    assert "resources" in str(failure.value)
    assert "secret" not in str(failure.value)


async def test_an_optional_server_that_cannot_connect_is_skipped() -> None:
    access = MCPToolAccess.model_validate(
        mcp_grant("resources", required=False, url=f"http://127.0.0.1:{_free_port()}/mcp")
    )
    assert await mcp_tools.connect_mcp_tools([access]) == {}


async def test_atom_style_agents_receive_the_definitions_instead_of_connections() -> None:
    runner, _ = make_runner()
    built: dict[str, Any] = {}

    class ConnectsItself:
        def __init__(self, *, llm: Any, label: str, mcp_servers: dict | None = None) -> None:
            built["mcp_servers"] = mcp_servers

    runner._agent_class = ConnectsItself
    runner._invocation_adapter = AsyncMock(return_value="done")
    await runner.run(
        NOOARunRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="task"),
            model_url_path="/v1/responses",
            # Unreachable: the runner must not connect it itself.
            mcp_servers=[MCPToolAccess.model_validate(mcp_grant("resources", url="http://127.0.0.1:9/mcp"))],
        )
    )
    assert built["mcp_servers"]["resources"]["url"] == "http://127.0.0.1:9/mcp"
    assert built["mcp_servers"]["resources"]["required"] is True
