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
"""A ``BaseEnvironmentServerWithTools`` whose episodes call their own tools through the server's public port.

Only ``test_episode_tools_routing_e2e.py`` runs it.
Its directory is on that test's PYTHONPATH, under the ``environment_servers`` namespace,
so uvicorn can import it as ``environment_servers.tool_counter.app`` in each worker.
"""

import asyncio
import json
import os
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, Optional

import aiohttp
import httpx
from fastapi import Body
from pydantic import BaseModel

from nemo_gym.config.config_types import AggregateMetrics, AggregateMetricsRequest
from nemo_gym.core.episode_types import BaseEpisodeRequest, BaseEpisodeResponse
from nemo_gym.server_runtime.base_environment_server import BaseEnvironmentServerWithTools, CleanupContext
from nemo_gym.server_runtime.episode_tools import TypedToolset, episode_tool
from nemo_gym.server_runtime.tool_access import DirectHTTPToolAccess, MCPToolAccess
from nemo_gym.utils.server_process import is_nemo_gym_fastapi_entrypoint


class CounterTask(BaseModel):
    calls: int = 0
    # Where to write the episode's grant and worker, for a test that needs them while the episode runs.
    grant_file: Optional[str] = None
    # How long the episode keeps serving its tools after its calls.
    hold_seconds: float = 0
    # How the episode calls its tools: as simple_agent does, or as an MCP-only harness such as Codex does.
    transport: Literal["direct_http", "mcp"] = "direct_http"


class CounterRequest(BaseEpisodeRequest[CounterTask]):
    pass


class CounterResult(BaseModel):
    owner_pid: int
    statuses: list[int]
    # The worker that ran each call, as the tool reported it; None for a call that did not run.
    ran_on: list[Optional[int]]
    total: int
    # The tools the episode listed over MCP; empty over direct HTTP.
    listed: list[str] = []


class CounterResponse(BaseEpisodeResponse[CounterResult]):
    pass


class Amount(BaseModel):
    amount: int


class Counter:
    def __init__(self) -> None:
        self.total = 0

    @episode_tool
    async def add(self, arguments: Amount) -> dict[str, int]:
        """Add an amount to the episode's total, and report the worker that ran the call."""
        self.total += arguments.amount
        return {"total": self.total, "pid": os.getpid()}


class ToolCounterServer(BaseEnvironmentServerWithTools[CounterRequest, CounterResponse]):
    request_model = CounterRequest
    response_model = CounterResponse

    async def run(self, request: CounterRequest, cleanup: CleanupContext) -> CounterResponse:
        task = request.task.task_input
        counter = Counter()
        served = await self.serve_tools(request, TypedToolset(counter), cleanup)
        grant = next(access for access in served.tool_accesses if isinstance(access, DirectHTTPToolAccess))
        base_url = str(grant.base_url).rstrip("/")
        headers = dict(grant.headers)
        if task.grant_file is not None:
            Path(task.grant_file).write_text(
                json.dumps({"headers": headers, "base_url": base_url, "pid": os.getpid()})
            )
        statuses: list[int] = []
        ran_on: list[Optional[int]] = []
        listed: list[str] = []
        if task.transport == "mcp":
            mcp_grant = next(access for access in served.tool_accesses if isinstance(access, MCPToolAccess))
            listed = await _call_over_mcp(mcp_grant, task.calls, statuses, ran_on)
        else:
            # Not Gym's shared client: a new connection for each call, so the kernel hands each one to any worker.
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(force_close=True)) as client:
                for _ in range(task.calls):
                    async with client.post(f"{base_url}/add", json={"amount": 1}, headers=headers) as reply:
                        statuses.append(reply.status)
                        ran_on.append((await reply.json()).get("pid"))
        await asyncio.sleep(task.hold_seconds)
        return CounterResponse(
            episode_id=request.episode_id,
            task_id=request.task.task_id,
            result=CounterResult(
                owner_pid=os.getpid(), statuses=statuses, ran_on=ran_on, total=counter.total, listed=listed
            ),
        )

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        return AggregateMetrics()


def _mcp_http_client_module() -> ModuleType:
    """The HTTP client package the installed MCP SDK takes: httpx2 for MCP 2, httpx for MCP 1."""
    if version("mcp").startswith("2."):
        import httpx2

        return httpx2
    return httpx


def _new_connection_per_request(headers: dict[str, str]) -> Any:
    """The MCP SDK's client without keep-alive, so the kernel hands each MCP request to any worker."""
    http_client_module = _mcp_http_client_module()
    return http_client_module.AsyncClient(
        headers=headers,
        timeout=http_client_module.Timeout(30, read=300),
        limits=http_client_module.Limits(max_keepalive_connections=0),
    )


async def _call_over_mcp(
    grant: MCPToolAccess, calls: int, statuses: list[int], ran_on: list[Optional[int]]
) -> list[str]:
    """List the episode's tools and call ``add`` over MCP, as an MCP-only harness does; return the listed names."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async with _new_connection_per_request(dict(grant.connection.headers)) as client:
        async with streamable_http_client(str(grant.connection.url), http_client=client) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                listed = [tool.name for tool in (await session.list_tools()).tools]
                for _ in range(calls):
                    # MCP 1 and 2 name the result's attributes differently but serialize the same wire fields.
                    result = (await session.call_tool("add", {"amount": 1})).model_dump(by_alias=True)
                    statuses.append(500 if result["isError"] else 200)
                    ran_on.append(None if result["isError"] else json.loads(result["content"][0]["text"]).get("pid"))
    return listed


if __name__ == "__main__":
    ToolCounterServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = ToolCounterServer.run_webserver()  # noqa: F401
