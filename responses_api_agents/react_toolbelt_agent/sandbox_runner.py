# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Integrates Mercor's run_toolbelt.py (CC BY 4.0) and ReActAgent (Apache-2.0), loaded from the runtime.
# https://huggingface.co/datasets/mercor/apex-agents-pro/tree/bf0de4575ba21dd0e51eeac45e23d194b9fc9012/agents/react_toolbelt_harbor
# https://github.com/Mercor-Intelligence/archipelago/tree/888cfeef61d2b2244e9db2abd33d4241aa155c85/agents/runner/agents/react_toolbelt_agent
"""Bridge one borrowed sandbox to the pinned harness. This interpreter has no Gym installation."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from functools import partial
from pathlib import Path
from typing import Any

import httpx
from httpx_aiohttp import AiohttpTransport, HttpxAiohttpClient


def _mcp_http(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
    *,
    follow_redirects: bool = True,
) -> HttpxAiohttpClient:
    # Some applications redirect /mcp to /mcp/. Never take grant headers to another origin.
    origin = httpx.URL(url)

    async def check_origin(request: httpx.Request) -> None:
        target = request.url
        if (target.scheme, target.host, target.port) != (origin.scheme, origin.host, origin.port):
            raise ValueError("Cross-origin MCP redirect refused")

    return HttpxAiohttpClient(
        headers=headers,
        auth=auth,
        timeout=timeout or httpx.Timeout(30, read=300),
        follow_redirects=follow_redirects,
        trust_env=False,
        event_hooks={"request": [check_origin]},
    )


async def _run(config: dict[str, Any], grants: list[dict[str, Any]]) -> dict[str, Any]:
    # Use LiteLLM's bundled prices and encodings, even in pods with no external egress.
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    os.environ.pop("CUSTOM_TIKTOKEN_CACHE_DIR", None)
    for key in tuple(os.environ):
        if key.startswith(("LLM_GATEWAY_", "LITELLM_PROXY_", "OPENAI_")):
            del os.environ[key]
    import litellm
    import run_toolbelt
    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport
    from fastmcp.mcp_config import MCPConfig, RemoteMCPServer
    from loguru import logger
    from runner.agents.react_toolbelt_agent import main as toolbelt
    from runner.utils.logging.terminal_error import pop_terminal_fault, terminal_error_sink
    from runner.utils.mcp import probe_gateway_health

    # The upstream diagnostic opens a separate client after a tool timeout or connection failure.
    # Keep its authenticated request off inherited proxies, just like the FastMCP connections.
    async def probe(
        gateway_schema: dict[str, Any], *, reason: str, transport: httpx.AsyncBaseTransport | None = None
    ) -> bool:
        return await probe_gateway_health(
            gateway_schema, reason=reason, transport=transport or AiohttpTransport(trust_env=False)
        )

    toolbelt.probe_gateway_health = probe

    class Server(RemoteMCPServer):
        def to_transport(self) -> StreamableHttpTransport:
            return StreamableHttpTransport(
                self.url, headers=self.headers, httpx_client_factory=partial(_mcp_http, self.url)
            )

    servers = MCPConfig()
    for grant in grants:
        connection = grant["connection"]
        servers.add_server(grant["name"], Server(url=connection["url"], headers=connection["headers"]))
    urls = {grant["name"]: grant["connection"]["url"] for grant in grants}
    run_toolbelt.mcp_servers_ctx.set(urls)
    run_toolbelt._surface_stream_failures()
    trajectory_id = config["trajectory_id"]
    model = "openai/" + config["model"]
    base_url = config["base_url"].rstrip("/")
    calls: list[dict[str, Any]] = []
    error_status = None
    missing = list(urls)
    required = {grant["name"] for grant in grants if grant["required"]}

    async def check_request(request: httpx.Request) -> None:
        if request.url != httpx.URL(base_url + "/chat/completions"):
            raise ValueError("Expected the episode's model server endpoint")

    async def record(response: httpx.Response) -> None:
        # Count ReSum calls too. Archipelago's UsageTracker counts only the main loop.
        nonlocal error_status
        error_status = response.status_code if response.is_error else None
        if response.is_success:
            await response.aread()
            reply = response.json()
            calls.append({"id": reply.get("id"), "usage": reply.get("usage")})

    class Agent(run_toolbelt.ReActAgent):
        async def _initialize_tools(self, client: Any) -> None:
            await super()._initialize_tools(client)
            # FastMCP silently skips unreachable members of a multi-server config. Refuse a partial catalog.
            for name in missing.copy():
                if self.all_tools and (len(urls) == 1 or any(t.startswith(name + "_") for t in self.all_tools)):
                    missing.remove(name)
            if required.intersection(missing):
                raise ConnectionError("Required MCP tools unavailable")
            if self.all_tools.keys() & (toolbelt.META_TOOL_NAMES | {toolbelt.FINAL_ANSWER_TOOL_NAME}):
                raise ValueError("MCP tool name conflicts with a built-in Toolbelt tool")

    agent = Agent(
        run_toolbelt.AgentRunInput(
            trajectory_id=trajectory_id,
            initial_messages=[
                {"role": "system", "content": config["system_prompt"]},
                {"role": "user", "content": config["instruction"]},
            ],
            mcp_gateway_url=next(iter(urls.values())),
            mcp_gateway_auth_token=None,
            orchestrator_model=model,
            orchestrator_extra_args={
                **config["orchestrator_extra_args"],
                "api_base": base_url,
                "api_key": "EMPTY",
                # A local alias has no capabilities entry in LiteLLM's provider catalog.
                "allowed_openai_params": ["reasoning_effort"],
            },
            agent_config_values=config["agent_config"],
        )
    )
    # Keep FastMCP's own namespace, session, reconnect and dispatch logic.
    agent.mcp_client = Client(servers)
    # Archipelago also consults the schema for health probes after a gateway failure.
    for grant in grants:
        agent._gateway_schema["mcpServers"][grant["name"]]["headers"] = grant["connection"]["headers"]
    logger.add(terminal_error_sink, level="ERROR")
    async with HttpxAiohttpClient(
        trust_env=False, event_hooks={"request": [check_request], "response": [record]}
    ) as http:
        litellm.aclient_session = http
        with logger.contextualize(trajectory_id=trajectory_id):
            task = asyncio.create_task(agent.run())
            loop = asyncio.get_running_loop()
            loop.add_signal_handler(signal.SIGTERM, task.cancel)
            try:
                output = await task
            finally:
                loop.remove_signal_handler(signal.SIGTERM)

    status = output.status.value
    # The harness can receive SIGTERM while closing MCP sessions after it accepted final_answer.
    if status == "cancelled" and agent._finalized:
        status = "completed"
    extra = {
        "trajectory_id": trajectory_id,
        "archipelago_commit": config["archipelago_commit"],
        "agent_config": config["agent_config"],
        "status": status,
        "fault": pop_terminal_fault(trajectory_id),
        "usage": output.usage,
        "time_elapsed": output.time_elapsed,
        "calls": calls,
        "model_error_status": error_status,
        "missing_servers": [name for name in missing if name in required],
        "skipped_servers": [name for name in missing if name not in required],
        "compactions": (output.output or {}).get("compactions", []),
    }
    return run_toolbelt.to_atif(output.messages, model, agent._final_answer or output.final_answer, extra)


def main(path: Path) -> None:
    """Write the harness's ATIF v1.7 report outside the task workspace."""
    path = path.resolve()
    # Libraries that look for .env in the working directory must not read task files.
    os.chdir(path.parent)
    os.environ["HOME"] = str(path.parent)
    grants = path.with_name("grants.json")
    try:
        accesses = json.loads(grants.read_text())
    finally:
        grants.unlink(missing_ok=True)
    trajectory = asyncio.run(_run(json.loads(path.read_text()), accesses))
    path.with_name("trajectory.json").write_text(json.dumps(trajectory, default=str))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
