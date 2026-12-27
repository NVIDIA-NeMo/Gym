# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expose OSWorld as a goal-level MCP tool inside one isolated task VM."""

import argparse
from typing import Annotated

import mcp.server
import uvicorn
from mcp.types import ToolAnnotations
from pydantic import StringConstraints
from starlette.applications import Starlette

from responses_api_agents.osworld_agent.delegation import DelegationResult, OSWorldDelegate


_LOOPBACK = "127.0.0.1"
Goal = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8192)]


def create_app(delegate: OSWorldDelegate) -> Starlette:
    """Give the parent harness a single tool bound to the current desktop."""
    # Gym supports both SDK versions. The HTTP settings moved in MCP 2.
    if hasattr(mcp.server, "MCPServer"):
        server = mcp.server.MCPServer("gym-harness")
    else:
        from mcp.server.fastmcp import FastMCP

        server = FastMCP("gym-harness", host=_LOOPBACK, stateless_http=True, json_response=True)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, idempotentHint=False, destructiveHint=True))
    async def osworld_run(goal: Goal) -> DelegationResult:
        """Delegate a natural-language goal on the current desktop. Wait for it to finish before using the desktop.
        'done' is the specialist's report, never a verifier score. A timeout may leave partial changes.
        """
        return await delegate.run_on_session(goal)

    if hasattr(mcp.server, "MCPServer"):
        return server.streamable_http_app(host=_LOOPBACK, stateless_http=True, json_response=True)
    return server.streamable_http_app()


def main() -> None:
    """Start one adapter in a prepared OSWorld guest for the lifetime of its parent harness."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="OSWorld specialist model on the Gym model server")
    parser.add_argument("--model-base-url", required=True, help="Episode-scoped model server URL ending in /v1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--guest-port", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--timeout-seconds", type=int, default=600)
    parser.add_argument("--image-block-k", type=int, default=10)
    parser.add_argument("--image-boundary-s", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.guest_port <= 65535 or args.port == args.guest_port:
        parser.error("Choose distinct MCP and guest ports between 1 and 65535")

    from desktop_env.controllers.python import PythonController

    from responses_api_agents.osworld_agent.app import _build_messages_model_fn

    controller = PythonController(vm_ip=_LOOPBACK, server_port=args.guest_port)
    controller.retry_times = 1  # The guest may already have executed an action whose reply was lost.
    call_model = _build_messages_model_fn(
        base_url=args.model_base_url, model_name=args.model, api_key="", model_timeout_s=args.timeout_seconds
    )

    delegate = OSWorldDelegate(
        controller,
        model=args.model,
        messages_model_fn=call_model,
        max_steps=args.max_steps,
        timeout_seconds=args.timeout_seconds,
        image_block_k=args.image_block_k,
        image_boundary_s=args.image_boundary_s,
    )
    uvicorn.run(create_app(delegate), host=_LOOPBACK, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
