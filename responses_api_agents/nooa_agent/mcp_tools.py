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
"""Hand Gym's MCP tool grants to a NOOA agent.

An agent class whose constructor takes ``mcp_servers`` (Atom's ``AtomHarness``) connects the servers itself and
gets their definitions. Any other NOOA agent gets each server as ``self.<name>``: a ``nooa.mcp`` tool object with
one typed method per tool, connected here before the agent is built.
"""

from __future__ import annotations

import inspect
import keyword
import logging
import re
from collections.abc import Sequence
from typing import Any

from nemo_gym.server_runtime import DirectHTTPToolAccess, MCPToolAccess


logger = logging.getLogger(__name__)

MCP_SERVERS_KWARG = "mcp_servers"
_DIRECT_HTTP_SUFFIX = ".direct_http"


def select_mcp_grants(accesses: Sequence[MCPToolAccess], direct: DirectHTTPToolAccess | None) -> list[MCPToolAccess]:
    """The MCP grants to use, dropping an optional one that duplicates the direct HTTP grant in use.

    An environment that offers both transports grants ``<server>.direct_http`` and ``<server>`` (MCP), each
    optional, for the same tools. NOOA keeps the direct grant then, so the model does not see every tool twice.
    """
    duplicate = None
    if direct is not None and direct.name.endswith(_DIRECT_HTTP_SUFFIX):
        duplicate = direct.name.removesuffix(_DIRECT_HTTP_SUFFIX)
    return [access for access in accesses if access.required or access.name != duplicate]


def mcp_definition(access: MCPToolAccess) -> dict[str, Any]:
    """The inline server definition an agent that connects MCP servers itself receives."""
    return {
        "url": str(access.connection.url),
        "headers": dict(access.connection.headers),
        "transport": "streamable-http",
        "required": access.required,
    }


def accepts_mcp_servers(agent_class: type) -> bool:
    """Whether ``agent_class`` connects Gym's MCP grants itself (its constructor takes ``mcp_servers``)."""
    try:
        parameters = inspect.signature(agent_class.__init__).parameters
    except (TypeError, ValueError):
        return False
    return MCP_SERVERS_KWARG in parameters


def merge_mcp_definitions(init_kwargs: dict[str, Any], accesses: Sequence[MCPToolAccess]) -> None:
    """Add the grants to ``init_kwargs["mcp_servers"]``; a name the configuration already uses is refused."""
    configured = dict(init_kwargs.get(MCP_SERVERS_KWARG) or {})
    for access in accesses:
        # The agent attaches the server as ``self.<name>``, so it gets the attribute-safe form of the grant name.
        name = mcp_attribute_name(access.name)
        if name in configured:
            raise ValueError(f"MCP grant {access.name!r} collides with another MCP server named {name!r}")
        configured[name] = mcp_definition(access)
    init_kwargs[MCP_SERVERS_KWARG] = configured


def mcp_attribute_name(name: str) -> str:
    """``self.<attribute>`` for a grant name: characters other than letters, digits and ``_`` become ``_``."""
    attribute = re.sub(r"[^0-9A-Za-z_]", "_", name)
    if not attribute.isidentifier() or keyword.iskeyword(attribute) or attribute.startswith("_"):
        raise ValueError(f"MCP grant name {name!r} does not map to a public Python attribute")
    return attribute


async def connect_mcp_tools(accesses: Sequence[MCPToolAccess]) -> dict[str, Any]:
    """Connect each granted server and list its tools; return ``{attribute: tool object}``.

    A required server that cannot be reached fails the rollout; an optional one is skipped with a warning.
    Errors name the server, never its headers (they carry the episode token).
    """
    from nooa.mcp import MCPManager

    tools: dict[str, Any] = {}
    for access in accesses:
        attribute = mcp_attribute_name(access.name)
        if attribute in tools:
            raise ValueError(f"MCP grants {access.name!r} and another grant both map to self.{attribute}")
        try:
            tools[attribute] = await MCPManager.create_url_server(
                access.name,
                str(access.connection.url),
                headers=dict(access.connection.headers),
                transport="streamable-http",
            )
        except Exception as error:
            message = f"MCP server {access.name!r} could not be connected: {type(error).__name__}"
            if access.required:
                raise RuntimeError(message) from None
            logger.warning("%s; continuing without this optional grant", message)
    return tools
