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

"""Map the names harnesses give MCP tools back to the MCP server and tool they stand for.

Each harness shows its model an MCP tool under its own name (Claude Code ``mcp__<server>__<tool>``, OpenClaw
``<server>__<tool>``, older Hermes ``mcp_<server>_<tool>``). A verifier knows only the tool's own name, so an
agent adapter declares its harness's scheme as an `MCPToolNaming` and renames the MCP calls of a response to
Gym's ``mcp__<server>__<tool>`` before verification; the resources server strips its own ``mcp__<server>__``
prefix (`normalize_tool_name`).

A name is resolved against the MCP servers Gym configured for the session, never by splitting it on a
separator: ``mcp_workplace_assistant_email_reply_email`` has six places a pattern could cut it, and one server
named ``workplace_assistant``.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple, Optional


class MCPToolIdentity(NamedTuple):
    """One MCP tool: the session's name for its server, and the tool's name as the harness reported it."""

    server: str
    tool: str

    @property
    def gym_name(self) -> str:
        """Gym's name for the tool in a trajectory, which the tool's resources server strips before verify."""
        return f"mcp__{self.server}__{self.tool}"


@dataclass(frozen=True, kw_only=True)
class MCPToolNaming:
    """How a harness names an MCP tool for its model: ``<prefix><server><separator><tool>``.

    ``unsafe`` is a regular expression for the server-name characters the harness writes as ``_``.
    """

    prefix: str = ""
    separator: str
    unsafe: Optional[str] = None

    def server_prefix(self, server: str) -> str:
        """What every tool name of `server` starts with under this scheme."""
        written = re.sub(self.unsafe, "_", server) if self.unsafe else server
        return f"{self.prefix}{written}{self.separator}"

    def resolve(self, name: str, servers: Iterable[str]) -> Optional[MCPToolIdentity]:
        """The MCP tool a harness tool name stands for, or None for a tool of no server in `servers`.

        `servers` are the names the session's MCP servers were configured under. The longest matching server wins,
        so a server whose name extends another's (``store`` and ``store_b``) keeps its own tools. Two servers can
        still share a name when one serves ``b_x`` and the other is named ``<one>_b`` under a ``_`` separator; only
        the servers' tool lists tell those apart, and adapters whose harness joins with ``_`` refuse such grants.
        """
        for server in sorted(servers, key=len, reverse=True):
            prefix = self.server_prefix(server)
            if name.startswith(prefix) and len(name) > len(prefix):
                return MCPToolIdentity(server, name[len(prefix) :])
        return None


def name_mcp_tool_calls(output: Iterable[object], naming: MCPToolNaming, servers: Iterable[str]) -> None:
    """Rename, in place, each function call in `output` that `naming` resolves to Gym's name for its MCP tool.

    Other items, and calls of tools that belong to no server in `servers` (the harness's own tools), keep their
    names. The model's own names stay in the captured model calls.
    """
    servers = list(servers)
    if not servers:
        return
    for item in output:
        if getattr(item, "type", None) != "function_call":
            continue
        identity = naming.resolve(item.name, servers)
        if identity is not None:
            item.name = identity.gym_name
