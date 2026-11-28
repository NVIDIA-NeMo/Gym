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

"""Record which MCP server and tool each harness tool name of a response stands for.

Each harness shows its model an MCP tool under its own name (Claude Code ``mcp__<server>__<tool>``, OpenClaw
``<server>__<tool>``, OpenCode ``<server>_<tool>``). A verifier knows only the tool's own name. An agent adapter
declares its harness's scheme as an `MCPToolNaming` and calls `record_mcp_tool_identities` on its response: the
function calls keep the names the model emitted, and the response's metadata gains the (server, tool) of each
emitted name. A resources server that serves its tools over MCP reads that record at ``/verify`` and shows its
verifier the tool's own name; the stored rollout keeps the emitted names and the record.

A name is resolved against the MCP servers Gym configured for the session, never by splitting it on a
separator: ``mcp_workplace_assistant_email_reply_email`` has six places a pattern could cut it, and one server
named ``workplace_assistant``. A name that two of the session's servers could have produced is not resolved.
"""

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, Optional

from nemo_gym.core.responses_api_types import NeMoGymResponse
from nemo_gym.server_runtime.base_resources_server import MCP_TOOL_IDENTITIES_METADATA_KEY


class MCPToolIdentity(NamedTuple):
    """One MCP tool: the session's name for its server, and the tool's name as the harness reported it."""

    server: str
    tool: str


@dataclass(frozen=True, kw_only=True)
class MCPToolNaming:
    """How a harness names an MCP tool for its model: ``<prefix><server><separator><tool>``.

    The harness writes a server's name with every character matching ``unsafe`` replaced by ``_``, or as
    ``written_servers`` says: a function from the session's server names, in the order the harness was configured
    with them, to the name the harness writes for each. A name of ``max_length`` characters or more may have been
    cut by the harness and is not resolved.
    """

    prefix: str = ""
    separator: str
    unsafe: Optional[str] = None
    written_servers: Optional[Callable[[Sequence[str]], Mapping[str, str]]] = None
    max_length: Optional[int] = None

    def resolve(self, name: str, servers: Iterable[str]) -> Optional[MCPToolIdentity]:
        """The MCP tool a harness tool name stands for, or None.

        `servers` are the names the session's MCP servers were configured under, in configuration order. None is
        the answer for a tool of no such server (the harness's own tools), for a name the harness may have cut,
        and for a name that more than one server's prefix matches: two servers the harness writes alike, or
        ``store`` serving ``b_x`` beside ``store_b`` serving ``x`` under a ``_`` separator. Only the servers' tool
        lists tell those apart, and adapters whose harness joins with ``_`` refuse such grants at seed.
        """
        if self.max_length is not None and len(name) >= self.max_length:
            return None
        servers = list(servers)
        if self.written_servers is not None:
            written = self.written_servers(servers)
        else:
            written = {server: re.sub(self.unsafe, "_", server) if self.unsafe else server for server in servers}
        matches = []
        for server in servers:
            prefix = f"{self.prefix}{written[server]}{self.separator}"
            if name.startswith(prefix) and len(name) > len(prefix):
                matches.append(MCPToolIdentity(server, name[len(prefix) :]))
        return matches[0] if len(matches) == 1 else None


def record_mcp_tool_identities(response: NeMoGymResponse, naming: MCPToolNaming, servers: Iterable[str]) -> None:
    """Record in `response`'s metadata the MCP server and tool behind each function call `naming` resolves.

    The calls keep the names the model emitted. Calls of tools that belong to no server in `servers` (the
    harness's own tools) are not recorded, and a response without a resolved call is left as it is.
    """
    servers = list(servers)
    identities = {}
    for item in response.output if servers else []:
        if getattr(item, "type", None) == "function_call" and item.name not in identities:
            identity = naming.resolve(item.name, servers)
            if identity is not None:
                identities[item.name] = list(identity)
    if identities:
        response.metadata = {**(response.metadata or {}), MCP_TOOL_IDENTITIES_METADATA_KEY: json.dumps(identities)}
