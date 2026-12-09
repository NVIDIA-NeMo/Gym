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
from typing import NamedTuple

from nemo_gym.core.mcp_tool_identities import (
    MCP_TOOL_IDENTITIES_METADATA_KEY,
    UNRESOLVED_MCP_TOOL_NAMES_METADATA_KEY,
)
from nemo_gym.core.responses_api_types import NeMoGymResponse
from nemo_gym.trajectory.trajectory_record import AgentObservationBundle, ObservationGap, ToolCallObservation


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
    unsafe: str | None = None
    written_servers: Callable[[Sequence[str]], Mapping[str, str]] | None = None
    max_length: int | None = None

    def resolve(self, name: str, servers: Iterable[str]) -> MCPToolIdentity | None:
        """The MCP tool a harness tool name stands for, or None.

        `servers` are the names the session's MCP servers were configured under, in configuration order. None is
        the answer for a tool of no such server (the harness's own tools), for a name the harness may have cut,
        and for a name that more than one server's prefix matches: two servers the harness writes alike, or
        ``store`` serving ``b_x`` beside ``store_b`` serving ``x`` under a ``_`` separator. Only the servers' tool
        lists tell those apart, and adapters whose harness joins with ``_`` refuse such grants at seed.
        """
        matches = self._matches(name, servers)
        cut = self.max_length is not None and len(name) >= self.max_length
        return matches[0] if len(matches) == 1 and not cut else None

    def is_unresolved(self, name: str, servers: Iterable[str]) -> bool:
        """Whether `name` is a tool of one of `servers` that `resolve` cannot name: the harness may have cut it, or
        more than one server's prefix matches it. False for a tool of no such server."""
        servers = list(servers)
        return bool(self._matches(name, servers)) and self.resolve(name, servers) is None

    def _matches(self, name: str, servers: Iterable[str]) -> list[MCPToolIdentity]:
        """The tool `name` would be on each server whose prefix it carries."""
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
        return matches


def record_mcp_tool_identities(response: NeMoGymResponse, naming: MCPToolNaming, servers: Iterable[str]) -> None:
    """Record in `response`'s metadata the MCP server and tool behind each function call `naming` resolves.

    The calls keep the names the model emitted. Calls of tools that belong to no server in `servers` (the
    harness's own tools) are not recorded, and a response without a resolved call is left as it is. A name that
    belongs to one of `servers` but cannot be resolved is recorded as unresolved, so the rollout says that a
    verifier checking for the tool's own name would not find that call.
    """
    servers = list(servers)
    identities: dict[str, list[str]] = {}
    unresolved: list[str] = []
    for item in response.output if servers else []:
        if getattr(item, "type", None) != "function_call" or item.name in identities or item.name in unresolved:
            continue
        identity = naming.resolve(item.name, servers)
        if identity is not None:
            identities[item.name] = list(identity)
        elif naming.is_unresolved(item.name, servers):
            unresolved.append(item.name)
    recorded = {}
    if identities:
        recorded[MCP_TOOL_IDENTITIES_METADATA_KEY] = json.dumps(identities)
    if unresolved:
        recorded[UNRESOLVED_MCP_TOOL_NAMES_METADATA_KEY] = json.dumps(unresolved)
    if recorded:
        response.metadata = {**(response.metadata or {}), **recorded}


def resolve_observed_mcp_tools(
    observations: AgentObservationBundle, naming: MCPToolNaming, server_lists: Iterable[Sequence[str]]
) -> AgentObservationBundle:
    """`observations` with the MCP server and tool of each tool call `naming` resolves.

    A session's observations hold every tool call of the session: those of each activation, and those a
    subagent made, which no response lists. Each call keeps the name the model emitted as ``tool_name`` and gains
    ``mcp_server`` and ``mcp_tool``.

    `server_lists` are the server lists the harness ran with during the session, each in configuration order: an
    activation that skipped a server that did not connect ran with a shorter list, and the harness may then have
    written the remaining names differently. A name gets a server and tool only when every list that knows it
    gives the same ones. Any other name of the session's servers is added as an ``mcp_tool_name_unresolved`` gap,
    once per name.
    """
    lists = [list(servers) for servers in server_lists if servers]
    if not lists:
        return observations
    resolved: dict[str, MCPToolIdentity | None] = {}

    def identity(name: str) -> MCPToolIdentity | None:
        if name not in resolved:
            found = {naming.resolve(name, servers) for servers in lists} - {None}
            undecided = any(naming.is_unresolved(name, servers) for servers in lists)
            resolved[name] = found.pop() if len(found) == 1 and not undecided else None
            if resolved[name] is None and (found or undecided):
                unresolved.append(name)
        return resolved[name]

    records = []
    unresolved: list[str] = []
    for record in observations.records:
        if isinstance(record, ToolCallObservation) and record.tool_name and record.mcp_tool is None:
            found = identity(record.tool_name)
            if found is not None:
                record = record.model_copy(update={"mcp_server": found.server, "mcp_tool": found.tool})
        records.append(record)
    reported = {gap.detail for gap in observations.gaps if gap.code == "mcp_tool_name_unresolved"}
    gaps = [
        ObservationGap(code="mcp_tool_name_unresolved", detail=name) for name in unresolved if name not in reported
    ]
    return observations.model_copy(update={"records": records, "gaps": [*observations.gaps, *gaps]})
