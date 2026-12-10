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
from dataclasses import dataclass, field
from typing import NamedTuple

from nemo_gym.core.mcp_tool_identities import (
    MCP_TOOL_IDENTITIES_METADATA_KEY,
    MCP_TOOL_NAME_PREFIXES_METADATA_KEY,
    UNRESOLVED_MCP_TOOL_NAMES_METADATA_KEY,
    match_mcp_tool_name,
)
from nemo_gym.core.responses_api_types import NeMoGymResponse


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
        identity, _ = match_mcp_tool_name(name, self.prefixes(servers), self.max_length)
        return MCPToolIdentity(*identity) if identity is not None else None

    def is_unresolved(self, name: str, servers: Iterable[str]) -> bool:
        """Whether `name` is a tool of one of `servers` that `resolve` cannot name: the harness may have cut it, or
        more than one server's prefix matches it. False for a tool of no such server."""
        identity, known = match_mcp_tool_name(name, self.prefixes(servers), self.max_length)
        return known and identity is None

    def prefixes(self, servers: Iterable[str]) -> dict[str, str | None]:
        """What an emitted name starts with for each of `servers`, to that server; None where two share it."""
        servers = list(servers)
        if self.written_servers is not None:
            written = self.written_servers(servers)
        else:
            written = {server: re.sub(self.unsafe, "_", server) if self.unsafe else server for server in servers}
        prefixes: dict[str, str | None] = {}
        for server in servers:
            prefix = f"{self.prefix}{written[server]}{self.separator}"
            prefixes[prefix] = server if prefix not in prefixes else None
        return prefixes


@dataclass
class SessionMCPToolNames:
    """What an agent session has recorded on its responses so far, so each response speaks for the whole session.

    A continued session answers several activations, and the last response is the one a rollout keeps. An
    activation that skipped a server ran with a shorter server list, under which the harness may have written the
    remaining names differently: a prefix or an emitted name that two activations give to different servers stands
    for neither.
    """

    prefixes: dict[str, str | None] = field(default_factory=dict)
    identities: dict[str, list[str] | None] = field(default_factory=dict)


def record_mcp_tool_identities(
    response: NeMoGymResponse,
    naming: MCPToolNaming,
    servers: Iterable[str],
    *,
    session: SessionMCPToolNames | None = None,
) -> None:
    """Record in `response`'s metadata the MCP server and tool behind each function call `naming` resolves.

    The calls keep the names the model emitted. Calls of tools that belong to no server in `servers` (the
    harness's own tools) are not recorded. A name that belongs to one of `servers` but cannot be resolved is
    recorded as unresolved, so the rollout says that a verifier checking for the tool's own name would not find
    that call. The prefixes `naming` gives `servers` are recorded too: they resolve the session's tool calls that
    no response lists, such as a subagent's.

    `servers` are the MCP servers the harness ran this activation with, in configuration order: grants it skipped
    left out, its own servers added. With `session`, the record also holds what the session's earlier responses
    recorded, and `session` is updated. A response of a session without MCP servers is left as it is.
    """
    servers = list(servers)
    prefixes = naming.prefixes(servers)
    identities: dict[str, list[str] | None] = {}
    for item in response.output if servers else []:
        if getattr(item, "type", None) != "function_call" or item.name in identities:
            continue
        identity, known = match_mcp_tool_name(item.name, prefixes, naming.max_length)
        if known:
            identities[item.name] = list(identity) if identity is not None else None
    if session is not None:
        for prefix, server in prefixes.items():
            session.prefixes[prefix] = server if session.prefixes.get(prefix, server) == server else None
        for name, identity in identities.items():
            session.identities[name] = identity if session.identities.get(name, identity) == identity else None
        prefixes, identities = session.prefixes, session.identities
    if not prefixes:
        return
    recorded = {
        MCP_TOOL_NAME_PREFIXES_METADATA_KEY: json.dumps({"prefixes": prefixes, "max_length": naming.max_length})
    }
    resolved = {name: identity for name, identity in identities.items() if identity is not None}
    unresolved = [name for name, identity in identities.items() if identity is None]
    if resolved:
        recorded[MCP_TOOL_IDENTITIES_METADATA_KEY] = json.dumps(resolved)
    if unresolved:
        recorded[UNRESOLVED_MCP_TOOL_NAMES_METADATA_KEY] = json.dumps(unresolved)
    response.metadata = {**(response.metadata or {}), **recorded}
