# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The MCP server and tool behind each harness tool name of a response, as an agent adapter recorded them."""

import json
from collections.abc import Mapping


# Response metadata key under which an agent adapter records which MCP server and tool each harness tool name
# stands for: a JSON object of emitted name to [server, tool]. The response keeps the names the model emitted.
MCP_TOOL_IDENTITIES_METADATA_KEY = "nemo_gym_mcp_tool_identities"
# Response metadata key for the emitted names that belong to one of the session's MCP servers but could not be
# resolved to one tool: a JSON array. The harness may have cut such a name, or two servers could have produced it.
UNRESOLVED_MCP_TOOL_NAMES_METADATA_KEY = "nemo_gym_mcp_tool_names_unresolved"
# Response metadata key for how the harness named the MCP servers it ran with: a JSON object with ``prefixes``,
# each emitted-name prefix to its server (null where the session ran with two servers under one prefix), and
# ``max_length``, the length from which the harness may have cut a name (null if it cuts none). A session's
# observations hold tool calls no response lists, such as a subagent's; their names resolve by these prefixes.
MCP_TOOL_NAME_PREFIXES_METADATA_KEY = "nemo_gym_mcp_tool_name_prefixes"


def recorded_mcp_tool_identities(response: object) -> dict[str, tuple[str, str]]:
    """The (server, tool) an agent adapter recorded for each emitted tool name of `response`; empty if none.

    `response` is a response object or its JSON form. A malformed record is ignored whole, so its names are read
    as tools of no MCP server.
    """
    metadata = response.get("metadata") if isinstance(response, Mapping) else getattr(response, "metadata", None)
    recorded = metadata.get(MCP_TOOL_IDENTITIES_METADATA_KEY) if isinstance(metadata, Mapping) else None
    if not isinstance(recorded, str):
        return {}
    try:
        identities = json.loads(recorded)
    except ValueError:
        return {}
    if not isinstance(identities, dict) or not all(
        isinstance(pair, list) and len(pair) == 2 and all(isinstance(part, str) for part in pair)
        for pair in identities.values()
    ):
        return {}
    return {name: (pair[0], pair[1]) for name, pair in identities.items()}


def unresolved_mcp_tool_names(response: object) -> list[str]:
    """The emitted names an agent adapter recorded as MCP tool names it could not resolve; empty if none.

    A verifier that checks for a tool by its own name does not find a call under such a name.
    """
    metadata = response.get("metadata") if isinstance(response, Mapping) else getattr(response, "metadata", None)
    recorded = metadata.get(UNRESOLVED_MCP_TOOL_NAMES_METADATA_KEY) if isinstance(metadata, Mapping) else None
    if not isinstance(recorded, str):
        return []
    try:
        names = json.loads(recorded)
    except ValueError:
        return []
    return names if isinstance(names, list) and all(isinstance(name, str) for name in names) else []


def recorded_mcp_tool_name_prefixes(response: object) -> tuple[dict[str, str | None], int | None]:
    """The emitted-name prefix of each MCP server the harness ran with, and the length from which it may cut a name.

    Empty if the agent adapter recorded none. A malformed record is ignored whole.
    """
    metadata = response.get("metadata") if isinstance(response, Mapping) else getattr(response, "metadata", None)
    recorded = metadata.get(MCP_TOOL_NAME_PREFIXES_METADATA_KEY) if isinstance(metadata, Mapping) else None
    if not isinstance(recorded, str):
        return {}, None
    try:
        table = json.loads(recorded)
    except ValueError:
        return {}, None
    prefixes = table.get("prefixes") if isinstance(table, dict) else None
    max_length = table.get("max_length") if isinstance(table, dict) else None
    if (
        not isinstance(prefixes, dict)
        or not all(server is None or isinstance(server, str) for server in prefixes.values())
        or not (max_length is None or type(max_length) is int)
    ):
        return {}, None
    return prefixes, max_length


def match_mcp_tool_name(
    name: str, prefixes: Mapping[str, str | None], max_length: int | None
) -> tuple[tuple[str, str] | None, bool]:
    """The (server, tool) an emitted name stands for, and whether the name belongs to one of the servers at all.

    A name belongs to a server when it starts with that server's prefix and has a tool part after it. It stands
    for that server's tool only when no other prefix matches, the prefix names one server, and the name is short
    of `max_length`, from which the harness may have cut it. So ``(None, True)`` is a name of the session's MCP
    servers that cannot be resolved, and ``(None, False)`` a tool of none of them, such as the harness's own.
    """
    matches = [
        (server, name[len(prefix) :])
        for prefix, server in prefixes.items()
        if name.startswith(prefix) and len(name) > len(prefix)
    ]
    if not matches:
        return None, False
    server, tool = matches[0]
    cut = max_length is not None and len(name) >= max_length
    if len(matches) == 1 and server is not None and not cut:
        return (server, tool), True
    return None, True
