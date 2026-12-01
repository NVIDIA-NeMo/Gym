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
