# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The MCP server and tool behind each harness tool name of a response, as an agent adapter recorded them."""

import json
from collections.abc import Mapping


# Response metadata key under which an agent adapter records which MCP server and tool each harness tool name
# stands for: a JSON object of emitted name to [server, tool]. The response keeps the names the model emitted.
MCP_TOOL_IDENTITIES_METADATA_KEY = "nemo_gym_mcp_tool_identities"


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
