# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A rollout's tool attempts carry the MCP server and tool the agent adapter recorded for their emitted names."""

import json

from nemo_gym.core.mcp_tool_identities import (
    MCP_TOOL_IDENTITIES_METADATA_KEY,
    UNRESOLVED_MCP_TOOL_NAMES_METADATA_KEY,
)
from nemo_gym.rollouts.trajectory_builder import _build_trajectory_record
from nemo_gym.trajectory.trajectory_record import AgentObservationBundle, ToolCallObservation


def _result(metadata: dict[str, str] | None) -> dict:
    bundle = AgentObservationBundle(
        source="test",
        records=[
            ToolCallObservation(invocation_id="root", tool_call_id="c1", tool_name="weather__get_weather"),
            ToolCallObservation(invocation_id="root", tool_call_id="c2", tool_name="exec"),
        ],
    )
    return {
        "ng_agent_observations": bundle.model_dump(mode="json"),
        "response": {"id": "resp", "output": [], "metadata": metadata},
    }


def _tools(result: dict) -> dict[str, tuple[str | None, str | None, str | None]]:
    record = _build_trajectory_record({"task_id": "task", "_ng_rollout_id": "capture"}, result)
    return {tool.tool_call_id: (tool.tool_name, tool.mcp_server, tool.mcp_tool) for tool in record.tool_calls}


def test_tool_attempts_carry_the_recorded_mcp_server_and_tool() -> None:
    recorded = json.dumps({"weather__get_weather": ["weather", "get_weather"]})
    assert _tools(_result({MCP_TOOL_IDENTITIES_METADATA_KEY: recorded})) == {
        "c1": ("weather__get_weather", "weather", "get_weather"),
        # The harness's own tool has no MCP server.
        "c2": ("exec", None, None),
    }


def test_without_a_record_tool_attempts_name_no_mcp_tool() -> None:
    for metadata in (None, {}, {MCP_TOOL_IDENTITIES_METADATA_KEY: "not json"}):
        assert _tools(_result(metadata)) == {
            "c1": ("weather__get_weather", None, None),
            "c2": ("exec", None, None),
        }


def test_an_unresolved_mcp_tool_name_is_an_observation_gap() -> None:
    result = _result({UNRESOLVED_MCP_TOOL_NAMES_METADATA_KEY: json.dumps(["weather__get_weather"])})
    record = _build_trajectory_record({"task_id": "task", "_ng_rollout_id": "capture"}, result)
    assert [gap.detail for gap in record.gaps if gap.code == "mcp_tool_name_unresolved"] == ["weather__get_weather"]
    assert _tools(_result(None)) == _tools(result)
    clean = _build_trajectory_record({"task_id": "task", "_ng_rollout_id": "capture"}, _result(None))
    assert not [gap for gap in clean.gaps if gap.code == "mcp_tool_name_unresolved"]
