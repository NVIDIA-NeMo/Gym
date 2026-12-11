# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A rollout's tool attempts carry the MCP server and tool the agent adapter recorded for their emitted names."""

import json

from nemo_gym.core.mcp_tool_identities import (
    MCP_TOOL_IDENTITIES_METADATA_KEY,
    MCP_TOOL_NAME_PREFIXES_METADATA_KEY,
    UNRESOLVED_MCP_TOOL_NAMES_METADATA_KEY,
)
from nemo_gym.rollouts.trajectory_builder import _build_trajectory_record
from nemo_gym.trajectory.trajectory_record import AgentObservationBundle, ToolCallObservation, TrajectoryRecord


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


def test_the_1_0_format_carries_no_mcp_fields_and_the_2_0_format_does() -> None:
    """A reader of the 1.0 format that forbids unknown fields must accept what Gym writes by default."""
    metadata = {
        MCP_TOOL_IDENTITIES_METADATA_KEY: json.dumps({"weather__get_weather": ["weather", "get_weather"]}),
        UNRESOLVED_MCP_TOOL_NAMES_METADATA_KEY: json.dumps(["weather__cut"]),
    }
    row = {"task_id": "task", "_ng_rollout_id": "capture"}

    v1 = _build_trajectory_record(row, _result(metadata)).model_dump(mode="json")
    assert v1["schema_version"] == "1.0"
    assert all("mcp_server" not in tool and "mcp_tool" not in tool for tool in v1["tool_calls"])
    assert "mcp_tool_name_unresolved" not in {gap["code"] for gap in v1["gaps"]}
    # The same fields a 1.0 tool call had before: the MCP-only ones add no key, set or null, to any call.
    without = _build_trajectory_record(row, _result(None)).model_dump(mode="json")
    assert [sorted(tool) for tool in v1["tool_calls"]] == [sorted(tool) for tool in without["tool_calls"]]
    TrajectoryRecord.model_validate(v1, strict=True)

    v2 = _build_trajectory_record(row, _result(metadata), schema_version="2.0").model_dump(mode="json")
    by_call = {tool["tool_call_id"]: (tool.get("mcp_server"), tool.get("mcp_tool")) for tool in v2["tool_calls"]}
    assert by_call == {"c1": ("weather", "get_weather"), "c2": (None, None)}
    assert [gap["detail"] for gap in v2["gaps"] if gap["code"] == "mcp_tool_name_unresolved"] == ["weather__cut"]


def _prefixes(prefixes: dict[str, str | None], max_length: int | None = None) -> dict[str, str]:
    return {MCP_TOOL_NAME_PREFIXES_METADATA_KEY: json.dumps({"prefixes": prefixes, "max_length": max_length})}


def _observed(names: list[str], metadata: dict[str, str]) -> tuple[dict[str, tuple[str | None, str | None]], list]:
    bundle = AgentObservationBundle(
        source="test",
        records=[
            ToolCallObservation(invocation_id="child" if index else "root", tool_call_id=f"c{index}", tool_name=name)
            for index, name in enumerate(names)
        ],
    )
    result = {
        "ng_agent_observations": bundle.model_dump(mode="json"),
        "response": {"id": "resp", "output": [], "metadata": metadata},
    }
    record = _build_trajectory_record({"task_id": "task", "_ng_rollout_id": "capture"}, result, schema_version="2.0")
    tools = {tool.tool_name: (tool.mcp_server, tool.mcp_tool) for tool in record.tool_calls}
    return tools, [gap.detail for gap in record.gaps if gap.code == "mcp_tool_name_unresolved"]


def test_tool_calls_no_response_lists_resolve_by_the_recorded_prefixes() -> None:
    """A subagent's calls and an earlier activation's calls reach the rollout only in the session's observations,
    which arrive in the 1.0 format and so cannot name an MCP server themselves."""
    tools, unresolved = _observed(
        ["weather__get_weather", "weather__forecast", "exec", "other__get_weather"],
        _prefixes({"weather__": "weather"}),
    )
    assert tools == {
        "weather__get_weather": ("weather", "get_weather"),
        "weather__forecast": ("weather", "forecast"),
        "exec": (None, None),
        # A server the harness did not run with has no prefix here.
        "other__get_weather": (None, None),
    }
    assert unresolved == []


def test_a_prefix_two_servers_had_and_a_name_at_the_cut_length_stay_unresolved() -> None:
    cut = "weather__" + "t" * 55
    tools, unresolved = _observed(
        ["a-b__x", cut, "weather__get"], _prefixes({"a-b__": None, "weather__": "weather"}, max_length=64)
    )
    assert tools == {"a-b__x": (None, None), cut: (None, None), "weather__get": ("weather", "get")}
    assert unresolved == ["a-b__x", cut]


def test_the_harness_ran_without_a_skipped_server() -> None:
    """Both names are cut to the same 30 characters; with the first server skipped, the prefix is the second's."""
    prefix = "weather_tools_evaluation_suite"
    tools, unresolved = _observed(
        [f"{prefix}__get_weather"],
        _prefixes({f"{prefix}__": f"{prefix}_main"}, max_length=64)
        | {
            MCP_TOOL_IDENTITIES_METADATA_KEY: json.dumps({f"{prefix}__get_weather": [f"{prefix}_main", "get_weather"]})
        },
    )
    assert tools == {f"{prefix}__get_weather": (f"{prefix}_main", "get_weather")} and unresolved == []
