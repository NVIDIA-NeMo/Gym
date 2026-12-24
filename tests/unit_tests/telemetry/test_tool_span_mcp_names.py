# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tool span names an MCP tool by its own name and keeps the name the model emitted beside it."""

from nemo_gym.core.operation_timing import OperationTiming
from nemo_gym.telemetry.gym_metrics import (
    TOOL_EMITTED_NAME_ATTRIBUTE,
    TOOL_MCP_SERVER_ATTRIBUTE,
    TOOL_NAME_ATTRIBUTE,
    tool_span_attributes,
)
from nemo_gym.trajectory.trajectory_record import TrajectoryToolCall


TIMING = OperationTiming(boundary="executor", timing_source="executor", started_at=1.0, completed_at=2.0)


def test_an_mcp_tool_span_is_named_by_the_tools_own_name() -> None:
    tool = TrajectoryToolCall(
        invocation_id="root",
        tool_call_id="c1",
        tool_name="weather__get_weather",
        mcp_server="weather",
        mcp_tool="get_weather",
    )
    attributes = tool_span_attributes(tool, TIMING)
    assert attributes[TOOL_NAME_ATTRIBUTE] == "get_weather"
    assert attributes[TOOL_EMITTED_NAME_ATTRIBUTE] == "weather__get_weather"
    assert attributes[TOOL_MCP_SERVER_ATTRIBUTE] == "weather"


def test_a_span_of_any_other_tool_keeps_its_name_alone() -> None:
    tool = TrajectoryToolCall(invocation_id="root", tool_call_id="c1", tool_name="exec")
    attributes = tool_span_attributes(tool, TIMING)
    assert attributes[TOOL_NAME_ATTRIBUTE] == "exec"
    assert TOOL_EMITTED_NAME_ATTRIBUTE not in attributes and TOOL_MCP_SERVER_ATTRIBUTE not in attributes
