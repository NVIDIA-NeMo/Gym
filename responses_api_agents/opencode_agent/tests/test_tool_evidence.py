# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from nemo_gym.trajectory import AgentObservationBundle
from responses_api_agents.opencode_agent.artifacts import _parse_opencode_session
from responses_api_agents.opencode_agent.tests.test_app import _session_db
from tests.helpers.tool_evidence import MODEL, assert_unsuccessful_tool_is_attributed, unsuccessful_tool_cases


def _observed(tmp_path: Path, status: str) -> AgentObservationBundle:
    part = {
        "type": "tool",
        "callID": "call",
        "tool": "bash",
        "state": {
            "status": "completed",
            "time": {"start": 1000, "end": 2000},
            "input": {},
            "output": "error",
            "metadata": {"exit": 1},
        },
    }
    if status == "timeout":
        part["state"].update(
            metadata={},
            output="\n\n<shell_metadata>\nshell tool terminated command after exceeding timeout 1000 ms.\n</shell_metadata>",
        )
    elif status == "cancelled":
        part["state"].update(status="error", metadata={"interrupted": True})
    db = _session_db(tmp_path, [("assistant", [part])])
    return _parse_opencode_session(
        db,
        "root",
        model_ref=MODEL,
        observation_schema_version="2.0",
        agent_instance="opencode.test",
        clock_domain="opencode.test",
    )


@unsuccessful_tool_cases
async def test_unsuccessful_tool_is_attributed(tmp_path, status, call_names_agent) -> None:
    await assert_unsuccessful_tool_is_attributed(
        _observed(tmp_path, status),
        status,
        call_names_agent=call_names_agent,
        boundary="lifecycle",
        timing_source="opencode.tool_part",
        duration_source="wall_clock",
        legacy_timing_source="artifact",
    )
