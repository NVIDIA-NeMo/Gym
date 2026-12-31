# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock

from nemo_gym.client import ServerClient
from nemo_gym.trajectory import AgentObservationBundle
from responses_api_agents.hermes_agent.app import HermesAgent
from responses_api_agents.hermes_agent.tests.test_app import _config
from tests.helpers.tool_evidence import MODEL, assert_unsuccessful_tool_is_attributed, unsuccessful_tool_cases


def _observed(status: str) -> AgentObservationBundle:
    agent = HermesAgent(
        config=_config().model_copy(update={"model_server": MODEL}), server_client=MagicMock(spec=ServerClient)
    )
    raw = {
        "invocations": [{"invocation_id": "root", "model_response_ids": ["response"]}],
        "tools": [
            {
                "invocation_id": "root",
                "tool_call_id": "call",
                "tool_name": "bash",
                "status": status,
                "attempt": 0,
                "response_id": "response",
                "started_at": 1,
                "completed_at": 2,
                "duration_ms": 1000,
                "timing_source": "executor",
                "error_type": "tool_result",
            }
        ],
    }
    return agent._sandbox_observations({}, raw, runtime_info=None, agent_instance="hermes.test")


@unsuccessful_tool_cases
async def test_unsuccessful_tool_is_attributed(status, call_names_agent) -> None:
    await assert_unsuccessful_tool_is_attributed(
        _observed(status),
        status,
        call_names_agent=call_names_agent,
        boundary="executor",
        timing_source="hermes.invoke_tool",
        duration_source="monotonic",
        legacy_timing_source="executor",
    )
