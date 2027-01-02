# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from nemo_gym.core import NeMoGymFunctionCallOutput, NeMoGymResponseFunctionToolCall
from nemo_gym.trajectory import AgentObservationBundle
from responses_api_agents.openclaw_agent.observability import build_openclaw_observations
from tests.helpers.tool_evidence import MODEL, assert_unsuccessful_tool_is_attributed, unsuccessful_tool_cases


def _observed(status: str) -> AgentObservationBundle:
    conversation = [
        NeMoGymResponseFunctionToolCall(arguments="{}", call_id="call", name="bash"),
        NeMoGymFunctionCallOutput(call_id="call", output="error", status="completed"),
    ]
    messages = [
        {
            "role": "assistant",
            "responseId": "response",
            "content": [{"type": "toolCall", "id": "call", "name": "bash"}],
        },
        {
            "role": "toolResult",
            "toolCallId": "call",
            "timestamp": 2,
            "isError": True,
            "details": {"durationMs": 1000, "status": status},
        },
    ]
    events = [{"type": "message", "id": f"m{i}", "message": message} for i, message in enumerate(messages)]
    return build_openclaw_observations(
        "root", conversation, events, transcript_available=True, model_ref=MODEL, agent_instance="openclaw.test"
    )


@unsuccessful_tool_cases
async def test_unsuccessful_tool_is_attributed(status, call_names_agent) -> None:
    await assert_unsuccessful_tool_is_attributed(
        _observed(status),
        status,
        call_names_agent=call_names_agent,
        boundary="transcript",
        timing_source="openclaw.tool_result",
        duration_source="reported",
        legacy_timing_source="artifact",
    )
