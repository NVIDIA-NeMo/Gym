# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The same failed tool, captured through each harness and the real rollout exporter."""

from copy import deepcopy
from unittest.mock import MagicMock

import pytest

from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import ModelServerRef
from nemo_gym.core.responses_api_types import NeMoGymFunctionCallOutput, NeMoGymResponseFunctionToolCall
from nemo_gym.rollouts.rollout_collection import enrich_run_result
from nemo_gym.trajectory.tool_timing import tool_attempt_id
from nemo_gym.trajectory.trajectory_record import AgentObservationBundle
from responses_api_agents.hermes_agent.app import HermesAgent
from responses_api_agents.hermes_agent.tests.test_app import _config
from responses_api_agents.openclaw_agent.observability import build_openclaw_observations
from responses_api_agents.opencode_agent.artifacts import _parse_opencode_session
from responses_api_agents.opencode_agent.tests.test_app import _session_db


MODEL = ModelServerRef(type="responses_api_models", name="policy")
REQUEST = {"id": "call", "type": "function", "function": {"name": "bash", "arguments": "{}"}}


def _hermes(tmp_path, status) -> AgentObservationBundle:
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


def _openclaw(tmp_path, status) -> AgentObservationBundle:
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


def _opencode(tmp_path, status) -> AgentObservationBundle:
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


@pytest.mark.parametrize(
    ("observe", "origin", "boundary", "timing_source", "duration_source"),
    [
        (_hermes, "executor", "executor", "hermes.invoke_tool", "monotonic"),
        (_openclaw, "artifact", "transcript", "openclaw.tool_result", "reported"),
        (_opencode, "artifact", "lifecycle", "opencode.tool_part", "wall_clock"),
    ],
)
@pytest.mark.parametrize("status", ["failed", "timeout", "cancelled"])
# Training token capture leaves the agent instance out of the model URL, so the captured call has none.
@pytest.mark.parametrize("call_names_agent", [True, False])
async def test_tool_attempt_survives_both_rollout_formats(
    tmp_path, observe, origin, status, boundary, timing_source, duration_source, call_names_agent
):
    bundle = observe(tmp_path, status)
    instance = f"{bundle.source}.test"
    call = {
        "model_call_id": "model",
        "agent_instance": instance if call_names_agent else None,
        "client_session_id": "root",
        "client_assistant_message_id": "m0",
        "model_ref": MODEL.model_dump(),
        "response_id": "response",
        "response": {"id": "response", "choices": [{"message": {"tool_calls": [REQUEST]}}]},
    }
    raw = {
        "reward": 1,
        "response": {"output": []},
        "ng_model_call_capture": {"calls": [call]},
        "ng_agent_observations": bundle.model_dump(mode="json"),
    }
    row = {"task_id": "task", "_ng_rollout_id": "0-0-a1"}
    # Existing strict bundle readers reject trajectory-only fields.
    assert "failure_events" not in raw["ng_agent_observations"]
    (attempt,) = [r for r in raw["ng_agent_observations"]["records"] if r["kind"] == "tool_call"]
    result = deepcopy(raw)
    for _ in range(2):
        await enrich_run_result(
            row, result, capture_dirs=[], observability_enabled=True, trajectory_schema_version="2.0"
        )
        trajectory = result["ng_trajectory"]
        assert not [gap for gap in trajectory["gaps"] if gap["code"].startswith("tool_")]
        (tool,) = trajectory["tool_calls"]
        assert tool["agent_instance"] == instance
        # Gym qualifies the producer's local span once, including when the result is re-enriched.
        assert tool["span_id"] == tool_attempt_id(
            producer_id=attempt.get("producer_id") or bundle.source,
            invocation_id=trajectory["capture_key"],
            operation_key=attempt["span_id"],
        )
        assert tool["model_call_id"] == "model"
        (timing,) = tool["timings"]
        assert timing["clock_domain"]
        assert timing["boundary"] == boundary
        assert timing["timing_source"] == timing_source
        assert timing["duration_source"] == duration_source
        assert (timing["started_at"], timing["completed_at"], timing["duration_ms"]) == (1, 2, 1000)
        assert tool["status"] == status and result["reward"] == 1
        event = trajectory["failure_events"][tool["failure_id"]]
        assert event["event_id"] == tool["failure_id"]
        assert event["attempt_id"] == tool["span_id"]
        assert event["failure_kind"] == f"tool:{status}"
        assert event["operation"] == "bash"
        assert len(trajectory["failure_events"]) == 1
    await enrich_run_result(row, raw, capture_dirs=[], observability_enabled=True, trajectory_schema_version="1.0")
    (legacy,) = raw["ng_trajectory"]["tool_calls"]
    assert not raw["ng_trajectory"].get("gaps") or not [
        gap for gap in raw["ng_trajectory"]["gaps"] if gap["code"].startswith("tool_")
    ]
    assert legacy["duration_ms"] == 1000 and legacy["timing_source"] == origin
    assert not {"failure_id", "agent_instance", "span_id", "timings", "model_call_ref"} & legacy.keys()
    assert "failure_events" not in raw["ng_trajectory"]
    assert "failure_events" not in raw["ng_agent_observations"]
