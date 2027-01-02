# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What every harness must record for a tool that failed, checked through the real rollout exporter."""

from copy import deepcopy

import pytest

from nemo_gym.config.config_types import ModelServerRef
from nemo_gym.rollouts.rollout_collection import enrich_run_result
from nemo_gym.trajectory.tool_timing import tool_attempt_id
from nemo_gym.trajectory.trajectory_record import AgentObservationBundle


MODEL = ModelServerRef(type="responses_api_models", name="policy")
REQUEST = {"id": "call", "type": "function", "function": {"name": "bash", "arguments": "{}"}}


def unsuccessful_tool_cases(test):
    """Run a harness test for each unsuccessful outcome, with and without the agent named on the captured call."""
    # Training token capture leaves the agent instance out of the model URL, so the captured call has none.
    test = pytest.mark.parametrize("call_names_agent", [True, False])(test)
    return pytest.mark.parametrize("status", ["failed", "timeout", "cancelled"])(test)


async def assert_unsuccessful_tool_is_attributed(
    bundle: AgentObservationBundle,
    status: str,
    *,
    call_names_agent: bool,
    boundary: str,
    timing_source: str,
    duration_source: str,
    legacy_timing_source: str,
) -> None:
    """Check one ``bash`` attempt that ran from second 1 to 2, in both trajectory schemas.

    ``bundle`` names its agent instance ``<source>.test`` and holds the attempt that ``REQUEST`` asked for.
    """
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
    assert legacy["duration_ms"] == 1000 and legacy["timing_source"] == legacy_timing_source
    assert not {"failure_id", "agent_instance", "span_id", "timings", "model_call_ref"} & legacy.keys()
    assert "failure_events" not in raw["ng_trajectory"]
    assert "failure_events" not in raw["ng_agent_observations"]
