# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from nemo_gym.agents import CapturedModelCalls
from nemo_gym.models.token_capture import FileLineageStore
from nemo_gym.models.token_capture.staging import CallRecord
from nemo_gym.trajectory import AgentObservationBundle
from responses_api_agents.pi_agent.app import _pi_kept_trajectory, parse_pi_events
from tests.helpers.single_agent_turn import _graded_trajectory
from tests.unit_tests.agents.utils.test_terminal_response import POLICY, commit


@pytest.mark.parametrize("middle", ["overflow", "error", "child", "missing"])
async def test_kept_pi_turns_reach_sat_including_unresolved_child(tmp_path, middle):
    events = []
    ledger = FileLineageStore(tmp_path)
    for index, name in enumerate(("first", "middle", "final")):
        await commit(ledger, mode="fingerprint", kind="assistant", call_id=name, response_id=f"reply-{name}")
        message = {
            "role": "assistant",
            "responseId": f"reply-{name}",
            "stopReason": "stop",
            "content": [{"type": "text", "text": name}],
        }
        event = {"type": "message_end", "message": message}
        if name == "middle":
            if middle == "overflow":
                message["stopReason"] = "length"
            elif middle == "error":
                message["stopReason"] = "error"
            elif middle == "child":
                event["parentToolCallId"] = "root-tool"
            else:
                del message["responseId"]
        events.append((float(index), event))
        if name == "middle" and middle == "overflow":
            events.append((1.5, {"type": "compaction_start", "reason": "overflow"}))
    rendered, _ = parse_pi_events("\n".join(json.dumps(event) for _, event in events))
    assert rendered[-1].content[0].text == "final"
    trajectory = _pi_kept_trajectory(
        events,
        task_id="task",
        capture_key="rollout-1",
        model_ref=POLICY,
        observations=AgentObservationBundle(source="pi"),
    )
    manifest = await ledger.manifest("rollout-1")
    captured = CapturedModelCalls("rollout-1", tuple(CallRecord.model_validate(row) for row in manifest["records"]))
    result = await _graded_trajectory(captured.qualify(trajectory))
    turns = result["ng_trajectory"]["turns"]
    assert [turn["model_calls"][0]["model_call_id"] for turn in turns if turn["model_calls"]] == ["first", "final"]
    if middle in ("child", "missing"):
        assert len(turns) == 3 and turns[1]["model_calls"] == []
    else:
        assert len(turns) == 2
