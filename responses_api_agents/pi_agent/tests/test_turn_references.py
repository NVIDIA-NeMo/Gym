# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from nemo_gym.config import ModelServerRef
from nemo_gym.trajectory import AgentObservationBundle
from responses_api_agents.pi_agent.app import _pi_kept_trajectory, parse_pi_events
from tests.helpers.single_agent_turn import _graded_trajectory


POLICY = ModelServerRef(type="responses_api_models", name="policy")


@pytest.mark.parametrize("middle", ["overflow", "error", "child", "missing"])
async def test_kept_pi_turns_reach_sat_including_unresolved_child(tmp_path, middle):
    events = []
    for index, name in enumerate(("first", "middle", "final")):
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
    result = await _graded_trajectory(trajectory)
    turns = result["ng_trajectory"]["turns"]
    assert [turn["model_calls"][0]["response_id"] for turn in turns if turn["model_calls"]] == [
        "reply-first",
        "reply-final",
    ]
    if middle in ("child", "missing"):
        assert len(turns) == 3 and turns[1]["model_calls"] == []
    else:
        assert len(turns) == 2


async def test_close_returns_bound_ids_without_model_requests():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from nemo_gym.agents import AgentSeedSessionRequest
    from nemo_gym.client import ServerClient
    from nemo_gym.trajectory import ModelCallRef, TrajectoryRecord, TrajectoryTurn
    from responses_api_agents.pi_agent.app import PiAgent, PiAgentConfig
    from responses_api_agents.pi_agent.sandbox import PiSandboxSession

    client = MagicMock(spec=ServerClient)
    client.request = AsyncMock(side_effect=AssertionError("No manifest request"))
    agent = PiAgent(
        config=PiAgentConfig(name="pi", host="localhost", port=1, entrypoint="app.py", model_server=POLICY),
        server_client=client,
    )
    trajectory = TrajectoryRecord(
        task_id="task",
        rollout_id="rollout-1",
        turns=[
            TrajectoryTurn(
                invocation_id="root",
                task_id="task",
                rollout_id="rollout-1",
                turn_no=1,
                timestamp=0,
                step_count=1,
                model_calls=[ModelCallRef(model_ref=POLICY, response_id="served")],
            )
        ],
    )
    state = PiSandboxSession(
        request=AgentSeedSessionRequest(
            agent_session_id="session",
            episode_id={"rollout_id": "rollout-1"},
            task_id={"taskset": "tests", "task_id": "task"},
        ),
        session=SimpleNamespace(close=AsyncMock()),
        runtime=None,
        trajectory=trajectory,
    )
    receipt = await agent._close_agent_session_state(state)
    assert receipt.trajectory == trajectory
    client.request.assert_not_called()
