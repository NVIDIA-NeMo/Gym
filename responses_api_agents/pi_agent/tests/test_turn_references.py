# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from nemo_gym.config import ModelServerRef
from nemo_gym.core import EpisodeId
from nemo_gym.trajectory import AgentObservationBundle
from responses_api_agents.pi_agent.app import _pi_kept_trajectory, _terminal_response_id, parse_pi_events
from tests.helpers.single_agent_turn import _agent_response, _environment_server, _request, _Response


POLICY = ModelServerRef(type="responses_api_models", name="policy")


@pytest.mark.parametrize("middle", ["overflow", "error", "child", "child_no_id", "missing"])
async def test_kept_pi_turns_reach_sat_including_child_reply_ids(middle):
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
            elif middle in ("child", "child_no_id"):
                event["parentToolCallId"] = "root-tool"
                if middle == "child_no_id":
                    del message["responseId"]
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
    final_parent = events[-1][1]["message"]
    terminal_id = _terminal_response_id(
        {"messages": [events[0][1]["message"], final_parent]}, rendered_message=final_parent
    )
    assert terminal_id == "reply-final"
    reply = _agent_response().model_copy(update={"terminal_response_id": terminal_id, "output": rendered})
    environment, client = _environment_server(token_capture=True)
    request = _request().model_copy(update={"episode_id": EpisodeId.from_capture_key("rollout-1")})
    client.responses[2] = _Response(reply.model_dump(mode="json"))
    close = json.loads(client.responses[3].body)
    close["trajectory"] = trajectory.model_dump(mode="json")
    client.responses[3] = _Response(close)
    verification = json.loads(client.responses[4].body)
    verification["response"] = reply.model_dump(mode="json", exclude={"terminal_response_id"})
    client.responses[4] = _Response(verification)
    episode = await environment.run_request(request)
    assert episode.failure is None
    result = json.loads(episode.model_dump_json())["result"]
    assert result["terminal_response_id"] == "reply-final"
    turns = result["ng_trajectory"]["turns"]
    expected = ["reply-first", "reply-middle", "reply-final"] if middle == "child" else ["reply-first", "reply-final"]
    assert [ref["response_id"] for turn in turns for ref in turn["model_calls"]] == expected
    assert all(ref["model_ref"] == POLICY.model_dump(mode="json") for turn in turns for ref in turn["model_calls"])
    if middle in ("child", "child_no_id", "missing"):
        assert len(turns) == 3
        assert bool(turns[1]["model_calls"]) == (middle == "child")
    else:
        assert len(turns) == 2
    if middle in ("child", "child_no_id"):
        assert turns[1]["invocation_id"] == "rollout-1.unattributed"
        assert any(gap["code"] == "turn_invocation_unavailable" for gap in result["ng_trajectory"]["gaps"])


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
