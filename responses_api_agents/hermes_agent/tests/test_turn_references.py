# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_gym.agents import AgentSeedSessionRequest
from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from responses_api_agents.hermes_agent.app import HermesAgent, HermesAgentConfig
from responses_api_agents.hermes_agent.sandbox import HermesSandboxSession
from responses_api_agents.hermes_agent.sandbox_observer import SandboxHermesObserver
from responses_api_agents.hermes_agent.tests.test_sandbox_observer import _Agent
from tests.helpers.single_agent_turn import _graded_trajectory


POLICY = ModelServerRef(type="responses_api_models", name="policy")


@pytest.mark.parametrize("missing_child", [False, True])
async def test_built_kept_messages_cross_close_and_sat_after_compaction(tmp_path, monkeypatch, missing_child):
    class Agent(_Agent):
        def __init__(self, replies):
            super().__init__()
            self.replies = iter(replies)
            self.messages = []

        def _interruptible_api_call(self, kwargs):
            return {"id": next(self.replies)}

        def run_conversation(self):
            response = self._interruptible_api_call({})
            message = {"role": "assistant", "content": response["id"]}
            self._gym_on_assistant_message(message, response["id"])
            self.messages.append(message)
            return {"messages": self.messages, "completed": True}

    root = Agent(["reply-first", "reply-final"])
    observer = SandboxHermesObserver().instrument(root, turn_model_calls=True)
    root.run_conversation()
    compressed, _ = root._compress_context(root.messages, "system")
    root.messages = compressed
    child = Agent(["reply-child"])
    root._active_children.append(child)
    child.run_conversation()
    result = root.run_conversation()
    raw = observer.finish(result, None)
    assert [binding["response_id"] for binding in raw["turns"]] == ["reply-first", "reply-child", "reply-final"]
    if missing_child:
        raw["turns"] = [binding for binding in raw["turns"] if binding["invocation_id"] == "root"]
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {
        "token_id_capture": {"enabled": True, "all_agents": True, "external_staging": True, "rebuild_response": False},
    }
    monkeypatch.setenv("NEMO_GYM_TOKEN_CAPTURE_CONTROL_TOKEN", "test")
    client.request = AsyncMock(side_effect=AssertionError("No manifest request"))
    agent = HermesAgent(
        config=HermesAgentConfig(
            name="hermes",
            host="localhost",
            port=1,
            entrypoint="app.py",
            model_server=POLICY,
        ),
        server_client=client,
    )
    state = HermesSandboxSession(
        request=AgentSeedSessionRequest(
            agent_session_id="session",
            episode_id={"rollout_id": "rollout-1"},
            task_id={"taskset": "tests", "task_id": "task"},
        ),
        session=SimpleNamespace(close=AsyncMock(), artifacts={"result": result, "observations": raw}),
    )
    receipt = await agent._close_agent_session_state(state)
    graded = await _graded_trajectory(receipt.trajectory)
    turns = graded["ng_trajectory"]["turns"]
    refs = [turn["model_calls"][0]["response_id"] for turn in turns if turn["model_calls"]]
    assert refs == (["reply-first", "reply-final"] if missing_child else ["reply-first", "reply-child", "reply-final"])
    assert len(turns) == 3
    assert bool(graded["ng_trajectory"]["gaps"]) == missing_child

    client.request.assert_not_called()


@pytest.mark.parametrize("missing_sidecar", [False, True])
async def test_supplied_assistant_history_is_not_a_generated_turn(monkeypatch, missing_sidecar):
    root = _Agent()
    observer = SandboxHermesObserver().instrument(root, turn_model_calls=True, input_message_count=3)
    served = root._interruptible_api_call({})
    generated = {"role": "assistant", "content": "new"}
    root._gym_on_assistant_message(generated, served["id"])
    messages = [
        {"role": "user", "content": "old task"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "new task"},
        generated,
    ]
    raw = observer.finish({"messages": messages, "completed": True}, None)
    assert [row["message_index"] for row in raw["turns"]] == [3]
    if missing_sidecar:
        raw.pop("turns")
    client = MagicMock(spec=ServerClient)
    agent = HermesAgent(
        config=HermesAgentConfig(name="hermes", host="localhost", port=1, entrypoint="app.py", model_server=POLICY),
        server_client=client,
    )
    state = HermesSandboxSession(
        request=AgentSeedSessionRequest(
            agent_session_id="session",
            episode_id={"rollout_id": "rollout-1"},
            task_id={"taskset": "tests", "task_id": "task"},
        ),
        session=SimpleNamespace(),
    )
    turns = agent._sandbox_trajectory(
        state, {"observations": raw}, agent._sandbox_observations({}, raw, runtime_info=None)
    ).turns
    assert len(turns) == 1
    assert turns[0].answer[0]["content"][0]["text"] == "new"
    assert bool(turns[0].model_calls) != missing_sidecar


@pytest.mark.parametrize("mutation", ["marker", "other_text", "tool_args"])
def test_only_known_tool_marker_cleanup_preserves_binding(mutation):
    root = _Agent()
    observer = SandboxHermesObserver().instrument(root, turn_model_calls=True, terminal_response_ids=True)
    served = root._interruptible_api_call({})
    message = {
        "role": "assistant",
        "content": "[memory]",
        "tool_calls": [{"id": "tool", "function": {"name": "terminal", "arguments": "{}"}}],
    }
    root._gym_on_assistant_message(message, served["id"])
    message["content"] = "" if mutation != "other_text" else "changed"
    if mutation == "tool_args":
        message["tool_calls"][0]["function"]["arguments"] = '{"edited":true}'
    raw = observer.finish({"messages": [message], "completed": True}, None)
    assert bool(raw["turns"][0]["response_id"]) == (mutation == "marker")

    restored = observer.restore_messages({"messages": [message]})
    assert bool(restored.get("terminal_response_id")) == (mutation == "marker")
