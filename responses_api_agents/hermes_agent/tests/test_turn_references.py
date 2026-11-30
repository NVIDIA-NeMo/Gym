# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_gym.agents import AgentSeedSessionRequest
from nemo_gym.client import ServerClient
from nemo_gym.models.token_capture import FileLineageStore
from responses_api_agents.hermes_agent.app import HermesAgent, HermesAgentConfig
from responses_api_agents.hermes_agent.sandbox import HermesSandboxSession
from responses_api_agents.hermes_agent.sandbox_observer import SandboxHermesObserver
from responses_api_agents.hermes_agent.tests.test_sandbox_observer import _Agent
from tests.helpers.single_agent_turn import _graded_trajectory
from tests.unit_tests.agents.utils.test_terminal_response import POLICY, Response, commit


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
    ledger = FileLineageStore(tmp_path)
    for name in ("first", "child", "final", "discarded"):
        await commit(ledger, mode="fingerprint", kind="assistant", call_id=name, response_id=f"reply-{name}")
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {
        "token_id_capture": {"enabled": True, "all_agents": True, "external_staging": True, "rebuild_response": False},
    }
    monkeypatch.setenv("NEMO_GYM_TOKEN_CAPTURE_CONTROL_TOKEN", "test")
    client.request = AsyncMock(return_value=Response(await ledger.manifest("rollout-1")))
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
    refs = [turn["model_calls"][0]["model_call_id"] for turn in turns if turn["model_calls"]]
    assert refs == (["first", "final"] if missing_child else ["first", "child", "final"])
    assert len(turns) == 3
    assert bool(graded["ng_trajectory"]["gaps"]) == missing_child
