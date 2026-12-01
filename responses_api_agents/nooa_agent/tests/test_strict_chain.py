# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""RL mode trains one strict chain: calls a cell makes with the worker's token are served, not trained."""

import json
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemo_gym.core import NeMoGymResponseFunctionToolCall
from nemo_gym.models.token_capture import FRAGMENT_ROOT_HEADER
from responses_api_agents.nooa_agent.gym_llm import GymResponsesLLM, RolloutLLMState
from responses_api_agents.nooa_agent.tests.test_gym_llm import model_response
from responses_api_agents.nooa_agent.tests.test_local_sandbox_runner import all_windows, sandboxed_agent
from responses_api_agents.nooa_agent.tests.window_rl_helpers import FakeHTTPResponse


# ---- through the relay: the fake worker plays NOOA, its "intruder" plays a cell holding the token


async def episode(tmp_path, monkeypatch, calls: int, intruder: dict) -> tuple[list[str], list[str], list, list]:
    """(worker response ids, intruder response ids, trained call ids, gap codes)."""
    plan = {"calls": [{"write": "a"}] + [{}] * (calls - 1), "intruder": [intruder | {"token": "right"}]}
    agent, kaggle, _requests = sandboxed_agent(tmp_path, monkeypatch, plan)
    windows = await all_windows(agent)
    posts = json.loads((kaggle.workspace / "logs" / "fake_posts.json").read_text())
    served = [who for who, status in posts if status == 200]
    ids = {who: [f"response-{n}" for n, w in enumerate(served, 1) if w == who] for who in "wi"}
    trained = [call for w in windows for call in w.model_extra["ng_window"]["call_ids"]]
    assert not any(w.model_extra["ng_window"]["cheat"] for w in windows)  # never a cheat penalty
    return ids["w"], ids["i"], trained, [gap.code for gap in windows[-1].ng_agent_observations.gaps]


@pytest.mark.asyncio
async def test_cell_call_in_a_new_conversation_is_served_not_trained(tmp_path, monkeypatch) -> None:
    worker, intruder, trained, gaps = await episode(tmp_path, monkeypatch, 3, {"before": 1, "kind": "new"})
    assert len(intruder) == 1 and trained == worker
    assert "relay_call_offchain" in gaps


@pytest.mark.asyncio
async def test_second_call_in_the_same_turn_is_not_trained(tmp_path, monkeypatch) -> None:
    # A branch: the last call's request sent again (a sibling of NOOA's call in that turn).
    worker, intruder, trained, gaps = await episode(tmp_path, monkeypatch, 3, {"before": 2, "kind": "branch"})
    assert len(intruder) == 1 and trained == worker
    assert "relay_call_offchain" in gaps


@pytest.mark.asyncio
async def test_exact_copy_of_nooas_next_call_is_not_trained(tmp_path, monkeypatch) -> None:
    # The cell sends NOOA's next request before NOOA does. Both are candidates of the turn;
    # NOOA continues its own reply, so the copy is dropped.
    worker, intruder, trained, gaps = await episode(tmp_path, monkeypatch, 4, {"before": 2, "kind": "mimic"})
    assert len(intruder) == 1 and trained == worker
    assert "relay_call_offchain" in gaps


@pytest.mark.asyncio
async def test_faked_two_turns_switch_back_to_nooas_chain(tmp_path, monkeypatch) -> None:
    # The copy plus a second call that continues the copy's reply with a faked observation.
    # That commits the copy; NOOA's own call then extends the call before it, and once NOOA
    # continues, the chain switches back. Residual: the copy was already recorded (trained);
    # its continuation is not.
    worker, intruder, trained, gaps = await episode(tmp_path, monkeypatch, 4, {"before": 2, "kind": "mimic2"})
    copy, continuation = intruder
    assert [call for call in trained if call != copy] == worker
    assert copy in trained and continuation not in trained
    assert "relay_call_offchain" in gaps


# ---- NOOA's own fragment roots (GymResponsesLLM on a token-capture path)


class FakeWindows:
    """The WindowRecorder calls GymResponsesLLM makes; records the trained call ids."""

    def __init__(self) -> None:
        self.recorded: list[str] = []
        self.hooks: list = []
        self.before_calls = 0

    @asynccontextmanager
    async def calling(self):
        yield

    async def before_call(self) -> None:
        self.before_calls += 1

    def record_call(self, response) -> None:
        self.recorded.append(response.id)

    def add_settle_hook(self, hook) -> None:
        self.hooks.append(hook)

    def close(self) -> list[str]:
        for hook in self.hooks:
            hook(True)
        return self.recorded


def capture_llm() -> tuple[GymResponsesLLM, FakeWindows, list[dict], RolloutLLMState]:
    sent: list[dict] = []

    async def post(*, json: Any, headers: dict | None = None, **_: Any) -> FakeHTTPResponse:
        sent.append({"body": json.model_dump(mode="json", exclude_none=True), "headers": headers or {}})
        n = len(sent)
        output = NeMoGymResponseFunctionToolCall(id=f"fc-{n}", call_id=f"call-{n}", name="run", arguments="{}")
        return FakeHTTPResponse(model_response(output, response_id=f"response-{n}"))

    client = MagicMock()
    client.post = AsyncMock(side_effect=post)
    windows = FakeWindows()
    state = RolloutLLMState(max_policy_calls=20)
    llm = GymResponsesLLM(
        server_client=client,
        model_server_name="policy",
        model_url_path="/ng-rollout/r1/training-token-capture/v1/responses",
        state=state,
        cookies={},
        windows=windows,
    )
    return llm, windows, sent, state


async def turn(llm: GymResponsesLLM, messages: list, system: str = "sys") -> None:
    """One NOOA turn: send the history, then append the reply and its tool's output."""
    reply = await llm.acall([{"role": "system", "content": system}, *messages])
    messages += [reply, *({"role": "tool", "tool_call_id": call.id, "content": "ok"} for call in reply.tool_calls)]


def offchain(state: RolloutLLMState) -> list:
    return [gap for gap in state.gaps if gap.code == "relay_call_offchain"]


@pytest.mark.asyncio
async def test_changed_instructions_on_a_turn_stay_on_the_chain() -> None:
    llm, windows, sent, state = capture_llm()
    messages = [{"role": "user", "content": "task"}]
    await turn(llm, messages)
    await turn(llm, messages, system="sys v2")
    await turn(llm, messages, system="sys v2")
    assert sent[1]["headers"] == {FRAGMENT_ROOT_HEADER: "instructions_changed"}  # as before
    assert windows.close() == ["response-1", "response-2", "response-3"] and not offchain(state)


@pytest.mark.asyncio
async def test_changed_tools_on_a_turn_stay_on_the_chain() -> None:
    llm, windows, sent, state = capture_llm()
    messages = [{"role": "user", "content": "task"}]
    await turn(llm, messages)
    tool = MagicMock()
    tool.name, tool.description = "extra", "an extra tool"
    tool.get_parameter_schema.return_value = {"type": "object", "properties": {}}
    reply = await llm.acall([{"role": "system", "content": "sys"}, *messages], tools=[tool])
    assert sent[1]["headers"] == {FRAGMENT_ROOT_HEADER: "tools_changed"}
    assert reply.tool_calls and windows.close() == ["response-1", "response-2"] and not offchain(state)


@pytest.mark.asyncio
async def test_nested_new_conversation_is_served_as_before_but_not_trained() -> None:
    llm, windows, sent, state = capture_llm()
    messages = [{"role": "user", "content": "task"}]
    await turn(llm, messages)
    # A nested NOOA method inside the cell: its own conversation, carrying its prefill call.
    nested = [
        {"role": "user", "content": "nested method"},
        {"role": "assistant", "content": "prefill"},
        {"role": "user", "content": "go"},
    ]
    await llm.acall(nested)
    await turn(llm, messages)  # NOOA's next turn continues the main chain
    assert sent[1]["headers"] == {FRAGMENT_ROOT_HEADER: "new_conversation"}  # served as before
    assert FRAGMENT_ROOT_HEADER not in sent[2]["headers"]
    assert windows.close() == ["response-1", "response-3"]
    assert len(offchain(state)) == 1
    assert windows.before_calls == 2  # turn boundaries: the first call and NOOA's next turn only


@pytest.mark.asyncio
async def test_last_turn_with_two_calls_trains_neither() -> None:
    llm, windows, _sent, state = capture_llm()
    messages = [{"role": "user", "content": "task"}]
    await turn(llm, messages)
    copy = list(messages)
    await llm.acall([{"role": "system", "content": "sys"}, *copy])  # a cell copies NOOA's next call
    await turn(llm, messages)  # NOOA's own call; then the episode ends
    assert windows.close() == ["response-1"]
    assert len(offchain(state)) == 2
