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
"""Window-level RL through /run: keep_reward ends and the long-poll episode registry."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from nemo_gym.artifacts import NG_FAILURE_CLASS_KEY
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseFunctionToolCall
from responses_api_agents.nooa_agent.app import NOOA_TERMINATION_REASON_KEY, NOOAAgent
from responses_api_agents.nooa_agent.runner import NOOARunFailure, NOOARunRequest, NOOARunResult
from responses_api_agents.nooa_agent.tests.test_gym_llm import model_response
from responses_api_agents.nooa_agent.tests.test_runner import WaitingAgent
from responses_api_agents.nooa_agent.tests.test_windows import FakeResources
from responses_api_agents.nooa_agent.tests.window_rl_helpers import (
    FakeHTTPResponse,
    body,
    config,
    episode,
    request,
    server_client,
)


def window_agent(
    agent_class: str,
    resources: FakeResources,
    writes: dict[int, str],
    *,
    model_error_from: int | None = None,
    model_error: tuple[int, str] = (400, "Prompt length of 262200 fills or exceeds the context window"),
    seed_status: int = 200,
    **overrides: Any,
) -> NOOAAgent:
    """A window-RL agent whose policy call n's tools write ``writes[n]`` to the submission file.

    From call ``model_error_from`` on, the model server answers ``model_error`` (status, message).
    """
    client = server_client()
    calls = 0

    async def post(*, server_name: str, url_path: str, **_: Any) -> FakeHTTPResponse:
        nonlocal calls
        if server_name == "resources":
            if url_path == "/seed_session":
                return FakeHTTPResponse({}, status=seed_status)
            return resources.respond(url_path)
        calls += 1
        if model_error_from is not None and calls >= model_error_from:
            return FakeHTTPResponse({"object": "error", "message": model_error[1]}, status=model_error[0])
        resources.pending = writes.get(calls)
        output = NeMoGymResponseFunctionToolCall(
            id=f"fc-{calls}", call_id=f"call-{calls}", name="return_result", arguments='{"result":"done"}'
        )
        return FakeHTTPResponse(model_response(output, response_id=f"response-{calls}"))

    object.__setattr__(client, "post", AsyncMock(side_effect=post))
    nooa = {
        "agent_class": f"responses_api_agents.nooa_agent.tests.test_runner:{agent_class}",
        "invocation_adapter": "responses_api_agents.nooa_agent.tests.test_runner:invoke_policy",
    }
    return NOOAAgent(config=config(window_rl=True, nooa=nooa, **overrides), server_client=client)


async def poll(agent: NOOAAgent, episode_id: str, after: int = 0) -> Any:
    return await agent.run(request(), body(episode_id=episode_id, after=after))


def assert_graded_final(result: Any, reason: str) -> None:
    assert NG_FAILURE_CLASS_KEY not in result.model_extra
    assert result.model_extra[NOOA_TERMINATION_REASON_KEY] == reason
    window = result.model_extra["ng_window"]
    assert window["final"] is True
    assert window["masked"] is False
    assert result.reward == pytest.approx(0.25 - (-0.2))  # value of the graded file (q 0.5) minus NO_CREDIT
    assert result.model_extra["terminal_response_id"] == window["last_call_id"]


@pytest.mark.asyncio
async def test_run_timeout_grades_the_file_and_keeps_the_reward() -> None:
    resources = FakeResources({"a": 0.5})
    agent = window_agent("WaitingAgent", resources, {1: "a"}, window_episode_timeout_secs=1)
    WaitingAgent.ready = asyncio.Event()
    try:
        result = await poll(agent, "timeout-episode")
    finally:
        WaitingAgent.ready = None

    assert_graded_final(result, "run_timeout")
    assert result.model_extra["ng_window"]["last_call_id"] == "response-1"


@pytest.mark.asyncio
async def test_policy_call_budget_grades_the_file_and_keeps_the_reward() -> None:
    resources = FakeResources({"a": 0.5})
    agent = window_agent("BudgetAgent", resources, {2: "a"}, max_policy_calls=2)

    result = await poll(agent, "budget-episode")

    assert_graded_final(result, "policy_budget_exceeded")
    # BudgetAgent's calls are separate conversations: only the first is on the trained chain.
    assert result.model_extra["ng_window"]["last_call_id"] == "response-1"


@pytest.mark.asyncio
async def test_context_full_grades_the_file_and_keeps_the_reward() -> None:
    resources = FakeResources({"a": 0.5})
    # Every later prompt is longer, so NOOA's retries hit the same error.
    agent = window_agent("BudgetAgent", resources, {1: "a"}, model_error_from=2)

    result = await poll(agent, "context-episode")

    assert_graded_final(result, "context_full")
    assert result.model_extra["ng_window"]["last_call_id"] == "response-1"


@pytest.mark.asyncio
async def test_agent_error_still_grades_the_file() -> None:
    resources = FakeResources({"a": 0.5})
    agent = window_agent("FailingAgent", resources, {1: "a"})

    result = await poll(agent, "failing-episode")

    assert_graded_final(result, "agent_error")
    assert "failed after a model call" in result.model_extra["nooa_termination_error"]


@pytest.mark.asyncio
async def test_infrastructure_failure_masks_the_cut_short_window() -> None:
    resources = FakeResources({"a": 0.5})
    agent = window_agent("BudgetAgent", resources, {1: "a"}, model_error_from=2, model_error=(503, "overloaded"))

    result = await poll(agent, "infra-episode")

    window = result.model_extra["ng_window"]
    assert (window["final"], window["masked"], window["last_call_id"]) == (True, True, "response-1")
    assert result.model_extra[NOOA_TERMINATION_REASON_KEY] == "infra_error"
    assert NG_FAILURE_CLASS_KEY not in result.model_extra


@pytest.mark.asyncio
async def test_episode_without_policy_calls_ends_with_a_masked_marker() -> None:
    resources = FakeResources({"a": 0.5})
    agent = window_agent("BudgetAgent", resources, {}, seed_status=503)

    result = await poll(agent, "unseeded-episode")

    window = result.model_extra["ng_window"]
    assert (window["index"], window["final"], window["masked"], window["last_call_id"]) == (1, True, True, None)
    assert result.model_extra[NOOA_TERMINATION_REASON_KEY] == "infra_error"
    assert resources.paths == []  # nothing to grade


@pytest.mark.asyncio
async def test_window_mode_needs_an_episode_id() -> None:
    agent = window_agent("BudgetAgent", FakeResources(), {})
    with pytest.raises(HTTPException) as error:
        await agent.run(request(), body())
    assert error.value.status_code == 400


@pytest.mark.asyncio
async def test_sibling_episodes_of_one_task_stay_separate(tmp_path: Path) -> None:
    """GRPO groups: NeMo-RL starts episodes of one task with a shared task_group and their own
    episode ids. Each is a separate episode (own registry entry, own resources seed), and its
    windows echo the group."""
    registry = tmp_path / "episodes"
    agent = window_agent(
        "BudgetAgent", FakeResources({"a": 0.5}), {2: "a"}, max_policy_calls=2, episode_registry_dir=str(registry)
    )
    results = [
        await agent.run(request(), body(episode_id=episode_id, task_group="g1"))
        for episode_id in ("sibling-1", "sibling-2")
    ]

    assert [(r.model_extra["episode_id"], r.model_extra["task_group"]) for r in results] == [
        ("sibling-1", "g1"),
        ("sibling-2", "g1"),
    ]
    posts = agent.server_client.post.call_args_list
    seeds = [call.kwargs["json"] for call in posts if call.kwargs["url_path"] == "/seed_session"]
    assert [(seed["episode_id"], seed["task_id"], seed["task_group"]) for seed in seeds] == [
        ("sibling-1", "task-1", "g1"),
        ("sibling-2", "task-1", "g1"),
    ]
    saved = sorted(json.loads(path.read_text())["episode_id"] for path in registry.glob("*.json"))
    assert saved == ["sibling-1", "sibling-2"]


class SteppedRunner:
    """Writes files "a", "b", "c" from the tools of calls 1-3; waits for the test between calls."""

    def __init__(self, resources: FakeResources) -> None:
        self.resources = resources
        self.go = asyncio.Event()

    async def run(self, run_request: NOOARunRequest) -> NOOARunResult:
        recorder = run_request.windows
        for call, name in enumerate(["a", "b", "c"], start=1):
            await recorder.before_call()
            recorder.record_call(NeMoGymResponse.model_validate(model_response(response_id=f"response-{call}")))
            self.resources.file = name
            await self.go.wait()
            self.go.clear()
        return NOOARunResult(
            episode=episode(),
            return_value="done",
            model_cookies=run_request.model_cookies,
            resource_cookies=run_request.resource_cookies,
        )


async def next_poll(agent: NOOAAgent, episode_id: str, after: int, runner: SteppedRunner) -> Any:
    task = asyncio.create_task(poll(agent, episode_id, after))
    await asyncio.sleep(0.01)
    assert not task.done(), "the poll returns only when the window closes"
    runner.go.set()
    return await asyncio.wait_for(task, 5)


@pytest.mark.asyncio
async def test_long_poll_returns_each_window_once_ready_and_again_on_repoll(tmp_path: Path) -> None:
    resources = FakeResources({"a": 0.30, "b": 0.55, "c": 0.60})
    registry = tmp_path / "episodes"
    agent = window_agent("BudgetAgent", resources, {}, episode_registry_dir=str(registry))
    runner = agent.window_runner = SteppedRunner(resources)

    first = await next_poll(agent, "episode-1", 0, runner)
    # The response to `after=0` is lost: asking again returns the same window, without waiting.
    again = await asyncio.wait_for(poll(agent, "episode-1", 0), 1)
    second = await next_poll(agent, "episode-1", 1, runner)
    third = await next_poll(agent, "episode-1", 2, runner)

    assert again.model_dump() == first.model_dump()
    windows = [result.model_extra["ng_window"] for result in (first, second, third)]
    assert [(w["index"], w["last_call_id"], w["final"]) for w in windows] == [
        (1, "response-1", False),
        (2, "response-2", False),
        (3, "response-3", True),
    ]
    assert [round(result.reward, 6) for result in (first, second, third)] == [0.25, 0.25, 0.05]
    assert first.model_extra["episode_id"] == "episode-1"
    assert "after" not in first.model_extra
    with pytest.raises(HTTPException) as error:
        await poll(agent, "episode-1", 3)
    assert error.value.status_code == 404

    # A restarted server serves the same windows from the registry.
    restarted = window_agent("BudgetAgent", resources, {}, episode_registry_dir=str(registry))
    assert (await poll(restarted, "episode-1", 1)).model_dump() == second.model_dump()
    assert (await poll(restarted, "episode-1", 2)).model_dump() == third.model_dump()


@pytest.mark.asyncio
async def test_restart_ends_an_unfinished_episode_with_a_masked_window(tmp_path: Path) -> None:
    resources = FakeResources({"a": 0.30, "b": 0.55, "c": 0.60})
    registry = tmp_path / "episodes"
    agent = window_agent("BudgetAgent", resources, {}, episode_registry_dir=str(registry))
    runner = agent.window_runner = SteppedRunner(resources)
    first = await next_poll(agent, "episode-2", 0, runner)

    # Kill the server mid-episode.
    agent.episodes["episode-2"].task.cancel()
    await asyncio.gather(agent.episodes["episode-2"].task, return_exceptions=True)
    saved = json.loads(next(registry.glob("*.json")).read_text())
    assert (saved["done"], len(saved["windows"])) == (False, 1)

    restarted = window_agent("BudgetAgent", resources, {}, episode_registry_dir=str(registry))
    assert json.loads(next(registry.glob("*.json")).read_text())["done"] is True
    assert (await poll(restarted, "episode-2", 0)).model_dump() == first.model_dump()
    end = await poll(restarted, "episode-2", 1)
    assert end.model_extra["ng_window"]["final"] is True
    assert end.model_extra["ng_window"]["masked"] is True
    assert end.model_extra[NOOA_TERMINATION_REASON_KEY] == "agent_restarted"
    assert NG_FAILURE_CLASS_KEY not in end.model_extra


class CrashingRunner:
    """Closes window 1, then fails with a partial result that breaks the episode task itself."""

    def __init__(self, resources: FakeResources) -> None:
        self.resources = resources

    async def run(self, run_request: NOOARunRequest) -> NOOARunResult:
        recorder = run_request.windows
        for call in (1, 2):
            await recorder.before_call()
            recorder.record_call(NeMoGymResponse.model_validate(model_response(response_id=f"response-{call}")))
            self.resources.file = "a"
        raise NOOARunFailure(RuntimeError("agent failed"), SimpleNamespace())


@pytest.mark.asyncio
async def test_crashed_episode_task_ends_with_a_masked_window_instead_of_hanging(tmp_path: Path) -> None:
    resources = FakeResources({"a": 0.5})
    agent = window_agent("BudgetAgent", resources, {}, episode_registry_dir=str(tmp_path / "episodes"))
    agent.window_runner = CrashingRunner(resources)
    save = agent.registry.save

    def failing_save(state: dict) -> None:
        if len(state["windows"]) > 1:  # the start, each turn and window 1 persist
            raise OSError("disk full")
        save(state)

    agent.registry.save = failing_save

    first, end = await asyncio.wait_for(
        asyncio.gather(poll(agent, "crash-episode", 0), poll(agent, "crash-episode", 1)), 5
    )

    assert first.model_extra["ng_window"]["last_call_id"] == "response-1"
    assert first.reward == pytest.approx(0.45)
    window = end.model_extra["ng_window"]
    assert (window["index"], window["final"], window["masked"]) == (2, True, True)
    assert end.model_extra[NOOA_TERMINATION_REASON_KEY] == "episode_crashed"
    assert NG_FAILURE_CLASS_KEY not in end.model_extra
