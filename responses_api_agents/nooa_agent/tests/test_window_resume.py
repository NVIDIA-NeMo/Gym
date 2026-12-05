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
"""Window RL across a trainer checkpoint: suspend/resume, per-turn registry saves."""

import asyncio
from pathlib import Path

import pytest
from fastapi import HTTPException

from nemo_gym.core import NeMoGymResponse
from responses_api_agents.nooa_agent.app import NOOA_TERMINATION_REASON_KEY, _Episode
from responses_api_agents.nooa_agent.runner import NOOARunResult
from responses_api_agents.nooa_agent.tests.test_gym_llm import model_response
from responses_api_agents.nooa_agent.tests.test_runner import WaitingAgent
from responses_api_agents.nooa_agent.tests.test_window_rl import SteppedRunner, next_poll, poll, window_agent
from responses_api_agents.nooa_agent.tests.test_windows import FakeResources, llm_with_windows, rounded, solve
from responses_api_agents.nooa_agent.tests.window_rl_helpers import episode as run_episode


@pytest.mark.asyncio
async def test_resume_keeps_the_open_window_and_its_reward() -> None:
    resources = FakeResources({"a": 0.30, "b": 0.50, "c": 0.90})
    llm, recorder, emitted = llm_with_windows(resources, {1: "a", 3: "c"})
    await solve(llm)
    await solve(llm)  # closes window 1 (call 1 wrote "a"); window 2 is open
    model_calls = lambda: sum(
        call.kwargs["server_name"] == "policy" for call in llm._server_client.post.call_args_list
    )  # noqa: E731

    await recorder.suspend()
    held = asyncio.create_task(solve(llm))
    await asyncio.sleep(0.05)
    assert model_calls() == 2  # the next policy call waits for the resume
    resources.pending = "b"  # a tool still running during the pause rewrites the file
    await recorder.resume()
    await held
    closed = await recorder.close()

    windows = emitted + closed
    assert [(w.index, w.window.first_turn, w.window.last_turn) for w in windows] == [(1, 0, 0), (2, 1, 1), (3, 2, 2)]
    # The window spanning the pause is not masked: the file its tools wrote during the
    # pause closes it with its own reward (0.50 - 0.30).
    assert rounded([w.window for w in windows]) == [0.25, 0.2, 0.4]
    assert windows[1].window.value == pytest.approx(0.25)
    assert windows[1].last_call_id == "response-2"


@pytest.mark.asyncio
async def test_resume_does_not_regrade_and_extends_the_episode_timeout() -> None:
    resources = FakeResources({"a": 0.30})
    llm, recorder, emitted = llm_with_windows(resources, {1: "a"})
    await solve(llm)
    await solve(llm)
    async with asyncio.timeout(60) as episode_timeout:
        recorder.episode_timeout = episode_timeout
        deadline = episode_timeout.when()
        await recorder.suspend()
        await asyncio.sleep(0.05)
        grades = resources.paths.count("/grade_submission")
        await recorder.resume()
        assert resources.paths.count("/grade_submission") == grades
        assert episode_timeout.when() >= deadline + 0.05
    # Suspending without calls in flight, or resuming twice, is harmless.
    await recorder.resume()
    assert not recorder.suspended
    await solve(llm)
    closed = await recorder.close()
    assert [w.masked for w in emitted + closed] == [False, True]  # window 1, then the masked tail


@pytest.mark.asyncio
async def test_end_all_grades_the_open_window_with_its_reward() -> None:
    """The job's last checkpoint: a file change in the open window is graded and trained."""
    agent = window_agent("WaitingAgent", FakeResources({"a": 0.5}), {1: "a"}, window_episode_timeout_secs=600)
    WaitingAgent.ready = asyncio.Event()
    try:
        polled = asyncio.create_task(poll(agent, "ending"))
        await asyncio.wait_for(WaitingAgent.ready.wait(), 5)
        assert await asyncio.wait_for(agent.end_all(), 5) == {"ended": ["ending"]}
        result = await asyncio.wait_for(polled, 5)
    finally:
        WaitingAgent.ready = None
    window = result.model_extra["ng_window"]
    assert (window["final"], window["masked"], window["last_call_id"]) == (True, False, "response-1")
    assert result.reward == pytest.approx(0.45)
    assert result.model_extra[NOOA_TERMINATION_REASON_KEY] == "link_end"
    assert await agent.resume_all() == {"resumed": []}


@pytest.mark.asyncio
async def test_end_all_without_any_file_change_keeps_a_zero_window() -> None:
    agent = window_agent("WaitingAgent", FakeResources({"a": 0.5}), {}, window_episode_timeout_secs=600)
    WaitingAgent.ready = asyncio.Event()
    try:
        polled = asyncio.create_task(poll(agent, "idle"))
        await asyncio.wait_for(WaitingAgent.ready.wait(), 5)
        await asyncio.wait_for(agent.end_all(), 5)
        result = await asyncio.wait_for(polled, 5)
    finally:
        WaitingAgent.ready = None
    window = result.model_extra["ng_window"]
    assert (window["index"], window["final"], window["masked"], window["reward"]) == (1, True, False, 0.0)
    assert result.model_extra[NOOA_TERMINATION_REASON_KEY] == "link_end"


@pytest.mark.asyncio
async def test_end_all_after_an_earlier_change_masks_the_unchanged_tail(tmp_path: Path) -> None:
    resources = FakeResources({"a": 0.30})
    agent = window_agent("BudgetAgent", resources, {}, episode_registry_dir=str(tmp_path / "episodes"))
    runner = agent.window_runner = SteppedRunner(resources)
    first = await next_poll(agent, "changed", 0, runner)  # call 1 wrote "a"; call 2 is open
    resources.file = "a"  # call 2's tools leave the file unchanged
    polled = asyncio.create_task(poll(agent, "changed", 1))
    assert await asyncio.wait_for(agent.end_all(), 5) == {"ended": ["changed"]}
    end = await asyncio.wait_for(polled, 5)
    assert first.reward == pytest.approx(0.25)
    window = end.model_extra["ng_window"]
    assert (window["index"], window["final"], window["masked"]) == (2, True, True)
    assert end.model_extra[NOOA_TERMINATION_REASON_KEY] == "link_end"


@pytest.mark.asyncio
async def test_an_ended_episode_stays_held_and_a_starting_one_is_not_ended() -> None:
    resources = FakeResources({"a": 0.30})
    llm, recorder, _ = llm_with_windows(resources, {})
    assert recorder.end() is False  # no episode timeout yet: still starting
    await solve(llm)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(60) as episode_timeout:
            recorder.episode_timeout = episode_timeout
            await recorder.suspend()
            assert recorder.end() is True
            await recorder.resume()
            assert recorder.suspended
            await asyncio.sleep(5)


@pytest.mark.asyncio
async def test_suspend_all_and_resume_all_reach_only_running_episodes() -> None:
    agent = window_agent("BudgetAgent", FakeResources({"a": 0.5}), {})
    actions: list[tuple[str, str]] = []

    class Recorder:
        def __init__(self, name: str) -> None:
            self.name, self.suspended = name, False

        async def suspend(self) -> None:
            actions.append(("suspend", self.name))
            self.suspended = True

        async def resume(self) -> None:
            actions.append(("resume", self.name))
            self.suspended = False

    agent.episodes["run"] = _Episode({"done": False}, recorder=Recorder("run"))
    agent.episodes["done"] = _Episode({"done": True}, recorder=Recorder("done"))
    agent.episodes["starting"] = _Episode({"done": False})

    assert await agent.suspend_all() == {"suspended": ["run"]}
    assert await agent.resume_all() == {"resumed": ["run"]}
    assert actions == [("suspend", "run"), ("resume", "run")]
    routes = {route.path for route in agent.setup_webserver().routes}
    assert {"/suspend_all", "/resume_all"} <= routes


@pytest.mark.asyncio
async def test_registry_saves_the_cutter_after_every_turn(tmp_path: Path) -> None:
    agent = window_agent(
        "BudgetAgent", FakeResources({"a": 0.5}), {1: "a"}, episode_registry_dir=str(tmp_path / "episodes")
    )
    save = agent.registry.save
    saved_call_ids: list[list[str]] = []

    def recording_save(state: dict) -> None:
        saved_call_ids.append(list(state.get("call_ids", [])))
        save(state)

    agent.registry.save = recording_save
    result = await asyncio.wait_for(poll(agent, "turns"), 5)
    # BudgetAgent's 2nd and 3rd calls are separate conversations, off the trained chain:
    # the chain has one call, saved before its (final) window.
    assert result.model_extra["ng_window"]["final"]
    assert ["response-1"] in saved_call_ids and ["response-1", "response-2"] not in saved_call_ids
    assert "cutter" in agent.registry.load("turns")


@pytest.mark.asyncio
async def test_unknown_episode_past_window_zero_is_not_restarted() -> None:
    agent = window_agent("BudgetAgent", FakeResources({"a": 0.5}), {})
    with pytest.raises(HTTPException) as error:
        await poll(agent, "lost-episode", after=2)
    assert error.value.status_code == 404
    assert "lost-episode" not in agent.episodes


class ResumedRunner:
    """The next job's worker: call 3 writes "c", then the episode ends."""

    def __init__(self, resources: FakeResources) -> None:
        self.resources = resources
        self.requests: list = []

    async def run(self, run_request):
        self.requests.append(run_request)
        recorder = run_request.windows
        await recorder.before_call()
        recorder.record_call(NeMoGymResponse.model_validate(model_response(response_id="response-3")))
        self.resources.file = "c"
        return NOOARunResult(
            episode=run_episode(),
            return_value="done",
            model_cookies=run_request.model_cookies,
            resource_cookies=run_request.resource_cookies,
        )


@pytest.mark.asyncio
async def test_carry_over_continues_the_episode_in_the_next_job(tmp_path: Path) -> None:
    resources = FakeResources({"a": 0.30, "b": 0.55, "c": 0.60})
    registry = str(tmp_path / "episodes")
    agent = window_agent("BudgetAgent", resources, {}, episode_registry_dir=registry, carry_over_episodes=True)
    runner = agent.window_runner = SteppedRunner(resources)
    first = await next_poll(agent, "carried", 0, runner)  # window 1 (call 1 wrote "a"); call 2 wrote "b"
    assert await asyncio.wait_for(agent.end_all(), 5) == {"ended": [], "carried": ["carried"]}
    saved = agent.registry.load("carried")
    assert saved["done"] is False and saved["call_ids"] == ["response-1", "response-2"]
    agent.episodes["carried"].task.cancel()  # the old job's process is gone

    # The next job: a new server on the same registry continues the episode when re-polled.
    nxt = window_agent("BudgetAgent", resources, {}, episode_registry_dir=registry, carry_over_episodes=True)
    resumed = nxt.window_runner = ResumedRunner(resources)
    second = await asyncio.wait_for(poll(nxt, "carried", 1), 5)
    third = await asyncio.wait_for(poll(nxt, "carried", 2), 5)
    windows = [r.model_extra["ng_window"] for r in (first, second, third)]
    assert [(w["index"], w["call_ids"], w["final"]) for w in windows] == [
        (1, ["response-1"], False),
        (2, ["response-2"], False),  # opened in the old job, closed by the file it left
        (3, ["response-3"], True),
    ]
    assert [round(r.reward, 6) for r in (first, second, third)] == [0.25, 0.25, 0.05]
    assert resumed.requests[0].resource_cookies == saved["resource_cookies"]
    assert nxt.registry.load("carried")["carry_overs"] == 1


@pytest.mark.asyncio
async def test_carry_over_limit_ends_the_episode_and_off_keeps_the_old_behaviour(tmp_path: Path) -> None:
    resources = FakeResources({"a": 0.30, "b": 0.55, "c": 0.60})
    agent = window_agent(
        "BudgetAgent",
        resources,
        {},
        episode_registry_dir=str(tmp_path / "e1"),
        carry_over_episodes=True,
        max_carry_overs=0,
    )
    runner = agent.window_runner = SteppedRunner(resources)
    await next_poll(agent, "limit", 0, runner)
    polled = asyncio.create_task(poll(agent, "limit", 1))
    assert await asyncio.wait_for(agent.end_all(), 5) == {"ended": ["limit"], "carried": []}
    assert (await asyncio.wait_for(polled, 5)).model_extra[NOOA_TERMINATION_REASON_KEY] == "link_end"

    # Carry-over off: an unfinished registry episode is closed as agent_restarted at startup.
    registry = str(tmp_path / "e2")
    old = window_agent("BudgetAgent", resources, {}, episode_registry_dir=registry)
    old.registry.save(
        {"episode_id": "x", "record": {}, "windows": [], "done": False, "seed": {}, "resource_cookies": {}}
    )
    window_agent("BudgetAgent", resources, {}, episode_registry_dir=registry)
    state = old.registry.load("x")
    assert state["done"] and state["windows"][-1][NOOA_TERMINATION_REASON_KEY] == "agent_restarted"


@pytest.mark.asyncio
async def test_end_all_survives_an_episode_finishing_while_it_pauses() -> None:
    """An episode whose last window is taken during the pause leaves ``agent.episodes``."""
    agent = window_agent("BudgetAgent", FakeResources({"a": 0.5}), {}, carry_over_episodes=True)

    class Recorder:
        def __init__(self, episode_id: str, finishes: bool) -> None:
            self.episode_id, self.finishes = episode_id, finishes

        async def suspend(self) -> None:
            if self.finishes:
                agent.episodes.pop(self.episode_id).state["done"] = True

        def end(self) -> bool:
            return False

    seeded = {"done": False, "seed": {}, "resource_cookies": {}}
    agent.episodes["gone"] = _Episode(dict(seeded), recorder=Recorder("gone", True))
    agent.episodes["run"] = _Episode(dict(seeded), recorder=Recorder("run", False))
    assert await asyncio.wait_for(agent.end_all(), 5) == {"ended": [], "carried": ["run"]}


@pytest.mark.asyncio
async def test_carry_over_reads_no_registry_entry_at_startup(tmp_path: Path) -> None:
    """With carry-over the registry (100+ GB of finished episodes) is not scanned at startup;
    an unfinished episode that cannot be carried is closed when the trainer polls it."""
    resources = FakeResources({"a": 0.5})
    registry = tmp_path / "e"
    old = window_agent("BudgetAgent", resources, {}, episode_registry_dir=str(registry))
    old.registry.save(
        {"episode_id": "x", "record": {}, "windows": [], "done": False, "seed": {}, "resource_cookies": {}}
    )
    (registry / "corrupt.json").write_text("{not json")  # would raise if startup read it
    agent = window_agent(
        "BudgetAgent", resources, {}, episode_registry_dir=str(registry), carry_over_episodes=True, max_carry_overs=0
    )
    assert not agent.registry.load("x")["done"]
    with pytest.raises(HTTPException):  # closed with a masked end window, nothing after window 1
        await asyncio.wait_for(poll(agent, "x", 1), 5)
    state = agent.registry.load("x")
    assert state["done"] and state["windows"][-1][NOOA_TERMINATION_REASON_KEY] == "agent_restarted"
