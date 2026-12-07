# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Window-RL regressions: infra ends, paused deadlines, stalled model replies, carry-over boundaries."""

import asyncio
from typing import Any

import pytest

from responses_api_agents.nooa_agent.tests.test_windows import FakeResources, llm_with_windows, solve
from responses_api_agents.nooa_agent.windows import CHEAT_PENALTY


def fail_policy_calls(llm, error: BaseException) -> None:
    """From now on the model server fails; the resources server still answers."""
    resources_post = llm._server_client.post.side_effect

    async def post(*, server_name: str, **kwargs: Any):
        if server_name == "resources":
            return await resources_post(server_name=server_name, **kwargs)
        raise error

    llm._server_client.post.side_effect = post


# ---- #12: a later infrastructure failure masks only the interrupted window


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ConnectionError("reset"), TimeoutError("slow")])
async def test_infra_failure_keeps_the_completed_window(error: BaseException) -> None:
    resources = FakeResources({"a": 0.5})
    llm, recorder, emitted = llm_with_windows(resources, {1: "a"})
    await solve(llm)  # call 1 writes "a"
    fail_policy_calls(llm, error)
    with pytest.raises(type(error)):
        await solve(llm)  # call 2's before_call closes window 1 (held), then the call fails
    closed = await recorder.close(interrupted=True)

    windows = emitted + closed
    assert [(w.index, w.last_call_id) for w in windows] == [(1, "response-1")]
    assert windows[0].window.reward == pytest.approx(0.45)  # graded before the failure: kept


@pytest.mark.asyncio
async def test_infra_failure_masks_the_open_window_but_keeps_a_cheat_penalty() -> None:
    resources = FakeResources({"a": 0.5, "b": 0.9})
    llm, recorder, emitted = llm_with_windows(resources, {1: "a", 2: "b"})
    await solve(llm)
    await solve(llm)  # window 1 emitted; call 2 writes "b": the open window changed the file
    recorder.cutter.flag_cheat_attempt()
    fail_policy_calls(llm, ConnectionError("reset"))
    with pytest.raises(ConnectionError):
        await solve(llm)
    closed = await recorder.close(interrupted=True)
    windows = emitted + closed
    assert windows[0].window.reward == pytest.approx(0.45)
    assert windows[1].window.reward == CHEAT_PENALTY  # held cheat window: penalty wins over masking

    # Without a cheat, the interrupted open window is masked.
    resources = FakeResources({"a": 0.5, "b": 0.9})
    llm, recorder, emitted = llm_with_windows(resources, {1: "a", 2: "b"})
    await solve(llm)
    await solve(llm)
    closed = await recorder.close(interrupted=True)
    assert [w.window.reward for w in emitted] == [pytest.approx(0.45)]
    assert [w.masked for w in closed] == [True]


# ---- #10: a paused episode's deadline does not run during the pause


def bare_recorder():
    from unittest.mock import MagicMock

    from responses_api_agents.nooa_agent.windows import WindowRecorder

    return WindowRecorder(server_client=MagicMock(), resources_server_name="resources", cookies={})


@pytest.mark.asyncio
async def test_pause_longer_than_the_budget_then_resume_uses_only_the_rest() -> None:
    recorder = bare_recorder()
    loop = asyncio.get_running_loop()
    marks: dict[str, float] = {}

    async def episode() -> None:
        async with asyncio.timeout(0.3) as deadline:
            recorder.episode_timeout = deadline
            await asyncio.sleep(0.1)  # 0.2 s of budget left
            async with recorder.calling():  # held during the pause
                marks["resumed"] = loop.time()
            await asyncio.sleep(1.0)  # longer than the rest: the deadline must fire after ~0.2 s

    task = asyncio.create_task(episode())
    await asyncio.sleep(0.05)
    await recorder.suspend()
    await asyncio.sleep(0.5)  # longer than the whole budget
    assert not task.done()  # the deadline did not fire during the pause
    await recorder.resume()
    with pytest.raises(TimeoutError):
        await task
    active_after_resume = loop.time() - marks["resumed"]
    assert 0.1 < active_after_resume < 0.4


@pytest.mark.asyncio
async def test_end_still_stops_a_paused_episode() -> None:
    recorder = bare_recorder()

    async def episode() -> None:
        async with asyncio.timeout(10) as deadline:
            recorder.episode_timeout = deadline
            await asyncio.sleep(10)

    task = asyncio.create_task(episode())
    await asyncio.sleep(0.01)
    await recorder.suspend()
    assert recorder.end()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(task, 1)


@pytest.mark.asyncio
async def test_a_deadline_attached_while_paused_is_disarmed() -> None:
    recorder = bare_recorder()
    await recorder.suspend()  # paused while the episode is still starting

    async def episode() -> None:
        async with asyncio.timeout(0.05) as deadline:
            recorder.attach_deadline(deadline)
            async with recorder.calling():
                pass

    task = asyncio.create_task(episode())
    await asyncio.sleep(0.2)
    assert not task.done()
    await recorder.resume()
    await asyncio.wait_for(task, 1)


# ---- #11: the per-call timeout covers reading the reply


class StallingModel:
    """A localhost model server that sends headers and part of the body, then stalls."""

    def __init__(self, status: int) -> None:
        self.status = status
        self.requests = 0
        self.session = None
        self.responses = []

    async def handle(self, request):
        from aiohttp import web

        self.requests += 1
        response = web.StreamResponse(status=self.status, headers={"Content-Type": "application/json"})
        await response.prepare(request)
        await response.write(b'{"id": "partial", ')
        await asyncio.sleep(1.5)  # far past the 0.2 s limit; short so the server shuts down fast
        return response

    async def post(self, *, server_name: str, url_path: str, json: Any, cookies: dict, headers: dict):
        response = await self.session.post(f"{self.url}{url_path}", json=json.model_dump(mode="json"))
        self.responses.append(response)
        return response


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 500])
async def test_a_stalled_reply_body_times_out_within_the_attempts(status: int) -> None:
    import aiohttp
    from aiohttp import web

    from responses_api_agents.nooa_agent.gym_llm import GymResponsesLLM, ModelCallTimeout, RolloutLLMState

    model = StallingModel(status)
    app = web.Application()
    app.router.add_post("/v1/responses", model.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    model.url = f"http://127.0.0.1:{port}"
    async with aiohttp.ClientSession() as session:
        model.session = session
        llm = GymResponsesLLM(
            server_client=model,
            model_server_name="policy",
            model_url_path="/v1/responses",
            state=RolloutLLMState(max_policy_calls=10),
            cookies={},
            call_timeout_secs=0.2,
            call_retries=1,
        )
        loop = asyncio.get_running_loop()
        started = loop.time()
        with pytest.raises(ModelCallTimeout):
            await asyncio.wait_for(llm.acall([{"role": "user", "content": "hi"}]), 3)
        assert loop.time() - started < 1.5
        assert model.requests == 2  # one retry, then the episode ends
        assert all(response.closed for response in model.responses)  # connections released
    await runner.cleanup()


# ---- #6: a carry-over keeps the window boundaries already cut


def _summary(windows) -> list[tuple]:
    return [
        (w.index, w.call_ids, round(w.window.reward, 6) if w.window.reward is not None else None, w.final)
        for w in windows
    ]


async def _episode_windows(carry_after: int | None) -> list[tuple]:
    """Three NOOA turns through the real strict chain; with ``carry_after``, the episode is saved
    after that many turns (as the registry and relay save it) and continued by a new LLM/recorder."""
    from responses_api_agents.nooa_agent.app import NOOAAgent  # noqa: F401  (the app's persistence path)
    from responses_api_agents.nooa_agent.tests import test_windows
    from responses_api_agents.nooa_agent.windows import WindowCutter

    resources = FakeResources({"a": 0.30, "b": 0.60, "c": 0.65})
    writes = {1: "a", 2: "b", 3: "c"}
    llm, recorder, emitted = llm_with_windows(resources, writes)
    recorder.cutter = WindowCutter(level_weight=0.5, level_min_turns=1)
    saved: dict = {}
    recorder._on_turn = lambda: saved.update(recorder.state_dict())
    turns = 0
    for _ in range(carry_after or 3):
        await solve(llm)
        turns += 1
    if carry_after is not None:
        relay_state = llm.resume_state()  # the relay saves this after every call
        history = list(test_windows._HISTORIES[id(llm)])  # NOOA's snapshot
        old_emitted = list(emitted)
        llm, recorder, emitted = llm_with_windows(resources, {k - turns: v for k, v in writes.items() if k > turns})
        emitted[:0] = old_emitted
        llm._calls = 0
        llm.load_resume_state(relay_state)
        recorder.cutter = WindowCutter()
        recorder.load_state_dict(saved, closed_windows=len(old_emitted))
        test_windows._HISTORIES[id(llm)] = history
        # The new server's fake model numbers its replies from where the old one stopped.
        real = llm._server_client.post.side_effect
        offset, count = turns, [0]

        async def renumbered(*, server_name: str, **kwargs):
            response = await real(server_name=server_name, **kwargs)
            if server_name != "resources":
                count[0] += 1
                n = count[0]
                for name in (b"response-", b"fc-", b"call-"):
                    response._payload = response._payload.replace(
                        name + str(n).encode() + b'"', name + str(n + offset).encode() + b'"'
                    )
            return response

        llm._server_client.post.side_effect = renumbered
        for _ in range(3 - turns):
            await solve(llm)
    closed = await recorder.close()
    if closed:
        closed[-1].final = True
    return _summary(emitted + closed)


@pytest.mark.asyncio
async def test_carry_over_matches_the_uninterrupted_episode() -> None:
    uninterrupted = await _episode_windows(None)
    assert [w[1] for w in uninterrupted] == [["response-1"], ["response-2"], ["response-3"]]
    assert any(w[2] is not None and w[2] > 0.4 for w in uninterrupted)  # a level bonus was paid
    assert await _episode_windows(2) == uninterrupted
