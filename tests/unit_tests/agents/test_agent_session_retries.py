# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from nemo_gym.agents.base_responses_api_agent import (
    AgentCloseSessionRequest,
    AgentCloseSessionResponse,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionSetupError,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    SimpleResponsesAPIAgent,
)
from nemo_gym.client.server_client import ServerClient
from nemo_gym.core.episode_context import current_rollout_id, rollout_context
from nemo_gym.server_runtime.request_handling.session_routing import SessionOwners
from nemo_gym.trajectory.trajectory_record import AgentObservationBundle


class _Agent(SimpleResponsesAPIAgent):
    async def responses(self, body):
        raise NotImplementedError

    async def run(self, body):
        raise NotImplementedError

    async def _seed_agent_session_state(self, body):
        return AgentSessionState(request=body)

    async def _close_agent_session_state(self, state):
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=AgentObservationBundle(source="test"),
            resources_cookies={"session": "updated"},
        )


@pytest.fixture
def agent():
    result = _Agent(
        config=BaseResponsesAPIAgentConfig(host="localhost", port=1, entrypoint="app.py", name="test"),
        server_client=MagicMock(spec=ServerClient),
    )
    result._seed_agent_session_state = AsyncMock(wraps=result._seed_agent_session_state)
    result._close_agent_session_state = AsyncMock(wraps=result._close_agent_session_state)
    return result


def _seed(index=0):
    return AgentSeedSessionRequest(
        agent_session_id=f"session-{index}",
        episode_id={"rollout_id": f"episode-{index}"},
        task_id={"taskset": "test", "task_id": str(index)},
    )


def _close(seed):
    return AgentCloseSessionRequest(agent_session_id=seed.agent_session_id, episode_id=seed.episode_id)


async def test_simultaneous_seed_retries_initialize_once_and_bind_all_fields(agent):
    seed = _seed()
    first, second = await asyncio.gather(
        *(agent.seed_agent_session(SimpleNamespace(session={}), seed) for _ in range(2))
    )
    assert first == second
    agent._seed_agent_session_state.assert_awaited_once()
    changed = AgentSeedSessionRequest.model_validate(
        seed.model_dump()
        | {
            "tool_accesses": [
                {"kind": "direct_http", "name": "different", "required": True, "base_url": "http://tools"}
            ]
        }
    )
    with pytest.raises(HTTPException, match="another seed request"):
        await agent.seed_agent_session(SimpleNamespace(session={}), changed)


async def test_close_retries_preserve_observations_after_many_other_closes(agent):
    seed = _seed()
    await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    first = await agent.close_agent_session(SimpleNamespace(session={}), _close(seed))
    for index in range(1, 67):
        await agent.close_agent_session(SimpleNamespace(session={}), _close(_seed(index)))
    retry = await agent.close_agent_session(SimpleNamespace(session={}), _close(seed))
    assert retry == first
    assert retry.agent_observations.source == "test"
    assert retry.resources_cookies == {"session": "updated"}
    agent._close_agent_session_state.assert_awaited_once()
    wrong = _close(seed).model_copy(update={"episode_id": _seed(1).episode_id})
    with pytest.raises(HTTPException, match="episode_id"):
        await agent.close_agent_session(SimpleNamespace(session={}), wrong)


async def test_seed_state_is_not_visible_before_setup_finishes(agent):
    seed = _seed()
    entered, release = asyncio.Event(), asyncio.Event()
    state = AgentSessionState(request=seed)

    async def initialize(body):
        entered.set()
        await release.wait()
        return state

    agent._seed_agent_session_state.side_effect = initialize
    task = asyncio.create_task(agent.seed_agent_session(SimpleNamespace(session={}), seed))
    await entered.wait()
    try:
        with pytest.raises(HTTPException) as error:
            agent._require_agent_session(seed.agent_session_id)
        assert error.value.status_code == 409
    finally:
        release.set()
        await task
    assert agent._require_agent_session(seed.agent_session_id) is state


async def test_ready_session_lookup_does_not_depend_on_bookkeeping_lock(agent):
    seed = _seed()
    await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    state = agent._require_agent_session(seed.agent_session_id)
    async with agent._locked_agent_session(seed.agent_session_id):
        assert agent._require_agent_session(seed.agent_session_id) is state


async def test_failed_close_retains_state_and_can_retry(agent):
    seed = _seed()
    await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    state = agent._require_agent_session(seed.agent_session_id)
    agent._close_agent_session_state.side_effect = RuntimeError("cleanup unavailable")
    with pytest.raises(RuntimeError, match="cleanup unavailable"):
        await agent.close_agent_session(SimpleNamespace(session={}), _close(seed))
    assert agent._session_records[seed.agent_session_id].state is state
    with pytest.raises(HTTPException, match="closing"):
        agent._require_agent_session(seed.agent_session_id)
    with pytest.raises(HTTPException, match="closing"):
        await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    agent._close_agent_session_state.side_effect = None
    result = await agent.close_agent_session(SimpleNamespace(session={}), _close(seed))
    assert result.agent_observations.source == "test"
    assert agent._session_records[seed.agent_session_id].state is None


async def test_close_retry_window_begins_after_cleanup_and_is_not_extended(agent, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("nemo_gym.agents.base_responses_api_agent.monotonic", lambda: clock[0])
    agent.config.session_close_retry_window_seconds = 10
    seed = _seed()
    request = SimpleNamespace(session={})
    await agent.seed_agent_session(request, seed)

    async def cleanup(state):
        clock[0] = 200.0
        return AgentCloseSessionResponse(agent_session_id=state.request.agent_session_id)

    agent._close_agent_session_state.side_effect = cleanup
    first = await agent.close_agent_session(request, _close(seed))
    clock[0] = 209.0
    assert await agent.close_agent_session(request, _close(seed)) == first
    clock[0] = 210.0
    with pytest.raises(AgentSessionConflictError, match="^409: Agent session is no longer available$"):
        await agent.close_agent_session(request, _close(seed))
    assert not agent._fenced_session_records
    assert not agent._session_records
    assert agent._agent_session_id_from_request(request) == seed.agent_session_id
    with pytest.raises(HTTPException):
        agent._require_agent_session(seed.agent_session_id)
    with pytest.raises(AgentSessionConflictError, match="cookie names a session that is no longer available"):
        await agent.seed_agent_session(request, seed)


async def test_unknown_close_prevents_delayed_seed_during_retry_window(agent):
    seed = _seed()
    await agent.close_agent_session(SimpleNamespace(session={}), _close(seed))
    with pytest.raises(HTTPException, match="already closed"):
        await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    agent._seed_agent_session_state.assert_not_awaited()
    agent._close_agent_session_state.assert_not_awaited()


async def test_failed_seed_releases_record_and_waiter_uses_current_lock(agent):
    seed = _seed()
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def initialize(body):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await release.wait()
            raise RuntimeError("setup failed")
        await asyncio.sleep(0)
        return AgentSessionState(request=body)

    agent._seed_agent_session_state.side_effect = initialize
    first = asyncio.create_task(agent.seed_agent_session(SimpleNamespace(session={}), seed))
    await entered.wait()
    second = asyncio.create_task(agent.seed_agent_session(SimpleNamespace(session={}), seed))
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(RuntimeError, match="setup failed"):
        await first
    third = asyncio.create_task(agent.seed_agent_session(SimpleNamespace(session={}), seed))
    assert await second == await third
    assert calls == 2
    assert len(agent._session_records) == 1


@pytest.mark.parametrize("marker", [None, "", 0, [], {}])
async def test_malformed_cookie_never_selects_host_path(agent, marker):
    with pytest.raises(HTTPException, match="Invalid agent session marker"):
        await agent.seed_agent_session(SimpleNamespace(session={"agent_session_id": marker}), _seed())
    agent._seed_agent_session_state.assert_not_awaited()


@pytest.mark.parametrize("error", [RuntimeError("partial setup"), asyncio.CancelledError("partial setup")])
async def test_failed_seed_retains_partial_state_only_for_cleanup(agent, error):
    seed = _seed()

    async def initialize(body):
        raise AgentSessionSetupError(AgentSessionState(request=body), error=error)

    agent._seed_agent_session_state.side_effect = initialize
    with pytest.raises(type(error), match="partial setup") as raised:
        await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    assert raised.value is error
    with pytest.raises(HTTPException, match="closing"):
        agent._require_agent_session(seed.agent_session_id)
    with pytest.raises(HTTPException, match="closing"):
        await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    await agent.close_agent_session(SimpleNamespace(session={}), _close(seed))
    agent._close_agent_session_state.assert_awaited_once()
    assert agent._session_records[seed.agent_session_id].state is None


async def test_request_and_close_response_cannot_mutate_stored_binding(agent):
    seed = _seed()
    await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    seed.task_id = seed.task_id.model_copy(update={"task_id": "changed"})
    assert agent._require_agent_session(seed.agent_session_id).request.task_id.task_id == "0"
    first = await agent.close_agent_session(SimpleNamespace(session={}), _close(seed))
    first.resources_cookies["session"] = "changed"
    retry = await agent.close_agent_session(SimpleNamespace(session={}), _close(seed))
    assert retry.resources_cookies == {"session": "updated"}


async def test_fence_expiry_does_not_expire_active_sessions(agent, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("nemo_gym.agents.base_responses_api_agent.monotonic", lambda: clock[0])
    seed = _seed()
    await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    state = agent._require_agent_session(seed.agent_session_id)
    await agent.close_agent_session(SimpleNamespace(session={}), _close(_seed(1)))
    clock[0] += 86400
    await agent.close_agent_session(SimpleNamespace(session={}), _close(_seed(2)))
    assert agent._require_agent_session(seed.agent_session_id) is state
    assert _seed(1).agent_session_id not in agent._session_records


@pytest.mark.parametrize("window", [0, -1, float("inf")])
def test_retry_window_must_be_positive_and_finite(window):
    with pytest.raises(ValidationError, match="session_close_retry_window_seconds"):
        BaseResponsesAPIAgentConfig(host="", port=0, entrypoint="", name="", session_close_retry_window_seconds=window)


async def _fail_seed_and_let_its_window_pass(agent, monkeypatch, seed):
    clock = [0.0]
    monkeypatch.setattr("nemo_gym.agents.base_responses_api_agent.monotonic", lambda: clock[0])

    async def initialize(body):
        raise AgentSessionSetupError(AgentSessionState(request=body), error=RuntimeError("partial setup"))

    agent._seed_agent_session_state.side_effect = initialize
    with pytest.raises(RuntimeError, match="partial setup"):
        await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    agent._seed_agent_session_state.side_effect = None
    clock[0] = agent.config.session_close_retry_window_seconds
    return clock


async def _sweep_from_another_rollout(agent):
    """Serve another session's seed under its own rollout; it finds the expired failed seed and starts its release."""
    with rollout_context("another-rollout"):
        await agent.seed_agent_session(SimpleNamespace(session={}), _seed(1))
    await asyncio.gather(*agent._failed_seed_releases)


async def test_a_failed_seed_is_released_under_its_own_rollout(agent, monkeypatch):
    seed = _seed()
    rollouts = []

    async def close(state):
        rollouts.append(current_rollout_id())
        return AgentCloseSessionResponse(agent_session_id=state.request.agent_session_id)

    await _fail_seed_and_let_its_window_pass(agent, monkeypatch, seed)
    agent._close_agent_session_state.side_effect = close

    await _sweep_from_another_rollout(agent)

    assert rollouts == ["episode-0"]
    assert seed.agent_session_id not in agent._session_records


async def test_a_failed_release_keeps_the_state_for_a_later_close(agent, monkeypatch):
    seed = _seed()
    clock = await _fail_seed_and_let_its_window_pass(agent, monkeypatch, seed)
    agent._close_agent_session_state.side_effect = RuntimeError("provider unavailable")

    await _sweep_from_another_rollout(agent)

    record = agent._session_records[seed.agent_session_id]
    assert record.state is not None and seed.agent_session_id in agent._failed_seed_records
    agent._close_agent_session_state.side_effect = None
    closed = await agent.close_agent_session(SimpleNamespace(session={}), _close(seed))
    assert closed.agent_session_id == seed.agent_session_id
    assert agent._close_agent_session_state.await_count == 2
    assert seed.agent_session_id not in agent._failed_seed_records
    clock[0] += 2 * agent.config.session_close_retry_window_seconds
    await agent.seed_agent_session(SimpleNamespace(session={}), _seed(2))
    assert seed.agent_session_id not in agent._session_records


async def test_lifespan_closes_open_sessions_and_preserves_saved_replies(agent):
    app = agent.setup_webserver()
    async with app.router.lifespan_context(app):
        first, second = _seed(), _seed(1)
        await agent.seed_agent_session(SimpleNamespace(session={}), first)
        await agent.seed_agent_session(SimpleNamespace(session={}), second)
        closed = await agent.close_agent_session(SimpleNamespace(session={}), _close(first))
    assert agent._close_agent_session_state.await_count == 2
    for seed in (first, second):
        result = await agent.close_agent_session(SimpleNamespace(session={}), _close(seed))
        assert result.agent_observations.source == "test"
        assert result.resources_cookies == {"session": "updated"}
        assert agent._session_records[seed.agent_session_id].state is None
    assert agent._session_records[first.agent_session_id].close_response == closed
    assert agent._close_agent_session_state.await_count == 2


async def test_shutdown_closes_partial_state_after_canceled_seed(agent):
    seed = _seed()
    state = AgentSessionState(request=seed)
    agent._seed_agent_session_state.side_effect = AgentSessionSetupError(state, error=asyncio.CancelledError())
    app = agent.setup_webserver()
    async with app.router.lifespan_context(app):
        with pytest.raises(asyncio.CancelledError):
            await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    agent._close_agent_session_state.assert_awaited_once_with(state)
    assert agent._session_records[seed.agent_session_id].state is None


async def test_shutdown_releases_rollout_ownership_but_keeps_the_saved_reply(agent, tmp_path):
    app = agent.setup_webserver()
    owners = SessionOwners(str(tmp_path), "a" * 32, agent.holds_agent_session)
    agent.use_agent_session_owners(owners)
    seed = _seed()
    rollout_key = f"/rollouts/{seed.episode_id.capture_key}"
    async with app.router.lifespan_context(app):
        await agent.seed_agent_session(SimpleNamespace(session={}), seed)
        assert owners.owner(rollout_key) == owners.routing_id
    assert owners.owner(rollout_key) is None
    assert not agent.holds_agent_session(rollout_key)
    saved_reply = await agent.close_agent_session(SimpleNamespace(session={}), _close(seed))
    assert saved_reply.agent_observations.source == "test"
    agent._close_agent_session_state.assert_awaited_once()


async def test_shutdown_budget_is_shared_and_failures_keep_handles(agent, caplog):
    agent.config.session_close_timeout_seconds = 0.02
    canceled = asyncio.Event()

    async def close(state):
        session_id = state.request.agent_session_id
        if session_id == "session-1":
            raise RuntimeError("cleanup failed")
        if session_id == "session-2":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                canceled.set()
                raise
        return await agent._close_agent_session_state._mock_wraps(state)

    agent._close_agent_session_state.side_effect = close
    app = agent.setup_webserver()
    loop = asyncio.get_running_loop()
    started = loop.time()
    async with app.router.lifespan_context(app):
        for index in range(3):
            await agent.seed_agent_session(SimpleNamespace(session={}), _seed(index))
    assert loop.time() - started < 0.5
    assert canceled.is_set()
    assert agent._session_records["session-0"].close_response is not None
    for session_id in ("session-1", "session-2"):
        record = agent._session_records[session_id]
        assert record.state is not None and record.close_response is None
        assert f"Agent session {session_id} cleanup unconfirmed" in caplog.text


async def test_shutdown_cancels_an_existing_failed_seed_release(agent):
    seed = _seed()
    await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    record = agent._session_records[seed.agent_session_id]
    entered, canceled = asyncio.Event(), asyncio.Event()

    async def close(state):
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            canceled.set()
            raise

    agent._close_agent_session_state.side_effect = close
    release = asyncio.create_task(agent._release_failed_seed(seed.agent_session_id, record))
    agent._failed_seed_releases.add(release)
    await entered.wait()
    agent.config.session_close_timeout_seconds = 0.01
    app = agent.setup_webserver()
    async with app.router.lifespan_context(app):
        pass
    assert canceled.is_set()
    assert release.cancelled()
    assert record.state is not None and record.close_response is None
    agent._close_agent_session_state.assert_awaited_once()


async def test_shutdown_cancellation_propagates_after_canceling_cleanup(agent):
    seed = _seed()
    await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    entered, canceled = asyncio.Event(), asyncio.Event()

    async def close(state):
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            canceled.set()
            raise

    agent._close_agent_session_state.side_effect = close
    app = agent.setup_webserver()

    async def shutdown():
        async with app.router.lifespan_context(app):
            pass

    task = asyncio.create_task(shutdown())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert canceled.is_set()
    assert agent._session_records[seed.agent_session_id].state is not None


async def test_cancellation_resistant_close_cannot_save_a_successful_reply(agent):
    seed = _seed()
    await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    release, entered = asyncio.Event(), asyncio.Event()
    agent.config.session_close_timeout_seconds = 0.01

    async def close(state):
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()
        return AgentCloseSessionResponse(agent_session_id=seed.agent_session_id)

    agent._close_agent_session_state.side_effect = close
    app = agent.setup_webserver()
    tasks_before = asyncio.all_tasks()
    async with app.router.lifespan_context(app):
        pass
    await entered.wait()
    tasks = asyncio.all_tasks() - tasks_before
    assert agent._session_records[seed.agent_session_id].state is not None
    release.set()
    await asyncio.gather(*tasks, return_exceptions=True)
    assert agent._session_records[seed.agent_session_id].close_response is None


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_shutdown_drain_budget_must_be_positive_and_finite(timeout):
    with pytest.raises(ValidationError):
        BaseResponsesAPIAgentConfig(
            host="localhost", port=1, entrypoint="app.py", name="test", session_close_timeout_seconds=timeout
        )


async def test_cached_close_does_not_bind_a_fresh_request_to_the_closed_session(agent):
    first = _seed(0)
    original_request = SimpleNamespace(session={})
    await agent.seed_agent_session(original_request, first)
    receipt = await agent.close_agent_session(original_request, _close(first))
    assert original_request.session == {"agent_session_id": first.agent_session_id}

    fresh_request = SimpleNamespace(session={})
    repeated = await agent.close_agent_session(fresh_request, _close(first))
    assert repeated == receipt
    assert fresh_request.session == {}
    second = _seed(1)
    seeded = await agent.seed_agent_session(fresh_request, second)
    assert seeded.agent_session_id == second.agent_session_id
    await agent.close_agent_session(fresh_request, _close(second))


@pytest.mark.parametrize("failed_seed_release", [False, True], ids=["close", "failed-seed-release"])
async def test_cleanup_after_handled_caller_cancellation_preserves_the_original_cancellation(
    agent, failed_seed_release
):
    seed = _seed()
    await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    record = agent._session_records[seed.agent_session_id]
    if failed_seed_release:
        agent._keep_failed_seed(seed.agent_session_id, record)
    cleaned = asyncio.Event()

    async def operation():
        task = asyncio.current_task()
        task.cancel("caller cancellation")
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            assert task.cancelling() == 1
            if failed_seed_release:
                await agent._release_failed_seed(seed.agent_session_id, record)
            else:
                receipt = await agent.close_agent_session(SimpleNamespace(session={}), _close(seed))
                assert receipt.agent_observations.source == "test"
            assert task.cancelling() == 1
            cleaned.set()
            raise

    task = asyncio.create_task(operation())
    with pytest.raises(asyncio.CancelledError, match="caller cancellation"):
        await task
    assert cleaned.is_set()
    assert task.cancelling() == 1
    assert record.state is None
    if failed_seed_release:
        assert seed.agent_session_id not in agent._session_records
    else:
        assert record.close_response is not None
    agent._close_agent_session_state.assert_awaited_once()


@pytest.mark.parametrize("failed_seed_release", [False, True], ids=["close", "failed-seed-release"])
@pytest.mark.parametrize("inherited_cancellation", [False, True], ids=["fresh-task", "canceled-caller"])
async def test_cleanup_cannot_discard_a_new_cancellation_suppressed_by_its_hook(
    agent, failed_seed_release, inherited_cancellation
):
    seed = _seed()
    await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    record = agent._session_records[seed.agent_session_id]
    if failed_seed_release:
        agent._keep_failed_seed(seed.agent_session_id, record)

    async def cleanup(state):
        asyncio.current_task().cancel("cleanup cancellation")
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            return AgentCloseSessionResponse(agent_session_id=seed.agent_session_id)

    agent._close_agent_session_state.side_effect = cleanup

    async def operation():
        if inherited_cancellation:
            asyncio.current_task().cancel("caller cancellation")
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                pass
        if failed_seed_release:
            await agent._release_failed_seed(seed.agent_session_id, record)
        else:
            await agent.close_agent_session(SimpleNamespace(session={}), _close(seed))

    task = asyncio.create_task(operation())
    with pytest.raises(asyncio.CancelledError):
        await task
    assert task.cancelling() == 1 + inherited_cancellation
    assert record.state is not None
    assert record.close_response is None
    assert agent._session_records[seed.agent_session_id] is record
    agent._close_agent_session_state.assert_awaited_once()


async def test_pending_auxiliary_cleanup_retains_session_for_a_fresh_close(agent):
    seed = _seed()
    await agent.seed_agent_session(SimpleNamespace(session={}), seed)
    state = agent._require_agent_session(seed.agent_session_id)
    pending = AgentCloseSessionResponse(
        agent_session_id=seed.agent_session_id, cleanup_confirmed=False, cleanup_pending=True
    )
    confirmed = AgentCloseSessionResponse(agent_session_id=seed.agent_session_id, cleanup_confirmed=True)
    agent._close_agent_session_state.side_effect = [pending, confirmed]
    request = SimpleNamespace(session={})

    first = await agent.close_agent_session(request, _close(seed))
    assert first.cleanup_pending and first.cleanup_confirmed is False
    assert agent._session_records[seed.agent_session_id].state is state
    with pytest.raises(HTTPException, match="closing"):
        agent._require_agent_session(seed.agent_session_id)

    second = await agent.close_agent_session(request, _close(seed))
    assert second.cleanup_confirmed and not second.cleanup_pending
    assert agent._session_records[seed.agent_session_id].state is None
    assert await agent.close_agent_session(request, _close(seed)) == second
    assert agent._close_agent_session_state.await_count == 2


def test_normal_close_route_omits_the_new_false_field_for_strict_readers(agent):
    from fastapi.testclient import TestClient

    seed = _seed()
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed.model_dump(mode="json"))
        assert created.status_code == 200, created.text
        closed = client.post("/v1/agent_sessions/close", json=_close(seed).model_dump(mode="json"))
        assert closed.status_code == 200, closed.text
        assert "cleanup_pending" not in closed.json()
        assert closed.json()["agent_session_id"] == seed.agent_session_id


@pytest.mark.parametrize("confirmed", [None, True])
def test_pending_cleanup_requires_an_explicit_unconfirmed_receipt(confirmed):
    with pytest.raises(ValidationError, match="cleanup_pending requires cleanup_confirmed=false"):
        AgentCloseSessionResponse(agent_session_id="s", cleanup_pending=True, cleanup_confirmed=confirmed)
