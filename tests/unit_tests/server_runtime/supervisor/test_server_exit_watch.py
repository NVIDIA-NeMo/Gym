# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import signal
import time
from unittest.mock import MagicMock

import pytest

from nemo_gym.server_runtime.supervisor.server_supervisor import ServerStartFailedError, ServerSupervisor


SERVER_OUTPUT = "free(): invalid pointer\n"
INTERVAL_S = 0.01


def _supervisor() -> ServerSupervisor:
    """A supervisor whose servers were all ready, with one running server whose output it keeps."""
    supervisor = ServerSupervisor()
    supervisor._servers_ready = True
    supervisor._head_server_thread = MagicMock(is_alive=MagicMock(return_value=True))
    supervisor._h2_ping_sidecar = None
    supervisor._processes = {"resources_server": MagicMock(poll=MagicMock(return_value=None))}
    supervisor._output_tails = {"resources_server": MagicMock(text=MagicMock(return_value=SERVER_OUTPUT))}
    return supervisor


def _exit_server(supervisor: ServerSupervisor) -> None:
    supervisor._processes["resources_server"].poll.return_value = -signal.SIGABRT


def _polls(supervisor: ServerSupervisor) -> int:
    return supervisor._processes["resources_server"].poll.call_count


async def _polls_before_and_after_a_wait(supervisor: ServerSupervisor) -> tuple[int, int]:
    """The poll count once a poll already handed to its thread has finished, and the count some intervals later."""
    await asyncio.sleep(10 * INTERVAL_S)
    polls = _polls(supervisor)
    await asyncio.sleep(10 * INTERVAL_S)
    return polls, _polls(supervisor)


def test_a_server_that_exits_ends_the_work_with_the_supervisors_error() -> None:
    supervisor = _supervisor()
    unwound: list[str] = []

    async def work() -> None:
        try:
            _exit_server(supervisor)
            await asyncio.sleep(600)
        finally:
            unwound.append("cleanup")

    async def caller() -> tuple[RuntimeError, int]:
        try:
            await supervisor.run_until_a_server_exits(work(), interval_s=INTERVAL_S)
        except RuntimeError as error:
            await asyncio.sleep(0)  # a cancellation left on the caller's task would be raised here
            return error, asyncio.current_task().cancelling()
        raise AssertionError("the work ended without the server's error")

    started = time.monotonic()
    error, cancelling = asyncio.run(caller())

    assert time.monotonic() - started < 60
    assert unwound == ["cleanup"]
    assert not isinstance(error, ServerStartFailedError)
    assert "Process `resources_server` finished unexpectedly!" in str(error) and SERVER_OUTPUT in str(error)
    assert error.__cause__ is None and error.__suppress_context__
    assert cancelling == 0


def test_a_head_server_that_stops_ends_the_work_too() -> None:
    supervisor = _supervisor()

    async def work() -> None:
        supervisor._head_server_thread.is_alive.return_value = False
        await asyncio.sleep(600)

    with pytest.raises(RuntimeError, match="Head server finished unexpectedly!"):
        asyncio.run(supervisor.run_until_a_server_exits(work(), interval_s=INTERVAL_S))


def test_an_error_the_work_raises_while_it_unwinds_is_the_cause_of_the_servers_error() -> None:
    supervisor = _supervisor()
    close_failed = ValueError("close failed")

    async def work() -> None:
        try:
            _exit_server(supervisor)
            await asyncio.sleep(600)
        except asyncio.CancelledError:
            raise close_failed from None

    with pytest.raises(RuntimeError, match="finished unexpectedly") as raised:
        asyncio.run(supervisor.run_until_a_server_exits(work(), interval_s=INTERVAL_S))

    assert raised.value.__cause__ is close_failed


def test_work_that_swallows_the_cancellation_still_ends_with_the_servers_error() -> None:
    supervisor = _supervisor()

    async def work() -> str:
        try:
            _exit_server(supervisor)
            await asyncio.sleep(600)
        except asyncio.CancelledError:
            pass
        return "partial"

    with pytest.raises(RuntimeError, match="finished unexpectedly"):
        asyncio.run(supervisor.run_until_a_server_exits(work(), interval_s=INTERVAL_S))


def test_work_whose_servers_stay_up_returns_its_result_and_the_watch_stops() -> None:
    supervisor = _supervisor()

    async def work() -> str:
        while _polls(supervisor) < 3:
            await asyncio.sleep(INTERVAL_S)
        return "collected"

    async def caller() -> tuple[str, int, int]:
        result = await supervisor.run_until_a_server_exits(work(), interval_s=INTERVAL_S)
        return result, *await _polls_before_and_after_a_wait(supervisor)

    result, polls, polls_later = asyncio.run(caller())

    assert result == "collected"
    assert polls >= 3 and polls_later == polls


def test_the_works_own_error_is_raised_unchanged() -> None:
    bad_config = ValueError("bad config")

    async def work() -> None:
        await asyncio.sleep(0)
        raise bad_config

    with pytest.raises(ValueError) as raised:
        asyncio.run(_supervisor().run_until_a_server_exits(work(), interval_s=INTERVAL_S))

    assert raised.value is bad_config and raised.value.__cause__ is None


def test_a_cancellation_from_outside_reaches_the_work_and_stays_a_cancellation() -> None:
    supervisor = _supervisor()
    seen: list[str] = []

    async def work() -> None:
        try:
            await asyncio.sleep(600)
        except asyncio.CancelledError:
            seen.append("cancelled")
            raise

    async def caller() -> tuple[int, int]:
        task = asyncio.create_task(supervisor.run_until_a_server_exits(work(), interval_s=INTERVAL_S))
        while _polls(supervisor) < 1:
            await asyncio.sleep(INTERVAL_S)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return await _polls_before_and_after_a_wait(supervisor)

    polls, polls_later = asyncio.run(caller())

    assert seen == ["cancelled"]
    assert polls_later == polls


def test_a_server_that_exits_while_a_cancellation_from_outside_ends_the_work_does_not_replace_it() -> None:
    supervisor = _supervisor()

    async def work() -> None:
        try:
            await asyncio.sleep(600)
        except asyncio.CancelledError:
            _exit_server(supervisor)
            polls = _polls(supervisor)
            while _polls(supervisor) <= polls:  # the next poll finds the exited server while the work unwinds
                await asyncio.sleep(INTERVAL_S)
            await asyncio.sleep(10 * INTERVAL_S)
            raise

    async def caller() -> int:
        task = asyncio.create_task(supervisor.run_until_a_server_exits(work(), interval_s=INTERVAL_S))
        while _polls(supervisor) < 1:
            await asyncio.sleep(INTERVAL_S)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return task.cancelling()

    assert asyncio.run(caller()) == 1


def test_a_server_that_exits_while_a_timeout_of_the_works_own_unwinds_still_ends_the_work() -> None:
    supervisor = _supervisor()

    async def step() -> None:
        try:
            await asyncio.sleep(600)
        except asyncio.CancelledError:
            _exit_server(supervisor)
            polls = _polls(supervisor)
            while _polls(supervisor) <= polls:  # the next poll finds the exited server while the timeout unwinds
                await asyncio.sleep(INTERVAL_S)
            await asyncio.sleep(10 * INTERVAL_S)
            raise

    async def work() -> None:
        try:
            async with asyncio.timeout(5 * INTERVAL_S):
                await step()
        except TimeoutError:
            pass
        await asyncio.sleep(600)

    with pytest.raises(RuntimeError, match="finished unexpectedly"):
        asyncio.run(supervisor.run_until_a_server_exits(work(), interval_s=INTERVAL_S))
