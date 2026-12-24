# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The worker pool against scripted workers: what happens when a worker exits, hangs or never becomes ready."""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from environment_servers.inspect.workers import HostWorkerChannel, HostWorkerLauncher, WorkerFailed, WorkerPool
from nemo_gym.data.tasks.inspect import WorkerEnvError


# How long after its result a scripted worker with ``then_exit`` exits.
EXIT_DELAY_S = 0.05


class ScriptedChannel:
    """A worker that answers each ``run`` command as ``answer`` says: a result, ``"exit"`` or ``"hang"``."""

    def __init__(self, answer: Callable[[dict[str, Any]], Any], *, ready: bool = True) -> None:
        self.answer = answer
        self.outbox: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self.stopped = False
        self.ready = ready
        self.commands: list[dict[str, Any]] = []

    async def send(self, message: dict[str, Any]) -> None:
        if "cmd" not in message:
            if self.ready:
                self.outbox.put_nowait({"type": "ready", "versions": {}})
            return
        self.commands.append(message)
        reply = self.answer(message)
        if reply == "hang":
            return
        if reply == "exit":
            self.outbox.put_nowait(None)
            return
        self.outbox.put_nowait({"type": "result", "episode": message["episode"], **reply})
        if reply.get("then_exit"):
            # The worker exits a moment after its result, so the pool has taken the result and sees the worker as
            # idle by the time it is gone.
            asyncio.get_running_loop().call_later(EXIT_DELAY_S, self.outbox.put_nowait, None)

    async def receive(self) -> dict[str, Any] | None:
        return await self.outbox.get()

    async def stop(self) -> None:
        self.stopped = True
        self.outbox.put_nowait(None)

    def log_tail(self) -> str:
        return "scripted worker log"


class ScriptedLauncher:
    def __init__(self, answer: Callable[[dict[str, Any]], Any], *, ready: bool = True) -> None:
        self.answer = answer
        self.ready = ready
        self.channels: list[ScriptedChannel] = []

    async def start(self, worker_id: str, environment: dict[str, str]) -> ScriptedChannel:
        self.channels.append(ScriptedChannel(self.answer, ready=self.ready))
        return self.channels[-1]


def make_pool(launcher: ScriptedLauncher, **overrides: Any) -> WorkerPool:
    settings: dict[str, Any] = {
        "samples_per_worker": 1,
        "max_workers": 1,
        "max_samples": 100,
        "start_timeout_s": 5,
        "environment": lambda worker_id: {},
        "on_message": lambda worker, message: None,
        "on_assigned": lambda episode, worker: None,
    }
    settings.update(overrides)
    return WorkerPool(launcher, **settings)


async def run(pool: WorkerPool, episode: str, sample: str = "s", *, timeout: float = 5) -> dict[str, Any]:
    return await asyncio.wait_for(
        pool.run("group", {"task": {}}, episode=episode, sample_id=sample, sample_hash="h"), timeout
    )


OK = {"epochs": []}


@pytest.mark.parametrize("samples_per_worker", [1, 4])
async def test_a_worker_that_exits_while_idle_gives_up_its_place_at_once(samples_per_worker: int):
    # The worker answers its sample and then exits, as a worker whose eval call ended does.
    launcher = ScriptedLauncher(lambda command: {**OK, "then_exit": True})
    pool = make_pool(launcher, samples_per_worker=samples_per_worker)

    first = await run(pool, "e1", "a")
    # The worker is idle when it exits: no episode is waiting on it that could notice.
    await asyncio.sleep(EXIT_DELAY_S * 4)
    # With one worker allowed, the next episode needs the dead worker's place: it must not wait for it forever.
    second = await run(pool, "e2", "b", timeout=2)

    assert (first["episode"], second["episode"]) == ("e1", "e2")
    assert len(launcher.channels) == 2
    assert launcher.channels[0].stopped
    await pool.close()


@pytest.mark.parametrize("samples_per_worker", [1, 4])
async def test_a_worker_that_crashes_mid_sample_fails_that_episode_and_is_replaced(samples_per_worker: int):
    answers = iter(["exit", OK])
    launcher = ScriptedLauncher(lambda command: next(answers))
    pool = make_pool(launcher, samples_per_worker=samples_per_worker)

    with pytest.raises(WorkerFailed, match="exited"):
        await run(pool, "e1", "a")
    assert (await run(pool, "e2", "b"))["episode"] == "e2"

    assert len(launcher.channels) == 2
    assert launcher.channels[0].stopped
    await pool.close()


async def test_a_worker_that_never_becomes_ready_is_stopped_and_reported():
    launcher = ScriptedLauncher(lambda command: OK, ready=False)
    pool = make_pool(launcher, start_timeout_s=0.2)

    with pytest.raises(WorkerFailed, match="not ready within"):
        await run(pool, "e1")

    assert launcher.channels[0].stopped
    # The place is free again: a later episode starts another worker instead of waiting.
    with pytest.raises(WorkerFailed, match="not ready within"):
        await run(pool, "e2")
    assert len(launcher.channels) == 2
    await pool.close()


@pytest.mark.parametrize("samples_per_worker", [1, 4])
async def test_a_cancelled_episode_retires_its_worker_and_the_next_episode_gets_a_fresh_one(samples_per_worker: int):
    answers = iter(["hang", OK])
    launcher = ScriptedLauncher(lambda command: next(answers))
    pool = make_pool(launcher, samples_per_worker=samples_per_worker)

    # An episode timeout cancels the request while its sample is still running in the worker.
    with pytest.raises(TimeoutError):
        await run(pool, "e1", "a", timeout=0.2)
    assert (await run(pool, "e2", "b"))["episode"] == "e2"

    # The hung worker was stopped, which ends its sample; nothing of it is left running.
    assert launcher.channels[0].stopped
    assert len(launcher.channels) == 2
    await pool.close()
    assert all(channel.stopped for channel in launcher.channels)


async def test_a_batched_worker_takes_an_id_once_as_inspect_reads_ids_and_the_ids_stay_typed():
    launcher = ScriptedLauncher(lambda command: OK)
    pool = make_pool(launcher, samples_per_worker=4, max_workers=2)

    # The integer 1 and the string "1" are one id to a running Inspect eval call, so they cannot share a worker.
    await run(pool, "e1", 1)
    await run(pool, "e2", "1")
    # Another id shares the first worker, and a repeat of an id both workers have run gets a fresh worker.
    await run(pool, "e3", 2)
    await run(pool, "e4", 1)

    given = [[command["sample_id"] for command in channel.commands] for channel in launcher.channels]
    assert given == [[1, 2], ["1"], [1]]
    assert [type(sample_id) for sample_id in given[0] + given[1]] == [int, int, str]
    await pool.close()


async def test_an_idle_worker_of_another_task_makes_room_when_the_pool_is_full():
    launcher = ScriptedLauncher(lambda command: OK)
    pool = make_pool(launcher, samples_per_worker=4)

    await asyncio.wait_for(pool.run("task-a", {}, episode="e1", sample_id="a", sample_hash="h"), 5)
    await asyncio.wait_for(pool.run("task-b", {}, episode="e2", sample_id="a", sample_hash="h"), 5)

    assert len(launcher.channels) == 2
    assert launcher.channels[0].stopped
    await pool.close()


async def test_an_exited_worker_leaves_the_pool_without_waiting_for_another_episode():
    launcher = ScriptedLauncher(lambda command: {**OK, "then_exit": True})
    pool = make_pool(launcher, max_workers=3)

    await run(pool, "e1", "a")
    for _ in range(50):
        if not pool._workers:
            break
        await asyncio.sleep(0.01)

    assert pool._workers == set()
    assert launcher.channels[0].stopped
    await pool.close()


async def test_a_worker_python_that_cannot_be_run_is_a_worker_environment_error_and_leaves_no_home(tmp_path: Path):
    launcher = HostWorkerLauncher(tmp_path / "no-such-python", tmp_path / "run")

    with pytest.raises(WorkerEnvError, match="no-such-python"):
        await launcher.start("w1", {})

    assert not (tmp_path / "run" / "workers" / "w1").exists()


class _EndedStdin:
    """The pipe to a worker that ended before the reader saw it: still open on this side, broken on the other."""

    def is_closing(self) -> bool:
        return False

    def write(self, data: bytes) -> None:
        pass

    async def drain(self) -> None:
        raise BrokenPipeError("the worker ended")


class _EndedProcess:
    stdin = _EndedStdin()


async def test_a_command_sent_to_a_worker_that_just_ended_is_a_worker_failure(tmp_path: Path):
    channel = HostWorkerChannel(_EndedProcess(), tmp_path, tmp_path / "worker.log", keep_home=True)

    with pytest.raises(WorkerFailed, match="ended before it took the command"):
        await channel.send({"cmd": "run"})


class StartingChannel(ScriptedChannel):
    """A worker whose start-up sends ``script``: pairs of a delay in seconds and the message sent after it."""

    def __init__(self, script: list[tuple[float, dict[str, Any]]]) -> None:
        super().__init__(lambda command: OK, ready=False)
        self.script = script

    async def send(self, message: dict[str, Any]) -> None:
        if "cmd" in message:
            return await super().send(message)
        for delay, sent in self.script:
            asyncio.get_running_loop().call_later(delay, self.outbox.put_nowait, sent)


class StartingLauncher:
    """Starts one worker per script, in order."""

    def __init__(self, *scripts: list[tuple[float, dict[str, Any]]]) -> None:
        self.scripts = list(scripts)
        self.channels: list[StartingChannel] = []

    async def start(self, worker_id: str, environment: dict[str, str]) -> StartingChannel:
        self.channels.append(StartingChannel(self.scripts[len(self.channels)]))
        return self.channels[-1]


READY = {"type": "ready", "versions": {}}


async def test_a_wait_for_a_load_held_outside_the_pool_ends_at_the_limit_for_the_wait():
    # The lock is one per machine, so its holder can be another run's worker, which this pool cannot stop.
    launcher = StartingLauncher([(0, {"type": "load_waiting"})])
    pool = make_pool(launcher, start_timeout_s=0.2, max_workers=2)

    with pytest.raises(WorkerFailed, match="waited 0 s for another process's load") as failed:
        await run(pool, "e1", timeout=3)

    # It counts as a load that may clear on another try, like a worker's own start limit.
    assert failed.value.message == {"code": "task_load_transient"}
    assert launcher.channels[0].stopped
    await pool.close()


async def test_a_worker_that_times_out_after_its_load_ended_does_not_fail_the_workers_waiting_for_their_turn():
    launcher = StartingLauncher(
        # Its load ends, and then it never becomes ready.
        [(0, {"type": "load_started"}), (0.05, {"type": "load_finished"})],
        # Waits for a load that is still running when the first worker times out, then loads and is ready.
        [
            (0, {"type": "load_waiting"}),
            (0.6, {"type": "load_started"}),
            (0.65, {"type": "load_finished"}),
            (0.7, READY),
        ],
    )
    pool = make_pool(launcher, start_timeout_s=0.4, max_workers=2)

    first, second = await asyncio.gather(run(pool, "e1"), run(pool, "e2"), return_exceptions=True)

    assert isinstance(first, WorkerFailed) and "not ready within" in str(first)
    assert second == {"type": "result", "episode": "e2", **OK}
    await pool.close()


async def test_a_worker_whose_own_load_does_not_end_fails_the_workers_waiting_for_their_turn_with_it():
    launcher = StartingLauncher([(0, {"type": "load_started"})], [(0, {"type": "load_waiting"})])
    pool = make_pool(launcher, start_timeout_s=0.3, max_workers=2)

    first, second = await asyncio.gather(run(pool, "e1"), run(pool, "e2"), return_exceptions=True)

    assert isinstance(first, WorkerFailed) and "not ready within" in str(first)
    assert isinstance(second, WorkerFailed) and "did not wait for its turn" in str(second)
    assert [channel.stopped for channel in launcher.channels] == [True, True]
    await pool.close()
