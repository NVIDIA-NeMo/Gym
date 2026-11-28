# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Start Inspect workers and hand them samples, for the ``inspect`` Environment Server.

A ``WorkerLauncher`` decides where a worker runs. ``HostWorkerLauncher`` starts it as a process on this machine;
a launcher that runs the same command in a sandbox lent to the worker fits the same interface. Everything above
the launcher (``Worker``, ``WorkerPool``) only exchanges JSON-line messages with the worker.
"""

import asyncio
import json
import logging
import shutil
import signal
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol

from nemo_gym.data.tasks.inspect import (
    WorkerEnvError,
    fresh_worker_home,
    signal_worker_group,
    worker_command,
    worker_environment,
)


LOGGER = logging.getLogger(__name__)

# One worker runs at most this many samples at once: Inspect's model client uses httpx, which Gym keeps away from
# high concurrency.
MAX_SAMPLES_PER_WORKER = 64


class WorkerFailed(Exception):
    """A worker ended, or reported a problem, before it returned an episode's result.

    ``message`` is the worker's own ``stopped`` or ``fatal`` message when it sent one, else ``None``.
    """

    def __init__(self, reason: str, message: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.message = message


class RunCancelled(WorkerFailed):
    """The run stopped before this episode's sample was handed to a worker; the sample never started."""


class WorkerChannel(Protocol):
    """A started worker: JSON lines in, JSON lines out."""

    async def send(self, message: Mapping[str, Any]) -> None: ...

    async def receive(self) -> dict[str, Any] | None:
        """The worker's next message; ``None`` once it has exited."""

    async def stop(self) -> None:
        """End the worker and release what it held. Safe to call twice."""

    def log_tail(self) -> str: ...


class WorkerLauncher(Protocol):
    """Starts one worker in ``serve`` mode with the model addresses in ``environment``."""

    async def start(self, worker_id: str, environment: Mapping[str, str]) -> WorkerChannel: ...


class HostWorkerChannel:
    """A worker process on this machine, with a private folder that is removed when the worker stops.

    The process must lead a process group of its own: stopping the worker ends every process in that group.
    """

    def __init__(self, process: asyncio.subprocess.Process, home: Path, log_path: Path, *, keep_home: bool) -> None:
        self._process = process
        self._home = home
        self._log_path = log_path
        self._keep_home = keep_home
        self._stopped = False

    async def send(self, message: Mapping[str, Any]) -> None:
        if self._process.stdin is None or self._process.stdin.is_closing():
            raise WorkerFailed("The Inspect worker is not accepting commands")
        try:
            self._process.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            await self._process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as error:
            # The worker ended between two commands: the same failure as one that ends while it runs a sample.
            raise WorkerFailed("The Inspect worker ended before it took the command") from error

    async def receive(self) -> dict[str, Any] | None:
        while True:
            line = await self._process.stdout.readline()
            if not line:
                return None
            text = line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                LOGGER.warning(f"Inspect worker wrote a line that is not a message: {text[:200]!r}")

    async def stop(self) -> None:
        if self._stopped:
            return
        process = self._process
        try:
            if process.returncode is None:
                try:
                    if process.stdin is not None and not process.stdin.is_closing():
                        process.stdin.write(b'{"cmd": "stop"}\n')
                        process.stdin.close()
                    await asyncio.wait_for(process.wait(), timeout=10)
                except (TimeoutError, ConnectionError, OSError):
                    pass
        finally:
            # The worker leads a process group. Whatever is left in it ends here, however the worker ended and
            # also when this stop is cancelled: the worker itself if it did not stop, and any process the eval
            # started and left running.
            signal_worker_group(process.pid, signal.SIGKILL)
        await process.wait()
        self._stopped = True
        if not self._keep_home:
            await asyncio.to_thread(shutil.rmtree, self._home, True)

    def log_tail(self) -> str:
        try:
            return self._log_path.read_text(encoding="utf-8", errors="replace").strip()[-1500:]
        except OSError:
            return ""


class HostWorkerLauncher:
    """Runs each worker as a process on this machine. A debug setting: the eval's code runs on the host."""

    def __init__(self, python: Path, run_dir: Path, *, keep_homes: bool = False) -> None:
        self._python = python
        self._run_dir = run_dir
        self._keep_homes = keep_homes

    async def start(self, worker_id: str, environment: Mapping[str, str]) -> HostWorkerChannel:
        home = fresh_worker_home(self._run_dir / "workers" / worker_id)
        log_path = home / "worker.log"
        try:
            process = await self._start_process(home, log_path, environment)
        except OSError as error:
            # Every worker would meet the same failure, so the caller stops the run instead of failing each sample.
            shutil.rmtree(home, ignore_errors=True)
            raise WorkerEnvError(f"The Inspect worker could not be started with {self._python}: {error}") from error
        return HostWorkerChannel(process, home, log_path, keep_home=self._keep_homes)

    async def _start_process(
        self, home: Path, log_path: Path, environment: Mapping[str, str]
    ) -> asyncio.subprocess.Process:
        with log_path.open("wb") as log:
            return await asyncio.create_subprocess_exec(
                *worker_command(self._python, "serve"),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=log,
                env=worker_environment(home=home, extra=environment),
                # Never the directory the server was started from: see worker_command.
                cwd=home,
                # A process group of its own, so stopping the worker can end every process it started.
                start_new_session=True,
                # A sample's result is one line and can hold a long conversation.
                limit=256 * 1024 * 1024,
            )


def eval_call_id(sample_id: int | str) -> str:
    """The id one Inspect eval call knows a sample by: its text, so the integer 1 and the string "1" are one id.

    Gym keeps such ids apart as two samples. A batched worker is one eval call and takes each of these ids once,
    so two samples whose ids are alike as text run in different workers.
    """
    return str(sample_id)


class Worker:
    """One started worker and the episodes it is running."""

    def __init__(
        self,
        worker_id: str,
        channel: WorkerChannel,
        *,
        capacity: int,
        on_message: Callable[["Worker", dict[str, Any]], None],
        on_exit: Callable[["Worker"], None] = lambda worker: None,
    ) -> None:
        self.worker_id = worker_id
        self._on_exit = on_exit
        self.capacity = capacity
        self.info: dict[str, Any] = {}
        self.failure: WorkerFailed | None = None
        # Sample ids this worker has been given, as ``eval_call_id`` names them. Inspect runs a sample id once per
        # eval call, and a batched worker is one call, so a repeat of a sample goes to another worker.
        self.seen: set[str] = set()
        # Places held for episodes whose command is not sent yet, samples it has finished, and whether it takes
        # no more.
        self.reserved = 0
        self.finished = 0
        self.retiring = False
        self._channel = channel
        self._on_message = on_message
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        # Episodes whose sample the worker was given and has not reported on. An episode that stopped waiting (it
        # timed out, say) leaves ``_pending`` at once, but its sample runs on, and can call a model, until its
        # result arrives or the worker ends.
        self.running: set[str] = set()
        self._reader: asyncio.Task[None] | None = None
        # While starting: whether the worker is waiting for another worker's load of its task to end, whether
        # its own load is running, and the failure it starts with when the load it waited for never ended.
        self.load_waiting = False
        self.loading = False
        self.start_failure: WorkerFailed | None = None

    @property
    def free(self) -> int:
        return 0 if self.failure is not None else self.capacity - len(self._pending) - self.reserved

    @property
    def idle(self) -> bool:
        return not self._pending and not self.reserved

    async def start(self, settings: Mapping[str, Any], *, timeout_s: float, load_wait_timeout_s: float) -> None:
        """Send the worker its settings and wait until it is ready to run samples.

        ``timeout_s`` limits the worker's own start-up and load. ``load_wait_timeout_s`` limits the time it waits
        for other workers' loads of its task.
        """
        await self._channel.send(settings)
        loop = asyncio.get_running_loop()
        try:
            # Workers of one task load it one at a time. The time this worker waits for another one's load is
            # not its own start-up: while it waits it is under the limit for the wait, and its own limit starts
            # again when its turn comes. A worker of this pool that holds the load is under its own limit; the
            # limit for the wait also ends a wait for a process this pool does not know (another run's worker).
            async with asyncio.timeout(timeout_s) as limit:
                while True:
                    message = await self._channel.receive()
                    if message is None:
                        raise self.start_failure or WorkerFailed(
                            f"The Inspect worker exited while starting:\n{self._channel.log_tail()}"
                        )
                    kind = message.get("type")
                    if kind == "ready":
                        self.info = message
                        break
                    if kind in ("stopped", "fatal"):
                        raise WorkerFailed(_describe(message), message)
                    if kind == "load_waiting":
                        self.load_waiting = True
                        limit.reschedule(loop.time() + load_wait_timeout_s)
                    elif kind == "load_started":
                        if self.load_waiting:
                            limit.reschedule(loop.time() + timeout_s)
                        self.load_waiting, self.loading = False, True
                    elif kind == "load_finished":
                        self.loading = False
                    else:
                        self._on_message(self, message)
        except TimeoutError as error:
            # Counted as a load that may clear on another try: after a few in a row the run stops.
            reason = (
                f"The Inspect worker waited {load_wait_timeout_s:.0f} s for another process's load of its task, "
                "which did not end"
                if self.load_waiting
                else f"The Inspect worker was not ready within {timeout_s:.0f} s"
            )
            raise WorkerFailed(reason, {"code": "task_load_transient"}) from error
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        try:
            while True:
                message = await self._channel.receive()
                if message is None:
                    self._fail_all(WorkerFailed(f"The Inspect worker exited:\n{self._channel.log_tail()}"))
                    self._on_exit(self)
                    return
                kind = message.get("type")
                if kind == "result":
                    self.running.discard(message.get("episode", ""))
                    future = self._pending.pop(message.get("episode", ""), None)
                    if future is not None and not future.done():
                        future.set_result(message)
                    continue
                self._on_message(self, message)
                if kind == "fatal":
                    failure = WorkerFailed(_describe(message), message)
                    episode = message.get("episode")
                    future = self._pending.pop(episode, None) if episode else None
                    if future is not None and not future.done():
                        future.set_exception(failure)
                    elif episode is None:
                        self._fail_all(failure)
        except Exception as error:
            self._fail_all(WorkerFailed(f"Lost the Inspect worker: {type(error).__name__}: {error}"))
            self._on_exit(self)

    def _fail_all(self, failure: WorkerFailed) -> None:
        self.failure = failure
        for future in self._pending.values():
            if not future.done():
                future.set_exception(failure)
        self._pending.clear()
        self.running.clear()

    async def run(self, episode: str, sample_id: int | str, sample_hash: str) -> dict[str, Any]:
        """Run one sample and return the worker's result message for it."""
        if self.failure is not None:
            raise self.failure
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[episode] = future
        self.running.add(episode)
        self.seen.add(eval_call_id(sample_id))
        try:
            await self._channel.send(
                {"cmd": "run", "episode": episode, "sample_id": sample_id, "sample_hash": sample_hash}
            )
            return await future
        finally:
            self._pending.pop(episode, None)

    async def close(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
        self._fail_all(WorkerFailed("The Inspect worker was stopped"))
        await self._channel.stop()


def _describe(message: Mapping[str, Any]) -> str:
    if message.get("type") == "stopped":
        return " ".join(
            f"{finding.get('message', '')} {finding.get('fix', '')}".strip() for finding in message.get("findings", [])
        )
    return f"{message.get('message', 'The Inspect worker failed')} {message.get('fix', '')}".strip()


class WorkerPool:
    """Runs each episode's sample in a long-lived worker.

    A worker loads its task once and then runs samples: one after another with ``samples_per_worker`` 1, up to
    that many at once above it. Workers are shared only by episodes of the same task and settings (``group``); at
    most ``max_workers`` exist at once and later episodes wait. A worker is retired, once idle, after
    ``max_samples`` samples or after any sample ``retire_after`` flags, such as one that ended in an error.
    """

    def __init__(
        self,
        launcher: WorkerLauncher,
        *,
        samples_per_worker: int,
        max_workers: int,
        max_samples: int,
        start_timeout_s: float,
        environment: Callable[[str], Mapping[str, str]],
        on_message: Callable[[Worker, dict[str, Any]], None],
        on_assigned: Callable[[str, Worker], None],
        retire_after: Callable[[dict[str, Any]], bool] = lambda message: False,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> None:
        self._cancelled = cancelled
        self._launcher = launcher
        self._capacity = max(1, min(samples_per_worker, MAX_SAMPLES_PER_WORKER))
        self._max_workers = max_workers
        self._max_samples = max_samples
        self._start_timeout_s = start_timeout_s
        self._environment = environment
        self._on_message = on_message
        self._on_assigned = on_assigned
        self._retire_after = retire_after
        self._shared: dict[str, list[Worker]] = {}
        self._starting = 0
        # Workers that are starting, each with the task it loads.
        self._loading: dict[Worker, str] = {}
        self._changed = asyncio.Condition()
        self._workers: set[Worker] = set()
        self._count = 0
        self._closed = False
        self._reaping: set[asyncio.Task[None]] = set()

    @property
    def batched(self) -> bool:
        return self._capacity > 1

    def running(self, worker_id: str) -> set[str]:
        """The episodes whose samples are running in a worker, those that stopped waiting for a result included."""
        return next((set(worker.running) for worker in self._workers if worker.worker_id == worker_id), set())

    async def _start(self, settings: Mapping[str, Any]) -> Worker:
        self._count += 1
        worker_id = f"w{self._count}"
        channel = await self._launcher.start(worker_id, self._environment(worker_id))
        worker = Worker(
            worker_id, channel, capacity=self._capacity, on_message=self._on_message, on_exit=self._worker_exited
        )
        task = settings.get("task") or {}
        loads = f"{task.get('kind')}:{task.get('package') or task.get('file')}:{task.get('name')}"
        self._loading[worker] = loads
        try:
            await worker.start(
                {**settings, "samples_per_worker": self._capacity},
                timeout_s=self._start_timeout_s,
                # Each worker ahead of this one in the turn takes at most its own start limit.
                load_wait_timeout_s=self._start_timeout_s * max(1, self._max_workers),
            )
            if self._closed:
                raise WorkerFailed("The server is shutting down")
        except BaseException as error:
            del self._loading[worker]
            if isinstance(error, WorkerFailed) and isinstance(error.__cause__, TimeoutError) and worker.loading:
                # This worker's load did not end. The workers waiting for their turn at the same task would each
                # spend a start limit of their own on it, one after another: they fail now, for the same reason.
                waiting = [other for other, task in self._loading.items() if task == loads and other.load_waiting]
                for other in waiting:
                    other.start_failure = WorkerFailed(
                        f"Another worker's load of this task did not end ({error}), so this worker did not "
                        "wait for its turn",
                        error.message,
                    )
                # Stopped together: a worker's stop can take seconds.
                await asyncio.shield(
                    asyncio.gather(worker.close(), *(other.close() for other in waiting), return_exceptions=True)
                )
            await asyncio.shield(worker.close())
            raise
        del self._loading[worker]
        # Counted among the pool's workers only once it can take samples; until then it counts as starting.
        self._workers.add(worker)
        return worker

    async def _discard(self, worker: Worker) -> None:
        self._workers.discard(worker)
        for workers in self._shared.values():
            if worker in workers:
                workers.remove(worker)
        await asyncio.shield(worker.close())

    def _worker_exited(self, worker: Worker) -> None:
        """Give up an exited worker's place at once, so no episode waits on a worker that will never answer."""

        async def reap() -> None:
            if worker in self._workers:
                await self._discard(worker)
            async with self._changed:
                self._changed.notify_all()

        task = asyncio.get_running_loop().create_task(reap())
        self._reaping.add(task)
        task.add_done_callback(self._reaping.discard)

    def _usable(self, worker: Worker, sample: str) -> bool:
        # Batched workers run a sample id once per eval call; a worker that runs one sample per call has no such limit.
        return worker.free > 0 and not worker.retiring and not (self.batched and sample in worker.seen)

    async def run(
        self, group: str, settings: Mapping[str, Any], *, episode: str, sample_id: int | str, sample_hash: str
    ) -> dict[str, Any]:
        """Run one sample; raises ``WorkerFailed`` when no result came back."""
        worker = await self._worker(group, settings, eval_call_id(sample_id))
        held = True
        try:
            if self._cancelled():
                raise RunCancelled("The run stopped before this sample was given to a worker")
            self._on_assigned(episode, worker)
            # The episode becomes pending before worker.run first awaits, so its held place can go now.
            worker.reserved -= 1
            held = False
            message = await worker.run(episode, sample_id, sample_hash)
            worker.finished += 1
            if worker.finished >= self._max_samples or self._retire_after(message):
                worker.retiring = True
            return message
        except RunCancelled:
            # The worker was never given the sample; it is as it was.
            raise
        except BaseException:
            # A lost, failed or cancelled sample leaves the worker in a state nothing has checked.
            worker.retiring = True
            raise
        finally:
            if held:
                worker.reserved -= 1
            if (worker.retiring or worker.failure is not None) and worker.idle:
                await self._discard(worker)
            async with self._changed:
                self._changed.notify_all()

    async def _worker(self, group: str, settings: Mapping[str, Any], sample: str) -> Worker:
        """A worker of ``group`` with room for ``sample``, started if the pool has room for one more worker.

        When the pool is full and no worker can take the sample, an idle worker that cannot is stopped to make room:
        one of this group that already ran the sample, else one of another task.
        """
        retired: Worker | None = None
        async with self._changed:
            while True:
                if self._cancelled():
                    raise RunCancelled("The run stopped before this sample was given to a worker")
                workers = self._shared.setdefault(group, [])
                worker = next((item for item in workers if self._usable(item, sample)), None)
                if worker is not None:
                    worker.seen.add(sample)
                    worker.reserved += 1
                    return worker
                if len(self._workers) + self._starting < self._max_workers:
                    self._starting += 1
                    break
                retired = next((item for item in self._workers if item.idle and not self._usable(item, sample)), None)
                if retired is None:
                    retired = next((item for item in self._workers if item.idle and item not in workers), None)
                if retired is not None:
                    for others in self._shared.values():
                        if retired in others:
                            others.remove(retired)
                    self._workers.discard(retired)
                    self._starting += 1
                    break
                await self._changed.wait()
        try:
            if retired is not None:
                await asyncio.shield(retired.close())
            worker = await self._start(settings)
            # Listed under its group, with this episode's place held, before anything else can look at it.
            worker.seen.add(sample)
            worker.reserved += 1
            self._shared.setdefault(group, []).append(worker)
        finally:
            async with self._changed:
                self._starting -= 1
                self._changed.notify_all()
        return worker

    async def wake(self) -> None:
        """Let every episode that waits for a worker look again, after the run was cancelled."""
        async with self._changed:
            self._changed.notify_all()

    async def close(self) -> None:
        """Stop every worker; the server calls this when it shuts down."""
        self._closed = True
        workers = list(self._workers)
        self._workers.clear()
        self._shared.clear()
        await asyncio.gather(*(worker.close() for worker in workers), return_exceptions=True)
