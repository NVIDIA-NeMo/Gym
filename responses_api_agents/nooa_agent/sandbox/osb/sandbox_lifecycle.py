#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenSandbox lifecycle for one NOOA task: create, keep alive, exec, recreate, kill.

TLS verification is always on (``NOOA_SANDBOX_CA_FILE`` pins the server's self-signed
certificate), the image comes only from ``NOOA_SANDBOX_IMAGE``, 16 concurrent creates by default,
no CLI. Only the broker (``broker.py``) imports the OpenSandbox SDK; the worker uses the types.
"""

from __future__ import annotations

import asyncio
import fcntl
import getpass
import logging
import math
import os
import random
import re
import ssl
import sys
import time
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Awaitable, Callable


logger = logging.getLogger("nooa_bench.sandbox")

SDK_PATH = os.environ.get("NOOA_SANDBOX_SDK_PATH")
if SDK_PATH and SDK_PATH not in sys.path:
    # Appended, not prepended: the NOOA venv's own pydantic/httpx must win.
    sys.path.append(SDK_PATH)

LABEL_VALUE = re.compile(r"[^A-Za-z0-9_.-]+")
GONE_MARKERS = ("SANDBOX_NOT_FOUND", "SANDBOX::ENDED", "SANDBOX::NOT_FOUND")


def label_value(value: str) -> str:
    """Return a Kubernetes-label-safe value (<= 63 chars, alnum at both ends)."""
    cleaned = LABEL_VALUE.sub("-", value)[:63].strip("-_.")
    return cleaned or "none"


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


# Phase 1 launch (2026-10-29): hundreds of tasks created sandboxes in the same minute and
# the server dropped connections; 3 quick attempts then failed ~50 tasks for good.
CREATE_ATTEMPTS = _env_int("NOOA_SANDBOX_CREATE_ATTEMPTS", 8)
MAX_CONCURRENT_CREATES = _env_int("NOOA_SANDBOX_MAX_CONCURRENT_CREATES", 16)
CREATE_SLOT_DIR = Path(
    os.environ.get(
        "NOOA_SANDBOX_CREATE_SLOT_DIR",
        f"/dev/shm/nooa-sandbox-create-{os.environ.get('NOOA_JOB_LABEL', 'local')}",
    )
)


class CreateSlot:
    """Cross-process slot (file lock) held while one task creates its sandbox."""

    def __init__(self) -> None:
        self.handle = None

    async def __aenter__(self) -> "CreateSlot":
        if MAX_CONCURRENT_CREATES <= 0:
            return self
        CREATE_SLOT_DIR.mkdir(parents=True, exist_ok=True)
        order = list(range(MAX_CONCURRENT_CREATES))
        while True:
            random.shuffle(order)
            for index in order:
                handle = open(CREATE_SLOT_DIR / f"slot-{index}", "a+")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    continue
                self.handle = handle
                return self
            await asyncio.sleep(random.uniform(0.5, 2.0))

    async def __aexit__(self, *exc: Any) -> None:
        if self.handle is not None:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()
            self.handle = None


@dataclass(frozen=True)
class SandboxSettings:
    image: str = ""  # NOOA_SANDBOX_IMAGE (required to create)
    cpu: int = 4
    memory_gib: int = 16
    ttl_secs: int = 3600
    renew_secs: int = 600
    ready_timeout_secs: int = 600
    request_timeout_secs: int = 21600
    max_recreates: int = 3
    memory_guard_fraction: float = 0.85
    labels: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, labels: dict[str, str]) -> "SandboxSettings":
        return cls(
            image=os.environ.get("NOOA_SANDBOX_IMAGE", cls.image),
            cpu=_env_int("NOOA_SANDBOX_CPU", cls.cpu),
            memory_gib=_env_int("NOOA_SANDBOX_MEMORY_GIB", cls.memory_gib),
            ttl_secs=_env_int("NOOA_SANDBOX_TTL_SECS", cls.ttl_secs),
            renew_secs=_env_int("NOOA_SANDBOX_RENEW_SECS", cls.renew_secs),
            ready_timeout_secs=_env_int("NOOA_SANDBOX_READY_TIMEOUT_SECS", cls.ready_timeout_secs),
            request_timeout_secs=_env_int("NOOA_SANDBOX_REQUEST_TIMEOUT_SECS", cls.request_timeout_secs),
            max_recreates=_env_int("NOOA_SANDBOX_MAX_RECREATES", cls.max_recreates),
            memory_guard_fraction=float(
                os.environ.get("NOOA_SANDBOX_MEMORY_GUARD_FRACTION", cls.memory_guard_fraction)
            ),
            labels={key: label_value(value) for key, value in labels.items()},
        )

    @property
    def memory_guard_kib(self) -> int:
        """``ulimit -v`` value: an OOM becomes a MemoryError instead of killing the sandbox."""
        return int(self.memory_gib * 1024 * 1024 * self.memory_guard_fraction)


def task_labels(task_slug: str, run_group: str) -> dict[str, str]:
    return {
        "purpose": os.environ.get("NOOA_SANDBOX_PURPOSE", "nooa-sandbox"),
        "run": run_group,
        "task": task_slug,
        "user": os.environ.get("USER") or getpass.getuser(),
        "job": os.environ.get("NOOA_JOB_LABEL", "local"),
    }


def connection_config(request_timeout_secs: int) -> Any:
    """Server-proxy HTTPS connection; credentials only from the environment."""
    import httpx
    from opensandbox.config import ConnectionConfig

    key = os.environ.get("OPENSANDBOX_API_KEY")
    domain = os.environ.get("OPENSANDBOX_DOMAIN")
    if not key or not domain:
        raise RuntimeError("OPENSANDBOX_API_KEY and OPENSANDBOX_DOMAIN must be set")
    return ConnectionConfig(
        api_key=key,
        domain=domain.rstrip("/"),
        protocol="https",
        use_server_proxy=True,
        headers={"OPEN-SANDBOX-API-KEY": key},
        transport=httpx.AsyncHTTPTransport(verify=tls_context()),
        request_timeout=timedelta(seconds=request_timeout_secs),
    )


def tls_context() -> ssl.SSLContext:
    """Verified TLS with hostname check. The server's certificate is self-signed, so
    ``NOOA_SANDBOX_CA_FILE`` (its PEM) is the only trust anchor; unset: system CAs."""
    return ssl.create_default_context(cafile=os.environ.get("NOOA_SANDBOX_CA_FILE") or None)


def sandbox_gone(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    text = str(exc)
    return status == 410 or any(marker in text for marker in GONE_MARKERS)


def file_missing(exc: BaseException) -> bool:
    return getattr(exc, "status_code", None) == 404 and "FILE_NOT_FOUND" in str(exc)


def join_lines(messages: list[Any]) -> str:
    """SDK output items are lines without newline; a blank line arrives as ``"\\n"``."""
    return "\n".join("" if item.text == "\n" else item.text for item in messages)


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool = False


class SandboxLost(RuntimeError):
    """The sandbox ended; a fresh one was created and rehydrated from shared storage."""


class SandboxFatal(RuntimeError):
    """The sandbox cannot be (re)created; the task must stop."""


class TaskSandbox:
    """One OpenSandbox sandbox per task, recreated (bounded) if it ends."""

    def __init__(
        self,
        settings: SandboxSettings,
        on_create: Callable[["TaskSandbox"], Awaitable[None]] | None = None,
    ) -> None:
        self.settings = settings
        self.on_create = on_create
        self.generation = 0
        self.recreates = 0
        self.fatal_error: str | None = None
        self.killed = False
        self._sandbox: Any = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._keepalive: asyncio.Task | None = None
        self._create_lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._hydrating = False

    @property
    def sandbox_id(self) -> str | None:
        return None if self._sandbox is None else str(self._sandbox.id)

    def _lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._create_lock is None or self._lock_loop is not loop:
            self._create_lock = asyncio.Lock()
            self._lock_loop = loop
        return self._create_lock

    async def ensure(self) -> Any:
        """Return a live handle, creating the sandbox on first use."""
        if self.fatal_error:
            raise SandboxFatal(self.fatal_error)
        if self.killed:
            raise SandboxFatal("sandbox was already released for this task")
        if self._sandbox is not None and self._loop is asyncio.get_running_loop():
            return self._sandbox
        async with self._lock():
            self._raise_if_killed()  # a kill() that ran while this call waited for the lock
            if self._sandbox is None:
                await self._create()
            elif self._loop is not asyncio.get_running_loop():
                await self._reconnect()
        return self._sandbox

    def _raise_if_killed(self) -> None:
        if self.killed:
            raise SandboxFatal("sandbox was already released for this task")

    async def _create(self) -> None:
        from opensandbox import Sandbox

        settings = self.settings
        if not settings.image:
            self.fatal_error = "NOOA_SANDBOX_IMAGE is not set"
            raise SandboxFatal(self.fatal_error)
        last_error: BaseException | None = None
        for attempt in range(CREATE_ATTEMPTS):
            self._raise_if_killed()
            try:
                started = time.monotonic()
                async with CreateSlot():
                    self._raise_if_killed()
                    self._sandbox = await Sandbox.create(
                        settings.image,
                        entrypoint=["tail", "-f", "/dev/null"],
                        resource={
                            "cpu": str(settings.cpu),
                            "memory": f"{settings.memory_gib * 1024}Mi",
                        },
                        timeout=timedelta(seconds=settings.ttl_secs),
                        ready_timeout=timedelta(seconds=settings.ready_timeout_secs),
                        metadata=dict(settings.labels),
                        connection_config=connection_config(settings.request_timeout_secs),
                    )
                logger.info(
                    "Created sandbox %s (generation %d) in %.1fs",
                    self._sandbox.id,
                    self.generation + 1,
                    time.monotonic() - started,
                )
                break
            except Exception as exc:  # retry transient create failures
                last_error = exc
                logger.warning("Sandbox create attempt %d failed: %s", attempt + 1, exc)
                await asyncio.sleep(min(120, 5 * 2**attempt) * random.uniform(0.5, 1.0))
        else:
            self.fatal_error = f"sandbox create failed: {last_error}"
            raise SandboxFatal(self.fatal_error) from last_error
        if self.killed:
            # Released while the provider was creating it: dispose of the late handle now.
            await self._kill_current()
            self._raise_if_killed()
        self.generation += 1
        self._loop = asyncio.get_running_loop()
        self._keepalive = asyncio.create_task(self._renew_forever())
        if self.on_create is not None:
            self._hydrating = True
            try:
                await self.on_create(self)
            except Exception as exc:
                self.fatal_error = f"sandbox hydration failed: {exc}"
                await self._kill_current()
                raise SandboxFatal(self.fatal_error) from exc
            finally:
                self._hydrating = False
            if self.killed:  # released during hydration
                await self._kill_current()
                self._raise_if_killed()

    async def _reconnect(self) -> None:
        """The SDK transport is loop-bound; reattach on a new event loop."""
        from opensandbox import Sandbox

        sandbox_id = str(self._sandbox.id)
        self._sandbox = await Sandbox.connect(
            sandbox_id, connection_config=connection_config(self.settings.request_timeout_secs)
        )
        self._loop = asyncio.get_running_loop()
        self._keepalive = asyncio.create_task(self._renew_forever())

    async def _renew_forever(self) -> None:
        sandbox = self._sandbox
        while True:
            await asyncio.sleep(self.settings.renew_secs)
            try:
                await sandbox.renew(timedelta(seconds=self.settings.ttl_secs))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Sandbox %s renew failed: %s", sandbox.id, exc)
                if sandbox_gone(exc):
                    return

    async def recover(self, reason: str) -> None:
        """Replace an ended sandbox (bounded) or mark the task fatal."""
        async with self._lock():
            if self.recreates >= self.settings.max_recreates:
                self.fatal_error = f"sandbox lost {self.recreates + 1} times; last: {reason}"
                await self._kill_current()
                raise SandboxFatal(self.fatal_error)
            self.recreates += 1
            logger.warning("Recreating sandbox after: %s", reason)
            await self._kill_current()
            await self._create()

    async def _kill_current(self) -> None:
        if self._keepalive is not None:
            self._keepalive.cancel()
            self._keepalive = None
        sandbox, self._sandbox = self._sandbox, None
        if sandbox is None:
            return
        try:
            await sandbox.kill()
        except Exception as exc:
            if not sandbox_gone(exc):
                logger.warning("Sandbox %s kill failed: %s", sandbox.id, exc)
        try:
            await sandbox.close()
        except Exception:
            pass

    async def kill(self) -> None:
        """Release the sandbox. A create, recovery or hydration in progress is joined (it stops at
        its next step: a hydration command fails, a late provider handle is killed), so no
        sandbox or renewal task outlives this call."""
        self.killed = True
        await self._kill_current()
        async with self._lock():
            await self._kill_current()

    async def _call(self, operation: Callable[[Any], Awaitable[Any]]) -> Any:
        """Run one SDK call; translate a vanished sandbox into recreate + SandboxLost."""
        sandbox = await self.ensure()
        try:
            return await operation(sandbox)
        except Exception as exc:
            if self._hydrating:
                raise
            if sandbox_gone(exc) or (not file_missing(exc) and not await self._healthy(sandbox)):
                await self.recover(str(exc))
                raise SandboxLost(str(exc)) from exc
            raise

    async def _healthy(self, sandbox: Any) -> bool:
        try:
            return bool(await sandbox.is_healthy())
        except Exception:
            return False

    async def exec(self, script: str, timeout: float) -> ExecResult:
        """Run a stateless ``bash -c`` script; map server timeout to rc 124."""
        from opensandbox.models.execd import RunCommandOpts

        timeout = max(1.0, float(timeout))
        opts = RunCommandOpts(timeout=timedelta(seconds=math.ceil(timeout)))
        started = time.monotonic()

        async def run(sandbox: Any) -> Any:
            return await asyncio.wait_for(sandbox.commands.run(script, opts=opts), timeout=timeout + 120.0)

        try:
            execution = await self._call(run)
        except TimeoutError:
            return ExecResult("", "[sandbox] request deadline exceeded", 124, True)
        stdout = join_lines(execution.logs.stdout)
        stderr = join_lines(execution.logs.stderr)
        code = execution.exit_code
        if code is not None and code >= 0:
            return ExecResult(stdout, stderr, code)
        if code == -1 and time.monotonic() - started >= timeout - 1.0:
            return ExecResult(stdout, stderr, 124, True)
        # Killed early or ended without an exit code (e.g. OOM): is the sandbox alive?
        sandbox = await self.ensure()
        if not self._hydrating and not await self._healthy(sandbox):
            await self.recover(f"command ended abnormally (exit_code={code})")
            raise SandboxLost("sandbox stopped responding during a command")
        note = "[sandbox] command was killed" if code == -1 else "[sandbox] command ended abnormally"
        return ExecResult(stdout, (stderr + "\n" + note).strip(), 137 if code == -1 else -1)

    async def write_bytes(self, path: str, data: Any) -> None:
        # The SDK interprets mode as octal digits written in decimal (644 -> rw-r--r--).
        await self._call(lambda sandbox: sandbox.files.write_file(path, data, mode=644))

    async def read_bytes(self, path: str) -> bytes:
        return await self._call(lambda sandbox: sandbox.files.read_bytes(path))

    async def download(self, path: str, destination: str) -> int:
        async def stream(sandbox: Any) -> int:
            total = 0
            with open(destination, "wb") as handle:
                async for chunk in await sandbox.files.read_bytes_stream(path, chunk_size=4 * 1024 * 1024):
                    handle.write(chunk)
                    total += len(chunk)
            return total

        return await self._call(stream)


async def kill_labelled(
    labels: dict[str, str], request_timeout_secs: int = 120, keep_job: str | None = None
) -> list[str]:
    """Kill every non-terminated sandbox carrying all of ``labels``, except job ``keep_job``."""
    from opensandbox import SandboxManager
    from opensandbox.models.sandboxes import SandboxFilter

    manager = await SandboxManager.create(connection_config(request_timeout_secs))
    killed: list[str] = []
    try:
        page = 1
        while True:
            result = await manager.list_sandbox_infos(SandboxFilter(metadata=labels, page=page, page_size=100))
            for info in result.sandbox_infos:
                if info.status.state.lower() in {"terminated", "deleted", "failed"}:
                    continue
                if keep_job is not None and (info.metadata or {}).get("job") == keep_job:
                    continue
                try:
                    await manager.kill_sandbox(info.id)
                    killed.append(info.id)
                except Exception as exc:
                    if not sandbox_gone(exc):
                        logger.warning("Could not kill sandbox %s: %s", info.id, exc)
            if not result.pagination.has_next_page:
                break
            page += 1
    finally:
        await manager.close()
    return killed


async def kill_ids(sandbox_ids: list[str]) -> None:
    from opensandbox import SandboxManager

    manager = await SandboxManager.create(connection_config(120))
    try:
        for sandbox_id in sandbox_ids:
            try:
                await manager.kill_sandbox(sandbox_id)
            except Exception as exc:
                if not sandbox_gone(exc):
                    logger.warning("Could not kill sandbox %s: %s", sandbox_id, exc)
    finally:
        await manager.close()
