# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Worker-side stand-ins for TaskSandbox and SandboxSync that call the broker.

The worker holds no OpenSandbox credentials: every call goes over the Unix socket
``NOOA_OSB_SOCKET`` to the node's broker (``broker.py``), which owns the sandbox and enforces
the guardrails. It also has ``kill_commands`` (remote kill of the agent's commands) and the sandbox size
(CPU, memory) comes from the broker's ``open`` reply.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import os
import secrets
from typing import Any

import httpx
from sandbox_lifecycle import ExecResult, SandboxFatal, SandboxLost, SandboxSettings


CLAIM = ".osb_claim"


class FileMissing(Exception):
    status_code = 404  # matches sandbox_lifecycle.file_missing()

    def __str__(self) -> str:
        return "FILE_NOT_FOUND " + super().__str__()


class BrokerSandbox:
    """The subset of TaskSandbox used by SandboxShellTools and SandboxBashSession."""

    def __init__(self, socket_path: str, task_root: str, data_dir: str) -> None:
        self.settings = SandboxSettings.from_env({})
        self.generation = 0
        self.fatal_error: str | None = None
        self.killed = False
        self.sandbox_id: str | None = None
        self._socket = socket_path
        self._task: dict[str, Any] = {"task_root": task_root, "data_dir": data_dir}
        self._client: httpx.AsyncClient | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _http(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._client is None or self._loop is not loop:
            self._client = httpx.AsyncClient(
                transport=httpx.AsyncHTTPTransport(uds=self._socket),
                base_url="http://osb-broker",
                timeout=None,
            )
            self._loop = loop
        return self._client

    async def call(self, op: str, **body: Any) -> dict:
        if self.fatal_error:
            raise SandboxFatal(self.fatal_error)
        response = await self._http().post(f"/{op}", json={**self._task, **body})
        data = response.json()
        error = data.get("error")
        if error == "lost":
            self.generation = data.get("generation", self.generation)
            raise SandboxLost(data["message"])
        if error == "fatal":
            self.fatal_error = data["message"]
            raise SandboxFatal(self.fatal_error)
        if error == "missing":
            raise FileMissing(body.get("path", ""))
        if error:
            raise RuntimeError(data.get("message", error))
        self.generation = data.get("generation", self.generation)
        return data

    async def ensure(self) -> None:
        if self.killed:
            raise SandboxFatal("sandbox was already released for this task")
        if self.sandbox_id is None:
            # Prove this task owns its root: only it can write there. The broker burns the
            # claim and returns the token that every later call carries.
            claim = secrets.token_hex(16)
            path = os.path.join(self._task["task_root"], CLAIM)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "w") as handle:
                handle.write(claim)
            opened = await self.call("open", claim=claim)
            self._task["token"] = opened["token"]
            self.sandbox_id = opened["sandbox_id"]
            self.settings = dataclasses.replace(
                self.settings, cpu=int(opened["cpu"]), memory_gib=int(opened["memory_gib"])
            )

    async def exec(self, script: str, timeout: float) -> ExecResult:
        await self.ensure()
        data = await self.call("exec", script=script, timeout=timeout)
        return ExecResult(data["stdout"], data["stderr"], data["exit_code"], data["timed_out"])

    async def read_bytes(self, path: str) -> bytes:
        await self.ensure()
        return base64.b64decode((await self.call("read", path=path))["data"])

    async def write_bytes(self, path: str, data: Any) -> None:
        await self.ensure()
        payload = data if isinstance(data, (bytes, bytearray)) else data.read()
        await self.call("write", path=path, data=base64.b64encode(payload).decode())

    async def kill_commands(self) -> None:
        """Kill every agent process in the sandbox (a cancelled command keeps running there)."""
        if self.sandbox_id is not None and not self.killed:
            await self.call("kill")

    async def kill(self) -> None:
        if not self.killed and self.sandbox_id is not None:
            self.killed = True
            await self.call("close")
        self.killed = True


class BrokerSync:
    """The subset of SandboxSync used by SandboxShellTools (push/pull/lock)."""

    def __init__(self, sandbox: BrokerSandbox) -> None:
        self.sandbox = sandbox
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    def lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock, self._lock_loop = asyncio.Lock(), loop
        return self._lock

    async def push(self) -> str:
        async with self.lock():
            return (await self.sandbox.call("sync", direction="push"))["stats"]

    async def pull(self) -> str:
        async with self.lock():
            return (await self.sandbox.call("sync", direction="pull"))["stats"]
