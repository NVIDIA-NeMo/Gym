# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import asyncio
import contextlib
import json
import logging
import os
import re
import shutil
import signal
import socket
import stat
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from nemo_gym.sandbox.providers.base import (
    SandboxCapabilities,
    SandboxExecResult,
    SandboxHandle,
    SandboxSpec,
    SandboxStatus,
)


LOGGER = logging.getLogger(__name__)

# Sandbox-runtime failure, not the command's exit code.
SANDBOX_RUNTIME_RETURN_CODE = 125
# Bounded so a child that escaped the process group cannot wedge the caller.
REAP_TIMEOUT_S = 5.0


class LocalProvider:
    """Runs commands on the host. No isolation: use a container provider for untrusted code."""

    capabilities: ClassVar[SandboxCapabilities] = SandboxCapabilities(reconnect="same_host")

    name = "local"
    _semaphores: dict[int, asyncio.Semaphore] = {}

    def __init__(
        self,
        workspace_root: str | None = None,
        shell: str = "/bin/bash",
        default_timeout_s: float = 180.0,
        concurrency: int = 8,
    ) -> None:
        self._workspace_root = (
            Path(workspace_root).expanduser().resolve() if workspace_root else Path(tempfile.gettempdir())
        )
        self._shell = shell
        self._default_timeout_s = default_timeout_s
        self._semaphore = LocalProvider._semaphores.setdefault(concurrency, asyncio.Semaphore(concurrency))

    def workspace_path(self, sandbox_id: str, *, workdir: str | None) -> Path:
        """The absolute workspace shared with processes that borrow this local sandbox."""
        return Path(workdir).expanduser().resolve() if workdir else self._workspace_root / sandbox_id

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        """A caller-supplied workdir is theirs to keep. One we allocate is ours to delete."""
        ignored = [
            name
            for name, value in (
                ("image", spec.image),
                ("ttl_s", spec.ttl_s),
                ("ready_timeout_s", spec.ready_timeout_s),
                ("ports", tuple(spec.ports)),
            )
            if value
        ]
        if ignored:
            LOGGER.warning(
                f"Local sandbox provider ignores {', '.join(ignored)} and all resource limits. "
                f"Commands run unconfined on the host."
            )
        sandbox_id = f"local-{uuid.uuid4().hex[:12]}"
        workspace = self.workspace_path(sandbox_id, workdir=spec.workdir)
        owned = not spec.workdir
        workspace.mkdir(parents=True, exist_ok=not owned, mode=0o700 if owned else 0o777)
        return SandboxHandle(
            sandbox_id=sandbox_id,
            provider_name=self.name,
            raw={"workspace": workspace, "env": dict(spec.env), "owned": owned, "grant_lock": asyncio.Lock()},
        )

    @staticmethod
    def _grant_directory() -> Path:
        # A shared node-local location also works when the two processes have different TMPDIRs.
        directory = Path("/tmp") / f"nemo-gym-local-{os.getuid()}"
        directory.mkdir(mode=0o700, exist_ok=True)
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError(f"local sandbox grants require an owner-private directory: {directory}")
        return directory

    async def serialize_handle(self, handle: SandboxHandle, *, scope: str | None = None) -> dict[str, object]:
        """Lend this workspace to another process on the same host and account."""
        if scope not in (None, "operate"):
            raise ValueError("local sandbox access supports only operate scope")
        inst = handle.raw
        if inst.get("borrowed"):
            await self._live_instance(handle)
            return dict(inst["descriptor"])
        async with inst["grant_lock"]:
            if inst.get("closed"):
                raise RuntimeError("local sandbox is closed")
            if "descriptor" not in inst:
                grant = self._grant_directory() / uuid.uuid4().hex
                payload = json.dumps(
                    {
                        "sandbox_id": handle.sandbox_id,
                        "workspace": str(inst["workspace"].resolve()),
                        "owner_cwd": str(Path.cwd()),
                        "env": inst["env"],
                        "owned": inst["owned"],
                    }
                ).encode()

                # The private Unix socket disappears on close. If the owner crashes the kernel
                # refuses new connections, including those from previously attached borrowers.
                async def attach(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                    try:
                        writer.write(payload)
                        await writer.drain()
                    except ConnectionError:
                        pass
                    finally:
                        writer.close()

                inst["listener"] = await asyncio.start_unix_server(attach, path=grant)
                inst["descriptor"] = {
                    "sandbox_id": handle.sandbox_id,
                    "grant": grant.name,
                    "hostname": socket.gethostname(),
                }
            return dict(inst["descriptor"])

    async def connect(self, descriptor: Mapping[str, object]) -> SandboxHandle:
        """Open an existing workspace using its opaque grant. Only its creator can close it."""
        if descriptor.get("hostname") != socket.gethostname():
            raise ValueError("local sandbox access requires the same host as the owner")
        token = descriptor.get("grant")
        if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{32}", token):
            raise ValueError("invalid local sandbox grant")
        grant = self._grant_directory() / token
        try:
            reader, writer = await asyncio.open_unix_connection(grant)
        except (FileNotFoundError, ConnectionRefusedError) as error:
            raise ValueError("local sandbox grant has expired or belongs to another account") from error
        try:
            state = json.loads(await reader.read())
        finally:
            writer.close()
            await writer.wait_closed()
        if state["sandbox_id"] != descriptor.get("sandbox_id"):
            raise ValueError("local sandbox grant does not match the requested sandbox")
        return SandboxHandle(
            sandbox_id=state["sandbox_id"],
            provider_name=self.name,
            raw={**state, "workspace": Path(state["workspace"]), "descriptor": dict(descriptor), "borrowed": True},
        )

    async def _live_instance(self, handle: SandboxHandle) -> dict[str, Any]:
        inst = handle.raw
        if inst.get("closed"):
            raise RuntimeError("local sandbox is closed")
        if inst.get("borrowed"):
            # Check the owner also for caller-supplied host directories, which survive its exit.
            return (await self.connect(inst["descriptor"])).raw
        return inst

    def exec_takes_argv(self) -> bool:
        """An argument list starts as the subprocess's argv (``SupportsSandboxExecArgv``)."""
        return True

    async def exec(
        self,
        handle: SandboxHandle,
        command: str | Sequence[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult:
        """Run shell text under the configured shell, an argument list without one.

        Kill the process group on timeout or cancellation. An argument list whose program cannot be started is a
        command failure with a shell's exit status: 127 when the program is not found, 126 when it cannot be
        executed. A working directory or shell that cannot be used raises its ``OSError``.
        """
        if user is not None:
            raise ValueError("The local sandbox provider cannot run commands as another user")
        inst = await self._live_instance(handle)
        exec_cwd = Path(cwd) if cwd else inst["workspace"]
        # A relative cwd stays inside a workspace this provider allocated. A caller's workdir is a host
        # path, and the sandbox facade passes it as the default cwd, so it is not joined again.
        if cwd and not exec_cwd.is_absolute():
            if inst["owned"]:
                exec_cwd = inst["workspace"] / exec_cwd
            elif inst.get("borrowed"):
                exec_cwd = Path(inst["owner_cwd"]) / exec_cwd
        timeout = timeout_s if timeout_s is not None else self._default_timeout_s
        process_argv = [self._shell, "-c", command] if isinstance(command, str) else list(command)
        async with self._semaphore:
            try:
                process = await asyncio.create_subprocess_exec(
                    *process_argv,
                    cwd=str(exec_cwd),
                    env={**os.environ, **inst["env"], **(env or {})},
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
            except OSError as error:
                # Only an argument list's own program that cannot be started is a command failure. The error names
                # the file it is about, so a missing working directory still raises, as does shell text whose shell
                # is missing and a process that could not be created at all.
                if isinstance(command, str) or error.filename != process_argv[0]:
                    raise
                not_found = isinstance(error, (FileNotFoundError, NotADirectoryError))
                return SandboxExecResult(
                    stdout=None, stderr=str(error), return_code=127 if not_found else 126, error_type=None
                )
            try:
                stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
            except (TimeoutError, asyncio.TimeoutError, asyncio.CancelledError) as exc:
                with contextlib.suppress(ProcessLookupError):
                    # start_new_session makes the PID the group ID, even after the shell exits.
                    os.killpg(process.pid, signal.SIGKILL)
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(process.wait(), timeout=REAP_TIMEOUT_S)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                return SandboxExecResult(
                    stdout=None,
                    stderr=f"local command timed out after {timeout:g}s",
                    return_code=SANDBOX_RUNTIME_RETURN_CODE,
                    error_type="timeout",
                )
        return SandboxExecResult(
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
            return_code=process.returncode,
            error_type=None,
        )

    def uploads_independent_of_execs(self) -> bool:
        # Uploads copy in a worker thread; only commands take the exec semaphore.
        return True

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        inst = await self._live_instance(handle)
        target = Path(target_path)
        if not target.is_absolute():
            target = inst["workspace"] / target
        target.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.copy2, source_path, target)

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        inst = await self._live_instance(handle)
        source = Path(source_path)
        if not source.is_absolute():
            source = inst["workspace"] / source
        target_path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.copy2, source, target_path)

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        try:
            inst = await self._live_instance(handle)
        except (RuntimeError, ValueError):
            return SandboxStatus.STOPPED
        return SandboxStatus.RUNNING if inst["workspace"].is_dir() else SandboxStatus.STOPPED

    async def close(self, handle: SandboxHandle) -> None:
        inst = handle.raw
        if inst.get("borrowed"):
            raise PermissionError("only the creator can close a local sandbox")
        async with inst["grant_lock"]:
            inst["closed"] = True
            if listener := inst.pop("listener", None):
                listener.close()
                await listener.wait_closed()
        if inst["owned"]:
            await asyncio.to_thread(shutil.rmtree, inst["workspace"], ignore_errors=True)

    async def aclose(self) -> None:
        return None
