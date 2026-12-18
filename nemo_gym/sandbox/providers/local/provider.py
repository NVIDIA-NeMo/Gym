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
import logging
import os
import shutil
import signal
import tempfile
import threading
import uuid
import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

from nemo_gym.core.run_session_secrets import without_run_session_secrets
from nemo_gym.sandbox.providers.base import (
    SandboxCapabilities,
    SandboxExecResult,
    SandboxHandle,
    SandboxSpec,
    SandboxStatus,
)
from nemo_gym.telemetry.concurrency import MeteredSemaphore


LOGGER = logging.getLogger(__name__)

# Sandbox-runtime failure, not the command's exit code.
SANDBOX_RUNTIME_RETURN_CODE = 125
# Bounded so a child that escaped the process group cannot wedge the caller.
REAP_TIMEOUT_S = 5.0


class LocalProvider:
    """Runs commands on the host. No isolation: use a container provider for untrusted code."""

    capabilities: ClassVar[SandboxCapabilities] = SandboxCapabilities(reconnect="never")

    name = "local"
    # One exec limit per concurrency value, shared by the live providers that use it; a limit no provider holds any
    # more is dropped, so its slots stop being reported.
    _semaphores: "weakref.WeakValueDictionary[int, MeteredSemaphore]" = weakref.WeakValueDictionary()
    _semaphores_lock = threading.Lock()

    def __init__(
        self,
        workspace_root: str | None = None,
        shell: str = "/bin/bash",
        default_timeout_s: float = 180.0,
        concurrency: int = 8,
    ) -> None:
        self._workspace_root = Path(workspace_root).expanduser() if workspace_root else None
        self._shell = shell
        self._default_timeout_s = default_timeout_s
        with LocalProvider._semaphores_lock:
            semaphore = LocalProvider._semaphores.get(concurrency)
            if semaphore is None:
                semaphore = MeteredSemaphore(concurrency, component="sandbox_provider", limit_name="local_exec")
                LocalProvider._semaphores[concurrency] = semaphore
        self._semaphore = semaphore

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
        if spec.workdir:
            workspace, owned = Path(spec.workdir).expanduser(), False
        else:
            root = self._workspace_root or Path(tempfile.gettempdir())
            workspace, owned = root / sandbox_id, True
        workspace.mkdir(parents=True, exist_ok=True)
        return SandboxHandle(
            sandbox_id=sandbox_id,
            provider_name=self.name,
            raw={"workspace": workspace, "env": dict(spec.env), "owned": owned},
        )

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
        inst = handle.raw
        exec_cwd = Path(cwd) if cwd else inst["workspace"]
        # A relative cwd stays inside a workspace this provider allocated. A caller's workdir is a host
        # path, and the sandbox facade passes it as the default cwd, so it is not joined again.
        if cwd and inst["owned"] and not exec_cwd.is_absolute():
            exec_cwd = inst["workspace"] / exec_cwd
        timeout = timeout_s if timeout_s is not None else self._default_timeout_s
        process_argv = [self._shell, "-c", command] if isinstance(command, str) else list(command)
        async with self._semaphore:
            try:
                process = await asyncio.create_subprocess_exec(
                    *process_argv,
                    cwd=str(exec_cwd),
                    # The command may run code a model wrote: the secrets a server signs sessions with stay out.
                    env={**without_run_session_secrets(os.environ), **inst["env"], **(env or {})},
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
        target = Path(target_path)
        if not target.is_absolute():
            target = handle.raw["workspace"] / target
        target.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.copy2, source_path, target)

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        source = Path(source_path)
        if not source.is_absolute():
            source = handle.raw["workspace"] / source
        target_path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.copy2, source, target_path)

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        return SandboxStatus.RUNNING if handle.raw["workspace"].is_dir() else SandboxStatus.STOPPED

    async def close(self, handle: SandboxHandle) -> None:
        inst = handle.raw
        if inst["owned"]:
            await asyncio.to_thread(shutil.rmtree, inst["workspace"], ignore_errors=True)

    async def aclose(self) -> None:
        return None
