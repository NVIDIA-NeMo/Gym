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
"""Run a real tool host with local process and file operations at the sandbox provider boundary."""

import asyncio
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from nemo_gym.environment import tool_sidecar
from nemo_gym.environment.tool_sidecar import ToolSidecarResources
from nemo_gym.sandbox.access import SandboxAccess
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.providers.base import SandboxExecResult, SandboxHandle, SandboxStatus


class _LocalSidecarProvider:
    """A provider whose one sidecar is a local directory: its commands run as local processes."""

    name = "local_sidecar"

    async def sidecar_exec(
        self, handle: SandboxHandle, sidecar: str, argv: list[str], *, timeout_s: float, on_stdout: Any = None
    ) -> SandboxExecResult:
        process = await asyncio.create_subprocess_exec(
            *argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout_s)
        return SandboxExecResult(
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
            return_code=process.returncode,
        )

    async def upload_sidecar_file(
        self, handle: SandboxHandle, sidecar: str, source_path: Path, target_path: str
    ) -> None:
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, target_path)

    async def download_sidecar_file(
        self, handle: SandboxHandle, sidecar: str, source_path: str, target_path: Path
    ) -> None:
        shutil.copyfile(source_path, target_path)

    def sidecar_host(self, handle: SandboxHandle, sidecar: str) -> str:
        return sidecar

    async def connect(self, descriptor: dict[str, Any]) -> SandboxHandle:
        return SandboxHandle(sandbox_id=descriptor["sandbox_id"], provider_name=self.name, raw=None)

    async def serialize_handle(self, handle: SandboxHandle, *, scope: str | None = None) -> dict[str, Any]:
        return {"sandbox_id": handle.sandbox_id}

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        return SandboxStatus.RUNNING

    async def close(self, handle: SandboxHandle) -> None:
        raise AssertionError("a borrower never stops the group")

    async def aclose(self) -> None:
        return None


def sidecar_access() -> SandboxAccess:
    return SandboxAccess.model_validate(
        {
            "connection": {
                "kind": "direct",
                "provider_config_ref": "attempt_sandboxes",
                "descriptor": {"sandbox_id": "group-1", "sidecars": [{"name": "tools", "image": "python:3.13-slim"}]},
            },
            "workdir": "/workspace",
        }
    )


@pytest.fixture
def local_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SandboxAccess]:
    """The sidecar at ``tmp_path/sidecar``, borrowed through the local provider, with this interpreter as its runtime.

    Every tool host started there is killed afterwards.
    """
    if not sys.platform.startswith("linux") or shutil.which("setsid") is None:
        pytest.skip("the production tool process uses Linux process handles and setsid")
    root = tmp_path / "sidecar"
    monkeypatch.setattr(tool_sidecar, "_ROOT", str(root))
    monkeypatch.setattr(tool_sidecar, "_HOST", f"{root}/tool_host/nemo_gym/environment/tool_sidecar_host.py")

    class _InstalledRuntime:
        python = sys.executable

        async def is_installed(self, sandbox: Any) -> bool:
            return True

    monkeypatch.setattr(ToolSidecarResources, "tool_host_runtime", lambda self: _InstalledRuntime())
    provider = _LocalSidecarProvider()

    async def borrow(access: SandboxAccess) -> AsyncSandbox:
        descriptor = dict(access.connection.descriptor)
        return await AsyncSandbox.connect(descriptor, provider=provider, owns_provider=False)

    monkeypatch.setattr(tool_sidecar, "borrow", borrow)
    yield sidecar_access()
    pid_file = root / "host.pid"
    if pid_file.exists():
        try:
            os.killpg(int(pid_file.read_text()), signal.SIGKILL)
        except ProcessLookupError:
            pass
