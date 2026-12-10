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

"""Floo provider implementation.

Floo runs isolated code-execution sandboxes through its API. The
``floo-sandbox`` Python SDK (PyPI) presents a sandbox in the shape of Modal's
``Sandbox``: ``App.lookup`` plus ``Sandbox.create``, ``Sandbox.exec`` returning
a process whose ``stdout``/``stderr`` are read after ``wait()``, a
``filesystem`` with byte reads and writes, and ``terminate()``. The SDK is
synchronous, with each call also offered in an awaited form that runs it on
its own thread; this provider does the same with ``asyncio.to_thread``.

The SDK reads its key from ``FLOO_API_KEY`` (and its org from
``FLOO_ORG_ID``). This provider follows the Gym convention used by the other
providers and takes the key as ``FLOO_KEY``: an explicit
``connection.api_key``, the ``FLOO_KEY`` environment variable, or an already
set ``FLOO_API_KEY`` is bridged into ``FLOO_API_KEY`` before an SDK call.
"""

import asyncio
import logging
import os
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from nemo_gym.sandbox.providers.base import (
    SandboxCapabilities,
    SandboxCreateError,
    SandboxExecResult,
    SandboxHandle,
    SandboxSpec,
    SandboxStatus,
)
from nemo_gym.sandbox.providers.utils import coerce_config, require_shell_text


LOGGER = logging.getLogger(__name__)

FLOO_SDK_CONSTRAINT = "floo-sandbox>=0.2.0"


class FlooCreateError(SandboxCreateError):
    """Raised when Floo cannot create a sandbox."""


def _require_floo_sdk() -> Any:
    try:
        import floo_sandbox
    except ModuleNotFoundError as exc:
        if exc.name != "floo_sandbox":
            raise
        raise ImportError(
            f"Floo requires the 'floo-sandbox' package. Install it with `pip install '{FLOO_SDK_CONSTRAINT}'`."
        ) from exc
    return floo_sandbox


@dataclass(frozen=True)
class FlooConnectionConfig:
    """Floo API connection settings."""

    # Leave unset to use FLOO_KEY (bridged to the SDK's FLOO_API_KEY) or an
    # already set FLOO_API_KEY.
    api_key: str | None = None
    # Org the sandboxes are created in, for a person's key (the SDK's FLOO_ORG_ID).
    org_id: str | None = None
    # The Floo app (named group of sandboxes) sandboxes are created on.
    app_name: str = "nemo-gym"


@dataclass(frozen=True)
class FlooCreateConfig:
    """Floo sandbox creation settings."""

    # Default sandbox lifetime in seconds. SandboxSpec.ttl_s overrides it per sandbox.
    timeout_s: float = 3600.0

    def __post_init__(self) -> None:
        if self.timeout_s <= 0:
            raise ValueError("create.timeout_s must be > 0")


@dataclass(frozen=True)
class FlooExecConfig:
    """Floo command execution settings."""

    # Used only when an exec call supplies no timeout of its own.
    default_timeout_s: float = 180.0

    def __post_init__(self) -> None:
        if self.default_timeout_s <= 0:
            raise ValueError("exec.default_timeout_s must be > 0")


class FlooProvider:
    """Provider backed by the Floo sandbox SDK (``floo-sandbox`` on PyPI)."""

    # A handle holds the SDK sandbox object, so no other process can borrow it.
    capabilities: ClassVar[SandboxCapabilities] = SandboxCapabilities(reconnect="never")

    name = "floo"

    def __init__(
        self,
        *,
        connection: FlooConnectionConfig | Mapping[str, Any] | None = None,
        create: FlooCreateConfig | Mapping[str, Any] | None = None,
        exec: FlooExecConfig | Mapping[str, Any] | None = None,
    ) -> None:
        self._connection: FlooConnectionConfig = coerce_config(connection, FlooConnectionConfig)
        self._create: FlooCreateConfig = coerce_config(create, FlooCreateConfig)
        self._exec: FlooExecConfig = coerce_config(exec, FlooExecConfig)

    def _prepare_sdk_env(self) -> None:
        """Bridge this provider's key and org into the names the SDK reads."""
        api_key = self._connection.api_key or os.environ.get("FLOO_KEY") or os.environ.get("FLOO_API_KEY")
        if not api_key:
            raise FlooCreateError(
                "No Floo API key: set FLOO_KEY, set FLOO_API_KEY, or pass connection.api_key to the floo provider."
            )
        os.environ["FLOO_API_KEY"] = api_key
        org_id = self._connection.org_id or os.environ.get("FLOO_ORG_ID")
        if org_id:
            os.environ["FLOO_ORG_ID"] = org_id

    def _create_sync(self, spec: SandboxSpec) -> SandboxHandle:
        if spec.ports:
            raise FlooCreateError("The floo sandbox provider does not apply SandboxSpec.ports in this provider.")
        if spec.sidecars:
            raise FlooCreateError("The floo sandbox provider does not support sandbox sidecars.")
        self._prepare_sdk_env()
        floo_sandbox = _require_floo_sdk()
        app = floo_sandbox.App.lookup(self._connection.app_name, create_if_missing=True)
        image = floo_sandbox.Image.from_registry(spec.image) if spec.image else floo_sandbox.Image.debian_slim()
        create_kwargs: dict[str, Any] = {
            "app": app,
            "image": image,
            "env": dict(spec.env),
            "timeout": int(spec.ttl_s if spec.ttl_s is not None else self._create.timeout_s),
        }
        resources = spec.resources
        if resources.cpu is not None:
            create_kwargs["cpu"] = resources.cpu
        if resources.memory_mib is not None:
            create_kwargs["memory"] = resources.memory_mib
        if resources.gpu is not None or resources.gpu_type is not None:
            LOGGER.warning("Floo sandbox provider ignores GPU resource requests; Floo sandboxes have no GPU option.")
        try:
            sandbox = floo_sandbox.Sandbox.create(*(spec.entrypoint or []), **create_kwargs)
        except Exception as exc:
            raise FlooCreateError(f"Floo sandbox creation failed: {exc}") from exc
        try:
            for target_path, data in spec.files.items():
                if isinstance(data, bytes):
                    sandbox.filesystem.write_bytes(data, target_path)
                else:
                    sandbox.filesystem.write_text(data, target_path)
        except Exception as exc:
            sandbox.terminate()
            raise FlooCreateError(f"Floo sandbox file delivery failed: {exc}") from exc
        return SandboxHandle(sandbox_id=str(sandbox.object_id), provider_name=self.name, raw={"sandbox": sandbox})

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        """Create a Floo sandbox and deliver ``spec.files`` before returning it."""
        return await asyncio.to_thread(self._create_sync, spec)

    def _exec_sync(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        cwd: str | None,
        env: dict[str, str] | None,
        timeout_s: int | float | None,
        user: str | int | None,
    ) -> SandboxExecResult:
        if user is not None:
            raise ValueError("The floo sandbox provider cannot run commands as another user")
        self._prepare_sdk_env()
        sandbox = handle.raw["sandbox"]
        timeout = timeout_s if timeout_s is not None else self._exec.default_timeout_s
        workdir = cwd if cwd and cwd.startswith("/") else None
        shell_command = command if workdir or not cwd else f"cd {shlex.quote(cwd)} && {command}"
        try:
            process = sandbox.exec(
                "bash",
                "-lc",
                shell_command,
                timeout=int(timeout) if timeout is not None else None,
                workdir=workdir,
                env=env,
            )
            stdout = process.stdout.read()
            stderr = process.stderr.read()
            return_code = process.wait()
        except Exception as exc:
            if "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower():
                return SandboxExecResult(
                    stdout=None,
                    stderr=f"Floo command timed out after {timeout:g}s: {exc}",
                    return_code=124,
                    error_type="timeout",
                )
            raise
        return SandboxExecResult(stdout=stdout, stderr=stderr, return_code=int(return_code), error_type=None)

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult:
        """Run shell text with ``bash -lc`` in the sandbox, as the E2B and Daytona providers run shell text."""
        return await asyncio.to_thread(
            self._exec_sync,
            handle,
            require_shell_text(command, provider=self.name),
            cwd=cwd,
            env=env,
            timeout_s=timeout_s,
            user=user,
        )

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        data = await asyncio.to_thread(Path(source_path).read_bytes)
        sandbox = handle.raw["sandbox"]
        await asyncio.to_thread(sandbox.filesystem.write_bytes, data, target_path)

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        sandbox = handle.raw["sandbox"]
        data = await asyncio.to_thread(sandbox.filesystem.read_bytes, source_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(target_path.write_bytes, data)

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        sandbox = handle.raw["sandbox"]
        try:
            return_code = await asyncio.to_thread(sandbox.poll)
        except Exception:
            return SandboxStatus.UNKNOWN
        return SandboxStatus.RUNNING if return_code is None else SandboxStatus.STOPPED

    async def close(self, handle: SandboxHandle) -> None:
        sandbox = handle.raw["sandbox"]
        await asyncio.to_thread(sandbox.terminate)

    async def aclose(self) -> None:
        return None
