# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sandbox fixtures for controlled conformance episodes.

The local-provider probes run their commands on the disposable Linux runner. The descriptor only
hands the fixture's existing workspace to an adapter that requires a resources-
owned sandbox; this does not qualify a remote sandbox provider.
"""

import os
import pwd
import subprocess
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import ExitStack, asynccontextmanager, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from nemo_gym.sandbox import (
    AsyncSandbox,
    LocalProvider,
    SandboxHandle,
    SandboxSpec,
    get_provider_class,
    register_provider,
)


DOCKER_PROBE_IMAGE = "node:22-bookworm"


def docker_bridge_host() -> str:
    """The Linux bridge address reachable by the probe container and its model server."""
    return subprocess.check_output(
        ["docker", "network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}"],
        text=True,
        timeout=10,
    ).strip()


def docker_sandbox_spec(directory: Path, *, image: str = DOCKER_PROBE_IMAGE) -> dict:
    """Only expose the disposable marker directory. The runner owns the evidence and model logs."""
    markers = directory / "markers"
    return {
        "image": image,
        "workdir": str(directory / "workspace"),
        "provider_options": {"volumes": [f"{markers}:{markers}:rw"]},
    }


class ProbeLocalProvider(LocalProvider):
    """Execute real commands through LocalProvider with an explicit borrow contract."""

    async def exec(self, handle: SandboxHandle, command: str, *, user=None, **kwargs):
        # Terminus explicitly requests root for setup. Accept an explicit current
        # user, never pretend that a local subprocess changed its identity.
        if user is not None:
            uid = int(user) if str(user).isdigit() else pwd.getpwnam(user).pw_uid
            if uid != os.geteuid():
                raise ValueError("conformance local execution requires the requested user to be the current user")
        return await super().exec(handle, command, **kwargs)

    async def serialize_handle(self, handle: SandboxHandle, *, scope: str | None = None) -> dict[str, Any]:
        return {
            "sandbox_id": handle.sandbox_id,
            "workspace": str(handle.raw["workspace"]),
            "env": dict(handle.raw["env"]),
        }

    async def connect(self, descriptor: Mapping[str, Any]) -> SandboxHandle:
        workspace = Path(descriptor["workspace"])
        if not workspace.is_absolute() or not workspace.is_dir():
            raise ValueError("conformance sandbox workspace must already exist")
        return SandboxHandle(
            sandbox_id=descriptor["sandbox_id"],
            provider_name=self.name,
            raw={"workspace": workspace, "env": dict(descriptor["env"]), "owned": False},
        )


@contextmanager
def borrowable_local_provider() -> Iterator[None]:
    """Add borrowing only inside this fixture process, retaining local URL routing."""
    previous = get_provider_class("local")
    register_provider("local", ProbeLocalProvider, override=True)
    try:
        yield
    finally:
        register_provider("local", previous, override=True)


@asynccontextmanager
async def prepare_sandbox(directory: Path, settings: Mapping[str, Any]) -> AsyncIterator[dict | None]:
    """Prepare a borrowable workspace when requested, and own its complete lifetime."""
    if not settings["requires_sandbox"]:
        yield None
        return
    with ExitStack() as stack:
        stack.enter_context(borrowable_local_provider())
        env = {}
        if settings["requires_tmux"]:
            # tmux socket paths must be short and unique across episodes.
            env["TMUX_TMPDIR"] = stack.enter_context(TemporaryDirectory(prefix="gym-probe-tmux-"))
        sandbox = AsyncSandbox(ProbeLocalProvider(concurrency=1))
        workspace = str(directory / "workspace")
        await sandbox.start(SandboxSpec(workdir=workspace, env=env))
        try:
            yield {
                "connection": {
                    "kind": "direct",
                    "provider_config_ref": "probe_sandbox",
                    "descriptor": await sandbox.serialize(),
                },
                "workdir": workspace,
            }
        finally:
            try:
                if settings["requires_tmux"]:
                    result = await sandbox.exec("tmux kill-server", timeout_s=5)
                    # Exit 1 also means setup never started this episode's server.
                    if result.error_type is not None or result.return_code not in (0, 1):
                        raise RuntimeError(f"Could not close conformance terminal: {result.stderr}")
            finally:
                await sandbox.stop()
