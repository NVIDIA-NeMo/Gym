# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scorer fixtures without a sandbox provider: a synthetic task bank and a sandbox backed by a host folder."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import Field

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.sandbox import SandboxExecResult


if TYPE_CHECKING:
    from resources_servers.kaggle_nooa_rl.app import (
        KaggleNOOARLResourcesServer,
        KaggleVerifyRequest,
        KaggleVerifyResponse,
    )


FIXTURE_CASES_PATH = Path(__file__).parent / "tests/verifier_cases.jsonl"
WORKDIR = "/workspace/task"
# Synthetic task: 20 rows, 75% ones. A constant "1" scores the trivial anchor; the reference anchor is 0.80.
IDS = [f"r{i}" for i in range(20)]
TRUTH = ["1" if i % 4 else "0" for i in range(20)]
ANCHORS = {"z_triv": 0.75, "z_ref": 0.80}


def write_task(private_root: Path, task_id: str) -> Path:
    """Write the synthetic task's hidden answers, meta.json and anchors under ``private_root``."""
    task = private_root / task_id
    task.mkdir(parents=True)
    (task / "answers.csv").write_text("id,y\n" + "".join(f"{i},{y}\n" for i, y in zip(IDS, TRUTH)))
    meta = {"id_column": "id", "targets": ["y"], "metric": "accuracy", "is_max": True, "sample_file": "sample.csv"}
    (task / "meta.json").write_text(json.dumps(meta))
    (task / "anchors.json").write_text(json.dumps(ANCHORS))
    return task


class HostSandbox:
    """A sandbox whose file system is a host folder: ``/x`` is ``<root>/x``, commands run in a host shell.

    Only for tests and fixtures. It rewrites the sandbox paths the server uses (the workdir and ``/tmp/``) in each
    command, so it isolates nothing.
    """

    def __init__(self, root: Path, workdir: str = WORKDIR) -> None:
        self.root, self.workdir = root, workdir
        self.sandbox_id = f"host-{root.name}"
        self.stopped = False
        (root / "tmp").mkdir(parents=True, exist_ok=True)

    def host(self, path: str) -> Path:
        return self.root / path.lstrip("/")

    async def start_with_setup(self, spec: object, setup: Any) -> None:
        self.host(self.workdir).mkdir(parents=True, exist_ok=True)
        await setup(self)

    async def exec(self, command: str, **_: object) -> SandboxExecResult:
        command = command.replace("/tmp/", f"{self.root}/tmp/").replace(self.workdir, str(self.host(self.workdir)))
        process = await asyncio.create_subprocess_exec(
            "/bin/bash", "-c", command, cwd=self.root, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()
        return SandboxExecResult(
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
            return_code=process.returncode,
            error_type=None,
        )

    async def upload(self, local_path: Path | str, remote_path: str) -> None:
        self.host(remote_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, self.host(remote_path))

    async def download(self, remote_path: str, local_path: Path | str) -> None:
        shutil.copyfile(self.host(remote_path), local_path)

    async def serialize(self, *, scope: str | None = None) -> dict[str, Any]:
        return {"sandbox_id": self.sandbox_id}

    async def stop(self, **_: object) -> None:
        self.stopped = True


class _OneLentSandbox:
    """Stands in for the server's LentSandboxes: one sandbox, already lent to the fixture's session."""

    def __init__(self, sandbox: HostSandbox) -> None:
        self.sandbox = sandbox

    def get(self, resources_session_id: str) -> HostSandbox:
        return self.sandbox

    async def release(self, resources_session_id: str) -> None:
        await self.sandbox.stop()


def create_fixture_server() -> KaggleNOOARLResourcesServer:
    from resources_servers.kaggle_nooa_rl.app import KaggleNOOARLConfig, KaggleNOOARLResourcesServer

    config = KaggleNOOARLConfig(
        host="127.0.0.1",
        port=9000,
        name="kaggle_nooa_rl_fixture",
        entrypoint="app.py",
        public_root="unused",
        descriptions_root="unused",
        private_root="set-per-case",
        sandbox_config={"image": "unused"},
        sandbox_network_access="inherit",
    )
    return KaggleNOOARLResourcesServer.model_construct(config=config)


async def invoke_fixture(server: KaggleNOOARLResourcesServer, body: Any) -> KaggleVerifyResponse:
    """Verify one case: its ``predictions`` (None: no file) as the episode's final submission.csv."""
    session_id = "fixture-session"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        server.config.private_root = str(root / "private")
        write_task(root / "private", body.task_id)
        sandbox = HostSandbox(root / "sandbox")
        if body.predictions is not None:
            submission = sandbox.host(f"{WORKDIR}/submission/submission.csv")
            submission.parent.mkdir(parents=True)
            submission.write_text("id,y\n" + "".join(f"{i},{y}\n" for i, y in zip(IDS, body.predictions)))
        server._lent = _OneLentSandbox(sandbox)
        server._tasks[session_id] = body.task_id
        request = type("FixtureRequest", (), {"session": {SESSION_ID_KEY: session_id}})()
        return await server.verify(request, body)


def fixture_request_model() -> type[KaggleVerifyRequest]:
    from resources_servers.kaggle_nooa_rl.app import KaggleVerifyRequest

    class KaggleFixtureRequest(KaggleVerifyRequest):
        predictions: list[str] | None = Field(default=None, exclude=True)

    return KaggleFixtureRequest
