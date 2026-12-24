# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operate an author worker in the sandbox lent by Gym."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from shlex import quote
from uuid import uuid4

from nemo_gym.sandbox import SandboxExecResult, download_bytes, upload_bytes
from nemo_gym.server_runtime import BorrowedSandbox


SOURCE = Path(__file__).parent
RUNTIME_ENV = {
    "PYGAME_HIDE_SUPPORT_PROMPT": "1",
    "MPLBACKEND": "Agg",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "SDL_VIDEODRIVER": "dummy",
}


def check(result: SandboxExecResult, operation: str) -> None:
    if result.error_type is not None or result.return_code != 0:
        detail = result.error_type or (result.stderr or result.stdout or "")[-1500:]
        raise RuntimeError(f"VS-Bench sandbox could not {operation}: {detail}")


async def stage_scripts(sandbox: BorrowedSandbox, directory: str, *scripts: str) -> None:
    check(await sandbox.exec(f"mkdir -p {quote(directory)}", timeout_s=30), "create the worker directory")
    for name in scripts:
        await sandbox.upload(SOURCE / name, f"{directory}/{name}")


@dataclass
class AuthorWorker:
    sandbox: BorrowedSandbox
    directory: str
    execution: asyncio.Task[SandboxExecResult]
    input_index: int = 0
    output_index: int = 0

    async def send(self, frame: dict) -> None:
        path = f"{self.directory}/input-{self.input_index}"
        self.input_index += 1
        await upload_bytes(self.sandbox, path=f"{path}.partial", data=json.dumps(frame, allow_nan=False).encode())
        check(await self.sandbox.exec(f"mv {quote(path + '.partial')} {quote(path)}", timeout_s=30), "send frame")

    async def receive(self) -> dict:
        path = f"{self.directory}/output-{self.output_index}"
        exited = f"{self.directory}/exited"
        while not self.execution.done():
            result = await self.sandbox.exec(
                f"for i in 1 2 3 4 5; do test -f {quote(path)} && exit 0; "
                f"test -f {quote(exited)} && break; sleep 0.1; done; test -f {quote(path)}",
                timeout_s=5,
            )
            if result.error_type is not None or result.return_code not in (0, 1):
                check(result, "wait for frame")
            if result.return_code == 0:
                break
        if self.execution.done():
            check(await self.execution, "run author")
            check(await self.sandbox.exec(f"test -f {quote(path)}", timeout_s=5), "read final frame")
        value = json.loads(await download_bytes(self.sandbox, path=path))
        check(await self.sandbox.exec(f"rm {quote(path)}", timeout_s=30), "discard read frame")
        self.output_index += 1
        return value

    async def wait(self) -> int:
        result = await self.execution
        check(result, "run author")
        return 0


@asynccontextmanager
async def sandbox_author_process(
    sandbox: BorrowedSandbox,
    *,
    python: str,
    root: str,
    worker: str,
    timeout: float,
) -> AsyncIterator[AuthorWorker]:
    directory = f"/tmp/vsbench-{uuid4().hex}"
    await stage_scripts(
        sandbox, directory, "sandbox_worker.py", worker, "author_transport.py", "reference_reasoning.py"
    )
    command = " ".join(
        map(
            quote,
            (
                python,
                f"{directory}/sandbox_worker.py",
                f"{directory}/{worker}",
                root,
                directory,
            ),
        )
    )
    execution = asyncio.create_task(sandbox.exec(command, timeout_s=timeout, env=RUNTIME_ENV))
    try:
        yield AuthorWorker(sandbox, directory, execution)
    finally:
        if not execution.done():
            execution.cancel()
        await asyncio.gather(execution, return_exceptions=True)
