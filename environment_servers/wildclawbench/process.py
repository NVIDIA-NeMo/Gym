# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native WildClaw worker processes owned by this Environment Server."""

import asyncio
import json
import os
import signal
from pathlib import Path

import anyio

from responses_api_agents.wildclawbench_agent.execution import ExecutionConfig, worker_environment


class NativeProcess:
    """Run a bounded native stage; the Environment Server retains its handle until cleanup."""

    def __init__(self, config: ExecutionConfig, output: Path, image: str):
        self.config, self.output, self.image = config, output, image
        self.process: asyncio.subprocess.Process | None = None

    async def stop(self) -> None:
        if self.process is None or self.process.returncode is not None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(self.process.wait(), timeout=45)
        except TimeoutError:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await asyncio.wait_for(self.process.wait(), timeout=10)

    async def invoke(self, stage: str, timeout: float) -> dict:
        if stage not in {"agent", "verify", "cleanup"}:
            raise ValueError("Unknown native stage")
        config_file = self.output / "worker.json"
        if not config_file.exists() and stage == "cleanup":
            return {}
        env = worker_environment(self.config, self.output)
        if self.config.sandbox_runtime == "docker":
            env["DOCKER_IMAGE"] = self.image
        command = [
            self.config.worker_python,
            "-m",
            "responses_api_agents.wildclawbench_agent.worker",
            str(config_file),
            "--" + stage,
        ]
        with (self.output / ("worker-" + stage + ".log")).open("a") as log:
            if self.process is not None and self.process.returncode is None:
                raise RuntimeError("Another native stage is still running")
            self.process = None
            launch = asyncio.create_task(
                asyncio.create_subprocess_exec(*command, env=env, stdout=log, stderr=log, start_new_session=True)
            )
            try:
                self.process = await asyncio.shield(launch)
                await asyncio.wait_for(self.process.wait(), timeout=timeout)
            finally:
                with anyio.CancelScope(shield=True):
                    # Cancellation can arrive after the OS child starts but before asyncio returns its handle.
                    # Finish acquiring that handle before stop; otherwise close could leave an unowned worker.
                    if self.process is None:
                        self.process = await asyncio.shield(launch)
                    await self.stop()
        if self.process.returncode:
            raise RuntimeError(f"Native {stage} stage failed; inspect {self.output}")
        if stage == "cleanup":
            (self.output / "resources_closed.json").write_text('{"cleanup_confirmed":true}\n')
            return {}
        return json.loads((self.output / ("agent_result.json" if stage == "agent" else "result.json")).read_text())
