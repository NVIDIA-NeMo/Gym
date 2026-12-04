# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Own the native WildClaw task, verifier and process groups on their shared host."""

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Literal

import anyio
from fastapi import Depends, FastAPI, HTTPException, Path
from pydantic import PrivateAttr

from environment_servers.wildclawbench.process import NativeProcess
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    ResourcesSessionFences,
    ResourcesSessionLocks,
    SimpleServer,
)
from nemo_gym.server_runtime.workspace_trials import require_workspace_agent
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.wildclawbench_agent.execution import (
    ExecutionConfig,
    episode_output,
    image_identity,
    read_lease,
)


class NativeConfig(BaseResourcesServerConfig):
    execution: ExecutionConfig


@dataclass
class NativeSession:
    process: NativeProcess
    activation: asyncio.Task[dict] | None = None
    closing: bool = False


class WildClawWorkspaces(SimpleServer):
    config: NativeConfig
    _sessions: dict[str, NativeSession] = PrivateAttr(default_factory=dict)
    _locks: ResourcesSessionLocks = PrivateAttr(default_factory=ResourcesSessionLocks)
    _stopped: ResourcesSessionFences[bool] = PrivateAttr()
    _closed: ResourcesSessionFences[bool] = PrivateAttr()
    _image: str = PrivateAttr()
    _draining: bool = PrivateAttr(default=False)
    _activation_slot: asyncio.Semaphore = PrivateAttr(default_factory=lambda: asyncio.Semaphore(1))

    def model_post_init(self, context: object) -> None:
        super().model_post_init(context)
        if self.config.num_workers not in (None, 1):
            raise ValueError("WildClaw's fixed native ports and process handles require one worker")
        self._image = image_identity(self.config.execution)
        self._stopped = ResourcesSessionFences(self.config.session_close_retry_window_seconds)
        self._closed = ResourcesSessionFences(self.config.session_close_retry_window_seconds)

    def setup_webserver(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            try:
                yield
            finally:
                self._draining = True
                results = await asyncio.gather(
                    *(self.stage(key, "cleanup") for key in tuple(self._sessions)), return_exceptions=True
                )
                if errors := [result for result in results if isinstance(result, Exception)]:
                    raise ExceptionGroup("WildClaw native cleanup failed", errors)

        app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
        app.post("/native/{key}/{stage}", dependencies=[Depends(require_workspace_agent)])(self.stage)
        return app

    async def stage(
        self,
        key: Annotated[str, Path(pattern=r"^[a-f0-9]{64}$")],
        stage: Literal["agent", "verify", "cleanup", "stop", "image"],
    ) -> dict:
        async with self._locks.locked(key):
            output = episode_output(self.config.execution, key)
            if stage == "image":
                return {"image": self._image}
            if stage == "stop":
                self._stopped.fence(key, True)
                if session := self._sessions.get(key):
                    await self._stop(session)
                return {}
            if key in self._closed or (output / "resources_closed.json").is_file():
                if stage == "cleanup":
                    return {}
                raise HTTPException(409, "The native lease is closed")
            session = self._sessions.get(key)
            if stage == "cleanup":
                with anyio.CancelScope(shield=True):
                    self._stopped.fence(key, True)
                    if session is None:
                        session = NativeSession(NativeProcess(self.config.execution, output, self._image))
                    self._sessions[key] = session
                    session.closing = True
                    await self._stop(session)
                    await session.process.invoke("cleanup", 60)
                    self._closed.fence(key, True)
                    del self._sessions[key]
                return {}
            if session is not None and session.closing:
                raise HTTPException(409, "The native lease is closing")
            if self._draining:
                raise HTTPException(503, "The native workspace owner is closing")
            try:
                lease = read_lease(self.config.execution, key)
            except (KeyError, ValueError, OSError) as error:
                raise HTTPException(409, "Native lease is missing or incompatible") from error
            if stage == "agent" and (key in self._stopped or (output / "agent_closed.json").is_file()):
                raise HTTPException(409, "The native agent has closed")
            if session is None:
                self._sessions[key] = session = NativeSession(
                    NativeProcess(self.config.execution, output, self._image)
                )
            if stage == "verify":
                return await session.process.invoke("verify", 240)
            if session.activation is None:
                if (output / "agent_result.json").is_file():
                    return json.loads((output / "agent_result.json").read_text())
                session.activation = asyncio.create_task(
                    self._activate(session, int(lease["metadata"]["timeout_seconds"]) + 900)
                )
            activation = session.activation
        return await asyncio.shield(activation)

    async def _activate(self, session: NativeSession, timeout: int) -> dict:
        async with self._activation_slot:
            return await session.process.invoke("agent", timeout)

    async def _stop(self, session: NativeSession) -> None:
        with anyio.CancelScope(shield=True):
            if session.activation is not None and not session.activation.done():
                session.activation.cancel()
                await asyncio.gather(session.activation, return_exceptions=True)
            await session.process.stop()


if __name__ == "__main__":
    WildClawWorkspaces.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = WildClawWorkspaces.run_webserver()
