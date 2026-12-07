# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a monitor investigation's Python tool over its supplied evidence."""

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID, uuid4

import anyio
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, PrivateAttr

from nemo_gym.config import get_global_config_dict
from nemo_gym.sandbox import AsyncSandbox, SandboxSpec, resolve_provider_config, resolve_provider_metadata, upload_text
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    ResourcesSessionFences,
    ResourcesSessionLocks,
    SimpleServer,
)
from nemo_gym.server_runtime.workspace_trials import require_workspace_agent
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


class EvidenceConfig(BaseResourcesServerConfig):
    sandbox_provider: str
    sandbox_config: dict[str, Any] = Field(default_factory=dict)


class EvidenceRequest(BaseModel):
    windows: list[str]
    record: dict[str, Any]
    code: str


class EvidenceWorkspaces(SimpleServer):
    config: EvidenceConfig
    _boxes: dict[str, AsyncSandbox] = PrivateAttr(default_factory=dict)
    _locks: ResourcesSessionLocks = PrivateAttr(default_factory=ResourcesSessionLocks)
    _closed: ResourcesSessionFences[bool] = PrivateAttr()
    _draining: bool = PrivateAttr(default=False)

    def model_post_init(self, context: object) -> None:
        super().model_post_init(context)
        self._closed = ResourcesSessionFences(self.config.session_close_retry_window_seconds)
        if self.config.num_workers not in (None, 1):
            raise ValueError("One evidence worker must own each investigation across its tool calls")

    def setup_webserver(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            try:
                yield
            finally:
                self._draining = True
                results = await asyncio.gather(
                    *(self.close(UUID(key)) for key in tuple(self._boxes)), return_exceptions=True
                )
                if failures := [error for error in results if isinstance(error, Exception)]:
                    raise ExceptionGroup("Evidence workspace cleanup failed", failures)

        app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
        app.post("/evidence/{workspace_id}/run", dependencies=[Depends(require_workspace_agent)])(self.run_python)
        app.post("/evidence/{workspace_id}/close", dependencies=[Depends(require_workspace_agent)])(self.close)
        return app

    async def run_python(self, workspace_id: UUID, body: EvidenceRequest) -> dict[str, str]:
        key = workspace_id.hex
        async with self._locks.locked(key):
            if self._draining:
                raise HTTPException(503, "Evidence workspace owner is closing")
            self._closed.raise_if_fenced(key)
            if key not in self._boxes:
                named = get_global_config_dict()
                settings = self.config.sandbox_config
                files = {f"/evidence/window_{i}.txt": window for i, window in enumerate(body.windows)}
                files["/evidence/record.json"] = json.dumps(body.record, indent=1, default=str)
                spec = SandboxSpec(
                    **{
                        **settings,
                        "files": files,
                        "workdir": "/evidence",
                        "metadata": {
                            **resolve_provider_metadata(self.config.sandbox_provider, named),
                            **settings.get("metadata", {}),
                        },
                    }
                )
                box = self._boxes[key] = AsyncSandbox(resolve_provider_config(self.config.sandbox_provider, named))
                try:
                    await box.start(spec)
                except BaseException:
                    self._closed.fence(key, True)
                    with anyio.CancelScope(shield=True):
                        await self._stop(key)
                    raise
            box = self._boxes[key]
            path = f"/evidence/run_{uuid4().hex[:8]}.py"
            await upload_text(box, path=path, text=body.code)
            result = await box.exec(f"python3 {path}", cwd="/evidence", timeout_s=60)
            status = f"error {result.error_type}" if result.error_type else f"exit {result.return_code}"
            return {"output": f"{status}\n{(result.stdout or '')[-6000:]}\n{(result.stderr or '')[-2000:]}"}

    async def _stop(self, key: str) -> None:
        if box := self._boxes.get(key):
            await box.stop()
            del self._boxes[key]

    async def close(self, workspace_id: UUID) -> dict[str, bool]:
        key = workspace_id.hex
        with anyio.CancelScope(shield=True):
            async with self._locks.locked(key):
                self._closed.fence(key, True)
                await self._stop(key)
        return {"closed": True}


if __name__ == "__main__":
    EvidenceWorkspaces.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = EvidenceWorkspaces.run_webserver()
