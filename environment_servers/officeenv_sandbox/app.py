# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own the OfficeEnv workspaces for a single deployed Resources Server."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from secrets import token_urlsafe

import anyio
from fastapi import Depends, FastAPI, HTTPException
from pydantic import PrivateAttr

from nemo_gym.config import get_first_server_config_dict, get_global_config_dict
from nemo_gym.config.global_config import SERVER_SHUTDOWN_TIMEOUT_SECONDS_KEY_NAME
from nemo_gym.sandbox import AsyncSandbox, resolve_provider_config
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    LentSandboxes,
    ResourcesSessionFences,
    ResourcesSessionLocks,
    SimpleServer,
)
from nemo_gym.server_runtime.workspace_trials import require_workspace_agent
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.utils.network_policy import restricted_network_policy
from resources_servers.officeenv_sandbox.workspace import (
    API_TOKEN_ENV,
    API_URL_ENV,
    APP_COMMAND_PATH,
    APP_COMMAND_SOURCE,
    CREDENTIALS_PATH,
    GUIDE_NAME,
    RELAY_PATH,
    RELAY_SOURCE,
    SHUTDOWN_MARGIN_S,
    OfficeEnvSandboxConfig,
    WorkspaceClaim,
    WorkspaceGrant,
    WorkspaceStart,
    api_credentials,
    egress_urls,
    link_app_commands,
    relay_ports,
    run_setup,
    start_relay,
)


class OfficeWorkspaceConfig(BaseResourcesServerConfig):
    resources_name: str
    sandbox_provider: str
    sandbox_config: OfficeEnvSandboxConfig
    files_api_url: str | None = None


@dataclass
class WorkspaceGroup:
    lender: LentSandboxes
    files_api: str
    public_port: int
    locks: ResourcesSessionLocks = field(default_factory=ResourcesSessionLocks)
    sessions: dict[str, tuple[WorkspaceStart, WorkspaceGrant]] = field(default_factory=dict)


class OfficeWorkspaces(SimpleServer):
    config: OfficeWorkspaceConfig
    _groups: dict[str, WorkspaceGroup] = PrivateAttr(default_factory=dict)
    _retired: ResourcesSessionFences[bool] = PrivateAttr()
    _closed_sessions: ResourcesSessionFences[bool] = PrivateAttr()
    _aborted_claims: ResourcesSessionFences[bool] = PrivateAttr()
    _group_lock: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)
    _stopping: bool = PrivateAttr(default=False)

    def model_post_init(self, context: object) -> None:
        super().model_post_init(context)
        if self.config.num_workers not in (None, 1):
            raise ValueError("OfficeEnv workspace ownership requires one worker")
        window = self.config.session_close_retry_window_seconds
        self._retired = ResourcesSessionFences(window)
        self._closed_sessions = ResourcesSessionFences(window)
        self._aborted_claims = ResourcesSessionFences(window)

    def setup_webserver(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            try:
                yield
            finally:
                self._stopping = True
                await asyncio.gather(*(self.shutdown(generation) for generation in tuple(self._groups)))

        app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
        control = app.router
        for name, handler in (
            ("lend", self.lend),
            ("release", self.release),
            ("abort", self.abort),
            ("shutdown", self.shutdown),
        ):
            control.add_api_route(
                f"/office_workspaces/{{generation}}/{name}",
                handler,
                methods=["POST"],
                dependencies=[Depends(require_workspace_agent)],
            )
        return app

    def _new_group(self) -> WorkspaceGroup:
        named = get_global_config_dict()
        public = get_first_server_config_dict(self.server_client.global_config_dict, self.config.resources_name)
        public_url = f"http://{public.host}:{public.port}"
        files_api = (self.config.files_api_url or public_url).rstrip("/")
        config = self.config.sandbox_config
        if config.block_internet:
            provider = next(iter(resolve_provider_config(self.config.sandbox_provider, named)))
            policy = restricted_network_policy(provider, egress_urls([files_api, public_url], named))
            config = config.model_copy(
                update={"provider_options": {**config.provider_options, "network_policy": policy}}
            )
        return WorkspaceGroup(
            lender=LentSandboxes(
                self.config.sandbox_provider,
                config,
                image=None,
                workdir=config.workdir,
                start_timeout_s=config.start_timeout_s,
            ),
            files_api=files_api,
            public_port=public.port,
        )

    async def _group(self, generation: str) -> WorkspaceGroup:
        async with self._group_lock:
            if self._stopping or generation in self._retired:
                raise HTTPException(503, "The OfficeEnv Resources process is shutting down")
            if generation not in self._groups:
                # A replacement Resources process cannot serve its predecessor's in-memory OfficeEnv worlds.
                for previous in tuple(self._groups):
                    await self.shutdown(previous)
                self._groups[generation] = self._new_group()
            return self._groups[generation]

    async def lend(self, generation: str, body: WorkspaceStart) -> WorkspaceGrant:
        group = await self._group(generation)
        sid = body.resources_session_id
        async with group.locks.locked(sid):
            if self._stopping or generation in self._retired:
                raise HTTPException(503, "The OfficeEnv Resources process is shutting down")
            self._closed_sessions.raise_if_fenced(f"{generation}/{body.episode_id.capture_key}/{sid}")
            self._aborted_claims.raise_if_fenced(f"{generation}/{body.claim_id}")
            if current := group.sessions.get(sid):
                old, grant = current
                if (old.episode_id, old.task_id) != (body.episode_id, body.task_id):
                    raise HTTPException(409, "OfficeEnv workspace belongs to another episode or task")
                group.sessions[sid] = (body, grant)
                return grant
            config = self.config.sandbox_config
            if body.image not in {config.image, *(image.image for image in config.images)}:
                raise HTTPException(422, "The OfficeEnv workspace image is not configured")
            token = token_urlsafe(32)
            files = {
                f"{config.workdir.rstrip('/')}/{GUIDE_NAME}": body.guide,
                CREDENTIALS_PATH: api_credentials(group.files_api, token),
            }
            if body.cli_apps is not None:
                files[APP_COMMAND_PATH] = APP_COMMAND_SOURCE
            if config.host_relay:
                files[RELAY_PATH] = RELAY_SOURCE

            async def setup(box: AsyncSandbox) -> None:
                if body.cli_apps is not None:
                    await run_setup(box, link_app_commands(body.cli_apps))
                if config.host_relay:
                    await start_relay(
                        box, config.host_relay, relay_ports(get_global_config_dict(), own_port=group.public_port)
                    )

            grant = WorkspaceGrant(
                access=await group.lender.lend(
                    sid,
                    body.task_id,
                    files=files,
                    image=body.image,
                    env={API_URL_ENV: group.files_api, API_TOKEN_ENV: token},
                    setup=setup if body.cli_apps is not None or config.host_relay else None,
                ),
                files_token=token,
            )
            group.sessions[sid] = body, grant
            return grant

    async def abort(self, generation: str, body: WorkspaceStart) -> dict[str, bool]:
        self._aborted_claims.fence(f"{generation}/{body.claim_id}", True)
        group = self._groups.get(generation)
        if group:
            sid = body.resources_session_id
            with anyio.CancelScope(shield=True):
                async with group.locks.locked(sid):
                    active = group.sessions.get(sid)
                    if not active or active[0].claim_id == body.claim_id:
                        await group.lender.release(sid)
                        group.sessions.pop(sid, None)
        return {"closed": True}

    async def release(self, generation: str, body: WorkspaceClaim) -> dict[str, bool]:
        group = self._groups.get(generation)
        if group:
            sid = body.resources_session_id
            with anyio.CancelScope(shield=True):
                async with group.locks.locked(sid):
                    if (record := group.sessions.get(sid)) and record[0].episode_id != body.episode_id:
                        raise HTTPException(409, "OfficeEnv workspace belongs to another episode")
                    await group.lender.release(sid)
                    group.sessions.pop(sid, None)
                    self._closed_sessions.fence(f"{generation}/{body.episode_id.capture_key}/{sid}", True)
        else:
            self._closed_sessions.fence(
                f"{generation}/{body.episode_id.capture_key}/{body.resources_session_id}", True
            )
        return {"closed": True}

    async def shutdown(self, generation: str) -> dict[str, bool]:
        """Drain in-flight starts and outstanding failed stops within the run's shutdown grace."""
        self._retired.fence(generation, True)
        if group := self._groups.get(generation):
            grace = get_global_config_dict().get(SERVER_SHUTDOWN_TIMEOUT_SECONDS_KEY_NAME)
            timeout_s = max(0.5, (1.0 if grace is None else float(grace)) - SHUTDOWN_MARGIN_S)
            remaining = await group.lender.release_all(timeout_s=timeout_s)
            if not any(remaining.values()):
                self._groups.pop(generation, None)
        return {"closed": True}


if __name__ == "__main__":
    OfficeWorkspaces.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = OfficeWorkspaces.run_webserver()
