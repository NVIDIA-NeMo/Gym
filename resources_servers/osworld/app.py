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
"""Gym-native OSWorld Resources Server backed by remote Docker workers."""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import PrivateAttr

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.core import (
    VERIFIER_ERROR,
    FailureBoundary,
    NgFailureEvent,
    current_verifier_invocation_id,
    observe_failure,
    sdk_error_details,
)
from nemo_gym.server_runtime import ResourcesSessionConflictError, SimpleResourcesServer, lost_session_verification
from nemo_gym.utils import bounded_text
from resources_servers.osworld.config import OSWorldResourcesServerConfig
from resources_servers.osworld.models import (
    OSWorldCloseResponse,
    OSWorldEvaluateResponse,
    OSWorldObservation,
    OSWorldResetRequest,
    OSWorldSeedSessionRequest,
    OSWorldSeedSessionResponse,
    OSWorldSessionStatusResponse,
    OSWorldStepRequest,
    OSWorldStepResponse,
    OSWorldVerifyRequest,
    OSWorldVerifyResponse,
)
from resources_servers.osworld.session_manager import (
    CapacityUnavailableError,
    OSWorldSessionManager,
    SessionConflictError,
    SessionNotFoundError,
)


class OSWorldResourcesServer(SimpleResourcesServer):
    """Own stateful OSWorld environments using Gym's signed session cookie."""

    config: OSWorldResourcesServerConfig
    _manager: OSWorldSessionManager = PrivateAttr()

    def model_post_init(self, _context) -> None:
        self._manager = OSWorldSessionManager(self.config)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        parent_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            if self.config.require_auth and not self.config.auth_token():
                raise RuntimeError(f"{self.config.auth_token_env} must be set when require_auth=true")
            await self._manager.start()
            try:
                async with parent_lifespan(app) as maybe_state:
                    yield maybe_state
            finally:
                await self._manager.stop()

        app.router.lifespan_context = lifespan

        @app.middleware("http")
        async def bearer_auth(request: Request, call_next):
            if not self.config.require_auth or request.url.path in {
                "/",
                "/healthz",
                "/docs",
                "/openapi.json",
                "/redoc",
            }:
                return await call_next(request)
            expected = self.config.auth_token()
            authorization = request.headers.get("authorization", "")
            supplied = authorization[7:].strip() if authorization.lower().startswith("bearer ") else ""
            if not supplied or not hmac.compare_digest(supplied, expected):
                return JSONResponse(status_code=401, content={"detail": "invalid bearer token"})
            return await call_next(request)

        @app.exception_handler(SessionNotFoundError)
        async def session_not_found(_request, exc: SessionNotFoundError):
            return JSONResponse(status_code=404, content={"detail": f"unknown session: {exc.args[0]}"})

        @app.exception_handler(CapacityUnavailableError)
        async def capacity_unavailable(_request, exc: CapacityUnavailableError):
            return JSONResponse(status_code=503, content={"detail": str(exc)})

        app.get("/healthz")(self.healthz)
        app.get("/session")(self.session_status)
        app.post("/reset")(self.reset_session)
        app.get("/observe")(self.observe)
        app.post("/step")(self.step)
        app.post("/evaluate")(self.evaluate)
        app.post("/close")(self.close_session)
        return app

    @staticmethod
    def _session_id(request: Request) -> str:
        session_id = request.session.get(SESSION_ID_KEY)
        if not session_id:
            raise HTTPException(status_code=400, detail="Gym session cookie is missing")
        return str(session_id)

    async def seed_session(
        self,
        request: Request,
        body: OSWorldSeedSessionRequest,
    ) -> OSWorldSeedSessionResponse:
        try:
            return await self._manager.seed_session(self._session_id(request), body)
        except SessionConflictError as error:
            raise ResourcesSessionConflictError(str(error)) from error

    async def session_status(
        self,
        request: Request,
    ) -> OSWorldSessionStatusResponse:
        return await self._manager.session_status(self._session_id(request))

    async def reset_session(
        self,
        request: Request,
        body: OSWorldResetRequest,
    ) -> OSWorldSeedSessionResponse:
        return await self._manager.reset_session(self._session_id(request), body)

    async def observe(self, request: Request) -> OSWorldObservation:
        return await self._manager.observe(self._session_id(request))

    async def step(
        self,
        request: Request,
        body: OSWorldStepRequest,
    ) -> OSWorldStepResponse:
        return await self._manager.step(self._session_id(request), body)

    async def evaluate(self, request: Request) -> OSWorldEvaluateResponse:
        return await self._manager.evaluate(self._session_id(request))

    async def close_session(self, request: Request) -> OSWorldCloseResponse:
        await self._manager.close_session(self._session_id(request))
        return OSWorldCloseResponse(closed=True)

    async def verify(
        self,
        request: Request,
        body: OSWorldVerifyRequest,
    ) -> OSWorldVerifyResponse:
        """Standard Gym verifier endpoint; evaluation always owns final cleanup."""

        session_id = self._session_id(request)
        try:
            result = await self._manager.evaluate(session_id)
            return OSWorldVerifyResponse(
                **body.model_dump(),
                reward=1.0 if result.score >= 1.0 else 0.0,
                osworld_score=result.score,
                mask_sample=False,
            )
        # The request accepts extra fields, so the failure fields replace any it carries rather than repeat them.
        except SessionNotFoundError:
            return OSWorldVerifyResponse(
                **{
                    **body.model_dump(),
                    "osworld_score": 0.0,
                    **lost_session_verification(f"OSWorld session {session_id} was not found at verify"),
                }
            )
        except Exception as error:
            # The reason names the operation and the exception type only. The evaluator's own text can hold
            # task, request or response data, so it is not copied into the reason: the event keeps the exception
            # as its cause and selects no message from it.
            reason = bounded_text(f"OSWorld evaluation raised {type(error).__name__}", 2000)
            # The masked row also goes into the run's failure record, tied to this verifier invocation.
            failure = NgFailureEvent(
                boundary=FailureBoundary.RESOURCES_SERVER,
                failure_kind=VERIFIER_ERROR,
                failure_reason=reason,
                operation="verify",
                operation_id=current_verifier_invocation_id(),
                stage="verification",
                exception_type=type(error).__name__[:256],
                foreign_error=sdk_error_details(error, message=""),
            )
            failure.__cause__ = error
            observe_failure(failure)
            return OSWorldVerifyResponse(
                **{
                    **body.model_dump(),
                    "reward": 0.0,
                    "osworld_score": 0.0,
                    "mask_sample": True,
                    "failure_kind": VERIFIER_ERROR,
                    "failure_reason": reason,
                }
            )
        finally:
            await self._manager.close_session(session_id)

    async def healthz(self):
        return await self._manager.health()


if __name__ == "__main__":
    OSWorldResourcesServer.run_webserver()
