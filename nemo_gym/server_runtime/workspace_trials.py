# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serve the task and verifier of a whole-trial benchmark in the workspace Environment Server."""

from abc import abstractmethod
from hmac import compare_digest
from os import getenv

from fastapi import Depends, FastAPI, HTTPException, Request

from nemo_gym.config.config_types import WORKSPACE_TRIAL_TOKEN_ENV
from nemo_gym.core.responses_api_types import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_runtime.base_resources_server import BaseRunRequest, BaseVerifyResponse
from nemo_gym.server_runtime.base_server import SimpleServer
from nemo_gym.server_runtime.request_handling.model_sampling import ModelSamplingContextMiddleware
from nemo_gym.server_runtime.request_handling.rollout_context import RolloutContextMiddleware


def workspace_agent_headers() -> dict[str, str]:
    """Authenticate a public agent's call to its configured Environment Server."""
    from os import environ

    return {"Authorization": f"Bearer {environ[WORKSPACE_TRIAL_TOKEN_ENV]}"}


def require_workspace_agent(request: Request) -> None:
    token = getenv(WORKSPACE_TRIAL_TOKEN_ENV)
    if not token or not compare_digest(request.headers.get("authorization", "").encode(), f"Bearer {token}".encode()):
        raise HTTPException(status_code=403, detail="The trial requires its configured agent")


class WorkspaceTrialServer[T: BaseRunRequest](SimpleServer):
    """Expose the trial operations to the public agent selected for this deployment."""

    @abstractmethod
    async def run(self, body: T) -> BaseVerifyResponse: ...

    @abstractmethod
    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming) -> NeMoGymResponse: ...

    def setup_webserver(self) -> FastAPI:
        app = FastAPI()
        app.add_middleware(RolloutContextMiddleware)
        app.add_middleware(ModelSamplingContextMiddleware)
        app.post("/run", dependencies=[Depends(require_workspace_agent)])(self.run)
        app.post("/v1/responses", dependencies=[Depends(require_workspace_agent)])(self.responses)
        return app
