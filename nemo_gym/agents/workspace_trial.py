# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public agent facade for whole-trial harnesses executed by a dedicated Environment Server."""

from os import environ
from typing import Literal

from fastapi import FastAPI, Request, Response
from pydantic import BaseModel

from nemo_gym.agents.base_responses_api_agent import BaseResponsesAPIAgentConfig, SimpleResponsesAPIAgent
from nemo_gym.client.server_client import rollout_path_prefix
from nemo_gym.config.config_types import WORKSPACE_TRIAL_TOKEN_ENV, EnvironmentServerRef, ModelServerRef
from nemo_gym.core.episode_context import current_rollout_id
from nemo_gym.core.model_call_sampling import current_model_sampling_segment, model_sampling_path_segment
from nemo_gym.core.responses_api_types import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming


class _TrialReplyError(Exception):
    def __init__(self, reply: Response) -> None:
        super().__init__(f"Workspace trial returned HTTP {reply.status_code}")
        self.reply = reply


class WorkspaceTrialAgentConfig(BaseResponsesAPIAgentConfig):
    workspace_environment: EnvironmentServerRef
    model_server: ModelServerRef | None = None


class WorkspaceTrialAgent(SimpleResponsesAPIAgent):
    """Relay the original row, status and failure evidence to and from its deployed trial runner."""

    config: WorkspaceTrialAgentConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        @app.exception_handler(_TrialReplyError)
        async def trial_error(request: Request, error: _TrialReplyError) -> Response:
            return error.reply

        return app

    async def forward_trial[T: BaseModel](
        self,
        request: Request,
        operation: Literal["run", "v1/responses"],
        response_model: type[T],
        *,
        capture_tokens: bool,
        response: Response | None = None,
    ) -> T:
        rollout_id = request.path_params.get("rollout_id") or current_rollout_id()
        path = rollout_path_prefix(rollout_id) + model_sampling_path_segment(current_model_sampling_segment())
        upstream = await self.server_client.post(
            server_name=self.config.workspace_environment.name,
            url_path=f"{path}/{operation}",
            params={"capture_tokens": "1" if capture_tokens else "0"},
            cookies=request.cookies,
            data=await request.body(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {environ[WORKSPACE_TRIAL_TOKEN_ENV]}",
            },
            allow_redirects=False,
            _resend_after_disconnect=False,
        )
        payload = await upstream.read()
        if upstream.status != 200:
            reply = Response(payload, status_code=upstream.status, media_type=upstream.headers.get("Content-Type"))
            for name, value in upstream.headers.items():
                if name.lower().startswith(("x-ng-", "x-nemo-")):
                    reply.headers.append(name, value)
            raise _TrialReplyError(reply)
        if response is not None:
            for name, value in upstream.headers.items():
                if name.lower() == "set-cookie" or name.lower().startswith(("x-ng-", "x-nemo-")):
                    response.headers.append(name, value)
        return response_model.model_validate_json(payload)

    async def responses(self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming) -> NeMoGymResponse:
        return await self.forward_trial(
            request, "v1/responses", NeMoGymResponse, capture_tokens=self._token_id_capture_enabled()
        )
