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
"""Resource sessions for the NOOA stateful counter example."""

from typing import Any

from fastapi import Request
from pydantic import Field, PrivateAttr

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.server_runtime import (
    ResourcesCloseSessionRequest,
    ResourcesCloseSessionResponse,
    ResourcesSeedSessionRequest,
    ResourcesSeedSessionResponse,
    ResourcesSessionConflictError,
    ResourcesSessionFences,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.example_session_state_mgmt.app import (
    GetCounterValueResponse,
    IncrementCounterRequest,
    IncrementCounterResponse,
    StatefulCounterResourcesServer,
    StatefulCounterSeedSessionRequest,
)


class NOOAStatefulCounterResourcesServer(StatefulCounterResourcesServer):
    """Keep NOOA session retries idempotent and refuse reuse for session_close_retry_window_seconds after close."""

    ray_enabled = False

    resource_session_seeds: dict[str, ResourcesSeedSessionRequest] = Field(default_factory=dict)
    _fences: ResourcesSessionFences[ResourcesCloseSessionRequest] = PrivateAttr()

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._fences = ResourcesSessionFences(self.config.session_close_retry_window_seconds)

    async def seed_session(self, request: Request, body: ResourcesSeedSessionRequest) -> ResourcesSeedSessionResponse:
        session_id = body.resources_session_id
        if session_id in self._fences:
            raise ResourcesSessionConflictError("Resources session is closed")
        previous = self.resource_session_seeds.get(session_id)
        if previous is not None and previous != body:
            raise ResourcesSessionConflictError("Resources session has different task data or identity")
        initial = StatefulCounterSeedSessionRequest.model_validate(body.task_data)
        self.resource_session_seeds[session_id] = body.model_copy(deep=True)
        request.session[SESSION_ID_KEY] = session_id
        await super().seed_session(request, initial)
        return ResourcesSeedSessionResponse(resources_session_id=session_id)

    async def close_resources_session(
        self, request: Request, body: ResourcesCloseSessionRequest
    ) -> ResourcesCloseSessionResponse:
        previous = self.resource_session_seeds.get(body.resources_session_id)
        fenced = self._fences.get(body.resources_session_id)
        if (previous is not None and previous.episode_id != body.episode_id) or (
            fenced is not None and fenced != body
        ):
            raise ResourcesSessionConflictError("Resources session belongs to another episode")
        self.session_id_to_counter.pop(body.resources_session_id, None)
        self.resource_session_seeds.pop(body.resources_session_id, None)
        self._fences.fence(body.resources_session_id, body.model_copy(deep=True))
        return ResourcesCloseSessionResponse(resources_session_id=body.resources_session_id)

    async def increment_counter(self, request: Request, body: IncrementCounterRequest) -> IncrementCounterResponse:
        self._require_open_session(request)
        return await super().increment_counter(request, body)

    async def get_counter_value(self, request: Request) -> GetCounterValueResponse:
        self._require_open_session(request)
        return await super().get_counter_value(request)

    def _require_open_session(self, request: Request) -> None:
        # Judged by the counter, not the fences: those expire,
        # and the parent's tool routes would then recreate a counter for a stale cookie that nothing closes.
        if request.session.get(SESSION_ID_KEY) not in self.session_id_to_counter:
            raise ResourcesSessionConflictError("Resources session is not open")


if __name__ == "__main__":
    NOOAStatefulCounterResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = NOOAStatefulCounterResourcesServer.run_webserver()
