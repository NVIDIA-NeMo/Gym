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

"""Public agent endpoints for a harness executed in an Environment Server workspace."""

from fastapi import Request

from nemo_gym.agents.workspace_trial import WorkspaceTrialAgent
from nemo_gym.config.config_types import TOKEN_CAPTURE_PATH_SEGMENT
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.harness_agent.models import HarnessAgentRunRequest, HarnessAgentVerifyResponse


class HarnessAgent(WorkspaceTrialAgent):
    async def responses(self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming) -> NeMoGymResponse:
        capture = f"/{TOKEN_CAPTURE_PATH_SEGMENT}/" in request.url.path
        return await self.forward_trial(request, "v1/responses", NeMoGymResponse, capture_tokens=capture)

    async def run(self, request: Request, body: HarnessAgentRunRequest) -> HarnessAgentVerifyResponse:
        return await self.forward_trial(
            request, "run", HarnessAgentVerifyResponse, capture_tokens=self._run_captures(body)
        )


if __name__ == "__main__":
    HarnessAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = HarnessAgent.run_webserver()
