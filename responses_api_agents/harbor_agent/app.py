# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Public endpoints for a legacy Harbor deployment."""

import logging
from typing import Any

from fastapi import Request

from nemo_gym.agents.workspace_trial import WorkspaceTrialAgent
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.harbor_agent.models import HarborRunRequest, HarborVerifyResponse


class HarborAgent(WorkspaceTrialAgent):
    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        logging.getLogger(__name__).warning(
            "responses_api_agents/harbor_agent is deprecated. Existing configurations use an Environment Server "
            "automatically and no action is needed. New deployments can use environment_servers/harbor."
        )

    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming) -> NeMoGymResponse:
        raise NotImplementedError("Harbor executes a complete trial through /run")

    async def run(self, request: Request, body: HarborRunRequest) -> HarborVerifyResponse:
        return await self.forward_trial(request, "run", HarborVerifyResponse, capture_tokens=self._run_captures(body))


if __name__ == "__main__":
    HarborAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = HarborAgent.run_webserver()
