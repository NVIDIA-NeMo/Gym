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
"""Public Collaborative Intelligence rollout and metrics routes."""

from fastapi import Request, Response

from nemo_gym.agents.workspace_trial import WorkspaceTrialAgent
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.collab_intel_agent.models import (
    CollabIntelMetrics,
    CollabIntelRunRequest,
    CollabIntelVerifyResponse,
)


class CollabIntelAgent(CollabIntelMetrics, WorkspaceTrialAgent):
    async def run(
        self, request: Request, response: Response, body: CollabIntelRunRequest
    ) -> CollabIntelVerifyResponse:
        return await self.forward_trial(
            request, "run", CollabIntelVerifyResponse, capture_tokens=self._run_captures(body), response=response
        )


if __name__ == "__main__":
    CollabIntelAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = CollabIntelAgent.run_webserver()
