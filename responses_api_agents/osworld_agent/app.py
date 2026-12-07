# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public OSWorld rollout and aggregate metrics routes."""

from fastapi import Request, Response

from nemo_gym.agents.workspace_trial import WorkspaceTrialAgent
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.osworld_agent.trial_models import OSWorldMetrics, OSWorldRunRequest, OSWorldVerifyResponse


class OSWorldAgent(OSWorldMetrics, WorkspaceTrialAgent):
    async def run(self, request: Request, response: Response, body: OSWorldRunRequest) -> OSWorldVerifyResponse:
        return await self.forward_trial(
            request, "run", OSWorldVerifyResponse, capture_tokens=self._run_captures(body), response=response
        )


if __name__ == "__main__":
    OSWorldAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = OSWorldAgent.run_webserver()
