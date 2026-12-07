# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public endpoint for the vcqa trial executed by its Environment Server."""

from fastapi import Request, Response

from nemo_gym.agents.workspace_trial import WorkspaceTrialAgent
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.vcqa_agent.models import VcqaAgentRunRequest, VcqaAgentVerifyResponse


class VcqaAgent(WorkspaceTrialAgent):
    async def run(self, request: Request, response: Response, body: VcqaAgentRunRequest) -> VcqaAgentVerifyResponse:
        return await self.forward_trial(
            request, "run", VcqaAgentVerifyResponse, capture_tokens=self._run_captures(body), response=response
        )


if __name__ == "__main__":
    VcqaAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = VcqaAgent.run_webserver()
