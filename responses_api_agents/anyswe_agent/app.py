# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public AnySwe agent endpoints, backed by an environment-owned task and verifier."""

from fastapi import Request

from nemo_gym.agents.workspace_trial import WorkspaceTrialAgent
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.anyswe_agent.models import AnySweRunRequest, AnySweVerifyResponse


class AnySweAgent(WorkspaceTrialAgent):
    async def run(self, request: Request, body: AnySweRunRequest) -> AnySweVerifyResponse:
        return await self.forward_trial(request, "run", AnySweVerifyResponse, capture_tokens=self._run_captures(body))


if __name__ == "__main__":
    AnySweAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = AnySweAgent.run_webserver()
