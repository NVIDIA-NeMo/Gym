# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public SaaS Bench trial and grading metrics routes."""

from fastapi import Request, Response

from nemo_gym.agents.workspace_trial import WorkspaceTrialAgent
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.saas_bench_agent.schemas import (
    SaasBenchMetrics,
    SaasBenchRunRequest,
    SaasBenchVerifyResponse,
)


class SaasBenchAgent(SaasBenchMetrics, WorkspaceTrialAgent):
    ray_enabled = False

    async def run(self, request: Request, response: Response, body: SaasBenchRunRequest) -> SaasBenchVerifyResponse:
        return await self.forward_trial(
            request, "run", SaasBenchVerifyResponse, capture_tokens=self._run_captures(body), response=response
        )


if __name__ == "__main__":
    SaasBenchAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = SaasBenchAgent.run_webserver()
