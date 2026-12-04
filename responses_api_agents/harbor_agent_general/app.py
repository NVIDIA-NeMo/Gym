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
from nemo_gym.metrics import compute_pass_majority_metrics
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.harbor_agent_general.config import GYM_ROOT as GYM_ROOT
from responses_api_agents.harbor_agent_general.config import HarborAgentConfig as HarborAgentConfig
from responses_api_agents.harbor_agent_general.models import HarborRunRequest, HarborVerifyResponse


class HarborAgent(WorkspaceTrialAgent):
    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        logging.getLogger(__name__).warning(
            "responses_api_agents/harbor_agent_general is deprecated. Existing configurations use an Environment Server "
            "automatically and no action is needed. New deployments can use environment_servers/harbor."
        )

    def rollout_id_from_run(self, body: Any) -> str | None:
        if isinstance(body, HarborRunRequest):
            # The Harbor schema declares Python field names for Gym's wire aliases.
            body = body.model_dump(by_alias=True) | {"_ng_rollout_id": body.capture_rollout_id}
        return super().rollout_id_from_run(body)

    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming) -> NeMoGymResponse:
        raise NotImplementedError("Harbor executes a complete trial through /run")

    @staticmethod
    def _score_fn(rollout: dict) -> dict[str, float]:
        reward = rollout.get("reward")
        ## A row without one is not a zero: it is a rollout nobody scored.
        return {} if reward is None else {"accuracy": reward}

    def compute_metrics(self, tasks: list[list[dict]]) -> dict:
        """pass@k over whatever the task's verifier returned.

        A benchmark scoring 0/1 gets the combinatorial estimator, a continuous one gets
        max-of-k; `compute_pass_majority_metrics` decides per task. `answer_key` is left unset
        because Harbor reports a score, not an extracted answer, so majority@k has nothing to
        take a majority of. As in that helper, a task with fewer than k scored trials is left out
        of pass@k. A failed trial goes to the sidecar as `harbor_failed`, so list that class in
        `count_failure_classes_as_zero`, and set `count_missing_rollouts_as_zero` for trials that
        left no row, to keep every task at every k.
        """
        metrics, _, _, _ = compute_pass_majority_metrics(tasks, score_fn=self._score_fn)
        return metrics

    async def run(self, request: Request, body: HarborRunRequest) -> HarborVerifyResponse:
        return await self.forward_trial(request, "run", HarborVerifyResponse, capture_tokens=self._run_captures(body))


if __name__ == "__main__":
    HarborAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = HarborAgent.run_webserver()
