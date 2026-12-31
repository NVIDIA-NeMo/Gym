# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reward projection shared by SaaS verification tests and the resources server."""

import hashlib

from nemo_gym.core import JUDGE_FAILED, OutcomeAction, maybe_rollout_id_from_run_body
from responses_api_agents.saas_bench_agent.app import SaasBenchResults
from responses_api_agents.saas_bench_agent.v11_runtime import PUBLIC_VERSION


class SaasV11Results(SaasBenchResults):
    def _response(self, body, result):
        projected = dict(result)
        if self.config.purpose == "grpo" and result.get("training_judge_pending"):
            judgment = result.get("llm_judgment")
            if judgment and not judgment["mask_sample"]:
                projected.update(
                    mask_sample=False,
                    failure_kind=None,
                    verify={
                        "status": "PASS" if judgment["reward"] == 1 else "FAIL",
                        "score": judgment["reward"],
                        "reward_source": "llm_judge",
                    },
                )
        response = super()._response(body, projected, response=body.response)
        response.harness_version = PUBLIC_VERSION
        if response.model_extra is not None:
            response.model_extra.pop("ng_trajectory", None)
        if self.config.purpose != "grpo" or not result.get("training_judge_pending"):
            return response
        terminal = response.response.id
        rollout_id = maybe_rollout_id_from_run_body(body)
        response.native_metrics = {}
        response.native_diagnostics = {}
        judgment = result.get("llm_judgment")
        if not judgment or judgment.get("mask_sample", True):
            response.reward = 0.0
            response.mask_sample = True
            response.verify_status = "JUDGE_ERROR"
            response.failure_kind = JUDGE_FAILED
            response.failure_reason = (judgment or {}).get("failure_reason", "LLM judgment unavailable")
            response.failure_outcome_action = OutcomeAction.FAIL
            response.failure_outcome_attribution = "evaluation"
        else:
            reward = float(judgment["reward"])
            if not 0 <= reward <= 1:
                raise ValueError("LLM reward must be finite and in [0, 1]")
            response.reward = reward
            response.mask_sample = False
            response.verify_status = "JUDGED"
            response.failure_kind = None
            response.failure_reason = None
            response.failure_outcome_action = None
            response.failure_outcome_attribution = None
            response.native_metrics = {"weighted_score": reward, "execution": 1.0}
            response.native_diagnostics = {
                "task_id": body.verifier_metadata["task_id"],
                "source_sha256": body.verifier_metadata["source_sha256"],
                "rollout_id": rollout_id,
                "verifier": {"reward_source": "llm_judge", "judgment": judgment},
                "graded_response_id": terminal,
                "graded_response_sha256": hashlib.sha256(response.response.model_dump_json().encode()).hexdigest(),
            }
        return response
