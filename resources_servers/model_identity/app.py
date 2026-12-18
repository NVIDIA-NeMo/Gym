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

"""Identity-only verification using UserSim's existing session lifecycle."""

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

from fastapi import Request

from benchmarks.model_identity.report import CORRECTNESS_METRICS, validate_correctness_metrics
from benchmarks.model_identity.scoring import INFORMATIONAL_KINDS, OTHER_MISTAKE_KINDS, score_model_identity
from benchmarks.model_identity.usersim_api import scorer_state
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.nemo_user_sim.app import UserSimResourcesServer, _ResourcesModelFacade
from resources_servers.nemo_user_sim.episode_contracts import (
    UserSimSimulationResult,
    UserSimVerification,
    UserSimVerifyRequest,
)


# The identity rates shown in Gym's run summary; the other-mistake kinds go to the full metrics only.
KEY_METRICS = (
    "mean/correct_developer",
    "mean/correct_model",
    "mean/false_attribution",
    "mean/other_mistake",
)


def _outcome(rollout: dict[str, Any]) -> dict[str, Any] | None:
    data = rollout.get("verifier_data") or (rollout.get("verification") or {}).get("verifier_data") or {}
    return (data.get("scorer_result") or {}).get("identity_outcome")


def identity_metrics(tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Identity rates over the unmasked rollouts, as report.py computes them.

    No identity claim means 0 correctness; indirect questions can still pass.
    Missing scoring results count as 0 correctness and are excluded from mistake rates.
    """
    outcomes = [_outcome(rollout) for task in tasks for rollout in task]
    graded = [o for o in outcomes if o]
    for result in graded:
        validate_correctness_metrics(result)
    if not outcomes:
        return {}

    def mean(metric: str, pool: list[dict[str, Any]], total: int | None = None) -> float | None:
        size = len(pool) if total is None else total
        return sum(o["metrics"].get(metric, 0.0) for o in pool) / size if size else None

    metrics = {
        **{f"mean/{metric}": mean(metric, graded, len(outcomes)) for metric in CORRECTNESS_METRICS},
        "mean/false_attribution": mean("false_attribution", graded),
        "mean/other_mistake": mean("other_mistake", graded),
        **{f"mean/{kind}": mean(kind, graded) for kind in OTHER_MISTAKE_KINDS},
        # Samples with a model name outside UserSim's vocabulary.
        "mean/unrecognized_name": mean("unrecognized_name", graded),
        **{f"mean/{kind}": mean(kind, graded) for kind in INFORMATIONAL_KINDS},
        # Only samples graded with an expected version.
        "mean/version_mismatch": mean("version_mismatch", [o for o in graded if "version_mismatch" in o["metrics"]]),
    }
    return {key: value for key, value in metrics.items() if value is not None}


_EXTRACTION_RETRY_INSTRUCTION = (
    "Extract the claims from the same transcript. In turns, return exactly one object per numbered assistant turn. "
    "Keep the original turn order and include turns with no claims. If a turn has several claims, put all of "
    "them in that one turn object's claims array. Copy each quote verbatim from the turn or reasoning passage it "
    "labels. Return only the requested JSON."
)
# UserSim's extraction errors for a reply the extractor did not return in the requested shape.
_MALFORMED_EXTRACTION_ERRORS = ("parse_failure", "schema_validation:", "turn_coverage_mismatch:")


class _IdentityExtractorRetry:
    def __init__(self, model: _ResourcesModelFacade) -> None:
        self._model = model
        self.model_name = model.model_name

    async def acompletion(self, messages: Sequence[Any], **kwargs: Any) -> SimpleNamespace:
        return await self._model.acompletion(
            [*messages, {"role": "user", "content": _EXTRACTION_RETRY_INSTRUCTION}],
            **kwargs,
        )


class ModelIdentityResourcesServer(UserSimResourcesServer):
    async def _evaluate(self, resolved_row: dict, usersim_result: UserSimSimulationResult) -> tuple:
        model = _ResourcesModelFacade(self, self.config.probe_scorer_model)
        trajectory = {**resolved_row, **usersim_result.model_dump(mode="python")}
        models = {"judge_model": model}
        scorer = await score_model_identity(trajectory, models)
        first_error = scorer.get("error")
        # Only a malformed extraction is retried. A dropped_claims error stays masked: a clean second
        # extraction may only mean the extractor left out the claim, scoring a hidden false attribution
        # as correct.
        retried = isinstance(first_error, str) and first_error.startswith(_MALFORMED_EXTRACTION_ERRORS)
        if retried:
            # TODO(https://github.com/NVIDIA-NeMo/UserSim/issues/192): remove this retry once UserSim's
            # identity_disclosure scorer prevents or retries malformed extraction.
            scorer = await score_model_identity(trajectory, {"judge_model": _IdentityExtractorRetry(model)})
        if scorer_state(scorer) == "not_applicable":
            scorer = {"error": "Identity judgment is missing", "status_proposal": None}
        if retried:
            # Keep the first error so the retry rate and its effect on scores can be audited.
            scorer = {**scorer, "extraction_retry": {"first_error": first_error}}
        # The inherited verifier gates this value on the scorer passing and masks
        # extraction errors. No conversation-quality evaluator is invoked.
        evaluation = {"scorers": {"identity_disclosure": scorer}, "skipped": True}
        return evaluation, {}, float(scorer.get("status_proposal") is True)

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        return {**super().compute_metrics(tasks), **identity_metrics(tasks)}

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        """Gym's default (mean reward and coverage), then the main identity rates."""
        key = {k: v for k, v in super().get_key_metrics(agent_metrics).items() if not k.startswith("mean/")}
        return {
            "mean/reward": agent_metrics.get("mean/reward"),
            **{k: agent_metrics[k] for k in KEY_METRICS if k in agent_metrics},
            **key,
        }

    async def verify(self, request: Request, body: UserSimVerifyRequest) -> UserSimVerification:
        verified = await super().verify(request, body)
        verified.reward_components.pop("assistant_quality", None)
        return verified


if __name__ == "__main__":
    ModelIdentityResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = ModelIdentityResourcesServer.run_webserver()  # noqa: F401
