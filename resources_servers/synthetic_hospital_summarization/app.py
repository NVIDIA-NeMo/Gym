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

"""Synthetic Hospital summarization resources server: a whole-patient summary scored by the findings it mentions.

This module wires the route. The scoring logic is in ``verification.py`` and the matcher in ``matcher.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from pydantic import ConfigDict

from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture
from resources_servers.synthetic_hospital_summarization.task_data import TaskData
from resources_servers.synthetic_hospital_summarization.verification import (
    EMPTY_ANSWER,
    aggregate_metrics,
    answer_text,
    key_metrics,
    new_rouge_scorer,
    parse_summary,
    score_summary,
)


_ROUGE_SCORER = new_rouge_scorer()


class SyntheticHospitalSummarizationResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class SyntheticHospitalSummarizationVerifyRequest(TaskData, BaseVerifyRequest):
    """A policy answer and the same task fields validated during preparation."""


class SyntheticHospitalSummarizationVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    gt_id: int
    evaluation_completed: bool = True
    finding_recall: float
    omission_rate: float
    findings_present: int
    findings_total: int
    rouge_l: float
    hallucination_rate: float
    summary_words: int
    summary: str
    answer_truncated: bool


class SyntheticHospitalSummarizationVerifier:
    async def verify(
        self, body: SyntheticHospitalSummarizationVerifyRequest
    ) -> SyntheticHospitalSummarizationVerifyResponse:
        """Score the summary by the must-include findings it mentions. An empty answer scores zero."""
        summary = parse_summary(answer_text(body.response))
        incomplete = body.response.incomplete_details
        scores = score_summary(
            _ROUGE_SCORER, summary, body.must_include_findings, body.reference_summary, body.ehr_text
        )
        empty = not summary.strip()
        return SyntheticHospitalSummarizationVerifyResponse(
            **(
                body.model_dump()
                | scores
                | {
                    "summary": summary,
                    "answer_truncated": incomplete is not None and incomplete.reason == "max_output_tokens",
                    "evaluation_completed": True,
                    "mask_sample": False,
                    "failure_kind": EMPTY_ANSWER if empty else None,
                    "failure_reason": "No final assistant answer" if empty else None,
                }
            )
        )


class SyntheticHospitalSummarizationResourcesServer(SyntheticHospitalSummarizationVerifier, SimpleResourcesServer):
    config: SyntheticHospitalSummarizationResourcesServerConfig

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """The share of empty answers; Gym's aggregate gives the mean of each row field."""
        return aggregate_metrics(tasks)

    def compute_repeat_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Report the same benchmark metrics for each repeat."""
        return aggregate_metrics(tasks)

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        """The mean finding recall, which the source reports as its finding-level score."""
        return key_metrics(agent_metrics)


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=SyntheticHospitalSummarizationVerifier,
    request_model=SyntheticHospitalSummarizationVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    SyntheticHospitalSummarizationResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = SyntheticHospitalSummarizationResourcesServer.run_webserver()  # noqa: F401
