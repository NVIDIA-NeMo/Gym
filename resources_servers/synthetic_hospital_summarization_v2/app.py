# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic Hospital summarization v2 resources server: unhinted, length-capped semantic + polarity-aware grading.

This module wires the route, calls the judge, and reports failures. Parsing, capping, prompt assembly, and scoring
logic live in ``verification.py``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar

from aiohttp import ClientTimeout
from pydantic import ConfigDict, Field

from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    FailureBoundary,
    FailureReportRow,
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NgFailureEvent,
    report_for_current_request,
)
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
    observe_llm_judge_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import (
    JUDGE_FAILURES,
    JudgeError,
    VerifierFixture,
    call_judge,
    is_judge_failure,
    record_parsed_judge_verdict,
    record_rejected_judge_reply,
)
from resources_servers.synthetic_hospital_summarization_v2.task_data import TaskData, finding_names
from resources_servers.synthetic_hospital_summarization_v2.verification import (
    DEFAULT_MAX_SENTENCES,
    DEFAULT_MAX_WORDS,
    EMPTY_ANSWER,
    aggregate_metrics,
    answer_text,
    cap_summary,
    empty_answer_scores,
    judge_prompt,
    key_metrics,
    new_rouge_scorer,
    parse_classifications,
    parse_summary,
    score_classifications,
    unscored,
)


class SyntheticHospitalSummarizationV2ResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    judge: ModelServerRef
    judge_chat_completion_params: NeMoGymChatCompletionCreateParamsNonStreaming
    judge_endpoint_max_concurrency: int = Field(default=64, ge=1)
    judge_max_attempts: int = Field(default=3, ge=1)
    judge_timeout_seconds: float = Field(default=300, gt=0, allow_inf_nan=False)
    max_sentences: int = Field(default=DEFAULT_MAX_SENTENCES, ge=1)
    max_words: int = Field(default=DEFAULT_MAX_WORDS, ge=1)


class SyntheticHospitalSummarizationV2VerifyRequest(TaskData, BaseVerifyRequest):
    """A policy answer and the same unhinted task fields validated during preparation."""


class SyntheticHospitalSummarizationV2VerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    gt_id: int
    evaluation_completed: bool = True
    semantic_recall: float | None
    omission_rate: float | None
    supported_rate: float | None
    opposite_polarity_rate: float | None
    not_documented_rate: float | None
    missing_rate: float | None
    findings_supported: int | None
    findings_opposite_polarity: int | None
    findings_not_documented: int | None
    findings_missing: int | None
    findings_total: int
    finding_labels: list[dict[str, Any]]
    semantic_recall_per_100_words: float | None
    rouge_l: float | None
    hallucination_rate: float | None
    summary: str
    capped_summary: str
    summary_words: int
    summary_sentences: int
    capped_words: int
    capped_sentences: int
    sentence_cap_exceeded: bool
    word_cap_exceeded: bool
    cap_exceeded: bool
    answer_truncated: bool
    judge_model: str | None = None
    judgement_id: str | None = None
    judge_usage: dict[str, Any] | None = None


class SyntheticHospitalSummarizationV2ResourcesServer(SimpleResourcesServer):
    config: SyntheticHospitalSummarizationV2ResourcesServerConfig

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._judge_endpoint_max_concurrency = asyncio.Semaphore(self.config.judge_endpoint_max_concurrency)
        self._rouge_scorer = new_rouge_scorer()

    async def verify(
        self, body: SyntheticHospitalSummarizationV2VerifyRequest
    ) -> SyntheticHospitalSummarizationV2VerifyResponse:
        """Cap the summary to max_sentences/max_words and grade each must-include finding with the 4-way judge."""
        summary = parse_summary(answer_text(body.response))
        capped_info = cap_summary(
            summary,
            max_sentences=self.config.max_sentences,
            max_words=self.config.max_words,
        )
        findings = finding_names(body.must_include_findings)
        incomplete = body.response.incomplete_details
        fields = (
            body.model_dump(
                exclude={"_ng_failure_class", "_ng_failure_judge_error", "_ng_failure_id", "_ng_failure_events"}
            )
            | capped_info
            | {
                "summary": summary,
                "answer_truncated": incomplete is not None and incomplete.reason == "max_output_tokens",
            }
        )
        if not capped_info["capped_summary"]:
            return SyntheticHospitalSummarizationV2VerifyResponse(
                **(
                    fields
                    | empty_answer_scores(findings)
                    | {
                        "judge_model": None,
                        "judgement_id": None,
                        "judge_usage": None,
                        "evaluation_completed": True,
                        "mask_sample": False,
                        "failure_kind": EMPTY_ANSWER,
                        "failure_reason": "No final assistant answer",
                    }
                )
            )

        prompt = judge_prompt(capped_info["capped_summary"], findings)

        async def grade() -> SyntheticHospitalSummarizationV2VerifyResponse:
            verdict = await self._ask_judge(prompt, len(findings))
            scores = score_classifications(
                self._rouge_scorer,
                capped_info,
                findings,
                verdict["labels"],
                body.reference_summary,
                body.ehr_text,
            )
            return SyntheticHospitalSummarizationV2VerifyResponse(
                **(
                    fields
                    | scores
                    | {
                        "judge_model": verdict["model"],
                        "judgement_id": verdict["judgement_id"],
                        "judge_usage": verdict["usage"],
                        "evaluation_completed": True,
                        "mask_sample": False,
                        "failure_kind": None,
                        "failure_reason": None,
                    }
                )
            )

        try:
            return await observe_llm_judge_grading(grade)
        except JUDGE_FAILURES as error:
            if not is_judge_failure(error):
                raise
            reason = str(error)[:2000]
            failure = error
            if isinstance(error, JudgeError):
                failure = NgFailureEvent(
                    boundary=FailureBoundary.RESOURCES_SERVER,
                    failure_kind="judge_failed",
                    failure_reason=reason,
                    operation="judge.verify",
                    stage="verification",
                )
                failure.__cause__ = error
            return SyntheticHospitalSummarizationV2VerifyResponse(
                **(
                    fields
                    | unscored(findings)
                    | {
                        "judge_model": None,
                        "judgement_id": None,
                        "judge_usage": None,
                        "evaluation_completed": False,
                        "mask_sample": True,
                        "failure_kind": "judge_failed",
                        "failure_reason": reason,
                        "_ng_failure_class": "judge_failed",
                        "_ng_failure_judge_error": reason,
                    }
                    | FailureReportRow.fields(report_for_current_request(failure))
                )
            )

    async def _ask_judge(self, prompt: str, expected_n: int) -> dict[str, Any]:
        judge_params = self.config.judge_chat_completion_params.model_copy(deep=True)
        judge_params.messages = [{"role": "user", "content": prompt}]

        for attempt in range(self.config.judge_max_attempts):
            try:
                async with self._judge_endpoint_max_concurrency:
                    async with asyncio.timeout(self.config.judge_timeout_seconds):
                        judge_response = await call_judge(
                            self.server_client,
                            server_name=self.config.judge.name,
                            url_path="/v1/chat/completions",
                            json=judge_params,
                            response_model=NeMoGymChatCompletion,
                            timeout=ClientTimeout(total=self.config.judge_timeout_seconds),
                        )
            except TimeoutError as error:
                raise JudgeError(
                    f"Synthetic Hospital v2 judge {self.config.judge.name} exceeded its timeout"
                ) from error

            try:
                content = judge_response.choices[0].message.content
                labels = parse_classifications(content if isinstance(content, str) else "", expected_n)
            except (ValueError, IndexError) as error:
                record_rejected_judge_reply()
                if attempt + 1 == self.config.judge_max_attempts:
                    raise JudgeError(
                        f"Synthetic Hospital v2 judge {self.config.judge.name} returned unusable labels "
                        "after bounded retries"
                    ) from error
                continue
            record_parsed_judge_verdict()
            return {
                "labels": labels,
                "model": judge_response.model,
                "judgement_id": judge_response.id,
                "usage": judge_response.usage.model_dump() if judge_response.usage is not None else None,
            }
        raise AssertionError("judge_max_attempts must be positive")

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Report empty_answer_rate over unmasked rows; Gym averages row fields and tracks masked coverage."""
        return aggregate_metrics(tasks)

    def compute_repeat_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Report the same benchmark metrics for each repeat."""
        return aggregate_metrics(tasks)

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        """Mean semantic recall, 4-way label rates, and length-cap exceedance rate."""
        return key_metrics(agent_metrics)


def _fixture_server() -> SyntheticHospitalSummarizationV2ResourcesServer:
    from resources_servers.synthetic_hospital_summarization_v2.tests.fixture_support import fixture_server

    return fixture_server()


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=_fixture_server,
    request_model=SyntheticHospitalSummarizationV2VerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    SyntheticHospitalSummarizationV2ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = SyntheticHospitalSummarizationV2ResourcesServer.run_webserver()  # noqa: F401
