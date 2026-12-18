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

"""ACI-Bench resources server: an LLM jury rates a clinical note written from a doctor-patient dialogue.

This module wires the route, asks the judges and reports failures. The scoring logic is in ``verification.py``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar

from pydantic import ConfigDict, Field, model_validator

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
from resources_servers.aci_bench.task_data import TaskData
from resources_servers.aci_bench.verification import (
    EMPTY_ANSWER,
    aggregate_metrics,
    answer_text,
    empty_answer_scores,
    jury_prompt,
    key_metrics,
    new_rouge_scorer,
    parse_ratings,
    rouge_scores,
    score_grades,
    unscored,
)


class AciBenchResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    judges: list[ModelServerRef] = Field(min_length=1)
    judge_chat_completion_params: NeMoGymChatCompletionCreateParamsNonStreaming
    judge_endpoint_max_concurrency: int = Field(default=64, ge=1)
    judge_max_attempts: int = Field(default=3, ge=1)
    judge_timeout_seconds: float = Field(default=300, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_judges(self) -> "AciBenchResourcesServerConfig":
        """Each judge's ratings are reported under its name, so the names must differ."""
        names = [judge.name for judge in self.judges]
        if len(set(names)) != len(names):
            raise ValueError(f"Judge names must be unique, got {names}")
        return self


class AciBenchVerifyRequest(TaskData, BaseVerifyRequest):
    """A policy answer and the same task fields validated during preparation."""


class AciBenchVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    encounter_id: str
    evaluation_completed: bool = True
    jury_score: float | None
    jury_accuracy: float | None
    jury_completeness: float | None
    jury_clarity: float | None
    judge_scores: dict[str, float]
    grades: list[dict[str, Any]]
    rouge_1: float | None
    rouge_2: float | None
    rouge_l: float | None
    answer_chars: int
    answer_truncated: bool


class AciBenchResourcesServer(SimpleResourcesServer):
    config: AciBenchResourcesServerConfig

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._judge_endpoint_max_concurrency = asyncio.Semaphore(self.config.judge_endpoint_max_concurrency)
        self._rouge_scorer = new_rouge_scorer()

    async def verify(self, body: AciBenchVerifyRequest) -> AciBenchVerifyResponse:
        """Rate the note with the jury. An empty note takes the lowest rating; an unavailable judge masks the row."""
        answer = answer_text(body.response)
        incomplete = body.response.incomplete_details
        fields = body.model_dump(exclude={"_ng_failure_class", "_ng_failure_judge_error"}) | {
            "answer_chars": len(answer),
            "answer_truncated": incomplete is not None and incomplete.reason == "max_output_tokens",
        }
        if not answer.strip():
            return AciBenchVerifyResponse(
                **(
                    fields
                    | empty_answer_scores()
                    | {
                        "grades": [],
                        "evaluation_completed": True,
                        "mask_sample": False,
                        "failure_kind": EMPTY_ANSWER,
                        "failure_reason": "No final assistant answer",
                    }
                )
            )
        prompt = jury_prompt(body.dialogue, answer, body.reference_note)

        async def grade() -> AciBenchVerifyResponse:
            # One judge after another: Gym binds each parsed verdict to the judge call made just before it.
            grades = [await self._ask_judge(judge, prompt) for judge in self.config.judges]
            return AciBenchVerifyResponse(
                **(
                    fields
                    | score_grades(grades)
                    | rouge_scores(self._rouge_scorer, answer, body.reference_note)
                    | {
                        "grades": grades,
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
            # A reply that stayed unusable and a local timeout raise a plain JudgeError, which names no failure event.
            # Judge-only recovery admits a saved failure by its event's ID, so give it the same typed event an HTTP
            # failure already has; a failure that is already typed is reported as it is.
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
            return AciBenchVerifyResponse(
                **(
                    fields
                    | unscored()
                    | {
                        "grades": [],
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

    async def _ask_judge(self, judge: ModelServerRef, prompt: str) -> dict[str, Any]:
        judge_params = self.config.judge_chat_completion_params.model_copy(deep=True)
        judge_params.messages = [{"role": "user", "content": prompt}]

        for attempt in range(self.config.judge_max_attempts):
            try:
                async with self._judge_endpoint_max_concurrency:
                    async with asyncio.timeout(self.config.judge_timeout_seconds):
                        judge_response = await call_judge(
                            self.server_client,
                            server_name=judge.name,
                            url_path="/v1/chat/completions",
                            json=judge_params,
                            response_model=NeMoGymChatCompletion,
                        )
            except TimeoutError as error:
                raise JudgeError(f"ACI-Bench judge {judge.name} exceeded its timeout") from error

            try:
                content = judge_response.choices[0].message.content
                ratings = parse_ratings(content if isinstance(content, str) else "")
            except (ValueError, IndexError) as error:
                record_rejected_judge_reply()
                if attempt + 1 == self.config.judge_max_attempts:
                    raise JudgeError(
                        f"ACI-Bench judge {judge.name} returned unusable ratings after bounded retries"
                    ) from error
                continue
            record_parsed_judge_verdict()
            return {
                "judge": judge.name,
                "model": judge_response.model,
                **ratings,
                "judgement_id": judge_response.id,
                "usage": judge_response.usage.model_dump() if judge_response.usage is not None else None,
            }
        raise AssertionError("judge_max_attempts must be positive")

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Each judge's mean rating and the share of empty answers; Gym's aggregate gives the mean of each row field."""
        return aggregate_metrics(tasks)

    def compute_repeat_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Report the same benchmark metrics for each repeat."""
        return aggregate_metrics(tasks)

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        """The mean jury score on its 1-5 scale and the mean of each criterion."""
        return key_metrics(agent_metrics)


def _fixture_server() -> AciBenchResourcesServer:
    from resources_servers.aci_bench.tests.fixture_support import fixture_server

    return fixture_server()


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=_fixture_server,
    request_model=AciBenchVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    AciBenchResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = AciBenchResourcesServer.run_webserver()  # noqa: F401
