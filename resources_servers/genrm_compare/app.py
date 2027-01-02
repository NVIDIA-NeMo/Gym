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

"""
GenRM Pairwise Comparison Resources Server.

Compares multiple candidate responses using a GenRM model via pairwise comparisons.
The GenRM model expects OpenAI-format messages with special roles 'response_1' and 'response_2'.

Input:
- conversation_history: List of user/assistant messages
- response_objs: List of N candidate Response API objects to compare

Output:
- Per-response rewards after pairwise aggregation
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from contextvars import Context
from dataclasses import dataclass, field
from functools import lru_cache
from math import isfinite
from typing import Any, ClassVar, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import orjson
from aiohttp import ClientConnectionError, ClientPayloadError, ClientResponseError
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, JsonValue, PrivateAttr, field_validator, model_validator

from nemo_gym.client import SESSION_ID_KEY, get_response_json, raise_for_status
from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME, ModelServerRef
from nemo_gym.core import (
    FailureReport,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    RequestFailureLog,
    failure_report_for,
    rebuild_failure,
)
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.verification import JUDGE_FAILURES, JudgeError, is_judge_failure
from resources_servers.genrm_compare.utils import (
    GenRMOutputParseError,
    aggregate_scores,
    extract_from_response_obj,
    extract_output_text,
    generate_comparison_pairs,
    get_prompt_key_from_input,
    parse_genrm_output,
)


logger = logging.getLogger(__name__)

# Tuple layout: selected (score_1, score_2, ranking), overall (score_1, score_2, ranking),
# token metrics (input_tokens, output_tokens, max_output_tokens_hit), and failure flags
# (overall_parse_failed, rubric_parse_failed).
ComparisonResult = Tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
]
# A comparison whose judge gave no usable answer keeps its JudgeError in its result's place.
ComparisonOutcome = Union[ComparisonResult, JudgeError]
VerifyResult = Dict[str, Any]
ConversationContent = str | List[Dict[str, Any]]
LengthPenaltyCoefficients = Tuple[float, float]  # Answer, reasoning.


def _output_budget_exhausted(raw_response: Any) -> bool:
    """True if a Responses API object was cut off by ``max_output_tokens``.

    The model spent its whole output budget (typically on reasoning) and never emitted a
    verdict: ``status="incomplete"`` with ``incomplete_details.reason="max_output_tokens"``.
    Gym's chat->Responses conversion produces this for ``finish_reason="length"``; hosted
    Responses API backends emit it natively.
    """
    if not isinstance(raw_response, dict) or raw_response.get("status") != "incomplete":
        return False
    details = raw_response.get("incomplete_details") or {}
    return isinstance(details, dict) and details.get("reason") == "max_output_tokens"


GROUP_ID_KEY_NAME = "_ng_group_id"
GROUP_ATTEMPT_KEY_NAME = "_ng_group_attempt"


@lru_cache(maxsize=1)
def _warn_legacy_attempt() -> None:
    logger.warning("GenRM group attempt omitted; treating legacy requests as group attempt zero")


def _contains_non_finite(value: object) -> bool:
    """Check an acyclic JSON payload for NaN or infinities without walking numeric arrays in Python."""
    pending = [value]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple)):
            try:
                # Training token/log-probability arrays are large; sum checks them in C.
                # Overflow may conservatively select the compatible JSON fallback too.
                if not isfinite(sum(value, 0.0)):
                    return True
            except (TypeError, OverflowError):
                pending.extend(value)
        elif isinstance(value, float) and not isfinite(value):
            return True
    return False


class CohortEvaluationError(RuntimeError):
    """A failed cohort attempt; replacement policy belongs to the caller."""


# How _response_digest serializes a response before hashing it. A checkpoint saves each digest with its scheme, so a
# change to that serialization needs a new name here; a restore refuses saved state under a scheme it cannot compare.
RESPONSE_DIGEST_SCHEME = "orjson-sorted-sha256"
# The previous serialization. Members restored from checkpoints that saved it are still compared under it.
PREVIOUS_RESPONSE_DIGEST_SCHEME = "json-ascii-sha256"
ResponseDigestScheme = Literal["orjson-sorted-sha256", "json-ascii-sha256"]


@dataclass
class _CohortMember:
    """One authoritative response for a logical rollout slot."""

    # Scoring text only; the caller's full response is echoed from its own request.
    response_obj: Optional[Dict[str, Any]]
    response_digest: str
    waiters: List[asyncio.Future[VerifyResult]] = field(default_factory=list)
    # A restored member keeps the scheme its digest was saved under, through replays and later checkpoints.
    response_digest_scheme: ResponseDigestScheme = RESPONSE_DIGEST_SCHEME


@dataclass(frozen=True)
class _MemberFailure:
    """Why one member of a completed cohort was masked alone."""

    reason: str
    # The cause's id in the cohort's ``failure_report``, when the failed comparison had a Gym failure as its cause.
    failure_id: Optional[str] = None


@dataclass
class _CohortState:
    """Process-local state for one prompt cohort."""

    prompt_digest: str
    key: str
    group_id: Optional[str] = None
    group_attempt: int = 0
    # Scoring inputs shared by every member, kept from the first arrival until the cohort finishes.
    # The prompt digest and cohort key cover all of them, so later members cannot disagree.
    conversation_history: List[Dict[str, ConversationContent]] = field(default_factory=list)
    principle: Optional[str] = None
    expected_rubric_ids: Optional[Tuple[int, ...]] = None
    baseline_response: Optional[str] = None
    members: Dict[int, _CohortMember] = field(default_factory=dict)
    phase: Literal["collecting", "evaluating", "completed", "failed"] = "collecting"
    results: Dict[int, VerifyResult] = field(default_factory=dict)
    # In a completed cohort, the members masked alone because a comparison of theirs failed.
    member_failures: Dict[int, _MemberFailure] = field(default_factory=dict)
    failure: Optional[str] = None
    failure_report: FailureReport = field(default_factory=FailureReport)
    failure_log: Optional[RequestFailureLog] = field(default=None, repr=False)
    failure_kind: Literal["cohort", "judge"] = "cohort"
    terminal_at: Optional[float] = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    collection_timeout_task: Optional[asyncio.Task[None]] = None
    evaluation_task: Optional[asyncio.Task[None]] = None
    # With checkpointing on, the resources sessions recorded as this cohort's members, and of those a restore
    # installed, the ones whose member has not replayed yet. Both end with the cohort.
    member_sessions: set[str] = field(default_factory=set)
    unreplayed_sessions: set[str] = field(default_factory=set)


class _CompletedMemberState(BaseModel):
    """One session's checkpointed share of a finished cohort: the reward or judge failure its member was given."""

    model_config = ConfigDict(extra="forbid")

    cohort_key: str
    prompt_digest: str
    group_id: str
    group_attempt: int = Field(ge=0)
    rollout_index: int = Field(ge=0)
    response_digest: str
    response_digest_scheme: ResponseDigestScheme
    # Exactly one of these: a completed cohort's reward, or a judge failure, which the caller records as a masked row.
    result: Optional[Dict[str, Any]] = None
    judge_failure: Optional[str] = None
    # One of this member's comparisons failed, so it was masked, but its cohort completed.
    masked_alone: bool = False
    failure_report: Optional[FailureReport] = None

    @model_validator(mode="after")
    def _one_outcome(self) -> "_CompletedMemberState":
        if (self.result is None) == (self.judge_failure is None):
            raise ValueError("a saved GenRM member needs exactly one of result and judge_failure")
        if self.masked_alone and self.judge_failure is None:
            raise ValueError("a GenRM member masked alone needs its judge_failure")
        if self.result is not None and self.failure_report is not None and self.failure_report.failure_id is not None:
            raise ValueError("a completed GenRM member cannot select a failure")
        return self


@dataclass
class _GroupAttemptWatermark:
    """Newest physical attempt observed for one logical prompt group."""

    latest_attempt: int
    prompt_digest: str
    # Fixed-baseline and rubric cohorts extend the group key, so keep the exact key of the latest attempt.
    cohort_key: str


class GenRMCompareConfig(BaseResourcesServerConfig):
    """Configuration for the GenRM compare server.

    Attributes:
        genrm_model_server: Target GenRM model server (default: genrm_model from config)
        genrm_responses_create_params: Base create params for GenRM calls
        comparison_mode: Compare rollouts to each other or to a fixed baseline
        comparison_strategy: "all_pairs" or "circular"
        num_judges_per_comparison: Number of judge passes per pair (majority voting)
        aggregator_method: Method for aggregating scores
        score_source: "overall" or "rubric_mean"
        reasoning_bonus: Bonus for shortest reasoning content among top performers
        answer_bonus: Bonus for shortest answer among top performers
        top_percentile: Percentile threshold for applying bonuses
        group_reasoning_length_penalty_coeff: Coefficient for reasoning length penalty
        group_answer_length_penalty_coeff: Coefficient for answer length penalty
        group_style_penalty_coeff: Coefficient for style density penalty
        default_score: Default neutral score when parsing fails
        default_ranking: Default neutral ranking when parsing fails
        debug_logging: Enable verbose logging for debugging
        genrm_parse_retries: Shared retry budget for parse failures and HTTP 408, 429, or 5xx
        genrm_parse_retry_sleep_s: Sleep duration between retry attempts
        cohort_collection_timeout_s: Deadline to collect every logical rollout index
        cohort_evaluation_timeout_s: Separate deadline for all comparisons and aggregation
        judge_request_timeout_s: Deadline for each judge HTTP request, including transport retries
        cohort_result_ttl_s: Optional retention time for results and finished-group attempt records
        max_terminal_cohorts: Count limit applied separately to results and finished-group attempt records
        use_principle: Enable principle-based comparison
        default_principle: Default principle when none provided in request
        default_rubric_ids: Expected IDs for the judge's built-in rubric when use_principle is false.
    """

    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED

    name: str = "genrm_compare"
    genrm_model_server: ModelServerRef  # Default: genrm_model (see config)
    genrm_responses_create_params: NeMoGymResponseCreateParamsNonStreaming

    # Verification waits for this many rollouts in either comparison mode.
    # A singleton rollout_cohort returns default_score; fixed_baseline still calls the judge.
    num_rollouts_per_prompt: int = Field(default=1, ge=1)
    cohort_collection_timeout_s: float = Field(default=1800.0, gt=0, allow_inf_nan=False)
    cohort_evaluation_timeout_s: float = Field(default=1800.0, gt=0, allow_inf_nan=False)
    judge_request_timeout_s: float = Field(default=1800.0, gt=0, allow_inf_nan=False)
    cohort_result_ttl_s: Optional[float] = Field(default=3600.0, gt=0, allow_inf_nan=False)
    max_terminal_cohorts: int = Field(default=4096, gt=0)

    # Comparison strategy
    comparison_mode: Literal["rollout_cohort", "fixed_baseline"] = "rollout_cohort"
    comparison_strategy: Literal["all_pairs", "circular"] = "circular"  # "all_pairs" or "circular"
    num_judges_per_comparison: int = Field(default=1, ge=1)

    # Principle-based GenRM settings
    use_principle: bool = False
    default_principle: str = (
        "Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants "
        "to the user prompt. Begin your evaluation by generating your own answer to the prompt. You must provide "
        "your answer before judging any answers. When evaluating the assistants' answers, compare both assistants' "
        "answers with your answer. You must identify and correct any mistakes or inaccurate information. Then "
        "consider if the assistant's answers are helpful, relevant, and concise. Helpful means the answer correctly "
        "responds to the prompt or follows the instructions. Note when user prompt has any ambiguity or more than "
        "one interpretation, it is more helpful and appropriate to ask for clarifications or more information from "
        "the user than providing an answer based on assumptions. Relevant means all parts of the response closely "
        "connect or are appropriate to what is being asked. Concise means the response is clear and not verbose or "
        "excessive. Then consider the creativity and novelty of the assistant's answers when needed. Finally, "
        "identify any missing important information in the assistants' answers that would be beneficial to include "
        "when responding to the user prompt."
    )

    default_rubric_ids: Optional[Tuple[int, ...]] = Field(default=None, min_length=1)

    # Aggregator settings (only "simple_tiebreaker" is currently implemented)
    aggregator_method: str = "simple_tiebreaker"
    score_source: Literal["overall", "rubric_mean"] = "overall"

    # Length bonus config (only for simple_tiebreaker)
    reasoning_bonus: float = 0.0
    answer_bonus: float = 0.0
    top_percentile: float = 0.2
    group_reasoning_length_penalty_coeff: float = 0.0
    group_answer_length_penalty_coeff: float = 0.0
    group_style_penalty_coeff: float = 0.0

    # Default neutral scores when parsing fails
    default_score: float = 3.0
    default_ranking: float = 3.5

    # Debug logging
    debug_logging: bool = False

    # Shared retry budget for parse failures and transient judge HTTP errors
    genrm_parse_retries: int = 3
    genrm_parse_retry_sleep_s: float = 0.2

    @field_validator("default_rubric_ids")
    @classmethod
    def _canonicalize_default_rubric_ids(cls, value: Optional[Tuple[int, ...]]) -> Optional[Tuple[int, ...]]:
        return tuple(sorted(set(value))) if value is not None else None

    @model_validator(mode="after")
    def _validate_cohort_workers(self):
        if (self.comparison_mode == "fixed_baseline" or self.num_rollouts_per_prompt > 1) and (
            self.num_workers or 1
        ) > 1:
            raise ValueError("GenRM cohort verification requires one HTTP worker because group state is process-local")
        return self


class GenRMCompareVerifyRequest(BaseVerifyRequest):
    """Verify request with optional principle for cohort-based GenRM comparison."""

    model_config = ConfigDict(extra="allow", populate_by_name=True, serialize_by_alias=True)

    principle: Optional[str] = None  # Principle for principle-based GenRM; forwarded by agent when provided
    expected_rubric_ids: Optional[Tuple[int, ...]] = None
    task_index: Optional[int] = Field(default=None, alias=TASK_INDEX_KEY_NAME)
    group_id: Optional[str] = Field(default=None, alias=GROUP_ID_KEY_NAME)
    group_attempt: int = Field(default=0, alias=GROUP_ATTEMPT_KEY_NAME, ge=0)
    rollout_index: Optional[int] = Field(default=None, alias=ROLLOUT_INDEX_KEY_NAME)
    prompt_id: Optional[str] = None  # Optional stable prompt identifier from the caller
    group_answer_length_penalty_coeff: Optional[float] = Field(
        default=None, ge=0, allow_inf_nan=False, exclude_if=lambda value: value is None
    )
    group_reasoning_length_penalty_coeff: Optional[float] = Field(
        default=None, ge=0, allow_inf_nan=False, exclude_if=lambda value: value is None
    )

    @field_validator("expected_rubric_ids")
    @classmethod
    def _canonicalize_rubric_ids(cls, value: Optional[Tuple[int, ...]]) -> Optional[Tuple[int, ...]]:
        """Rubric contracts are sets; ordering must not split cohorts or replay keys."""
        return tuple(sorted(set(value))) if value is not None else None

    @model_validator(mode="before")
    @classmethod
    def _warn_on_legacy_group_identity(cls, data: Any) -> Any:
        """Treat an omitted group attempt as zero during client migration."""
        if not isinstance(data, dict):
            return data
        group_id = data.get(GROUP_ID_KEY_NAME, data.get("group_id"))
        has_group_attempt = GROUP_ATTEMPT_KEY_NAME in data or "group_attempt" in data
        if group_id is not None and not has_group_attempt:
            _warn_legacy_attempt()
        return data


class GenRMCompareVerifyResponse(BaseVerifyResponse):
    """Verification response that echoes logical cohort coordinates."""

    model_config = ConfigDict(populate_by_name=True)

    group_id: Optional[str] = Field(default=None, alias=GROUP_ID_KEY_NAME)
    group_attempt: int = Field(alias=GROUP_ATTEMPT_KEY_NAME, ge=0)
    rollout_index: Optional[int] = Field(default=None, alias=ROLLOUT_INDEX_KEY_NAME)
    reasoning_text: str
    answer_text: str
    reward_score_raw: float
    # Rubric aggregate including the tiebreaker, before length/style adjustments.
    # None outside rubric_mean mode or if any comparison for this rollout failed rubric parsing.
    reward_rubric_aggregate_valid: Optional[float] = None
    reward_overall_score_raw: float
    reward_overall_score: float
    reward_length_adjustment: float
    group_answer_length_penalty_coeff: Optional[float] = Field(default=None, exclude_if=lambda value: value is None)
    group_reasoning_length_penalty_coeff: Optional[float] = Field(default=None, exclude_if=lambda value: value is None)
    genrm_parse_failure_rate_per_group: float = 0.0
    genrm_rubric_parse_failure_rate_per_group: float = 0.0
    genrm_failed_comparison_rate_per_group: float = 0.0
    genrm_masked_rollout_rate_per_group: float = 0.0
    genrm_input_tokens_per_comparison_mean: Optional[float] = None
    genrm_input_tokens_per_comparison_p50: Optional[float] = None
    genrm_input_tokens_per_comparison_p95: Optional[float] = None
    genrm_output_tokens_per_comparison_mean: Optional[float] = None
    genrm_output_tokens_per_comparison_p50: Optional[float] = None
    genrm_output_tokens_per_comparison_p95: Optional[float] = None
    genrm_output_tokens_total_per_group: Optional[float] = None
    genrm_max_output_tokens_hit_rate_per_group: Optional[float] = None


class GenRMCompareRequest(BaseModel):
    """Request payload for GenRM pairwise comparison."""

    conversation_history: List[Dict[str, str]]  # User/assistant messages before the responses
    response_objs: List[Dict[str, Any]]  # Raw Response API objects from policy model
    principle: Optional[str] = None  # Principle for principle-based GenRM (e.g., "The response should be helpful")
    expected_rubric_ids: Optional[Tuple[int, ...]] = None


class GenRMCompareResponse(BaseModel):
    """Response payload with per-response rewards."""

    rewards: List[float]  # One reward per response, in same order as input
    comparison_results: Optional[List[Dict[str, Any]]] = None  # Detailed pairwise results
    metrics: Optional[Dict[str, float]] = None  # Aggregation metrics


def _input_to_conversation_history(input_messages: Any) -> List[Dict[str, ConversationContent]]:
    """Convert Response API input messages to conversation_history list of {role, content}."""
    if isinstance(input_messages, str):
        return [{"role": "user", "content": input_messages}]
    out = []
    for item in input_messages or []:
        item = item.model_dump(mode="json") if hasattr(item, "model_dump") else item
        if not isinstance(item, dict) or item.get("type", "message") != "message":
            continue
        role = item.get("role", "user")
        content = item.get("content") or ""
        if isinstance(content, list):
            parts = [part for part in content if isinstance(part, dict)]
            # Chat Completions judges accept image and video parts on user turns.
            if role == "user" and any(part.get("type") in ("input_image", "input_video") for part in parts):
                content = [
                    {"type": "input_text", "text": part.get("text", "")} if part["type"] == "output_text" else part
                    for part in parts
                    if part.get("type") in ("input_text", "output_text", "input_image", "input_video")
                ]
            else:
                content = "".join(
                    part.get("text", "") for part in parts if part.get("type") in ("input_text", "output_text")
                )
        else:
            content = str(content)
        out.append({"role": role, "content": content})
    return out


class GenRMCompareResourcesServer(SimpleResourcesServer):
    """Resources server for GenRM pairwise comparison of multiple responses.

    Supports two modes:
    - Cohort-based verify (Difference 1): When num_rollouts_per_prompt > 1, verify() buffers by prompt;
      when the cohort is full, runs comparison and returns per-rollout rewards. Callers await until
      their cohort is complete and get their reward.
    - Batch /compare: Direct comparison of N response_objs (e.g. for rollout_collection or tests).
    """

    # Verification must replay: a member waits for its siblings,
    # so waiting on it would deadlock a checkpoint while siblings are still generating.
    # After a crash, every member that had not recorded its reward re-verifies.
    # A cohort's outcome reaches its members one reply at a time, so a checkpoint can land after one member recorded
    # its reward, or its masked row after a judge failure, but before the others did. Those others replay
    # verification, and their sibling never will: rebuilding the cohort from them alone would wait forever.
    # So each session still open on a finished cohort exports its member's outcome, and a restore installs the
    # finished cohort that answers those replays. While a checkpoint is open, outcomes are held until resume,
    # so no member records one after this export.
    checkpoint_mode = "exported"
    checkpoint_verify = "replay"

    config: GenRMCompareConfig
    _verify_cohorts: Dict[str, _CohortState] = PrivateAttr(default_factory=dict)
    # Terminal records are ordered by completion.
    _terminal_cohorts: OrderedDict[str, _CohortState] = PrivateAttr(default_factory=OrderedDict)
    _latest_group_attempts: Dict[str, _GroupAttemptWatermark] = PrivateAttr(default_factory=dict)
    # Only groups whose latest attempt is terminal can be evicted, ordered by completion or last retry.
    _idle_groups: OrderedDict[str, float] = PrivateAttr(default_factory=OrderedDict)
    # Records an open checkpoint session needed when pruning last checked them, longest kept first.
    # They keep their place in the orders above but do not count toward max_terminal_cohorts.
    _kept_cohorts: OrderedDict[str, None] = PrivateAttr(default_factory=OrderedDict)
    _kept_groups: OrderedDict[str, None] = PrivateAttr(default_factory=OrderedDict)
    # Never suspend while holding either lock, except to acquire a cohort lock.
    # In particular, model calls and timer waits must remain outside these sections.
    _cohort_registry_lock: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)
    # With checkpointing on, the member of a cohort with a group ID that each resources session verified as.
    # A restore installs the same session IDs, so this also serves a session that has not replayed yet.
    _session_members: Dict[str, Tuple[str, int]] = PrivateAttr(default_factory=dict)
    # Groups whose attempt watermark a restore installed and no verification has used since.
    _restored_watermarks: set[str] = PrivateAttr(default_factory=set)

    _cohort_tasks: set[asyncio.Task] = PrivateAttr(default_factory=set)
    _closed: bool = PrivateAttr(default=False)

    def _own_task(self, coro, *, name: str) -> asyncio.Task:
        task = asyncio.create_task(coro, name=name, context=Context())
        self._cohort_tasks.add(task)
        task.add_done_callback(self._cohort_tasks.discard)
        return task

    def _length_penalty_coefficients(
        self, body: Optional[GenRMCompareVerifyRequest] = None
    ) -> LengthPenaltyCoefficients:
        answer = self.config.group_answer_length_penalty_coeff
        reasoning = self.config.group_reasoning_length_penalty_coeff
        if body is not None:
            if body.group_answer_length_penalty_coeff is not None:
                answer = body.group_answer_length_penalty_coeff
            if body.group_reasoning_length_penalty_coeff is not None:
                reasoning = body.group_reasoning_length_penalty_coeff
        # Adding 0.0 makes -0.0 and 0.0 format identically in the cohort digest.
        return answer + 0.0, reasoning + 0.0

    async def verify(self, request: Request, body: GenRMCompareVerifyRequest) -> GenRMCompareVerifyResponse:
        """Verify one logical rollout slot as part of a prompt cohort."""
        session_id = request.session.get(SESSION_ID_KEY)
        if self._closed:
            raise HTTPException(status_code=503, detail="GenRM server is shutting down")
        cfg = self.config
        if not cfg.use_principle and cfg.default_rubric_ids is not None:
            # Use the same rubric for cohort identity and verdict parsing.
            body = body.model_copy(update={"principle": None, "expected_rubric_ids": cfg.default_rubric_ids})
        principle = body.principle
        if cfg.score_source == "rubric_mean" and not body.expected_rubric_ids:
            raise ValueError("score_source=rubric_mean requires expected_rubric_ids")
        has_length_override = (
            body.group_answer_length_penalty_coeff is not None or body.group_reasoning_length_penalty_coeff is not None
        )
        # Fixed baselines can supply a comparison, but are excluded from length adjustments.
        if has_length_override and cfg.num_rollouts_per_prompt <= 1:
            raise HTTPException(
                status_code=422, detail="Length coefficient overrides require at least two trainable rollouts"
            )
        if cfg.comparison_mode == "rollout_cohort" and cfg.num_rollouts_per_prompt <= 1:
            return self._verify_response(
                body,
                {
                    "reward": cfg.default_score,
                    "reward_score_raw": cfg.default_score,
                    "reward_overall_score_raw": cfg.default_score,
                    "reward_overall_score": cfg.default_score,
                    "reward_length_adjustment": 0.0,
                },
            )

        length_coefficients = self._length_penalty_coefficients(body)
        self._validate_logical_coordinates(body)
        input_messages = getattr(body.responses_create_params, "input", None) or []
        baseline_response = None
        if cfg.comparison_mode == "fixed_baseline":
            baseline_response = (body.responses_create_params.metadata or {}).get("baseline_response")
            if not isinstance(baseline_response, str) or not baseline_response.strip():
                raise ValueError("comparison_mode=fixed_baseline requires metadata.baseline_response")
        prompt_key = self._get_verify_cohort_key(
            body,
            input_messages,
            principle,
        )
        prompt_digest = get_prompt_key_from_input(
            input_messages,
            principle,
        )
        if baseline_response is not None:
            # Never mix the same prompt evaluated against different fixed baselines.
            baseline_digest = hashlib.sha256(baseline_response.encode()).hexdigest()
            prompt_key = f"{prompt_key}:{baseline_digest}"
            prompt_digest = f"{prompt_digest}:{baseline_digest}"
        if body.expected_rubric_ids is not None:
            # Keep cohorts with different rubric contracts separate.
            rubric_contract = ",".join(map(str, body.expected_rubric_ids))
            prompt_key = f"{prompt_key}:rubrics:{rubric_contract}"
            prompt_digest = f"{prompt_digest}:rubrics:{rubric_contract}"
        if length_coefficients != self._length_penalty_coefficients():
            # Default-equivalent requests keep the digest of saved static cohorts.
            prompt_digest = f"{prompt_digest}:length_coefficients:{length_coefficients[0]}:{length_coefficients[1]}"
        rollout_index = body.rollout_index
        assert rollout_index is not None  # Validated above; keeps the type narrow below.
        response_digest = self._response_digest(body.response)
        future: asyncio.Future[VerifyResult] = asyncio.get_running_loop().create_future()
        cohort_identity = body.task_index if body.task_index is not None else body.group_id

        cohort = await self._resolve_verify_cohort(
            body=body,
            prompt_key=prompt_key,
            prompt_digest=prompt_digest,
        )
        async with cohort.lock:
            if cohort.prompt_digest != prompt_digest:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"GenRM cohort {prompt_key!r} received inconsistent prompt, principle or length coefficients"
                    ),
                )
            if cohort.phase == "failed":
                self._raise_cohort_failure(body, cohort)
            member = cohort.members.get(rollout_index)
            if member is not None:
                if member.response_digest_scheme != RESPONSE_DIGEST_SCHEME:
                    # Restored from a checkpoint saved under the previous scheme: compare under that scheme.
                    response_digest = self._response_digest(body.response, scheme=member.response_digest_scheme)
                # Like a failed group, a member masked alone gets its recorded failure even for a regenerated answer.
                if member.response_digest != response_digest and rollout_index not in cohort.member_failures:
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"GenRM cohort {prompt_key!r} already has a different response for "
                            f"rollout_index={rollout_index}"
                        ),
                    )
                # A member masked alone has no saved result, so it has no recorded coefficients to check.
                saved_result = cohort.results.get(rollout_index) if cohort.phase == "completed" else None
                if (
                    saved_result is not None
                    and has_length_override
                    and length_coefficients
                    != (
                        saved_result.get("group_answer_length_penalty_coeff"),
                        saved_result.get("group_reasoning_length_penalty_coeff"),
                    )
                ):
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            "Saved GenRM result did not record applied length coefficients matching this request. "
                            "Replay without overrides or use a fresh group."
                        ),
                    )
                self._remember_member(cohort, rollout_index, session_id)
                if cohort.phase == "completed":
                    return self._completed_member_response(body, cohort, rollout_index)
                member.waiters.append(future)
            else:
                if cohort.phase != "collecting":
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"GenRM cohort {prompt_key!r} is already {cohort.phase}; "
                            f"rollout_index={rollout_index} cannot be added"
                        ),
                    )
                try:
                    response_obj = self._comparison_response(body.response)
                    if not cohort.members:
                        cohort.conversation_history = _input_to_conversation_history(input_messages)
                        cohort.principle = principle
                        cohort.expected_rubric_ids = body.expected_rubric_ids
                        cohort.baseline_response = baseline_response
                except Exception as error:
                    # Preserve evaluation's whole-group failure policy for malformed direct Python inputs.
                    logger.exception("GenRM cohort input conversion failed for %s", prompt_key)
                    self._fail_verify_cohort_locked(
                        cohort,
                        f"GenRM cohort input conversion failed: {type(error).__name__}: {str(error)[:1000]}",
                        "collecting",
                        "cohort",
                        failure_report=failure_report_for(error),
                    )
                    self._raise_cohort_failure(body, cohort)
                cohort.members[rollout_index] = _CohortMember(
                    response_obj=response_obj,
                    response_digest=response_digest,
                    waiters=[future],
                )
                self._remember_member(cohort, rollout_index, session_id)

            if cohort.collection_timeout_task is None and cohort.phase == "collecting":
                cohort.collection_timeout_task = self._own_task(
                    self._expire_collecting_cohort(prompt_key, cohort, cfg.cohort_collection_timeout_s),
                    name=f"genrm-cohort-collection-{cohort_identity}-attempt-{body.group_attempt}",
                )
            if len(cohort.members) == cfg.num_rollouts_per_prompt and cohort.phase == "collecting":
                cohort.phase = "evaluating"
                if cohort.collection_timeout_task is not None:
                    cohort.collection_timeout_task.cancel()
                    cohort.collection_timeout_task = None
                members = dict(cohort.members)
                cohort.evaluation_task = self._own_task(
                    self._evaluate_verify_cohort(prompt_key, cohort, members, length_coefficients),
                    name=f"genrm-cohort-evaluation-{cohort_identity}",
                )

        # A disconnected request must not cancel the shared cohort result.
        try:
            result = await asyncio.shield(future)
        except CohortEvaluationError:
            self._raise_cohort_failure(body, cohort)
        except JudgeError:
            # Only a member masked alone gets a JudgeError; a failed cohort sets CohortEvaluationError. The cohort
            # completed, so its report goes with this failure as it goes with a reward.
            if log := RequestFailureLog.current():
                log.add(cohort.failure_report)
            raise
        except asyncio.CancelledError:
            # The logical member remains registered, but this HTTP request no
            # longer needs a result. Mark its waiter consumed so a later cohort
            # failure does not produce an unobserved Future exception.
            if future.done() and not future.cancelled():
                future.exception()  # Consume a failure racing the disconnect.
            future.cancel()
            await asyncio.shield(self._remove_waiter(cohort, rollout_index, future))
            raise
        return self._verify_response(body, result, cohort.failure_report)

    def judge_failure_placeholder_reward(self) -> float:
        # A cohort the judge could not score carries the neutral default_score, as an unparseable verdict does, so
        # reward metrics over its masked rows do not read as a scored 0.
        return self.config.default_score

    @staticmethod
    def _raise_cohort_failure(body: GenRMCompareVerifyRequest, cohort: _CohortState) -> None:
        if log := RequestFailureLog.current():
            log.add(cohort.failure_report)
        cause = rebuild_failure(cohort.failure_report)
        message = cohort.failure or "GenRM cohort evaluation failed"
        if cohort.group_id is None:
            message += (
                " This legacy group has failed; retry requires a fresh _ng_group_id shared by every member."
                " Reusing the task/prompt key could mix delayed answers with a replacement group."
            )
        if cohort.failure_kind == "judge":
            # The shared failsafe preserves the answer and sets both masking contracts.
            error = JudgeError(message)
        else:
            error = HTTPException(status_code=503, detail=message)
        if cause is not None:
            raise error from cause
        raise error

    @classmethod
    def _completed_member_response(
        cls, body: GenRMCompareVerifyRequest, cohort: _CohortState, rollout_index: int
    ) -> GenRMCompareVerifyResponse:
        failure = cohort.member_failures.get(rollout_index)
        if failure is not None:
            if log := RequestFailureLog.current():
                log.add(cohort.failure_report)
            raise cls._member_error(cohort, failure)
        return cls._verify_response(body, cohort.results[rollout_index], cohort.failure_report)

    @staticmethod
    def _member_error(cohort: _CohortState, failure: _MemberFailure) -> JudgeError:
        """The JudgeError of a member masked alone, caused by its failed comparison's Gym failure if it had one.

        The shared failsafe then sets both masking contracts, as for a failed cohort.
        """
        error = JudgeError(failure.reason)
        error.__cause__ = rebuild_failure(cohort.failure_report.model_copy(update={"failure_id": failure.failure_id}))
        return error

    @staticmethod
    def _verify_response(
        body: GenRMCompareVerifyRequest, result: VerifyResult, failure_report: Optional[FailureReport] = None
    ) -> GenRMCompareVerifyResponse:
        if failure_report is not None and (log := RequestFailureLog.current()) is not None:
            log.add(failure_report)
        # Read the text fields in place; dumping the response would copy its training arrays.
        reasoning_text, answer_text = extract_from_response_obj(body.response)
        if body.group_answer_length_penalty_coeff is None and body.group_reasoning_length_penalty_coeff is None:
            result = result.copy()
            result.pop("group_answer_length_penalty_coeff", None)
            result.pop("group_reasoning_length_penalty_coeff", None)
        return GenRMCompareVerifyResponse(
            responses_create_params=body.responses_create_params,
            response=body.response,
            reasoning_text=reasoning_text,
            answer_text=answer_text,
            group_id=body.group_id,
            group_attempt=body.group_attempt,
            rollout_index=body.rollout_index,
            **result,
        )

    def _validate_logical_coordinates(self, body: GenRMCompareVerifyRequest) -> None:
        """Reject malformed cohort members before mutating shared state."""
        expected_size = self.config.num_rollouts_per_prompt
        if body.rollout_index is None:
            raise HTTPException(status_code=422, detail=f"{ROLLOUT_INDEX_KEY_NAME} is required for cohort comparison")
        if not 0 <= body.rollout_index < expected_size:
            raise HTTPException(
                status_code=422,
                detail=(f"{ROLLOUT_INDEX_KEY_NAME} must be in [0, {expected_size}); got {body.rollout_index}"),
            )

    async def _resolve_verify_cohort(
        self,
        *,
        body: GenRMCompareVerifyRequest,
        prompt_key: str,
        prompt_digest: str,
    ) -> _CohortState:
        """Resolve one attempt cohort and retire superseded attempts atomically."""
        if body.group_id is None:
            self._prune_terminal_cohorts()
            cohort = self._verify_cohorts.get(prompt_key)
            if cohort is None:
                cohort = _CohortState(prompt_digest=prompt_digest, key=prompt_key)
                self._verify_cohorts[prompt_key] = cohort
            return cohort

        async with self._cohort_registry_lock:
            if self._closed:
                raise HTTPException(status_code=503, detail="GenRM server is shutting down")
            self._prune_terminal_cohorts()
            watermark = self._latest_group_attempts.get(body.group_id)
            cohort = self._verify_cohorts.get(prompt_key)
            # A retained result still owns its prompt after the attempt record is evicted.
            # Validate before recreating that record so a rejected retry cannot replace its identity.
            if (watermark is not None and watermark.prompt_digest != prompt_digest) or (
                cohort is not None and cohort.prompt_digest != prompt_digest
            ):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"GenRM group {body.group_id!r} received inconsistent prompt or principle content, "
                        "or length coefficients"
                    ),
                )
            if watermark is not None and body.group_attempt < watermark.latest_attempt:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"GenRM group {body.group_id!r} attempt {body.group_attempt} "
                        f"was superseded by attempt {watermark.latest_attempt}"
                    ),
                )

            if watermark is None or body.group_attempt > watermark.latest_attempt:
                await self._supersede_older_group_attempts(
                    group_id=body.group_id,
                    new_attempt=body.group_attempt,
                )
                # Retire older work before publishing the replacement identity.
                self._latest_group_attempts[body.group_id] = _GroupAttemptWatermark(
                    latest_attempt=body.group_attempt,
                    prompt_digest=prompt_digest,
                    cohort_key=prompt_key,
                )
            elif cohort is None:
                # This attempt already finished and its tombstone was evicted.
                # Recreating it would wait out the collection deadline or judge a duplicate group.
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"GenRM group {body.group_id!r} attempt {body.group_attempt} already finished and its "
                        f"result is no longer retained; retry with a higher {GROUP_ATTEMPT_KEY_NAME}"
                    ),
                )
            self._restored_watermarks.discard(body.group_id)

            if cohort is None:
                cohort = _CohortState(
                    prompt_digest=prompt_digest,
                    key=prompt_key,
                    group_id=body.group_id,
                    group_attempt=body.group_attempt,
                )
                self._verify_cohorts[prompt_key] = cohort
                self._end_idle_group(body.group_id)
            elif cohort.terminal_at is not None:
                # A retry keeps the record for this finished attempt alive.
                self._idle_groups.pop(body.group_id, None)
                self._idle_groups[body.group_id] = time.monotonic()
            return cohort

    async def _supersede_older_group_attempts(
        self,
        *,
        group_id: str,
        new_attempt: int,
    ) -> None:
        """Retire the latest tracked attempt and remove its saved result."""
        watermark = self._latest_group_attempts.get(group_id)
        if watermark is None:
            return
        cohort = self._verify_cohorts.get(watermark.cohort_key)
        if cohort is None:
            return
        async with cohort.lock:
            # Registry operations acquire cohort locks, so no cohort lock section
            # may suspend: one slow group must not block every group's arrivals.
            if cohort.phase in ("collecting", "evaluating"):
                self._fail_verify_cohort_locked(
                    cohort,
                    f"GenRM group {group_id!r} attempt {cohort.group_attempt} was superseded by attempt {new_attempt}",
                    cohort.phase,
                    "cohort",
                )
        # Drop this tracked attempt's result so it cannot replay after its record is evicted.
        # Results whose attempt records were already evicted are outside this lookup.
        if self._verify_cohorts.get(watermark.cohort_key) is cohort:
            self._drop_cohort(watermark.cohort_key)

    async def _expire_collecting_cohort(
        self,
        prompt_key: str,
        cohort: _CohortState,
        timeout_s: float,
    ) -> None:
        """Fail a cohort that never receives all of its logical members."""
        try:
            await asyncio.sleep(timeout_s)
        except asyncio.CancelledError:
            return

        await self._fail_verify_cohort(
            cohort,
            (
                f"GenRM cohort {prompt_key!r} did not collect "
                f"{self.config.num_rollouts_per_prompt} unique rollout indices within "
                f"{timeout_s}s"
            ),
            expected_phase="collecting",
        )

    @staticmethod
    async def _remove_waiter(
        cohort: _CohortState,
        rollout_index: int,
        waiter: asyncio.Future[VerifyResult],
    ) -> None:
        """Detach one transport waiter without retiring its logical member."""
        async with cohort.lock:
            member = cohort.members.get(rollout_index)
            if member is not None and waiter in member.waiters:
                member.waiters.remove(waiter)

    @staticmethod
    def _comparison_response(response: NeMoGymResponse | Dict[str, Any]) -> Dict[str, Any]:
        """Keep only scoring text, using the same extractor as the batch comparison API.

        Read model attributes or dictionary fields without serializing training
        arrays. The full response digest and HTTP response echo remain unchanged.
        """
        reasoning, answer = extract_from_response_obj(response)
        return {
            "output": [
                {"type": "reasoning", "summary": [{"text": reasoning}]},
                {"type": "message", "content": [{"type": "output_text", "text": answer}]},
            ],
        }

    @staticmethod
    def _response_digest(response: Any, scheme: ResponseDigestScheme = RESPONSE_DIGEST_SCHEME) -> str:
        """Hash the exact response payload whose tokens will receive the reward; see RESPONSE_DIGEST_SCHEME."""
        payload = response.model_dump(mode="json") if hasattr(response, "model_dump") else response
        canonical = None
        if scheme == RESPONSE_DIGEST_SCHEME:
            try:
                canonical = orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)
            except TypeError:
                # json.dumps supports lone surrogates and wide integers, and reports cycles clearly.
                canonical = None
            # Models can retain NaN/infinities too; orjson would collapse those distinct values to null.
            # Serialize first so a cyclic Python payload never enters the non-finite scan.
            if canonical is not None and _contains_non_finite(payload):
                canonical = None
        if canonical is None:
            # The previous scheme, and this scheme's fallback for payloads orjson cannot represent exactly.
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    async def _evaluate_verify_cohort(
        self,
        prompt_key: str,
        cohort: _CohortState,
        members: Dict[int, _CohortMember],
        length_coefficients: LengthPenaltyCoefficients,
    ) -> None:
        """Own the shared report without inheriting any member's rollout, capture or checkpoint context."""
        with RequestFailureLog.capture() as failure_log:
            # Server shutdown can publish a failure while this owner is still running. It snapshots
            # this cohort-owned log under the same outcome lock; only report data enters checkpoints.
            cohort.failure_log = failure_log
            try:
                await self._evaluate_verify_cohort_observed(
                    prompt_key, cohort, members, failure_log, length_coefficients
                )
            finally:
                cohort.failure_log = None

    async def _evaluate_verify_cohort_observed(
        self,
        prompt_key: str,
        cohort: _CohortState,
        members: Dict[int, _CohortMember],
        failure_log: RequestFailureLog,
        length_coefficients: LengthPenaltyCoefficients,
    ) -> None:
        """Evaluate exactly one immutable snapshot and publish its outcomes and report together."""
        try:
            sorted_indices = sorted(members)
            response_objs = []
            for index in sorted_indices:
                response_obj = members[index].response_obj
                if response_obj is None:
                    raise RuntimeError(f"GenRM cohort member rollout_index={index} was discarded before evaluation")
                response_objs.append(response_obj)

            async with asyncio.timeout(self.config.cohort_evaluation_timeout_s):
                if self.config.comparison_mode == "fixed_baseline":
                    baseline_response = cohort.baseline_response
                    if not isinstance(baseline_response, str) or not baseline_response.strip():
                        raise ValueError("comparison_mode=fixed_baseline requires metadata.baseline_response")
                    compare_result = await self._run_fixed_baseline_compare(
                        cohort.conversation_history,
                        response_objs,
                        baseline_response,
                        cohort.principle,
                        prompt_key,
                        cohort.expected_rubric_ids,
                        length_coefficients=length_coefficients,
                    )
                else:
                    raw_results, metadata = await self._collect_comparisons(
                        conversation_history=cohort.conversation_history,
                        response_objs=response_objs,
                        principle=cohort.principle,
                        expected_rubric_ids=cohort.expected_rubric_ids,
                    )
                    compare_result = self._aggregate_results(
                        response_objs, raw_results, metadata, length_coefficients=length_coefficients
                    )
            (
                rewards,
                raw_scores,
                valid_rubric_scores,
                metrics,
                _,
                overall_raw,
                overall_adjusted,
                length_adjustments,
                member_failures,
            ) = compare_result
            if len(rewards) != len(sorted_indices):
                raise RuntimeError(f"GenRM returned {len(rewards)} rewards for {len(sorted_indices)} cohort members")
            if len(member_failures) == len(sorted_indices):
                # No member can be scored, so the whole group fails as a judge failure.
                first = member_failures[min(member_failures)]
                raise JudgeError(
                    f"GenRM masked all {len(member_failures)} rollouts of the group; first: {first}"
                ) from first
            if not all(isfinite(reward) for position, reward in enumerate(rewards) if position not in member_failures):
                raise ValueError("GenRM returned non-finite cohort rewards")
            results_by_index = {
                index: {
                    "reward": rewards[position],
                    "reward_score_raw": raw_scores[position],
                    "reward_rubric_aggregate_valid": valid_rubric_scores[position],
                    "reward_overall_score_raw": overall_raw[position],
                    "reward_overall_score": overall_adjusted[position],
                    "reward_length_adjustment": length_adjustments[position],
                    "group_answer_length_penalty_coeff": length_coefficients[0],
                    "group_reasoning_length_penalty_coeff": length_coefficients[1],
                    **metrics,
                }
                for position, index in enumerate(sorted_indices)
                if position not in member_failures
            }
            causes = {}
            for position, error in member_failures.items():
                logger.warning("GenRM masked one rollout of key=%r: %s", prompt_key[:160], str(error)[:500])
                # The cohort's report keeps the cause, so the member's reply names it, also after a restore.
                cause = failure_report_for(error)
                failure_log.add(cause)
                causes[sorted_indices[position]] = (str(error), cause.failure_id)
            failure_report = failure_log.reply_report(None)
            # A full log drops new events, and with them a cause's id.
            failures_by_index = {
                index: _MemberFailure(reason, failure_id if failure_id in failure_report.events else None)
                for index, (reason, failure_id) in causes.items()
            }
            await self._publish_verify_cohort(prompt_key, cohort, results_by_index, failures_by_index, failure_report)
        except asyncio.CancelledError as error:
            await asyncio.shield(
                self._fail_verify_cohort(
                    cohort,
                    "GenRM cohort evaluation was cancelled",
                    expected_phase="evaluating",
                    failure_report=failure_log.reply_report(error),
                )
            )
            raise
        except JUDGE_FAILURES as error:
            if is_judge_failure(error):
                await self._fail_verify_cohort(
                    cohort,
                    str(error),
                    expected_phase="evaluating",
                    failure_kind="judge",
                    hold_for_checkpoint=True,
                    failure_report=failure_log.reply_report(error),
                )
            else:
                logger.exception("GenRM cohort evaluation failed for %s", prompt_key)
                await self._fail_verify_cohort(
                    cohort,
                    f"GenRM cohort evaluation failed: {type(error).__name__}: {str(error)[:1000]}",
                    expected_phase="evaluating",
                    failure_report=failure_log.reply_report(error),
                )
        except TimeoutError as error:
            await self._fail_verify_cohort(
                cohort,
                f"GenRM cohort evaluation deadline exceeded after {self.config.cohort_evaluation_timeout_s}s",
                expected_phase="evaluating",
                failure_kind="judge",
                hold_for_checkpoint=True,
                failure_report=failure_log.reply_report(error),
            )
        except Exception as error:
            logger.exception("GenRM cohort evaluation failed for %s", prompt_key)
            await self._fail_verify_cohort(
                cohort,
                f"GenRM cohort evaluation failed: {type(error).__name__}: {str(error)[:1000]}",
                expected_phase="evaluating",
                failure_report=failure_log.reply_report(error),
            )

    async def _publish_verify_cohort(
        self,
        prompt_key: str,
        cohort: _CohortState,
        results_by_index: Dict[int, VerifyResult],
        member_failures: Optional[Dict[int, _MemberFailure]] = None,
        failure_report: Optional[FailureReport] = None,
    ) -> None:
        """Publish rewards, retiring legacy cohorts and compacting explicit-ID tombstones."""
        participant = self.checkpoint_participant
        # While a checkpoint is open, hold the rewards until resume. A member that recorded one after this server
        # exported would leave a cut where it has its reward and this server does not, so its siblings would replay
        # verification against a cohort that never completes. Checked again under the lock, where publication is
        # atomic, since a new checkpoint can close admission while this waits for it.
        while True:
            while participant is not None and not participant.accepting:
                await participant.wait_open()
            async with cohort.lock:
                if participant is None or participant.accepting:
                    self._publish_verify_cohort_locked(
                        prompt_key, cohort, results_by_index, member_failures or {}, failure_report
                    )
                    return

    def _publish_verify_cohort_locked(
        self,
        prompt_key: str,
        cohort: _CohortState,
        results_by_index: Dict[int, VerifyResult],
        member_failures: Dict[int, _MemberFailure],
        failure_report: Optional[FailureReport] = None,
    ) -> None:
        """Publish under ``cohort.lock``, with no await, so every member gets its outcome at once.

        A member in ``member_failures`` lost a comparison; it gets that judge failure instead of a reward.
        """
        if cohort.phase == "failed":
            logger.debug("Discarding late GenRM completion for key=%r", cohort.key[:160])
            return
        if cohort.phase != "evaluating":
            raise RuntimeError(f"cannot publish GenRM rewards while cohort is {cohort.phase}")
        cohort.results = results_by_index
        cohort.member_failures = member_failures
        if failure_report is not None:
            cohort.failure_report = failure_report
        cohort.phase = "completed"
        self._record_terminal_cohort(cohort)
        cohort.evaluation_task = None
        for index, member in cohort.members.items():
            for waiter in member.waiters:
                if waiter.done():
                    continue
                if index in member_failures:
                    waiter.set_exception(self._member_error(cohort, member_failures[index]))
                else:
                    waiter.set_result(results_by_index[index])
            # A tombstone only needs the digest and result. Do not retain
            # full response payloads for every completed training cohort.
            member.response_obj = None
            member.waiters.clear()
        if cohort.group_id is None and self._verify_cohorts.get(prompt_key) is cohort:
            self._verify_cohorts.pop(prompt_key, None)
        logger.info(
            "GenRM cohort disposition=completed key=%r attempt=%s members=%s masked=%s",
            cohort.key[:160],
            cohort.group_attempt,
            len(cohort.members),
            sorted(member_failures),
        )

    async def _fail_verify_cohort(
        self,
        cohort: _CohortState,
        message: str,
        *,
        expected_phase: Literal["collecting", "evaluating"],
        failure_kind: Literal["cohort", "judge"] = "cohort",
        hold_for_checkpoint: bool = False,
        failure_report: Optional[FailureReport] = None,
    ) -> bool:
        # A judge failure reaches callers as a masked row they record like a reward, so with
        # ``hold_for_checkpoint`` it waits out an open checkpoint the same way; see _publish_verify_cohort.
        participant = self.checkpoint_participant if hold_for_checkpoint else None
        while True:
            while participant is not None and not participant.accepting:
                await participant.wait_open()
            async with cohort.lock:
                if participant is None or participant.accepting:
                    return self._fail_verify_cohort_locked(
                        cohort, message, expected_phase, failure_kind, failure_report
                    )

    def _fail_verify_cohort_locked(
        self,
        cohort: _CohortState,
        message: str,
        expected_phase: Literal["collecting", "evaluating"],
        failure_kind: Literal["cohort", "judge"],
        failure_report: Optional[FailureReport] = None,
    ) -> bool:
        """Fail under ``cohort.lock``, with no await, so every member gets the failure at once."""
        if cohort.phase != expected_phase:
            return False
        cohort.failure = message
        cohort.failure_kind = failure_kind
        if failure_report is None and cohort.failure_log is not None:
            failure_report = cohort.failure_log.reply_report(None)
        if failure_report is not None:
            cohort.failure_report = failure_report
        cohort.phase = "failed"
        self._record_terminal_cohort(cohort)
        timeout_task = cohort.collection_timeout_task
        cohort.collection_timeout_task = None
        current_task = asyncio.current_task()
        if timeout_task is not None and timeout_task is not current_task:
            timeout_task.cancel()
        evaluation_task = cohort.evaluation_task
        cohort.evaluation_task = None
        if evaluation_task is not None and evaluation_task is not current_task:
            evaluation_task.cancel()
        for member in cohort.members.values():
            for waiter in member.waiters:
                if not waiter.done():
                    waiter.set_exception(CohortEvaluationError(message))
            member.response_obj = None
            member.waiters.clear()
        # Keep failed legacy groups fenced too: delayed old members must not
        # join a replacement under the same key. Recovery needs an explicit ID.
        logger.warning(
            "GenRM cohort disposition=failed key=%r attempt=%s members=%s kind=%s reason=%r",
            cohort.key[:160],
            cohort.group_attempt,
            len(cohort.members),
            failure_kind,
            message[:500],
        )
        return True

    def _needed_by_open_session(self, cohort: _CohortState) -> bool:
        """Whether a member whose session is still open may need this cohort's outcome.

        A checkpoint exports the outcome for that session, and its replay after a restore is answered from it.
        A member that recorded its outcome has closed its session.
        """
        participant = self.checkpoint_participant
        return participant is not None and any(participant.is_open(session) for session in cohort.member_sessions)

    def _record_terminal_cohort(self, cohort: _CohortState) -> None:
        """Index one completed/failed group without retaining its prompt or response payloads."""
        cohort.terminal_at = time.monotonic()
        cohort.conversation_history = []
        cohort.principle = None
        cohort.baseline_response = None
        # Successful legacy groups are removed immediately and need no tombstone.
        if cohort.group_id is not None or cohort.phase == "failed":
            self._terminal_cohorts[cohort.key] = cohort
        watermark = self._latest_group_attempts.get(cohort.group_id)
        if watermark is not None and watermark.latest_attempt == cohort.group_attempt:
            self._idle_groups[cohort.group_id] = cohort.terminal_at

    def _prune_terminal_cohorts(self) -> None:
        """Evict the oldest eligible records, stopping at the first retained deadline.

        Active groups are absent from the idle order, so they keep their watermarks without being scanned.
        A finished cohort an open member session may still need is kept, and so is its group's watermark, so the
        group still refuses older attempts: either record moves to the back of its order and its retention restarts.
        A kept record no longer counts toward ``max_terminal_cohorts``, so it cannot evict another group's record.
        Each pass checks the longest-kept record of each order again and releases it once its sessions have closed.
        Only eviction candidates and those two kept records are checked for open sessions.
        """
        now = time.monotonic()
        ttl = self.config.cohort_result_ttl_s
        limit = self.config.max_terminal_cohorts
        if self._kept_cohorts:
            key = next(iter(self._kept_cohorts))
            if self._needed_by_open_session(self._terminal_cohorts[key]):
                self._kept_cohorts.move_to_end(key)
            else:
                del self._kept_cohorts[key]
        for _ in range(len(self._terminal_cohorts)):
            key, cohort = next(iter(self._terminal_cohorts.items()))
            assert cohort.terminal_at is not None  # Only _record_terminal_cohort adds entries.
            expired = ttl is not None and now - cohort.terminal_at >= ttl
            if not expired and len(self._terminal_cohorts) - len(self._kept_cohorts) <= limit:
                break
            if self._needed_by_open_session(cohort):
                cohort.terminal_at = now
                self._terminal_cohorts.move_to_end(key)
                self._kept_cohorts[key] = None
                self._kept_cohorts.move_to_end(key)
                continue
            self._kept_cohorts.pop(key, None)
            self._terminal_cohorts.popitem(last=False)
            if self._verify_cohorts.get(key) is cohort:
                self._drop_cohort(key)
                self._forget_unused_restored_watermark(cohort)

        if self._kept_groups:
            group_id = next(iter(self._kept_groups))
            if self._group_needed_by_open_session(group_id):
                self._kept_groups.move_to_end(group_id)
            else:
                del self._kept_groups[group_id]
        for _ in range(len(self._idle_groups)):
            group_id, idle_since = next(iter(self._idle_groups.items()))
            expired = ttl is not None and now - idle_since >= ttl
            # Active and kept groups must not consume the allowance for finished groups.
            if not expired and len(self._idle_groups) - len(self._kept_groups) <= limit:
                break
            if self._group_needed_by_open_session(group_id):
                self._idle_groups.move_to_end(group_id)
                self._idle_groups[group_id] = now
                self._kept_groups[group_id] = None
                self._kept_groups.move_to_end(group_id)
                continue
            # Results have their own retention order and remain replayable while retained.
            self._drop_watermark(group_id)

    def _group_needed_by_open_session(self, group_id: str) -> bool:
        """Whether an open member session may still need the cohort of the group's latest attempt."""
        latest = self._verify_cohorts.get(self._latest_group_attempts[group_id].cohort_key)
        return latest is not None and self._needed_by_open_session(latest)

    def _drop_watermark(self, group_id: str) -> None:
        """Forget a group's attempt record with its place in the idle order and its restore mark."""
        del self._latest_group_attempts[group_id]
        self._restored_watermarks.discard(group_id)
        self._end_idle_group(group_id)

    def _end_idle_group(self, group_id: str) -> None:
        """Take a group out of the idle order, as when its latest attempt starts a cohort or loses its watermark."""
        self._idle_groups.pop(group_id, None)
        self._kept_groups.pop(group_id, None)

    def _forget_unused_restored_watermark(self, cohort: _CohortState) -> None:
        """Drop the watermark a restore installed for a removed cohort when no verification has used it.

        A retire removes a restored cohort nothing continued from, or pruning drops it first, since a retire marks
        its sessions closed before it frees them. Its rollouts start over under the same attempt; a watermark left
        behind would refuse them as a finished attempt whose result was evicted. Only the watermark naming this
        cohort goes: a restore can install two attempts of one group, and an older one must not keep the newer one's.
        """
        group_id = cohort.group_id
        if group_id in self._restored_watermarks and self._latest_group_attempts[group_id].cohort_key == cohort.key:
            self._drop_watermark(group_id)

    def _drop_cohort(self, key: str) -> None:
        """Remove a cohort, its retention entry, and the member records that name it."""
        cohort = self._verify_cohorts.pop(key, None)
        if cohort is None:
            return
        if self._terminal_cohorts.get(key) is cohort:
            del self._terminal_cohorts[key]
            self._kept_cohorts.pop(key, None)
        for session_id in cohort.member_sessions:
            if self._session_members.get(session_id, (None,))[0] == key:
                del self._session_members[session_id]

    def _remember_member(self, cohort: _CohortState, rollout_index: int, session_id: Optional[str]) -> None:
        """Record which member of a cohort with a group ID a session verified as; only checkpointing needs it."""
        if cohort.group_id is None or session_id is None or self.checkpoint_participant is None:
            return
        previous = self._session_members.get(session_id)
        if previous is not None and previous[0] != cohort.key and (other := self._verify_cohorts.get(previous[0])):
            other.member_sessions.discard(session_id)
        self._session_members[session_id] = (cohort.key, rollout_index)
        cohort.member_sessions.add(session_id)
        # This member continued from the restored cohort, so a later retire of its session keeps it.
        cohort.unreplayed_sessions.discard(session_id)

    def _finished_member_state(self, session_id: str) -> Dict[str, Any]:
        """The outcome a session's member was given, or an empty state while its cohort has none to give."""
        member = self._session_members.get(session_id)
        if member is None:
            return {}
        cohort_key, rollout_index = member
        cohort = self._verify_cohorts.get(cohort_key)
        if cohort is None or cohort.group_id is None or rollout_index not in cohort.members:
            return {}
        failure_report = cohort.failure_report
        if cohort.phase == "completed" and rollout_index in cohort.member_failures:
            failure = cohort.member_failures[rollout_index]
            outcome: Dict[str, Any] = {"judge_failure": failure.reason, "masked_alone": True}
            # The member's report names its own cause; the cohort's names none.
            failure_report = failure_report.model_copy(update={"failure_id": failure.failure_id})
        elif cohort.phase == "completed":
            outcome = {"result": cohort.results[rollout_index]}
        elif cohort.phase == "failed" and cohort.failure_kind == "judge":
            outcome = {"judge_failure": cohort.failure or "GenRM cohort evaluation failed"}
        else:
            # Still collecting or evaluating, or failed without a recorded row: every member replays, as before.
            return {}
        state = _CompletedMemberState(
            cohort_key=cohort_key,
            prompt_digest=cohort.prompt_digest,
            group_id=cohort.group_id,
            group_attempt=cohort.group_attempt,
            rollout_index=rollout_index,
            response_digest=cohort.members[rollout_index].response_digest,
            response_digest_scheme=cohort.members[rollout_index].response_digest_scheme,
            failure_report=failure_report,
            **outcome,
        )
        # Only a masked member carries the flag, so other states stay readable by servers that predate it.
        return state.model_dump(
            mode="json", exclude_none=True, exclude=None if state.masked_alone else {"masked_alone"}
        )

    async def export_session_states(self, session_ids: list[str], *, checkpoint_id: str) -> dict[str, JsonValue]:
        """Export the outcome of each session's member whose cohort has finished; an empty state otherwise."""
        return {session_id: self._finished_member_state(session_id) for session_id in session_ids}

    async def restore_session_states(self, states: dict[str, JsonValue]) -> None:
        """Rebuild every finished cohort the sessions name, so a replayed verification gets its saved outcome."""
        cohorts: Dict[str, _CohortState] = {}
        session_members: Dict[str, Tuple[str, int]] = {}
        for session_id, raw in states.items():
            if not raw:
                continue
            state = _CompletedMemberState.model_validate(raw)
            session_members[session_id] = (state.cohort_key, state.rollout_index)
            # A member masked alone belongs to a completed cohort; only a whole-cohort judge failure fails it.
            failed = state.result is None and not state.masked_alone
            phase: Literal["completed", "failed"] = "failed" if failed else "completed"
            cohort_failure = state.judge_failure if failed else None
            restored_report = state.failure_report if state.failure_report is not None else FailureReport(omitted=True)
            member_failure = None
            if state.masked_alone:
                assert state.judge_failure is not None  # Checked by _CompletedMemberState.
                # A masked member's report names its own cause; the cohort's names none.
                member_failure = _MemberFailure(state.judge_failure, restored_report.failure_id)
                restored_report = restored_report.model_copy(update={"failure_id": None})
            cohort = cohorts.get(state.cohort_key)
            if cohort is None:
                cohort = _CohortState(
                    prompt_digest=state.prompt_digest,
                    key=state.cohort_key,
                    group_id=state.group_id,
                    group_attempt=state.group_attempt,
                    phase=phase,
                    failure=cohort_failure,
                    failure_report=restored_report,
                    failure_kind="judge",
                )
                cohorts[state.cohort_key] = cohort
            elif (cohort.prompt_digest, cohort.group_id, cohort.group_attempt, cohort.phase, cohort.failure) != (
                state.prompt_digest,
                state.group_id,
                state.group_attempt,
                phase,
                cohort_failure,
            ):
                raise ValueError(f"session {session_id!r} names cohort {state.cohort_key!r} inconsistently")
            if cohort.failure_report != restored_report:
                raise ValueError(
                    f"session {session_id!r} names cohort {state.cohort_key!r} with a different failure report"
                )
            existing = cohort.members.get(state.rollout_index)
            if existing is not None and (
                (existing.response_digest, existing.response_digest_scheme)
                != (state.response_digest, state.response_digest_scheme)
                or cohort.results.get(state.rollout_index) != state.result
                or cohort.member_failures.get(state.rollout_index) != member_failure
            ):
                raise ValueError(
                    f"sessions disagree on rollout_index={state.rollout_index} of cohort {state.cohort_key!r}"
                )
            cohort.members[state.rollout_index] = _CohortMember(
                response_obj=None,
                response_digest=state.response_digest,
                response_digest_scheme=state.response_digest_scheme,
            )
            if state.result is not None:
                cohort.results[state.rollout_index] = state.result
            if member_failure is not None:
                cohort.member_failures[state.rollout_index] = member_failure
            cohort.member_sessions.add(session_id)
            cohort.unreplayed_sessions.add(session_id)
        # Validated in full before anything is installed.
        self._session_members.update(session_members)
        for key, cohort in cohorts.items():
            self._verify_cohorts[key] = cohort
            assert cohort.group_id is not None
            watermark = self._latest_group_attempts.get(cohort.group_id)
            if watermark is None or watermark.latest_attempt < cohort.group_attempt:
                self._latest_group_attempts[cohort.group_id] = _GroupAttemptWatermark(
                    latest_attempt=cohort.group_attempt,
                    prompt_digest=cohort.prompt_digest,
                    cohort_key=key,
                )
                self._restored_watermarks.add(cohort.group_id)
            # A restored result and its group's attempt record join the retention orders like any finished group.
            self._record_terminal_cohort(cohort)

    async def retire_session_state(self, session_id: str) -> None:
        """Forget a retired or unclaimed session's member, and the restored cohort once nothing continues from it.

        A failed restore, or a commit that leaves a restored episode out of scope, starts the rollout over from its
        input under the same group attempt. A restored cohort left in place would refuse its new response, so a
        member whose restored session goes before it replays is dropped, and so is a restored cohort left with
        none. A member that replayed stays, since it continued from the cohort.
        """
        member = self._session_members.pop(session_id, None)
        if member is None:
            return
        cohort_key, rollout_index = member
        cohort = self._verify_cohorts.get(cohort_key)
        if cohort is None:
            return
        cohort.member_sessions.discard(session_id)
        if session_id not in cohort.unreplayed_sessions:
            return
        cohort.unreplayed_sessions.discard(session_id)
        if not any(self._session_members.get(other) == member for other in cohort.member_sessions):
            cohort.members.pop(rollout_index, None)
            cohort.results.pop(rollout_index, None)
            cohort.member_failures.pop(rollout_index, None)
        if cohort.members:
            return
        self._drop_cohort(cohort_key)
        self._forget_unused_restored_watermark(cohort)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        app.post("/compare")(self.compare)
        previous_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(app):
            async with previous_lifespan(app):
                try:
                    yield
                finally:
                    await self.aclose()

        app.router.lifespan_context = lifespan
        return app

    async def aclose(self) -> None:
        """Fail active cohorts and drain all tasks owned by this server."""
        async with self._cohort_registry_lock:
            self._closed = True
            for cohort in list(self._verify_cohorts.values()):
                if cohort.phase in ("collecting", "evaluating"):
                    await self._fail_verify_cohort(
                        cohort, "GenRM server is shutting down", expected_phase=cohort.phase
                    )
            tasks = list(self._cohort_tasks)
            for task in tasks:
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._verify_cohorts.clear()
        self._terminal_cohorts.clear()
        self._latest_group_attempts.clear()
        self._idle_groups.clear()
        self._kept_cohorts.clear()
        self._kept_groups.clear()
        self._session_members.clear()
        self._restored_watermarks.clear()

    def _get_verify_cohort_key(
        self,
        body: GenRMCompareVerifyRequest,
        input_messages: List[Any],
        principle: Optional[str] = None,
    ) -> str:
        """Return an attempt-scoped key so replacement cohorts cannot mix with old responses."""
        if body.group_id is not None:
            return self._group_cohort_key(body.group_id, body.group_attempt)

        prompt_key = get_prompt_key_from_input(input_messages, principle)
        if body.task_index is not None:
            logical_key = f"task_idx::{body.task_index}::{prompt_key}"
        elif body.prompt_id is not None:
            logical_key = f"prompt_id::{body.prompt_id}::{prompt_key}"
        else:
            logical_key = prompt_key
        return f"{logical_key}::group_attempt::{body.group_attempt}"

    @staticmethod
    def _group_cohort_key(group_id: str, group_attempt: int) -> str:
        return f"group_id::{group_id}::group_attempt::{group_attempt}"

    def _aggregate_results(
        self,
        response_objs: List[Dict[str, Any]],
        raw_results: List[ComparisonOutcome],
        metadata: List[Tuple[int, int, int]],
        trainable_count: Optional[int] = None,
        *,
        length_coefficients: LengthPenaltyCoefficients | None = None,
    ) -> tuple:
        """Score each response whose comparisons all succeeded; mask both responses of a failed comparison.

        A trainable response with a failed comparison gets no score, so every scored response is scored from all of
        its comparisons. Its entries in the per-response lists are None, and the last element maps its position to
        the JudgeError it is masked with, caused by its first failed comparison; when every trainable response is in
        it, the caller fails the group. A masked
        response's successful comparisons still score its neighbors, but the group adjustments see only the scored
        responses.
        """
        count = trainable_count if trainable_count is not None else len(response_objs)
        failed = [isinstance(result, JudgeError) for result in raw_results]
        masked: Dict[int, JudgeError] = {}
        for result, item in zip(raw_results, metadata):
            if isinstance(result, JudgeError):
                for index in item[:2]:
                    if index < count and index not in masked:
                        masked[index] = JudgeError(
                            f"GenRM rollout_index={index} lost a comparison to a judge failure ({sum(failed)} of "
                            f"{len(raw_results)} comparisons failed): {str(result)[:1500]}"
                        )
                        masked[index].__cause__ = result
        drop_metrics = {
            "genrm_failed_comparison_rate_per_group": sum(failed) / max(1, len(raw_results)),
            "genrm_masked_rollout_rate_per_group": len(masked) / max(1, count),
        }
        if len(masked) == count:
            nothing: List[Any] = [None] * count
            return (
                nothing,
                list(nothing),
                list(nothing),
                drop_metrics,
                [],
                list(nothing),
                list(nothing),
                list(nothing),
                masked,
            )
        # Scored responses lead, so only they are adjusted; masked responses and any baseline follow.
        order = [index for index in range(count) if index not in masked] + sorted(masked)
        order += list(range(count, len(response_objs)))
        position = {index: new for new, index in enumerate(order)}
        scored = self._score_results(
            [response_objs[index] for index in order],
            [result for result, lost in zip(raw_results, failed) if not lost],
            [(position[i], position[j], judge) for (i, j, judge), lost in zip(metadata, failed) if not lost],
            trainable_count=count - len(masked),
            length_coefficients=length_coefficients,
        )
        rewards, raw_scores, valid_rubric_scores, metrics, comparisons, overall_raw, overall_adjusted, adjustments = (
            scored
        )

        def expand(values: List[Any]) -> List[Any]:
            return [None if index in masked else values[position[index]] for index in range(count)]

        return (
            expand(rewards),
            expand(raw_scores),
            expand(valid_rubric_scores),
            {**metrics, **drop_metrics},
            comparisons,
            expand(overall_raw),
            expand(overall_adjusted),
            expand(adjustments),
            masked,
        )

    def _score_results(
        self,
        response_objs: List[Dict[str, Any]],
        raw_results: List[ComparisonResult],
        metadata: List[Tuple[int, int, int]],
        trainable_count: Optional[int] = None,
        *,
        length_coefficients: Optional[LengthPenaltyCoefficients] = None,
    ) -> tuple:
        cfg = self.config
        answer_coeff, reasoning_coeff = (
            length_coefficients if length_coefficients is not None else self._length_penalty_coefficients()
        )
        # Train on the configured score source while retaining overall scores as diagnostics.
        comparisons = [result[:3] for result in raw_results]
        overall_comparisons = [result[3:6] for result in raw_results]
        count = trainable_count if trainable_count is not None else len(response_objs)

        def aggregate(
            results: List[Tuple[float, float, float]],
            result_metadata: List[Tuple[int, int, int]],
            adjust: bool = False,
        ) -> tuple:
            return aggregate_scores(
                comparison_results=results,
                comparison_metadata=result_metadata,
                response_objs=response_objs,
                aggregator_method=cfg.aggregator_method,
                default_score=cfg.default_score,
                reasoning_bonus=cfg.reasoning_bonus if adjust else 0.0,
                answer_bonus=cfg.answer_bonus if adjust else 0.0,
                top_percentile=cfg.top_percentile,
                group_reasoning_length_penalty_coeff=reasoning_coeff if adjust else 0.0,
                group_answer_length_penalty_coeff=answer_coeff if adjust else 0.0,
                group_style_penalty_coeff=cfg.group_style_penalty_coeff if adjust else 0.0,
                adjustment_count=count,
            )

        rewards, aggregation_metrics, raw_scores, length_adjustments = aggregate(comparisons, metadata, adjust=True)
        overall_adjusted, _, overall_raw, _ = aggregate(overall_comparisons, metadata, adjust=True)
        rewards, raw_scores = rewards[:count], raw_scores[:count]
        overall_raw, overall_adjusted = overall_raw[:count], overall_adjusted[:count]
        length_adjustments = length_adjustments[:count]

        valid_rubric_scores: List[Optional[float]] = [None] * count
        if cfg.score_source == "rubric_mean":
            # A valid rubric metric requires every comparison touching that response to parse.
            valid = [not result[-1] for result in raw_results]
            valid_results = [comparison for comparison, keep in zip(comparisons, valid) if keep]
            valid_metadata = [item for item, keep in zip(metadata, valid) if keep]
            failed_indices = {index for item, keep in zip(metadata, valid) if not keep for index in item[:2]}
            if valid_results:
                valid_values = aggregate(valid_results, valid_metadata)[2]
                valid_rubric_scores = [
                    valid_values[index] if index not in failed_indices else None for index in range(count)
                ]

        total = max(1, len(raw_results))
        # Preserve the existing score metrics and add GenRM diagnostics alongside them.
        metrics = {
            **aggregation_metrics,
            "genrm_parse_failure_rate_per_group": sum(result[-2] for result in raw_results) / total,
            "genrm_rubric_parse_failure_rate_per_group": (
                sum(result[-1] for result in raw_results) / total if cfg.score_source == "rubric_mean" else 0.0
            ),
        }
        token_usage = [result[6:9] for result in raw_results if result[6] >= 0 and result[7] >= 0]
        if token_usage:
            input_tokens = [usage[0] for usage in token_usage]
            output_tokens = [usage[1] for usage in token_usage]

            def percentile(values: List[float], fraction: float) -> float:
                ordered = sorted(values)
                position = (len(ordered) - 1) * fraction
                lower = int(position)
                upper = min(lower + 1, len(ordered) - 1)
                return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

            metrics.update(
                {
                    "genrm_input_tokens_per_comparison_mean": sum(input_tokens) / len(input_tokens),
                    "genrm_input_tokens_per_comparison_p50": percentile(input_tokens, 0.50),
                    "genrm_input_tokens_per_comparison_p95": percentile(input_tokens, 0.95),
                    "genrm_output_tokens_per_comparison_mean": sum(output_tokens) / len(output_tokens),
                    "genrm_output_tokens_per_comparison_p50": percentile(output_tokens, 0.50),
                    "genrm_output_tokens_per_comparison_p95": percentile(output_tokens, 0.95),
                    "genrm_output_tokens_total_per_group": sum(output_tokens),
                    "genrm_max_output_tokens_hit_rate_per_group": (
                        sum(usage[2] for usage in token_usage) / len(token_usage)
                    ),
                }
            )
        return (
            rewards,
            raw_scores,
            valid_rubric_scores,
            metrics,
            comparisons,
            overall_raw,
            overall_adjusted,
            length_adjustments,
        )

    async def _collect_comparisons(
        self,
        conversation_history: Sequence[Mapping[str, ConversationContent]],
        response_objs: List[Dict[str, Any]],
        principle: Optional[str] = None,
        expected_rubric_ids: Optional[Tuple[int, ...]] = None,
        fail_fast: bool = False,
    ) -> Tuple[List[ComparisonOutcome], List[Tuple[int, int, int]]]:
        cfg = self.config
        comparison_pairs = generate_comparison_pairs(cfg.comparison_strategy, len(response_objs))
        tasks = []
        metadata: List[Tuple[int, int, int]] = []
        for judge_idx in range(cfg.num_judges_per_comparison):
            for i, j in comparison_pairs:
                tasks.append(
                    asyncio.create_task(
                        self._run_single_comparison(
                            conversation_history,
                            response_objs[i],
                            response_objs[j],
                            pair_idx=(i, j),
                            principle=principle,
                            expected_rubric_ids=expected_rubric_ids,
                        )
                    )
                )
                metadata.append((i, j, judge_idx))
        return await self._gather_comparisons(tasks, metadata, fail_fast=fail_fast), metadata

    async def _gather_comparisons(
        self, tasks: List[asyncio.Task], metadata: List[Tuple[int, int, int]], fail_fast: bool = False
    ) -> List[ComparisonOutcome]:
        """Await every comparison. A JudgeError takes its comparison's place; any other error fails the group.

        With ``fail_fast``, for a caller that cannot mask one response, the first error of any kind is raised at
        once and the comparisons still running are cancelled.
        """
        positions = {task: position for position, task in enumerate(tasks)}
        try:
            pending = set(tasks)
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_EXCEPTION)
                for task in sorted(done, key=positions.__getitem__):
                    error = task.exception()
                    if error is None:
                        continue
                    if fail_fast or not isinstance(error, JudgeError):
                        raise error
                    position = positions[task]
                    # Log now: a non-judge error or the group deadline can still end the group before all finish.
                    logger.warning(
                        "GenRM dropped comparison %s (judge %s) of %s after a judge failure: %s",
                        metadata[position][:2],
                        metadata[position][2],
                        len(tasks),
                        str(error)[:500],
                    )
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        return [task.exception() or task.result() for task in tasks]

    async def _run_compare(
        self,
        conversation_history: Sequence[Mapping[str, ConversationContent]],
        response_objs: List[Dict[str, Any]],
        principle: Optional[str] = None,
        expected_rubric_ids: Optional[Tuple[int, ...]] = None,
    ) -> tuple:
        """Run pairwise comparison; return (rewards, metrics, comparison_results, comparison_metadata)."""
        cfg = self.config
        num_responses = len(response_objs)
        if num_responses < 2:
            return [cfg.default_score] * num_responses, {}, [], []

        # This API has no per-response mask, so the first failed comparison fails the request.
        raw_results, comparison_metadata = await self._collect_comparisons(
            conversation_history,
            response_objs,
            principle,
            expected_rubric_ids,
            fail_fast=True,
        )
        aggregate_result = self._aggregate_results(response_objs, raw_results, comparison_metadata)
        rewards, _, _, metrics, comparison_results, _, _, _, _ = aggregate_result
        return rewards, metrics, comparison_results, comparison_metadata

    async def _run_fixed_baseline_compare(
        self,
        conversation_history: Sequence[Mapping[str, ConversationContent]],
        response_objs: List[Dict[str, Any]],
        baseline_response: str,
        principle: Optional[str],
        prompt_key: str,
        expected_rubric_ids: Optional[Tuple[int, ...]] = None,
        *,
        length_coefficients: Optional[LengthPenaltyCoefficients] = None,
    ) -> tuple:
        cfg = self.config
        baseline_index = len(response_objs)
        baseline_obj = {
            "output": [{"type": "message", "content": [{"type": "output_text", "text": baseline_response}]}]
        }

        async def compare_one(response_index: int, response_obj: Dict[str, Any], judge_index: int) -> ComparisonResult:
            # Deterministically choose the first order, then alternate judges to reduce position bias.
            order = int(hashlib.sha256(f"{prompt_key}:{response_index}".encode()).hexdigest(), 16)
            rollout_first = (order + judge_index) % 2 == 0
            first, second = (response_obj, baseline_obj) if rollout_first else (baseline_obj, response_obj)
            result = await self._run_single_comparison(
                conversation_history,
                first,
                second,
                pair_idx=(response_index, baseline_index),
                principle=principle,
                expected_rubric_ids=expected_rubric_ids,
            )
            if rollout_first:
                return result
            score_1, score_2, ranking, overall_1, overall_2, overall_ranking, *diagnostics = result
            return (
                score_2,
                score_1,
                7.0 - ranking,
                overall_2,
                overall_1,
                7.0 - overall_ranking,
                *diagnostics,
            )

        tasks = []
        metadata = []
        for response_index, response in enumerate(response_objs):
            for judge_index in range(cfg.num_judges_per_comparison):
                tasks.append(asyncio.create_task(compare_one(response_index, response, judge_index)))
                metadata.append((response_index, baseline_index, judge_index))
        raw_results = await self._gather_comparisons(tasks, metadata)
        # The appended baseline is diagnostic only; adjustments apply to the trainable prefix.
        return self._aggregate_results(
            response_objs + [baseline_obj],
            raw_results,
            metadata,
            trainable_count=len(response_objs),
            length_coefficients=length_coefficients,
        )

    async def compare(self, body: GenRMCompareRequest) -> GenRMCompareResponse:
        """Compare multiple responses using GenRM pairwise comparisons (batch API)."""
        cfg = self.config
        response_objs = body.response_objs
        conversation_history = body.conversation_history
        num_responses = len(response_objs)
        if cfg.debug_logging:
            logger.info(f"[GenRM] Compare request: {num_responses} responses")
        if num_responses < 2:
            return GenRMCompareResponse(
                rewards=[cfg.default_score] * num_responses,
                comparison_results=None,
                metrics=None,
            )
        try:
            rewards, metrics, comparison_results, comparison_metadata = await self._run_compare(
                conversation_history,
                response_objs,
                principle=body.principle,
                expected_rubric_ids=(
                    body.expected_rubric_ids
                    if cfg.use_principle
                    else cfg.default_rubric_ids or body.expected_rubric_ids
                ),
            )
        except JUDGE_FAILURES as error:
            if not is_judge_failure(error):
                raise
            raise HTTPException(status_code=503, detail=str(error)) from error
        detailed_results = [
            {
                "response_i": i,
                "response_j": j,
                "judge_idx": judge_idx,
                "score_1": score_1,
                "score_2": score_2,
                "ranking": ranking,
            }
            for (score_1, score_2, ranking), (i, j, judge_idx) in zip(comparison_results, comparison_metadata)
        ]
        if cfg.debug_logging:
            logger.info(f"[GenRM] Final rewards: {[f'{r:.4f}' for r in rewards]}")
        return GenRMCompareResponse(
            rewards=rewards,
            comparison_results=detailed_results,
            metrics=metrics,
        )

    async def _run_single_comparison(
        self,
        conversation_history: Sequence[Mapping[str, ConversationContent]],
        response_obj_1: Dict[str, Any],
        response_obj_2: Dict[str, Any],
        pair_idx: Tuple[int, int] = (0, 0),
        principle: Optional[str] = None,
        expected_rubric_ids: Optional[Tuple[int, ...]] = None,
    ) -> ComparisonResult:
        """Run a single pairwise comparison via GenRM.

        Args:
            conversation_history: The conversation context
            response_obj_1: First Response API object
            response_obj_2: Second Response API object
            pair_idx: Tuple of (i, j) for logging
            principle: Optional principle for principle-based comparison

        Returns:
            Selected and overall scores, token metrics, and failure flags.
        """
        cfg = self.config
        if cfg.score_source == "rubric_mean" and not expected_rubric_ids:
            raise ValueError("score_source=rubric_mean requires expected_rubric_ids")

        # Extract final answer from Response API objects (GenRM only takes the final answer, not reasoning)
        response_1 = extract_output_text(response_obj_1)
        response_2 = extract_output_text(response_obj_2)

        # input carries only the conversation history (standard OpenAI roles).
        # The comparison payload is passed via metadata so the request schema stays
        # generic and the genrm_model server (append_genrm_roles in its common.py) can
        # inject the GenRM-specific roles (response_1, response_2, principle) server-side.
        messages: List[NeMoGymEasyInputMessage] = [
            NeMoGymEasyInputMessage(
                role=msg.get("role", "user"),
                content=msg.get("content", ""),
                type="message",
            )
            for msg in conversation_history
        ]

        metadata = {"response_1": response_1, "response_2": response_2}
        if cfg.use_principle:
            metadata["principle"] = principle if principle else cfg.default_principle

        # Build the request params
        responses_create_params = cfg.genrm_responses_create_params.model_copy(deep=True)
        responses_create_params.input = messages
        responses_create_params.metadata = metadata

        async def call():
            # The outer deadline also bounds ServerClient's connection retries.
            async with asyncio.timeout(cfg.judge_request_timeout_s):
                response = await self.server_client.post(
                    server_name=cfg.genrm_model_server.name,
                    url_path="/v1/responses",
                    json=responses_create_params,
                )
                await raise_for_status(response)
                return await get_response_json(response)

        call_context = (
            f"GenRM judge {cfg.genrm_model_server.name} /v1/responses pair={pair_idx} "
            f"deadline={cfg.judge_request_timeout_s}s"
        )

        max_attempts = max(1, int(cfg.genrm_parse_retries) + 1)
        saw_completed_answer = False
        budget_exhausted_attempts = 0
        input_tokens = 0.0
        output_tokens = 0.0
        max_output_tokens_hit = 0.0
        usage_available = False
        for attempt_idx in range(max_attempts):
            try:
                raw_response = await call()
            except Exception as error:
                retryable = isinstance(error, (ClientPayloadError, ClientConnectionError)) or (
                    isinstance(error, ClientResponseError)
                    and (error.status in (408, 429) or 500 <= error.status < 600)
                )
                if retryable and attempt_idx < max_attempts - 1:
                    await asyncio.sleep(float(cfg.genrm_parse_retry_sleep_s))
                    continue
                content = getattr(error, "response_content", b"")
                if isinstance(content, bytes):
                    content = content[:1000].decode("utf-8", errors="replace")
                detail = f"; response={str(content)[:1000]}" if content else ""
                raise JudgeError(f"{call_context}: {type(error).__name__}: {str(error)[:1000]}{detail}") from error
            # Missing or malformed usage must not discard a valid judge verdict.
            usage = raw_response.get("usage") if isinstance(raw_response, dict) else None
            if not isinstance(usage, dict):
                usage = {}
            attempt_input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
            attempt_output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
            if (
                isinstance(attempt_input_tokens, (int, float))
                and not isinstance(attempt_input_tokens, bool)
                and isinstance(attempt_output_tokens, (int, float))
                and not isinstance(attempt_output_tokens, bool)
            ):
                # Retry attempts count because each consumes judge capacity.
                input_tokens += float(attempt_input_tokens)
                output_tokens += float(attempt_output_tokens)
                usage_available = True
            _, answer = extract_from_response_obj(raw_response)
            usable = (
                isinstance(raw_response, dict)
                and (raw_response.get("status") or "completed") == "completed"
                and bool(answer.strip())
            )
            saw_completed_answer |= usable
            if _output_budget_exhausted(raw_response):
                budget_exhausted_attempts += 1
                max_output_tokens_hit = 1.0
                logger.warning(
                    "GenRM output budget exhausted for pair %s (attempt %s/%s, max_output_tokens=%s): "
                    "response is incomplete (reason=max_output_tokens) and contains no verdict",
                    pair_idx,
                    attempt_idx + 1,
                    max_attempts,
                    responses_create_params.max_output_tokens,
                )
            token_metrics = (
                (input_tokens, output_tokens, max_output_tokens_hit) if usage_available else (-1.0, -1.0, -1.0)
            )
            if usable:
                try:
                    overall = parse_genrm_output(
                        answer,
                        cfg.default_score,
                        cfg.default_ranking,
                        score_source="overall",
                        raise_on_fail=True,
                    )
                    overall_failed = 0.0
                except GenRMOutputParseError:
                    overall = (cfg.default_score, cfg.default_score, cfg.default_ranking)
                    overall_failed = 1.0

                rubric_failed = 0.0
                if cfg.score_source == "rubric_mean":
                    try:
                        selected = parse_genrm_output(
                            answer,
                            cfg.default_score,
                            cfg.default_ranking,
                            score_source="rubric_mean",
                            expected_rubric_ids=expected_rubric_ids,
                            raise_on_fail=True,
                        )
                    except GenRMOutputParseError:
                        selected = (cfg.default_score, cfg.default_score, cfg.default_ranking)
                        rubric_failed = 1.0
                    selected_failed = rubric_failed
                else:
                    selected = overall
                    selected_failed = overall_failed
                if not selected_failed:
                    return (*selected, *overall, *token_metrics, overall_failed, rubric_failed)
            else:
                overall = (cfg.default_score, cfg.default_score, cfg.default_ranking)
                selected = overall
                overall_failed = 1.0
                rubric_failed = 1.0 if cfg.score_source == "rubric_mean" else 0.0

            error = GenRMOutputParseError("Judge returned an empty, unsuccessful, or malformed response")
            if attempt_idx < max_attempts - 1:
                await asyncio.sleep(float(cfg.genrm_parse_retry_sleep_s))
                continue
            if not saw_completed_answer:
                message = f"Judge returned no completed answer after {max_attempts} attempts"
                if budget_exhausted_attempts:
                    message += (
                        f" ({budget_exhausted_attempts} of them exhausted max_output_tokens="
                        f"{responses_create_params.max_output_tokens} without emitting a verdict; "
                        "raise the budget or constrain the judge's reasoning)"
                    )
                raise JudgeError(message) from error
            # Preserve main's fallback for completed, nonempty but malformed answers.
            logger.warning(
                "GenRM %s parse failed for pair %s after %s attempts; using defaults",
                cfg.score_source,
                pair_idx,
                max_attempts,
            )
            return (*selected, *overall, *token_metrics, overall_failed, rubric_failed)


if __name__ == "__main__":
    GenRMCompareResourcesServer.run_webserver()
