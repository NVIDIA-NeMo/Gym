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
LLM-as-judge resources server.

Compares a model's generated answer to an expected answer using an LLM judge.
The judge prompt is fully configurable via server config.
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any, ClassVar, Optional

from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, model_serializer, model_validator

from nemo_gym.config import AggregateMetrics, AggregateMetricsRequest, ModelServerRef
from nemo_gym.core import (
    JUDGE_UNPARSEABLE,
    VERIFIER_ERROR,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputMessage,
)
from nemo_gym.metrics import compute_aggregate_metrics
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
    observe_llm_judge_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import JudgeError, VerifierFixture, call_judge, record_parsed_judge_verdict
from resources_servers.equivalence_llm_judge.slice_metrics import compute_slice_metrics
from resources_servers.equivalence_llm_judge.verifier_fixture import create_hle_verified_server, invoke_hle_verified


# Aggregate parsing metric, also included in key_metrics.
JUDGEMENT_PARSING_ISSUE_RATE = "judgement_parsing_issue_rate"
# Prefix of the per-label accuracy slices emitted for `report_slice_fields`.
SLICES_PREFIX = "slices/"


_LABEL_MARKUP = re.compile(r"[*_`]")
_LABEL_COLON_SPACING = re.compile(r"\s*:\s*")


def _fold_for_label_match(text: str) -> str:
    """Fold text for a tolerant label search.

    Casefold, drop bold, italic and code marks, and normalise the spacing around colons, so that
    ``Judgement: Yes``, ``Judgement: **no**`` and ``**Judgement:** no`` fold to the same ``judgement: no``
    as the configured label.
    """
    return _LABEL_COLON_SPACING.sub(": ", _LABEL_MARKUP.sub("", text.casefold()))


def _match_verdict_labels(
    text: str, equal_label: str, not_equal_label: str, case_insensitive: bool = False
) -> list[str]:
    """Return non-overlapping verdict labels in text order.

    Consume each match so INCORRECT does not also count as CORRECT. With ``case_insensitive`` the
    search runs on the folded forms of the text and the labels (see ``_fold_for_label_match``), so
    "Judgement: Yes" and "Judgement: **yes**" match the configured "Judgement: yes"; the returned entries
    are always the configured labels as written.
    """
    labels = (equal_label, not_equal_label)
    if case_insensitive:
        text = _fold_for_label_match(text)
        needles = tuple(_fold_for_label_match(label) for label in labels)
    else:
        needles = labels
    eq_needle, neq_needle = needles
    matches = []
    i = 0
    # Search by match position to avoid scanning each character in Python.
    while i < len(text):
        eq_at = text.find(eq_needle, i) if eq_needle else -1
        neq_at = text.find(neq_needle, i) if neq_needle else -1
        if eq_at < 0 and neq_at < 0:
            break
        if eq_at == neq_at:
            # Prefer the longer label when both start here.
            which = 0 if len(eq_needle) > len(neq_needle) else 1
            pos = eq_at
        elif neq_at < 0 or (eq_at >= 0 and eq_at < neq_at):
            which, pos = 0, eq_at
        else:
            which, pos = 1, neq_at
        matches.append(labels[which])
        i = pos + len(needles[which])
    return matches


def _completed_judge_text(response: NeMoGymResponse) -> str | None:
    """Read the final answer across text blocks, excluding commentary and reasoning."""
    if response.error or response.status not in (None, "completed") or response.incomplete_details is not None:
        return None
    outputs = [item for item in response.output if item.type != "compaction"]
    if not outputs or not isinstance(outputs[-1], NeMoGymResponseOutputMessage):
        return None
    *prefix, final = outputs
    if final.status != "completed" or final.phase == "commentary":
        return None
    for item in prefix:
        if item.type == "message" and getattr(item, "phase", None) != "commentary":
            return None
        if getattr(item, "status", None) not in (None, "completed"):
            return None
    if any(part.type != "output_text" for part in final.content):
        return None
    return "".join(part.text for part in final.content)


def _parse_judge_verdict(
    text: Optional[str],
    equal_label: str,
    not_equal_label: str,
    truncated: bool = False,
    case_insensitive: bool = False,
) -> tuple[Optional[str], list[str]]:
    """Return the last verdict and any parsing issues."""
    if text is None:
        issues = ["unparseable_judge_output"]
        if truncated:
            issues.insert(0, "truncated_judge_output")
        return None, issues

    matches = _match_verdict_labels(text, equal_label, not_equal_label, case_insensitive=case_insensitive)
    counts = Counter(matches)
    eq_count, neq_count = counts[equal_label], counts[not_equal_label]
    issues = []
    if eq_count == 0 and neq_count == 0:
        if truncated:
            issues.append("truncated_judge_output")
        issues.append("no_verdict")
    else:
        if eq_count > 0 and neq_count > 0:
            issues.append("conflicting_verdicts")
        if eq_count > 1 or neq_count > 1:
            issues.append("repeated_verdict")

    return matches[-1] if matches else None, issues


class LLMJudgeResourcesServerConfig(BaseResourcesServerConfig):
    """Configuration for the LLM judge server.
    - judge_model_server: target model server to use as the judge.
    - judge_responses_create_params: base create params; input will be set per request.
    - judge_system_message: optional custom system message for the judge.
    - judge_prompt_template_fpath: path to the judge prompt template file.
      Defaults to "prompt_templates/equivalence_llm_judge.txt".
      Supported placeholders: {question}, {expected_answer}, {generated_answer}
    - judge_equal_label / judge_not_equal_label: labels the judge must output.
    """

    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    # Default logical name for this resources server
    name: str = "equivalence_llm_judge"
    judge_model_server: ModelServerRef
    judge_responses_create_params: NeMoGymResponseCreateParamsNonStreaming

    # Concurrency limit for judge endpoint requests. Set to None to disable limiting.
    judge_endpoint_max_concurrency: Optional[int] = 64

    judge_system_message: Optional[str] = None
    judge_prompt_template_fpath: str = "prompt_templates/equivalence_llm_judge.txt"
    judge_equal_label: str = "[[A=B]]"
    judge_not_equal_label: str = "[[A!=B]]"
    # Match the two labels tolerantly when parsing the verdict: case-insensitive (str.casefold), ignoring
    # bold, italic and code marks, and with any spacing around colons, so a judge that writes
    # "Judgement: Yes", "Judgement: **no**" or "**Judgement:** yes" is read like "Judgement: yes".
    # Off by default, which keeps the byte-exact match every existing config was measured with. The HLE
    # configs turn it on: upstream's judge reads a structured `correct: yes|no` field whose form cannot
    # vary, whereas here such replies would otherwise yield no_verdict and a reward of 0.
    judge_labels_case_insensitive: bool = False
    # Require a finished reply with one unambiguous verdict on every judge pass used for grading.
    mask_unresolved_judgments: bool = False
    # Optional regex to extract the question from the last user message.
    # If provided and a match is found, the first non-empty capture group is used;
    # otherwise the full match is used.
    question_extract_regex: Optional[str] = None
    # Optional regex to extract the generated response from the last assistant message.
    # The last match is used. If capture groups exist, the first non-empty group is
    # returned; otherwise, the entire last match is used.
    response_extract_regex: Optional[str] = None
    msg_extraction_failure: str = "[NO VALID ANSWER EXTRACTED]"
    max_answer_chars: Optional[int] = Field(
        default=None,
        gt=0,
        description="Score longer final assistant answers zero without calling the judge. Thinking is excluded.",
    )

    # Swap check: Run second judge pass with swapped expected/generated to detect positional bias
    check_twice_swap: bool = False
    # Reward to assign if the second (swap) pass fails. Defaults to 0.0; can be set to -1.0.
    reward_if_swap_fails: float = 0.0

    # Row fields to slice by (e.g. ["partition"]). Each slice adds counts, reward/token means,
    # and repeat intervals under slices/<field>/<label>/; reward means also appear in key_metrics.
    # Empty by default: metrics are unchanged.
    report_slice_fields: list[str] = Field(default_factory=list)
    # Optional pairs of row fields, e.g. [["modality", "category"]].
    report_slice_cross_fields: list[tuple[str, str]] = Field(default_factory=list)

    # ========================================================================
    # Per-Record Regex Features (OpenQA support)
    # ========================================================================
    # These features enable mixed datasets with different answer formats.
    # They only activate when template_metadata.output_regex is present.
    # Safe to enable by default - falls back to response_extract_regex when
    # no per-record regex is present.

    # [NEW] Enable per-record regex override from template_metadata.output_regex
    use_per_record_regex: bool = True

    # --- The following features ONLY work when use_per_record_regex=True ---

    # [NEW] If set, skip regex extraction when expected_answer length exceeds this threshold.
    # When skipped, the full generation is used instead of extracting with regex.
    # Only applies when per-record regex is present. Set to None to disable.
    extraction_length_threshold: Optional[int] = 120

    # [NEW] If true, when first pass fails, retry with full generation (no regex) for partial credit.
    # Helps recover from regex extraction failures. Only activates when per-record regex exists.
    check_full_generation_on_fail: bool = True

    # [NEW] Reward when full generation check succeeds after first pass fails.
    # Default is 0.5 (partial credit).
    reward_if_full_generation_succeeds: float = 0.5

    @model_validator(mode="before")
    @classmethod
    def _reject_unknown_judge_fields(cls, data: Any) -> Any:
        """Reject unknown judge fields before Pydantic silently ignores them."""
        if not isinstance(data, dict):
            return data

        unknown_fields = sorted(
            field
            for field in data
            if isinstance(field, str) and field.startswith("judge_") and field not in cls.model_fields
        )

        if unknown_fields:
            raise ValueError("Unknown judge configuration fields: " + ", ".join(unknown_fields))

        return data

    @model_validator(mode="after")
    def _labels_stay_distinct_when_case_is_ignored(self) -> LLMJudgeResourcesServerConfig:
        if (
            self.judge_labels_case_insensitive
            and self.judge_equal_label != self.judge_not_equal_label
            and _fold_for_label_match(self.judge_equal_label) == _fold_for_label_match(self.judge_not_equal_label)
        ):
            raise ValueError(
                "judge_equal_label and judge_not_equal_label differ only in case or markup, so "
                "judge_labels_case_insensitive=true could never tell the verdicts apart"
            )
        return self


class LLMJudgeRunRequest(BaseRunRequest):
    """Run/verify request payload.

    Compatible with MCQA-like datasets. Only `expected_answer` is required for
    grading, but `options` and `metadata` are accepted for compatibility.
    """

    model_config = ConfigDict(extra="allow")

    uuid: Optional[str | int] = None
    expected_answer: Optional[str] = None
    options: Optional[list[dict[str, str]]] = None
    metadata: Optional[dict[str, Any]] = None


class LLMJudgeVerifyRequest(LLMJudgeRunRequest, BaseVerifyRequest):
    pass


# Legacy in-band service failures remain readable when aggregating old runs.
# New failures go through the shared judge_failed sidecar instead.
JUDGE_ERROR_LABEL = "JUDGE_ERROR"


class JudgeEvaluation(BaseModel):
    responses_create_params: NeMoGymResponseCreateParamsNonStreaming
    # None on legacy rows whose judge call failed.
    response: Optional[NeMoGymResponse] = None
    # Extracted verdict token from judge output, e.g., "[[A=B]]" or "[[A!=B]]",
    # or JUDGE_ERROR_LABEL when the judge itself failed.
    verdict_label: Optional[str] = None
    # Per-evaluation parsing issues; empty when none were detected.
    judgement_parsing_issues: list[str] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _drop_empty_judgement_parsing_issues(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Keep omitted diagnostics on legacy rows distinct from an explicitly clean parse."""
        data = handler(self)
        if not data.get("judgement_parsing_issues") and "judgement_parsing_issues" not in self.model_fields_set:
            data.pop("judgement_parsing_issues", None)
        return data


class LLMJudgeVerifyResponse(BaseVerifyResponse):
    """Verify response; echoes the request's extra row fields (``uuid``, dataset labels such as
    ``partition``) so saved rollouts keep them for ``report_slice_fields`` and other metric hooks."""

    model_config = ConfigDict(extra="allow")

    expected_answer: str
    judge_evaluations: list[JudgeEvaluation]


def _extract_last_assistant_text(
    body: BaseVerifyRequest, extract_regex: Optional[str], extraction_failure_message: str = ""
) -> str:
    """Extract the last assistant message text from the response.

    - If the assistant message has multiple text blocks, they are joined with newlines.
    - If ``extract_regex`` is provided, the last regex match is used; if capture
      groups exist, the first non-empty group is returned, otherwise the full match.
    - Returns ``extraction_failure_message`` when no assistant text is available.
    """
    # Return only the last assistant message's text content.
    for o in reversed(body.response.output):
        if getattr(o, "type", None) == "message" and getattr(o, "role", None) == "assistant":
            content = getattr(o, "content", None)
            if isinstance(content, list):
                # Some providers split a single assistant message into multiple text blocks.
                # Join all text blocks to reconstruct the full message text.
                texts: list[str] = []
                for c in content:
                    t = getattr(c, "text", None)
                    if isinstance(t, str):
                        texts.append(t)
                text = "\n".join(texts).strip()
                if not text:
                    return extraction_failure_message
                if extract_regex:
                    try:
                        matches = list(re.finditer(extract_regex, text, flags=re.MULTILINE | re.DOTALL))
                    except re.error:
                        matches = []
                    if matches:
                        m = matches[-1]
                        groups = m.groups()
                        if groups:
                            for idx in range(1, len(groups) + 1):
                                gv = m.group(idx)
                                if isinstance(gv, str) and gv.strip() != "":
                                    return gv.strip()
                        return m.group(0).strip()
                return text
            elif isinstance(content, str):
                text = content.strip()
                if not text:
                    return extraction_failure_message
                if extract_regex:
                    try:
                        matches = list(re.finditer(extract_regex, text, flags=re.MULTILINE | re.DOTALL))
                    except re.error:
                        matches = []
                    if matches:
                        m = matches[-1]
                        groups = m.groups()
                        if groups:
                            for idx in range(1, len(groups) + 1):
                                gv = m.group(idx)
                                if isinstance(gv, str) and gv.strip() != "":
                                    return gv.strip()
                        return m.group(0).strip()
                return text
            break
    return extraction_failure_message


def _extract_expected_answer(req: LLMJudgeRunRequest) -> Optional[str]:
    if req.expected_answer:
        return str(req.expected_answer)
    md = req.metadata or {}
    exp = md.get("expected_answer")
    return str(exp) if exp is not None else None


def _extract_question_text(
    params: NeMoGymResponseCreateParamsNonStreaming,
    question_extract_regex: Optional[str],
) -> str:
    """Extract the question text from the last user message in ``params``.

    - Returns the raw last user message text by default.
    - If ``question_extract_regex`` is provided, the last regex match is used; if
      capture groups exist, the first non-empty group is returned, otherwise the
      full match.
    - Returns an empty string if no user text is available.
    """
    # Return only the last user message's text content.
    last_text: Optional[str] = None
    for m in params.input or []:
        if getattr(m, "role", None) == "user":
            c = getattr(m, "content", None)
            if isinstance(c, str):
                last_text = c
            elif isinstance(c, list):
                # Multimodal user turns (e.g. vision rows) carry a content list;
                # join the text blocks so the judge still sees the question.
                texts: list[str] = []
                for block in c:
                    t = getattr(block, "text", None)
                    if t is None and isinstance(block, dict):
                        t = block.get("text")
                    if isinstance(t, str):
                        texts.append(t)
                if texts:
                    last_text = "\n".join(texts)
    text = (last_text or "").strip()
    if not text:
        return text
    # Optionally apply a regex to extract a portion of the question text.
    if question_extract_regex:
        try:
            matches = list(re.finditer(question_extract_regex, text, flags=re.MULTILINE | re.DOTALL))
        except re.error:
            matches = []
        if matches:
            m = matches[-1]  # Use the last match
            # Prefer first non-empty capturing group, else the entire match.
            groups = m.groups()
            if groups:
                for idx in range(1, len(groups) + 1):
                    gv = m.group(idx)
                    if isinstance(gv, str) and gv.strip() != "":
                        return gv.strip()
            return m.group(0).strip()
    return text


class LLMJudgeResourcesServer(SimpleResourcesServer):
    """Judge-only verifier using an LLM to compare answers."""

    # Each verification is one judge call: there is no session state to export,
    # and a checkpoint can re-run a verification after a crash instead of waiting for it.
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"

    config: LLMJudgeResourcesServerConfig

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if self.config.judge_endpoint_max_concurrency is not None:
            self._judge_endpoint_max_concurrency = asyncio.Semaphore(value=self.config.judge_endpoint_max_concurrency)
        else:
            self._judge_endpoint_max_concurrency = nullcontext()

        with open(self.config.judge_prompt_template_fpath, "r") as f:
            self._judge_prompt_template = f.read().strip()

    def _should_skip_for_length(self, body: LLMJudgeVerifyRequest, expected: str) -> bool:
        """Check if length threshold should skip second evaluation (rescue or swap).

        When length exceeds threshold AND per-record regex is present, second eval is redundant:
        - Already using full generation (no regex benefit from rescue)
        - Swap unreliable for long text

        Only applies when there's an actual per-record regex that was skipped due to length.
        """
        if not self.config.use_per_record_regex:
            return False
        if self.config.extraction_length_threshold is None:
            return False
        if len(expected) <= self.config.extraction_length_threshold:
            return False

        # Only skip if there's a per-record regex that would have been skipped
        if hasattr(body, "template_metadata") and isinstance(body.template_metadata, dict):
            if body.template_metadata.get("output_regex"):
                return True  # Per-record regex exists and was skipped due to length

        return False  # No per-record regex, length threshold doesn't apply

    def _get_extraction_regex(self, body: LLMJudgeVerifyRequest, expected: str) -> Optional[str]:
        """Determine which regex to use for extraction, considering per-record overrides and length threshold.

        Returns:
            - str: regex pattern to extract answer (default or per-record override)
            - None: use full generation (when length threshold exceeded)
        """
        extract_regex = self.config.response_extract_regex

        if self.config.use_per_record_regex:
            # Check for per-record regex override
            if hasattr(body, "template_metadata") and isinstance(body.template_metadata, dict):
                regex_override = body.template_metadata.get("output_regex")
                if regex_override:
                    extract_regex = regex_override

                    # Skip per-record regex for long expected answers (return None → full generation)
                    if self.config.extraction_length_threshold is not None:
                        if len(expected) > self.config.extraction_length_threshold:
                            extract_regex = None

        return extract_regex

    def _make_response(
        self, body: LLMJudgeVerifyRequest, expected: str, reward: float, evaluations: list
    ) -> LLMJudgeVerifyResponse:
        """Create verification response with reward and evaluations."""
        payload = body.model_dump()
        payload.pop("expected_answer", None)
        return LLMJudgeVerifyResponse(
            **payload, reward=reward, expected_answer=expected, judge_evaluations=evaluations
        )

    async def _handle_first_pass_failed(
        self,
        body: LLMJudgeVerifyRequest,
        expected: str,
        question: str,
        first_eval,
    ) -> LLMJudgeVerifyResponse:
        """Handle when first judge evaluation fails (returns not equal).

        Options:
        1. Skip rescue for long answers (already using full generation)
        2. Try rescue with full generation (for short answers with regex)
        3. Return immediate failure
        """
        # Skip rescue for long answers - already using full generation
        if self._should_skip_for_length(body, expected):
            return self._make_response(body, expected, reward=0.0, evaluations=[first_eval])

        # Try rescue if configured (only when per-record regex exists and could have failed)
        if (
            self.config.check_full_generation_on_fail
            and self.config.use_per_record_regex
            and hasattr(body, "template_metadata")
            and isinstance(body.template_metadata, dict)
            and body.template_metadata.get("output_regex")
        ):
            # Retry with full generation (no regex) - rescue from regex extraction failure
            generated_full = _extract_last_assistant_text(
                body, extract_regex=None, extraction_failure_message=self.config.msg_extraction_failure
            )
            second_equal, second_eval = await self._judge_verdict(
                question=question, expected_answer=expected, generated_answer=generated_full
            )

            reward = self.config.reward_if_full_generation_succeeds if second_equal else 0.0
            return self._make_response(body, expected, reward, [first_eval, second_eval])

        # No rescue - immediate failure
        return self._make_response(body, expected, reward=0.0, evaluations=[first_eval])

    async def _handle_first_pass_succeeded(
        self,
        body: LLMJudgeVerifyRequest,
        expected: str,
        question: str,
        generated: str,
        first_eval,
    ) -> LLMJudgeVerifyResponse:
        """Handle when first judge evaluation succeeds (returns equal).

        Options:
        1. Return immediate success (no swap check)
        2. Skip swap for long answers (unreliable for long text)
        3. Run swap check to detect positional bias
        """
        # No swap check configured
        if not self.config.check_twice_swap:
            return self._make_response(body, expected, reward=1.0, evaluations=[first_eval])

        # Skip swap for long answers
        if self._should_skip_for_length(body, expected):
            return self._make_response(body, expected, reward=1.0, evaluations=[first_eval])

        # Run swap check
        second_equal, second_eval = await self._judge_verdict(
            question=question, expected_answer=generated, generated_answer=expected
        )
        reward = 1.0 if second_equal else self.config.reward_if_swap_fails
        return self._make_response(body, expected, reward, [first_eval, second_eval])

    async def verify(self, body: LLMJudgeVerifyRequest) -> LLMJudgeVerifyResponse:
        """Verify model response by comparing with expected answer using LLM judge.

        Flow:
        1. Extract expected answer; reject empty or over-limit final text; extract question
        2. Determine extraction regex (per-record override, length threshold)
        3. Extract answer to judge (could be regex-extracted OR full generation)
        4. Run first judge evaluation on extracted answer
        5. Handle failure → rescue with full generation or immediate fail
        6. Handle success → swap check or immediate success
        """
        # Step 1: Check the raw final answer before applying extraction or calling the judge.
        expected = _extract_expected_answer(body) or ""
        answer = _extract_last_assistant_text(body, extract_regex=None)
        if not answer:
            result = self._make_response(body, expected, reward=0.0, evaluations=[])
            result.failure_reason = "empty_final_answer"
            return result
        if self.config.max_answer_chars is not None and len(answer) > self.config.max_answer_chars:
            result = self._make_response(body, expected, reward=0.0, evaluations=[])
            result.failure_reason = (
                f"final_answer_too_long: {len(answer)} characters exceeds {self.config.max_answer_chars}"
            )
            return result
        if not expected:
            # A row without its expected answer cannot be graded: the zero would measure the task data, not the answer.
            result = self._make_response(body, expected, reward=0.0, evaluations=[])
            result.mask_sample = True
            result.failure_kind = VERIFIER_ERROR
            result.failure_reason = "missing_expected_answer: the row has no expected_answer to judge against"
            return result
        question = _extract_question_text(body.responses_create_params, self.config.question_extract_regex)

        # Step 2: Determine extraction regex (None if long answer triggers threshold)
        extract_regex = self._get_extraction_regex(body, expected)

        # Step 3: Extract answer to judge
        # - If extract_regex is not None → regex-extracted answer
        # - If extract_regex is None (long answer) → full generation
        generated = _extract_last_assistant_text(
            body, extract_regex, extraction_failure_message=self.config.msg_extraction_failure
        )

        async def grade() -> LLMJudgeVerifyResponse:
            # Step 4: Run first judge evaluation
            first_equal, first_eval = await self._judge_verdict(
                question=question, expected_answer=expected, generated_answer=generated
            )

            # Step 5 & 6: Handle result based on first evaluation
            if not first_equal:
                return await self._handle_first_pass_failed(body, expected, question, first_eval)
            return await self._handle_first_pass_succeeded(body, expected, question, generated, first_eval)

        # Every judge pass (rescue and swap included) is a dependency of the returned grade.
        return await observe_llm_judge_grading(grade)

    async def _judge_verdict(
        self, *, question: str, expected_answer: str, generated_answer: str
    ) -> tuple[bool, JudgeEvaluation]:
        """Run one judge pass whose verdict the grade uses.

        A reply cut at the judge's own output limit, or one without a verdict, is no grade: the judge failed, not the
        answer. JudgeError makes judge_failsafe mask the row as judge_unparseable, and recovery re-judges it from the
        saved answer. A cut reply's label may come from text the judge had not finished, so it is not used either.
        """
        equal, evaluation = await self._generate_judge_evaluation(
            question=question, expected_answer=expected_answer, generated_answer=generated_answer
        )
        response = evaluation.response
        cut = response is not None and (response.status == "incomplete" or response.incomplete_details is not None)
        # A zero-token length stop scores not equal. A content filter can also stop before the first token.
        if (
            response is not None
            and response.incomplete_details is not None
            and response.incomplete_details.reason == "max_output_tokens"
            and response.usage is not None
            and response.usage.output_tokens == 0
        ):
            return False, evaluation
        if cut or evaluation.verdict_label is None:
            try:
                text = response.output[-1].content[-1].text
            except Exception:
                text = None
            reason = getattr(response.incomplete_details, "reason", None) if response is not None else None
            problem = f"reply was cut off ({reason or 'incomplete'})" if cut else "reply has no verdict"
            raise JudgeError(
                f"equivalence judge {problem}, parsing issues {evaluation.judgement_parsing_issues}: "
                f"{(text if isinstance(text, str) else '')[-500:]!r}",
                failure_kind=JUDGE_UNPARSEABLE,
            )
        if self.config.mask_unresolved_judgments and "conflicting_verdicts" in evaluation.judgement_parsing_issues:
            raise JudgeError(
                f"Unresolved equivalence judge verdict (status={getattr(response, 'status', None)!r}, "
                f"parsing issues={evaluation.judgement_parsing_issues})",
                failure_kind=JUDGE_UNPARSEABLE,
            )
        return equal, evaluation

    async def _generate_judge_evaluation(
        self, *, question: str, expected_answer: str, generated_answer: str
    ) -> tuple[bool, JudgeEvaluation]:
        cfg = self.config
        equal_label = cfg.judge_equal_label
        not_equal_label = cfg.judge_not_equal_label

        responses_create_params = cfg.judge_responses_create_params.model_copy(deep=True)
        prompt_template = self._judge_prompt_template
        system_message = cfg.judge_system_message

        user_prompt = prompt_template.format(
            question=question, expected_answer=expected_answer, generated_answer=generated_answer
        )

        msgs: list[NeMoGymEasyInputMessage] = []
        if system_message is not None and system_message != "":
            msgs.append(NeMoGymEasyInputMessage(role="system", content=system_message))
        msgs.append(NeMoGymEasyInputMessage(role="user", content=user_prompt))
        responses_create_params.input = msgs

        async with self._judge_endpoint_max_concurrency:
            # Let the shared verify-endpoint failsafe preserve exhausted judge
            # failures for `gym eval reverify --judge-failed-only`.
            judge_response = await call_judge(
                self.server_client,
                server_name=cfg.judge_model_server.name,
                url_path="/v1/responses",
                json=responses_create_params,
                response_model=NeMoGymResponse,
            )

        eval_record = JudgeEvaluation(
            responses_create_params=responses_create_params,
            response=judge_response,
            verdict_label=None,
        )

        def parse(text: str | None) -> tuple[str | None, list[str]]:
            return _parse_judge_verdict(
                text,
                equal_label,
                not_equal_label,
                truncated=judge_response.status == "incomplete",
                case_insensitive=cfg.judge_labels_case_insensitive,
            )

        complete_text = _completed_judge_text(judge_response)
        complete_label, complete_issues = parse(complete_text)
        label, issues = complete_label, complete_issues

        if not cfg.mask_unresolved_judgments:
            # Existing configurations grade only the closing content block.
            last = judge_response.output[-1] if judge_response.output else None
            text = (
                getattr(last.content[-1], "text", "")
                if getattr(last, "type", None) == "message" and last.content
                else None
            )
            if text != complete_text:
                label, issues = parse(text)
        if label is not None and label == complete_label and "conflicting_verdicts" not in complete_issues:
            record_parsed_judge_verdict()
        eval_record.verdict_label = label
        if issues or cfg.mask_unresolved_judgments:
            # A missing field tells aggregation to reconstruct the legacy last-block parse.
            eval_record.judgement_parsing_issues = issues
        return equal_label != not_equal_label and eval_record.verdict_label == equal_label, eval_record

    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        if not (self.config.report_slice_fields or self.config.report_slice_cross_fields):
            return await super().aggregate_metrics(body)
        # Slice aggregation is CPU work; keep request handling responsive.
        return await asyncio.to_thread(
            compute_aggregate_metrics,
            body.verify_responses,
            compute_metrics_fn=self.compute_metrics,
            compute_repeat_metrics_fn=self.compute_repeat_metrics,
            get_key_metrics_fn=self.get_key_metrics,
        )

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Aggregate parsing issues, recovering missing diagnostics from saved responses.

        Exclude service failures and records without diagnostics or a saved response.
        Count each rollout once, including runs with multiple judge passes.
        """
        kind_counts: Counter[str] = Counter()
        judged = 0
        rollouts_with_issues = 0
        for task in tasks:
            for rollout in task:
                issues: set[str] = set()
                measured = False
                for evaluation in rollout.get("judge_evaluations") or []:
                    if not evaluation or evaluation.get("verdict_label") == JUDGE_ERROR_LABEL:
                        continue
                    parsing_issues = evaluation.get("judgement_parsing_issues")
                    if parsing_issues is None:
                        response = evaluation.get("response")
                        if not isinstance(response, dict):
                            continue
                        # Preserve the verifier's last-output, last-content-block extraction.
                        try:
                            last_output = response["output"][-1]
                            text = (
                                last_output["content"][-1].get("text", "")
                                if last_output.get("type") == "message"
                                else None
                            )
                        except (KeyError, IndexError, TypeError, AttributeError):
                            text = None
                        _, parsing_issues = _parse_judge_verdict(
                            text,
                            self.config.judge_equal_label,
                            self.config.judge_not_equal_label,
                            truncated=response.get("status") == "incomplete",
                            case_insensitive=self.config.judge_labels_case_insensitive,
                        )
                    measured = True
                    issues.update(parsing_issues)

                if measured:
                    judged += 1
                    rollouts_with_issues += bool(issues)
                    kind_counts.update(issues)

        if not judged:
            return {}
        metrics = compute_slice_metrics(tasks, self.config.report_slice_fields, self.config.report_slice_cross_fields)
        metrics[JUDGEMENT_PARSING_ISSUE_RATE] = rollouts_with_issues / judged
        for kind, count in sorted(kind_counts.items()):
            metrics[f"{JUDGEMENT_PARSING_ISSUE_RATE}/{kind}"] = count / judged
        return metrics

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        """Add the parsing-issue rate and any per-label slice accuracies to the default mean metrics."""
        key = super().get_key_metrics(agent_metrics)
        if JUDGEMENT_PARSING_ISSUE_RATE in agent_metrics:
            key[JUDGEMENT_PARSING_ISSUE_RATE] = agent_metrics[JUDGEMENT_PARSING_ISSUE_RATE]
        key.update(
            {k: v for k, v in agent_metrics.items() if k.startswith(SLICES_PREFIX) and k.endswith("/mean/reward")}
        )
        return key


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=create_hle_verified_server,
    request_model=LLMJudgeVerifyRequest,
    cases_path=Path(__file__).parent / "tests/hle_verified_verifier_cases.jsonl",
    invoke=invoke_hle_verified,
)


if __name__ == "__main__":
    LLMJudgeResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = LLMJudgeResourcesServer.run_webserver()  # noqa: F401
