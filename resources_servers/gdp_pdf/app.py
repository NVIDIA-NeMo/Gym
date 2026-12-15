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
"""
GDP.pdf resources server — rubric-graded professional document reasoning.

Each task carries a rubric of atomic criteria (3-30 per task, 1,275 in total
across the 100-task benchmark). Every criterion is judged independently by an
LLM judge, mirroring Surge AI's own scorer (surge-ai/gdp-pdf,
``src/gdp_pdf/scorer.py``):

- One judge call per criterion, Chat Completions with a strict JSON schema
  (``score`` in ``{"0","1"}`` + ``rationale``). The judge sees the response,
  the task prompt, and that one criterion -- never the PDF or the criterion's
  type/severity/etc. metadata. Including the task prompt is a deliberate
  deviation from upstream (Surge's own scorer withholds it entirely).
- Output is parsed strictly (markdown-fence stripped, JSON-schema validated,
  score coerced to Decimal). A criterion passes iff
  ``score.round(4) >= 1.0``.
- Up to ``judge_max_attempts`` attempts (default 5, matching upstream's
  ``MAX_RETRIES=4``) on parse failure.

One deliberate divergence from upstream: Inspect AI's scorer can mark a
single unparseable criterion "unscored" (a NaN excluded from that one
metric's denominator) while every other criterion in the same response still
counts normally. NeMo Gym's ``reward`` is a required ``float`` with no
exclusion concept, so there is no equivalent granularity here: exhausting
retries on any criterion raises ``JudgeError`` for the *whole row*, which
``judge_failsafe`` routes to the failures sidecar -- excluded from
``all_pass`` and ``mean_criterion_pass`` alike, not just the former. Given
schema-constrained decoding, exhaustion should be rare.

By default ``reward`` is the fraction of criteria passed, matching
``mean_criterion_pass`` (upstream: ``mean_criteria``). The strict response-level
``all_pass`` score (1.0 only when every criterion passes) is reported alongside
it, and ``compute_metrics`` surfaces both. For training, ``reward_mode`` can make
the reward all-pass or a weighted mixture of the two; the rubric metrics are
reported the same way in every mode.
"""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import nullcontext
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, ClassVar, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymResponse,
)
from nemo_gym.metrics import compute_pass_majority_metrics, highest_k_metrics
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
    call_judge,
    is_judge_failure,
    record_parsed_judge_verdict,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


# What ``reward`` is: the fraction of criteria passed (the benchmark's default), all-pass, or
# (1 - mixed_reward_alpha) * fraction passed + mixed_reward_alpha * all-pass.
RewardMode = Literal["mean_criteria", "strict_pass", "mixed"]

# How rubric criteria are judged:
# - per_criterion: one judge call per criterion with task_prompt (Gym / AA default).
# - surge_batch: one judge call scoring all criteria in a single JSON object (yes/no + reasoning),
#   given only the final response and criteria (no task prompt), matching Surge AI's GDP.pdf v1.1 harness.
JudgeMode = Literal["per_criterion", "surge_batch"]


class GdpPdfConfig(BaseResourcesServerConfig):
    name: str = "gdp_pdf"

    # verify() reads only body.verifier_metadata (the rubric) and body.response
    # (the policy model's already-generated answer), never the source PDF or any
    # per-session state, so `gym eval reverify` (re-judge existing rollouts
    # without re-running the policy model) is safe.
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS

    judge_model_server: ModelServerRef
    judge_chat_create_params: NeMoGymChatCompletionCreateParamsNonStreaming

    judge_prompt_template_fpath: str = "prompt_templates/judge.txt"
    judge_mode: JudgeMode = "per_criterion"

    # Training reward. Evaluation keeps the default; all_pass and mean_criterion_pass are
    # reported in every mode.
    reward_mode: RewardMode = "mean_criteria"
    mixed_reward_alpha: float = Field(default=0.5, ge=0.0, le=1.0)

    # Optional training-only length shaping of the reasoning (chain of thought), never of the answer the judge
    # grades: no penalty up to ``reasoning_penalty_start_tokens`` reasoning tokens, then a penalty that grows
    # linearly to ``reasoning_penalty_max`` at ``reasoning_penalty_end_tokens`` and stays there. It is subtracted
    # from the reward of every rollout, passed or not, so a long failed attempt still ranks below a short one.
    # Off by default (start is None), so evaluation is unaffected. Reasoning tokens come from
    # ``response.usage.output_tokens_details.reasoning_tokens`` when the policy server reports them, otherwise
    # from the reasoning items' text length divided by ``reasoning_chars_per_token``.
    reasoning_penalty_start_tokens: Optional[int] = Field(default=None, ge=0)
    reasoning_penalty_end_tokens: Optional[int] = Field(default=None, ge=1)
    reasoning_penalty_max: float = Field(default=0.1, ge=0.0, le=1.0)
    reasoning_chars_per_token: float = Field(default=4.0, gt=0.0)

    @model_validator(mode="after")
    def _check_reasoning_penalty(self) -> "GdpPdfConfig":
        start, end = self.reasoning_penalty_start_tokens, self.reasoning_penalty_end_tokens
        if start is not None and (end is None or end <= start):
            raise ValueError(
                "reasoning_penalty_end_tokens must be set and greater than reasoning_penalty_start_tokens"
            )
        return self

    # Additional attempts after the first when the judge output fails to
    # parse; 5 total matches upstream's MAX_RETRIES=4.
    judge_max_attempts: int = 5

    # Bounds concurrent judge calls. A single task can fan out to 30 criteria.
    judge_endpoint_max_concurrency: Optional[int] = 16


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class GdpPdfVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: Optional[dict[str, Any]] = None


class CriterionEvaluation(BaseModel):
    """One judge call: what was asked, what came back, and the parsed verdict."""

    model_config = ConfigDict(extra="allow")

    index: Optional[int] = None
    criterion: str
    passed: bool = False
    score: Optional[str] = None
    rationale: Optional[str] = None
    chat_create_params: Optional[NeMoGymChatCompletionCreateParamsNonStreaming] = None
    response: Optional[NeMoGymChatCompletion] = None


class GdpPdfVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: Optional[dict[str, Any]] = None
    reward_mode: RewardMode = "mean_criteria"
    num_criteria: int = 0
    num_criteria_passed: int = 0
    all_pass: float = 0.0
    mean_criterion_pass: float = 0.0
    criterion_evaluations: list[CriterionEvaluation] = []
    # Set only when the reasoning-length penalty is on.
    reasoning_tokens: Optional[int] = None
    reasoning_tokens_source: Optional[Literal["usage", "text_estimate"]] = None
    reasoning_penalty: float = 0.0
    reward_before_reasoning_penalty: Optional[float] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_generated_answer(response: NeMoGymResponse) -> str:
    """Return the last assistant message text from the model response.

    Only ``message`` items are read, so chain-of-thought never reaches the judge:
    a correctly configured server (``--reasoning-parser qwen3``, ``muse_glimmer``,
    ...) emits reasoning as a separate ``reasoning`` item. Serve a thinking model
    WITHOUT a reasoning parser and it leaves the whole chain-of-thought inline in
    the message, which the judge would then grade as part of the answer.
    """
    for item in reversed(response.output):
        if getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant":
            content = getattr(item, "content", None)
            if isinstance(content, list):
                texts = [getattr(c, "text", "") for c in content if getattr(c, "type", None) == "output_text"]
                return "\n".join(t for t in texts if t).strip()
            if isinstance(content, str):
                return content.strip()
    return ""


def _reasoning_tokens(response: NeMoGymResponse, chars_per_token: float) -> tuple[int, str]:
    """Reasoning tokens of a response: the server's usage count, else an estimate from the reasoning text."""
    usage = getattr(response, "usage", None)
    details = (
        usage.get("output_tokens_details")
        if isinstance(usage, dict)
        else getattr(usage, "output_tokens_details", None)
    )
    count = (
        details.get("reasoning_tokens") if isinstance(details, dict) else getattr(details, "reasoning_tokens", None)
    )
    if type(count) is int and count >= 0:
        return count, "usage"
    chars = 0
    for item in response.output:
        if getattr(item, "type", None) == "reasoning":
            # Providers can return both the reasoning and a summary of the same text.
            content_chars = sum(len(part.text) for part in item.content or [])
            chars += content_chars or sum(len(part.text) for part in item.summary or [])
    return int(round(chars / chars_per_token)), "text_estimate"


def _reasoning_penalty(tokens: int, start: int, end: int, max_penalty: float) -> float:
    """0 up to ``start`` tokens, linear to ``max_penalty`` at ``end``, flat after."""
    if tokens <= start:
        return 0.0
    return max_penalty * min(1.0, (tokens - start) / (end - start))


class ParseError(ValueError):
    """Judge output failed strict parsing/validation."""


# Structured-output schema: the judge must return exactly these two keys.
# Mirrors upstream's ResponseSchema(individual_criteria_score).
_JUDGE_RESPONSE_JSON_SCHEMA = {
    "type": "object",
    "required": ["rationale", "score"],
    "properties": {
        "rationale": {
            "type": "string",
            "description": "Text describing the evaluation criterion",
        },
        "score": {
            "type": "string",
            "enum": ["0", "1"],
            "description": "Score value: '0' (does not satisfy) or '1' (perfectly satisfies)",
        },
    },
    "additionalProperties": False,
}

_FENCE_OPEN_RE = re.compile(r"\A```(?:json)?\s*", re.IGNORECASE)
_FENCE_CLOSE_RE = re.compile(r"\s*```\Z")


def _parse_criterion_result(raw_text: str) -> tuple[Decimal, str]:
    """Strict parse of the judge output. Returns ``(score, rationale)``.

    Strips markdown fences, requires valid JSON, and validates that ``score``
    is a number or string coercible to a decimal and ``rationale`` is a
    string. Raises ``ParseError`` on any violation so the caller can retry.
    """
    cleaned = _FENCE_CLOSE_RE.sub("", _FENCE_OPEN_RE.sub("", raw_text.strip()))
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ParseError(f"Invalid JSON: {e}") from e

    if not isinstance(payload, dict):
        raise ParseError("Judge output must be a JSON object")
    if "score" not in payload or "rationale" not in payload:
        raise ParseError("Judge output must contain 'score' and 'rationale'")
    raw_score = payload["score"]
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float, str)):
        raise ParseError("'score' must be a number or string")
    if not isinstance(payload["rationale"], str):
        raise ParseError("'rationale' must be a string")
    try:
        score = Decimal(str(raw_score).strip())
    except InvalidOperation as e:
        raise ParseError(f"'score' is not a valid decimal: {raw_score!r}") from e

    return score, payload["rationale"]


def _criterion_passes(score: Decimal) -> bool:
    """Pass condition: ``score.round(4) >= 1.0`` (half-up)."""
    return score.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP) >= 1


def _build_surge_batch_schema(keys: List[str]) -> dict[str, Any]:
    """Strict JSON schema for Surge v1.1 single-call rubric grading (c001..cNNN -> {score, reasoning})."""
    item_schema = {
        "type": "object",
        "required": ["score", "reasoning"],
        "properties": {
            "score": {
                "type": "string",
                "enum": ["yes", "no"],
                "description": "Binary verdict: 'yes' (perfectly satisfies) or 'no' (does not satisfy)",
            },
            "reasoning": {
                "type": "string",
                "description": "Specific, detailed rationale for the verdict",
            },
        },
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "required": list(keys),
        "properties": {key: item_schema for key in keys},
        "additionalProperties": False,
    }


def _parse_surge_batch_result(raw_text: str, keys: List[str]) -> dict[str, tuple[bool, str, str]]:
    """Strict parse of Surge v1.1 batch judge output. Returns ``{key: (passed, score, reasoning)}``."""
    cleaned = _FENCE_CLOSE_RE.sub("", _FENCE_OPEN_RE.sub("", raw_text.strip()))
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ParseError(f"Invalid JSON: {e}") from e

    if not isinstance(payload, dict):
        raise ParseError("Surge batch judge output must be a JSON object")

    parsed: dict[str, tuple[bool, str, str]] = {}
    for key in keys:
        if key not in payload:
            raise ParseError(f"Surge batch judge output missing criterion key {key!r}")
        entry = payload[key]
        if not isinstance(entry, dict):
            raise ParseError(f"Criterion {key!r} verdict must be a JSON object")
        raw_score = entry.get("score")
        reasoning = entry.get("reasoning")
        if not isinstance(raw_score, str):
            raise ParseError(f"Criterion {key!r} 'score' must be a string ('yes' or 'no')")
        norm_score = raw_score.strip().lower()
        if norm_score not in ("yes", "no"):
            raise ParseError(f"Criterion {key!r} 'score' must be 'yes' or 'no', got {raw_score!r}")
        if not isinstance(reasoning, str):
            raise ParseError(f"Criterion {key!r} 'reasoning' must be a string")
        parsed[key] = (norm_score == "yes", norm_score, reasoning)

    return parsed


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


class GdpPdfResourcesServer(SimpleResourcesServer):
    config: GdpPdfConfig

    def model_post_init(self, __context: Any) -> None:
        if self.config.judge_endpoint_max_concurrency is not None:
            self._judge_sem = asyncio.Semaphore(self.config.judge_endpoint_max_concurrency)
        else:
            self._judge_sem = nullcontext()

        with open(self.config.judge_prompt_template_fpath) as f:
            self._judge_prompt = f.read().strip()

    async def verify(self, body: GdpPdfVerifyRequest) -> GdpPdfVerifyResponse:
        meta = body.verifier_metadata or {}
        criteria = meta.get("criteria") or []
        generated = _extract_generated_answer(body.response)

        if not criteria:
            # A row without a rubric cannot be graded. Score it 0 and say so
            # rather than letting all([]) report a vacuous all-pass.
            return GdpPdfVerifyResponse(**body.model_dump(), reward=0.0, missing_rubric=True)

        if not generated:
            # Errored or empty attempts get no credit, per the published protocol.
            evaluations = [
                CriterionEvaluation(index=c.get("index"), criterion=str(c.get("criterion", "")), passed=False)
                for c in criteria
            ]
            return self._build_response(body, evaluations)

        task_prompt = str(meta.get("prompt", ""))

        async def grade() -> GdpPdfVerifyResponse:
            if self.config.judge_mode == "surge_batch":
                evaluations = await self._judge_criteria_surge_batch(criteria=criteria, generated_answer=generated)
            else:
                evaluations = list(
                    await asyncio.gather(
                        *(
                            self._judge_criterion(criterion=c, generated_answer=generated, task_prompt=task_prompt)
                            for c in criteria
                        )
                    )
                )
            return self._build_response(body, evaluations)

        return await observe_llm_judge_grading(grade)

    def _build_response(
        self, body: GdpPdfVerifyRequest, evaluations: List[CriterionEvaluation]
    ) -> GdpPdfVerifyResponse:
        num_passed = sum(1 for e in evaluations if e.passed)
        total = len(evaluations)
        mean_criterion_pass = num_passed / total
        all_pass = 1.0 if num_passed == total else 0.0
        reward = mean_criterion_pass
        if self.config.reward_mode == "strict_pass":
            reward = all_pass
        elif self.config.reward_mode == "mixed":
            alpha = self.config.mixed_reward_alpha
            reward = (1 - alpha) * mean_criterion_pass + alpha * all_pass
        shaping: dict[str, Any] = {}
        start = self.config.reasoning_penalty_start_tokens
        if start is not None:
            tokens, source = _reasoning_tokens(body.response, self.config.reasoning_chars_per_token)
            penalty = _reasoning_penalty(
                tokens, start, self.config.reasoning_penalty_end_tokens, self.config.reasoning_penalty_max
            )
            shaping = dict(
                reasoning_tokens=tokens,
                reasoning_tokens_source=source,
                reasoning_penalty=penalty,
                reward_before_reasoning_penalty=reward,
            )
            reward -= penalty
        return GdpPdfVerifyResponse(
            **body.model_dump(),
            **shaping,
            reward=reward,
            reward_mode=self.config.reward_mode,
            num_criteria=total,
            num_criteria_passed=num_passed,
            all_pass=all_pass,
            mean_criterion_pass=mean_criterion_pass,
            criterion_evaluations=evaluations,
        )

    async def _judge_criterion(
        self, *, criterion: dict, generated_answer: str, task_prompt: str
    ) -> CriterionEvaluation:
        """Judge one criterion, retrying parse failures up to judge_max_attempts.

        The judge sees ``generated_answer``, the task prompt, and the criterion text -- never the
        PDF or the criterion's type/severity/etc. metadata. Including the task prompt is a
        deliberate deviation from upstream (Surge's own scorer withholds it); it gives the judge
        context for criteria that are only meaningful relative to what was actually asked.
        """
        cfg = self.config
        criterion_text = str(criterion.get("criterion", ""))
        user_prompt = self._judge_prompt.format(
            response=generated_answer, criterion=criterion_text, task_prompt=task_prompt
        )

        params = cfg.judge_chat_create_params.model_copy(deep=True)
        params.messages = [{"role": "user", "content": user_prompt}]
        params.response_format = {  # type: ignore[assignment]
            "type": "json_schema",
            "json_schema": {
                "name": "individual_criteria_score",
                "strict": True,
                "schema": _JUDGE_RESPONSE_JSON_SCHEMA,
            },
        }

        evaluation = CriterionEvaluation(index=criterion.get("index"), criterion=criterion_text)

        last_error: Optional[Exception] = None
        for _attempt in range(cfg.judge_max_attempts):
            async with self._judge_sem:
                try:
                    judge_response = await call_judge(
                        self.server_client,
                        server_name=cfg.judge_model_server.name,
                        url_path="/v1/chat/completions",
                        json=params,
                        response_model=NeMoGymChatCompletion,
                    )
                except JUDGE_FAILURES as e:
                    if not is_judge_failure(e):
                        raise
                    print(f"[gdp_pdf] judge HTTP error: {e}", flush=True)
                    raise

            evaluation.chat_create_params = params
            evaluation.response = judge_response

            try:
                content = judge_response.choices[0].message.content
                if not isinstance(content, str) or not content.strip():
                    raise ParseError("judge returned no textual content")
                score, rationale = _parse_criterion_result(content)
            except (ParseError, IndexError, AttributeError) as e:
                last_error = e
                continue

            record_parsed_judge_verdict()
            evaluation.score = str(score)
            evaluation.rationale = rationale
            evaluation.passed = _criterion_passes(score)
            return evaluation

        # Every attempt failed to parse. Upstream marks just this criterion
        # "unscored" (excluded from mean_criteria, whole response excluded
        # from all_pass); Gym's reward:float has no such exclusion, so the
        # whole row is routed to the failures sidecar instead -- see the
        # module docstring.
        raise JudgeError(
            f"criterion {criterion.get('index')!r} unparseable after {cfg.judge_max_attempts} attempts: {last_error}"
        )

    async def _judge_criteria_surge_batch(
        self, *, criteria: List[dict], generated_answer: str
    ) -> List[CriterionEvaluation]:
        """Score every criterion for a rollout in a single judge call, matching Surge AI's GDP.pdf v1.1 harness.

        The judge receives only ``generated_answer`` and the numbered criteria (``c001``..``cNNN``) — never
        the task prompt or input PDF — and returns binary ``yes``/``no`` + ``reasoning`` per criterion.
        """
        cfg = self.config
        keys = [f"c{i + 1:03d}" for i in range(len(criteria))]
        criteria_block = "\n".join(f"{key}: {str(c.get('criterion', ''))}" for key, c in zip(keys, criteria))
        user_prompt = self._judge_prompt.format(response=generated_answer, criteria=criteria_block)

        params = cfg.judge_chat_create_params.model_copy(deep=True)
        params.messages = [{"role": "user", "content": user_prompt}]
        params.response_format = {  # type: ignore[assignment]
            "type": "json_schema",
            "json_schema": {
                "name": "surge_rubric_scores",
                "strict": True,
                "schema": _build_surge_batch_schema(keys),
            },
        }

        last_error: Optional[Exception] = None
        for _attempt in range(cfg.judge_max_attempts):
            async with self._judge_sem:
                try:
                    judge_response = await call_judge(
                        self.server_client,
                        server_name=cfg.judge_model_server.name,
                        url_path="/v1/chat/completions",
                        json=params,
                        response_model=NeMoGymChatCompletion,
                    )
                except JUDGE_FAILURES as e:
                    if not is_judge_failure(e):
                        raise
                    print(f"[gdp_pdf] surge_batch judge HTTP error: {e}", flush=True)
                    raise

            try:
                content = judge_response.choices[0].message.content
                if not isinstance(content, str) or not content.strip():
                    raise ParseError("judge returned no textual content")
                verdicts = _parse_surge_batch_result(content, keys)
            except (ParseError, IndexError, AttributeError) as e:
                last_error = e
                continue

            record_parsed_judge_verdict()
            evaluations: List[CriterionEvaluation] = []
            for idx, (key, c) in enumerate(zip(keys, criteria)):
                passed, score, reasoning = verdicts[key]
                evaluations.append(
                    CriterionEvaluation(
                        index=c.get("index"),
                        criterion=str(c.get("criterion", "")),
                        passed=passed,
                        score=score,
                        rationale=reasoning,
                        # Store the shared batch prompt/response once to avoid duplicating it N times per row.
                        chat_create_params=params if idx == 0 else None,
                        response=judge_response if idx == 0 else None,
                    )
                )
            return evaluations

        raise JudgeError(
            f"surge_batch rubric ({len(criteria)} criteria) unparseable after {cfg.judge_max_attempts} attempts: "
            f"{last_error}"
        )

    # -------------------------------------------------------------------------
    # Aggregate metrics
    # -------------------------------------------------------------------------

    @staticmethod
    def _score_fn(r: Dict[str, Any]) -> Dict[str, float]:
        # Fall back to reward for rollouts produced before all_pass became an
        # explicit field. New rollouts always serialize both metrics.
        return {
            "all_pass": float(r.get("all_pass", r.get("reward", 0.0))),
            "mean_criterion_pass": float(r.get("mean_criterion_pass", r.get("reward", 0.0))),
        }

    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Overall all-pass / mean-pass metrics plus a per-domain breakdown."""
        overall, _, _, _ = compute_pass_majority_metrics(tasks, score_fn=self._score_fn)

        subsets: Dict[str, List[List[Dict[str, Any]]]] = {}
        for task_rollouts in tasks:
            domain = ((task_rollouts[0].get("verifier_metadata") or {}).get("domain")) if task_rollouts else None
            if domain:
                subsets.setdefault(str(domain), []).append(task_rollouts)

        metrics: Dict[str, Any] = {**overall}
        for domain, subset_tasks in subsets.items():
            subset_metrics, _, _, _ = compute_pass_majority_metrics(subset_tasks, score_fn=self._score_fn)
            for key, value in subset_metrics.items():
                if key == "per_sample_aggregate":
                    continue
                metrics[f"{domain}/{key}"] = value

        return metrics

    def get_key_metrics(self, agent_metrics: Dict[str, Any]) -> Dict[str, Any]:
        key: Dict[str, Any] = {}
        for name in ("mean/input_tokens", "mean/output_tokens"):
            if name in agent_metrics:
                key[name] = agent_metrics[name]
        score_names = ["all_pass", "mean_criterion_pass"]
        key.update(highest_k_metrics(agent_metrics, "pass@1[avg-of-{k}]", score_names=score_names))
        key.update(highest_k_metrics(agent_metrics, "pass@{k}", score_names=score_names))
        return key


if __name__ == "__main__":
    GdpPdfResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = GdpPdfResourcesServer.run_webserver()  # noqa: F401
