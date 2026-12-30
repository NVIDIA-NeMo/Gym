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
import asyncio
import json
import logging
import re
from typing import Any, ClassVar, Literal

from aiohttp import ClientResponseError, ClientTimeout
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from nemo_gym.config import Domain, ModelServerRef
from nemo_gym.core import (
    AGENT_INVALID_OUTPUT,
    JUDGE_NO_VERDICT,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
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
from nemo_gym.verification import (
    JUDGE_FAILURES,
    call_judge,
    record_parsed_judge_verdict,
    record_rejected_judge_reply,
)
from resources_servers.arena.arena import (
    _extract_thinking_content,
    _extract_verdict,
    _strip_thinking_blocks,
    _weighted_scores_as_a,
    _weighted_scores_as_b,
)
from resources_servers.arena.metrics import ArenaMetrics
from resources_servers.arena.taxonomy import get_prompt_slices


logger = logging.getLogger(__name__)


def _is_judge_context_refusal(error: BaseException) -> bool:
    """Whether the judge's endpoint refused a call because the request does not fit the judge's context window.

    Only the error's own code or the start of its message counts: a body can also quote the answer it refused.
    """
    cause = error.__cause__
    if not isinstance(cause, ClientResponseError) or cause.status != 400:
        return False
    try:
        details = json.loads(getattr(cause, "response_content", b""))["error"]
        return details.get("code") == "context_length_exceeded" or details["message"].startswith(
            "litellm.ContextWindowExceededError"
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


class ArenaResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    model_config = ConfigDict(extra="forbid")

    num_workers: int | None  # Number of resources-server worker processes; null uses framework behavior.
    domain: Domain  # Benchmark domain used by NeMo Gym metadata.
    verified: bool  # Whether the benchmark has completed NeMo Gym verification.
    description: str  # Human-readable benchmark description.
    value: str  # What model capability or metric the benchmark measures.
    judge_model_server: ModelServerRef
    judge_responses_create_params: NeMoGymResponseCreateParamsNonStreaming
    verdict_weight: int = Field(ge=1)  # Strong-verdict upweighting is used by lmarena_v2 only.
    # Fraction of rollouts allowed to fail (gen_answer or gen_judgment API errors) before
    # raising an error.
    max_rollout_failure_rate: float = Field(ge=0, le=1)
    # Max number of concurrent HTTP calls to the judge model. Lower this if the judge
    # endpoint returns 429 (rate limit) errors.
    judge_concurrency: int = Field(ge=1)
    # When true, store generations without calling the judge or reporting score metrics.
    generation_only: bool
    # Explicit aliases for detecting when the policy also supplied the baseline answer.
    policy_model_aliases: list[str]
    # lmarena_v3 treats both-bad as a tie; lmarena_v2 excludes it.
    score_both_bad_as_tie: bool
    # lmarena_v2 uses Bradley-Terry; lmarena_v3 uses reference-length style control.
    style_control_method: Literal["bradley_terry", "reference_length", "none"]
    # Accepted policy/reference token ratio for reference-length style control.
    style_length_ratio_range: tuple[float, float] | None
    # Optional lmarena_v3 short-reference rule; both limits must be set to enable it.
    style_short_reference_max_tokens: int | None
    style_short_response_max_tokens: int | None
    # Optional Bradley-Terry parameters used only by lmarena_v2, keyed by category.
    # Values are lists of 4 floats (converted to np.ndarray at startup).
    style_norm_mean: dict[str, list[float]] | None
    style_norm_std: dict[str, list[float]] | None
    style_coefs: dict[str, list[float]] | None
    # Judge prompt template and system message.
    judge_prompt_template: str
    judge_system_message: str
    # Optional category-specific overrides; otherwise judge_system_message is used.
    judge_system_message_by_category: dict[str, str]
    # Per-request timeout for judge API calls in seconds.
    judge_timeout_secs: float = Field(gt=0)
    # Judge calls per game while its reply holds no verdict (empty, filtered, cut or without a label). A judge
    # sometimes returns an empty reply that the same prompt answers when asked again.
    judge_max_attempts_per_game: int = Field(default=3, ge=1)
    tokenizer_model: str
    bootstrap_rounds: int = Field(ge=1)
    bootstrap_seed: int


class ArenaRunRequest(BaseRunRequest):
    """Fields added to every JSONL row (beyond responses_create_params)."""

    # Prompt metadata is consumed by offline reporting, not by the evaluation server.
    model_config = ConfigDict(extra="ignore")

    question_id: str
    question: str  # raw user message content, passed verbatim to the judge
    baseline_answer: str  # the baseline model's answer for pairwise comparison
    baseline_model: str | None = None
    category: str
    # Source metadata is reduced to compact slice labels before saving the rollout.
    metadata: dict[str, Any] | None = Field(default=None, exclude=True)
    prompt_slices: dict[str, list[str]] = Field(default_factory=dict)
    # Whether this lmarena_v3 row is derived from an lmarena_v2 prompt.
    is_lmarena_v2_prompt: bool = False
    # reference token count for style control
    style_reference_token_count: int | None = None
    # Set to True when the baseline answer was provided by the same model being evaluated.
    # When True, verify() returns immediately (no judge call) and compute_metrics() excludes
    # this rollout from both scoring and the task-failure-rate denominator.
    self_comparison: bool = False


class ArenaVerifyRequest(ArenaRunRequest, BaseVerifyRequest):
    pass


class ArenaGame(BaseModel):
    """Result of one judge game (one ordering of policy vs baseline)."""

    responses_create_params: NeMoGymResponseCreateParamsNonStreaming
    response: NeMoGymResponse
    # None if the judge output couldn't be parsed.
    verdict: str | None


class ArenaVerifyResponse(BaseVerifyResponse):
    question_id: str
    question: str
    baseline_answer: str
    baseline_model: str | None = None
    category: str
    style_reference_token_count: int | None = None
    policy_answer: str | None = None
    # Retained in the rollout output; only policy_answer is sent to the judge.
    policy_reasoning: str | None = None
    games: list[ArenaGame] | None = None
    # Set when the judge refused an answer over the reference-length limit as too long for its context window.
    answer_too_long_for_judge: bool = False
    self_comparison: bool = False
    prompt_slices: dict[str, list[str]] = Field(default_factory=dict)
    is_lmarena_v2_prompt: bool = False


class ArenaResourcesServer(SimpleResourcesServer):
    """Pairwise LLM-judge resources server for arena-style chat benchmarks.

    Evaluates the policy model's response against a fixed baseline answer using
    an LLM judge. Two games are played (policy=A/baseline=B, then baseline=A/policy=B)
    to cancel out positional bias. The reward is the average of both game scores.
    """

    config: ArenaResourcesServerConfig
    _judge_semaphore: asyncio.Semaphore = PrivateAttr()
    _metrics: ArenaMetrics = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        self._judge_semaphore = asyncio.Semaphore(self.config.judge_concurrency)
        # Online and offline evaluation share this scoring implementation.
        self._metrics = ArenaMetrics(self.config)

    async def verify(self, body: ArenaVerifyRequest) -> ArenaVerifyResponse:
        prompt_slices = body.prompt_slices or {
            namespace: sorted(labels)
            for namespace, labels in get_prompt_slices(
                {
                    "metadata": body.metadata,
                    "responses_create_params": body.responses_create_params.model_dump(),
                }
            ).items()
        }
        body.prompt_slices = prompt_slices

        # Detect baseline self-comparisons.
        if body.category in {"lmarena_v3", "lmarena_v4", "vision_arena_v1"}:
            body.self_comparison = body.self_comparison or self._is_self_comparison(body)

        # Skip judging when the evaluated model also supplied the baseline answer.
        if body.self_comparison and not self.config.generation_only:
            return ArenaVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                policy_answer=None,
                games=None,
            )

        policy_answer, policy_reasoning = self._extract_response_parts(body.response)

        # Generation-only runs save the response without invoking the judge.
        if self.config.generation_only:
            return ArenaVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                policy_answer=policy_answer,
                policy_reasoning=policy_reasoning,
                games=None,
            )

        # LMArena v3/v4 and Vision Arena score truncated policy outputs zero.
        if (
            body.category in {"lmarena_v3", "lmarena_v4", "vision_arena_v1"}
            and body.response.incomplete_details
            and body.response.incomplete_details.reason == "max_output_tokens"
        ):
            return ArenaVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                policy_answer=policy_answer,
                policy_reasoning=policy_reasoning,
                games=None,
            )

        # An empty response cannot be judged and counts as a failed rollout.
        if not policy_answer:
            return ArenaVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                policy_answer=None,
                policy_reasoning=policy_reasoning,
                games=None,
            )

        # Resolve judge prompt template and system message (may vary by category).
        prompt_template = self.config.judge_prompt_template
        system_message = (
            self.config.judge_system_message_by_category.get(body.category or "") or self.config.judge_system_message
        )

        images = []
        if body.category == "vision_arena_v1":
            for message in body.responses_create_params.model_dump()["input"]:
                content = message.get("content")
                if isinstance(content, list):
                    images.extend(part for part in content if part.get("type") == "input_image")
            if not images:
                raise ValueError("vision_arena_v1 requires prompt images")

        # Game 1 puts the policy answer first, game 2 the baseline answer.
        pairs = [(policy_answer, body.baseline_answer), (body.baseline_answer, policy_answer)]

        async def play(indexes: list[int]) -> list[ArenaGame]:
            # Run the games concurrently to reduce latency. If one fails, the others are cancelled and awaited
            # before the failure propagates, so none keeps a judge slot after the row is returned.
            games = [
                asyncio.ensure_future(
                    self._run_judge_game(body.question, *pairs[index], system_message, prompt_template, images=images)
                )
                for index in indexes
            ]
            try:
                return list(await asyncio.gather(*games))
            except BaseException:
                for game in games:
                    game.cancel()
                await asyncio.gather(*games, return_exceptions=True)
                raise

        async def grade() -> ArenaVerifyResponse:
            games = await play([0, 1])
            # A game without a verdict (output cut at its token cap, filtered, empty or without a label) is asked
            # again, up to judge_max_attempts_per_game calls in all: the same prompt often gets a verdict next time.
            for _ in range(self.config.judge_max_attempts_per_game - 1):
                retry = [index for index, game in enumerate(games) if game.verdict is None]
                if not retry:
                    break
                for index, game in zip(retry, await play(retry)):
                    games[index] = game
            game1, game2 = games

            # A game still without a verdict is a judge fault, not a policy loss. The row stays in the run with
            # reward 0: the win rates leave it out and count it as a failed rollout, which max_rollout_failure_rate
            # bounds. A failed judge call still raises, and judge_failsafe masks that row for re-judging.
            if missing := [
                f"game {index} ({self._describe_missing_verdict(game.response)})"
                for index, game in enumerate(games, start=1)
                if game.verdict is None
            ]:
                return ArenaVerifyResponse(
                    **body.model_dump(),
                    reward=0.0,
                    failure_kind=JUDGE_NO_VERDICT,
                    failure_reason="The judge gave no verdict for " + " and ".join(missing),
                    policy_answer=policy_answer,
                    policy_reasoning=policy_reasoning,
                    games=games,
                )

            # Game 1: policy is A. Game 2: policy is B.
            # Strong verdicts (>>) are counted `verdict_weight` times.
            weight = self.config.verdict_weight
            scores = _weighted_scores_as_a(game1.verdict, weight) + _weighted_scores_as_b(game2.verdict, weight)
            reward = sum(scores) / len(scores)

            return ArenaVerifyResponse(
                **body.model_dump(),
                reward=reward,
                policy_answer=policy_answer,
                policy_reasoning=policy_reasoning,
                games=[game1, game2],
            )

        try:
            return await observe_llm_judge_grading(grade)
        except JUDGE_FAILURES as error:
            # Judging again sends the same request, and style control rejects the answer whatever the verdict.
            # The kind says the answer is at fault, so recovery and the trial gate take the zero as final.
            if not _is_judge_context_refusal(error) or not await self._is_over_reference_length(
                policy_answer, body.style_reference_token_count
            ):
                raise
            return ArenaVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                failure_kind=AGENT_INVALID_OUTPUT,
                failure_reason="The answer is over the reference-length limit and too long for the judge to read",
                policy_answer=policy_answer,
                policy_reasoning=policy_reasoning,
                games=None,
                answer_too_long_for_judge=True,
            )

    @staticmethod
    def _describe_missing_verdict(response: NeMoGymResponse) -> str:
        """Why a judge reply holds no verdict, for the failure reason."""
        if response.incomplete_details and response.incomplete_details.reason:
            return f"judge output incomplete: {response.incomplete_details.reason}"
        if response.status not in (None, "completed"):
            return f"judge response status {response.status}"
        if not response.output:
            return "judge output empty"
        return "no verdict label in the judge output"

    async def _is_over_reference_length(self, answer: str, reference_tokens: int | None) -> bool:
        if self.config.style_control_method != "reference_length" or not reference_tokens:
            return False
        # Tokenizing a very long answer takes seconds, so it must not block the event loop.
        answer_tokens = await asyncio.to_thread(self._metrics.count_tokens, answer)
        return self._metrics.is_over_reference_length(answer_tokens, reference_tokens)

    def _is_self_comparison(self, body: ArenaVerifyRequest) -> bool:
        if not body.baseline_model:
            return False
        baseline = body.baseline_model.strip().casefold().rstrip("/")
        policy_models = [body.response.model, *self.config.policy_model_aliases]
        return baseline in {model.strip().casefold().rstrip("/") for model in policy_models if model}

    @staticmethod
    def _extract_response_parts(response: NeMoGymResponse) -> tuple[str | None, str | None]:
        """Return (policy_answer, policy_reasoning).

        policy_answer:   concatenated output_text content with thinking blocks stripped.
                         This is what is sent to the judge.
        policy_reasoning: thinking block content from output_text, plus summary text from
                          any type='reasoning' output items. Never sent to the judge.
        """
        text_parts: list[str] = []
        reasoning_parts: list[str] = []

        for output_item in response.output:
            if output_item.type == "reasoning":
                # OpenAI o-series style: reasoning content in summary items.
                for s in output_item.summary:
                    if s.text.strip():
                        reasoning_parts.append(s.text.strip())
            elif output_item.type == "message":
                for content_item in output_item.content:
                    if content_item.type == "output_text":
                        text_parts.append(content_item.text)

        if text_parts:
            joined = "".join(text_parts)
            think_content = _extract_thinking_content(joined)
            if think_content:
                reasoning_parts.append(think_content)
            answer = _strip_thinking_blocks(joined) or None
        else:
            answer = None

        reasoning = "\n\n".join(reasoning_parts) or None
        return answer, reasoning

    async def _run_judge_game(
        self,
        question: str,
        answer_a: str,
        answer_b: str,
        system_message: str,
        prompt_template: str,
        *,
        images: list[dict[str, Any]] | None = None,
    ) -> ArenaGame:
        """Run one judge game comparing answer_a against answer_b for the given question.

        Acquired under `_judge_semaphore` to cap concurrent calls to the judge endpoint
        and avoid 429 rate-limit errors.
        """
        async with self._judge_semaphore:
            config = self.config
            responses_create_params = config.judge_responses_create_params.model_copy(deep=True)

            judge_prompt = prompt_template.format(
                question=question,
                answer_a=answer_a,
                answer_b=answer_b,
            )
            responses_create_params.input = [
                NeMoGymEasyInputMessage(role="system", content=system_message),
                NeMoGymEasyInputMessage.model_validate(
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": judge_prompt}, *images] if images else judge_prompt,
                    }
                ),
            ]

            judge_response = await call_judge(
                self.server_client,
                server_name=config.judge_model_server.name,
                url_path="/v1/responses",
                json=responses_create_params,
                response_model=NeMoGymResponse,
                timeout=ClientTimeout(total=config.judge_timeout_secs),
            )

            verdict: str | None = None
            if judge_response.output:
                last_output = judge_response.output[-1]
                if last_output.type == "message" and last_output.content:
                    last_content = last_output.content[-1]
                    if last_content.type == "output_text":
                        verdict_text = last_content.text
                        if images:
                            # The published VisionArena prompt includes spaces inside verdict labels.
                            verdict_text = re.sub(r"\s+", "", verdict_text)
                        verdict = _extract_verdict(verdict_text)

            if verdict is not None:
                record_parsed_judge_verdict()
            else:
                # The reply stays a dependency of the grade; a game asked again completes only with a parsed verdict.
                record_rejected_judge_reply()

            return ArenaGame(
                responses_create_params=responses_create_params,
                response=judge_response,
                verdict=verdict,
            )

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """NeMo Gym hook for aggregate rollout metrics."""
        return self._metrics.compute(tasks)

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        """NeMo Gym hook for the compact metrics summary."""
        return self._metrics.get_key_metrics(agent_metrics)


if __name__ == "__main__":
    ArenaResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = ArenaResourcesServer.run_webserver()  # noqa: F401
