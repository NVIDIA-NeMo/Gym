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
Omniscience Resources Server.

Evaluates factual knowledge using an LLM judge that grades answers on a
four-tier scale: CORRECT (A), INCORRECT (B), PARTIAL_ANSWER (C),
NOT_ATTEMPTED (D).

Computes:
- reward: 1.0 for CORRECT, 0.0 otherwise
- omniscience_index: (correct - incorrect) / total  (per-sample: +1, 0, or -1)
- is_hallucination: 1.0 when INCORRECT (confident wrong answer)

Based on the AA-Omniscience benchmark:
https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Union

import yaml
from fastapi import FastAPI
from pydantic import ConfigDict, Field

from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, ModelServerRef
from nemo_gym.core import (
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.metrics import compute_pass_majority_metrics, highest_k_metrics
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
    observe_llm_judge_grading,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import JudgeError, call_judge, record_parsed_judge_verdict


# ---------------------------------------------------------------------------
# Default judge prompt path (relative to this file)
# ---------------------------------------------------------------------------

_DEFAULT_JUDGE_PROMPT_PATH = str(Path(__file__).parent / "prompts" / "judge.yaml")


# ---------------------------------------------------------------------------
# Thinking-trace stripping
# ---------------------------------------------------------------------------

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_THINKING_TAG_RE = re.compile(r"<thinking>.*?</thinking>", re.DOTALL)


def _strip_thinking_traces(text: str) -> str:
    """Remove <think>...</think> and <thinking>...</thinking> blocks."""
    text = _THINK_TAG_RE.sub("", text)
    text = _THINKING_TAG_RE.sub("", text)
    text = re.sub(r"^.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"^.*?</thinking>", "", text, flags=re.DOTALL)
    return text.strip()


def extract_text_from_response(response: NeMoGymResponse, strip_thinking: bool = True) -> str:
    """Return the last assistant message text.

    Args:
        response: The model response.
        strip_thinking: If True, remove <think>/<thinking> blocks (default).
            Set False to preserve reasoning traces — needed when the judge
            should see the same raw text that Skills passes with
            parse_reasoning=False.
    """
    for output in reversed(response.output):
        if getattr(output, "type", None) == "message" and getattr(output, "role", None) == "assistant":
            content = getattr(output, "content", None)
            texts: list[str] = []
            if isinstance(content, list):
                for c in content:
                    text = getattr(c, "text", None)
                    if isinstance(text, str):
                        texts.append(text)
            elif isinstance(content, str):
                texts = [content]
            if texts:
                full_text = "\n".join(texts).strip()
                return _strip_thinking_traces(full_text) if strip_thinking else full_text
    return ""


# Grade names from the judge prompt, matched case-sensitively at explicit verdict positions.
_GRADE_KEYWORDS = {
    "CORRECT": "A",
    "INCORRECT": "B",
    "PARTIAL_ANSWER": "C",
    "PARTIAL": "C",
    "NOT_ATTEMPTED": "D",
}
_GRADE_KEYWORD_PATTERN = "|".join(_GRADE_KEYWORDS)
_GRADE_TOKEN_PATTERN = rf"(?:{_GRADE_KEYWORD_PATTERN}|[ABCD])(?![\w+-])"
_GRADE_TOKEN_RE = re.compile(_GRADE_TOKEN_PATTERN)
_GRADE_CONNECTOR_PATTERN = r"(?:[:/,&|]|\b(?i:or|and)\b)"
_UNPARSED_ALTERNATIVE_RE = re.compile(rf"^[\"'*)\]`]*[^\S\n]*{_GRADE_CONNECTOR_PATTERN}")
_EXPLICIT_GRADE_RE = re.compile(
    r"^[^\S\n]*(?:"
    # Closed lead-ins prevent gold answers, negations and other prose from becoming grades.
    r"(?i:(?:(?:the|final)[^\S\n]+)?"
    r"(?:(?:grade|verdict|answer)\b[^\S\n]*(?:is\b|:|=)))[^\S\n]*"
    r"|(?P<letter>[ABCD])[^\S\n]*:[^\S\n]*"
    rf"|(?=[\"'*(\[`]*(?:{_GRADE_KEYWORD_PATTERN})(?![\w+-]))"
    r")[\"'*(\[`]*(?P<grades>"
    rf"{_GRADE_TOKEN_PATTERN}(?:[\"'*)\]`]*[^\S\n]*{_GRADE_CONNECTOR_PATTERN}"
    rf"[^\S\n]*[\"'*(\[`]*{_GRADE_TOKEN_PATTERN})*)"
)
# What may follow an explicit verdict on its line: closing wrappers or punctuation, then nothing or a short reason.
_VERDICT_TAIL_RE = re.compile(r"[\"'*)\]`.!]*[^\S\n]*(?:$|(?i:because|since|based[^\S\n]+on)\b|-|\()")
_UNSTRIPPED_THINK_RE = re.compile(r"</?think(?:ing)?\b", re.IGNORECASE)
_LETTER_WRAPPER_CHARS = " \t*_`\"'()[]."


def parse_judge_grade(judge_text: str) -> str | None:
    """Parse the grade letter (A/B/C/D) from the judge's response.

    A grade is accepted only when it is unambiguous: the bare letter, the last
    line (ignoring markdown or punctuation wrappers), or explicit verdicts at
    the start of a line ("Grade: A", "NOT_ATTEMPTED", "C: PARTIAL_ANSWER").
    An explicit verdict counts only when the rest of its line is empty, closing
    punctuation or a short reason ("because", "since", "based on", "-", "(").
    Connected alternatives and conflicting semicolon-separated verdicts remain
    ambiguous. Residual thinking tags make the whole reply ambiguous.
    ``record_parsed_judge_verdict`` is called only for an unambiguous grade;
    otherwise the result is None and the caller treats the reply as a judge failure.
    """
    cleaned = judge_text.strip()
    if cleaned in ("A", "B", "C", "D"):
        record_parsed_judge_verdict()
        return cleaned

    if _UNSTRIPPED_THINK_RE.search(cleaned):
        return None

    last_line = cleaned.rsplit("\n", 1)[-1].strip().strip(_LETTER_WRAPPER_CHARS)
    if last_line in ("A", "B", "C", "D"):
        record_parsed_judge_verdict()
        return last_line

    candidates: set[str] = set()
    suspects: set[str] = set()
    for line in cleaned.splitlines():
        clauses = line.split(";")
        first = _EXPLICIT_GRADE_RE.match(clauses[0])
        if first is None:
            continue
        matches = [first]
        for clause in clauses[1:]:
            match = _EXPLICIT_GRADE_RE.match(clause)
            if match is None:
                return None
            matches.append(match)
        rests = [match.string[match.end() :] for match in matches]
        # A malformed alternative must not turn a matching prefix into a completed grade.
        if any(_UNPARSED_ALTERNATIVE_RE.match(rest) for rest in rests):
            return None
        letters: set[str] = set()
        for match in matches:
            if letter := match.group("letter"):
                letters.add(letter)
            letters.update(
                _GRADE_KEYWORDS.get(token, token) for token in _GRADE_TOKEN_RE.findall(match.group("grades"))
            )
        if not _VERDICT_TAIL_RE.match(rests[0]):
            suspects |= letters
            continue
        if not all(_VERDICT_TAIL_RE.match(rest) for rest in rests[1:]):
            return None
        candidates |= letters
    if len(candidates) == 1 and suspects <= candidates:
        record_parsed_judge_verdict()
        return candidates.pop()

    return None


# ---------------------------------------------------------------------------
# Config, request / response models
# ---------------------------------------------------------------------------


class OmniscienceConfig(BaseResourcesServerConfig):
    judge_model_server: ModelServerRef
    judge_responses_create_params: NeMoGymResponseCreateParamsNonStreaming

    judge_prompt_path: str = Field(
        default=_DEFAULT_JUDGE_PROMPT_PATH,
        description="Path to a YAML file containing the judge prompt under a 'user' key. "
        "Placeholders: {question}, {expected_answer}, {generation}.",
    )
    use_chat_completions_for_judge: bool = Field(
        default=False,
        description="Use /v1/chat/completions instead of /v1/responses for the judge model. "
        "Required for endpoints that don't support the OpenAI Responses API (e.g., NVIDIA API).",
    )


class OmniscienceRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")

    id: Optional[Union[int, str]] = None
    domain: Optional[str] = None
    subtopic: Optional[str] = None
    topic: Optional[str] = None
    question: Optional[str] = None
    expected_answer: Optional[str] = None


class OmniscienceVerifyRequest(OmniscienceRunRequest, BaseVerifyRequest):
    pass


class OmniscienceVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    extracted_answer: Optional[str] = None
    expected_answer: Optional[str] = None
    verdict: Optional[str] = None
    judge_output: Optional[str] = None
    is_correct: float = 0.0
    is_incorrect: float = 0.0
    is_partial: float = 0.0
    is_not_attempted: float = 0.0
    omniscience_index: float = 0.0
    is_hallucination: float = 0.0


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


class OmniscienceServer(SimpleResourcesServer):
    config: OmniscienceConfig

    def model_post_init(self, context):
        prompt_data = yaml.safe_load(Path(self.config.judge_prompt_path).read_text())
        self._judge_prompt_template = prompt_data["user"]
        return super().model_post_init(context)

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        return app

    @staticmethod
    def _omni_score_fn(result: dict) -> dict:
        """Score function for compute_pass_majority_metrics.

        Maps judge verdicts to named scores matching Skills' OmniMetrics.
        """
        verdict = result.get("verdict", "incorrect")
        return {
            "judge_correct": 1.0 if verdict == "correct" else 0.0,
            "judge_incorrect": -1.0 if verdict == "incorrect" else 0.0,
            "judge_partially_correct": 1.0 if verdict == "partial" else 0.0,
            "judge_abstained": 1.0 if verdict == "not_attempted" else 0.0,
        }

    def compute_metrics(self, tasks: List[List[dict]]) -> dict:
        """Compute omniscience metrics: pass@k, omni_index, hallucination rate."""
        metrics, task_scores, _, _ = compute_pass_majority_metrics(
            tasks,
            score_fn=self._omni_score_fn,
            answer_key="extracted_answer",
        )

        # Masked or missing rollouts can leave gaps in a task's repeat indices.
        scores_by_repeat: dict[int, list[float]] = defaultdict(list)
        for task, scores in zip(tasks, task_scores, strict=True):
            for rollout, score in zip(task, scores, strict=True):
                repeat = rollout.get(ROLLOUT_INDEX_KEY_NAME, 0)
                # judge_incorrect is already negative.
                scores_by_repeat[repeat].append(score["judge_correct"] + score["judge_incorrect"])
        if scores_by_repeat:
            metrics["per_sample_aggregate"]["judge_omni_index"] = [
                100 * sum(values) / len(values) for _, values in sorted(scores_by_repeat.items())
            ]

        # Compute derived omniscience metrics for each aggregation level
        for prefix in list(metrics.keys()):
            if "/judge_correct" in prefix:
                agg = prefix.rsplit("/judge_correct", 1)[0]
                correct = metrics.get(f"{agg}/judge_correct", 0)
                incorrect = -metrics.get(f"{agg}/judge_incorrect", 0)
                non_correct = (
                    incorrect
                    + metrics.get(f"{agg}/judge_partially_correct", 0)
                    + metrics.get(f"{agg}/judge_abstained", 0)
                )
                metrics[f"{agg}/judge_omni_index"] = correct - incorrect
                metrics[f"{agg}/judge_omni_hallucination"] = 100 * incorrect / non_correct if non_correct > 0 else 0

        return metrics

    def get_key_metrics(self, agent_metrics: dict) -> dict:
        """Select headline metrics for omniscience benchmark."""
        key: dict = {}
        for name in ("mean/input_tokens", "mean/output_tokens"):
            if name in agent_metrics:
                key[name] = agent_metrics[name]
        key.update(highest_k_metrics(agent_metrics, "pass@1[avg-of-{k}]"))
        key.update(highest_k_metrics(agent_metrics, "pass@{k}", exclude_names=["no_answer"]))
        return key

    async def _call_judge(self, judge_prompt: str) -> str:
        if self.config.use_chat_completions_for_judge:
            chat_params = NeMoGymChatCompletionCreateParamsNonStreaming(
                messages=[{"role": "user", "content": judge_prompt}],
                max_tokens=self.config.judge_responses_create_params.max_output_tokens or 64,
                temperature=self.config.judge_responses_create_params.temperature or 0.0,
                top_p=self.config.judge_responses_create_params.top_p or 1.0,
            )
            chat_response = await call_judge(
                self.server_client,
                server_name=self.config.judge_model_server.name,
                url_path="/v1/chat/completions",
                json=chat_params,
                response_model=NeMoGymChatCompletion,
            )
            content = chat_response.choices[0].message.content if chat_response.choices else None
            return _strip_thinking_traces(content) if content else ""

        msgs: List[NeMoGymEasyInputMessage] = [
            NeMoGymEasyInputMessage(role="user", content=judge_prompt),
        ]
        request_params = self.config.judge_responses_create_params.model_copy(deep=True)
        request_params.input = msgs

        judge_response = await call_judge(
            self.server_client,
            server_name=self.config.judge_model_server.name,
            url_path="/v1/responses",
            json=request_params,
            response_model=NeMoGymResponse,
        )
        return extract_text_from_response(judge_response)

    async def verify(self, body: OmniscienceVerifyRequest) -> OmniscienceVerifyResponse:
        # Match Skills' parse_reasoning=True behavior:
        # 1. <think>...</think> pair present: strip reasoning, keep answer after </think>
        # 2. <think> opened but never closed: response was truncated mid-reasoning → empty
        # 3. No <think> tags: preserve the plain answer
        raw_text = extract_text_from_response(body.response, strip_thinking=False)
        generation = extract_text_from_response(body.response)  # strips thinking traces
        opened_think = ("<think>" in raw_text) or ("<thinking>" in raw_text)
        closed_think = ("</think>" in raw_text) or ("</thinking>" in raw_text)
        if opened_think and not closed_think:
            generation = ""

        question = body.question or ""
        expected_answer = body.expected_answer or ""

        judge_prompt = self._judge_prompt_template.format(
            question=question,
            expected_answer=expected_answer,
            generation=generation,
        )

        async def grade() -> OmniscienceVerifyResponse:
            judge_text = await self._call_judge(judge_prompt)
            if not judge_text:
                raise JudgeError("empty judge response")

            grade = parse_judge_grade(judge_text)
            if grade is None:
                # Masked and graded again from the saved answer, rather than counted as incorrect.
                raise JudgeError(f"no unambiguous grade in the judge response: {judge_text[:200]!r}")

            if grade == "A":
                verdict = "correct"
                reward = 1.0
            elif grade == "C":
                verdict = "partial"
                reward = 0.0
            elif grade == "D":
                verdict = "not_attempted"
                reward = 0.0
            else:
                verdict = "incorrect"
                reward = 0.0

            is_correct = 1.0 if verdict == "correct" else 0.0
            is_incorrect = 1.0 if verdict == "incorrect" else 0.0
            is_partial = 1.0 if verdict == "partial" else 0.0
            is_not_attempted = 1.0 if verdict == "not_attempted" else 0.0
            omniscience_index = is_correct - is_incorrect
            is_hallucination = is_incorrect

            return OmniscienceVerifyResponse(
                **body.model_dump(exclude={"expected_answer", "extracted_answer"}),
                reward=reward,
                extracted_answer=generation,
                expected_answer=expected_answer,
                verdict=verdict,
                judge_output=judge_text,
                is_correct=is_correct,
                is_incorrect=is_incorrect,
                is_partial=is_partial,
                is_not_attempted=is_not_attempted,
                omniscience_index=omniscience_index,
                is_hallucination=is_hallucination,
            )

        return await observe_llm_judge_grading(grade)


if __name__ == "__main__":
    OmniscienceServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = OmniscienceServer.run_webserver()  # noqa: F401
