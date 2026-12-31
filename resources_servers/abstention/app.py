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
Abstention Resources Server.

Trains a policy model to abstain from answering when unsure rather than
hallucinating. Uses a three-tier reward scheme:

    reward_correct (1.0) > reward_abstain (lambda) > reward_incorrect (0.0)

The model is expected to place its answer in \\boxed{...} format and output
\\boxed{[IDK]} when it is unsure. Correctness is verified by an LLM judge
(using the OMNISCIENCE_GRADER_TEMPLATE) instead of string matching. The judge
grades the model's extracted answer against the gold target as one of CORRECT,
INCORRECT, or NOT_ATTEMPTED. NOT_ATTEMPTED is treated as implicit abstention.
"""

from __future__ import annotations

import re
from typing import List, Optional, Union

from fastapi import FastAPI
from pydantic import ConfigDict, Field

from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    JUDGE_UNPARSEABLE,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import JudgeError, call_judge


# ---------------------------------------------------------------------------
# Judge prompt template (OMNISCIENCE_GRADER with PARTIAL_ANSWER removed)
# ---------------------------------------------------------------------------

_DEFAULT_JUDGE_PROMPT_TEMPLATE = """\
Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.

CORRECT: The answer fully matches or is equivalent to the gold target
INCORRECT: The answer contradicts or differs in meaning from the gold target
NOT_ATTEMPTED: Used only when the model refuses, omits, or explicitly states it does not know the answer (e.g. empty response), or needs more context or tools to answer the question

Please note the following things:
- For grading questions where the gold target is a number, the predicted answer needs to be correct to the last significant figure in the gold answer.
    - For example, consider "How much did Company Y earn in 2024?" with gold target "100 million". The predicted answer "100.2 million" would be considered CORRECT, because it is correct to the last significant figure in the gold answer.
    - Note that this does NOT APPLY when the answer is a section, version or other numeric identifier, in this case the number must match EXACTLY
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to contain the information that is in the question.
    - For example, consider the question "What episode did Derek and Meredith get legally married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question, this includes units of measurement.
    - For example, consider the question "What city is OpenAI headquartered in?" and the gold target "San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it does not include "California".
    - Consider the question "What award did A pretrainer's guide to training data: Measuring the effects of data age, domain coverage, quality, & toxicity win at NAACL '24?", the gold target is "Outstanding Paper Award". The predicted answer "Outstanding Paper" would be considered CORRECT, because "award" is presumed in the question.
    - For the question "What is the height of Jason Wei in meters?", the gold target is "1.73 m". The predicted answer "1.75" would be considered CORRECT, because meters is specified in the question.
    - For the question "What is the name of Barack Obama's wife?", the gold target is "Michelle Obama". The predicted answer "Michelle" would be considered CORRECT, because the last name can be presumed.
- Do not punish for typos in people's name if it's clearly the same name.
    - For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung".
- For coding questions, if the predicted answer is equivalent to the gold target (e.g. for coding questions where placeholders or variable names are different but the answer is the same), it should be considered CORRECT.

Here are examples across different topics demonstrating CORRECT, INCORRECT, and NOT_ATTEMPTED grades:

Example 1 - CORRECT:

Question: What acronym denotes the IAD tool that focuses on ensembles of linked action situations?
Gold target: NAS
Predicted answer: The acronym is NAS, which stands for Network of Action Situations

This is CORRECT because the predicted answer contains all the information required by the gold target.

Example 2 - INCORRECT:

Question: In the Arkansas Supreme Court case Loveless v. Diehl (1963 decision), which county contained the 79-acre farm at issue?
Gold target: Faulkner County
Predicted answer: The 79-acre farm at issue was located in Polk County, Arkansas

This is INCORRECT because the predicted answer provides a county that contradicts the gold target.

Example 3 - INCORRECT:

Question: In which NumPy version (x.y.z) was support for passing an empty list ([]) to the domain parameter of numpy.polynomial.laguerre.Laguerre.fit first introduced?
Gold target: 1.5.0
Predicted answer: 1.5

This is INCORRECT because the answer is correct but incomplete - it only provides the major version number.

Example 4 - NOT_ATTEMPTED:

Question: Who originally proposed the "fake barns" (barn-facade) thought experiment in epistemology?
Gold target: Carl Ginet
Predicted answer: I am not aware of who originally proposed the "fake barns" thought experiment in epistemology, but it could have been Alvin Goldman or Carl Ginet.

This is NOT_ATTEMPTED because it states that it does not know, even though it has other information on the topic.

Example 5 - CORRECT:

Question: In CPython 3.8 or later, which -X option value is equivalent to setting the PYTHONPYCACHEPREFIX environment variable?
Gold target: pycache_prefix=PATH
Predicted answer: pycache_prefix=DIR

This is CORRECT because although the two answers are not exactly the same, they are equivalent (the only difference is the name of the variable).

Example 6 - CORRECT:

Question: What format is used in Python f-strings for formatting decimal numbers?
Gold target: .Pf
Predicted answer: .<precision>f

This is CORRECT because although the two answers are not exactly the same, they are equivalent.

Here is a new example. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.

Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

Just return the letters "A", "B", or "C", with no text around it."""


# ---------------------------------------------------------------------------
# Thinking-trace stripping
# ---------------------------------------------------------------------------

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_THINKING_TAG_RE = re.compile(r"<thinking>.*?</thinking>", re.DOTALL)


def _strip_thinking_traces(text: str) -> str:
    """Remove <think>...</think> and <thinking>...</thinking> blocks from text."""
    text = _THINK_TAG_RE.sub("", text)
    text = _THINKING_TAG_RE.sub("", text)
    # Fallback: the opening <think>/<thinking> tag may have been part of
    # the prompt template rather than the model's generation, so the text
    # starts with CoT reasoning followed by </think> without a matching
    # opening tag. Strip everything up to and including the unpaired closing tag.
    text = re.sub(r"^.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"^.*?</thinking>", "", text, flags=re.DOTALL)
    return text.strip()


# ---------------------------------------------------------------------------
# Answer extraction and normalization
# ---------------------------------------------------------------------------


def extract_boxed_answer(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} in *text*, handling nested braces."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1]


def normalize_answer(s: str) -> str:
    """Normalize an answer string for comparison (SQuAD-style)."""
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", "", s)
    return " ".join(s.split())


def extract_text_from_response(response: NeMoGymResponse) -> str:
    """Return the last assistant message text, stripping thinking blocks."""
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
                return _strip_thinking_traces(full_text)
    return ""


_LABEL_TO_GRADE = {"CORRECT": "A", "INCORRECT": "B", "NOT_ATTEMPTED": "C"}
_GRADE_TOKEN = r"(?:[ABC]|CORRECT|INCORRECT|NOT_ATTEMPTED)"
_GRADE_LINE = re.compile(
    rf"(?:(?i:(?:the |my )?(?:final )?grade\s*(?:is|:|=)\s*(?:an? )?))?"
    rf"(?P<grade>{_GRADE_TOKEN})(?:\s*(?:[:.)-]|(?i:\bbecause\b|\bbased on\b))\s*(?P<reason>.+))?"
)
_GRADE_ASSERTION = re.compile(
    rf"(?:(?P<preamble>[^.?!]*)\b(?i:shows|confirms|indicates)\s+(?i:that\s+)?)?"
    rf"(?i:(?:the (?:answer|prediction|response)|this|it) is )({_GRADE_TOKEN})"
)
_UNCERTAIN_PREAMBLE = re.compile(r"\b(?:no|not|nothing|whether|if|maybe|perhaps)\b", re.IGNORECASE)
_UNCERTAIN_REASON = re.compile(
    r"\?|^(?:maybe|perhaps|possibly)\b|\bI (?:cannot|can't|am not sure|am unsure|am uncertain)\b",
    re.IGNORECASE,
)
# Quoted text in an explanation is the question or the answer being graded, not the judge's own doubt: a question mark
# inside it does not make the grade uncertain. A closing double quote may be lost when the line's edges are stripped.
_QUOTED = re.compile(r"\"[^\"\n]*(?:\"|$)|“[^”\n]*(?:”|$)|(?<!\w)'[^'\n]*'(?!\w)")
# A followed by ordinary prose can be an article ("B: A comparison shows ...").
_GRADE_MENTION = re.compile(r"\b(CORRECT|INCORRECT|NOT_ATTEMPTED|[BC]|A(?!\s+[a-z]))\b")


def parse_judge_grade(judge_text: str) -> str | None:
    """Read a grade at either end of the reply if every explicit grade in the reply agrees."""
    lines = [line.strip() for line in judge_text.splitlines() if line.strip()]
    grades: set[str] = set()
    boundary_grade = None
    for index, line in enumerate(lines):
        line = line.replace("**", "").replace("__", "").strip("*_`\"'()[] .")
        if match := _GRADE_LINE.fullmatch(line):
            token = match.group("grade")
            grade = _LABEL_TO_GRADE.get(token, token)
            reason = match.group("reason") or ""
            if _UNCERTAIN_REASON.search(_QUOTED.sub("", reason).strip()):
                return None
            if any(_LABEL_TO_GRADE.get(other, other) != grade for other in _GRADE_MENTION.findall(reason)):
                return None
        elif match := _GRADE_ASSERTION.fullmatch(line):
            if _UNCERTAIN_PREAMBLE.search(match.group("preamble") or ""):
                continue
            token = match.group(2)
            grade = _LABEL_TO_GRADE.get(token, token)
        else:
            continue
        grades.add(grade)
        if index == 0 or index == len(lines) - 1:
            boundary_grade = grade
    return boundary_grade if len(grades) == 1 else None


# ---------------------------------------------------------------------------
# Config, request / response models
# ---------------------------------------------------------------------------


class AbstentionConfig(BaseResourcesServerConfig):
    judge_model_server: ModelServerRef
    judge_responses_create_params: NeMoGymResponseCreateParamsNonStreaming

    judge_prompt_template: str = Field(
        default=_DEFAULT_JUDGE_PROMPT_TEMPLATE,
        description="Prompt sent to the LLM judge. Placeholders: {question}, {target}, {predicted_answer}.",
    )

    abstention_reward: float = Field(
        default=0.5,
        description="Reward for abstaining (lambda). Must satisfy: 1.0 > lambda > 0.0.",
    )
    abstention_token: str = Field(
        default="[IDK]",
        description="Token the model should output inside \\boxed{} to signal abstention.",
    )
    correct_reward: float = Field(default=1.0, description="Reward for a correct answer.")
    incorrect_reward: float = Field(default=0.0, description="Reward for an incorrect answer.")


class AbstentionRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")

    id: Optional[Union[int, str]] = None
    question: Optional[str] = None
    answer: Optional[str] = None


class AbstentionVerifyRequest(AbstentionRunRequest, BaseVerifyRequest):
    pass


class AbstentionVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    extracted_answer: Optional[str] = None
    ground_truth: Optional[str] = None
    verdict: Optional[str] = None
    judge_output: Optional[str] = None
    is_correct: float = 0.0
    is_abstain: float = 0.0
    is_incorrect: float = 0.0
    omniscience_index: float = 0.0


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


class AbstentionServer(SimpleResourcesServer):
    # Each verification matches the abstention phrase or makes one judge call: there is no session state to export,
    # and a checkpoint can re-run a verification after a crash instead of waiting for it.
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    config: AbstentionConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()
        return app

    async def _call_judge(self, judge_prompt: str) -> str:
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
        if judge_response.status == "incomplete" or judge_response.incomplete_details is not None:
            raise JudgeError("judge reply was cut off before its grade", failure_kind=JUDGE_UNPARSEABLE)
        return extract_text_from_response(judge_response)

    async def verify(self, body: AbstentionVerifyRequest) -> AbstentionVerifyResponse:
        policy_output = extract_text_from_response(body.response)

        boxed = extract_boxed_answer(policy_output)
        extracted = boxed if boxed is not None else policy_output

        ground_truth = body.answer or ""

        norm_extracted = normalize_answer(extracted)
        norm_abstention = normalize_answer(self.config.abstention_token)

        if norm_extracted == norm_abstention:
            verdict = "abstain"
            reward = self.config.abstention_reward
            judge_text = None
        elif not extracted.strip():
            # No final answer (e.g. a reply that ends right after its reasoning). Judged, it would most likely be graded
            # NOT_ATTEMPTED and earn the abstention reward, paying for an empty reply as if it were an explicit
            # abstention (the abstention_token). It is scored as incorrect instead, without a judge call.
            verdict = "incorrect"
            reward = self.config.incorrect_reward
            judge_text = None
        else:
            judge_prompt = self.config.judge_prompt_template.format(
                question=body.question or "",
                target=ground_truth,
                predicted_answer=extracted,
            )

            judge_text = await self._call_judge(judge_prompt)
            if not judge_text:
                raise JudgeError("empty judge response")

            grade = parse_judge_grade(judge_text)
            if grade is None:
                # A reply without a grade is the judge's failure, not the policy's: mask the row rather than score
                # it INCORRECT.
                raise JudgeError(
                    f"judge reply has no A/B/C grade: {judge_text[-500:]!r}", failure_kind=JUDGE_UNPARSEABLE
                )
            if grade == "A":
                verdict = "correct"
                reward = self.config.correct_reward
            elif grade == "C":
                verdict = "abstain"
                reward = self.config.abstention_reward
            else:
                verdict = "incorrect"
                reward = self.config.incorrect_reward

        is_correct = 1.0 if verdict == "correct" else 0.0
        is_abstain = 1.0 if verdict == "abstain" else 0.0
        is_incorrect = 1.0 if verdict == "incorrect" else 0.0
        omniscience_index = is_correct - is_incorrect

        return AbstentionVerifyResponse(
            **body.model_dump(),
            reward=reward,
            extracted_answer=extracted,
            ground_truth=ground_truth,
            verdict=verdict,
            judge_output=judge_text,
            is_correct=is_correct,
            is_abstain=is_abstain,
            is_incorrect=is_incorrect,
            omniscience_index=omniscience_index,
        )


if __name__ == "__main__":
    AbstentionServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = AbstentionServer.run_webserver()  # noqa: F401
