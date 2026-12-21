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
import contextlib
import logging
import multiprocessing as mp
import re
import unicodedata
from io import StringIO
from typing import Any, ClassVar, Dict, List, Literal, Optional, Union

from fastapi import FastAPI
from math_verify import grader
from math_verify.errors import TimeoutException
from math_verify.metric import math_metric
from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig
from pydantic import BaseModel, Field, PositiveFloat, PositiveInt

from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    JUDGE_UNPARSEABLE,
    VERIFIER_ERROR,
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
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.telemetry import MeteredSemaphore, resources_operation
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import JudgeError, call_judge, normalize_math_judge_verdict


class LibraryJudgeMathResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    judge_model_server: ModelServerRef
    judge_responses_create_params: NeMoGymResponseCreateParamsNonStreaming
    should_use_judge: bool = True
    boxed_judge_input: Literal["box", "final_answer"] = "box"
    format_tolerant_answer_extraction: bool = False
    library_verifier_timeout_seconds: PositiveFloat = 10.0
    library_verifier_max_concurrency: PositiveInt = 32


class LibraryJudgeMathRunRequest(BaseRunRequest):
    question: str
    expected_answer: str


class LibraryJudgeMathVerifyRequest(LibraryJudgeMathRunRequest, BaseVerifyRequest):
    pass


class JudgeEvaluation(BaseModel):
    responses_create_params: NeMoGymResponseCreateParamsNonStreaming
    response: NeMoGymResponse
    # The verdict the reply gave, `[[A=B]]` or `[[A!=B]]`. A reply without one raises JudgeError, which masks the row;
    # `judge_parsing_error` appears only on rows saved by earlier versions, which recovery re-judges.
    # Servers that parse their own verdict (physics_judge, math_with_autograder, ugphysics_judge) build this model
    # without a label. Recovery reads a saved null label as a judge that gave no verdict, so an unset label is left
    # out and their evaluations are saved as before the field existed.
    verdict_label: Optional[str] = Field(default=None, exclude_if=lambda label: label is None)


class LibraryJudgeMathVerifyResponse(BaseVerifyResponse):
    question: str
    expected_answer: str
    extracted_answer: Optional[str]
    library_reward: float
    judge_evaluations: Optional[list[JudgeEvaluation]]


def _extract_last_boxed_answer(response: str) -> Optional[str]:
    r"""Extract the exact contents of the last complete ``\boxed{...}``."""
    boxed_start = response.rfind("\\boxed{")
    if boxed_start < 0:
        return None

    content_start = boxed_start + len("\\boxed{")
    brace_depth = 1
    for index in range(content_start, len(response)):
        if response[index] == "{":
            brace_depth += 1
        elif response[index] == "}":
            brace_depth -= 1
            if brace_depth == 0:
                return response[content_start:index]

    return None


_ANSWER_LABELS = (
    r"final[ \t]+answer",
    r"answer",
    r"final[ \t]+result",
    r"result",
    r"अंतिम[ \t]+उत्तर",
    r"उत्तर",
    r"চূড়ান্ত[ \t]+উত্তর",
    r"উত্তর",
    r"উত্তৰ",
    r"અંતિમ[ \t]+જવાબ",
    r"જવાબ",
    r"ಅಂತಿಮ[ \t]+ಉತ್ತರ",
    r"ಉತ್ತರ",
    r"അന്തിമ[ \t]+ഉത്തരം",
    r"ഉത്തരം",
    r"अन्तिम[ \t]+उत्तर",
    r"ଅନ୍ତିମ[ \t]+ଉତ୍ତର",
    r"ଉତ୍ତର",
    r"ਅੰਤਿਮ[ \t]+ਉੱਤਰ",
    r"ਉੱਤਰ",
    r"ਜਵਾਬ",
    r"இறுதி[ \t]+விடை",
    r"விடை",
    r"பதில்",
    r"తుది[ \t]+సమాధానం",
    r"సమాధానం",
    r"జవాబు",
    r"حتمی[ \t]+جواب",
    r"جواب",
)
_ANSWER_LABEL_RE = re.compile(
    r"(?im)^[ \t]*+(?:\#{1,6}[ \t]+|[-*][ \t]+)?"
    r"(?:(?:therefore|thus|hence|so|इसलिए)[,،]?[ \t]+|correction[ \t]*+[:：][ \t]*+|"
    r"after[ \t]+recalculating[ \t]*+,[ \t]*+)?"
    rf"(?:\*\*|__)?(?:the[ \t]+)?(?:{'|'.join(_ANSWER_LABELS)})(?!\w)"
    r"[ \t]*+(?:\*\*|__)?[ \t]*+"
    r"(?:(?:is|है|আছে|છે|ಆಗಿದೆ|ആണ്|आहे|ਹੈ|ہے)(?!\w)[ \t]*+[:：=]?|[:：=]|(?=-[ \t]+)|(?=\r?$))"
    r"[ \t]*+(?:\*\*|__)?[ \t]*+"
)
# A negated or conditional assertion does not replace an affirmative answer.
# "No solution" remains a valid final answer; it is not a negation of a value.
_NONANSWER_PREFIX_RE = re.compile(
    r"(?i)^(?:not|never|neither|if|unless|possibly|probably|perhaps|maybe|"
    r"hypothetically|suppose|assuming)(?!\w)"
)
_OUTER_MATH_DELIMITERS = ((r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$"))
_MATH_TOKEN_RE = re.compile(r"\\[A-Za-z]++|[A-Za-z](?![A-Za-z])|[\d\s{}\[\]().,+*/^=<>_|!%:;−±-]")


def _clean_answer_candidate(candidate: str) -> Optional[str]:
    """Remove Markdown wrappers while retaining math delimiters for the verifier."""
    candidate = candidate.strip()
    # Bound cleanup before running regexes, including for explicitly labelled answers.
    if len(candidate) > 512:
        return None
    candidate = re.sub(r"^(?:\*\*|__|`)+", "", candidate)
    candidate = re.sub(r"(?:\*\*|__|`)+$", "", candidate).strip()
    # A list marker is unambiguous before an answer label, but here a leading
    # hyphen may be a unary minus (including the spaced form "- 18").
    candidate = re.sub(r"^[ \t]*[:：=][ \t]*", "", candidate)
    candidate = re.sub(r"(?:\*\*|__)+$", "", candidate.rstrip()).strip()

    candidate = candidate.rstrip(".|।۔").strip()
    return candidate or None


def _extract_leading_answer_block(response: str, start: int = 0) -> Optional[str]:
    """Select one line or one complete math block immediately following a label."""
    while start < len(response) and response[start].isspace():
        start += 1
    if start == len(response):
        return None
    # Inspect only this candidate, not the entire remaining response for every
    # rejected statement. Repeated negated labels must remain linear to scan.
    line_end = response.find("\n", start)
    first_line = response[start : line_end if line_end >= 0 else len(response)]
    for opening, closing in _OUTER_MATH_DELIMITERS:
        if response.startswith(opening, start) and closing not in first_line[len(opening) :]:
            end = response.find(closing, start + len(opening), start + 512)
            if end < 0:
                return None
            return _clean_answer_candidate(response[start : end + len(closing)])
    return _clean_answer_candidate(first_line)


def _extract_unboxed_answer_candidate(response: str) -> Optional[str]:
    """Extract an explicitly marked or concise final answer without using the reference answer."""
    matches = list(_ANSWER_LABEL_RE.finditer(response))
    if matches:
        for match in reversed(matches):
            candidate = _extract_leading_answer_block(response, match.end())
            if candidate and _NONANSWER_PREFIX_RE.match(candidate):
                continue
            return candidate
        return None

    # A final display-math block can span lines even without an answer heading.
    tail = response.rstrip().rstrip(".|।۔").rstrip()
    for opening, closing in _OUTER_MATH_DELIMITERS:
        if tail.endswith(closing):
            start = tail.rfind(opening, max(0, len(tail) - 512), len(tail) - len(closing))
            if start < 0:
                return None
            if "\n" in tail[start:]:
                return _clean_answer_candidate(tail[start:])
            break

    nonempty_lines = [line for line in response.splitlines() if line.strip()]
    if not nonempty_lines:
        return None

    candidate = _clean_answer_candidate(nonempty_lines[-1])
    if candidate is None or len(candidate) > 512 or candidate.startswith(("#", "* ")):
        return None

    # A standalone final line may be a number, LaTeX expression, equation,
    # coordinate/interval, or short textual answer such as "east".
    has_math_signal = re.search(r"\d|\\|[{}\[\]()+\-*/^=<>]", candidate)
    short_text_answer = re.fullmatch(r"[\w\s'\"]+", candidate) and len(candidate.split()) <= 8
    if (has_math_signal and len(candidate.split()) <= 50) or short_text_answer:
        return candidate
    return None


def _leading_math_end(candidate: str) -> int:
    """Find a math/text boundary without splitting a command from its braced arguments."""
    index = end = 0
    stack = []
    while token := _MATH_TOKEN_RE.match(candidate, index):
        value = token[0]
        index = token.end()
        if value.startswith("\\"):
            # Consume each command and all adjacent braced arguments once. Text
            # inside an argument (e.g. \text{ cm}) is part of its LaTeX syntax.
            while True:
                opening = index
                while opening < len(candidate) and candidate[opening].isspace():
                    opening += 1
                if opening == len(candidate) or candidate[opening] != "{":
                    break
                depth = 1
                index = opening + 1
                while index < len(candidate) and depth:
                    character = candidate[index]
                    if character == "\\":
                        index += 2
                        continue
                    depth += (character == "{") - (character == "}")
                    index += 1
                if depth:
                    return end
        elif value in "({[":
            stack.append(value)
        elif value in ")}]":
            if not stack:
                return end
            opening = stack.pop()
            # Parentheses/brackets can mix for half-open intervals.
            if (opening == "{") != (value == "}"):
                return end
        if not stack:
            end = index
    return end


def _prepare_unboxed_verification_response(candidate: str) -> str:
    """Preserve mathematical syntax without treating explanatory prose as LaTeX."""
    expression = candidate[: _leading_math_end(candidate)].rstrip()
    if expression and expression[-1] not in "+-*/^=<>_|:;−±":
        candidate = f"${expression}$" + candidate[len(expression) :]
    # The anchor gives a leading answer precedence over numbers in an explanation.
    # Only the selected span is passed here; earlier answers are never reintroduced.
    return f"Final answer is {candidate}"


def _normalize_unicode_digits(response: str) -> str:
    """Convert Unicode decimal digits to ASCII while preserving all other text."""
    normalized = []
    for character in response:
        try:
            normalized.append(str(unicodedata.decimal(character)))
        except (TypeError, ValueError):
            normalized.append(character)
    return "".join(normalized)


def _repair_final_unclosed_box(response: str) -> str:
    """Close one missing outer brace in the final boxed answer."""
    boxed_start = response.rfind("\\boxed{")
    if boxed_start < 0 or _extract_last_boxed_answer(response) is not None:
        return response

    stripped = response.rstrip()
    suffix = ""
    for delimiter in ("$$", r"\]", "$", r"\)"):
        if stripped.endswith(delimiter):
            stripped = stripped[: -len(delimiter)].rstrip()
            suffix = delimiter
            break

    brace_depth = 0
    for character in stripped[boxed_start:]:
        if character == "{":
            brace_depth += 1
        elif character == "}":
            brace_depth -= 1
            if brace_depth < 0:
                return response

    if brace_depth != 1:
        return response
    return f"{stripped}}}{suffix}"


def _prepare_format_tolerant_response(response: str) -> str:
    """Apply reference-independent repairs used by Indic MATH-500."""
    return _repair_final_unclosed_box(_normalize_unicode_digits(response))


def _judge_refused_prompt(judge_response: NeMoGymResponse) -> bool:
    """Whether the judge reported a length stop before producing any output token."""
    usage = judge_response.usage
    details = judge_response.incomplete_details
    return (
        details is not None
        and details.reason == "max_output_tokens"
        and usage is not None
        and usage.output_tokens == 0
    )


class LibraryVerifierError(Exception):
    """math-verify returned no usable grade."""


class LibraryVerifierTimeout(LibraryVerifierError):
    """The parent stopped a running math-verify child at its grading deadline."""


def _boxed_reference(expected_answer: str) -> str:
    return "\\boxed{" + LibraryJudgeMathResourcesServer._strip_math_delimiters(expected_answer) + "}"


def _run_math_verify(
    library_verifier: Any, expected_answer: str, generated_answer: str
) -> tuple[float, Optional[str]]:
    # This functionality is migrated from Nemo RL.
    # https://github.com/NVIDIA-NeMo/RL/blob/e1f56c42ae175d3863ccaf4e21b7de7e9c46c2e1/nemo_rl/environments/math_environment.py
    try:
        ground_truth_parsable = _boxed_reference(expected_answer)
        with LibraryJudgeMathResourcesServer._mute_output():
            ret_score, extracted_answer = library_verifier([ground_truth_parsable], [generated_answer])

        reward = float(ret_score)

        if extracted_answer is not None:
            # Make sure the extracted answer has two elements.
            assert len(extracted_answer) == 2

            extracted_gold, extracted_prediction = extracted_answer

            # Get the extracted answer.
            for pred in extracted_prediction:
                if any(grader.verify(gold, pred) for gold in extracted_gold):
                    extracted_answer = pred
                    break
            else:
                # If no match is found, that means all the answers are
                # incorrect.  The first prediction is used as the extracted
                # answer.
                extracted_answer = extracted_prediction[0] if extracted_prediction else None

        return reward, extracted_answer

    # It's possible to emit a TimeoutException and that wouldn't be caught since
    # it actually subclasses from BaseException and math-verify itself does not
    # catch it. An unparseable expected answer raises ValueError. If math-verify still
    # grades the gold, the answer caused the failure and scores 0; else it is no grade.
    except (Exception, TimeoutException) as error:
        if _gold_grades_itself(library_verifier, expected_answer):
            return 0.0, None
        raise LibraryVerifierError(f"math-verify raised {type(error).__name__}: {str(error)[:500]}") from error


def _gold_grades_itself(library_verifier: Any, expected_answer: str) -> bool:
    ground_truth = _boxed_reference(expected_answer)
    try:
        with LibraryJudgeMathResourcesServer._mute_output():
            score, _ = library_verifier([ground_truth], [ground_truth])
    except (Exception, TimeoutException):
        return False
    return float(score) == 1.0


def _run_math_verify_in_subprocess(expected_answer: str, generated_answer: str, result_connection: Any) -> None:
    # Keep math_verify construction inside the child process. A wedged SymPy call
    # can then be killed by terminating this process without poisoning the server.
    library_verifier = math_metric(
        gold_extraction_target=(LatexExtractionConfig(),),
        pred_extraction_target=(
            ExprExtractionConfig(),
            LatexExtractionConfig(),
        ),
    )
    try:
        try:
            result: Any = _run_math_verify(library_verifier, expected_answer, generated_answer)
        except LibraryVerifierError as error:
            # Sent like a result, so the parent can tell a failed verification from a wrong answer.
            result = LibraryVerifierError(str(error))
        result_connection.send(result)
    finally:
        result_connection.close()


class LibraryJudgeMathResourcesServer(SimpleResourcesServer):
    # Each answer is checked on its own: there is no session state to export,
    # and a checkpoint can re-run a verification after a crash instead of waiting for it.
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    # These judge messages are adapted from ones used in Arena Hard.
    # https://github.com/lmarena/arena-hard-auto/blob/196f6b826783b3da7310e361a805fa36f0be83f3/utils/judge_utils.py
    # They are intended to serve as example messages for an LLM judge, and have not
    # been customized for a specific judge model.
    JUDGE_SYSTEM_MESSAGE: ClassVar[
        str
    ] = """Act as an impartial judge and evaluate the equivalence of the solutions given by two AI assistants to the mathematical problem displayed below. You will be given AI assistant A's answer and AI assistant B's answer. Your job is to evaluate whether assistant A's answer is equivalent to assistant B's answer.

Consider the mathematical equivalence of the AI assistants' answers above all other considerations. If the problem requests special formatting instructions, you may disregard any formatting considerations when evaluating the answers -- consider only mathematical equivalence.

Judge A and B symmetrically. Neither answer should be assumed correct or used as the grading standard for the other.

What does each answer establish?

- Read each answer as a whole. A definition or result given in one part can be used in another.
- Count a conclusion as stated if it follows by direct substitution or simple algebra. Do not supply a missing argument, make a new assumption or work through a missing case.
- A set of solutions is a definite answer. A list of competing guesses leaves the question unresolved.
- A necessary condition alone is insufficient when the question also requires sufficiency.
- Ignore extra material unless it makes a false claim about a requested result or undermines a required argument.

When do different answers agree?

- Use the question to determine what each answer must establish. Extra detail in one answer does not create a new requirement for the other.
- Compare meanings after accounting for notation, units and conventions. Follow any convention specified in the question.
- For a fixed result, require the same mathematical object, including its type and dimensions. Equivalent representations are fine.
- When all solutions are requested, require the same complete set, including endpoints and restrictions.
- When the question specifies how many results to provide, whether they must be distinct, or how they must be ordered, enforce those requirements.
- When repeated values carry mathematical meaning, account for how many times each value occurs.
- If a parameter must be determined to answer the question, leaving it unspecified makes the answer incomplete. A quantity being mathematically determinable does not, by itself, mean the question requires it to be reported.
- If a requested mathematical object or value does not exist in the relevant domain, correctly stating its nonexistence is a complete answer unless the question explicitly asks for further characterization. A more precise, mathematically correct description of that behavior is also acceptable.
- If one answer gives a stronger true result that directly implies the other, accept both as long as the question does not explicitly require the additional information. The implication need not run both ways.
- On an open-ended question, accept a shared correct conclusion even if one answer also gives a sharper bound, a rate, or a more precise description of the behavior. Reject a false refinement of that conclusion.
- If one answer gives a mathematical expression and the other expresses it in words, check that the interpretation follows from the mathematical expression and still unambiguously answers the same question.

How should you check a disagreement?

- Check the point of disagreement directly before trying to solve the whole problem.
- When comparing expressions, align units, variables and indices. Substitute definitions and use relevant mathematical identities to determine whether one expression can be transformed into the other.
- Formulas must agree over the entire requested domain, including exceptional cases. A few matching values cannot establish equivalence.
- Apply the requested precision or tolerance. If neither is specified, check whether one value could round to both reported approximations at the precisions shown.
- Verify any claimed exact value before rounding it. A wrong exact value can round to the right decimal.
- Check any numerical value reported alongside a formula. Agreement on the formula cannot resolve a conflicting numerical claim.

Verdict

Return exactly one marker and nothing else.
- [[A=B]] if the answers are equivalent under these rules.
- [[A!=B]] otherwise.

Example output if equivalent: "My final verdict is [[A=B]]"
Example output if not equivalent: "My final verdict is [[A!=B]]"."""

    JUDGE_PROMPT_TEMPLATE: ClassVar[str] = (
        "<|Problem|>\n{question}\n\n<|Start of Assistant A's Answer|>\n{first_answer}\n<|End of Assistant A's Answer|>\n\n<|Start of Assistant B's Answer|>\n{second_answer}\n<|End of Assistant B's Answer|>"
    )

    JUDGE_EQUAL_LABEL: ClassVar[str] = "[[A=B]]"
    JUDGE_NOT_EQUAL_LABEL: ClassVar[str] = "[[A!=B]]"
    JUDGE_PARSING_ERROR_LABEL: ClassVar[str] = "judge_parsing_error"

    config: LibraryJudgeMathResourcesServerConfig

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)

        logging.getLogger("math_verify").setLevel(logging.CRITICAL)

        # The async path no longer blocks the event loop while SymPy runs, so
        # cap child-process fanout explicitly.
        self._library_verifier_semaphore = MeteredSemaphore(
            self.config.library_verifier_max_concurrency,
            component="resources_server",
            limit_name="library_verifier",
            server_name=self.config.name,
        )

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        # Additional server routes go here! e.g.:
        # app.post("/get_weather")(self.get_weather)

        return app

    async def verify(self, body: LibraryJudgeMathVerifyRequest) -> LibraryJudgeMathVerifyResponse:
        assistant_responses = []
        for output_item in body.response.output:
            if output_item.type != "message":
                continue

            for content_item in output_item.content:
                if content_item.type != "output_text":
                    continue

                assistant_responses.append(content_item.text)

        combined_response = "".join(assistant_responses)
        try:
            reward, extracted_answer, library_reward, judge_evaluations = await self._verify_answer(
                body.question, body.expected_answer, combined_response
            )
        except LibraryVerifierError as error:
            # math-verify failed and no judge graded the answer in its place: the zero would not be a measurement.
            return LibraryJudgeMathVerifyResponse(
                **body.model_dump(),
                reward=0.0,
                extracted_answer=None,
                library_reward=0.0,
                judge_evaluations=None,
                mask_sample=True,
                failure_kind=VERIFIER_ERROR,
                failure_reason=str(error),
            )
        return LibraryJudgeMathVerifyResponse(
            **body.model_dump(),
            reward=reward,
            extracted_answer=extracted_answer,
            library_reward=library_reward,
            judge_evaluations=judge_evaluations,
        )

    async def _verify_answer(
        self, question: str, expected_answer: str, generated_answer: str
    ) -> tuple[float, Optional[str], float, Optional[list[JudgeEvaluation]]]:
        """Verify the correctness of a generated answer.

        Verify the correctness of the specified model-generated answer to the
        specified question in comparison with the specified expected answer.
        """

        verification_response = generated_answer
        if self.config.format_tolerant_answer_extraction:
            verification_response = _prepare_format_tolerant_response(generated_answer)

        answer_candidate = _extract_last_boxed_answer(verification_response)
        use_full_answer = answer_candidate is not None and self.config.boxed_judge_input == "final_answer"
        if answer_candidate is None and self.config.format_tolerant_answer_extraction:
            answer_candidate = _extract_unboxed_answer_candidate(verification_response)
            # Grade only the selected final answer. Parsing the full response can
            # award credit for a conflicting intermediate number or earlier label.
            verification_response = (
                _prepare_unboxed_verification_response(answer_candidate) if answer_candidate else ""
            )
        if answer_candidate is None or not answer_candidate.strip():
            return 0.0, None, 0.0, None

        try:
            library_reward, extracted_answer = await self._verify_answer_with_library_async(
                expected_answer, verification_response, raise_on_failure=True
            )
        except LibraryVerifierError as error:
            if not self.config.should_use_judge:
                if not isinstance(error, LibraryVerifierTimeout):
                    raise
                # The timed-out child cannot check the reference. Use a fresh, equally bounded child.
                gold = _boxed_reference(expected_answer)
                gold_reward, gold_extracted = await self._verify_answer_with_library_async(expected_answer, gold)
                if gold_reward != 1.0:
                    raise
                if verification_response == gold:
                    return gold_reward, gold_extracted, gold_reward, None
                return 0.0, None, 0.0, None
            # The judge grades the answer in math-verify's place.
            library_reward, extracted_answer = 0.0, None
        if not self.config.should_use_judge or library_reward > 0.5:
            return library_reward, extracted_answer, library_reward, None

        judge_reward, judge_evaluations = await self._verify_answer_with_judge(
            question, expected_answer, generated_answer if use_full_answer else answer_candidate
        )
        return judge_reward, extracted_answer, library_reward, judge_evaluations

    @classmethod
    @contextlib.contextmanager
    def _mute_output(cls):
        devnull_out, devnull_err = StringIO(), StringIO()
        with (
            contextlib.redirect_stdout(devnull_out),
            contextlib.redirect_stderr(devnull_err),
        ):
            yield

    @staticmethod
    def _strip_math_delimiters(s: str) -> str:
        """Strip outer math delimiters from expected answers.

        Many expected_answer values are wrapped in \\(...\\) or $...$,
        which causes the math_verify parser to fail when we wrap them
        in \\boxed{}.  Removing these outer delimiters fixes parsing.
        """
        s = s.strip()
        if s.startswith("\\(") and s.endswith("\\)"):
            s = s[2:-2].strip()
        if s.startswith("$") and s.endswith("$") and len(s) > 1:
            s = s[1:-1].strip()
        return s

    async def _verify_answer_with_library_async(
        self, expected_answer: str, generated_answer: str, *, raise_on_failure: bool = False
    ) -> tuple[float, Optional[str]]:
        """Grade with math-verify in a child process.

        A failed verification (``LibraryVerifierError``) raises with ``raise_on_failure``, which this server's own
        grading sets; otherwise it scores 0.0, as subclasses that grade with their own ``_verify_answer`` expect.
        """
        try:
            return await self._grade_with_library(expected_answer, generated_answer)
        except LibraryVerifierError:
            if raise_on_failure:
                raise
            return 0.0, None

    async def _grade_with_library(self, expected_answer: str, generated_answer: str) -> tuple[float, Optional[str]]:
        async with resources_operation(
            self._library_verifier_semaphore, operation="verify", executor="subprocess"
        ) as operation:
            # The production rollout workers run on Linux. Pin fork so the
            # verifier child is cheap to start and can be killed independently
            # if SymPy wedges.
            ctx = mp.get_context("fork")
            result_connection, child_connection = ctx.Pipe(duplex=False)
            process = ctx.Process(
                target=_run_math_verify_in_subprocess,
                args=(expected_answer, generated_answer, child_connection),
            )
            process.start()
            child_connection.close()
            return await self._wait_for_library_verifier_process(
                process,
                result_connection,
                self.config.library_verifier_timeout_seconds,
                operation=operation,
            )

    @staticmethod
    async def _wait_for_library_verifier_process(
        process: Any, result_connection: Any, timeout_seconds: float, *, operation: Optional[Any] = None
    ) -> tuple[float, Optional[str]]:
        """Return the child's grade; raise ``LibraryVerifierError`` if it timed out, crashed or reported a failure."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        try:
            while process.is_alive():
                remaining = deadline - loop.time()
                if remaining <= 0:
                    process.terminate()
                    terminate_deadline = loop.time() + 1.0
                    while process.is_alive() and loop.time() < terminate_deadline:
                        await asyncio.sleep(0.05)
                    if process.is_alive():
                        process.kill()
                    while process.is_alive():
                        await asyncio.sleep(0.05)
                    process.join(timeout=0)
                    if operation is not None:
                        operation.outcome = "timeout"
                    raise LibraryVerifierTimeout(f"math-verify did not finish within {timeout_seconds} s")
                await asyncio.sleep(min(0.05, remaining))

            process.join(timeout=0)
            if process.exitcode != 0 or not result_connection.poll():
                if operation is not None:
                    operation.outcome = "crashed"
                raise LibraryVerifierError(f"math-verify process exited with code {process.exitcode} and no result")
            try:
                result = result_connection.recv()
            except EOFError:
                raise LibraryVerifierError("math-verify process closed its pipe without a result") from None
            if isinstance(result, LibraryVerifierError):
                raise result
            return result
        finally:
            with contextlib.suppress(OSError, AssertionError):
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=1.0)
                    if process.is_alive():
                        process.kill()
                        process.join(timeout=1.0)
            result_connection.close()

    async def _verify_answer_with_judge(
        self, question: str, expected_answer: str, generated_answer: str
    ) -> tuple[float, list[JudgeEvaluation]]:
        # The judge is asked to evaluate whether the answers are equal using both
        # orders of the answers, in case there is any positional bias in terms of
        # the order in which the answers are presented to the judge model.
        (
            first_order_equal,
            first_judge_evaluation,
        ) = await self._generate_judge_evaluation(question, expected_answer, generated_answer)
        if not first_order_equal:
            return 0.0, [first_judge_evaluation]

        (
            second_order_equal,
            second_judge_evaluation,
        ) = await self._generate_judge_evaluation(question, generated_answer, expected_answer)
        if second_order_equal:
            reward = 1.0
        else:
            reward = 0.0
        return reward, [first_judge_evaluation, second_judge_evaluation]

    async def _generate_judge_evaluation(
        self, question: str, first_answer: str, second_answer: str
    ) -> tuple[bool, JudgeEvaluation]:
        config = self.config
        responses_create_params = config.judge_responses_create_params.model_copy(deep=True)

        judge_prompt = self.JUDGE_PROMPT_TEMPLATE.format(
            question=question, first_answer=first_answer, second_answer=second_answer
        )
        responses_create_params.input = [
            NeMoGymEasyInputMessage(
                role="system",
                content=self.JUDGE_SYSTEM_MESSAGE,
            ),
            NeMoGymEasyInputMessage(
                role="user",
                content=judge_prompt,
            ),
        ]

        judge_response = await call_judge(
            self.server_client,
            server_name=config.judge_model_server.name,
            url_path="/v1/responses",
            json=responses_create_params,
            response_model=NeMoGymResponse,
        )
        if _judge_refused_prompt(judge_response):
            # The answer, which the policy controls, did not fit the judge's window: it scores as not equal. This
            # check runs before the cut-reply check below, which masks the row.
            return False, JudgeEvaluation(responses_create_params=responses_create_params, response=judge_response)
        # A reply cut at the judge's own output limit, or one that names no verdict (only reasoning, a refusal, or
        # text without a label), is no grade: the judge failed, not the answer. JudgeError makes judge_failsafe mask
        # the row as judge_unparseable, and recovery re-judges it from the saved answer.
        if judge_response.status == "incomplete" or judge_response.incomplete_details is not None:
            reason = judge_response.incomplete_details.reason if judge_response.incomplete_details else None
            raise JudgeError(
                f"math judge reply was cut off ({reason or 'incomplete'})", failure_kind=JUDGE_UNPARSEABLE
            )
        verdict_label = None
        last_output = judge_response.output[-1] if judge_response.output else None
        last_content = (
            last_output.content[-1]
            if last_output is not None and last_output.type == "message" and last_output.content
            else None
        )
        if last_content is not None and last_content.type == "output_text":
            output_text = normalize_math_judge_verdict(last_content.text)
            equal_choice_position = output_text.rfind(self.JUDGE_EQUAL_LABEL)
            not_equal_choice_position = output_text.rfind(self.JUDGE_NOT_EQUAL_LABEL)
            if equal_choice_position != not_equal_choice_position:  # both -1: the reply names neither
                verdict_label = (
                    self.JUDGE_EQUAL_LABEL
                    if equal_choice_position > not_equal_choice_position
                    else self.JUDGE_NOT_EQUAL_LABEL
                )
        if verdict_label is None:
            reply = (
                last_content.text[-500:] if last_content is not None and last_content.type == "output_text" else None
            )
            raise JudgeError(
                f"math judge reply names neither {self.JUDGE_EQUAL_LABEL} nor {self.JUDGE_NOT_EQUAL_LABEL}: {reply!r}",
                failure_kind=JUDGE_UNPARSEABLE,
            )
        judge_evaluation = JudgeEvaluation(
            responses_create_params=responses_create_params, response=judge_response, verdict_label=verdict_label
        )
        return verdict_label == self.JUDGE_EQUAL_LABEL, judge_evaluation

    # ──────────────────────────────────────────────────────────
    # Aggregate metrics overrides
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _math_score_fn(r: dict) -> Dict[str, Union[float, bool]]:
        scores: Dict[str, Union[float, bool]] = {}
        if "library_reward" in r:
            scores["symbolic_accuracy"] = r["library_reward"]
        if "judge_evaluations" in r and r["judge_evaluations"] is not None:
            scores["judge_accuracy"] = r["reward"]
        return scores

    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Compute math-specific metrics: pass@k, majority@k, per-sample statistics."""
        return compute_pass_majority_metrics(
            tasks,
            score_fn=self._math_score_fn,
            answer_key="extracted_answer",
        )[0]

    def get_key_metrics(self, agent_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Select headline metrics for this math benchmark."""
        key: Dict[str, Any] = {}

        for name in ("mean/input_tokens", "mean/output_tokens"):
            if name in agent_metrics:
                key[name] = agent_metrics[name]

        key.update(highest_k_metrics(agent_metrics, "pass@1[avg-of-{k}]"))
        key.update(highest_k_metrics(agent_metrics, "pass@{k}", exclude_names=["no_answer"]))
        key.update(highest_k_metrics(agent_metrics, "majority@{k}", exclude_names=["no_answer"]))

        return key


if __name__ == "__main__":
    LibraryJudgeMathResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = LibraryJudgeMathResourcesServer.run_webserver()  # noqa: F401
