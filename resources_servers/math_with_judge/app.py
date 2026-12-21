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
import contextlib
import logging
import re
import unicodedata
from collections.abc import Awaitable, Callable, Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Literal, Optional, TypeVar, Union

from fastapi import FastAPI, HTTPException
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, Field, PositiveFloat, PositiveInt, PrivateAttr

from nemo_gym.config import ConfigError, ModelServerRef
from nemo_gym.config.global_config import agents_by_resources_server
from nemo_gym.core import (
    JUDGE_UNPARSEABLE,
    VERIFIER_ERROR,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.metrics import compute_pass_majority_metrics, highest_k_metrics
from nemo_gym.sandbox import SandboxAccess, SandboxPythonRuntime
from nemo_gym.server_runtime import (
    NG_SANDBOX_ACCESS_KEY,
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ResourcesSeedSessionRequest,
    ReverifyMode,
    SandboxGroupSpec,
    SimpleResourcesServer,
    VerifierMode,
)
from nemo_gym.telemetry import MeteredSemaphore, resources_operation
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import (
    JudgeError,
    PythonVerifier,
    PythonVerifierError,
    SandboxVerificationError,
    VerifierSetupError,
    call_judge,
    normalize_math_judge_verdict,
)
from resources_servers.math_with_judge.grading import (
    LibraryVerifierError,
    LibraryVerifierTimeout,
    boxed_reference,
)


LOG = logging.getLogger(__name__)

# Trusted grader staged by PythonVerifier alongside its shared runner.
_GRADER = Path(__file__).with_name("grading.py")
# The check's private Python in the verifier's sandbox, built on this host. It pins Math-Verify and everything it
# installs to the versions this server's lock installs (TestCheckRuntime keeps them equal), not to the whole server
# environment, so an unrelated version bump keeps the runtime's directory and a runtime baked into the image matches.
# PyPI ships antlr4-python3-runtime 4.9.3 only as source, and it is pure Python: the host builds it from the index,
# so a host whose UV_DEFAULT_INDEX names a mirror needs no other network. Its setup.py runs on this host, so its
# constraint keeps the sdist's digest: uv refuses any other file a mirror serves under that version.
LIBRARY_CHECK_RUNTIME = SandboxPythonRuntime(
    harness="math_with_judge_verifier",
    requirements=("math-verify", "antlr4-python3-runtime"),
    source_built=("antlr4-python3-runtime",),
    import_check="import math_verify, latex2sympy2_extended, sympy",
    constraints=(
        "math-verify==0.8.0",
        "latex2sympy2-extended==1.10.2",
        "sympy==1.14.0",
        "mpmath==1.3.0",
        "antlr4-python3-runtime==4.9.3 --hash=sha256:f224469b4168294902bb1efa80a8bf7855f24c99aef99cbefc1bcd3cce77881b",
    ),
)
_JudgeReply = TypeVar("_JudgeReply", bound=BaseModel)
# The sandbox the Environment Server lent to the /verify request being served, if any.
_LENT_SANDBOX: ContextVar[SandboxAccess | None] = ContextVar("math_with_judge_lent_sandbox", default=None)
# The working directory of the verifier's sandbox. The check's runtime and files go under the runtime's own directory.
VERIFIER_SANDBOX_WORKDIR = "/workspace"


class LibraryJudgeMathResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    judge_model_server: ModelServerRef
    judge_responses_create_params: NeMoGymResponseCreateParamsNonStreaming
    should_use_judge: bool = True
    boxed_judge_input: Literal["box", "final_answer"] = "box"
    format_tolerant_answer_extraction: bool = False
    library_verifier_timeout_seconds: PositiveFloat = 10.0
    # Additional address space the verifier child may allocate in the Linux grading sandbox.
    library_verifier_memory_limit_mb: PositiveInt | None = 4096
    library_verifier_max_concurrency: PositiveInt = 16
    # The most judge calls this server sends at once. With the judge on, it also sizes the verifier cap, since a
    # verification holds its verifier through the judge calls: each Environment Server process keeps at most
    # library_verifier_max_concurrency + judge_endpoint_max_concurrency verifiers live. None bounds neither.
    judge_endpoint_max_concurrency: PositiveInt | None = 64
    # The image of the verifier's sandbox. The check's Python runtime is uploaded into it, so the image needs only
    # uname, bash, tar with gzip, an executable /tmp, and musl or glibc 2.17 or later that getconf or ldd reports, on
    # x86_64 or aarch64.
    verifier_sandbox_image: str = "python:3.13-slim"
    # The owner lends each offline verifier exclusively for this many requests before stopping it.
    verifier_sandbox_max_uses: PositiveInt = 16
    # Bounds building (on the first check) and installing the check's Python runtime in the verifier's sandbox.
    sandbox_install_timeout_seconds: PositiveFloat = 900.0


class LibraryJudgeMathRunRequest(BaseRunRequest):
    question: str
    expected_answer: str


class LibraryJudgeMathVerifyRequest(LibraryJudgeMathRunRequest, BaseVerifyRequest):
    ng_sandbox_access: SandboxAccess | None = Field(
        default=None, exclude=True, description="Sandbox lent by the Environment Server for grading."
    )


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


def _validate_library_grade(result: dict[str, Any]) -> None:
    if not isinstance(result["reward"], (float, int)) or not isinstance(result["extracted_answer"], (str, type(None))):
        raise ValueError("invalid Math-Verify reward or extracted answer")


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


class InconclusiveCheck(Exception):
    """The check could not run in its sandbox: the environment failed, not the policy, so the sample is masked."""

    def __init__(self, failure_kind: str, reason: str) -> None:
        super().__init__(reason)
        self.failure_kind = failure_kind

    def masked_grade(self) -> dict[str, Any]:
        """The fields of a verify response that masks the sample instead of scoring it."""
        return {
            "reward": 0.0,
            "extracted_answer": None,
            "library_reward": 0.0,
            "judge_evaluations": None,
            "mask_sample": True,
            "failure_kind": self.failure_kind,
            "failure_reason": str(self),
        }


@contextlib.contextmanager
def checks_in_lent_sandbox(access: SandboxAccess | None) -> Iterator[None]:
    """Run the Math-Verify checks made in this context in ``access``, the sandbox lent to /verify.

    A subclass whose ``verify`` does not call this class's ``verify`` wraps its grading in this and masks the sample on
    ``InconclusiveCheck``, so its checks run where this class's do.
    """
    token = _LENT_SANDBOX.set(access)
    try:
        yield
    finally:
        _LENT_SANDBOX.reset(token)


class LibraryJudgeMathResourcesServer(SimpleResourcesServer):
    # Each answer is checked on its own: there is no session state to export,
    # and a checkpoint can re-run a verification after a crash instead of waiting for it.
    checkpoint_mode = "stateless"
    checkpoint_verify = "replay"
    # Math-Verify parses LaTeX with latex2sympy2's ANTLR parser and passes SymPy's parse_expr only digits and
    # arithmetic operators. An answer can still exhaust CPU or memory, as 9^9^9 does, and a parser change could widen
    # what reaches parse_expr. So the Environment Server lends /verify an exclusive sandbox with no network (separate), from
    # the image verifier_group() declares, and the check runs there. /verify itself and the judge stay here.
    verifier_mode: ClassVar[VerifierMode] = "separate"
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
    _python_verifier: PythonVerifier = PrivateAttr(
        default_factory=lambda: PythonVerifier(_GRADER, LIBRARY_CHECK_RUNTIME, preload=("math_verify.metric",))
    )

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)

        # Bounds the verifier sandboxes this server uses at once, from borrow to release. The host's share of
        # each is the runtime upload and the provider's calls, while the check runs on the sandbox's CPU, so a slot held
        # only around the check would leave the uploads unbounded.
        self._library_verifier_semaphore = MeteredSemaphore(
            self.config.library_verifier_max_concurrency,
            component="resources_server",
            limit_name="library_verifier",
            server_name=self.config.name,
        )
        judge_limit = self.config.judge_endpoint_max_concurrency
        # Only a server that calls its judge reports the limit.
        self._judge_semaphore = (
            MeteredSemaphore(
                judge_limit, component="resources_server", limit_name="judge_requests", server_name=self.config.name
            )
            if self.config.should_use_judge and judge_limit is not None
            else contextlib.nullcontext()
        )

    def setup_webserver(self) -> FastAPI:
        config = getattr(self.server_client, "global_config_dict", None)
        if isinstance(config, DictConfig):
            agents = agents_by_resources_server(config).get(self.config.name, [])
            for name, block in config.items_ex(resolve=False):
                if not isinstance(block, DictConfig):
                    continue
                relay_agent = OmegaConf.select(block, "environment_servers.legacy_agent.agent_server.name")
                if relay_agent in agents:
                    raise ConfigError(
                        f"{name} uses legacy_agent, which cannot lend a sandbox to {self.config.name}. Use "
                        "single_agent_turn or single_agent_turn_legacy with verifier_sandbox for a model-only agent, "
                        "or with sandbox_provider and sandbox_config for an agent with tools."
                    )
        return super().setup_webserver()

    def verifier_group(self, body: ResourcesSeedSessionRequest) -> SandboxGroupSpec:
        """The verifier's sandbox starts from ``verifier_sandbox_image``; the check's runtime is uploaded into it."""
        return SandboxGroupSpec(
            image=self.config.verifier_sandbox_image,
            workdir=VERIFIER_SANDBOX_WORKDIR,
            max_verifier_uses=self.config.verifier_sandbox_max_uses,
            max_concurrent_verifiers=self._max_live_verifiers(),
        )

    def _max_live_verifiers(self) -> int | None:
        """The verifiers an Environment Server keeps live for this server: enough for every check and judge call.

        The Environment Server holds a verifier for the whole /verify, judge calls included.
        """
        if not self.config.should_use_judge:
            return self.config.library_verifier_max_concurrency
        if self.config.judge_endpoint_max_concurrency is None:
            return None
        return self.config.library_verifier_max_concurrency + self.config.judge_endpoint_max_concurrency

    def refuse_without_verifier_sandbox(self, access: SandboxAccess | None) -> None:
        """Require the caller to lend a sandbox for verification.

        It is answered as the request's missing field, HTTP 422 with FastAPI's body, before anything is graded. As an
        HTTPException it keeps that status under observe_verifier too. A subclass whose ``verify`` does not call this
        class's ``verify`` calls this first.
        """
        if access is None:
            message = "Field required: grading needs a sandbox lent to /verify by the environment"
            raise HTTPException(
                422, [{"type": "missing", "loc": ["body", NG_SANDBOX_ACCESS_KEY], "msg": message, "input": None}]
            )

    async def verify(self, body: LibraryJudgeMathVerifyRequest) -> LibraryJudgeMathVerifyResponse:
        self.refuse_without_verifier_sandbox(body.ng_sandbox_access)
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
            with checks_in_lent_sandbox(body.ng_sandbox_access):
                reward, extracted_answer, library_reward, judge_evaluations = await self._verify_answer(
                    body.question, body.expected_answer, combined_response
                )
        except InconclusiveCheck as error:
            LOG.warning("math_with_judge could not check the answer in its verifier sandbox: %s", error)
            return LibraryJudgeMathVerifyResponse(**body.model_dump(), **error.masked_grade())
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
                gold = boxed_reference(expected_answer)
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
        access = _LENT_SANDBOX.get()
        if access is None:
            raise VerifierSetupError("Math-Verify requires a lent verifier sandbox")
        return await self._verify_answer_in_lent_sandbox(access, expected_answer, generated_answer)

    async def _verify_answer_in_lent_sandbox(
        self, access: SandboxAccess, expected_answer: str, generated_answer: str
    ) -> tuple[float, str | None]:
        return await self._bounded_check(lambda: self._run_library_check(access, expected_answer, generated_answer))

    async def _run_library_check(
        self, access: SandboxAccess, expected_answer: str, generated_answer: str
    ) -> tuple[float, str | None, str]:
        try:
            result = await self._python_verifier.run(
                {"expected_answer": expected_answer, "generated_answer": generated_answer},
                access=access,
                timeout_s=self.config.library_verifier_timeout_seconds,
                memory_limit_mb=self.config.library_verifier_memory_limit_mb,
                install_timeout_s=self.config.sandbox_install_timeout_seconds,
                validate_result=_validate_library_grade,
                failure_burst_limit=self.config.library_verifier_max_concurrency,
            )
            return float(result["reward"]), result["extracted_answer"], "checked"
        except PythonVerifierError as error:
            if error.outcome == "error":
                raise LibraryVerifierError(str(error)) from error
            return 0.0, None, error.outcome
        except VerifierSetupError as error:
            raise HTTPException(422, str(error)) from error
        except SandboxVerificationError as error:
            raise InconclusiveCheck(error.failure_kind, str(error)) from error

    async def _bounded_check(
        self, check: Callable[[], Awaitable[tuple[float, str | None, str]]]
    ) -> tuple[float, str | None]:
        async with resources_operation(
            self._library_verifier_semaphore, operation="verify", executor="other"
        ) as operation:
            reward, extracted_answer, outcome = await check()
            if outcome in ("timeout", "crashed"):
                operation.outcome = outcome
                if outcome == "timeout":
                    raise LibraryVerifierTimeout(
                        f"math-verify did not finish within {self.config.library_verifier_timeout_seconds} s"
                    )
                raise LibraryVerifierError("math-verify child exited without a result")
            return reward, extracted_answer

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

    async def _call_judge(
        self, *, server_name: str, url_path: str, json: Any, response_model: type[_JudgeReply]
    ) -> _JudgeReply:
        """``call_judge`` through this server's client, at most ``judge_endpoint_max_concurrency`` calls at once."""
        async with self._judge_semaphore:
            return await call_judge(
                self.server_client,
                server_name=server_name,
                url_path=url_path,
                json=json,
                response_model=response_model,
            )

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

        judge_response = await self._call_judge(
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
