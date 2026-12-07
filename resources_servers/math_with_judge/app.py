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
import json
import logging
import re
import shlex
import unicodedata
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextvars import ContextVar
from pathlib import Path
from time import monotonic
from typing import Any, ClassVar, Dict, List, Optional, Union
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, Field, PositiveFloat, PositiveInt, PrivateAttr

from nemo_gym.agents import SandboxPythonRuntime, SandboxRuntimeInstallError, probe_sandbox_platform
from nemo_gym.config import ConfigError, ModelServerRef, get_global_config_dict
from nemo_gym.config.global_config import agents_by_resources_server
from nemo_gym.core import (
    JUDGE_UNPARSEABLE,
    PROVIDER_REQUEST_FAILED,
    PROVIDER_UNAVAILABLE,
    VERIFIER_ERROR,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.metrics import compute_pass_majority_metrics, highest_k_metrics
from nemo_gym.sandbox import AsyncSandbox, SandboxAccess, get_provider_class, resolve_provider_config, upload_text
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
    borrow,
)
from nemo_gym.server_runtime.attempt_sandbox import VerifierSandboxConfig
from nemo_gym.server_runtime.owned_sandboxes import is_sandbox_config_error
from nemo_gym.telemetry import MeteredSemaphore, resources_operation
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import JudgeError, VerifierSandboxPool, call_judge, normalize_math_judge_verdict
from resources_servers.math_with_judge.library_check import (
    LibraryVerifierError,
    LibraryVerifierTimeout,
    boxed_reference,
)


LOG = logging.getLogger(__name__)

# The server uploads this standalone Math-Verify entrypoint into the sandbox lent to /verify.
_LIBRARY_CHECK = Path(__file__).with_name("library_check.py")
# The check's private Python in the verifier's sandbox, built on this host. It pins Math-Verify and everything it
# installs to the versions this server's lock installs (TestCheckRuntime keeps them equal), not to the whole server
# environment, so an unrelated version bump keeps the runtime's directory and a runtime baked into the image matches.
# PyPI ships antlr4-python3-runtime 4.9.3 only as source: a direct URL is the one kind of requirement the runtime
# builds on this host, and it is pure Python.
LIBRARY_CHECK_RUNTIME = SandboxPythonRuntime(
    harness="math_with_judge_verifier",
    requirements=(
        "math-verify",
        "antlr4-python3-runtime @ https://files.pythonhosted.org/packages/3e/38/7859ff46355f76f8d19459005ca000b6e7012f2f1ca597746cbcd1fbfe5e/"
        "antlr4-python3-runtime-4.9.3.tar.gz#sha256=f224469b4168294902bb1efa80a8bf7855f24c99aef99cbefc1bcd3cce77881b",
    ),
    import_check="import math_verify, latex2sympy2_extended, sympy",
    constraints=(
        "math-verify==0.8.0",
        "latex2sympy2-extended==1.10.2",
        "sympy==1.14.0",
        "mpmath==1.3.0",
        "antlr4-python3-runtime==4.9.3",
    ),
)
# How long checks that could not run, with none run between them, must go on before a further one is refused rather
# than masked: a provider that is down for a few minutes recovers, and one this server never reaches does not.
_PERSISTENT_FAILURE_SECONDS = 300.0
# Time the runtime's interpreter may take to start and import Math-Verify before the check's own timeout starts.
_SANDBOX_CHECK_STARTUP_SECONDS = 60.0
# The sandbox the Environment Server lent to the /verify request being served, if any.
_LENT_SANDBOX: ContextVar[SandboxAccess | None] = ContextVar("math_with_judge_lent_sandbox", default=None)
# The working directory of the verifier's sandbox. The check's runtime and files go under the runtime's own directory.
VERIFIER_SANDBOX_WORKDIR = "/workspace"
# The provider field of own_verifier_sandbox, where this server starts the sandboxes of requests that lend none.
_OWN_VERIFIER_SANDBOX_PROVIDER = "own_verifier_sandbox.provider"


class LibraryJudgeMathResourcesServerConfig(BaseResourcesServerConfig):
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS
    judge_model_server: ModelServerRef
    judge_responses_create_params: NeMoGymResponseCreateParamsNonStreaming
    should_use_judge: bool = True
    format_tolerant_answer_extraction: bool = False
    library_verifier_timeout_seconds: PositiveFloat = 10.0
    # Additional address space the verifier child may allocate in the Linux grading sandbox.
    library_verifier_memory_limit_mb: PositiveInt | None = 4096
    library_verifier_max_concurrency: PositiveInt = 32
    # The image of the verifier's sandbox. The check's Python runtime is uploaded into it, so the image needs only
    # uname, bash, tar with gzip, an executable /tmp, and musl or glibc 2.17 or later that getconf or ldd reports, on
    # x86_64 or aarch64.
    verifier_sandbox_image: str = "python:3.13-slim"
    # The owner lends each offline verifier exclusively for this many requests before stopping it.
    verifier_sandbox_max_uses: PositiveInt = 16
    # Bounds building (on the first check) and installing the check's Python runtime in the verifier's sandbox.
    sandbox_install_timeout_seconds: PositiveFloat = 900.0
    # For a /verify without a loan, such as re-verification, this server owns the offline verifier.
    # The block may override verifier_sandbox_image. Without it a loanless request receives HTTP 422.
    own_verifier_sandbox: VerifierSandboxConfig | None = None


class LibraryJudgeMathRunRequest(BaseRunRequest):
    question: str
    expected_answer: str


class LibraryJudgeMathVerifyRequest(LibraryJudgeMathRunRequest, BaseVerifyRequest):
    # Without a loan, the check runs in the server's own_verifier_sandbox. With neither, the request is refused with
    # HTTP 422 before grading, including for subclasses, empty outputs and judge-only answers.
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


def _library_check_result(result: dict[str, Any]) -> tuple[float, str | None, str]:
    if not isinstance(result, dict):
        raise ValueError("expected a Math-Verify result object")
    outcome = result.get("outcome", "checked")
    if outcome == "error":
        raise LibraryVerifierError(result["error"])
    if outcome not in ("checked", "timeout", "crashed"):
        raise ValueError(f"unexpected Math-Verify outcome {outcome!r}")
    return float(result["reward"]), result["extracted_answer"], outcome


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


class _RuntimeBuildError(RuntimeError):
    """This host cannot build the check's runtime (no uv, no download, no wheel).

    It would fail every sample alike, so the request fails instead of masking each one.
    """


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


def _is_borrow_config_error(reference: str, error: Exception) -> bool:
    """Whether a lent sandbox could not be borrowed because of this server's configuration.

    That is a missing provider SDK, or a provider block ``reference`` that does not resolve to a provider class here.
    Every request would fail alike, so it is refused rather than masked. Unlike a start (is_sandbox_config_error), a
    borrow's ValueError can also mean the sandbox has gone away, which is not.
    """
    if isinstance(error, (ImportError, ConfigError)):
        return True
    if not isinstance(error, (TypeError, ValueError)):
        return False
    try:
        ((name, _),) = resolve_provider_config(reference, get_global_config_dict()).items()
        get_provider_class(name)
    except (ImportError, TypeError, ValueError):
        return True
    return False


def _image_refusal(reason: str) -> HTTPException:
    """HTTP 422 for a verifier image that cannot run the check's runtime: every sandbox of it fails alike."""
    return HTTPException(
        422,
        f"The verifier image cannot run the check's runtime: {reason}. It needs uname, bash, tar with gzip, an "
        "executable /tmp, and musl or glibc 2.17 or later that getconf or ldd reports.",
    )


@contextlib.contextmanager
def checks_in_lent_sandbox(access: SandboxAccess | None) -> Iterator[None]:
    """Run the Math-Verify checks made in this context in ``access``, the sandbox lent to /verify.

    With none lent, they run in the server's own_verifier_sandbox.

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
    ] = """Please act as an impartial judge and evaluate the equivalence of the solutions given by two AI assistants to the mathematical problem displayed below. You will be given AI assistant A's answer and AI assistant B's answer. Your job is to evaluate whether assistant A's answer is equivalent to assistant B's answer.

Consider the mathematical equivalence of the AI assistants' answers above all other considerations. If the problem requests special formatting instructions, you may disregard any formatting considerations when evaluating the answers -- consider only mathematical equivalence.

After evaluating both answers for equivalence, you must output only one of the following choices as your final verdict with a label:

1.  The AI assistants' answers are equivalent: [[A=B]]
2.  The AI assistants' answers are different: [[A!=B]]

Example output: "My final verdict is different [[A!=B]]"."""

    JUDGE_PROMPT_TEMPLATE: ClassVar[str] = (
        "<|Problem|>\n{question}\n\n<|Start of Assistant A's Answer|>\n{first_answer}\n<|End of Assistant A's Answer|>\n\n<|Start of Assistant B's Answer|>\n{second_answer}\n<|End of Assistant B's Answer|>"
    )

    JUDGE_EQUAL_LABEL: ClassVar[str] = "[[A=B]]"
    JUDGE_NOT_EQUAL_LABEL: ClassVar[str] = "[[A!=B]]"
    JUDGE_PARSING_ERROR_LABEL: ClassVar[str] = "judge_parsing_error"

    config: LibraryJudgeMathResourcesServerConfig
    _verifier_pool: VerifierSandboxPool = PrivateAttr(default_factory=VerifierSandboxPool)
    # Startup checks that own_verifier_sandbox's provider applies no_network; its sandboxes start through this server's
    # owner for that provider field, which applies the rule.
    owned_sandbox_blocks: ClassVar[Mapping[str, str]] = {"own_verifier_sandbox": _OWN_VERIFIER_SANDBOX_PROVIDER}

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)

        # Checks in a row that could not run, with none run since, when that run began and when it last failed: see
        # _bounded_check.
        self._inconclusive_in_a_row = 0
        self._inconclusive_since = 0.0
        self._last_inconclusive_at: float | None = None
        # Bounds the verifier sandboxes this server uses at once, from borrow or start to release. The host's share of
        # each is the runtime upload and the provider's calls, while the check runs on the sandbox's CPU, so a slot held
        # only around the check would leave the uploads unbounded.
        self._library_verifier_semaphore = MeteredSemaphore(
            self.config.library_verifier_max_concurrency,
            component="resources_server",
            limit_name="library_verifier",
            server_name=self.config.name,
        )

    def setup_webserver(self) -> FastAPI:
        config = getattr(self.server_client, "global_config_dict", None)
        if self.config.own_verifier_sandbox is None and isinstance(config, DictConfig):
            agents = agents_by_resources_server(config).get(self.config.name, [])
            for name, block in config.items_ex(resolve=False):
                if not isinstance(block, DictConfig):
                    continue
                relay_agent = OmegaConf.select(block, "environment_servers.legacy_agent.agent_server.name")
                if relay_agent in agents:
                    raise ConfigError(
                        f"{name} uses legacy_agent, which cannot lend a sandbox to {self.config.name}. "
                        "Use a native environment with verifier_sandbox or configure own_verifier_sandbox."
                    )
        return super().setup_webserver()

    def verifier_group(self, body: ResourcesSeedSessionRequest) -> SandboxGroupSpec:
        """The verifier's sandbox starts from ``verifier_sandbox_image``; the check's runtime is uploaded into it."""
        return SandboxGroupSpec(
            image=self.config.verifier_sandbox_image,
            workdir=VERIFIER_SANDBOX_WORKDIR,
            max_verifier_uses=self.config.verifier_sandbox_max_uses,
        )

    def refuse_without_verifier_sandbox(self, access: SandboxAccess | None) -> None:
        """Refuse a /verify that lends no sandbox when this server has no own_verifier_sandbox to grade in.

        It is answered as the request's missing field, HTTP 422 with FastAPI's body, before anything is graded. As an
        HTTPException it keeps that status under observe_verifier too. A subclass whose ``verify`` does not call this
        class's ``verify`` calls this first.
        """
        if access is None and self.config.own_verifier_sandbox is None:
            message = "Field required: grading needs a sandbox lent to /verify, or own_verifier_sandbox configured"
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
            question, expected_answer, answer_candidate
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
        lent = _LENT_SANDBOX.get()
        if lent is not None:
            return await self._verify_answer_in_lent_sandbox(lent, expected_answer, generated_answer)
        if self.config.own_verifier_sandbox is not None:
            return await self._verify_answer_in_own_sandbox(expected_answer, generated_answer)
        raise RuntimeError("Math-Verify requires a sandbox lent to /verify, or own_verifier_sandbox configured")

    async def _verify_answer_in_lent_sandbox(
        self, access: SandboxAccess, expected_answer: str, generated_answer: str
    ) -> tuple[float, str | None]:
        """Run the Math-Verify check in the sandbox lent to /verify, and release the client; its owner stops it.

        The check's Python runtime is installed there first unless the sandbox already has it. The check scores an
        answer using the same failure and reference checks as an owned sandbox. At most
        ``library_verifier_max_concurrency`` checks install or run at once, as for this server's own check.

        Raises:
            InconclusiveCheck: When the sandbox cannot run the check; the caller masks the sample.
            _RuntimeBuildError: When this host cannot build the check's runtime.
            HTTPException: 422, which the Environment Server does not retry, for an error every request would repeat:
                a provider this server cannot load, an image that cannot run the runtime, or checks that could not run
                more times in a row than ``library_verifier_max_concurrency`` over ``_PERSISTENT_FAILURE_SECONDS``.
        """
        return await self._bounded_check(
            lambda: self._check_in_lent_sandbox(access, expected_answer, generated_answer)
        )

    async def _verify_answer_in_own_sandbox(
        self, expected_answer: str, generated_answer: str
    ) -> tuple[float, str | None]:
        """Run the Math-Verify check in this server's own offline verifier sandbox.

        It is the lent sandbox's check otherwise, with the same limits and the same errors.
        """
        return await self._bounded_check(lambda: self._check_in_own_sandbox(expected_answer, generated_answer))

    async def _bounded_check(
        self, check: Callable[[], Awaitable[tuple[float, str | None, str]]]
    ) -> tuple[float, str | None]:
        async with resources_operation(
            self._library_verifier_semaphore, operation="verify", executor="other"
        ) as operation:
            try:
                reward, extracted_answer, outcome = await check()
            except InconclusiveCheck as error:
                now = monotonic()
                if (
                    self._last_inconclusive_at is None
                    or now - self._last_inconclusive_at > _PERSISTENT_FAILURE_SECONDS
                ):
                    # A quiet gap starts a new run, so failures of an earlier one do not count against this one.
                    self._inconclusive_in_a_row, self._inconclusive_since = 0, now
                self._inconclusive_in_a_row += 1
                self._last_inconclusive_at = now
                # A failure that persists, such as a lent sandbox this host cannot reach, is refused, as masking would
                # hide it. A burst, even one queued far past the checks that run at once, is masked: it recovers.
                lasted = now - self._inconclusive_since
                if (
                    self._inconclusive_in_a_row > self.config.library_verifier_max_concurrency
                    and lasted >= _PERSISTENT_FAILURE_SECONDS
                ):
                    raise HTTPException(
                        422,
                        f"{self._inconclusive_in_a_row} checks in a row over {lasted:.0f} s could not run; "
                        f"the last: {error}",
                    ) from error
                raise
            self._inconclusive_in_a_row, self._last_inconclusive_at = 0, None
            if outcome in ("timeout", "crashed"):
                operation.outcome = outcome
                if outcome == "timeout":
                    raise LibraryVerifierTimeout(
                        f"math-verify did not finish within {self.config.library_verifier_timeout_seconds} s"
                    )
                raise LibraryVerifierError("math-verify child exited without a result")
            return reward, extracted_answer

    async def _check_in_lent_sandbox(
        self, access: SandboxAccess, expected_answer: str, generated_answer: str
    ) -> tuple[float, str | None, str]:
        try:
            sandbox = await borrow(access)
        except Exception as error:
            if _is_borrow_config_error(access.connection.provider_config_ref, error):
                raise HTTPException(422, f"Cannot borrow the sandbox lent to /verify: {error!r}") from error
            raise InconclusiveCheck(PROVIDER_UNAVAILABLE, f"borrowing the lent sandbox failed: {error!r}") from error
        try:
            return await self._check_in_sandbox(sandbox, expected_answer, generated_answer)
        finally:
            # A failed release must not replace the grade or the error above it.
            try:
                await sandbox.disconnect()
            except Exception:
                LOG.warning("math_with_judge could not release its client of the lent sandbox", exc_info=True)

    async def aclose_sandboxes(self) -> None:
        self._verifier_pool.close()
        await super().aclose_sandboxes()

    async def _check_in_own_sandbox(
        self, expected_answer: str, generated_answer: str
    ) -> tuple[float, str | None, str]:
        config = self.config.own_verifier_sandbox
        assert config is not None
        async with contextlib.AsyncExitStack() as cleanup:
            try:
                owner = self._sandboxes_on(_OWN_VERIFIER_SANDBOX_PROVIDER)
                image = config.image or self.config.verifier_sandbox_image
                spec = owner.spec(config, image=image, workdir=config.workdir or VERIFIER_SANDBOX_WORKDIR)
                use = await cleanup.enter_async_context(
                    self._verifier_pool.checkout(owner, spec, max_uses=self.config.verifier_sandbox_max_uses)
                )
            except Exception as error:
                if is_sandbox_config_error(error):
                    raise HTTPException(422, f"Cannot start a verifier sandbox: {error!r}") from error
                raise InconclusiveCheck(
                    PROVIDER_UNAVAILABLE, f"starting a verifier sandbox failed: {error!r}"
                ) from error
            result = await self._check_in_sandbox(use.sandbox, expected_answer, generated_answer)
            use.reusable = result[2] == "checked"
            return result

    async def _check_in_sandbox(
        self, sandbox: AsyncSandbox, expected_answer: str, generated_answer: str
    ) -> tuple[float, str | None, str]:
        """Install the check's runtime in ``sandbox`` unless it has it, then run the check there."""
        try:
            try:
                if not await LIBRARY_CHECK_RUNTIME.is_installed(sandbox):
                    platform = await probe_sandbox_platform(sandbox)
                    try:
                        async with asyncio.timeout(self.config.sandbox_install_timeout_seconds):
                            await LIBRARY_CHECK_RUNTIME.archives(platform)
                    except SandboxRuntimeInstallError:
                        raise
                    except (RuntimeError, TimeoutError) as error:
                        raise _RuntimeBuildError(
                            f"building the check's runtime on this host failed: {error}"
                        ) from error
                    await LIBRARY_CHECK_RUNTIME.install(
                        sandbox, timeout_s=self.config.sandbox_install_timeout_seconds, platform=platform
                    )
            except _RuntimeBuildError:
                raise
            except SandboxRuntimeInstallError as error:
                if error.error_type is None and (error.return_code is None or 0 <= error.return_code < 128):
                    # The sandbox ran the step to its end and it failed, as it will in every sandbox of this image.
                    raise _image_refusal(str(error)) from error
                raise InconclusiveCheck(
                    PROVIDER_REQUEST_FAILED, f"installing the check's runtime failed: {error}"
                ) from error
            except Exception as error:
                # The sandbox did not finish a step, for example because it was stopped meanwhile.
                raise InconclusiveCheck(
                    PROVIDER_REQUEST_FAILED, f"installing the check's runtime failed: {error!r}"
                ) from error
            directory = f"{LIBRARY_CHECK_RUNTIME.directory}/checks/{uuid4().hex}"
            prepared = await sandbox.exec(f"mkdir -p {shlex.quote(directory)}", cwd="/", timeout_s=30)
            if prepared.return_code != 0 or prepared.error_type is not None:
                raise InconclusiveCheck(
                    PROVIDER_REQUEST_FAILED, f"preparing the check failed: {prepared.error_type or prepared.stderr}"
                )
            request = {
                "expected_answer": expected_answer,
                "generated_answer": generated_answer,
                "timeout_s": self.config.library_verifier_timeout_seconds,
                "memory_limit_mb": self.config.library_verifier_memory_limit_mb,
            }
            await upload_text(sandbox, path=f"{directory}/library_check.py", text=_LIBRARY_CHECK.read_text())
            await upload_text(sandbox, path=f"{directory}/request.json", text=json.dumps(request))
            # Shell text, like every other command here: only the Docker, Apptainer, local and OpenSandbox (SDK 1.1 or
            # later) providers run an argument list.
            check = [LIBRARY_CHECK_RUNTIME.python, "-I", f"{directory}/library_check.py", f"{directory}/request.json"]
            result = await sandbox.exec(
                f"{shlex.join(check)}; rc=$?; rm -rf -- {shlex.quote(directory)} || exit 1; exit $rc",
                cwd="/",
                timeout_s=self.config.library_verifier_timeout_seconds + _SANDBOX_CHECK_STARTUP_SECONDS,
            )
        except (InconclusiveCheck, _RuntimeBuildError, HTTPException):
            raise
        except Exception as error:
            raise InconclusiveCheck(PROVIDER_REQUEST_FAILED, f"the verifier sandbox failed: {error!r}") from error
        if result.error_type is not None:
            raise InconclusiveCheck(PROVIDER_REQUEST_FAILED, f"the check did not finish: {result.error_type}")
        if result.return_code in (126, 127):
            raise _image_refusal(
                f"its Python cannot start (exit {result.return_code}): {(result.stderr or '')[-2000:]}"
            )
        lines = (result.stdout or "").strip().splitlines()
        try:
            if result.return_code != 0 or not lines:
                raise ValueError(f"exit {result.return_code}")
            outcome = json.loads(lines[-1])
            return _library_check_result(outcome)
        except (ValueError, KeyError, TypeError) as error:
            raise InconclusiveCheck(
                VERIFIER_ERROR, f"the check failed ({error}): {(result.stderr or '')[-2000:]}"
            ) from error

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
