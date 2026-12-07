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
import importlib.metadata
import json
import multiprocessing as mp
import shlex
import shutil
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
from math_verify.errors import TimeoutException
from omegaconf import OmegaConf
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from pytest import MonkeyPatch, approx, fixture, mark, raises, skip
from sympy import sympify
from sympy.parsing import sympy_parser

from nemo_gym.agents import SandboxRuntimeInstallError
from nemo_gym.agents.utils import sandbox_python
from nemo_gym.client import ServerClient
from nemo_gym.config import ConfigError, ModelServerRef
from nemo_gym.config.global_config import scoped_global_config_dict
from nemo_gym.core import (
    JUDGE_UNPARSEABLE,
    PROVIDER_REQUEST_FAILED,
    PROVIDER_UNAVAILABLE,
    VERIFIER_ERROR,
    EpisodeId,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseOutputItem,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputRefusal,
    NeMoGymResponseOutputText,
    NeMoGymResponseReasoningItem,
    NgFailureEvent,
    TaskId,
)
from nemo_gym.sandbox import SandboxAccess, SandboxCapabilities, SandboxExecResult, create_provider
from nemo_gym.sandbox.providers import registry as provider_registry
from nemo_gym.sandbox.providers.base import SandboxExecArgvUnsupportedError, SandboxHandle, SandboxSpec
from nemo_gym.server_runtime import (
    BorrowedSandbox,
    OwnedSandboxes,
    ResourcesSeedSessionRequest,
    ReverifyMode,
    SandboxGroupSpec,
    is_retryable_dependency_status,
)
from nemo_gym.server_runtime.attempt_sandbox import VerifierSandboxConfig
from nemo_gym.verification import JudgeError, is_judge_failure, judge_failsafe
from resources_servers.math_with_judge import app as math_with_judge_app
from resources_servers.math_with_judge import library_check as math_library
from resources_servers.math_with_judge.app import (
    JudgeEvaluation,
    LibraryJudgeMathResourcesServer,
    LibraryJudgeMathResourcesServerConfig,
    LibraryJudgeMathVerifyRequest,
    LibraryVerifierError,
    LibraryVerifierTimeout,
    _extract_last_boxed_answer,
    _extract_unboxed_answer_candidate,
    _prepare_format_tolerant_response,
)
from resources_servers.math_with_judge.library_check import cap_address_space as _cap_address_space
from resources_servers.math_with_judge.library_check import run_math_verify as _run_math_verify
from resources_servers.math_with_judge.tests.sandbox_fixtures import TEST_VERIFIER_ACCESS
from resources_servers.math_with_judge.tests.sandbox_fixtures import math_verifier_session as math_verifier_session


def _geometric_series_terms(num_terms: int) -> str:
    return "+".join("1" if exponent == 0 else f"x^{exponent}" for exponent in range(num_terms))


def _allocate_after_cap(limit_mb: int | None, allocate_mb: int, result_connection: Any) -> None:
    _cap_address_space(limit_mb)
    try:
        bytearray(allocate_mb * 1024 * 1024)
        result_connection.send("allocated")
    except MemoryError:
        result_connection.send("MemoryError")
    finally:
        result_connection.close()


def _verify_pathological_sympy_expression(result_connection: Any) -> None:
    config = LibraryJudgeMathResourcesServerConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        should_use_judge=False,
        library_verifier_timeout_seconds=1.0,
        judge_model_server=ModelServerRef(
            type="responses_api_models",
            name="math_judge",
        ),
        judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
    )
    resources_server = LibraryJudgeMathResourcesServer(
        config=config,
        server_client=MagicMock(spec=ServerClient),
    )
    generated_answer = "\\boxed{\\frac{x^{800}-1}{x-1}-(" + _geometric_series_terms(800) + ")}"

    try:
        result_connection.send(asyncio.run(resources_server._verify_answer("question", "0", generated_answer)))
    except BaseException as e:
        result_connection.send(e)
    finally:
        result_connection.close()


def _extract_adversarial_answers(result_connection: Any) -> None:
    try:
        response = "x" + " " * 64_000 + "y"
        result_connection.send(
            [_extract_unboxed_answer_candidate(prefix + response) for prefix in ("", "Answer: ", "उत्तर: ")]
            + [
                _extract_unboxed_answer_candidate(prefix + " " * 64_000 + "by substitution")
                for prefix in ("Answer", "**Answer**", "उत्तर")
            ]
            + [_extract_unboxed_answer_candidate("Answer: not 18\n" * 64_000)]
        )
    finally:
        result_connection.close()


def _verify_tolerant_answer_in_process(config: dict, generated: str, result_connection: Any) -> None:
    server = LibraryJudgeMathResourcesServer(
        config=LibraryJudgeMathResourcesServerConfig(**config), server_client=MagicMock(spec=ServerClient)
    )
    try:
        result_connection.send(asyncio.run(server._verify_answer("question", "14", generated)))
    finally:
        result_connection.close()


@mark.usefixtures("math_verifier_session")
class TestApp:
    @fixture
    def config(self) -> LibraryJudgeMathResourcesServerConfig:
        return LibraryJudgeMathResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            judge_model_server=ModelServerRef(
                type="responses_api_models",
                name="math_judge",
            ),
            judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        )

    def _create_response(self, id: str, output_item: NeMoGymResponseOutputItem) -> dict[str, Any]:
        return NeMoGymResponse(
            id=id,
            created_at=1234.5,
            model="response_model",
            object="response",
            output=[output_item],
            parallel_tool_calls=False,
            tool_choice="none",
            tools=[],
        ).model_dump()

    def _check_judge_evaluation(
        self,
        judge_evaluation: JudgeEvaluation,
        question: str,
        first_answer: str,
        second_answer: str,
        expected_create_params: dict[str, Any],
        expected_response_id: str,
        expected_output_item: NeMoGymResponseOutputItem,
    ) -> None:
        expected_prompt = LibraryJudgeMathResourcesServer.JUDGE_PROMPT_TEMPLATE.format(
            question=question, first_answer=first_answer, second_answer=second_answer
        )
        assert judge_evaluation.responses_create_params == NeMoGymResponseCreateParamsNonStreaming(
            **expected_create_params,
            input=[
                {
                    "role": "system",
                    "content": LibraryJudgeMathResourcesServer.JUDGE_SYSTEM_MESSAGE,
                },
                {
                    "role": "user",
                    "content": expected_prompt,
                },
            ],
        )

        actual_response = judge_evaluation.response
        assert actual_response.output == [expected_output_item]
        response_map = actual_response.model_dump(exclude_none=True)
        assert response_map.pop("id") == expected_response_id
        assert response_map.pop("created_at") == approx(1234.5)
        assert response_map.pop("model") == "response_model"
        assert response_map.pop("object") == "response"
        assert response_map.pop("parallel_tool_calls") is False
        assert response_map.pop("tool_choice") == "none"
        assert response_map.pop("tools") == []
        assert list(response_map) == ["output"]

    def _create_response_output_message(self, message_text: str) -> NeMoGymResponseOutputMessage:
        return NeMoGymResponseOutputMessage(
            id=f"ID for {message_text}",
            content=[NeMoGymResponseOutputText(annotations=[], text=message_text, type="output_text")],
            role="assistant",
            status="in_progress",
            type="message",
        )

    def test_extract_last_boxed_answer(self) -> None:
        assert _extract_last_boxed_answer("No boxed answer") is None
        assert _extract_last_boxed_answer(r"First \boxed{wrong}, then \boxed{right}") == "right"
        assert _extract_last_boxed_answer(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"
        assert _extract_last_boxed_answer(r"\boxed{ exact text }") == " exact text "
        assert _extract_last_boxed_answer(r"\boxed{unclosed") is None

    async def test_reverify_mode(self, config: LibraryJudgeMathResourcesServerConfig) -> None:
        resources_server = LibraryJudgeMathResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
        assert await resources_server.get_reverify_mode() == ReverifyMode.STATELESS

    def test_extract_unboxed_answer_candidate(self) -> None:
        assert _extract_unboxed_answer_candidate("Work\n**Answer:** 18") == "18"
        assert _extract_unboxed_answer_candidate("Work\n### Final answer\n\\(\\frac{1}{2}\\)") == r"\(\frac{1}{2}\)"
        assert _extract_unboxed_answer_candidate("गणना\n**उत्तर:** 42") == "42"
        assert _extract_unboxed_answer_candidate("इसलिए उत्तर है 1।") == "1"
        assert _extract_unboxed_answer_candidate("इस प्रकार न्यूनतम मान 9 है।") == "इस प्रकार न्यूनतम मान 9 है"
        assert _extract_unboxed_answer_candidate("<|THINK|>work</|THINK|>\n18") == "18"
        assert _extract_unboxed_answer_candidate("A long response with no separately stated value at all.") is None

    def test_prepare_format_tolerant_response(self) -> None:
        assert _prepare_format_tolerant_response(r"\boxed{१८}") == r"\boxed{18}"
        assert _prepare_format_tolerant_response("Final answer\n$$\n\\boxed{\\dfrac{९}{२५६}\n$$") == (
            "Final answer\n$$\n\\boxed{\\dfrac{9}{256}}$$"
        )
        assert _prepare_format_tolerant_response(r"\boxed{\frac{1}{2}}") == r"\boxed{\frac{1}{2}}"

    def test_adversarial_answer_extraction_is_bounded(self) -> None:
        if "fork" not in mp.get_all_start_methods():
            skip("This regression test requires fork.")
        ctx = mp.get_context("fork")
        parent, child = ctx.Pipe(duplex=False)
        process = ctx.Process(target=_extract_adversarial_answers, args=(child,))
        process.start()
        child.close()
        try:
            # A process deadline catches event-loop-blocking regex regressions
            # without hanging the test worker. The old cleanup takes tens of seconds.
            assert parent.poll(3.0), "Answer extraction blocked on whitespace or repeated negated labels"
            assert parent.recv() == [None] * 7
        finally:
            if process.is_alive():
                process.terminate()
            process.join(timeout=1.0)
            parent.close()

    @mark.parametrize(
        ("generated", "expected", "reward", "extracted"),
        [
            ("Answer: 18 (since x must be positive)", "18", 1.0, "18"),
            ("उत्तर: 18 सेमी", "18", 1.0, "18"),
            ("Answer: 18\nCorrection.\nउत्तर: 19 सेमी", "18", 0.0, "19"),
            ("Answer: 18\nCorrection.\nउत्तर: 19 सेमी", "19", 1.0, "19"),
            ("Intermediate $18$\nFinal answer: 19 (not $18$)", "18", 0.0, "19"),
            ("Intermediate $18$\nFinal answer: 19 (not $18$)", "19", 1.0, "19"),
            ("Final Answer\n$$\n\\frac{1}{2}\n$$", r"\frac{1}{2}", 1.0, "1/2"),
            ("### Final Answer\n\\[\n\\frac{1}{2}\n\\]", r"\frac{1}{2}", 1.0, "1/2"),
            ("Intermediate $18$\nFinal Answer\n$$\n19\n$$", "18", 0.0, "19"),
            ("Intermediate $18$\nFinal Answer\n$$\n19\n$$", "19", 1.0, "19"),
            ("Work\n$$\n\\frac{1}{2}\n$$", r"\frac{1}{2}", 1.0, "1/2"),
            ("Work\n\\[\n\\frac{1}{2}\n\\]", r"\frac{1}{2}", 1.0, "1/2"),
            ("We check the answer by substitution:\n2 * 3 = 6\nHence x = 3.", "3", 1.0, "3"),
            ("We check the answer by substitution:\n2 * 3 = 6\nHence x = 3.", "6", 0.0, "3"),
            ("Answer by substitution:\n2 * 3 = 6\nHence x = 3.", "3", 1.0, "3"),
            ("Answer: p - q", "p - q", 1.0, "p - q"),
            ("Answer: (3, 4)", "(3,4)", 1.0, "Interval.open(3, 4)"),
            ("Answer: (0, 1]", "(0,1]", 1.0, "Interval.Lopen(0, 1)"),
            ("- Answer: 18", "18", 1.0, "18"),
            ("- Answer: 18", "-18", 0.0, "18"),
            ("Answer: $3$ and $4$", "3,4", 1.0, "{3, 4}"),
            ("Work\n$3$ and $4$", "3,4", 1.0, "{3, 4}"),
            ("Intermediate $18$\nFinal Answer\n$$\n19", "18", 0.0, None),
            ("Intermediate $18$\nFinal Answer\n$$\n$$", "18", 0.0, None),
            ("Intermediate $18$\nFinal Answer\n" + "x" * 513 + "\n18", "18", 0.0, None),
            ("Answer: 18\nCorrection.\nउत्तर: 19", "18", 0.0, "19"),
            ("Answer: 18\nCorrection.\nउत्तर: 19", "19", 1.0, "19"),
            ("Intermediate $18$\nFinal answer: no solution", "18", 0.0, None),
            ("Intermediate $18$\nFinal answer: $19$", "19", 1.0, "19"),
            ("Intermediate $18$\n19", "18", 0.0, "19"),
            ("Intermediate $18$\n19", "19", 1.0, "19"),
        ],
    )
    async def test_tolerant_verifier_grades_only_selected_unboxed_answer(
        self,
        config: LibraryJudgeMathResourcesServerConfig,
        generated: str,
        expected: str,
        reward: float,
        extracted: str | None,
    ) -> None:
        server_client = MagicMock(spec=ServerClient)
        server = LibraryJudgeMathResourcesServer(
            config=config.model_copy(update={"should_use_judge": False, "format_tolerant_answer_extraction": True}),
            server_client=server_client,
        )
        # Exercise the production symbolic verifier, not a mocked reward.
        actual_reward, actual_extracted, library_reward, judge = await server._verify_answer(
            "question", expected, generated
        )
        assert actual_reward == library_reward == reward
        if extracted is not None:
            assert actual_extracted == extracted
        else:
            # math-verify can interpret prose as a symbolic product; it must
            # never recover the discarded intermediate value.
            assert actual_extracted != "18"
        assert judge is None
        server_client.post.assert_not_called()

    @mark.parametrize(
        "generated",
        [
            "Answer: - 18",
            "Answer - 18",
            "Answer:\n- 18",
            "**Answer:** **- 18**",
            "उत्तर: - १८",
            "- Answer: - 18",
            "* Answer: - 18",
            "Work\n- 18",
            "Answer: - 18 cm",
        ],
    )
    @mark.parametrize(("expected", "reward"), [("-18", 1.0), ("18", 0.0)])
    async def test_tolerant_verifier_preserves_spaced_unary_minus(self, config, generated, expected, reward):
        server = LibraryJudgeMathResourcesServer(
            config=config.model_copy(update={"should_use_judge": False, "format_tolerant_answer_extraction": True}),
            server_client=MagicMock(spec=ServerClient),
        )
        assert await server._verify_answer("question", expected, generated) == (reward, "-18", reward, None)

    @mark.parametrize(
        "correction",
        ["Correction: the answer is 19.", "After recalculating, the final answer is 19."],
    )
    @mark.parametrize(("expected", "reward"), [("18", 0.0), ("19", 1.0)])
    async def test_tolerant_verifier_uses_later_explicit_correction(self, config, correction, expected, reward):
        server = LibraryJudgeMathResourcesServer(
            config=config.model_copy(update={"should_use_judge": False, "format_tolerant_answer_extraction": True}),
            server_client=MagicMock(spec=ServerClient),
        )
        assert await server._verify_answer("question", expected, "Answer: 18\n" + correction) == (
            reward,
            "19",
            reward,
            None,
        )

    @mark.parametrize(
        ("generated", "selected", "incidental"),
        [
            ("Final answer: 18, since the result is divisible by 3", "18", "3"),
            ("Answer: 19\nWe verified the answer is not 18.", "19", "18"),
            ("Answer: 19\nIf the answer is 18, the equation would not hold.", "19", "18"),
            ("Answer: 19\nSuppose the result is 18 for a contradiction.", "19", "18"),
            ("Answer: 19\nCorrection: the answer is not 18.", "19", "18"),
            ("Answer: 19\nAfter recalculating, the final answer is not 18.", "19", "18"),
            ("Answer: 19\nThe answer is not 18.", "19", "18"),
            ("Answer: 19\nCorrection: if the answer is 18, a contradiction follows.", "19", "18"),
            ("Answer: 19\nCorrection: the answer is possibly 18.", "19", "18"),
        ],
    )
    @mark.parametrize("use_incidental_reference", [False, True])
    async def test_tolerant_verifier_ignores_nonanswer_statements(
        self, config, generated, selected, incidental, use_incidental_reference
    ):
        client = MagicMock(spec=ServerClient)
        server = LibraryJudgeMathResourcesServer(
            config=config.model_copy(update={"should_use_judge": False, "format_tolerant_answer_extraction": True}),
            server_client=client,
        )
        expected = incidental if use_incidental_reference else selected
        reward = 0.0 if use_incidental_reference else 1.0
        assert await server._verify_answer("question", expected, generated) == (reward, selected, reward, None)
        client.post.assert_not_called()

    @mark.parametrize("unit", [r"\text{ cm}", r" \text{ cm}", r"\mathrm{cm}", r" \mathrm{cm}"])
    @mark.parametrize(("expected", "reward"), [(r"\frac{1}{2}", 1.0), ("2", 0.0)])
    async def test_tolerant_verifier_preserves_latex_command_arguments(self, config, unit, expected, reward):
        server = LibraryJudgeMathResourcesServer(
            config=config.model_copy(update={"should_use_judge": False, "format_tolerant_answer_extraction": True}),
            server_client=MagicMock(spec=ServerClient),
        )
        assert await server._verify_answer("question", expected, r"Answer: \frac{1}{2}" + unit) == (
            reward,
            "1/2",
            reward,
            None,
        )

    @mark.parametrize("suffix", [" cm", " (since each term is half)", r"\text{ cm}", r" \text{ cm}"])
    def test_tolerant_verifier_repeated_commands_are_bounded(self, config, suffix):
        if "fork" not in mp.get_all_start_methods():
            skip("This regression test requires fork.")
        config = config.model_copy(update={"should_use_judge": False, "format_tolerant_answer_extraction": True})
        generated = "Answer: " + "+".join([r"\frac{1}{2}"] * 28) + suffix
        ctx = mp.get_context("fork")
        parent, child = ctx.Pipe(duplex=False)
        process = ctx.Process(target=_verify_tolerant_answer_in_process, args=(config.model_dump(), generated, child))
        process.start()
        child.close()
        try:
            assert parent.poll(3.0), "Answer preparation blocked on repeated LaTeX commands"
            reward, extracted, library_reward, judge = parent.recv()
            assert reward == library_reward == 1.0
            assert sympify(extracted) == 14
            assert judge is None
        finally:
            if process.is_alive():
                process.terminate()
            process.join(timeout=1.0)
            parent.close()

    async def test_unboxed_answer_fallback_is_opt_in(self, config: LibraryJudgeMathResourcesServerConfig) -> None:
        strict_server = LibraryJudgeMathResourcesServer(
            config=config.model_copy(update={"should_use_judge": False}),
            server_client=MagicMock(spec=ServerClient),
        )
        assert await strict_server._verify_answer("question", "18", "**उत्तर:** 18") == (
            approx(0.0),
            None,
            approx(0.0),
            None,
        )

        fallback_server = LibraryJudgeMathResourcesServer(
            config=config.model_copy(update={"should_use_judge": False, "format_tolerant_answer_extraction": True}),
            server_client=MagicMock(spec=ServerClient),
        )
        reward, extracted_answer, library_reward, judge_evaluations = await fallback_server._verify_answer(
            "question", "18", "**उत्तर:** १८"
        )
        assert reward == approx(1.0)
        assert extracted_answer == "18"
        assert library_reward == approx(1.0)
        assert judge_evaluations is None

    async def test_verify(self, config: LibraryJudgeMathResourcesServerConfig) -> None:
        server_mock = MagicMock(spec=ServerClient)
        resources_server = LibraryJudgeMathResourcesServer(config=config, server_client=server_mock)
        server_mock.post = AsyncMock()

        question = "Simplify the expression x + 7 - 6"
        expected_answer = "x + 1"
        model_create_params = NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {
                    "role": "user",
                    "content": question,
                }
            ]
        )
        first_part = "$1"
        first_part_item = self._create_response_output_message(first_part)
        first_model_response = NeMoGymResponse(**self._create_response("first_part_id", first_part_item))
        not_equal_verify_request = LibraryJudgeMathVerifyRequest(
            ng_sandbox_access=TEST_VERIFIER_ACCESS,
            responses_create_params=deepcopy(model_create_params),
            response=first_model_response.model_copy(deep=True),
            question=question,
            expected_answer=expected_answer,
        )
        not_equal_verify_response = await resources_server.verify(not_equal_verify_request)
        assert not_equal_verify_response.responses_create_params == model_create_params
        assert not_equal_verify_response.response == first_model_response
        assert not_equal_verify_response.model_dump()["question"] == question
        assert not_equal_verify_response.reward == approx(0.0)
        assert not_equal_verify_response.expected_answer == expected_answer
        assert not_equal_verify_response.extracted_answer is None
        assert not_equal_verify_response.library_reward == approx(0.0)
        assert not_equal_verify_response.judge_evaluations is None
        # No \boxed answer is the model's own failure: trained as 0, not masked.
        assert not_equal_verify_response.mask_sample is False
        server_mock.post.assert_not_awaited()
        assert sorted(list(not_equal_verify_response.model_dump())) == [
            "expected_answer",
            "extracted_answer",
            "failure_kind",
            "failure_reason",
            "judge_evaluations",
            "library_reward",
            "mask_sample",
            "question",
            "response",
            "responses_create_params",
            "reward",
        ]

        second_model_response = first_model_response.model_copy(deep=True)
        second_model_response.output = second_model_response.output + [
            NeMoGymResponseReasoningItem(id="extra_reasoning", summary=[], type="reasoning"),
            self._create_response_output_message(" + x = \\boxed{x + 1}$"),
            NeMoGymResponseOutputMessage(
                id="refusal_finish",
                content=[
                    NeMoGymResponseOutputRefusal(refusal="no response", type="refusal"),
                ],
                role="assistant",
                status="completed",
                type="message",
            ),
        ]
        equal_verify_request = LibraryJudgeMathVerifyRequest(
            ng_sandbox_access=TEST_VERIFIER_ACCESS,
            responses_create_params=deepcopy(model_create_params),
            response=second_model_response.model_copy(deep=True),
            question=question,
            expected_answer=expected_answer,
        )
        equal_verify_response = await resources_server.verify(equal_verify_request)
        assert equal_verify_response.responses_create_params == model_create_params
        assert equal_verify_response.response == second_model_response
        assert equal_verify_response.model_dump()["question"] == question
        assert equal_verify_response.reward == approx(1.0)
        assert equal_verify_response.expected_answer == expected_answer
        assert equal_verify_response.extracted_answer == "x + 1"
        assert equal_verify_response.library_reward == approx(1.0)
        assert equal_verify_response.judge_evaluations is None
        assert sorted(list(equal_verify_response.model_dump())) == [
            "expected_answer",
            "extracted_answer",
            "failure_kind",
            "failure_reason",
            "judge_evaluations",
            "library_reward",
            "mask_sample",
            "question",
            "response",
            "responses_create_params",
            "reward",
        ]

    async def test_verify_answer(self, config: LibraryJudgeMathResourcesServerConfig) -> None:
        server_mock = MagicMock(spec=ServerClient)
        resources_server = LibraryJudgeMathResourcesServer(config=config, server_client=server_mock)
        response_mock = AsyncMock()
        post_mock = MagicMock()
        post_mock.read = response_mock
        server_mock.post = AsyncMock(return_value=post_mock)

        (
            equal_reward,
            equal_extracted_answer,
            equal_library_reward,
            equal_judge_evaluations,
        ) = await resources_server._verify_answer("What is 3 plus 5?", "8", "3 + 5 = \\boxed{8}")
        assert equal_reward == approx(1.0)
        assert equal_extracted_answer == "8"
        assert equal_library_reward == approx(1.0)
        assert equal_judge_evaluations is None

        not_equal_item = self._create_response_output_message(
            f"Conclusion: {LibraryJudgeMathResourcesServer.JUDGE_NOT_EQUAL_LABEL}"
        )
        response_mock.side_effect = [json.dumps(self._create_response("verify_answer_not_equal_id", not_equal_item))]
        not_equal_question = "What is 1 + 1?"
        not_equal_expected_answer = "2"
        not_equal_generated_answer = "3"
        with patch.object(
            resources_server,
            "_verify_answer_with_library_async",
            new_callable=AsyncMock,
        ) as library_verifier:
            (
                not_equal_reward,
                not_equal_extracted_answer,
                not_equal_library_reward,
                not_equal_judge_evaluations,
            ) = await resources_server._verify_answer(
                not_equal_question,
                not_equal_expected_answer,
                not_equal_generated_answer,
            )
            library_verifier.assert_not_awaited()
        assert not_equal_reward == approx(0.0)
        assert not_equal_extracted_answer is None
        assert not_equal_library_reward == approx(0.0)
        assert not_equal_judge_evaluations is None
        server_mock.post.assert_not_awaited()

        first_judge_equal_item = self._create_response_output_message(
            f"I say {LibraryJudgeMathResourcesServer.JUDGE_EQUAL_LABEL} as the verdict"
        )
        second_judge_equal_item = self._create_response_output_message(
            LibraryJudgeMathResourcesServer.JUDGE_EQUAL_LABEL
        )
        response_mock.side_effect = [
            json.dumps(self._create_response("verify_answer_first_judge_equal_id", first_judge_equal_item)),
            json.dumps(self._create_response("verify_answer_second_judge_equal_id", second_judge_equal_item)),
        ]
        judge_equal_question = "What is 14 divided by 10?"
        judge_equal_expected_answer = "1.4"
        judge_equal_generated_answer = r"Reasoning before \boxed{ exact {nested} answer } trailing text"
        exact_boxed_answer = " exact {nested} answer "
        with patch.object(
            resources_server,
            "_verify_answer_with_library_async",
            new=AsyncMock(return_value=(0.0, "math-verify extraction")),
        ) as library_verifier:
            (
                judge_equal_reward,
                judge_equal_extracted_answer,
                judge_equal_library_reward,
                judge_equal_judge_evaluations,
            ) = await resources_server._verify_answer(
                judge_equal_question,
                judge_equal_expected_answer,
                judge_equal_generated_answer,
            )
            library_verifier.assert_awaited_once_with(
                judge_equal_expected_answer,
                judge_equal_generated_answer,
                raise_on_failure=True,
            )
        assert judge_equal_reward == approx(1.0)
        assert judge_equal_extracted_answer == "math-verify extraction"
        assert judge_equal_library_reward == approx(0.0)
        assert len(judge_equal_judge_evaluations) == 2
        self._check_judge_evaluation(
            judge_equal_judge_evaluations[0],
            judge_equal_question,
            judge_equal_expected_answer,
            exact_boxed_answer,
            {},
            "verify_answer_first_judge_equal_id",
            first_judge_equal_item,
        )
        self._check_judge_evaluation(
            judge_equal_judge_evaluations[1],
            judge_equal_question,
            exact_boxed_answer,
            judge_equal_expected_answer,
            {},
            "verify_answer_second_judge_equal_id",
            second_judge_equal_item,
        )

    def test_library_verifier_returns_promptly_for_pathological_sympy_expression(self) -> None:
        if "fork" not in mp.get_all_start_methods():
            skip("This regression test requires fork to bound a stuck SymPy verifier.")

        ctx = mp.get_context("fork")
        result_connection, child_connection = ctx.Pipe(duplex=False)
        process = ctx.Process(target=_verify_pathological_sympy_expression, args=(child_connection,))
        process.start()
        child_connection.close()
        process.join(timeout=4.0)  # Candidate and gold control each get a one-second deadline.

        if process.is_alive():
            process.terminate()
            process.join(timeout=5.0)
            raise AssertionError("library verifier did not return promptly for a real math_verify/SymPy expression")

        assert process.exitcode == 0
        if not result_connection.poll():
            raise AssertionError("library verifier process exited without returning a result") from None
        result = result_connection.recv()
        result_connection.close()

        if isinstance(result, LibraryVerifierError):
            # A child crash or an inconclusive gold control is still a verifier failure.
            return
        if isinstance(result, BaseException):
            raise result

        reward, extracted_answer, library_reward, judge_evaluations = result
        # A candidate timeout scores zero when a fresh child can grade the reference. The
        # regression is that either outcome returns promptly instead of hanging.
        assert reward == approx(0.0) or reward == approx(1.0)
        assert extracted_answer is None or isinstance(extracted_answer, str)
        assert library_reward == approx(reward)
        assert judge_evaluations is None

    async def test_verify_answer_with_library_async(self, config: LibraryJudgeMathResourcesServerConfig) -> None:
        resources_server = LibraryJudgeMathResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

        assert await resources_server._verify_answer_with_library_async("4", "2 + 2 = \\boxed{4}") == (
            approx(1.0),
            "4",
        )
        assert await resources_server._verify_answer_with_library_async("\\boxed{12}", "3 * 4 = \\boxed{12}") == (
            approx(1.0),
            "12",
        )
        assert await resources_server._verify_answer_with_library_async("\\boxed{5}", "10 - 5 = \\boxed{5}") == (
            approx(1.0),
            "5",
        )
        assert await resources_server._verify_answer_with_library_async("4.0", "2 + 2 = \\boxed{\\frac{8}{2}}") == (
            approx(1.0),
            "4",
        )

        assert await resources_server._verify_answer_with_library_async("\\boxed{12}", "3 * 4 = 13") == (
            approx(0.0),
            "13",
        )
        assert await resources_server._verify_answer_with_library_async("17.001", "17") == (
            approx(0.0),
            "17",
        )

        # An expected answer math-verify cannot parse fails the verifier: subclasses that grade with their own
        # _verify_answer keep the 0.0, and this server's own grading asks for the failure instead.
        assert await resources_server._verify_answer_with_library_async("", "") == (
            approx(0.0),
            None,
        )
        with raises(LibraryVerifierError, match="No gold targets found"):
            await resources_server._verify_answer_with_library_async("", "", raise_on_failure=True)

        assert await resources_server._verify_answer_with_library_async("3", "3") == (
            approx(1.0),
            "3",
        )

    @staticmethod
    def _code_that_touches(path: Path) -> str:
        return f"__import__('pathlib').Path({str(path)!r}).touch()"

    @fixture
    def evaluated_texts(self, tmp_path: Path, monkeypatch: MonkeyPatch) -> Path:
        """A file that records every text SymPy's evaluating parser receives, also in the verifier's forked child.

        ``parse_expr``, and ``sympify`` and ``Number`` on a string, all turn the text into code with
        ``stringify_expr`` before they evaluate it.
        """
        record = tmp_path / "evaluated.jsonl"
        stringify_expr = sympy_parser.stringify_expr

        def recording_stringify_expr(text: str, *args: Any) -> str:
            with record.open("a") as file:
                file.write(json.dumps(text) + "\n")
            return stringify_expr(text, *args)

        monkeypatch.setattr(sympy_parser, "stringify_expr", recording_stringify_expr)
        return record

    @staticmethod
    def _tolerant_server(config: LibraryJudgeMathResourcesServerConfig) -> LibraryJudgeMathResourcesServer:
        return LibraryJudgeMathResourcesServer(
            config=config.model_copy(update={"should_use_judge": False, "format_tolerant_answer_extraction": True}),
            server_client=MagicMock(spec=ServerClient),
        )

    def test_sympy_string_parsing_runs_code(self, tmp_path: Path) -> None:
        # The control for the tests below: SymPy's parser runs its input even as Math-Verify calls it
        # (evaluate=False), so a verifier that passed the answer text to it would run this code.
        sentinel = tmp_path / "ran"
        sympy_parser.parse_expr(self._code_that_touches(sentinel), evaluate=False)
        assert sentinel.exists()

    async def test_the_record_sees_what_the_verifier_child_evaluates(
        self, config: LibraryJudgeMathResourcesServerConfig, evaluated_texts: Path
    ) -> None:
        # The harmless twin of the answers below reaches the evaluating parser, so an empty record means something.
        library_reward, _ = await self._tolerant_server(config)._verify_answer_with_library_async(
            "7", "Final answer is 1+2*3"
        )

        assert library_reward == approx(1.0)
        assert "1+2*3" in [text.replace(" ", "") for text in map(json.loads, evaluated_texts.read_text().splitlines())]

    @mark.parametrize(
        "template",
        [
            "\\boxed{{{code}}}",
            "\\boxed{{\\operatorname{{rank}}({code})}}",
            "\\boxed{{\\gcd({code}, 2)}}",
            "\\boxed{{\\text{{{code}}}}}",
            "\\boxed{{\\mathrm{{{code}}}}}",
            "$${code}$$",
            "The final answer is {code}",
            "Final answer is 1+{code}",
            "Final answer is 1+({code} or 0)",
            "Final answer is ３+{code}",
            "Answer: 0+({code})",
            "x = 2*({code})",
            "{code}",
        ],
    )
    async def test_verifier_does_not_run_code_in_the_answer(
        self,
        config: LibraryJudgeMathResourcesServerConfig,
        tmp_path: Path,
        evaluated_texts: Path,
        monkeypatch: MonkeyPatch,
        template: str,
    ) -> None:
        # parse_expr runs its input (see the control above), so no text of the answer other than numerals and arithmetic
        # may reach it, wherever the check runs.
        sentinel = tmp_path / "ran"
        answer = template.format(code=self._code_that_touches(sentinel))
        # A child that timed out or crashed also scores 0, so record that every Math-Verify call on this answer
        # returned.
        verified = tmp_path / "verified"
        run_math_verify = math_library.run_math_verify

        def recording_run_math_verify(*args: Any) -> tuple[float, str | None]:
            with verified.open("a") as file:
                file.write("started\n")
            result = run_math_verify(*args)
            with verified.open("a") as file:
                file.write("returned\n")
            return result

        monkeypatch.setattr(math_library, "run_math_verify", recording_run_math_verify)
        server = self._tolerant_server(config)

        await server._verify_answer_with_library_async("\\pi^{e}", answer)
        assert verified.read_text().split() == ["started", "returned"]
        # This call runs Math-Verify again only when it finds a final-answer candidate.
        await server._verify_answer("question", "\\pi^{e}", answer)
        calls = verified.read_text().split()
        assert calls in (["started", "returned"], ["started", "returned"] * 2)
        assert not sentinel.exists()
        evaluated = evaluated_texts.read_text() if evaluated_texts.exists() else ""
        assert "pathlib" not in evaluated

    @mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS is enforced on Linux only")
    @mark.parametrize(("limit_mb", "outcome"), [(64, "MemoryError"), (None, "allocated")])
    def test_a_capped_child_cannot_allocate_past_the_cap(self, limit_mb: int | None, outcome: str) -> None:
        ctx = mp.get_context("fork")
        result_connection, child_connection = ctx.Pipe(duplex=False)
        process = ctx.Process(target=_allocate_after_cap, args=(limit_mb, 512, child_connection))
        process.start()
        child_connection.close()
        try:
            process.join(timeout=30)
            assert result_connection.poll(timeout=0) and result_connection.recv() == outcome
        finally:
            if process.is_alive():
                process.kill()
                process.join(timeout=5)

    @mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS is enforced on Linux only")
    async def test_the_verifier_scores_an_answer_past_the_memory_cap_0(
        self, config: LibraryJudgeMathResourcesServerConfig, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        server = LibraryJudgeMathResourcesServer(
            config=config.model_copy(update={"library_verifier_memory_limit_mb": 32}),
            server_client=MagicMock(spec=ServerClient),
        )
        refused = tmp_path / "memory-error"

        def allocate_during_check(*args: Any) -> tuple[float, None]:
            # Use a bounded allocation even if the verifier stops applying its cap.
            try:
                bytearray(64 * 1024 * 1024)
            except MemoryError:
                refused.touch()
                raise
            return 1.0, None

        with monkeypatch.context() as patcher:
            patcher.setattr(math_library, "build_library_verifier", lambda: allocate_during_check)
            reward, _ = await server._verify_answer_with_library_async("4", "\\boxed{4}")

        assert refused.exists(), "the child must reach the allocation and raise MemoryError"
        assert reward == 0.0
        # The cap leaves room for an ordinary answer.
        assert (await server._verify_answer_with_library_async("4", "\\boxed{4}"))[0] == approx(1.0)

    def test_run_math_verify_reports_a_timeout_exception_as_a_verifier_failure(self) -> None:
        timeout_mock = MagicMock(side_effect=TimeoutException())
        with raises(LibraryVerifierError, match="TimeoutException"):
            _run_math_verify(timeout_mock, "3", "3")

    def test_run_math_verify_scores_a_failure_on_the_answer_as_wrong(self) -> None:
        def library_verifier(golds, predictions):
            if predictions == golds:
                return 1.0, None
            raise TimeoutException()

        assert _run_math_verify(library_verifier, "3", "\\boxed{9^{9^{9^{9}}} + 8^{8^{8^{8}}}}") == (approx(0.0), None)

    @mark.parametrize("should_use_judge", [False, True])
    async def test_library_failure_is_masked_unless_the_judge_grades_instead(
        self, config: LibraryJudgeMathResourcesServerConfig, should_use_judge: bool
    ) -> None:
        config.should_use_judge = should_use_judge
        server_mock = MagicMock(spec=ServerClient)
        server_mock.post = AsyncMock(
            return_value=MagicMock(
                read=AsyncMock(
                    return_value=json.dumps(
                        self._create_response("judge", self._create_response_output_message("[[A=B]]"))
                    )
                )
            )
        )
        resources_server = LibraryJudgeMathResourcesServer(config=config, server_client=server_mock)
        request = LibraryJudgeMathVerifyRequest(
            ng_sandbox_access=TEST_VERIFIER_ACCESS,
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
            response=NeMoGymResponse(
                **self._create_response("policy", self._create_response_output_message("\\boxed{4}"))
            ),
            question="What is 2 + 2?",
            expected_answer="4",
        )
        # The forked worker exits without reporting a grade. Exercise the worker and the sandbox result decoder.
        with patch.object(math_library, "build_library_verifier", side_effect=SystemExit(1)):
            result = await resources_server.verify(request)

        if should_use_judge:
            # The judge's verdict is a measurement, so the row is graded and trained.
            assert (result.reward, result.mask_sample, result.failure_kind) == (approx(1.0), False, None)
            assert server_mock.post.await_count == 2
        else:
            assert (result.reward, result.mask_sample, result.failure_kind) == (approx(0.0), True, VERIFIER_ERROR)
            assert "child exited without a result" in result.failure_reason
            assert result.response == request.response
            server_mock.post.assert_not_awaited()

    @mark.parametrize(
        ("answer", "control", "reward", "masked"),
        [
            (r"\boxed{5}", (1.0, "4"), 0.0, False),
            (r"\boxed{4}", (1.0, "4"), 1.0, False),
            (r"\boxed{5}", (0.0, None), 0.0, True),
            (r"\boxed{5}", LibraryVerifierTimeout("control timed out"), 0.0, True),
        ],
    )
    async def test_library_deadline_checks_the_reference_in_a_fresh_child(
        self,
        config: LibraryJudgeMathResourcesServerConfig,
        answer: str,
        control: tuple[float, Optional[str]] | LibraryVerifierTimeout,
        reward: float,
        masked: bool,
    ) -> None:
        config.should_use_judge = False
        server = LibraryJudgeMathResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
        request = LibraryJudgeMathVerifyRequest(
            ng_sandbox_access=TEST_VERIFIER_ACCESS,
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
            response=NeMoGymResponse(**self._create_response("policy", self._create_response_output_message(answer))),
            question="What is 2 + 2?",
            expected_answer="$4$",
        )
        grade = AsyncMock(side_effect=[LibraryVerifierTimeout("candidate timed out"), control])
        with patch.object(server, "_grade_with_library", new=grade):
            result = await server.verify(request)

        assert [call.args for call in grade.await_args_list] == [("$4$", answer), ("$4$", r"\boxed{4}")]
        assert (result.reward, result.mask_sample) == (reward, masked)
        assert result.failure_kind == (VERIFIER_ERROR if masked else None)

    async def test_verify_answer_with_judge(self, config: LibraryJudgeMathResourcesServerConfig) -> None:
        server_mock = MagicMock(spec=ServerClient)
        resources_server = LibraryJudgeMathResourcesServer(config=config, server_client=server_mock)
        response_mock = AsyncMock()
        post_mock = MagicMock()
        post_mock.read = response_mock
        server_mock.post = AsyncMock(return_value=post_mock)

        first_not_equal_item = self._create_response_output_message(
            f"{LibraryJudgeMathResourcesServer.JUDGE_NOT_EQUAL_LABEL} is the evaluation"
        )
        response_mock.side_effect = [json.dumps(self._create_response("first_not_equal_id", first_not_equal_item))]
        first_not_equal_question = "What is 2 + 2?"
        first_not_equal_expected_answer = "4"
        first_not_equal_generated_answer = "5"
        (
            first_not_equal_reward,
            first_not_equal_evaluations,
        ) = await resources_server._verify_answer_with_judge(
            first_not_equal_question,
            first_not_equal_expected_answer,
            first_not_equal_generated_answer,
        )
        assert first_not_equal_reward == approx(0.0)
        assert len(first_not_equal_evaluations) == 1
        self._check_judge_evaluation(
            first_not_equal_evaluations[0],
            first_not_equal_question,
            first_not_equal_expected_answer,
            first_not_equal_generated_answer,
            {},
            "first_not_equal_id",
            first_not_equal_item,
        )

        first_equal_item = self._create_response_output_message(LibraryJudgeMathResourcesServer.JUDGE_EQUAL_LABEL)
        second_equal_item = self._create_response_output_message(
            f"I conclude that {LibraryJudgeMathResourcesServer.JUDGE_EQUAL_LABEL}"
        )
        response_mock.side_effect = [
            json.dumps(self._create_response("second_equal_first_id", first_equal_item)),
            json.dumps(self._create_response("second_equal_second_id", second_equal_item)),
        ]
        second_equal_question = "What is 3 divided by 6?"
        second_equal_expected_answer = "1/2"
        second_equal_generated_answer = "0.5"
        (
            second_equal_reward,
            second_equal_evaluations,
        ) = await resources_server._verify_answer_with_judge(
            second_equal_question,
            second_equal_expected_answer,
            second_equal_generated_answer,
        )
        assert second_equal_reward == approx(1.0)
        assert len(second_equal_evaluations) == 2
        self._check_judge_evaluation(
            second_equal_evaluations[0],
            second_equal_question,
            second_equal_expected_answer,
            second_equal_generated_answer,
            {},
            "second_equal_first_id",
            first_equal_item,
        )
        self._check_judge_evaluation(
            second_equal_evaluations[1],
            second_equal_question,
            second_equal_generated_answer,
            second_equal_expected_answer,
            {},
            "second_equal_second_id",
            second_equal_item,
        )

        second_not_equal_item = self._create_response_output_message(
            LibraryJudgeMathResourcesServer.JUDGE_NOT_EQUAL_LABEL
        )
        response_mock.side_effect = [
            json.dumps(self._create_response("second_not_equal_first_id", second_equal_item)),
            json.dumps(self._create_response("second_not_equal_second_id", second_not_equal_item)),
        ]
        second_not_equal_question = "What is 4 times 5?"
        second_not_equal_expected_answer = "20"
        second_not_equal_generated_answer = "20.0"
        (
            second_not_equal_reward,
            second_not_equal_evaluations,
        ) = await resources_server._verify_answer_with_judge(
            second_not_equal_question,
            second_not_equal_expected_answer,
            second_not_equal_generated_answer,
        )
        assert second_not_equal_reward == approx(0.0)
        assert len(second_not_equal_evaluations) == 2
        self._check_judge_evaluation(
            second_not_equal_evaluations[0],
            second_not_equal_question,
            second_not_equal_expected_answer,
            second_not_equal_generated_answer,
            {},
            "second_not_equal_first_id",
            second_equal_item,
        )
        self._check_judge_evaluation(
            second_not_equal_evaluations[1],
            second_not_equal_question,
            second_not_equal_generated_answer,
            second_not_equal_expected_answer,
            {},
            "second_not_equal_second_id",
            second_not_equal_item,
        )

    @mark.parametrize("first_verdict", ["[[ A=B ]]", "[[ A = B ]]", "[[\nA=B\n]]"])
    async def test_whitespace_equal_requires_reverse_judgement(self, config, first_verdict):
        server_mock = MagicMock(spec=ServerClient)
        response_mock = AsyncMock()
        post_mock = MagicMock(read=response_mock)
        server_mock.post = AsyncMock(return_value=post_mock)
        resources_server = LibraryJudgeMathResourcesServer(config=config, server_client=server_mock)
        first_item = self._create_response_output_message(first_verdict)
        second_item = self._create_response_output_message("[[ A != B ]]")
        response_mock.side_effect = [
            json.dumps(self._create_response("first", first_item)),
            json.dumps(self._create_response("second", second_item)),
        ]
        reward, evaluations = await resources_server._verify_answer_with_judge("question", "4", "5")
        assert reward == 0.0
        assert len(evaluations) == 2
        assert server_mock.post.await_count == 2
        assert evaluations[0].response.output[-1].content[-1].text == first_verdict

    async def _generate_and_check_judge_evaluation(
        self,
        resources_server: LibraryJudgeMathResourcesServer,
        question: str,
        expected_answers_equal: bool,
        expected_response_id: str,
        expected_output_item: NeMoGymResponseOutputItem,
    ) -> None:
        first_answer = f"{question}_1"
        second_answer = f"{question}_2"
        (
            actual_answers_equal,
            judge_evaluation,
        ) = await resources_server._generate_judge_evaluation(question, first_answer, second_answer)
        assert actual_answers_equal == expected_answers_equal
        self._check_judge_evaluation(
            judge_evaluation,
            question,
            first_answer,
            second_answer,
            {"max_output_tokens": 1024},
            expected_response_id,
            expected_output_item,
        )

    @mark.parametrize(
        "text, expected_label",
        [
            ("My final verdict is [[A=B]]", "[[A=B]]"),
            ("My final verdict is different [[A!=B]]", "[[A!=B]]"),
            ("First [[A=B]], then [[A!=B]]", "[[A!=B]]"),
        ],
        ids=["equal", "not equal", "last verdict wins"],
    )
    async def test_the_judge_evaluation_saves_the_verdict_it_found(
        self, config: LibraryJudgeMathResourcesServerConfig, text: str, expected_label: str
    ) -> None:
        server_mock = MagicMock(spec=ServerClient)
        resources_server = LibraryJudgeMathResourcesServer(config=config, server_client=server_mock)
        post_mock = MagicMock()
        post_mock.read = AsyncMock(
            return_value=json.dumps(self._create_response("judge_id", self._create_response_output_message(text)))
        )
        server_mock.post = AsyncMock(return_value=post_mock)

        equal, evaluation = await resources_server._generate_judge_evaluation("question", "first", "second")

        assert evaluation.verdict_label == expected_label
        assert equal is (expected_label == "[[A=B]]")
        assert evaluation.model_dump(exclude_none=True)["verdict_label"] == expected_label

    def _judge_reply(self, output: list, **fields: Any) -> dict[str, Any]:
        reply = self._create_response("judge_id", self._create_response_output_message("unused"))
        reply["output"] = [item.model_dump() if hasattr(item, "model_dump") else item for item in output]
        return reply | fields

    @mark.parametrize(
        "case",
        [
            "no label",
            "empty text",
            "reasoning only",
            "refusal",
            "no output",
            "cut with a verdict",
            "cut mid-reasoning",
        ],
    )
    async def test_a_judge_reply_without_a_usable_verdict_masks_the_row(
        self, config: LibraryJudgeMathResourcesServerConfig, case: str
    ) -> None:
        reasoning = NeMoGymResponseReasoningItem(id="reasoning", summary=[], type="reasoning")
        cut = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
        reply = {
            "no label": self._judge_reply([self._create_response_output_message("I cannot tell.")]),
            "empty text": self._judge_reply([self._create_response_output_message("")]),
            "reasoning only": self._judge_reply([reasoning]),
            "refusal": self._judge_reply(
                [
                    NeMoGymResponseOutputMessage(
                        id="refusal",
                        content=[NeMoGymResponseOutputRefusal(refusal="I refuse", type="refusal")],
                        role="assistant",
                        status="completed",
                        type="message",
                    )
                ]
            ),
            "no output": self._judge_reply([]),
            # A cut reply's label may come from text the judge had not finished, so it is not trusted either.
            "cut with a verdict": self._judge_reply([self._create_response_output_message("[[A=B]] so far")], **cut),
            "cut mid-reasoning": self._judge_reply([reasoning], **cut),
        }[case]
        server_mock = MagicMock(spec=ServerClient)
        server_mock.post = AsyncMock(return_value=MagicMock(read=AsyncMock(return_value=json.dumps(reply))))
        resources_server = LibraryJudgeMathResourcesServer(config=config, server_client=server_mock)

        with raises(JudgeError, match="cut off" if case.startswith("cut") else "names neither") as error:
            await resources_server._generate_judge_evaluation("question", "first", "second")
        assert error.value.failure_kind == JUDGE_UNPARSEABLE

        # Through the verify endpoint's failsafe the row is masked, keeps the policy's response, and is re-judged.
        config.should_use_judge = True
        request = LibraryJudgeMathVerifyRequest(
            ng_sandbox_access=TEST_VERIFIER_ACCESS,
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
            response=NeMoGymResponse(
                **self._create_response("policy", self._create_response_output_message("\\boxed{x}"))
            ),
            question="question",
            expected_answer="4",
        )
        row = json.loads((await judge_failsafe(resources_server.verify)(request)).body)
        assert (row["reward"], row["mask_sample"], row["failure_kind"]) == (0.0, True, JUDGE_UNPARSEABLE)
        assert row["_ng_failure_class"] == "judge_failed"
        assert row["response"] == request.response.model_dump(mode="json")

    async def test_a_wrong_answer_the_judge_rejects_is_trained_as_zero(
        self, config: LibraryJudgeMathResourcesServerConfig
    ) -> None:
        config.should_use_judge = True
        server_mock = MagicMock(spec=ServerClient)
        reply = self._create_response("judge", self._create_response_output_message("[[A!=B]]"))
        server_mock.post = AsyncMock(return_value=MagicMock(read=AsyncMock(return_value=json.dumps(reply))))
        resources_server = LibraryJudgeMathResourcesServer(config=config, server_client=server_mock)
        request = LibraryJudgeMathVerifyRequest(
            ng_sandbox_access=TEST_VERIFIER_ACCESS,
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
            response=NeMoGymResponse(
                **self._create_response("policy", self._create_response_output_message("\\boxed{5}"))
            ),
            question="What is 2 + 2?",
            expected_answer="4",
        )
        result = await judge_failsafe(resources_server.verify)(request)
        assert (result.reward, result.mask_sample, result.failure_kind) == (0.0, False, None)
        assert result.judge_evaluations[0].verdict_label == "[[A!=B]]"

    @mark.parametrize("reason", ["max_output_tokens", "content_filter"])
    async def test_zero_token_judge_stop_uses_its_reason(
        self, config: LibraryJudgeMathResourcesServerConfig, reason: str
    ) -> None:
        # vllm_model answers a prompt longer than the judge's window with an empty reply cut before any output token.
        config.should_use_judge = True
        refused = self._judge_reply(
            [self._create_response_output_message("")],
            status="incomplete",
            incomplete_details={"reason": reason},
            usage={
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        )
        server_mock = MagicMock(spec=ServerClient)
        server_mock.post = AsyncMock(return_value=MagicMock(read=AsyncMock(return_value=json.dumps(refused))))
        resources_server = LibraryJudgeMathResourcesServer(config=config, server_client=server_mock)
        request = LibraryJudgeMathVerifyRequest(
            ng_sandbox_access=TEST_VERIFIER_ACCESS,
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
            response=NeMoGymResponse(
                **self._create_response("policy", self._create_response_output_message("\\boxed{5}"))
            ),
            question="What is 2 + 2?",
            expected_answer="4",
        )

        if reason == "content_filter":
            row = json.loads((await judge_failsafe(resources_server.verify)(request)).body)
            assert (row["mask_sample"], row["failure_kind"]) == (True, JUDGE_UNPARSEABLE)
            return

        result = await judge_failsafe(resources_server.verify)(request)

        assert (result.reward, result.mask_sample, result.failure_kind) == (0.0, False, None)
        assert server_mock.post.await_count == 1

    async def test_generate_judge_evaluation(self, config: LibraryJudgeMathResourcesServerConfig) -> None:
        judge_config = config.model_copy(deep=True)
        judge_config.judge_responses_create_params.max_output_tokens = 1024
        server_mock = MagicMock(spec=ServerClient)
        resources_server = LibraryJudgeMathResourcesServer(config=judge_config, server_client=server_mock)
        response_mock = AsyncMock()
        post_mock = MagicMock()
        post_mock.read = response_mock
        server_mock.post = AsyncMock(return_value=post_mock)

        response_mock.return_value = json.dumps({})
        # A body that isn't a valid Response is a broken judge call, not a wrong answer.
        with raises(NgFailureEvent, match="Field required") as failure:
            await resources_server._generate_judge_evaluation("invalid_response", "invalid_1", "invalid_2")
        assert is_judge_failure(failure.value)

        # Replies without a verdict (reasoning only, a refusal, unlabelled text) are covered by
        # test_a_judge_reply_without_a_usable_verdict_masks_the_row.
        not_equal_item = self._create_response_output_message(
            f"Evaluation: {LibraryJudgeMathResourcesServer.JUDGE_NOT_EQUAL_LABEL}"
        )
        response_mock.return_value = json.dumps(self._create_response("not_equal_id", not_equal_item))
        await self._generate_and_check_judge_evaluation(
            resources_server,
            "not_equal_question",
            False,
            "not_equal_id",
            not_equal_item,
        )

        equal_item = self._create_response_output_message(
            f"The evaluation is {LibraryJudgeMathResourcesServer.JUDGE_EQUAL_LABEL}"
        )
        response_mock.return_value = json.dumps(self._create_response("equal_id", equal_item))
        await self._generate_and_check_judge_evaluation(
            resources_server, "equal_question", True, "equal_id", equal_item
        )

        equal_first_item = self._create_response_output_message(
            f"First {LibraryJudgeMathResourcesServer.JUDGE_EQUAL_LABEL}, "
            f"then {LibraryJudgeMathResourcesServer.JUDGE_NOT_EQUAL_LABEL}"
        )
        response_mock.return_value = json.dumps(self._create_response("equal_first_id", equal_first_item))
        await self._generate_and_check_judge_evaluation(
            resources_server,
            "equal_first_question",
            False,
            "equal_first_id",
            equal_first_item,
        )

        not_equal_first_item = self._create_response_output_message(
            f"{LibraryJudgeMathResourcesServer.JUDGE_NOT_EQUAL_LABEL} "
            f"{LibraryJudgeMathResourcesServer.JUDGE_EQUAL_LABEL}"
        )
        response_mock.return_value = json.dumps(self._create_response("not_equal_first_id", not_equal_first_item))
        await self._generate_and_check_judge_evaluation(
            resources_server,
            "not_equal_first_question",
            True,
            "not_equal_first_id",
            not_equal_first_item,
        )

    @mark.parametrize(
        ("first_text", "reverse_text", "expected_reward", "expected_calls"),
        [
            ("[[A!=B]] Wait, equivalent. Final: [[A=B]]", "[[A=B]]", 1.0, 2),
            ("[[A!=B]] Wait, equivalent. Final: [[A=B]]", "[[A!=B]]", 0.0, 2),
            ("[[A=B]] Wait, different. Final: [[A!=B]]", "[[A=B]]", 0.0, 1),
            ("[[A=B]]", "[[A=B]] Final: [[A!=B]]", 0.0, 2),
            ("[[A=B]]", "[[A!=B]] Final: [[A=B]]", 1.0, 2),
            ("[[A!=B]] Final: [[ A = B ]]", "[[ A = B ]]", 1.0, 2),
            ("[[A=B]] Final: [[ A != B ]]", "[[A=B]]", 0.0, 1),
            ("[[ A = B ]]", "[[A=B]] Final: [[ A != B ]]", 0.0, 2),
            ("[[ A = B ]]", "[[A!=B]] Final: [[\nA = B\n]]", 1.0, 2),
            ("[[A=B]] [[A=B]]", "[[A=B]]", 1.0, 2),
            ("[[A!=B]] [[A!=B]]", "[[A=B]]", 0.0, 1),
            # Either pass without a verdict leaves the grade unknown: the row is masked, not scored 0.
            ("No verdict", "[[A=B]]", None, 1),
            ("[[A=B]]", "No verdict", None, 2),
        ],
    )
    async def test_last_verdict_preserves_reverse_check(
        self,
        config: LibraryJudgeMathResourcesServerConfig,
        first_text: str,
        reverse_text: str,
        expected_reward: Optional[float],
        expected_calls: int,
    ) -> None:
        server_mock = MagicMock(spec=ServerClient)
        response_mock = AsyncMock()
        server_mock.post = AsyncMock(return_value=MagicMock(read=response_mock))
        resources_server = LibraryJudgeMathResourcesServer(config=config, server_client=server_mock)
        texts = [first_text, reverse_text]
        response_mock.side_effect = [
            json.dumps(self._create_response(str(index), self._create_response_output_message(text)))
            for index, text in enumerate(texts)
        ]
        if expected_reward is None:
            with raises(JudgeError) as error:
                await resources_server._verify_answer_with_judge("question", "expected", "generated")
            assert error.value.failure_kind == JUDGE_UNPARSEABLE
            assert server_mock.post.await_count == expected_calls
            return
        reward, evaluations = await resources_server._verify_answer_with_judge("question", "expected", "generated")
        assert reward == expected_reward
        assert len(evaluations) == server_mock.post.await_count == expected_calls
        for evaluation, text in zip(evaluations, texts):
            assert evaluation.response.output[-1].content[-1].text == text
        if expected_calls == 2:
            reverse_prompt = evaluations[1].responses_create_params.input[-1].content
            assert reverse_prompt.index("generated") < reverse_prompt.index("expected")

    @mark.parametrize("final_text", ["No verdict", "[[A!=B]]", "[[A=B]]"])
    async def test_verdict_ignores_reasoning_trace(
        self,
        config: LibraryJudgeMathResourcesServerConfig,
        final_text: str,
    ) -> None:
        server_mock = MagicMock(spec=ServerClient)
        response = self._create_response("final", self._create_response_output_message(final_text))
        response["output"].insert(
            0,
            {
                "id": "reasoning",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "[[A!=B]] [[A=B]]"}],
            },
        )
        response_mock = AsyncMock(return_value=json.dumps(response))
        server_mock.post = AsyncMock(return_value=MagicMock(read=response_mock))
        resources_server = LibraryJudgeMathResourcesServer(config=config, server_client=server_mock)
        if final_text == "No verdict":
            # A verdict in the reasoning trace does not stand in for a missing final one.
            with raises(JudgeError, match="names neither"):
                await resources_server._generate_judge_evaluation("question", "first", "second")
            return
        equal, evaluation = await resources_server._generate_judge_evaluation("question", "first", "second")
        assert equal is (final_text == "[[A=B]]")
        assert evaluation.response.output[0].summary[0].text == "[[A!=B]] [[A=B]]"


# ──────────────────────────────────────────────────────────
# Math metrics tests
# ──────────────────────────────────────────────────────────


class TestComputeMetricsIntegration:
    """Test the full compute_metrics method on LibraryJudgeMathResourcesServer."""

    @fixture
    def server(self) -> LibraryJudgeMathResourcesServer:
        config = LibraryJudgeMathResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            judge_model_server=ModelServerRef(type="responses_api_models", name="math_judge"),
            judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        )
        return LibraryJudgeMathResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    def _make_tasks(self):
        """3 tasks × 4 rollouts with varying correctness and some no_answer."""
        return [
            # Task 0: 3 correct, 1 no_answer
            [
                {"reward": 1.0, "library_reward": 1.0, "extracted_answer": "204"},
                {"reward": 1.0, "library_reward": 1.0, "extracted_answer": "204"},
                {"reward": 1.0, "library_reward": 1.0, "extracted_answer": "204"},
                {"reward": 0.0, "library_reward": 0.0, "extracted_answer": None},
            ],
            # Task 1: 1 correct, 1 wrong, 2 no_answer
            [
                {"reward": 1.0, "library_reward": 1.0, "extracted_answer": "113"},
                {"reward": 0.0, "library_reward": 0.0, "extracted_answer": "42"},
                {"reward": 0.0, "library_reward": 0.0, "extracted_answer": None},
                {"reward": 0.0, "library_reward": 0.0, "extracted_answer": None},
            ],
            # Task 2: all wrong, 1 no_answer
            [
                {"reward": 0.0, "library_reward": 0.0, "extracted_answer": "99"},
                {"reward": 0.0, "library_reward": 0.0, "extracted_answer": "42"},
                {"reward": 0.0, "library_reward": 0.0, "extracted_answer": "7"},
                {"reward": 0.0, "library_reward": 0.0, "extracted_answer": None},
            ],
        ]

    def test_pass_at_k(self, server) -> None:
        tasks = self._make_tasks()
        result = server.compute_metrics(tasks)
        # pass@1: avg reward across all rollouts = (3+1+0)/3 tasks, each avg'd over 4 = 33.3%
        assert result["pass@1/symbolic_accuracy"] == approx(100.0 / 3.0, abs=0.01)
        # pass@4: binary per-task (any correct?) = 2/3 tasks = 66.7%
        assert result["pass@4/symbolic_accuracy"] == approx(200.0 / 3.0, abs=0.01)

    def test_majority_at_k(self, server) -> None:
        tasks = self._make_tasks()
        result = server.compute_metrics(tasks)
        assert "majority@4/symbolic_accuracy" in result

    def test_per_sample_aggregate(self, server) -> None:
        tasks = self._make_tasks()
        result = server.compute_metrics(tasks)
        psa = result["per_sample_aggregate"]
        assert "symbolic_accuracy" in psa
        assert len(psa["symbolic_accuracy"]) == 4

    def test_no_answer_tracking(self, server) -> None:
        tasks = self._make_tasks()
        result = server.compute_metrics(tasks)
        assert "pass@1/no_answer" in result
        assert "pass@4/no_answer" in result
        assert "pass@1[avg-of-4]/no_answer" in result
        psa = result["per_sample_aggregate"]
        assert "no_answer" in psa
        assert len(psa["no_answer"]) == 4
        assert psa["no_answer"][0] == approx(0.0)
        assert psa["no_answer"][3] == approx(100.0)
        assert "pass@1[avg-of-2]/no_answer/std_dev_across_runs" in result
        assert "pass@1[avg-of-4]/no_answer/std_dev_across_runs" in result

    def test_no_answer_stats(self, server) -> None:
        tasks = self._make_tasks()
        result = server.compute_metrics(tasks)
        assert "pass@1[avg-of-4]/no_answer/std_dev_across_runs" in result
        assert "pass@1[avg-of-4]/no_answer/std_err_across_runs" in result
        assert result["pass@1[avg-of-4]/no_answer/std_dev_across_runs"] > 0

    def test_stat_key_separator(self, server) -> None:
        tasks = self._make_tasks()
        result = server.compute_metrics(tasks)
        stat_keys = [k for k in result if "std_dev_across_runs" in k]
        for k in stat_keys:
            assert "/std_dev_across_runs" in k, f"Expected / separator in {k}"

    def test_stats_for_all_k_values(self, server) -> None:
        tasks = self._make_tasks()
        result = server.compute_metrics(tasks)
        for k_val in [2, 3, 4]:
            key = f"pass@1[avg-of-{k_val}]/symbolic_accuracy/std_dev_across_runs"
            assert key in result, f"Missing stats for k={k_val}: {key}"

    def test_multi_score(self, server) -> None:
        tasks = self._make_tasks()
        result = server.compute_metrics(tasks)
        assert "pass@1/symbolic_accuracy" in result
        assert "accuracy" not in str(
            [k for k in result if "accuracy" in k and "symbolic" not in k and "judge" not in k]
        )

    def test_empty_tasks(self, server) -> None:
        result = server.compute_metrics([])
        assert result == {}


class TestGetKeyMetrics:
    def test_selects_headlines(self) -> None:
        agent_metrics = {
            "mean/reward": 0.5,
            "mean/library_reward": 0.5,
            "mean/input_tokens": 100.0,
            "mean/output_tokens": 500.0,
            "mean/total_tokens": 600.0,
            "pass@1/symbolic_accuracy": 50.0,
            "pass@1/no_answer": 10.0,
            "pass@1[avg-of-1]/symbolic_accuracy": 50.0,
            "pass@1[avg-of-1]/no_answer": 10.0,
            "pass@1[avg-of-4]/symbolic_accuracy": 45.0,
            "pass@1[avg-of-4]/symbolic_accuracy/std_dev_across_runs": 3.0,
            "pass@1[avg-of-4]/no_answer": 12.0,
            "pass@1[avg-of-4]/no_answer/std_dev_across_runs": 2.0,
            "pass@4/symbolic_accuracy": 70.0,
            "pass@4/no_answer": 15.0,
            "majority@4/symbolic_accuracy": 60.0,
            "majority@4/no_answer": 5.0,
        }
        result = LibraryJudgeMathResourcesServer.get_key_metrics(None, agent_metrics)
        assert "mean/input_tokens" in result
        assert "mean/output_tokens" in result
        assert "mean/reward" not in result
        assert "mean/library_reward" not in result
        assert "mean/total_tokens" not in result
        assert "pass@1[avg-of-4]/symbolic_accuracy" in result
        assert "pass@1[avg-of-4]/no_answer" in result
        assert "pass@4/symbolic_accuracy" in result
        assert "pass@4/no_answer" not in result
        assert "majority@4/symbolic_accuracy" in result
        assert "majority@4/no_answer" not in result
        assert "pass@1[avg-of-4]/symbolic_accuracy/std_dev_across_runs" not in result
        assert "pass@1[avg-of-4]/no_answer/std_dev_across_runs" not in result


class TestAggregateMetrics:
    """Test the full aggregate_metrics route on the math server."""

    async def test_produces_symbolic_and_judge_accuracy(self) -> None:
        from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME, AggregateMetricsRequest

        config = LibraryJudgeMathResourcesServerConfig(
            host="127.0.0.1",
            port=12345,
            entrypoint="app.py",
            name="math_with_judge",
            judge_model_server=ModelServerRef(type="responses_api_models", name="judge"),
            judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        )
        server = LibraryJudgeMathResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

        responses = [
            {
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "reward": 1.0,
                "library_reward": 1.0,
                "judge_evaluations": [{"verdict": "A=B"}],
                "extracted_answer": "42",
            },
            {
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 1,
                "reward": 0.0,
                "library_reward": 0.0,
                "judge_evaluations": [{"verdict": "A!=B"}],
                "extracted_answer": "43",
            },
            {
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "reward": 1.0,
                "library_reward": 1.0,
                "judge_evaluations": None,
                "extracted_answer": "7",
            },
            {
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 1,
                "reward": 0.0,
                "library_reward": 0.0,
                "judge_evaluations": None,
                "extracted_answer": "8",
            },
        ]
        body = AggregateMetricsRequest(verify_responses=responses)
        result = await server.aggregate_metrics(body)
        am = result.agent_metrics

        assert "pass@1/symbolic_accuracy" in am
        assert "pass@1[avg-of-2]/symbolic_accuracy" in am
        assert "majority@2/symbolic_accuracy" in am
        assert "pass@1/judge_accuracy" in am
        assert "pass@1[avg-of-2]/symbolic_accuracy/std_dev_across_runs" in am
        assert "pass@2/symbolic_accuracy" in result.key_metrics
        assert "majority@2/symbolic_accuracy" in result.key_metrics


async def test_empty_response_with_a_verifier_loan_scores_zero_and_counts_every_repeat():
    from unittest.mock import AsyncMock

    from nemo_gym.core import NeMoGymResponse
    from nemo_gym.metrics import compute_pass_majority_metrics
    from resources_servers.math_with_judge.app import LibraryJudgeMathResourcesServer, LibraryJudgeMathVerifyRequest

    original = NeMoGymResponse.model_validate(
        dict(
            id="failed-generation",
            created_at=0,
            model="test",
            object="response",
            output=[
                {
                    "type": "message",
                    "role": "assistant",
                    "id": "answer",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "\\boxed{4}", "annotations": []}],
                }
            ],
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=True,
        )
    )
    body = LibraryJudgeMathVerifyRequest.model_validate(
        dict(
            responses_create_params={"input": "Compute 2+2"},
            response=original.model_copy(update={"output": []}),
            ng_sandbox_access=TEST_VERIFIER_ACCESS,
            question="Compute 2+2",
            expected_answer="4",
        )
    )
    grader = LibraryJudgeMathResourcesServer(
        config=LibraryJudgeMathResourcesServerConfig(
            host="127.0.0.1",
            port=8080,
            entrypoint="",
            name="math",
            judge_model_server=ModelServerRef(type="responses_api_models", name="judge"),
            judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    grader._verify_answer_with_judge = AsyncMock(side_effect=AssertionError("Empty answers must not call the judge"))

    result = (await grader.verify(body)).model_dump(mode="json")
    assert result["reward"] == result["library_reward"] == 0
    assert result["response"]["output"] == []
    assert result["extracted_answer"] is None
    correct = dict(reward=1, library_reward=1, extracted_answer="4")
    metrics = compute_pass_majority_metrics(
        [[result] * 8 + [correct] * 8], score_fn=grader._math_score_fn, answer_key="extracted_answer"
    )[0]
    assert metrics["pass@1[avg-of-16]/symbolic_accuracy"] == 50
    assert metrics["pass@1[avg-of-8]/symbolic_accuracy"] == 0
    assert not grader._verify_answer_with_judge.called


class _FakeLentSandbox:
    """A lent sandbox whose files live under ``root`` and whose check runs with this test's Python.

    ``error_type`` and ``return_code`` replace the check command's outcome, to stand in for a sandbox that fails.
    """

    def __init__(self, root: Path, *, error_type: str | None = None, return_code: int | None = None) -> None:
        self.root = root
        self.error_type = error_type
        self.return_code = return_code
        self.commands: list[Any] = []
        self.disconnected = False

    def local(self, path: str) -> Path:
        return self.root / path.lstrip("/")

    async def upload(self, source: Path, path: str) -> None:
        self.local(path).parent.mkdir(parents=True, exist_ok=True)
        self.local(path).write_bytes(Path(source).read_bytes())

    async def exec(self, command: Any, *, cwd: str, timeout_s: float, **kwargs: Any) -> SandboxExecResult:
        self.commands.append(command)
        if not isinstance(command, str):
            # As AsyncSandbox refuses a list for a provider without SupportsSandboxExecArgv, such as E2B.
            raise SandboxExecArgvUnsupportedError("this sandbox runs shell text only")
        if command.startswith("mkdir -p "):
            self.local(command.removeprefix("mkdir -p ").strip("'")).mkdir(parents=True, exist_ok=True)
            return SandboxExecResult(stdout="", stderr="", return_code=0)
        if self.error_type is not None:
            return SandboxExecResult(stdout=None, stderr=None, return_code=-1, error_type=self.error_type)
        python, flag, script, request = shlex.split(command.partition("; rc=$?")[0])
        completed = subprocess.run(
            [sys.executable, flag, str(self.local(script)), str(self.local(request))],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return SandboxExecResult(
            stdout=completed.stdout,
            stderr=completed.stderr,
            return_code=completed.returncode if self.return_code is None else self.return_code,
        )

    async def disconnect(self) -> None:
        self.disconnected = True


class _InstalledRuntime:
    directory = "/tmp/nemo-gym-math_with_judge_verifier-runtime-test"
    python = "/tmp/nemo-gym-math_with_judge_verifier-runtime-test/python/bin/python3"

    def __init__(
        self,
        *,
        installed: bool = True,
        install_error: Exception | None = None,
        build_error: Exception | None = None,
    ) -> None:
        self.installed = installed
        self.install_error = install_error
        self.build_error = build_error

    async def is_installed(self, sandbox: Any) -> bool:
        return self.installed

    async def archives(self, platform: Any) -> tuple[Path, Path]:
        if self.build_error is not None:
            raise self.build_error
        return Path("python.tar.gz"), Path("site-packages.tar.gz")

    async def install(self, sandbox: Any, *, timeout_s: float, platform: Any = None) -> None:
        self.platform = platform
        if self.install_error is not None:
            raise self.install_error
        self.installed = True


class _ShellOnlyProvider:
    """A provider without ``SupportsSandboxExecArgv``, as E2B is: a real sandbox hands it shell text only.

    Its files live under ``root``, and the check runs with this test's Python. It applies ``no_network`` and records
    the specs of the sandboxes it creates and the IDs of those it closes.
    """

    name = "shell_only"
    capabilities = SandboxCapabilities(network_rules=frozenset({"inherit", "no_network"}))

    def __init__(self, root: Path) -> None:
        self.root = root
        self.commands: list[str] = []
        self.created: list[SandboxSpec] = []
        self.closed: list[str] = []

    def local(self, path: str) -> Path:
        return self.root / path.lstrip("/")

    def network_options(self, rule: str, hosts: Any, provider_options: Any) -> dict[str, Any]:
        return {**provider_options, "network": rule}

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        self.created.append(spec)
        return SandboxHandle(sandbox_id=f"own-{len(self.created)}", provider_name=self.name, raw=None)

    async def close(self, handle: SandboxHandle) -> None:
        self.closed.append(handle.sandbox_id)

    async def connect(self, descriptor: Any) -> SandboxHandle:
        return SandboxHandle(sandbox_id=str(descriptor["sandbox_id"]), provider_name=self.name, raw=None)

    async def serialize_handle(self, handle: SandboxHandle, *, scope: str | None = None) -> dict[str, Any]:
        return {"sandbox_id": handle.sandbox_id}

    async def exec(self, handle: SandboxHandle, command: str, *, timeout_s: float | None = None, **kwargs: Any):
        self.commands.append(command)
        words = shlex.split(command.partition("; rc=$?")[0])
        if words[:2] == ["mkdir", "-p"]:
            self.local(words[2]).mkdir(parents=True, exist_ok=True)
            return SandboxExecResult(stdout="", stderr="", return_code=0)
        _, flag, script, request = words
        completed = subprocess.run(
            [sys.executable, flag, str(self.local(script)), str(self.local(request))],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return SandboxExecResult(stdout=completed.stdout, stderr=completed.stderr, return_code=completed.returncode)

    async def upload_file(self, handle: SandboxHandle, local_path: Path | str, remote_path: str) -> None:
        self.local(remote_path).parent.mkdir(parents=True, exist_ok=True)
        self.local(remote_path).write_bytes(Path(local_path).read_bytes())

    async def aclose(self) -> None:
        pass


class TestLentSandboxCheck:
    @fixture(autouse=True)
    def _platform(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(math_with_judge_app, "probe_sandbox_platform", AsyncMock(return_value="linux-x86_64"))

    @fixture
    def server(self) -> LibraryJudgeMathResourcesServer:
        server = LibraryJudgeMathResourcesServer(
            config=LibraryJudgeMathResourcesServerConfig(
                host="0.0.0.0",
                port=8080,
                entrypoint="",
                name="",
                should_use_judge=False,
                judge_model_server=ModelServerRef(type="responses_api_models", name="math_judge"),
                judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
            ),
            server_client=MagicMock(spec=ServerClient),
        )
        # A lent sandbox replaces this server's own child process; it must never run here.
        return server

    @mark.parametrize("environment", ["nemo_fabric_deepagents_math", "simple_strands_math"])
    def test_legacy_recipe_without_a_verifier_fails_at_startup(self, server, environment: str) -> None:
        root = Path(__file__).resolve().parents[3]
        server.config.name = "math_with_judge"
        server.server_client.global_config_dict = OmegaConf.load(root / "environments" / environment / "config.yaml")
        with raises(ConfigError, match=f"{environment}_environment_server uses legacy_agent"):
            server.setup_webserver()

    @staticmethod
    def _request(answer: str) -> LibraryJudgeMathVerifyRequest:
        access = SandboxAccess.model_validate(
            {"connection": {"provider_config_ref": "sandbox", "descriptor": {"id": "lent"}}, "workdir": "/workspace"}
        )
        return LibraryJudgeMathVerifyRequest(
            question="What is 2 + 2?",
            expected_answer="4",
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
            response=NeMoGymResponse(
                id="r",
                created_at=0.0,
                model="m",
                object="response",
                output=[
                    NeMoGymResponseOutputMessage(
                        id="m",
                        content=[NeMoGymResponseOutputText(annotations=[], text=answer, type="output_text")],
                        role="assistant",
                        status="completed",
                        type="message",
                    )
                ],
                parallel_tool_calls=False,
                tool_choice="none",
                tools=[],
            ),
            ng_sandbox_access=access,
        )

    def _post(self, server: LibraryJudgeMathResourcesServer, answer: str) -> Any:
        """POST /verify with the loan, which dumps leave out, as the Environment Server sends it."""
        from fastapi.testclient import TestClient

        request = self._request(answer)
        row = request.model_dump(mode="json") | {
            "ng_sandbox_access": request.ng_sandbox_access.model_dump(mode="json")
        }
        return TestClient(server.setup_webserver(), raise_server_exceptions=False).post("/verify", json=row)

    @mark.parametrize("observed", [False, True], ids=["plain", "observed"])
    @mark.parametrize("answer", ["", "4", "\\boxed{4}"])
    def test_verify_without_a_sandbox_refuses_before_scoring(
        self, server, tmp_path: Path, answer: str, observed: bool
    ) -> None:
        from fastapi.testclient import TestClient

        path = "/verify"
        if observed:
            # gym eval submit turns observability on; its rollout routes run /verify inside observe_verifier.
            server.server_client.global_config_dict = {
                "observability_enabled": True,
                "model_call_capture_dir": str(tmp_path),
            }
            path = "/ng-rollout/r1/verify"
        # The response model deliberately hides the loan in dumps, as would a replayed or direct request.
        row = self._request(answer).model_dump(mode="json")
        assert "ng_sandbox_access" not in row
        response = TestClient(server.setup_webserver(), raise_server_exceptions=False).post(path, json=row)
        assert response.status_code == 422
        # ns_tools tells a grader that needs a loan by exactly this location.
        assert any(error["loc"] == ["body", "ng_sandbox_access"] for error in response.json()["detail"])
        assert "reward" not in response.json()

    @mark.parametrize(("answer", "reward"), [("2 + 2 = \\boxed{4}", 1.0), ("\\boxed{5}", 0.0)])
    async def test_the_check_runs_in_the_lent_sandbox(
        self, server: LibraryJudgeMathResourcesServer, tmp_path: Path, monkeypatch: MonkeyPatch, answer: str, reward
    ) -> None:
        sandbox = _FakeLentSandbox(tmp_path)
        monkeypatch.setattr(math_with_judge_app, "borrow", AsyncMock(return_value=sandbox))
        monkeypatch.setattr(math_with_judge_app, "LIBRARY_CHECK_RUNTIME", _InstalledRuntime())

        response = await server.verify(self._request(answer))

        assert (response.reward, response.library_reward, response.mask_sample) == (reward, reward, False)
        assert response.extracted_answer == ("4" if reward else "5")
        python, flag, script, request = shlex.split(sandbox.commands[-1].partition("; rc=$?")[0])
        assert (python, flag) == (_InstalledRuntime.python, "-I")
        assert (
            sandbox.local(script).read_text()
            == Path(math_with_judge_app.__file__).with_name("library_check.py").read_text()
        )
        sent = json.loads(sandbox.local(request).read_text())
        assert (sent["timeout_s"], sent["memory_limit_mb"]) == (
            server.config.library_verifier_timeout_seconds,
            server.config.library_verifier_memory_limit_mb,
        )
        assert sandbox.disconnected
        assert "ng_sandbox_access" not in response.model_dump()

    async def test_the_check_runs_on_a_provider_that_takes_only_shell_text(
        self, server: LibraryJudgeMathResourcesServer, tmp_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        # A real sandbox refuses an argument list before running it on such a provider, which would mask every row.
        provider = _ShellOnlyProvider(tmp_path)
        sandbox = await BorrowedSandbox.connect({"sandbox_id": "lent"}, provider=provider, owns_provider=True)
        monkeypatch.setattr(math_with_judge_app, "borrow", AsyncMock(return_value=sandbox))
        monkeypatch.setattr(math_with_judge_app, "LIBRARY_CHECK_RUNTIME", _InstalledRuntime())

        response = await server.verify(self._request("\\boxed{4}"))

        assert (response.reward, response.mask_sample) == (1.0, False)
        _, flag, script, request = shlex.split(provider.commands[-1].partition("; rc=$?")[0])
        assert (flag, Path(script).name, Path(request).name) == ("-I", "library_check.py", "request.json")

    def test_sixteen_requests_without_a_loan_share_one_owned_sandbox(
        self, server: LibraryJudgeMathResourcesServer, tmp_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        from fastapi.testclient import TestClient

        # A re-verification lends no sandbox: the check runs in one this server starts with no network, then stops.
        providers: list[_ShellOnlyProvider] = []

        class _Provider(_ShellOnlyProvider):
            def __init__(self) -> None:
                super().__init__(tmp_path)
                providers.append(self)

        monkeypatch.setitem(provider_registry._PROVIDER_REGISTRY, "shell_only", _Provider)
        monkeypatch.setattr(math_with_judge_app, "LIBRARY_CHECK_RUNTIME", _InstalledRuntime())
        server.server_client.global_config_dict = {"grader_sandbox": {"shell_only": {}}}
        server.config = server.config.model_copy(
            update={
                "name": "math_with_judge",
                "own_verifier_sandbox": VerifierSandboxConfig(provider="grader_sandbox", ttl_s=60),
            }
        )
        server.check_sandbox_provider()
        row = self._request("\\boxed{4}").model_dump(mode="json")
        assert "ng_sandbox_access" not in row

        with TestClient(server.setup_webserver()) as client:
            for index in range(16):
                response = client.post("/verify", json=row)
                assert response.status_code == 200 and response.json()["reward"] == 1.0
                assert providers[0].closed == ([] if index < 15 else ["own-1"])
        ((spec,),) = [provider.created for provider in providers]
        assert (spec.image, spec.workdir, spec.provider_options["network"]) == (
            server.config.verifier_sandbox_image,
            math_with_judge_app.VERIFIER_SANDBOX_WORKDIR,
            "no_network",
        )
        assert providers[0].closed == ["own-1"]

    @mark.parametrize(
        ("create_error", "close_error", "answered"),
        [
            (ValueError("the image option is invalid"), None, 422),
            (ConnectionError("the provider is unreachable"), None, "masked"),
            (None, RuntimeError("the stop failed"), "graded"),
        ],
        ids=["configuration", "outage", "failed_stop"],
    )
    def test_the_own_sandbox_start_fails_as_the_environment_servers_does(
        self,
        server: LibraryJudgeMathResourcesServer,
        tmp_path: Path,
        monkeypatch: MonkeyPatch,
        create_error: Exception | None,
        close_error: Exception | None,
        answered: int | str,
    ) -> None:
        from fastapi.testclient import TestClient

        # A configuration that cannot start a sandbox is refused for good, an outage masks the row, and a stop that
        # fails after the check leaves the grade to stand.
        class _Provider(_ShellOnlyProvider):
            def __init__(self) -> None:
                super().__init__(tmp_path)

            async def create(self, spec: SandboxSpec) -> SandboxHandle:
                if create_error is not None:
                    raise create_error
                return await super().create(spec)

            async def close(self, handle: SandboxHandle) -> None:
                if close_error is not None:
                    raise close_error

        monkeypatch.setitem(provider_registry._PROVIDER_REGISTRY, "shell_only", _Provider)
        monkeypatch.setattr(math_with_judge_app, "LIBRARY_CHECK_RUNTIME", _InstalledRuntime())
        server.server_client.global_config_dict = {"grader_sandbox": {"shell_only": {}}}
        server.config = server.config.model_copy(
            update={
                "name": "math_with_judge",
                "verifier_sandbox_max_uses": 1,
                "own_verifier_sandbox": VerifierSandboxConfig(provider="grader_sandbox", ttl_s=60),
            }
        )

        response = TestClient(server.setup_webserver(), raise_server_exceptions=False).post(
            "/verify", json=self._request("\\boxed{4}").model_dump(mode="json")
        )

        if answered == 422:
            assert response.status_code == 422 and "Cannot start a verifier sandbox" in response.json()["detail"]
        else:
            assert response.status_code == 200
            assert (response.json()["mask_sample"], response.json()["reward"]) == (
                (True, 0.0) if answered == "masked" else (False, 1.0)
            )

    def test_startup_refuses_an_own_sandbox_its_provider_cannot_cut_off_the_network(
        self, server: LibraryJudgeMathResourcesServer, monkeypatch: MonkeyPatch
    ) -> None:
        class _OpenProvider(_ShellOnlyProvider):
            capabilities = SandboxCapabilities()

        monkeypatch.setitem(provider_registry._PROVIDER_REGISTRY, "open", _OpenProvider)
        server.server_client.global_config_dict = {"grader_sandbox": {"open": {}}}
        server.config = server.config.model_copy(
            update={"own_verifier_sandbox": VerifierSandboxConfig(provider="grader_sandbox", ttl_s=60)}
        )

        with raises(ValueError, match="cannot apply network 'no_network'"):
            server.check_sandbox_provider()

    async def test_the_runtime_is_installed_when_the_sandbox_lacks_it(
        self, server: LibraryJudgeMathResourcesServer, tmp_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        runtime = _InstalledRuntime(installed=False)
        monkeypatch.setattr(math_with_judge_app, "borrow", AsyncMock(return_value=_FakeLentSandbox(tmp_path)))
        monkeypatch.setattr(math_with_judge_app, "LIBRARY_CHECK_RUNTIME", runtime)

        response = await server.verify(self._request("\\boxed{4}"))

        assert runtime.installed and response.reward == 1.0
        # The platform this server probed for the build is the one installed; the sandbox is not probed twice.
        assert runtime.platform == "linux-x86_64" and math_with_judge_app.probe_sandbox_platform.await_count == 1

    @mark.parametrize(
        ("borrow_error", "sandbox_kwargs", "install_error", "failure_kind"),
        [
            (RuntimeError("gone"), {}, None, PROVIDER_UNAVAILABLE),
            # A group stopped or killed while the runtime installs: the provider failed, not the image.
            (
                None,
                {},
                SandboxRuntimeInstallError("gone", return_code=-1, error_type="container_gone"),
                PROVIDER_REQUEST_FAILED,
            ),
            (None, {}, SandboxRuntimeInstallError("killed", return_code=137), PROVIDER_REQUEST_FAILED),
            # Python's subprocess, as the local provider and the docker CLI use, reports a signal as a negative code.
            (None, {}, SandboxRuntimeInstallError("killed", return_code=-9), PROVIDER_REQUEST_FAILED),
            (None, {"error_type": "timeout"}, None, PROVIDER_REQUEST_FAILED),
            (None, {"return_code": 1}, None, VERIFIER_ERROR),
        ],
    )
    async def test_a_sandbox_that_cannot_check_masks_the_sample(
        self,
        server: LibraryJudgeMathResourcesServer,
        tmp_path: Path,
        monkeypatch: MonkeyPatch,
        borrow_error: Exception | None,
        sandbox_kwargs: dict[str, Any],
        install_error: Exception | None,
        failure_kind: str,
    ) -> None:
        sandbox = _FakeLentSandbox(tmp_path, **sandbox_kwargs)
        borrow = AsyncMock(side_effect=borrow_error) if borrow_error else AsyncMock(return_value=sandbox)
        monkeypatch.setattr(math_with_judge_app, "borrow", borrow)
        monkeypatch.setattr(
            math_with_judge_app,
            "LIBRARY_CHECK_RUNTIME",
            _InstalledRuntime(installed=install_error is None, install_error=install_error),
        )

        response = await server.verify(self._request("\\boxed{4}"))

        assert (response.reward, response.mask_sample, response.failure_kind) == (0.0, True, failure_kind)
        assert sandbox.disconnected == (borrow_error is None)

    async def test_a_runtime_this_host_cannot_build_fails_the_request(
        self, server: LibraryJudgeMathResourcesServer, tmp_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        # Masking would hide a host problem (no uv, no package index) in every sample.
        sandbox = _FakeLentSandbox(tmp_path)
        monkeypatch.setattr(math_with_judge_app, "borrow", AsyncMock(return_value=sandbox))
        runtime = _InstalledRuntime(installed=False, build_error=RuntimeError("requires uv on the host"))
        monkeypatch.setattr(math_with_judge_app, "LIBRARY_CHECK_RUNTIME", runtime)

        with raises(RuntimeError, match="requires uv on the host"):
            await server.verify(self._request("\\boxed{4}"))
        assert not runtime.installed and sandbox.disconnected

    async def test_candidate_and_reference_timeouts_in_the_sandbox_mask_the_sample(
        self, server: LibraryJudgeMathResourcesServer, tmp_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        # Neither bounded child can produce a grade at this deadline.
        server.config = server.config.model_copy(update={"library_verifier_timeout_seconds": 1e-6})
        monkeypatch.setattr(math_with_judge_app, "borrow", AsyncMock(return_value=_FakeLentSandbox(tmp_path)))
        monkeypatch.setattr(math_with_judge_app, "LIBRARY_CHECK_RUNTIME", _InstalledRuntime())
        operations, resources_operation = [], math_with_judge_app.resources_operation

        @contextlib.asynccontextmanager
        async def recorded_operation(*args: Any, **kwargs: Any) -> Any:
            async with resources_operation(*args, **kwargs) as operation:
                operations.append(operation)
                yield operation

        monkeypatch.setattr(math_with_judge_app, "resources_operation", recorded_operation)

        response = await server.verify(self._request("\\boxed{4}"))

        assert (response.reward, response.mask_sample, response.failure_kind) == (0.0, True, VERIFIER_ERROR)
        assert [operation.outcome for operation in operations] == ["timeout", "timeout"]

    async def test_checks_in_lent_sandboxes_share_the_verifier_limit(
        self, server: LibraryJudgeMathResourcesServer, monkeypatch: MonkeyPatch
    ) -> None:
        server._library_verifier_semaphore = asyncio.Semaphore(1)
        running, most = 0, 0

        async def check(*args: Any) -> tuple[float, str | None, str]:
            nonlocal running, most
            running += 1
            most = max(most, running)
            await asyncio.sleep(0.01)
            running -= 1
            return 1.0, "4", "checked"

        monkeypatch.setattr(server, "_check_in_lent_sandbox", check)
        access = self._request("\\boxed{4}").ng_sandbox_access

        await asyncio.gather(*(server._verify_answer_in_lent_sandbox(access, "4", "\\boxed{4}") for _ in range(3)))

        assert most == 1

    @mark.parametrize(
        "borrow_error",
        [ModuleNotFoundError("OpenSandbox SDK is required"), ValueError("no provider block")],
        ids=["missing_sdk", "unresolvable_block"],
    )
    def test_a_provider_this_server_cannot_use_refuses_the_request_for_good(
        self, server: LibraryJudgeMathResourcesServer, monkeypatch: MonkeyPatch, borrow_error: Exception
    ) -> None:
        # Masking would hide the configuration error in every sample, and every retry would fail the same way.
        monkeypatch.setattr(math_with_judge_app, "borrow", AsyncMock(side_effect=borrow_error))
        monkeypatch.setattr(math_with_judge_app, "get_global_config_dict", lambda: {})

        response = self._post(server, "\\boxed{4}")

        assert response.status_code == 422 and not is_retryable_dependency_status(response.status_code)
        assert str(borrow_error) in response.json()["detail"]

    async def test_a_borrow_that_fails_although_the_provider_resolves_masks_the_sample(
        self, server: LibraryJudgeMathResourcesServer, monkeypatch: MonkeyPatch
    ) -> None:
        # The configuration resolves, so the lent sandbox itself failed, for example by going away: not a refusal.
        monkeypatch.setattr(math_with_judge_app, "borrow", AsyncMock(side_effect=ValueError("sandbox does not exist")))
        monkeypatch.setattr(math_with_judge_app, "get_global_config_dict", lambda: {"sandbox": {"docker": {}}})

        response = await server.verify(self._request("\\boxed{4}"))

        assert (response.reward, response.mask_sample, response.failure_kind) == (0.0, True, PROVIDER_UNAVAILABLE)

    @mark.parametrize(
        ("install_error", "check_exit"),
        [
            (SandboxRuntimeInstallError("bash: not found", return_code=127), None),
            (SandboxRuntimeInstallError("No sandbox Python runtime is available for Linux on riscv64"), None),
            (None, 126),
        ],
        ids=["installer_cannot_run", "unsupported_platform", "python_cannot_start"],
    )
    def test_an_image_that_cannot_run_the_runtime_refuses_the_request_for_good(
        self,
        server: LibraryJudgeMathResourcesServer,
        tmp_path: Path,
        monkeypatch: MonkeyPatch,
        install_error: Exception | None,
        check_exit: int | None,
    ) -> None:
        # Every sandbox of the image fails the same way, so masking would hide it in every sample.
        monkeypatch.setattr(
            math_with_judge_app, "borrow", AsyncMock(return_value=_FakeLentSandbox(tmp_path, return_code=check_exit))
        )
        monkeypatch.setattr(
            math_with_judge_app,
            "LIBRARY_CHECK_RUNTIME",
            _InstalledRuntime(installed=install_error is None, install_error=install_error),
        )

        response = self._post(server, "\\boxed{4}")

        assert response.status_code == 422 and "cannot run the check's runtime" in response.json()["detail"]

    async def test_inconclusive_checks_refuse_the_request_only_once_they_persist(
        self, server: LibraryJudgeMathResourcesServer, tmp_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        # Two checks run at once. A burst of failures, even one queued far past that, is masked: a provider that is down
        # for a while recovers. Failures that go on with no check run for _PERSISTENT_FAILURE_SECONDS are refused.
        server.config = server.config.model_copy(update={"library_verifier_max_concurrency": 2})
        clock = [1000.0]
        monkeypatch.setattr(math_with_judge_app, "monotonic", lambda: clock[0])
        monkeypatch.setattr(math_with_judge_app, "LIBRARY_CHECK_RUNTIME", _InstalledRuntime())
        borrow = AsyncMock(side_effect=RuntimeError("no such container"))
        monkeypatch.setattr(math_with_judge_app, "borrow", borrow)

        burst = await asyncio.gather(*(server.verify(self._request("\\boxed{4}")) for _ in range(10)))
        assert all(response.mask_sample for response in burst)
        clock[0] += math_with_judge_app._PERSISTENT_FAILURE_SECONDS
        with raises(HTTPException) as refused:
            await server.verify(self._request("\\boxed{4}"))
        assert refused.value.status_code == 422 and "11 checks in a row" in refused.value.detail

        # A quiet gap as long starts a new run of failures, and so does a check that runs.
        clock[0] += math_with_judge_app._PERSISTENT_FAILURE_SECONDS + 1
        assert (await server.verify(self._request("\\boxed{4}"))).mask_sample
        borrow.side_effect, borrow.return_value = None, _FakeLentSandbox(tmp_path)
        assert (await server.verify(self._request("\\boxed{4}"))).reward == 1.0
        borrow.side_effect = RuntimeError("no such container")
        clock[0] += math_with_judge_app._PERSISTENT_FAILURE_SECONDS
        assert (await server.verify(self._request("\\boxed{4}"))).mask_sample

    def test_the_check_script_times_out_like_the_server_check(self, tmp_path: Path) -> None:
        request = tmp_path / "request.json"
        request.write_text(
            json.dumps(
                {"expected_answer": "4", "generated_answer": "\\boxed{4}", "timeout_s": 1e-6, "memory_limit_mb": None}
            )
        )
        script = Path(math_with_judge_app.__file__).with_name("library_check.py")

        completed = subprocess.run(
            [sys.executable, "-I", str(script), str(request)], capture_output=True, text=True, timeout=120
        )

        assert completed.returncode == 0, completed.stderr
        assert json.loads(completed.stdout) == {"reward": 0.0, "extracted_answer": None, "outcome": "timeout"}


async def test_the_seed_reply_declares_a_separate_verifier_and_its_image() -> None:
    # The Environment Server starts a fresh sandbox for /verify from the declared image; the agent gets none of it.
    server = LibraryJudgeMathResourcesServer(
        config=LibraryJudgeMathResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            judge_model_server=ModelServerRef(type="responses_api_models", name="math_judge"),
            judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        ),
        server_client=MagicMock(spec=ServerClient),
    )

    reply = await server.seed_session(
        ResourcesSeedSessionRequest(
            resources_session_id="session",
            episode_id=EpisodeId(rollout_id="0-0"),
            task_id=TaskId(taskset="aime25", task_id="0"),
            task_data={"question": "What is 2 + 2?", "expected_answer": "4"},
        )
    )

    assert reply.verifier_mode == "separate"
    assert reply.sandbox_group is None
    assert reply.verifier_group == SandboxGroupSpec(
        image="python:3.13-slim", workdir="/workspace", max_verifier_uses=16
    )
    wire = reply.model_dump()
    assert wire["verifier_mode"] == "separate"
    assert wire["verifier_group"]["image"] == "python:3.13-slim"


def _docker_answers() -> bool:
    try:
        return (
            shutil.which("docker") is not None
            and subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


async def test_the_check_runs_for_real_in_a_lent_docker_sandbox() -> None:
    # The whole lent path on a real provider: borrow, install the runtime, upload, run the check, release.
    if not _docker_answers():
        skip("the check runs in a Docker sandbox, and no Docker daemon answers")
    server = LibraryJudgeMathResourcesServer(
        config=LibraryJudgeMathResourcesServerConfig(
            host="127.0.0.1",
            port=1,
            entrypoint="",
            name="math_with_judge",
            should_use_judge=False,
            judge_model_server=ModelServerRef(type="responses_api_models", name="math_judge"),
            judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    global_config = OmegaConf.create({"sandbox": {"docker": {}}})
    with scoped_global_config_dict(global_config):
        owner = OwnedSandboxes(
            create_provider({"docker": {}}),
            state_dir=None,
            server_name="math_with_judge_test",
            provider_config_ref="sandbox",
            global_config=global_config,
        )
        try:
            # A cold host first builds the runtime (uv, a Python download and PyPI) and pulls the image.
            async with asyncio.timeout(900):
                config = VerifierSandboxConfig(provider="sandbox", ttl_s=900)
                workdir = math_with_judge_app.VERIFIER_SANDBOX_WORKDIR
                sandbox = await owner.create(
                    "verify", owner.spec(config, image=server.config.verifier_sandbox_image, workdir=workdir)
                )
                access = await owner.access("verify", workdir=workdir)

                right = await server._verify_answer_in_lent_sandbox(access, "\\frac{1}{2}", "So it is \\boxed{0.5}.")
                wrong = await server._verify_answer_in_lent_sandbox(access, "\\frac{1}{2}", "So it is \\boxed{2}.")
                checks = f"{math_with_judge_app.LIBRARY_CHECK_RUNTIME.directory}/checks"
                remaining = await sandbox.exec(f"ls -A {shlex.quote(checks)}", cwd="/")
                assert remaining.return_code == 0 and remaining.stdout.strip() == ""
        finally:
            await owner.aclose()

    assert (right[0], wrong[0]) == (1.0, 0.0)


class TestCheckRuntime:
    def test_the_runtime_pins_math_verify_and_all_it_installs_at_this_servers_versions(self) -> None:
        # The sandbox must run what this server's own tests run; a lock bump of one of these fails here, not at /verify.
        runtime = math_with_judge_app.LIBRARY_CHECK_RUNTIME
        pins = dict(pin.split("==") for pin in runtime.constraints or ())
        closure, todo = set(), ["math-verify", "antlr4-python3-runtime"]
        while todo:
            name = canonicalize_name(todo.pop())
            if name not in closure:
                closure.add(name)
                requirements = map(Requirement, importlib.metadata.requires(name) or ())
                todo += [r.name for r in requirements if r.marker is None or r.marker.evaluate({"extra": ""})]
        assert {canonicalize_name(name): version for name, version in pins.items()} == {
            name: importlib.metadata.version(name) for name in closure
        }
        (antlr4,) = [requirement for requirement in runtime.requirements if requirement.startswith("antlr4")]
        assert f"/antlr4-python3-runtime-{pins['antlr4-python3-runtime']}.tar.gz#" in antlr4

    def test_the_runtime_directory_ignores_other_packages_of_this_server(self, monkeypatch: MonkeyPatch) -> None:
        # Otherwise any unrelated bump moves the directory, and a runtime baked into the image stops matching.
        runtime = math_with_judge_app.LIBRARY_CHECK_RUNTIME
        directory = replace(runtime).directory
        monkeypatch.setattr(sandbox_python, "_agent_environment_pins", lambda: ("unrelated==9.9",))
        assert replace(runtime).directory == directory
