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
import base64
import json
import os
import shutil
import sys
import zlib
from pathlib import Path
from time import sleep
from typing import Generator
from unittest.mock import AsyncMock, MagicMock

import app as code_gen_app
import pytest
from app import (
    CompCodingResourcesServer,
    CompCodingResourcesServerConfig,
    CompCodingVerifyRequest,
    CompCodingVerifyResponse,
)
from fastapi import Request
from fastapi.testclient import TestClient
from lcb_integration.testing_util import MockStdinWithBuffer
from omegaconf import OmegaConf
from pydantic import ValidationError
from task_data import AssertionTests, TaskData

from environment_servers.single_agent_turn_legacy.app import SingleAgentTurnLegacyEnvironmentServerConfig
from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME, AggregateMetricsRequest
from nemo_gym.config.global_config import scoped_global_config_dict
from nemo_gym.core import PROVIDER_UNAVAILABLE, VERIFIER_ERROR, NeMoGymResponse
from nemo_gym.sandbox import AsyncSandbox, DirectSandboxConnection, SandboxAccess, SandboxSpec
from nemo_gym.server_runtime import (
    CHECKPOINT_CLOSE_FOLLOWS_HEADER,
    NG_SANDBOX_ACCESS_KEY,
    BaseSeedSessionRequest,
    BorrowedSandbox,
    ResourcesSeedSessionRequest,
    verifier_observability,
)
from nemo_gym.trajectory import VerifierInvocation
from nemo_gym.verification import SandboxVerificationError


# Assertion runs measure the candidate's memory in /proc.
_MEASURES_MEMORY = pytest.mark.skipif(not Path("/proc/self/statm").exists(), reason="measures memory in /proc")


class TestApp:
    @pytest.fixture(scope="module")
    def code_gen_resources_server_client(self) -> Generator[TestClient, None, None]:
        server = CompCodingResourcesServer(
            config=CompCodingResourcesServerConfig(
                host="0.0.0.0",
                port=8080,
                entrypoint="",
                name="",
                num_processes=1,
                unit_test_timeout_secs=10,
                debug=False,
                sandbox_provider={"local": {}},
                sandbox_config={"image": "unused-local", "python": sys.executable},
            ),
            server_client=MagicMock(spec=ServerClient),
        )
        server._sandbox_target = ({"local": {}}, {})
        app = server.setup_webserver()
        with TestClient(app) as client:
            yield client

    async def test_verify_pass_via_response(self, code_gen_resources_server_client: TestClient) -> None:
        # Assistant returns a python code block that squares the input
        response = NeMoGymResponse(
            id="resp_ok",
            created_at=0.0,
            model="dummy",
            object="response",
            output=[
                {
                    "id": "msg_ok",
                    "content": [
                        {
                            "annotations": [],
                            "text": "```python\nn=int(input())\nprint(n*n)\n```",
                            "type": "output_text",
                        }
                    ],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        )

        verify_req = CompCodingVerifyRequest(
            responses_create_params={
                "input": [{"role": "user", "content": "Read n and print n^2."}],
                "temperature": 0,
                "parallel_tool_calls": False,
            },
            response=response,
            verifier_metadata={"unit_tests": {"inputs": ["2\n", "5\n"], "outputs": ["4", "25"]}},
        )

        response = code_gen_resources_server_client.post(
            url="/verify",
            json=verify_req.model_dump(),
        )
        res = CompCodingVerifyResponse.model_validate(response.json())
        assert res.reward == 1.0

    async def test_verify_fail_wrong_answer(self, code_gen_resources_server_client: TestClient) -> None:
        # Assistant prints n+1 instead of n*n
        response_bad = NeMoGymResponse(
            id="resp_bad",
            created_at=0.0,
            model="dummy",
            object="response",
            output=[
                {
                    "id": "msg_bad",
                    "content": [
                        {
                            "annotations": [],
                            "text": "```python\nn=int(input())\nprint(n+1)\n```",
                            "type": "output_text",
                        }
                    ],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        )

        verify_req_bad = CompCodingVerifyRequest(
            responses_create_params={"input": [{"role": "user", "content": "square n"}]},
            response=response_bad,
            verifier_metadata={"unit_tests": {"inputs": ["3\n"], "outputs": ["9"]}},
        )

        response = code_gen_resources_server_client.post(
            url="/verify",
            json=verify_req_bad.model_dump(),
        )
        res = CompCodingVerifyResponse.model_validate(response.json())
        assert res.reward == 0.0 and res.metadata["error_message"] == "Wrong answer at output_line_idx=0: 4 != 9"

    def test_verify_missing_response_validation_error(self) -> None:
        """Omitting `response` should fail request validation (schema requires it)."""
        with pytest.raises(ValidationError):
            CompCodingVerifyRequest(
                responses_create_params={"input": [{"role": "user", "content": "anything"}]},
                # response is intentionally omitted
                verifier_metadata={"unit_tests": {"inputs": ["1\n"], "outputs": ["1"]}},
            )

    async def test_verify_no_code_block(self, code_gen_resources_server_client: TestClient) -> None:
        """Test when response contains no code block - should extract raw text"""
        response = NeMoGymResponse(
            id="resp_no_block",
            created_at=0.0,
            model="dummy",
            object="response",
            output=[
                {
                    "id": "msg_no_block",
                    "content": [
                        {
                            "annotations": [],
                            "text": "n=int(input())\nprint(n*n)",  # No ```python``` wrapper
                            "type": "output_text",
                        }
                    ],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        )

        verify_req = CompCodingVerifyRequest(
            responses_create_params={
                "input": [{"role": "user", "content": "Read n and print n^2."}],
            },
            response=response,
            verifier_metadata={"unit_tests": {"inputs": ["2\n"], "outputs": ["4"]}},
        )

        response = code_gen_resources_server_client.post(
            url="/verify",
            json=verify_req.model_dump(),
        )
        res = CompCodingVerifyResponse.model_validate(response.json())
        # LCB code extraction only accepts fenced code blocks.
        assert res.reward == 0.0 and res.extracted_model_output and not res.extracted_model_code

    async def test_verify_syntax_error(self, code_gen_resources_server_client: TestClient) -> None:
        """Code has a syntax error -> should report ERROR and reward 0.0"""
        response = NeMoGymResponse(
            id="resp_syntax_error",
            created_at=0.0,
            model="dummy",
            object="response",
            output=[
                {
                    "id": "msg_bad_syntax",
                    "content": [
                        {
                            "annotations": [],
                            "text": "```python\nprint('hello'  # Missing closing parenthesis\n```",
                            "type": "output_text",
                        }
                    ],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        )

        verify_req = CompCodingVerifyRequest(
            responses_create_params={"input": [{"role": "user", "content": "Print hello"}]},
            response=response,
            verifier_metadata={"unit_tests": {"inputs": ["\n"], "outputs": ["hello"]}},
        )

        response = code_gen_resources_server_client.post(
            url="/verify",
            json=verify_req.model_dump(),
        )
        res = CompCodingVerifyResponse.model_validate(response.json())
        assert (
            res.reward == 0.0
            and res.metadata["error_message"] == "Error during testing: '(' was never closed (<string>, line 1)"
        )

    async def test_verify_runtime_error(self, code_gen_resources_server_client: TestClient) -> None:
        response = NeMoGymResponse(
            id="resp_runtime_error",
            created_at=0.0,
            model="dummy",
            object="response",
            output=[
                {
                    "id": "msg_runtime_error",
                    "content": [
                        {
                            "annotations": [],
                            "text": "```python\nn=int(input())\nprint(n/0)\n```",
                            "type": "output_text",
                        }
                    ],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        )

        verify_req = CompCodingVerifyRequest(
            responses_create_params={"input": [{"role": "user", "content": "Divide by zero"}]},
            response=response,
            verifier_metadata={"unit_tests": {"inputs": ["5\n"], "outputs": ["error"]}},
        )

        response = code_gen_resources_server_client.post(
            url="/verify",
            json=verify_req.model_dump(),
        )
        res = CompCodingVerifyResponse.model_validate(response.json())
        assert res.reward == 0.0 and res.metadata["error_message"] == "Runtime Error"

    @pytest.mark.parametrize(
        "code, unit_tests, reward, error_message",
        [
            # An int key and a str key of the same text are two entries, so this is not the expected dict.
            (
                "def f(x):\n    return {1: 0, '1': 2}",
                {"inputs": ["1"], "outputs": ['{"1": 2}'], "fn_name": "f"},
                0.0,
                "Wrong Answer",
            ),
            (
                "import numpy as np\ndef f(x):\n    return np.array([1])",
                {"inputs": ["1"], "outputs": ["[1]"], "fn_name": "f"},
                1.0,
                None,
            ),
            # Printed numbers that the decimal comparison cannot handle fail the test, as an error during testing.
            ("print('1e1000000')", {"inputs": ["\n"], "outputs": ["1\n"]}, 0.0, "Error during testing: "),
            ("print('sNaN')", {"inputs": ["\n"], "outputs": ["1\n"]}, 0.0, "Error during testing: "),
            # A masked value is missing, so it equals nothing, whatever number is stored under it.
            pytest.param(
                "import numpy as np\ndef f():\n    return np.ma.masked",
                {"type": "assertions", "tests": ["assert f() == 0"]},
                0.0,
                "Assertion Failed",
                marks=_MEASURES_MEMORY,
            ),
            (
                "import numpy as np\ndef f(x):\n    return np.ma.masked",
                {"inputs": ["1"], "outputs": ["0"], "fn_name": "f"},
                0.0,
                "Wrong Answer",
            ),
            # A value that cannot be displayed still gets a grade.
            pytest.param(
                "import numpy as np\ndef f():\n    return np.array([0x110000], dtype=np.uint32).view('U1')",
                {"type": "assertions", "tests": ["assert f() == ['a']"]},
                0.0,
                "Assertion Failed",
                marks=_MEASURES_MEMORY,
            ),
            (
                "import numpy as np\ndef f(x):\n    return np.array([0x110000], dtype=np.uint32).view('U1')",
                {"inputs": ["1"], "outputs": ['["a"]'], "fn_name": "f"},
                0.0,
                "Error during testing: ",
            ),
            pytest.param(
                "def f():\n    return 2",
                {"type": "assertions", "tests": ["import math as m", "assert not m.isclose(f(), 4.5)"]},
                1.0,
                None,
                marks=_MEASURES_MEMORY,
            ),
        ],
    )
    async def test_returned_and_printed_values_are_graded(
        self, code_gen_resources_server_client: TestClient, code, unit_tests, reward, error_message
    ) -> None:
        request = _verify_request(code)
        request.verifier_metadata["unit_tests"] = unit_tests
        response = code_gen_resources_server_client.post(url="/verify", json=request.model_dump())
        assert response.status_code == 200, response.text
        res = CompCodingVerifyResponse.model_validate(response.json())
        assert res.reward == reward
        # A wrong answer is the candidate's failure, so the sample still counts.
        assert res.mask_sample is False and res.failure_kind is None
        assert (res.metadata or {}).get("error_message", "").startswith(error_message or "")
        assert (error_message is None) == ("error_message" not in (res.metadata or {}))


def _make_server(**config_overrides):
    config_overrides = {
        "sandbox_provider": "sandbox",
        "sandbox_config": {"image": "code-gen-verifier:test"},
    } | config_overrides
    return CompCodingResourcesServer(
        config=CompCodingResourcesServerConfig(
            host="127.0.0.1",
            port=12345,
            entrypoint="app.py",
            name="code_gen",
            num_processes=1,
            unit_test_timeout_secs=10,
            debug=False,
            **config_overrides,
        ),
        server_client=MagicMock(spec=ServerClient),
    )


def _verify_request(code: str) -> CompCodingVerifyRequest:
    response = NeMoGymResponse(
        id="resp_sandbox",
        created_at=0.0,
        model="dummy",
        object="response",
        output=[
            {
                "id": "msg_sandbox",
                "content": [{"annotations": [], "text": f"```python\n{code}\n```", "type": "output_text"}],
                "role": "assistant",
                "status": "completed",
                "type": "message",
            }
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    return CompCodingVerifyRequest(
        responses_create_params={"input": [{"role": "user", "content": "square n"}]},
        response=response,
        verifier_metadata={"unit_tests": {"inputs": ["3\n", "5\n"], "outputs": ["9", "25"]}},
    )


class TestSandboxVerify:
    """verify() wiring for sandbox_provider; the sandbox path itself is covered in test_sandbox_execution.py."""

    def _sandbox_server(self) -> CompCodingResourcesServer:
        server = _make_server(sandbox_provider="sandbox", sandbox_config={"image": "code-gen-verifier:test"})
        # Skip global-config resolution; check_correctness_in_sandbox is replaced in these tests.
        server._sandbox_target = ({"local": {}}, {"nemo_gym_server": "code_gen"})
        return server

    def test_sandbox_provider_requires_image(self) -> None:
        with pytest.raises(ValidationError, match="sandbox_config.image is required"):
            _make_server(sandbox_provider="sandbox", sandbox_config={})

    async def test_sandbox_results_are_scored(self, monkeypatch) -> None:
        calls = []

        async def _passing(*args, **kwargs):
            calls.append(kwargs)
            return [True, True], {"execution time": 0.01}

        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", _passing)
        res = await self._sandbox_server().verify(_verify_request("n=int(input())\nprint(n*n)"))

        assert res.reward == 1.0 and not res.mask_sample
        assert res.result == [True, True]
        assert calls[0]["num_tests"] == 2
        assert calls[0]["metadata"] == {"nemo_gym_server": "code_gen"}

    @pytest.mark.parametrize(
        "resource_limits, timeout, memory_limit_mb, deadline_s",
        [
            (None, 10, None, None),
            ({}, 10, None, None),
            ({"time_limit_s": 1.5}, 1.5, None, 1.5 + (1.5 + 1) * 2 + 5),
            ({"memory_limit_mb": 256}, 10, 256, None),
            ({"time_limit_s": 1.5, "memory_limit_mb": 256}, 1.5, 256, 1.5 + (1.5 + 1) * 2 + 5),
        ],
    )
    async def test_task_limits_apply_independently(
        self, monkeypatch, resource_limits, timeout, memory_limit_mb, deadline_s
    ) -> None:
        calls = []

        async def _passing(*args, **kwargs):
            calls.append((args, kwargs))
            return [True, True], None

        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", _passing)
        request = _verify_request("n=int(input())\nprint(n*n)")
        request.verifier_metadata["difficulty"] = "hard"
        if resource_limits is not None:
            request.verifier_metadata["unit_tests"]["type"] = "unit-tests"
            request.verifier_metadata["resource_limits"] = resource_limits
        res = await self._sandbox_server().verify(request)

        ((args, kwargs),) = calls
        assert args[2] == timeout
        assert (kwargs["memory_limit_mb"], kwargs["deadline_s"]) == (memory_limit_mb, deadline_s)
        assert res.limits.model_dump() == {"time_limit_s": timeout, "memory_limit_mb": memory_limit_mb}
        assert res.difficulty == "hard"

    async def test_null_task_limits_keep_the_server_defaults(self, monkeypatch) -> None:
        async def _passing(*args, **kwargs):
            return [True, True], None

        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", _passing)
        request = _verify_request("n=int(input())\nprint(n*n)")
        request.verifier_metadata["resource_limits"] = None
        res = await self._sandbox_server().verify(request)

        assert res.limits.model_dump() == {"time_limit_s": 10, "memory_limit_mb": None}

    async def test_disabled_server_timer_keeps_the_outer_deadline(self, monkeypatch) -> None:
        async def _passing(sample, generation, timeout, debug, **kwargs):
            assert timeout == 0
            assert kwargs["deadline_s"] is None
            return [True, True], None

        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", _passing)
        server = self._sandbox_server()
        server.config.unit_test_timeout_secs = 0
        res = await server.verify(_verify_request("print(9)"))

        assert res.reward == 1
        assert res.limits.time_limit_s is None

    @pytest.mark.parametrize("format_tag", [None, "unit-tests", "unknown-format"])
    async def test_packed_unit_tests_respect_the_format_tag(self, monkeypatch, format_tag) -> None:
        async def _passing(sample, *args, **kwargs):
            assert json.loads(sample["input_output"])["inputs"] == ["3\n", "5\n"]
            return [True, True], None

        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", _passing)
        request = _verify_request("print(9)")
        original = json.dumps(request.verifier_metadata["unit_tests"]).encode()
        packed = {"packed": base64.b64encode(zlib.compress(original)).decode()}
        if format_tag is not None:
            packed["type"] = format_tag
        request.verifier_metadata["unit_tests"] = packed
        server = self._sandbox_server()

        if format_tag == "unknown-format":
            with pytest.raises(ValidationError):
                await server.verify(request)
        else:
            assert (await server.verify(request)).reward == 1

    @pytest.mark.parametrize(
        "resource_limits",
        [
            [],
            "",
            False,
            0,
            {"time_limit_secs": 0.5},
            {"time_limit_s": 0},
            {"time_limit_s": -1.0},
            {"time_limit_s": float("inf")},
            {"time_limit_s": float("nan")},
            {"memory_limit_mb": 0},
            {"memory_limit_mb": -256},
        ],
    )
    async def test_invalid_task_limits_are_rejected_before_grading(self, monkeypatch, resource_limits) -> None:
        calls = []

        async def _passing(*args, **kwargs):
            calls.append(kwargs)
            return [True, True], None

        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", _passing)
        request = _verify_request("n=int(input())\nprint(n*n)")
        request.verifier_metadata["resource_limits"] = resource_limits
        with pytest.raises(ValidationError):
            TaskData.model_validate(request.verifier_metadata)
        with pytest.raises(ValidationError):
            await self._sandbox_server().verify(request)
        assert calls == []

    @pytest.mark.parametrize(
        "resource_limits, time_limit_s, memory_limit_mb",
        [(None, 10, 4096), ({"time_limit_s": 1.5, "memory_limit_mb": 256}, 1.5, 256)],
    )
    async def test_assertion_tests_use_the_assertion_harness(
        self, monkeypatch, resource_limits, time_limit_s, memory_limit_mb
    ) -> None:
        calls = []

        async def _passing(generation, tests, **kwargs):
            calls.append((tests, kwargs))
            return [True], None

        monkeypatch.setattr(code_gen_app, "check_assertions_in_sandbox", _passing)
        request = _verify_request("def f(x):\n    return x")
        request.verifier_metadata["unit_tests"] = {"type": "assertions", "tests": ["assert f(1) == 1"]}
        if resource_limits is not None:
            request.verifier_metadata["resource_limits"] = resource_limits
        res = await self._sandbox_server().verify(request)

        ((tests, kwargs),) = calls
        # The harness gets the tests split, so the expected values stay on the server.
        assert tests == AssertionTests(type="assertions", tests=["assert f(1) == 1"]).checks
        assert tests[0].source == "f(1)"
        assert (kwargs["time_limit_s"], kwargs["memory_limit_mb"]) == (time_limit_s, memory_limit_mb)
        assert res.reward == 1.0
        assert res.limits.model_dump() == {"time_limit_s": time_limit_s, "memory_limit_mb": memory_limit_mb}

    @pytest.mark.parametrize(
        "unit_tests",
        [
            {"type": "assertions", "tests": ["assert f(1) == 1"], "unexpected": 1},
            {"type": "assertions", "tests": ["assert f(1) == 1"], "packed": ""},
            {"type": "assertions", "tests": ["assert f(1) == 1"], "inputs": ["1"], "outputs": ["1"]},
            {"type": "assertions", "tests": []},
            {"type": "assertions"},
        ],
    )
    async def test_invalid_assertion_tests_are_rejected_before_grading(self, monkeypatch, unit_tests) -> None:
        calls = []

        async def _passing(generation, tests, **kwargs):
            calls.append(tests)
            return [True], None

        monkeypatch.setattr(code_gen_app, "check_assertions_in_sandbox", _passing)
        request = _verify_request("def f(x):\n    return x")
        request.verifier_metadata["unit_tests"] = unit_tests
        with pytest.raises(ValidationError):
            await self._sandbox_server().verify(request)
        assert calls == []

    @pytest.mark.parametrize(
        "tests, reason",
        [
            (["assert False", "assert answer =="], "does not parse"),
            (["from math import fabs as abs", "assert abs(f() - 3) < 0.01"], "abs"),
            (["from math import sqrt as float", "assert f() == float(9)"], "float"),
            (["import math", "𝒊𝒇 = math.isclose"], "does not parse"),
            (["assert True", "import math as 𝒊𝒇"], "does not parse"),
            # The expected value is not a constant the server can keep.
            (["assert answer == 42", "assert answer == expected"], "a comparison needs"),
            (["assert answer == 42", "for i in range(3):\n    assert answer == 42"], "only asserts"),
        ],
    )
    async def test_an_unsupported_assertion_test_masks_the_sample(self, monkeypatch, tests, reason) -> None:
        calls = []

        async def _passing(generation, tests, **kwargs):
            calls.append(tests)
            return [True, True], None

        monkeypatch.setattr(code_gen_app, "check_assertions_in_sandbox", _passing)
        request = _verify_request("answer = 42")
        request.verifier_metadata["unit_tests"] = {"type": "assertions", "tests": tests}
        response = await self._sandbox_server().verify(request)
        assert response.mask_sample is True
        assert response.failure_kind == VERIFIER_ERROR
        assert response.reward == 0.0
        assert response.failure_reason.startswith("Invalid assertion test at index 1: ")
        assert reason in response.failure_reason
        # Rejected before any sandbox starts, never run the old way.
        assert calls == []

    @pytest.mark.parametrize("test_format", ["unit-tests", "assertions"])
    async def test_infrastructure_failure_masks_the_sample(self, monkeypatch, test_format) -> None:
        async def _failing(*args, **kwargs):
            raise SandboxVerificationError(VERIFIER_ERROR, "runner failed (exit=137)")

        harness = "check_assertions_in_sandbox" if test_format == "assertions" else "check_correctness_in_sandbox"
        monkeypatch.setattr(code_gen_app, harness, _failing)
        request = _verify_request("print(9)")
        if test_format == "assertions":
            request.verifier_metadata["unit_tests"] = {"type": "assertions", "tests": ["assert True"]}
        res = await self._sandbox_server().verify(request)

        assert res.mask_sample is True
        assert res.failure_kind == VERIFIER_ERROR
        assert res.failure_reason == "runner failed (exit=137)"
        assert res.reward == 0.0
        assert res.extracted_model_code == "print(9)"


_ACCESS = {
    "connection": {"kind": "direct", "provider_config_ref": "sandbox", "descriptor": {"sandbox_id": "attempt-1"}},
    "workdir": "/workspace",
}


class TestLentSandboxVerify:
    """The tests run in the sandbox the Environment Server lends /verify, never in one this server starts."""

    @staticmethod
    def _seed() -> dict:
        return {
            "resources_session_id": "resources-1",
            "episode_id": {"rollout_id": "rollout-1"},
            "task_id": {"taskset": "coding", "task_id": "square"},
            "task_data": {},
        }

    @pytest.fixture
    async def loan(self) -> tuple[CompCodingResourcesServer, Request]:
        server = _make_server()
        http = Request({"type": "http", "session": {}})
        await server.seed_session(ResourcesSeedSessionRequest.model_validate(self._seed()), request=http)
        return server, http

    @pytest.fixture
    def borrowed_client(self, monkeypatch) -> AsyncMock:
        client = AsyncMock(spec=BorrowedSandbox)
        monkeypatch.setattr(code_gen_app, "borrow", AsyncMock(return_value=client))
        return client

    def _lent_request(self, code: str = "n=int(input())\nprint(n*n)") -> CompCodingVerifyRequest:
        body = _verify_request(code).model_dump(mode="json") | {NG_SANDBOX_ACCESS_KEY: _ACCESS}
        return CompCodingVerifyRequest.model_validate(body)

    def test_shipped_pairing_allocates_only_the_grader(self) -> None:
        recipe = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/code_gen.yaml")
        environment = recipe.code_gen_environment_server.environment_servers.single_agent_turn_legacy
        config = SingleAgentTurnLegacyEnvironmentServerConfig(
            **environment, name="code_gen_environment_server", host="127.0.0.1", port=8000
        )
        assert config.sandbox_provider is None and config.sandbox_config is None
        assert config.verifier_sandbox.provider == recipe.code_gen.resources_servers.code_gen.sandbox_provider
        assert not config.resources_tool_transports

    @pytest.mark.skipif(
        shutil.which("docker") is None or not os.environ.get("CODE_GEN_SANDBOX_IMAGE"),
        reason="needs Docker and the code_gen verifier image",
    )
    async def test_docker_grades_a_solution_in_the_lent_sandbox(self, loan) -> None:
        image = os.environ["CODE_GEN_SANDBOX_IMAGE"]
        root = Path(__file__).resolve().parents[3]
        config = OmegaConf.load(root / "nemo_gym/sandbox/providers/docker/configs/docker.yaml")
        config.sandbox.docker.create.network = "none"
        async with AsyncSandbox({"docker": OmegaConf.to_container(config.sandbox.docker)}) as owner:
            await owner.start(SandboxSpec(image=image, workdir="/tmp"))
            access = SandboxAccess(
                connection=DirectSandboxConnection(
                    provider_config_ref="sandbox", descriptor=await owner.serialize(scope="operate")
                ),
                workdir="/tmp",
            )
            server, http = loan
            server.config.sandbox_config.image = image
            with scoped_global_config_dict(config):
                for solution, expected in [("n = int(input())\nprint(n*n)", 1), ("print(0)", 0)]:
                    request = _verify_request(solution)
                    request.ng_sandbox_access = access
                    grade = await server.verify(request, http)
                    assert grade.reward == expected and not grade.mask_sample
            assert (await owner.exec("true")).return_code == 0

    async def test_lent_assertion_grade_can_finish_while_a_direct_grade_is_running(
        self, monkeypatch, loan, borrowed_client
    ) -> None:
        server, http = loan
        started, finish = asyncio.Event(), asyncio.Event()

        async def direct_grader(*args, **kwargs):
            started.set()
            await finish.wait()
            return [True, True], None

        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", direct_grader)
        assertion_grader = AsyncMock(return_value=([True], None))
        monkeypatch.setattr(code_gen_app, "check_assertions_in_sandbox", assertion_grader)
        request = self._lent_request("def f(x): return x")
        request.verifier_metadata["unit_tests"] = {"type": "assertions", "tests": ["assert f(1) == 1"]}
        request.verifier_metadata["resource_limits"] = {"time_limit_s": 2, "memory_limit_mb": 256}

        with scoped_global_config_dict(OmegaConf.create({"sandbox": {"local": {}}})):
            direct = asyncio.create_task(server.verify(_verify_request("print(9)")))
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                grade = await asyncio.wait_for(server.verify(request, http), timeout=5)
            finally:
                finish.set()
                await direct

        assert grade.reward == 1 and not grade.mask_sample
        kwargs = assertion_grader.await_args.kwargs
        assert kwargs["sandbox"] is borrowed_client
        assert (kwargs["time_limit_s"], kwargs["memory_limit_mb"]) == (2, 256)
        borrowed_client.disconnect.assert_awaited_once()

    async def test_retry_reuses_the_grade_after_disconnect(self, monkeypatch, loan, borrowed_client) -> None:
        started, finish = asyncio.Event(), asyncio.Event()
        calls = 0

        async def grade(*args, **kwargs):
            nonlocal calls
            calls += 1
            started.set()
            await finish.wait()
            return [calls == 1], None

        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", grade)
        server, http = loan
        request = self._lent_request()
        first = asyncio.create_task(server.verify(request, http))
        await asyncio.wait_for(started.wait(), timeout=5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        retry = asyncio.create_task(server.verify(request, http))
        finish.set()
        assert (await retry).reward == 1
        borrowed_client.disconnect.assert_awaited_once()

        different = await server.verify(self._lent_request("print(0)"), http)
        assert different.reward == 0 and not different.mask_sample and calls == 2

    async def test_legacy_seed_without_a_loan_finishes_at_verify(self, monkeypatch) -> None:
        server = _make_server()
        session_id = "legacy-cookie"
        http = Request({"type": "http", "session": {SESSION_ID_KEY: session_id}})
        await server.seed_session(BaseSeedSessionRequest(), request=http)
        server._sandbox_target = ({"local": {}}, {})
        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", AsyncMock(return_value=([True], None)))
        assert (await server.verify(_verify_request("print(9)"), http)).reward == 1
        assert not server.has_session_state(session_id)

    def test_delayed_http_retry_reuses_grade_until_owner_closes_session(self, monkeypatch, borrowed_client) -> None:
        window = 0.01
        server = _make_server(session_close_retry_window_seconds=window)
        grader = AsyncMock(side_effect=[([True], None), ([False], None)])
        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", grader)
        seed = self._seed()
        body = self._lent_request().model_dump(mode="json")
        assert NG_SANDBOX_ACCESS_KEY not in body
        body[NG_SANDBOX_ACCESS_KEY] = _ACCESS
        with TestClient(server.setup_webserver()) as client:
            headers = {CHECKPOINT_CLOSE_FOLLOWS_HEADER: "1"}
            client.post("/seed_session", json=seed).raise_for_status()
            assert client.post("/verify", json=body, headers=headers).json()["reward"] == 1
            sleep(2 * window)
            retried = client.post("/verify", json=body, headers=headers).json()
            assert retried["reward"] == 1 and not retried["mask_sample"]
            assert NG_SANDBOX_ACCESS_KEY not in retried
            close = {key: seed[key] for key in ("episode_id", "resources_session_id")}
            client.post("/close_session", json=close).raise_for_status()
            assert client.post("/verify", json=body, headers=headers).json()["mask_sample"]
        grader.assert_awaited_once()

    async def test_runner_failure_releases_the_borrowed_client(self, monkeypatch, loan, borrowed_client) -> None:
        failure = SandboxVerificationError(VERIFIER_ERROR, "runner failed")
        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", AsyncMock(side_effect=failure))
        server, http = loan
        res = await server.verify(self._lent_request(), http)

        assert res.mask_sample and res.failure_kind == VERIFIER_ERROR
        borrowed_client.disconnect.assert_awaited_once()

    async def test_a_failed_release_keeps_the_grade(self, monkeypatch, loan, borrowed_client) -> None:
        borrowed_client.disconnect.side_effect = TimeoutError()
        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", AsyncMock(return_value=([True], None)))
        server, http = loan
        res = await server.verify(self._lent_request(), http)

        assert res.reward == 1 and not res.mask_sample
        borrowed_client.disconnect.assert_awaited_once()

    @pytest.mark.parametrize("error", [ImportError("no provider SDK"), ValueError("no provider block 'sandbox'")])
    async def test_a_deployment_error_fails_the_request(self, monkeypatch, error, loan) -> None:
        monkeypatch.setattr(code_gen_app, "borrow", AsyncMock(side_effect=error))
        server, http = loan
        with pytest.raises(type(error), match=str(error)):
            await server.verify(self._lent_request(), http)

    async def test_a_failed_borrow_masks_the_sample(self, monkeypatch, loan) -> None:
        monkeypatch.setattr(code_gen_app, "borrow", AsyncMock(side_effect=RuntimeError("cannot reconnect")))
        server, http = loan
        res = await server.verify(self._lent_request(), http)

        assert res.mask_sample and res.failure_kind == PROVIDER_UNAVAILABLE
        assert "cannot reconnect" in res.failure_reason


class TestProgrammaticGrading:
    """A scored verify is one programmatic grade of the saved answer; an infrastructure failure grades nothing."""

    @staticmethod
    async def _verify_under_invocation(server, request) -> tuple[CompCodingVerifyResponse, VerifierInvocation]:
        invocation = VerifierInvocation(invocation_id="verify-test")
        token = verifier_observability._active_verifier.set(invocation)
        try:
            response = await server.verify(request)
        finally:
            verifier_observability._active_verifier.reset(token)
        return response, invocation

    @staticmethod
    def _sandbox_server(result) -> CompCodingResourcesServer:
        server = _make_server(sandbox_provider="sandbox", sandbox_config={"image": "code-gen-verifier:test"})
        server._sandbox_target = ({"local": {}}, {"nemo_gym_server": "code_gen"})
        return server

    @pytest.mark.parametrize("result,reward", [([True, True], 1.0), ([True, -2], 0.0)], ids=["passed", "failed"])
    async def test_a_unit_test_run_records_one_programmatic_grading_operation(self, monkeypatch, result, reward):
        async def _run(*args, **kwargs):
            return result, {"execution time": 0.01}

        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", _run)
        response, invocation = await self._verify_under_invocation(
            self._sandbox_server(result), _verify_request("print(int(input()) ** 2)")
        )
        assert response.reward == reward and response.result == result
        [operation] = invocation.grading_operations
        assert operation.kind == "programmatic_calculation"
        assert operation.outcome == "completed" and operation.dependencies == []

    async def test_an_answer_without_code_records_one_programmatic_grading_operation(self) -> None:
        request = _verify_request("x")
        request.response.output[0].content[0].text = "no code here"
        response, invocation = await self._verify_under_invocation(_make_server(), request)
        assert response.reward == 0.0 and response.result is None
        [operation] = invocation.grading_operations
        assert operation.outcome == "completed"

    async def test_an_infrastructure_failure_records_no_grading_operation(self, monkeypatch) -> None:
        async def _failing(*args, **kwargs):
            raise SandboxVerificationError(VERIFIER_ERROR, "runner failed (exit=137)")

        monkeypatch.setattr(code_gen_app, "check_correctness_in_sandbox", _failing)
        response, invocation = await self._verify_under_invocation(
            self._sandbox_server(None), _verify_request("print(9)")
        )
        assert response.mask_sample is True
        assert invocation.grading_operations is None


class TestComputeMetrics:
    def test_produces_pass_at_k_and_subsets(self) -> None:
        server = _make_server()
        tasks = [
            [
                {"reward": 1.0, "extracted_model_code": "print(1)", "difficulty": "easy"},
                {"reward": 1.0, "extracted_model_code": "print(1)", "difficulty": "easy"},
            ],
            [
                {"reward": 0.0, "extracted_model_code": "print(2)", "difficulty": "hard"},
                {"reward": 1.0, "extracted_model_code": "print(2b)", "difficulty": "hard"},
            ],
            [
                {"reward": 1.0, "extracted_model_code": "print(3)", "difficulty": "easy"},
                {"reward": 0.0, "extracted_model_code": None, "difficulty": "easy"},
            ],
        ]
        m = server.compute_metrics(tasks)

        # Overall metrics
        assert "pass@1/accuracy" in m
        assert "pass@2/accuracy" in m
        assert "majority@2/accuracy" in m
        assert "pass@1[avg-of-2]/accuracy" in m
        assert "pass@1[avg-of-2]/accuracy/avg_sample_std_dev" in m

        # Per-difficulty subsets
        assert "easy/pass@1/accuracy" in m
        assert "hard/pass@1/accuracy" in m
        assert m["easy/pass@1/accuracy"] > m["hard/pass@1/accuracy"]

    def test_no_answer_tracked(self) -> None:
        server = _make_server()
        tasks = [
            [{"reward": 1.0, "extracted_model_code": "x"}, {"reward": 0.0, "extracted_model_code": None}],
        ]
        m = server.compute_metrics(tasks)
        assert "pass@1[avg-of-2]/no_answer" in m
        assert m["pass@1[avg-of-2]/no_answer"] == pytest.approx(50.0)


class TestGetKeyMetrics:
    @pytest.mark.asyncio
    async def test_selects_headline_metrics(self) -> None:
        server = _make_server()
        responses = []
        for task_idx in range(4):
            for rollout_idx in range(3):
                responses.append(
                    {
                        TASK_INDEX_KEY_NAME: task_idx,
                        ROLLOUT_INDEX_KEY_NAME: rollout_idx,
                        "reward": float((task_idx + rollout_idx) % 2),
                        "extracted_model_code": f"print({task_idx})" if rollout_idx < 2 else None,
                        "difficulty": ["easy", "easy", "hard", "hard"][task_idx],
                    }
                )

        result = await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=responses))
        km = result.key_metrics

        # Should have token stats, overall pass/majority, and per-subset
        assert "pass@3/accuracy" in km
        assert "majority@3/accuracy" in km
        assert "pass@1[avg-of-3]/accuracy" in km
        assert any(k.startswith("easy/") for k in km)
        assert any(k.startswith("hard/") for k in km)
        # Should NOT have stat suffixes or no_answer
        assert not any("std_dev" in k for k in km)
        assert not any("no_answer" in k for k in km)


class TestTestingUtil:
    def test_mock_stdin_supports_iteration(self) -> None:
        mock_stdin = MockStdinWithBuffer("first\nsecond\n")
        assert iter(mock_stdin) is mock_stdin
        assert next(mock_stdin) == "first\n"
        assert list(mock_stdin) == ["second\n"]
