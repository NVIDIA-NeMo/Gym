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

import sys
from typing import Generator
from unittest.mock import MagicMock

import pytest
from app import (
    BigCodeBenchResourcesServer,
    BigCodeBenchResourcesServerConfig,
    BigCodeBenchVerifyRequest,
    BigCodeBenchVerifyResponse,
)
from code_extraction import preprocess_code_completion
from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymResponse, RequestFailureLog


# Other tests in this module replace the method on the class for the whole module, so keep the real one.
_REAL_RUN_IN_VENV = BigCodeBenchResourcesServer._run_in_venv


# ---------------------------------------------------------------------------
# code_extraction (Skills' preprocess_code parity)
# ---------------------------------------------------------------------------


class TestPreprocessCodeCompletion:
    """Skills' preprocess_code edge cases — must match byte-for-byte."""

    def test_python_fence_basic(self):
        text = "Some preamble.\n```python\ndef f():\n    return 42\n```"
        assert preprocess_code_completion(text) == "def f():\n    return 42"

    def test_picks_last_python_fence(self):
        text = (
            "First attempt:\n```python\ndef f():\n    return 1\n```\n"
            "Final answer:\n```python\ndef f():\n    return 42\n```"
        )
        out = preprocess_code_completion(text)
        assert "return 42" in out
        assert "return 1" not in out

    def test_generic_fence_with_no_python_fence_returns_empty(self):
        # Quirk of Skills' preprocess_code (ported byte-for-byte): when no
        # ```python fence is present, the fallback uses str.rfind on the
        # generic ``` token. For a generic-only block, rfind returns the
        # position of the *closing* fence, the slice points past end-of-string,
        # and the function returns "". Bigcodebench's prompt explicitly asks
        # for ```python so the generic-only path is never hit in practice;
        # we encode the actual behaviour to keep parity with Skills.
        text = "```\nprint('hi')\n```"
        assert preprocess_code_completion(text) == ""

    def test_strips_think_block(self):
        text = "<think>reasoning here</think>\n```python\nx = 1\n```"
        assert preprocess_code_completion(text) == "x = 1"

    def test_unclosed_think_keeps_raw_text(self):
        # Skills' preprocess_code only enters the </think> strip branch when
        # the closing tag IS present in the completion. With a missing closing
        # tag, the raw text falls through to the fence-extraction step
        # untouched. (The else branch in Skills' code is unreachable — guarded
        # by the outer ``if "</think>" in completion``.)
        assert preprocess_code_completion("<think>never closed reasoning") == "<think>never closed reasoning"

    def test_unclosed_fence_strict_mode_returns_empty(self):
        text = "```python\ndef f(): return 1\n# no closer here"
        assert preprocess_code_completion(text) == ""

    def test_no_fence_returns_raw_after_strip(self):
        # No fence → no extraction; whole completion returned (stripped).
        assert preprocess_code_completion("  print('hi')  ") == "print('hi')"

    def test_empty_input(self):
        assert preprocess_code_completion("") == ""
        assert preprocess_code_completion(None) == ""

    def test_carriage_returns_stripped(self):
        text = "```python\r\nx = 1\r\n```"
        assert preprocess_code_completion(text) == "x = 1"


# ---------------------------------------------------------------------------
# BigCodeBenchResourcesServer
# ---------------------------------------------------------------------------


def _make_response(text: str) -> NeMoGymResponse:
    return NeMoGymResponse(
        id="resp",
        created_at=0.0,
        model="dummy",
        object="response",
        output=[
            {
                "id": "msg",
                "content": [{"annotations": [], "text": text, "type": "output_text"}],
                "role": "assistant",
                "status": "completed",
                "type": "message",
            }
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )


_META = {
    "task_id": "BigCodeBench/0",
    "code_prompt": "def task_func(x):\n",
    "test": (
        "import unittest\n"
        "class TestCases(unittest.TestCase):\n"
        "    def test_one(self):\n"
        "        self.assertEqual(task_func(2), 4)\n"
    ),
    "entry_point": "task_func",
}


@pytest.fixture(scope="module")
def server(monkeypatch_module) -> BigCodeBenchResourcesServer:
    # Skip the ~10-min Python 3.10 venv build during unit tests.
    monkeypatch_module.setattr(
        "app.ensure_bcb_venv",
        lambda venv_path, python_version="3.10": venv_path / "bin" / "python",
    )
    return BigCodeBenchResourcesServer(
        config=BigCodeBenchResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            num_processes=1,
            venv_path="/tmp/never_built_venv",
        ),
        server_client=MagicMock(spec=ServerClient),
    )


@pytest.fixture(scope="module")
def monkeypatch_module() -> Generator:
    from _pytest.monkeypatch import MonkeyPatch

    mp = MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="module")
def client(server: BigCodeBenchResourcesServer) -> Generator[TestClient, None, None]:
    app = server.setup_webserver()
    with TestClient(app) as c:
        yield c


def test_verify_pass(client: TestClient, monkeypatch_module) -> None:
    async def fake_run(self, code, test_code, entry_point):
        return {"status": "pass", "details": {}}

    monkeypatch_module.setattr(BigCodeBenchResourcesServer, "_run_in_venv", fake_run)

    req = BigCodeBenchVerifyRequest(
        responses_create_params={"input": [{"role": "user", "content": "double x"}]},
        response=_make_response("```python\ndef task_func(x):\n    return x*2\n```"),
        verifier_metadata=_META,
    )
    resp = client.post("/verify", json=req.model_dump())
    res = BigCodeBenchVerifyResponse.model_validate(resp.json())
    assert res.reward == 1.0
    assert res.status == "pass"
    assert "task_func" in res.extracted_model_code
    assert res.task_id == "BigCodeBench/0"


def test_verify_fail(client: TestClient, monkeypatch_module) -> None:
    async def fake_run(self, code, test_code, entry_point):
        return {"status": "fail", "details": {"test_one": "AssertionError: 5 != 4"}}

    monkeypatch_module.setattr(BigCodeBenchResourcesServer, "_run_in_venv", fake_run)

    req = BigCodeBenchVerifyRequest(
        responses_create_params={"input": [{"role": "user", "content": "double x"}]},
        response=_make_response("```python\ndef task_func(x):\n    return x+3\n```"),
        verifier_metadata=_META,
    )
    resp = client.post("/verify", json=req.model_dump())
    res = BigCodeBenchVerifyResponse.model_validate(resp.json())
    assert res.reward == 0.0
    assert res.status == "fail"


def test_empty_output_short_circuits(client: TestClient, monkeypatch_module) -> None:
    # No subprocess invocation should happen when output is empty.
    async def fake_run(self, code, test_code, entry_point):
        raise AssertionError("subprocess should not be invoked for empty output")

    monkeypatch_module.setattr(BigCodeBenchResourcesServer, "_run_in_venv", fake_run)

    req = BigCodeBenchVerifyRequest(
        responses_create_params={"input": [{"role": "user", "content": "x"}]},
        response=_make_response(""),
        verifier_metadata=_META,
    )
    resp = client.post("/verify", json=req.model_dump())
    res = BigCodeBenchVerifyResponse.model_validate(resp.json())
    assert res.reward == 0.0
    assert res.status == "empty_output"


def test_unclosed_fence_returns_no_code_block(client: TestClient, monkeypatch_module) -> None:
    async def fake_run(self, code, test_code, entry_point):
        raise AssertionError("subprocess should not be invoked when extraction returns ''")

    monkeypatch_module.setattr(BigCodeBenchResourcesServer, "_run_in_venv", fake_run)

    req = BigCodeBenchVerifyRequest(
        responses_create_params={"input": [{"role": "user", "content": "x"}]},
        response=_make_response("```python\ndef task_func(x):\n    return x*2"),
        verifier_metadata=_META,
    )
    resp = client.post("/verify", json=req.model_dump())
    res = BigCodeBenchVerifyResponse.model_validate(resp.json())
    assert res.reward == 0.0
    assert res.status == "no_code_block"


def test_score_fn() -> None:
    assert BigCodeBenchResourcesServer._score_fn({"reward": 1.0}) == {"accuracy": 1.0}
    assert BigCodeBenchResourcesServer._score_fn({"reward": 0.0}) == {"accuracy": 0.0}


def test_compute_metrics_pass_at_k(server: BigCodeBenchResourcesServer) -> None:
    tasks = [
        [
            {"reward": 1.0, "extracted_model_code": "code_a"},
            {"reward": 0.0, "extracted_model_code": "code_b"},
        ],
        [
            {"reward": 0.0, "extracted_model_code": "code_c"},
            {"reward": 0.0, "extracted_model_code": "code_d"},
        ],
    ]
    metrics = server.compute_metrics(tasks)
    # Expect pass@1[avg-of-k] and pass@k entries for accuracy.
    assert any(k.startswith("pass@1[avg-of-") for k in metrics)
    assert any(k.startswith("pass@2") for k in metrics)


def test_get_key_metrics_picks_pass_at_1_avg() -> None:
    agent_metrics = {
        "mean/input_tokens": 100,
        "mean/output_tokens": 200,
        "pass@1[avg-of-4]/accuracy": 0.5,
        "pass@4/accuracy": 0.75,
        "majority@4/accuracy": 0.6,
    }
    server_cls = BigCodeBenchResourcesServer
    # ``get_key_metrics`` is an instance method, but it doesn't read self —
    # call with a stub instance.
    stub = MagicMock(spec=server_cls)
    key = server_cls.get_key_metrics(stub, agent_metrics)
    assert "mean/input_tokens" in key
    assert "mean/output_tokens" in key
    assert any("pass@1[avg-of-4]" in k for k in key)


class TestRunnerFailuresAreRecorded:
    """A runner that fails says nothing about the solution. The result is scored as before and the failure is recorded."""

    async def _run(self, server: BigCodeBenchResourcesServer, tmp_path, monkeypatch, script: str, **config):
        runner = tmp_path / "runner.py"
        runner.write_text(script)
        monkeypatch.setattr(server, "_bcb_python", sys.executable)
        monkeypatch.setattr(server, "_runner_path", runner)
        for name, value in config.items():
            monkeypatch.setattr(server.config, name, value)
        with RequestFailureLog.capture() as log:
            result = await _REAL_RUN_IN_VENV(server, "code", "test", "entry")
        return result, [e for e in log.report.events.values() if e.operation == "scored_despite_failure"]

    async def test_a_runner_that_prints_no_json_is_recorded(self, server, tmp_path, monkeypatch) -> None:
        result, recorded = await self._run(
            server, tmp_path, monkeypatch, "import sys\nprint('boom')\nsys.stderr.write('broken venv')\n"
        )

        assert result["status"] == "error"  # unchanged
        (event,) = recorded
        assert (event.boundary.value, event.failure_kind, event.stage) == (
            "resources_server",
            "verifier_error",
            "verification",
        )
        assert "broken venv" in event.failure_reason

    async def test_a_runner_that_outlasts_its_time_limit_is_recorded(self, server, tmp_path, monkeypatch) -> None:
        result, recorded = await self._run(
            server, tmp_path, monkeypatch, "import time\ntime.sleep(30)\n", subprocess_timeout=0.5
        )

        assert result == {"status": "timeout", "details": {"reason": "outer_subprocess_timeout"}}  # unchanged
        (event,) = recorded
        assert event.failure_kind == "verifier_error" and "0.5 s" in event.failure_reason

    async def test_a_runner_that_reports_its_own_error_is_recorded(self, server, tmp_path, monkeypatch) -> None:
        script = (
            "import json\n"
            "print(json.dumps({'status': 'error', 'details': {'traceback': 'ImportError: bigcodebench'}}))\n"
        )
        result, recorded = await self._run(server, tmp_path, monkeypatch, script)

        assert result == {"status": "error", "details": {"traceback": "ImportError: bigcodebench"}}  # unchanged
        (event,) = recorded
        assert event.failure_kind == "verifier_error" and "ImportError: bigcodebench" in event.failure_reason

    async def test_a_runner_that_grades_the_solution_is_not_recorded(self, server, tmp_path, monkeypatch) -> None:
        # The runner's own timeout is the solution running too long; null is its documented no-status result.
        for status in ("pass", "fail", "timeout", None):
            result, recorded = await self._run(
                server, tmp_path, monkeypatch, f"import json\nprint(json.dumps({{'status': {status!r}}}))\n"
            )

            assert result["status"] == status
            assert recorded == []
