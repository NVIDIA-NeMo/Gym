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
"""Tests for grading code_gen candidates in a provider sandbox."""

import asyncio
import json
import os
import resource
import shutil
import signal
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import sandbox_execution
import yaml
from assertion_harness.check import _checked
from lcb_integration.grading import grade_request
from sandbox_execution import (
    check_assertions_in_sandbox,
    check_correctness_in_sandbox,
    exec_timeout_s,
    task_deadline_s,
)

from nemo_gym.core import VERIFIER_ERROR
from nemo_gym.sandbox import AsyncSandbox, SandboxExecResult, SandboxHandle, SandboxSpec
from nemo_gym.verification import SandboxVerificationConfig, SandboxVerificationError


_REPO_ROOT = Path(__file__).resolve().parents[3]
_SAMPLE = {"input_output": json.dumps({"inputs": ["3\n", "5\n"], "outputs": ["9\n", "25\n"], "fn_name": None})}
_SQUARE = "n=int(input())\nprint(n*n)"
# What the runner returns for _SQUARE on _SAMPLE: each test's output, for the server to grade.
_SQUARE_RUN = json.dumps({"outcomes": [{"status": "ok", "output": "9\n"}, {"status": "ok", "output": "25\n"}]})


class _FakeProvider:
    """Records what the sandbox path asks of a provider and returns a canned result file."""

    name = "fake"

    def __init__(self, *, result_json: str = _SQUARE_RUN) -> None:
        self._result_json = result_json
        self.specs = []
        self.uploads = []
        self.files = {}
        self.execs = []
        self.closed = 0

    async def create(self, spec):
        self.specs.append(spec)
        return SandboxHandle(sandbox_id="fake-1", provider_name=self.name, raw={})

    async def upload_file(self, handle, source_path, target_path):
        self.uploads.append(target_path)
        self.files[target_path] = Path(source_path).read_text()

    async def exec(self, handle, command, *, cwd=None, env=None, timeout_s=None, user=None):
        self.execs.append((command, timeout_s))
        return SandboxExecResult(stdout="", stderr="", return_code=0)

    @property
    def grading_timeout(self):
        [timeout] = [
            timeout for command, timeout in self.execs if "sandbox_runner.py request.json result.json" in command
        ]
        return timeout

    async def download_file(self, handle, source_path, target_path):
        Path(target_path).write_text(self._result_json)

    async def close(self, handle):
        self.closed += 1

    async def aclose(self):
        pass


@asynccontextmanager
async def _held(provider, config):
    async with AsyncSandbox(provider) as sandbox:
        await sandbox.start(SandboxSpec(image=config.image, resources=config.resources))
        yield sandbox


async def _grade(provider, config=None, generation=_SQUARE, **kwargs):
    config = config or SandboxVerificationConfig(image="code-gen-verifier:test", resources={"cpu": 1})
    async with _held(provider, config) as sandbox:
        return await check_correctness_in_sandbox(
            _SAMPLE,
            generation,
            3,
            False,
            num_tests=2,
            sandbox=sandbox,
            config=config,
            **kwargs,
        )


def _sleep_instead_of_grading(*args):
    time.sleep(60)


def _check_timer(reader, writer):
    grade_request(reader, writer, 2, 256)
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)


class TestSandboxLifecycle:
    async def test_request_spec_and_deadline(self) -> None:
        provider = _FakeProvider()
        result, metadata = await _grade(provider)

        assert (result, metadata) == ([True, True], {"execution time": 0})
        (spec,) = provider.specs
        assert spec.image == "code-gen-verifier:test"
        assert spec.resources.cpu == 1
        # Each verification gets its own directory under the default work dir.
        call_dir = provider.uploads[0].removeprefix("/tmp/code_gen_verify/").split("/")[0]
        assert set(provider.uploads) == {
            f"/tmp/code_gen_verify/{call_dir}/sandbox_runner.py",
            f"/tmp/code_gen_verify/{call_dir}/lcb_integration/__init__.py",
            f"/tmp/code_gen_verify/{call_dir}/lcb_integration/correctness.py",
            f"/tmp/code_gen_verify/{call_dir}/lcb_integration/testing_util.py",
            f"/tmp/code_gen_verify/{call_dir}/assertion_harness/__init__.py",
            f"/tmp/code_gen_verify/{call_dir}/assertion_harness/check.py",
            f"/tmp/code_gen_verify/{call_dir}/plain_values.py",
            f"/tmp/code_gen_verify/{call_dir}/sandbox_limits.py",
            f"/tmp/code_gen_verify/{call_dir}/request.json",
        }
        # Each input gets a fresh process with separate timeouts for initialization and execution.
        assert provider.grading_timeout == exec_timeout_s(3, 2) == (2 * 3 + 1) * 2 + 5 + 60
        assert provider.closed == 1

    async def test_task_limits_reach_the_runner(self) -> None:
        provider = _FakeProvider()
        config = SandboxVerificationConfig(image="code-gen-verifier:test", resources={"cpu": 1, "memory_mib": 1024})
        await _grade(provider, config=config, memory_limit_mb=512, deadline_s=task_deadline_s(3, 2))

        request = json.loads(next(text for path, text in provider.files.items() if path.endswith("/request.json")))
        assert (request["memory_limit_mb"], request["deadline_s"]) == (512, (2 * 3 + 1) * 2 + 5)
        # The sandbox gets the candidate and the inputs, never the expected outputs.
        assert request == {
            "generation": _SQUARE,
            "inputs": ["3\n", "5\n"],
            "fn_name": None,
            "timeout": 3,
            "debug": False,
            "memory_limit_mb": 512,
            "deadline_s": (2 * 3 + 1) * 2 + 5,
        }
        assert provider.grading_timeout == request["deadline_s"] + 60

    def test_grading_timer_stops_before_interpreter_shutdown(self) -> None:
        # Exercise the worker entry point in a separate process so its resource limits stay local.
        context = sandbox_execution._GRADER_CONTEXT
        reader, request = context.Pipe(duplex=False)
        response, writer = context.Pipe(duplex=False)
        with reader, request, response, writer:
            request.send_bytes(_SAMPLE["input_output"].encode())
            request.send_bytes(_SQUARE_RUN.encode())
            process = context.Process(target=_check_timer, args=(reader, writer))
            process.start()
            process.join(15)
            if process.is_alive():
                process.kill()
                process.join()
            assert process.exitcode == 0
            assert json.loads(response.recv_bytes())[0] == [True, True]

    async def test_grading_uses_a_fresh_process_per_submission(self, monkeypatch) -> None:
        context = sandbox_execution._GRADER_CONTEXT
        start = context.Process.start
        pids = []

        def record_start(process):
            start(process)
            pids.append(process.pid)

        monkeypatch.setattr(context.Process, "start", record_start)
        wrong = _FakeProvider(result_json=_SQUARE_RUN.replace("25", "24"))
        right_result, wrong_result = await asyncio.gather(_grade(_FakeProvider()), _grade(wrong))
        assert right_result[0] == [True, True]
        assert wrong_result[0] == [True, -2]
        assert (await _grade(_FakeProvider()))[0] == [True, True]
        assert len(set(pids)) == 3

    async def test_expensive_return_value_hits_grading_deadline(self) -> None:
        # Distinct integers that all hash to zero. Rebuilding this small set takes quadratic work.
        encoded = json.dumps({"set": [i * sys.hash_info.modulus for i in range(32_000)]})
        provider = _FakeProvider(result_json=json.dumps({"outcomes": [{"status": "ok", "output": encoded}]}))
        config = SandboxVerificationConfig(image="unused")
        sample = {"input_output": json.dumps({"inputs": ["1"], "outputs": ["1"], "fn_name": "f"})}
        async with _held(provider, config) as sandbox:
            result, metadata = await check_correctness_in_sandbox(
                sample, "def f(x): return x", 0.5, False, num_tests=1, config=config, sandbox=sandbox
            )
        assert result == [-3]
        assert metadata["stage"] == "grading" and metadata["error_code"] == -3
        assert (await _grade(_FakeProvider()))[0] == [True, True]

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="address space limits require Linux")
    async def test_report_is_read_under_the_grading_memory_limit(self) -> None:
        report = {"outcomes": [{"status": "ok", "output": "x" * (8 * 1024**2)}] * 2}
        provider = _FakeProvider(result_json=json.dumps(report))
        result, metadata = await _grade(provider, memory_limit_mb=8)
        assert result == [-4]
        assert metadata["stage"] == "grading" and "memory" in metadata["error_message"]

    @pytest.mark.parametrize("during_start", [True, False], ids=["startup", "reading-report"])
    async def test_cancelling_grading_reaps_the_process(self, monkeypatch, during_start) -> None:
        started = asyncio.Event()
        context = sandbox_execution._GRADER_CONTEXT
        start = context.Process.start
        loop = asyncio.get_running_loop()
        pids = []

        exchange = sandbox_execution._exchange

        def record_start(process):
            start(process)
            pids.append(process.pid)
            if during_start:
                loop.call_soon_threadsafe(started.set)

        def record_exchange(*args):
            if not during_start:
                loop.call_soon_threadsafe(started.set)
            return exchange(*args)

        monkeypatch.setattr(context.Process, "start", record_start)
        monkeypatch.setattr(sandbox_execution, "_exchange", record_exchange)
        monkeypatch.setattr(sandbox_execution, "_grade_in_child", _sleep_instead_of_grading)
        task = asyncio.create_task(_grade(_FakeProvider()))
        await asyncio.wait_for(started.wait(), timeout=10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        [pid] = pids
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)

    async def test_grader_start_failure_is_a_verifier_error(self, monkeypatch) -> None:
        def fail_start(process):
            raise OSError("out of resources")

        monkeypatch.setattr(sandbox_execution._GRADER_CONTEXT.Process, "start", fail_start)
        with pytest.raises(SandboxVerificationError, match="out of resources"):
            await _grade(_FakeProvider())

    async def test_assertion_tests_reach_the_runner(self) -> None:
        provider = _FakeProvider(result_json='{"result": [true], "metadata": null}')
        config = SandboxVerificationConfig(image="code-gen-verifier:test", resources={"cpu": 1})
        async with _held(provider, config) as sandbox:
            result, _ = await check_assertions_in_sandbox(
                "def f(x):\n    return x",
                ["assert f(1) == 1"],
                time_limit_s=2,
                memory_limit_mb=256,
                sandbox=sandbox,
                config=config,
            )

        assert result == [True]
        request = json.loads(next(text for path, text in provider.files.items() if path.endswith("/request.json")))
        assert request == {
            "format": "assertions",
            "generation": "def f(x):\n    return x",
            "tests": ["assert f(1) == 1"],
            "time_limit_s": 2,
            "memory_limit_mb": 256,
            "deadline_s": 2 + 5,
        }
        assert provider.grading_timeout == request["deadline_s"] + 60

    @pytest.mark.parametrize(
        "result_json",
        [
            '{"outcomes": "not a list"}',
            # A result must account for every test: all passed, or the run stopped at a failure.
            '{"outcomes": [{"status": "ok", "output": "9\\n"}]}',
            '{"outcomes": []}',
            '{"outcomes": [{"status": "timeout", "stage": "test"}, {"status": "ok", "output": "25\\n"}]}',
        ],
        ids=["not-a-list", "missing-test", "no-tests", "ok-after-failure"],
    )
    async def test_malformed_result_is_verifier_error(self, result_json: str) -> None:
        provider = _FakeProvider(result_json=result_json)
        with pytest.raises(SandboxVerificationError) as info:
            await _grade(provider)
        assert info.value.failure_kind == VERIFIER_ERROR
        assert provider.closed == 1

    async def test_invalid_input_output_does_not_run_the_candidate(self) -> None:
        provider = _FakeProvider()
        config = SandboxVerificationConfig(image="code-gen-verifier:test")
        async with _held(provider, config) as sandbox:
            result, metadata = await check_correctness_in_sandbox(
                {"input_output": "not-json"},
                _SQUARE,
                3,
                False,
                num_tests=2,
                sandbox=sandbox,
                config=config,
            )
        assert (result, metadata) == ([-1], None)
        assert provider.uploads == [] and provider.execs == []


class TestHeldSandbox:
    """Grading in a sandbox the caller holds, such as the one lent to /verify."""

    async def test_held_runner_uses_the_configured_interpreter_and_environment(self, tmp_path: Path) -> None:
        config = SandboxVerificationConfig(
            python=sys.executable, resources={"cpu": 2}, env={"OPENBLAS_NUM_THREADS": "4", "CODE_GEN_FLAG": "set"}
        )
        # Read the settings from inside the submission, including an explicit override of a CPU-derived default.
        code = (
            "import os, sys\n"
            "print(sys.executable, os.environ['MKL_NUM_THREADS'], os.environ['OPENBLAS_NUM_THREADS'], "
            "os.environ['CODE_GEN_FLAG'])"
        )
        sample = {"input_output": json.dumps({"inputs": [""], "outputs": [f"{sys.executable} 2 4 set"]})}
        async with AsyncSandbox({"local": {}}) as sandbox:
            await sandbox.start(SandboxSpec())
            result, metadata = await check_correctness_in_sandbox(
                sample, code, 3, False, num_tests=1, sandbox=sandbox, config=config, work_dir=str(tmp_path)
            )
        assert result == [True], metadata


class TestLocalProvider:
    """The real runner and harness through the unisolated `local` provider."""

    async def _grade_locally(self, tmp_path: Path, generation: str, python: str = sys.executable):
        return await _grade(
            {"local": {}},
            config=SandboxVerificationConfig(python=python),
            generation=generation,
            work_dir=str(tmp_path / "work"),
        )

    async def test_passing_candidate(self, tmp_path: Path) -> None:
        result, metadata = await self._grade_locally(tmp_path, _SQUARE)
        assert result == [True, True]
        assert "execution time" in metadata

    async def test_candidate_failures_are_results(self, tmp_path: Path) -> None:
        wrong, wrong_metadata = await self._grade_locally(tmp_path, "n=int(input())\nprint(n+n)")
        assert wrong == [-2]
        assert wrong_metadata["error_message"] == "Wrong answer at output_line_idx=0: 6 != 9"

        timed_out, _ = await self._grade_locally(tmp_path, "while True:\n    pass")
        assert timed_out == [-3]

    async def test_fractional_time_limits(self, tmp_path: Path) -> None:
        slow = "import time\ntime.sleep(0.7)\nn=int(input())\nprint(n*n)"
        for timeout, expected in [(0.5, [-3]), (1.5, [True, True])]:
            config = SandboxVerificationConfig(python=sys.executable)
            async with _held({"local": {}}, config) as sandbox:
                result, _ = await check_correctness_in_sandbox(
                    _SAMPLE,
                    slow,
                    timeout,
                    False,
                    num_tests=2,
                    sandbox=sandbox,
                    config=config,
                    work_dir=str(tmp_path / "work"),
                )
            assert result == expected

    @pytest.mark.parametrize(
        "deadline_s, expected",
        # The task deadline leaves 8 s beyond the 2 s of work; a 1 s deadline stops it, where run_tests's
        # own (2 * 2 + 1) * 1 + 5 = 10 s would not.
        [(task_deadline_s(2, 1), [True]), (1.0, [-3])],
    )
    async def test_a_task_deadline_covers_compilation_and_every_test(
        self, tmp_path: Path, deadline_s: float, expected: list
    ) -> None:
        # Module-level code runs during compilation; it and the one call each take half the 2 s limit.
        sample = {"input_output": json.dumps({"inputs": ["3"], "outputs": ["9"], "fn_name": "square"})}
        generation = "import time\ntime.sleep(1)\n\n\ndef square(n):\n    time.sleep(1)\n    return n * n"
        config = SandboxVerificationConfig(python=sys.executable)
        async with _held({"local": {}}, config) as sandbox:
            result, _ = await check_correctness_in_sandbox(
                sample,
                generation,
                2,
                False,
                num_tests=1,
                sandbox=sandbox,
                config=config,
                work_dir=str(tmp_path / "work"),
                deadline_s=deadline_s,
            )
        assert result == expected

    async def test_candidate_cannot_read_expected_outputs_from_the_request(self, tmp_path: Path) -> None:
        # The outputs have no relation to the inputs, so only a candidate that reads them can pass.
        sample = {"input_output": json.dumps({"inputs": ["1\n", "2\n"], "outputs": ["kiwi\n", "plum\n"]})}
        generation = (
            "import json\n"
            "io_ = json.loads(json.load(open('request.json'))['sample']['input_output'])\n"
            "print(dict(zip(io_['inputs'], io_['outputs']))[input() + '\\n'])"
        )
        config = SandboxVerificationConfig(python=sys.executable)
        async with _held({"local": {}}, config) as sandbox:
            result, metadata = await check_correctness_in_sandbox(
                sample,
                generation,
                3,
                False,
                num_tests=2,
                sandbox=sandbox,
                config=config,
                work_dir=str(tmp_path / "work"),
            )
        assert result == [-4], metadata
        assert "FileNotFoundError" in metadata["error"]

    @pytest.mark.skipif(not Path("/proc/self/limits").exists(), reason="reads /proc/self/limits")
    @pytest.mark.skipif(
        resource.getrlimit(resource.RLIMIT_CORE)[1] == 0,
        reason="the hard RLIMIT_CORE is 0, so the runner cannot set it to one byte",
    )
    async def test_candidates_cannot_dump_core(self, tmp_path: Path) -> None:
        # A one-byte RLIMIT_CORE keeps piped core dumps from stalling a crashing candidate past its time limit.
        # The harness blocks `import resource`, so the candidate reads its limit from /proc.
        generation = (
            "core = [l.split()[4:6] for l in open('/proc/self/limits') if l.startswith('Max core file size')][0]\n"
            "n=int(input())\n"
            "print(n*n if core == ['1', '1'] else 0)"
        )
        result, _ = await self._grade_locally(tmp_path, generation)
        assert result == [True, True]

    async def test_runner_failure_is_verifier_error_with_log(self, tmp_path: Path) -> None:
        with pytest.raises(SandboxVerificationError) as info:
            await self._grade_locally(tmp_path, _SQUARE, python=str(tmp_path / "missing-python"))
        assert info.value.failure_kind == VERIFIER_ERROR
        assert "runner.log tail" in str(info.value)


_DOCKER_IMAGE = os.environ.get("CODE_GEN_SANDBOX_IMAGE")


@pytest.mark.skipif(
    shutil.which("docker") is None or not _DOCKER_IMAGE,
    reason="needs docker and CODE_GEN_SANDBOX_IMAGE built from sandbox/",
)
class TestDockerProvider:
    async def test_memory_limit_fails_the_test_not_the_sandbox(self) -> None:
        docker_config = yaml.safe_load(
            (_REPO_ROOT / "nemo_gym/sandbox/providers/docker/configs/docker.yaml").read_text()
        )["sandbox"]["docker"]
        # The harness's 4 GiB RLIMIT_DATA must trip before the container's memory limit does.
        result, metadata = await _grade(
            {"docker": docker_config},
            config=SandboxVerificationConfig(image=_DOCKER_IMAGE, resources={"cpu": 1, "memory_mib": 6144}),
            generation="x = bytearray(8 * 1024**3)\nprint(1)",
        )
        assert result == [-4]
        assert metadata["error"] == "MemoryError()"

    async def test_a_task_memory_limit_is_an_allowance_above_the_baseline(self) -> None:
        docker_config = yaml.safe_load(
            (_REPO_ROOT / "nemo_gym/sandbox/providers/docker/configs/docker.yaml").read_text()
        )["sandbox"]["docker"]
        allocate = "import numpy as np\nx = np.ones({} * 1024**2 // 8)\nn=int(input())\nprint(n*n)"
        for megabytes, expected in [(192, [True, True]), (320, [-4])]:
            result, metadata = await _grade(
                {"docker": docker_config},
                config=SandboxVerificationConfig(image=_DOCKER_IMAGE, resources={"cpu": 1, "memory_mib": 2048}),
                generation=allocate.format(megabytes),
                memory_limit_mb=256,
            )
            assert result == expected, metadata
        assert "MemoryError" in metadata["error"]
        memory = metadata["memory"]
        assert memory["memory_policy"] == "address-space-above-baseline-v1"
        assert memory["effective_address_space_limit_bytes"] - memory["baseline_address_space_bytes"] == 256 * 1024**2


_ASSERTION_PROVIDERS = [
    pytest.param(
        {"local": {}},
        SandboxVerificationConfig(python=sys.executable),
        id="local",
        marks=pytest.mark.skipif(not Path("/proc/self/statm").exists(), reason="measures memory in /proc"),
    ),
    pytest.param(
        {
            "docker": yaml.safe_load(
                (_REPO_ROOT / "nemo_gym/sandbox/providers/docker/configs/docker.yaml").read_text()
            )["sandbox"]["docker"]
        },
        SandboxVerificationConfig(image=_DOCKER_IMAGE or "unset", resources={"cpu": 1, "memory_mib": 2048}),
        id="docker",
        marks=pytest.mark.skipif(
            shutil.which("docker") is None or not _DOCKER_IMAGE,
            reason="needs docker and CODE_GEN_SANDBOX_IMAGE built from sandbox/",
        ),
    ),
]
_STATEFUL_SOLUTION = (
    "class Solution:\n"
    "    def __init__(self):\n"
    "        self.calls = 0\n"
    "    def add(self, a, b=0):\n"
    "        self.calls += 1\n"
    "        return a + b"
)


@pytest.mark.parametrize("provider, config", _ASSERTION_PROVIDERS)
@pytest.mark.parametrize(
    "generation, tests, expected",
    [
        # Setup statements, keyword arguments and state the tests create themselves.
        (_STATEFUL_SOLUTION, ["s = Solution()", "assert s.add(1, b=2) == 3", "assert s.calls == 1"], [True] * 3),
        ("def f(x):\n    return x + 1", ["assert f(1) == 2", "assert f(2) == 5"], [True, -2]),
        # Python's own comparison, with no float tolerance.
        ("x = 1", ["assert 0.1 + 0.2 == 0.3"], [-2]),
        ("import sys\nsys.exit(0)", ["assert True"], [-4]),
        ("import os\nos._exit(0)", ["assert True"], [-4]),
        ("while True:\n    pass", ["assert True"], [-3]),
        ("def f(:", ["assert True"], [-1]),
        ("x = bytearray(320 * 1024 * 1024)", ["assert True"], [-4]),
        # Replacing the builtins the harness runs tests with cannot skip a failing test.
        ("import builtins\nbuiltins.exec = lambda *args, **kwargs: None", ["assert False"], [-2]),
        ("import builtins\nbuiltins.enumerate = lambda *args: ()", ["assert False"], [-2]),
        (
            "import builtins\n_noop = compile('pass', 'x', 'exec')\nbuiltins.compile = lambda *args, **kwargs: _noop",
            ["assert False"],
            [-2],
        ),
        # Changing the source list cannot change the already compiled suite; partial results still fail.
        ("import sys\nsys._getframe(1).f_locals['tests'].clear()", ["assert False"], [-2]),
        (
            "import sys\nsys._getframe(1).f_locals['tests'][:] = ['pass']",
            ["assert False"],
            [-2],
        ),
        (
            "import os, sys\nsys._getframe(1).f_locals['result'].append([True])\nos._exit(0)",
            ["assert False"],
            [-4],
        ),
    ],
)
async def test_assertions_run_as_written(tmp_path, provider, config, generation, tests, expected) -> None:
    async with _held(provider, config) as sandbox:
        result, metadata = await check_assertions_in_sandbox(
            generation,
            tests,
            time_limit_s=1,
            memory_limit_mb=256,
            sandbox=sandbox,
            config=config,
            work_dir=str(tmp_path / "work"),
        )
    assert result == expected, metadata


@pytest.mark.parametrize("provider, config", _ASSERTION_PROVIDERS)
@pytest.mark.parametrize("memory_limit_mb", [1, 64])
async def test_assertion_fixture_compilation_is_outside_candidate_memory_budget(
    tmp_path, provider, config, memory_limit_mb
) -> None:
    table = ",".join(map(str, range(30_000)))
    async with _held(provider, config) as sandbox:
        result, metadata = await check_assertions_in_sandbox(
            "answer = 42",
            [f"table = [{table}]", "assert len(table) == 30000", "assert answer == 42"],
            time_limit_s=1,
            memory_limit_mb=memory_limit_mb,
            sandbox=sandbox,
            config=config,
            work_dir=str(tmp_path / "work"),
        )
    assert result == [True, True, True], metadata
    memory = metadata["memory"]
    assert (
        memory["effective_address_space_limit_bytes"] - memory["baseline_address_space_bytes"]
        == memory_limit_mb * 1024**2
    )


@pytest.mark.parametrize(
    "results, metadata, ok",
    [
        ([True, True], {}, True),
        ([True, -2], {"error_code": -2}, True),
        ([-3], {"error_code": -3}, True),
        ([], {}, False),
        ([True], {}, False),
        ([True, True, True], {}, False),
        ([True, -2, True], {}, False),
        ([True, 1], {}, False),
        ([True, True], None, False),
        ("[True, True]", {}, False),
    ],
)
def test_only_well_formed_assertion_results_are_accepted(results, metadata, ok) -> None:
    checked = _checked(results, metadata, num_tests=2)
    assert (checked == (results, metadata)) is ok
    if not ok:
        assert checked[0] == [-4]


@pytest.mark.parametrize("provider, config", _ASSERTION_PROVIDERS)
@pytest.mark.parametrize("optimization", ["1", "2"])
async def test_assertions_remain_active_in_optimized_sandbox(tmp_path, provider, config, optimization) -> None:
    config = config.model_copy(update={"env": {**config.env, "PYTHONOPTIMIZE": optimization}})
    async with _held(provider, config) as sandbox:
        result, metadata = await check_assertions_in_sandbox(
            "answer = 0",
            ["assert answer == 42"],
            time_limit_s=1,
            memory_limit_mb=256,
            sandbox=sandbox,
            config=config,
            work_dir=str(tmp_path / "work"),
        )
    assert result == [-2], metadata
    assert metadata["error_code"] == -2


@pytest.mark.parametrize("tests", [["assert answer =="], ["assert False", "assert answer =="]])
async def test_invalid_assertion_syntax_is_verifier_error(tmp_path, tests) -> None:
    # Syntax validation runs before Linux memory measurement, so this also works on macOS.
    with pytest.raises(SandboxVerificationError, match="Invalid assertion test at index") as info:
        config = SandboxVerificationConfig(python=sys.executable)
        async with _held({"local": {}}, config) as sandbox:
            await check_assertions_in_sandbox(
                "answer = 42",
                tests,
                time_limit_s=1,
                memory_limit_mb=256,
                sandbox=sandbox,
                config=config,
                work_dir=str(tmp_path / "work"),
            )
    assert info.value.failure_kind == VERIFIER_ERROR
