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

import json
import os
import resource
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from assertion_harness.check import _checked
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


class _FakeProvider:
    """Records what the sandbox path asks of a provider and returns a canned result file."""

    name = "fake"

    def __init__(self, *, result_json: str = '{"result": [true, true], "metadata": null}') -> None:
        self._result_json = result_json
        self.specs = []
        self.uploads = []
        self.files = {}
        self.execs = []
        self.envs = []
        self.closed = 0

    async def create(self, spec):
        self.specs.append(spec)
        return SandboxHandle(sandbox_id="fake-1", provider_name=self.name, raw={})

    async def upload_file(self, handle, source_path, target_path):
        self.uploads.append(target_path)
        self.files[target_path] = Path(source_path).read_text()

    async def exec(self, handle, command, *, cwd=None, env=None, timeout_s=None, user=None):
        self.execs.append((command, timeout_s))
        self.envs.append(env)
        return SandboxExecResult(stdout="", stderr="", return_code=0)

    async def download_file(self, handle, source_path, target_path):
        Path(target_path).write_text(self._result_json)

    async def close(self, handle):
        self.closed += 1

    async def aclose(self):
        pass


async def _in_test_workspace(grade, *args, provider, config, metadata=None, **kwargs):
    # These unit tests own their fixture workspace. Production code receives the Environment Server's grant.
    spec = SandboxSpec(
        image=config.image,
        resources=config.resources,
        env=config.env,
        metadata=metadata or {},
        provider_options=config.provider_options,
        ttl_s=600,
    )
    async with AsyncSandbox(provider, spec) as sandbox:
        await sandbox.start()
        return await grade(*args, config=config, sandbox=sandbox, **kwargs)


async def _grade(provider, config=None, generation=_SQUARE, **kwargs):
    return await _in_test_workspace(
        check_correctness_in_sandbox,
        _SAMPLE,
        generation,
        3,
        False,
        num_tests=2,
        provider=provider,
        config=config or SandboxVerificationConfig(image="code-gen-verifier:test", resources={"cpu": 1}),
        metadata={"benchmark": "code-gen"},
        **kwargs,
    )


class TestSandboxLifecycle:
    async def test_request_spec_and_deadline(self) -> None:
        provider = _FakeProvider()
        result, metadata = await _grade(provider)

        assert (result, metadata) == ([True, True], None)
        (spec,) = provider.specs
        assert spec.image == "code-gen-verifier:test"
        assert spec.resources.cpu == 1
        assert any(env and env.get("OMP_NUM_THREADS") == "1" for env in provider.envs)
        assert spec.metadata == {"benchmark": "code-gen"}
        # Each verification gets its own directory under the default work dir.
        call_dir = provider.uploads[0].removeprefix("/tmp/code_gen_verify/").split("/")[0]
        assert set(provider.uploads) == {
            f"/tmp/code_gen_verify/{call_dir}/sandbox_runner.py",
            f"/tmp/code_gen_verify/{call_dir}/lcb_integration/__init__.py",
            f"/tmp/code_gen_verify/{call_dir}/lcb_integration/correctness.py",
            f"/tmp/code_gen_verify/{call_dir}/lcb_integration/testing_util.py",
            f"/tmp/code_gen_verify/{call_dir}/assertion_harness/__init__.py",
            f"/tmp/code_gen_verify/{call_dir}/assertion_harness/check.py",
            f"/tmp/code_gen_verify/{call_dir}/sandbox_limits.py",
            f"/tmp/code_gen_verify/{call_dir}/request.json",
        }
        # check_correctness allows (timeout + 1) * num_tests + 5 seconds; the runner gets that plus overhead.
        command, timeout_s = next((cmd, t) for cmd, t in provider.execs if "sandbox_runner.py" in cmd)
        assert "sandbox_runner.py request.json result.json" in command
        assert timeout_s == exec_timeout_s(3, 2) == (3 + 1) * 2 + 5 + 60
        assert provider.closed == 1

    async def test_task_limits_reach_the_runner(self) -> None:
        provider = _FakeProvider()
        config = SandboxVerificationConfig(image="code-gen-verifier:test", resources={"cpu": 1, "memory_mib": 1024})
        await _grade(provider, config=config, memory_limit_mb=512, deadline_s=task_deadline_s(3, 2))

        (spec,) = provider.specs
        request = json.loads(next(text for path, text in provider.files.items() if path.endswith("/request.json")))
        assert (request["memory_limit_mb"], request["deadline_s"]) == (512, 3 + (3 + 1) * 2 + 5)
        # The sandbox grows to hold the task's limit plus the runner and harness.
        _, timeout_s = next((cmd, t) for cmd, t in provider.execs if "sandbox_runner.py" in cmd)
        assert timeout_s == request["deadline_s"] + 60

    async def test_assertion_tests_reach_the_runner(self) -> None:
        provider = _FakeProvider(result_json='{"result": [true], "metadata": null}')
        config = SandboxVerificationConfig(image="code-gen-verifier:test", resources={"cpu": 1})
        result, _ = await _in_test_workspace(
            check_assertions_in_sandbox,
            "def f(x):\n    return x",
            ["assert f(1) == 1"],
            time_limit_s=2,
            memory_limit_mb=256,
            provider=provider,
            config=config,
            metadata={},
        )

        assert result == [True]
        (spec,) = provider.specs
        request = json.loads(next(text for path, text in provider.files.items() if path.endswith("/request.json")))
        assert request == {
            "format": "assertions",
            "generation": "def f(x):\n    return x",
            "tests": ["assert f(1) == 1"],
            "time_limit_s": 2,
            "memory_limit_mb": 256,
            "deadline_s": 2 + 5,
        }
        _, timeout_s = next((cmd, t) for cmd, t in provider.execs if "sandbox_runner.py" in cmd)
        assert timeout_s == request["deadline_s"] + 60

    async def test_malformed_result_is_verifier_error(self) -> None:
        provider = _FakeProvider(result_json='{"result": "not a list"}')
        with pytest.raises(SandboxVerificationError) as info:
            await _grade(provider)
        assert info.value.failure_kind == VERIFIER_ERROR
        assert provider.closed == 1


class TestHeldSandbox:
    """Grading in a sandbox the caller holds, such as the one lent to /verify."""

    async def _grade_in(self, provider, config: SandboxVerificationConfig | None = None, **kwargs):
        sandbox = AsyncSandbox(provider)
        await sandbox.start(SandboxSpec(image="code-gen-verifier:test"))
        result = await check_correctness_in_sandbox(
            _SAMPLE,
            _SQUARE,
            3,
            False,
            num_tests=2,
            sandbox=sandbox,
            config=config or SandboxVerificationConfig(resources={"cpu": 2}),
            **kwargs,
        )
        return sandbox, result

    async def test_runs_in_the_held_sandbox_and_leaves_it_running(self) -> None:
        provider = _FakeProvider()
        sandbox, (result, _) = await self._grade_in(provider)

        assert result == [True, True]
        # Only the sandbox the caller started; the grade starts none and stops none.
        assert len(provider.specs) == 1 and provider.closed == 0
        call_dir = provider.uploads[0].removeprefix("/tmp/code_gen_verify/").split("/")[0]
        assert f"/tmp/code_gen_verify/{call_dir}/request.json" in provider.uploads
        runner = next(i for i, (command, _) in enumerate(provider.execs) if "sandbox_runner.py" in command)
        assert provider.execs[runner][1] == exec_timeout_s(3, 2)
        # The thread caps a fresh sandbox of the same resources would get.
        assert provider.envs[runner]["OMP_NUM_THREADS"] == "2"
        await sandbox.stop()

    async def test_the_configured_env_and_python_reach_the_runner_in_a_held_sandbox(self) -> None:
        provider = _FakeProvider()
        config = SandboxVerificationConfig(
            resources={"cpu": 2}, env={"CODE_GEN_FLAG": "1", "OMP_NUM_THREADS": "4"}, python="/opt/venv/bin/python"
        )
        sandbox, (result, _) = await self._grade_in(provider, config)

        assert result == [True, True]
        runner = next(i for i, (command, _) in enumerate(provider.execs) if "sandbox_runner.py" in command)
        assert "/opt/venv/bin/python sandbox_runner.py" in provider.execs[runner][0]
        # config.env reaches the runner as it would a fresh sandbox's, and wins over the thread caps.
        assert provider.envs[runner]["CODE_GEN_FLAG"] == "1"
        assert provider.envs[runner]["OMP_NUM_THREADS"] == "4"
        assert provider.envs[runner]["OPENBLAS_NUM_THREADS"] == "2"
        await sandbox.stop()

    async def test_real_runner_in_a_held_local_sandbox(self, tmp_path: Path) -> None:
        sandbox = AsyncSandbox({"local": {}})
        await sandbox.start(SandboxSpec())
        try:
            result, metadata = await check_correctness_in_sandbox(
                _SAMPLE,
                _SQUARE,
                3,
                False,
                num_tests=2,
                sandbox=sandbox,
                config=SandboxVerificationConfig(python=sys.executable),
                work_dir=str(tmp_path / "work"),
            )
            assert result == [True, True] and "execution time" in metadata
            # The sandbox still runs commands after the grade: its owner stops it.
            still_running = await sandbox.exec("true", timeout_s=30)
            assert still_running.return_code == 0
        finally:
            await sandbox.stop()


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
            result, _ = await _in_test_workspace(
                check_correctness_in_sandbox,
                _SAMPLE,
                slow,
                timeout,
                False,
                num_tests=2,
                provider={"local": {}},
                config=SandboxVerificationConfig(python=sys.executable),
                metadata={},
                work_dir=str(tmp_path / "work"),
            )
            assert result == expected

    @pytest.mark.parametrize(
        "deadline_s, expected",
        # The task deadline leaves 8 s beyond the 2 s of work; a 1 s deadline stops it, where check_correctness's
        # own (2 + 1) * 1 + 5 = 8 s would not.
        [(task_deadline_s(2, 1), [True]), (1.0, [-3])],
    )
    async def test_a_task_deadline_covers_compilation_and_every_test(
        self, tmp_path: Path, deadline_s: float, expected: list
    ) -> None:
        # Module-level code runs during compilation; it and the one call each take half the 2 s limit.
        sample = {"input_output": json.dumps({"inputs": ["3"], "outputs": ["9"], "fn_name": "square"})}
        generation = "import time\ntime.sleep(1)\n\n\ndef square(n):\n    time.sleep(1)\n    return n * n"
        result, _ = await _in_test_workspace(
            check_correctness_in_sandbox,
            sample,
            generation,
            2,
            False,
            num_tests=1,
            provider={"local": {}},
            config=SandboxVerificationConfig(python=sys.executable),
            metadata={},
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
        result, metadata = await _in_test_workspace(
            check_correctness_in_sandbox,
            sample,
            generation,
            3,
            False,
            num_tests=2,
            provider={"local": {}},
            config=SandboxVerificationConfig(python=sys.executable),
            metadata={},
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
    result, metadata = await _in_test_workspace(
        check_assertions_in_sandbox,
        generation,
        tests,
        time_limit_s=1,
        memory_limit_mb=256,
        provider=provider,
        config=config,
        metadata={},
        work_dir=str(tmp_path / "work"),
    )
    assert result == expected, metadata


@pytest.mark.parametrize("provider, config", _ASSERTION_PROVIDERS)
@pytest.mark.parametrize("memory_limit_mb", [1, 64])
async def test_assertion_fixture_compilation_is_outside_candidate_memory_budget(
    tmp_path, provider, config, memory_limit_mb
) -> None:
    table = ",".join(map(str, range(30_000)))
    result, metadata = await _in_test_workspace(
        check_assertions_in_sandbox,
        "answer = 42",
        [f"table = [{table}]", "assert len(table) == 30000", "assert answer == 42"],
        time_limit_s=1,
        memory_limit_mb=memory_limit_mb,
        provider=provider,
        config=config,
        metadata={},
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
    result, metadata = await _in_test_workspace(
        check_assertions_in_sandbox,
        "answer = 0",
        ["assert answer == 42"],
        time_limit_s=1,
        memory_limit_mb=256,
        provider=provider,
        config=config,
        metadata={},
        work_dir=str(tmp_path / "work"),
    )
    assert result == [-2], metadata
    assert metadata["error_code"] == -2


@pytest.mark.parametrize("tests", [["assert answer =="], ["assert False", "assert answer =="]])
async def test_invalid_assertion_syntax_is_verifier_error(tmp_path, tests) -> None:
    # Syntax validation runs before Linux memory measurement, so this also works on macOS.
    with pytest.raises(SandboxVerificationError, match="Invalid assertion test at index") as info:
        await _in_test_workspace(
            check_assertions_in_sandbox,
            "answer = 42",
            tests,
            time_limit_s=1,
            memory_limit_mb=256,
            provider={"local": {}},
            config=SandboxVerificationConfig(python=sys.executable),
            metadata={},
            work_dir=str(tmp_path / "work"),
        )
    assert info.value.failure_kind == VERIFIER_ERROR
