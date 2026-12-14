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

"""Tests for the runner that grades inside the sandbox.

No compiler, MPI or submission runs here: builds and runs go through a scripted ``execute``, and ``execute`` itself
is only exercised with the test interpreter running fixed one-line programs.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from resources_servers.pareval.app import PareValRunnerResult


RUNNER_PATH = Path(__file__).resolve().parents[1] / "sandbox" / "sandbox_runner.py"


@pytest.fixture
def runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    spec = importlib.util.spec_from_file_location("pareval_sandbox_runner", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    drivers = tmp_path / "drivers" / "cpp"
    (drivers / "benchmarks" / "reduce" / "25_reduce_xor").mkdir(parents=True)
    monkeypatch.setattr(module, "DRIVERS_DIR", drivers)
    return module


class ScriptedExecute:
    """Stands in for ``execute``: records each argv and writes the scripted stdout for it."""

    def __init__(self, results: list[tuple[int, str]]) -> None:
        self.results = list(results)
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], *, timeout_s: float, stdout_path: Path, stderr_path: Path) -> int:
        self.calls.append(argv)
        returncode, stdout = self.results.pop(0)
        stdout_path.write_text(stdout, encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        return returncode


def request(model: str = "omp", configs: list[str] | None = None) -> dict:
    return {
        "parallelism_model": model,
        "problem_type": "reduce",
        "name": "25_reduce_xor",
        "problem_size": "(1<<18)",
        "source": "bool NO_INLINE reduceLogicalXOR(std::vector<bool> const& x) {\nreturn false;\n}",
        "configs": configs or ["1", "4", "8"],
        "build_timeout_s": 300,
        "run_timeout_s": 300,
    }


@pytest.mark.parametrize(
    ("model", "compiler", "std", "macro", "drivers"),
    [
        ("serial", "g++", "-std=c++17", "-DUSE_SERIAL", ("serial-driver.cc", "cpu.cc")),
        ("omp", "g++", "-std=c++17", "-DUSE_OMP", ("omp-driver.cc", "cpu.cc")),
        ("mpi", "mpicxx", "-std=c++17", "-DUSE_MPI", ("mpi-driver.cc", "cpu.cc")),
        ("mpi+omp", "mpicxx", "-std=c++17", "-DUSE_MPI_OMP", ("mpi-omp-driver.cc", "cpu.cc")),
        ("kokkos", "g++", "-std=c++20", "-DUSE_KOKKOS", ("kokkos-driver.cc", "kokkos.cc")),
    ],
)
def test_build_command_per_model(runner, tmp_path: Path, model, compiler, std, macro, drivers) -> None:
    argv = runner.build_command(model, "reduce", "25_reduce_xor", "(1<<18)", tmp_path / "gen")

    assert argv[:2] == [compiler, std]
    assert macro in argv
    assert "-DDRIVER_PROBLEM_SIZE=(1<<18)" in argv
    assert f"-I{tmp_path / 'gen'}" in argv
    assert argv[-2:] == ["-o", "a.out"]
    model_driver, benchmark_driver = drivers
    assert str(runner.DRIVERS_DIR / "models" / model_driver) in argv
    assert str(runner.DRIVERS_DIR / "benchmarks" / "reduce" / "25_reduce_xor" / benchmark_driver) in argv
    assert ("-fopenmp" in argv) == (model in ("omp", "mpi+omp", "kokkos"))
    assert ("-lkokkoscore" in argv) == (model == "kokkos")


def test_build_command_refuses_an_unknown_benchmark(runner, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no ParEval benchmark"):
        runner.build_command("omp", "reduce", "99_missing", "(1<<18)", tmp_path)


@pytest.mark.parametrize(
    ("model", "config", "argv"),
    [
        ("serial", "1", ["./a.out", "1"]),
        ("omp", "4", ["./a.out", "4"]),
        (
            "mpi",
            "2",
            ["mpirun", "--oversubscribe", "--allow-run-as-root", "--bind-to", "none", "-np", "2", "./a.out", "1"],
        ),
        (
            "mpi+omp",
            "2x4",
            [
                "mpirun",
                "--oversubscribe",
                "--allow-run-as-root",
                "--bind-to",
                "none",
                "-np",
                "2",
                "-x",
                "OMP_NUM_THREADS=4",
                "./a.out",
                "4",
            ],
        ),
        ("kokkos", "8", ["./a.out", "--kokkos-num-threads=8"]),
    ],
)
def test_run_command_per_model(runner, model: str, config: str, argv: list[str]) -> None:
    assert runner.run_command(model, config) == argv


@pytest.mark.parametrize(
    ("stdout", "valid"),
    [
        ("Validation: PASS\nTime: 0.1\n", True),
        ("Validation: FAIL\n", False),
        ("Time: 0.1\n", None),
        ("Validation: PASS\nValidation: FAIL\n", False),
        ("Validation: FAIL\nValidation: PASS\n", True),
        ("log Validation: PASS\n", None),
    ],
)
def test_validation_follows_pareval_last_line_rule(runner, tmp_path: Path, stdout: str, valid: bool | None) -> None:
    path = tmp_path / "run.stdout"
    path.write_text(stdout, encoding="utf-8")
    assert runner.validation(path) is valid


def test_grade_runs_every_configuration(runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    execute = ScriptedExecute([(0, "")] + [(0, "Validation: PASS\n")] * 3)
    monkeypatch.setattr(runner, "execute", execute)
    result = runner.grade(request(), tmp_path)

    assert (tmp_path / "gen" / "generated-code.hpp").read_text(encoding="utf-8") == request()["source"]
    assert [call[-1] for call in execute.calls[1:]] == ["1", "4", "8"]
    assert result["build_returncode"] == 0
    assert [(run["config"], run["returncode"], run["valid"]) for run in result["runs"]] == [
        ("1", 0, True),
        ("4", 0, True),
        ("8", 0, True),
    ]
    PareValRunnerResult.model_validate(result)


def test_grade_stops_at_the_first_failing_run(runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    execute = ScriptedExecute([(0, ""), (0, "Validation: PASS\n"), (0, "Validation: FAIL\n")])
    monkeypatch.setattr(runner, "execute", execute)
    result = runner.grade(request(), tmp_path)

    assert len(execute.calls) == 3
    assert [run["valid"] for run in result["runs"]] == [True, False]
    assert "Validation: FAIL" in result["run_log_tail"]


def test_grade_skips_runs_when_the_build_fails(runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    execute = ScriptedExecute([(1, "generated-code.hpp:3: error")])
    monkeypatch.setattr(runner, "execute", execute)
    result = runner.grade(request(), tmp_path)

    assert len(execute.calls) == 1
    assert result["build_returncode"] == 1
    assert result["runs"] == []
    assert "error" in result["build_log_tail"]


def test_main_removes_the_request_and_writes_the_result(
    runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "execute", ScriptedExecute([(0, ""), (0, "Validation: PASS\n")]))
    monkeypatch.chdir(tmp_path)
    for name in ("OMPI_ALLOW_RUN_AS_ROOT", "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM", "OMPI_CXX"):
        monkeypatch.setenv(name, "")  # main sets these; monkeypatch restores them afterwards
    request_path, result_path = tmp_path / "request.json", tmp_path / "result.json"
    request_path.write_text(json.dumps(request("serial", ["1"])), encoding="utf-8")
    runner.main(request_path, result_path)

    assert not request_path.exists()
    assert PareValRunnerResult.model_validate_json(result_path.read_text(encoding="utf-8")).runs[0].valid is True


def test_tail_keeps_the_end_of_long_output(runner, tmp_path: Path) -> None:
    path = tmp_path / "run.stdout"
    path.write_text("x" * 1_000_000 + "segmentation fault\n", encoding="utf-8")
    text = runner.tail(path, tmp_path / "missing")
    assert len(text) == runner.LOG_TAIL_CHARS
    assert text.endswith("segmentation fault\n")


def test_execute_returns_the_exit_code(runner, tmp_path: Path) -> None:
    stdout, stderr = tmp_path / "out", tmp_path / "err"
    argv = [sys.executable, "-c", "import sys; print('Validation: PASS'); sys.exit(3)"]
    assert runner.execute(argv, timeout_s=30, stdout_path=stdout, stderr_path=stderr) == 3
    assert stdout.read_text(encoding="utf-8") == "Validation: PASS\n"


def test_execute_kills_a_command_at_its_timeout(runner, tmp_path: Path) -> None:
    argv = [sys.executable, "-c", "import time; time.sleep(60)"]
    returncode = runner.execute(argv, timeout_s=0.5, stdout_path=tmp_path / "out", stderr_path=tmp_path / "err")
    assert returncode == runner.TIMEOUT_RETURNCODE
