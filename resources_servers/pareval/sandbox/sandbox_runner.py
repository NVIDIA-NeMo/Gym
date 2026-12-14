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
#
# BUILDS and validation() follow drivers/build-configs.json, drivers/cpp/cpp_driver_wrapper.py and
# drivers/driver_wrapper.py from https://github.com/parallelcodefoundry/ParEval, revision
# 9e2a9afafa2c9686fdd3310defde0f9a8c3731c1, MIT license. See benchmarks/pareval/third-party-notices.md.

"""Entry point that runs inside the verification sandbox (``Dockerfile`` next to this file).

Usage: ``python3 sandbox_runner.py REQUEST_JSON RESULT_JSON``

Builds one submission, ``generated-code.hpp``, with ParEval's model driver and the problem's benchmark driver, then
runs it once per run configuration and stops at the first run that fails, as ParEval's ``--early-exit-runs`` does. A
run passes when it exits 0 and the last ``Validation:`` line of its standard output says ``PASS``, the rule of
ParEval's ``RunOutput``. The submission is compiled into the driver's executable and shares its standard output, so
this verdict is ParEval's reference-compatible one, not independent of the submission's output (see the benchmark
README). A build or run failure is a normal result. The runner exits nonzero only when grading itself
could not run, which the server treats as an infrastructure failure.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


DRIVERS_DIR = Path("/opt/pareval/drivers/cpp")
KOKKOS_DIR = Path("/opt/kokkos/openmp")
TIMEOUT_RETURNCODE = 124  # what coreutils timeout returns, so build and run logs read the same
LOG_TAIL_CHARS = 1500
MPIRUN = ("mpirun", "--oversubscribe", "--allow-run-as-root", "--bind-to", "none")
# Per model: compiler and flags, model macro, model driver, benchmark driver, link flags.
BUILDS = {
    "serial": (("g++", "-std=c++17", "-O3"), "-DUSE_SERIAL", "serial-driver.cc", "cpu.cc", ()),
    "omp": (("g++", "-std=c++17", "-O3", "-fopenmp"), "-DUSE_OMP", "omp-driver.cc", "cpu.cc", ()),
    "mpi": (("mpicxx", "-std=c++17", "-O3"), "-DUSE_MPI", "mpi-driver.cc", "cpu.cc", ()),
    "mpi+omp": (("mpicxx", "-std=c++17", "-O3", "-fopenmp"), "-DUSE_MPI_OMP", "mpi-omp-driver.cc", "cpu.cc", ()),
    "kokkos": (
        ("g++", "-std=c++20", "-O3", "-fopenmp", f"-I{KOKKOS_DIR}/include"),
        "-DUSE_KOKKOS",
        "kokkos-driver.cc",
        "kokkos.cc",
        (f"-L{KOKKOS_DIR}/lib", f"-Wl,-rpath,{KOKKOS_DIR}/lib", "-lkokkoscontainers", "-lkokkoscore", "-ldl"),
    ),
}


def build_command(model: str, problem_type: str, name: str, problem_size: str, source_dir: Path) -> list[str]:
    compiler, macro, model_driver, benchmark_driver, link = BUILDS[model]
    benchmark = DRIVERS_DIR / "benchmarks" / problem_type / name
    if not benchmark.is_dir():
        raise ValueError(f"no ParEval benchmark {problem_type}/{name} in {DRIVERS_DIR}")
    return [
        *compiler,
        f"-I{DRIVERS_DIR}",
        f"-I{DRIVERS_DIR}/models",
        f"-I{source_dir}",
        macro,
        f"-DDRIVER_PROBLEM_SIZE={problem_size}",
        str(DRIVERS_DIR / "models" / model_driver),
        str(benchmark / benchmark_driver),
        *link,
        "-o",
        "a.out",
    ]


def run_command(model: str, config: str) -> list[str]:
    """The launch line for one configuration: a thread count, a rank count, or ``RANKSxTHREADS`` for MPI+OpenMP."""
    if model == "serial":
        return ["./a.out", "1"]
    if model == "omp":
        return ["./a.out", config]
    if model == "mpi":
        return [*MPIRUN, "-np", config, "./a.out", "1"]
    if model == "mpi+omp":
        ranks, threads = config.split("x")
        return [*MPIRUN, "-np", ranks, "-x", f"OMP_NUM_THREADS={threads}", "./a.out", threads]
    return ["./a.out", f"--kokkos-num-threads={config}"]


def execute(argv: list[str], *, timeout_s: float, stdout_path: Path, stderr_path: Path) -> int:
    """Run ``argv`` in its own session with output to files. A timeout kills the whole session."""
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, start_new_session=True
        )
        try:
            return process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            return TIMEOUT_RETURNCODE


def tail(*paths: Path) -> str:
    """The end of the files' text, read from their ends so a submission's huge output costs no memory."""
    text = ""
    for path in paths:
        if path.exists():
            with path.open("rb") as file:
                file.seek(max(0, path.stat().st_size - 4 * LOG_TAIL_CHARS))
                text += file.read().decode("utf-8", errors="replace")
    return text[-LOG_TAIL_CHARS:]


def validation(stdout_path: Path) -> bool | None:
    """ParEval's rule: the last line starting with ``Validation:`` decides, and no such line is ``None``."""
    valid = None
    with stdout_path.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            if line.startswith("Validation:"):
                valid = line.split(":")[1].strip() == "PASS"
    return valid


def grade(request: dict, work_dir: Path) -> dict:
    model = request["parallelism_model"]
    source_dir = work_dir / "gen"
    source_dir.mkdir()
    (source_dir / "generated-code.hpp").write_text(request["source"], encoding="utf-8")
    build = build_command(model, request["problem_type"], request["name"], request["problem_size"], source_dir)
    build_returncode = execute(
        build,
        timeout_s=request["build_timeout_s"],
        stdout_path=work_dir / "build.stdout",
        stderr_path=work_dir / "build.stderr",
    )
    result = {
        "build_returncode": build_returncode,
        "build_log_tail": tail(work_dir / "build.stdout", work_dir / "build.stderr"),
        "runs": [],
        "run_log_tail": "",
    }
    if build_returncode != 0:
        return result
    for config in request["configs"]:
        stdout_path, stderr_path = work_dir / "run.stdout", work_dir / "run.stderr"
        started = time.monotonic()
        returncode = execute(
            run_command(model, config),
            timeout_s=request["run_timeout_s"],
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )
        valid = validation(stdout_path)
        result["runs"].append(
            {"config": config, "returncode": returncode, "valid": valid, "time_s": time.monotonic() - started}
        )
        if returncode != 0 or valid is not True:
            result["run_log_tail"] = tail(stdout_path, stderr_path)
            break
    return result


def main(request_path: Path, result_path: Path) -> None:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    # The submission runs in this directory and has no reason to read the request.
    request_path.unlink()
    os.environ.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1", OMPI_CXX="g++")
    os.chdir(result_path.parent)
    payload = grade(request, result_path.parent)
    # Publish atomically so the server never reads a partially written result.
    pending = result_path.with_name(result_path.name + ".pending")
    pending.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(pending, result_path)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
