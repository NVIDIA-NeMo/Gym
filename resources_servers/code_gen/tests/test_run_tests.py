# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
"""How ``run_tests`` runs each unit test in a process of its own, and what it reports when a test's process fails."""

import json
import os
import time

import pytest
from lcb_integration import correctness
from lcb_integration.correctness import run_tests
from lcb_integration.grading import UnitTestRun, grade_outcomes


def _grade(generation: str, inputs: list[str], outputs: list[str], **kwargs) -> tuple[dict, list, dict]:
    run = run_tests(generation, inputs, None, timeout=kwargs.pop("timeout", 5), **kwargs)
    parsed = UnitTestRun.model_validate(run)
    result, metadata = grade_outcomes({"inputs": inputs, "outputs": outputs}, parsed.outcomes, memory=parsed.memory)
    return run, result, metadata


def _wait_until_gone(pid: int, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_deadline_covers_initialization_for_every_input(monkeypatch) -> None:
    # Sixteen 1.8 s initializations and 1.8 s calls exceed the former 55 s combined deadline.
    now = 0.0

    def run_case(*args, deadline, **kwargs):
        nonlocal now
        now += 1.8 + 1.8
        if now > deadline:
            return {"status": "deadline"}
        return {"status": "ok", "output": "1"}

    monkeypatch.setattr(correctness.time, "monotonic", lambda: now)
    monkeypatch.setattr(correctness, "_run_test", run_case)
    run = run_tests("def f(x): return x", ["1"] * 16, "f", timeout=2)
    assert [o["status"] for o in run["outcomes"]] == ["ok"] * 16


def test_a_wrong_answer_runs_every_test() -> None:
    # The sandbox has no expected outputs, so it cannot stop at a wrong answer; the server grades the first one.
    run, result, metadata = _grade("input()\nprint('nope')", ["1\n", "2\n", "3\n"], ["1\n", "2\n", "3\n"])
    assert [outcome["status"] for outcome in run["outcomes"]] == ["ok", "ok", "ok"]
    assert result == [-2]
    assert metadata["inputs"] == "1\n"


def test_the_run_stops_after_the_first_failure() -> None:
    run, result, metadata = _grade("print(1 // (int(input()) - 2))", ["1\n", "2\n", "3\n"], ["-1\n", "0\n", "1\n"])
    assert [outcome["status"] for outcome in run["outcomes"]] == ["ok", "runtime_error"]
    assert result == [True, -4]
    assert metadata["error_message"] == "Runtime Error"
    assert "ZeroDivisionError" in metadata["error"]


def test_each_test_process_holds_only_its_own_input() -> None:
    # Looks through every object the process holds for another test's input. "qzxv-" is built at run time so the
    # candidate's own source does not contain it.
    generation = (
        "import gc\n"
        "own = input().strip()\n"
        "prefix = ''.join(['qz', 'xv-'])\n"
        "others = set()\n"
        "for o in gc.get_objects():\n"
        "    if not isinstance(o, (dict, list, tuple)):\n"
        "        continue\n"
        "    try:\n"
        "        values = list(dict.values(o) if isinstance(o, dict) else o)\n"
        "    except Exception:\n"
        "        continue\n"
        "    others.update(v for v in values if type(v) is str and prefix in v and own not in v)\n"
        "print(sorted(others))\n"
    )
    inputs = ["qzxv-1\n", "qzxv-2\n", "qzxv-3\n"]
    run = run_tests(generation, inputs, None, timeout=5)
    assert [(outcome["status"], outcome["output"]) for outcome in run["outcomes"]] == [("ok", "[]\n")] * 3


def test_processes_the_candidate_starts_end_with_its_test() -> None:
    # A forked child that would outlive its test, and with it the next test's process if it were left running.
    generation = (
        "import posix, time\n"
        "input()\n"
        "pid = posix.fork()\n"
        "if pid == 0:\n"
        "    time.sleep(60)\n"
        "    posix._exit(0)\n"
        "print(pid)\n"
    )
    run = run_tests(generation, ["1\n"], None, timeout=5)
    (outcome,) = run["outcomes"]
    assert outcome["status"] == "ok"
    assert _wait_until_gone(int(outcome["output"]), seconds=5)


def test_a_process_that_exits_without_a_report() -> None:
    run, result, metadata = _grade("import posix\nposix._exit(3)", ["1\n", "2\n"], ["1\n", "2\n"])
    assert run["outcomes"] == [{"status": "exited", "exit_code": 3}]
    assert result == [-1, -1]
    assert metadata == {
        "error_code": -1,
        "error_message": "Worker exited without a result",
        "stage": "worker",
        "exit_code": 3,
    }


def test_the_run_deadline_ends_a_running_test() -> None:
    run, result, metadata = _grade(
        "import time\ntime.sleep(30)", ["1\n", "2\n"], ["1\n", "2\n"], timeout=30, deadline_s=1
    )
    assert run["outcomes"] == [{"status": "deadline"}]
    assert result == [-3, -3]
    assert metadata == {"error_code": -3, "error_message": "Time Limit Exceeded", "stage": "grading"}


def test_a_later_test_process_that_cannot_start_ends_the_run(monkeypatch) -> None:
    # An earlier test of this candidate may have left the sandbox unable to start processes: the candidate's failure.
    _refuse_to_start(monkeypatch, 2)
    run, result, metadata = _grade("print(input())", ["1\n", "2\n", "3\n"], ["1\n", "2\n", "3\n"])
    assert run["outcomes"] == [
        {"status": "ok", "execution_time": run["outcomes"][0]["execution_time"], "output": "1\n"},
        {"status": "exited", "exit_code": None},
    ]
    assert result == [-1, -1, -1]
    assert metadata["stage"] == "worker"


def test_a_sandbox_that_cannot_start_the_first_test_raises(monkeypatch) -> None:
    # No candidate code has run yet, so the failure is the sandbox's and the sample is masked.
    _refuse_to_start(monkeypatch, 1)
    with pytest.raises(OSError, match="no processes"):
        run_tests("print(input())", ["1\n"], None, timeout=5)


def _refuse_to_start(monkeypatch, fail_at: int) -> None:
    make_process = correctness._FORKSERVER.Process
    started = []

    def process(*args, **kwargs):
        made = make_process(*args, **kwargs)
        started.append(made)
        if len(started) == fail_at:

            def refuse() -> None:
                raise OSError("no processes left")

            made.start = refuse
        return made

    monkeypatch.setattr(correctness._FORKSERVER, "Process", process)


@pytest.mark.parametrize(
    "printed_bytes",
    [
        pytest.param(5000, id="report-within-the-read-limit"),
        pytest.param(2 * 1024**2, id="report-over-the-read-limit"),
    ],
)
def test_output_over_the_test_limit_is_a_wrong_answer(monkeypatch, printed_bytes: int) -> None:
    monkeypatch.setattr(correctness, "MAX_TEST_OUTPUT_BYTES", 1000)
    run, result, metadata = _grade(f"input()\nprint('x' * {printed_bytes})", ["1\n", "2\n"], ["1\n", "2\n"])
    assert run["outcomes"] == [{"status": "output_limit"}]
    assert result == [-2]
    assert metadata["error_message"] == "Wrong answer: output over the size limit"


def test_output_over_the_run_limit_is_a_wrong_answer(monkeypatch) -> None:
    monkeypatch.setattr(correctness, "MAX_TEST_OUTPUT_BYTES", 2000)
    monkeypatch.setattr(correctness, "MAX_TOTAL_OUTPUT_BYTES", 3000)
    generation = "input()\nprint('x' * 1600)"
    run, result, _ = _grade(generation, ["1\n", "2\n"], ["x" * 1600 + "\n"] * 2)
    assert [outcome["status"] for outcome in run["outcomes"]] == ["ok", "output_limit"]
    assert result == [True, -2]


def test_a_report_the_candidate_forges_is_checked() -> None:
    # The candidate holds its test's end of the report pipe and can send first.
    generation = (
        "import gc\n"
        "from multiprocessing.connection import Connection\n"
        "pipe = next(o for o in gc.get_objects() if isinstance(o, Connection) and o.writable)\n"
        'pipe.send_bytes(b\'{"status": "ok", "execution_time": true}\\0\' + b\'1\')\n'
    )
    run, result, metadata = _grade(generation, ["1\n"], ["1\n"])
    assert run["outcomes"] == [{"status": "runtime_error", "error": "Malformed test report"}]
    assert result == [-4]
    assert metadata["error"] == "Malformed test report"


@pytest.mark.parametrize(
    "header",
    [
        pytest.param(b"not json", id="not-json"),
        pytest.param(b'{"status":"ok","execution_time":1e999}', id="infinite-time"),
        pytest.param(b'{"status":"ok","execution_time":NaN}', id="invalid-time"),
        pytest.param(b'{"status":"ok","memory":{"memory_policy":"\\ud800"}}', id="invalid-memory"),
        pytest.param(b'{"status":' + b"[" * 2000 + b"]" * 2000 + b"}", id="excessive-depth"),
        pytest.param(b"[]", id="not-an-object"),
        pytest.param(b'{"status": "passed"}', id="unknown-status"),
        pytest.param(b'{"status": "deadline"}', id="status-only-the-runner-reports"),
        pytest.param(b'{"status": "timeout", "stage": "grading"}', id="unknown-stage"),
        pytest.param(b'{"status": "ok", "execution_time": "0"}', id="wrong-type"),
        pytest.param(b'{"status": "ok", "execution_time": false}', id="bool-for-a-number"),
        pytest.param(b'{"status": "ok", "exit_code": 0}', id="unknown-field"),
        pytest.param(json.dumps({"status": "ok", "error": "e" * 1024**2}).encode(), id="header-too-long"),
    ],
)
def test_a_malformed_report_is_a_runtime_error(header: bytes) -> None:
    assert correctness._outcome(header + b"\0out", max_output_bytes=100) == {
        "status": "runtime_error",
        "error": "Malformed test report",
    }


def test_a_report_keeps_output_only_for_a_returned_value() -> None:
    ok = correctness._outcome(b'{"status": "ok", "execution_time": 0.5, "memory": null}\0out', max_output_bytes=100)
    assert ok == {"status": "ok", "execution_time": 0.5, "output": "out"}
    failed = correctness._outcome(b'{"status": "runtime_error", "error": "boom"}\0out', max_output_bytes=100)
    assert failed == {"status": "runtime_error", "error": "boom"}


def test_a_report_with_text_json_cannot_carry_is_made_valid() -> None:
    # A lone surrogate is valid in Python and in json.dumps output, but not in the result the server parses.
    outcome = correctness._outcome(b'{"status": "runtime_error", "error": "\\ud800"}\0', max_output_bytes=100)
    assert outcome == {"status": "runtime_error", "error": "?"}
    UnitTestRun.model_validate_json(json.dumps({"outcomes": [outcome]}, ensure_ascii=False))
