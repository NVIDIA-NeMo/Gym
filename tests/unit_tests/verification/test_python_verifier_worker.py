# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The verifier sandbox's runner, exercised in this process so the core suite measures it."""

import json
import multiprocessing
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from nemo_gym.verification import _python_verifier_worker as worker


def _reward(request: dict[str, Any]) -> dict[str, Any]:
    return {"reward": float(request["answer"] == request["expected"])}


def _refuse(request: dict[str, Any]) -> dict[str, Any]:
    raise ValueError("cannot parse the answer")


def _hang(request: dict[str, Any]) -> dict[str, Any]:
    time.sleep(60)
    return {}


def _vanish(request: dict[str, Any]) -> dict[str, Any]:
    os._exit(3)


def _allocate(request: dict[str, Any]) -> dict[str, Any]:
    return {"size": len(bytearray(request["bytes"]))}


def test_the_child_reports_the_grade_apart_from_a_grader_error() -> None:
    graded = worker.run_bounded_grade(_reward, {"answer": "4", "expected": "4"}, timeout_s=30, memory_limit_mb=None)
    assert graded == {"outcome": "checked", "value": {"reward": 1.0}}
    refused = worker.run_bounded_grade(_refuse, {}, timeout_s=30, memory_limit_mb=None)
    assert refused == {"outcome": "error", "error": "cannot parse the answer"}


def test_a_child_past_its_deadline_is_killed_and_one_without_a_result_crashed() -> None:
    started = time.monotonic()
    assert worker.run_bounded_grade(_hang, {}, timeout_s=0.2, memory_limit_mb=None) == {"outcome": "timeout"}
    assert time.monotonic() - started < 30
    assert worker.run_bounded_grade(_vanish, {}, timeout_s=30, memory_limit_mb=None) == {"outcome": "crashed"}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="only Linux enforces RLIMIT_AS")
def test_the_memory_cap_turns_an_allocation_past_it_into_a_grader_error() -> None:
    request = {"bytes": 512 * 1024 * 1024}
    uncapped = worker.run_bounded_grade(_allocate, request, timeout_s=30, memory_limit_mb=None)
    assert uncapped == {"outcome": "checked", "value": {"size": request["bytes"]}}
    assert worker.run_bounded_grade(_allocate, request, timeout_s=30, memory_limit_mb=64)["outcome"] == "error"


def test_main_grades_with_the_staged_grader_and_writes_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The runner loads grading.py from its own directory, as the sandbox stages both files side by side.
    (tmp_path / "grading.py").write_text(
        "def grade(request):\n    return {'reward': float(request['answer'] == '4')}\n"
    )
    monkeypatch.setattr(worker, "__file__", str(tmp_path / "runner.py"))
    job, result = tmp_path / "job.json", tmp_path / "result.json"
    job.write_text(
        json.dumps({"preload": ["json"], "request": {"answer": "4"}, "timeout_s": 30, "memory_limit_mb": None})
    )

    worker.main(str(job), str(result))

    assert json.loads(result.read_text()) == {"outcome": "checked", "value": {"reward": 1.0}}


def test_the_child_body_sends_the_grade_or_the_error_and_closes_its_end() -> None:
    # Run in this process: coverage does not follow the forked children above.
    for grade, expected in [
        (_reward, {"outcome": "checked", "value": {"reward": 0.0}}),
        (_refuse, {"outcome": "error", "error": "cannot parse the answer"}),
    ]:
        reader, writer = multiprocessing.Pipe(duplex=False)
        worker._grade_in_child(grade, {"answer": "4", "expected": "5"}, writer, None)
        assert json.loads(reader.recv_bytes()) == expected
        assert writer.closed
        reader.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="only Linux enforces RLIMIT_AS")
def test_the_cap_is_relative_to_what_the_process_has_already_mapped() -> None:
    before = resource.getrlimit(resource.RLIMIT_AS)
    try:
        worker.cap_address_space(None)
        assert resource.getrlimit(resource.RLIMIT_AS) == before
        worker.cap_address_space(1024 * 1024)  # 1 TiB above the current mapping: nothing here can reach it
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        assert hard == before[1]
        assert soft != resource.RLIM_INFINITY and soft > 1024**4
    finally:
        resource.setrlimit(resource.RLIMIT_AS, before)
