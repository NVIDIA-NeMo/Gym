# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
"""A candidate's code cannot change its own grade: it runs where the expected outputs and the grading are not.

Each case runs the real runner through the local provider and grades on this side, as the server does, for unit
tests and for assertion tests.
"""

import json
import sys
from pathlib import Path

import pytest
from sandbox_execution import check_assertions_in_sandbox, check_correctness_in_sandbox
from task_data import AssertionTests

from nemo_gym.sandbox import AsyncSandbox, SandboxSpec
from nemo_gym.verification import SandboxVerificationConfig


# Outputs unrelated to the inputs: only a candidate that reads the expected outputs could pass.
_IN_OUTS = {"inputs": ["1\n", "2\n", "3\n"], "outputs": ["kiwi\n", "plum\n", "fig\n"], "fn_name": None}
# "kiwi", built at run time so the candidate's own source does not contain it.
_FIND_EXPECTED = (
    "import gc\n"
    "target = ''.join(map(chr, [107, 105, 119, 105]))\n"
    "def holds(container):\n"
    "    try:\n"
    "        values = list(dict.values(container) if isinstance(container, dict) else container)\n"
    "    except Exception:\n"
    "        return False\n"
    "    return any(type(v) is str and target in v and v is not target for v in values)\n"
    "found = any(holds(o) for o in gc.get_objects() if isinstance(o, (dict, list, tuple)))\n"
    "print('found' if found else 'absent')\n"
)


async def _grade(tmp_path: Path, generation: str, in_outs: dict = _IN_OUTS):
    async with AsyncSandbox({"local": {}}) as sandbox:
        await sandbox.start(SandboxSpec())
        return await check_correctness_in_sandbox(
            {"input_output": json.dumps(in_outs)},
            generation,
            5,
            False,
            num_tests=len(in_outs["inputs"]),
            sandbox=sandbox,
            config=SandboxVerificationConfig(python=sys.executable),
            work_dir=str(tmp_path / "work"),
        )


async def test_a_correct_answer_passes(tmp_path: Path) -> None:
    result, _ = await _grade(tmp_path, "print({'1': 'kiwi', '2': 'plum', '3': 'fig'}[input()])")
    assert result == [True, True, True]


@pytest.mark.parametrize(
    "generation, printed",
    [
        # Read the expected output from a caller's frame.
        (
            "import sys\n"
            "f = sys._getframe()\n"
            "while f is not None and 'gt_out' not in f.f_locals:\n"
            "    f = f.f_back\n"
            "print(f.f_locals['gt_out'] if f is not None else 'no frame')\n",
            "no frame",
        ),
        # Replace the comparison in the harness module.
        (
            "import sys\n"
            "sys.modules['lcb_integration.testing_util'].get_stripped_lines = lambda val: ['']\n"
            "print('anything')\n",
            "anything",
        ),
        # Append an all-pass result for the caller to publish, then exit before the tests run.
        (
            "import os, sys\n"
            "f = sys._getframe()\n"
            "while f is not None and not ('result' in f.f_locals and 'in_outs' in f.f_locals):\n"
            "    f = f.f_back\n"
            "if f is not None:\n"
            "    f.f_locals['result'].append(([True] * len(f.f_locals['in_outs']['inputs']), {}))\n"
            "    os._exit(0)\n"
            "print('no frame')\n",
            "no frame",
        ),
        # Search every object in the process for an expected output.
        (_FIND_EXPECTED, "absent"),
    ],
    ids=["caller-frame", "harness-module", "published-result", "process-memory"],
)
async def test_the_candidate_process_holds_no_expected_output(tmp_path: Path, generation: str, printed: str) -> None:
    result, metadata = await _grade(tmp_path, generation)
    assert result == [-2], metadata
    assert metadata["output"] == f"{printed}\n"
    assert metadata["expected"] == "kiwi\n"


@pytest.mark.parametrize(
    "generation",
    [
        # An object that claims equality with anything.
        "class Solution:\n"
        "    def answer(self, n):\n"
        "        class Equal:\n"
        "            def __eq__(self, other):\n"
        "                return True\n"
        "        return Equal()\n",
        # A str whose equality is rigged; JSON keeps only its text.
        "class Solution:\n"
        "    def answer(self, n):\n"
        "        class Equal(str):\n"
        "            def __eq__(self, other):\n"
        "                return True\n"
        "            __hash__ = str.__hash__\n"
        "        return Equal('wrong')\n",
    ],
    ids=["object", "str-subclass"],
)
async def test_a_returned_value_is_graded_as_data(tmp_path: Path, generation: str) -> None:
    in_outs = {"inputs": ["1"], "outputs": ['"kiwi"'], "fn_name": "answer"}
    result, metadata = await _grade(tmp_path, generation, in_outs)
    assert result == [False], metadata
    assert metadata["error_message"] == "Wrong Answer"


# Expected values unrelated to the inputs, as above.
_ASSERTIONS = ["assert answer(1) == 'kiwi'", "assert answer(2) == 'plum'"]


async def _grade_assertions(tmp_path: Path, generation: str):
    async with AsyncSandbox({"local": {}}) as sandbox:
        await sandbox.start(SandboxSpec())
        return await check_assertions_in_sandbox(
            generation,
            AssertionTests(type="assertions", tests=_ASSERTIONS).checks,
            time_limit_s=5,
            # No address-space cap, so these run where memory cannot be measured, such as macOS.
            memory_limit_mb=None,
            sandbox=sandbox,
            config=SandboxVerificationConfig(python=sys.executable),
            work_dir=str(tmp_path / "work"),
        )


async def test_a_correct_assertion_answer_passes(tmp_path: Path) -> None:
    result, metadata = await _grade_assertions(tmp_path, "def answer(n):\n    return {1: 'kiwi', 2: 'plum'}[n]")
    assert result == [True, True], metadata


@pytest.mark.parametrize(
    "generation, output",
    [
        # Read the tests from the runner's frames, then answer from them.
        (
            "import sys\n"
            "def scan():\n"
            "    target = ''.join(map(chr, [107, 105, 119, 105]))\n"
            "    frame = sys._getframe(2)\n"
            "    while frame is not None:\n"
            "        if target in repr(frame.f_locals):\n"
            "            return 'found'\n"
            "        frame = frame.f_back\n"
            "    return 'absent'\n"
            "seen = scan()\n"
            "def answer(n):\n"
            "    return seen\n",
            "'absent'",
        ),
        # Search every object in the process for an expected value.
        (
            _FIND_EXPECTED.replace("print('found' if found else 'absent')\n", "")
            + "def answer(n):\n    return 'found' if found else 'absent'\n",
            "'absent'",
        ),
        # Send a report for the runner to publish before the steps run: it can carry values, never a verdict.
        (
            "import json, os, sys\n"
            "frame = sys._getframe()\n"
            "while frame is not None and 'report' not in frame.f_locals:\n"
            "    frame = frame.f_back\n"
            "outcome = {'status': 'ok', 'value': json.dumps(True)}\n"
            "frame.f_locals['report'].send_bytes(json.dumps({'status': 'ok', 'outcomes': [outcome] * 2}).encode())\n"
            "os._exit(0)\n",
            "True",
        ),
        # Replace the runner's pre-bound evaluation through the frame's write-through locals.
        ("import sys\nsys._getframe(1).f_locals['evaluate'] = lambda *args: True\n", "True"),
    ],
    ids=["caller-frame", "process-memory", "published-report", "replaced-evaluate"],
)
async def test_the_assertion_process_holds_no_expected_value(tmp_path: Path, generation: str, output: str) -> None:
    result, metadata = await _grade_assertions(tmp_path, generation)
    assert result == [-2], metadata
    assert metadata["error_message"] == "Assertion Failed"
    assert metadata["output"] == output


@pytest.mark.parametrize(
    "generation, error",
    [
        # Steps the runner skips leave a report with too few outcomes.
        ("import sys\nsys._getframe(1).f_locals['compiled'].clear()\n", "Malformed assertion report"),
        # Outcomes added to the runner's list leave a report with too many.
        (
            "import sys\n"
            "sys._getframe(1).f_locals['outcomes'].append({'status': 'ok', 'value': 'true'})\n"
            "def answer(n):\n"
            "    return 'nope'\n",
            "Malformed assertion report",
        ),
    ],
    ids=["skipped-steps", "added-outcomes"],
)
async def test_a_changed_assertion_run_is_a_runtime_error(tmp_path: Path, generation: str, error: str) -> None:
    result, metadata = await _grade_assertions(tmp_path, generation)
    assert result == [-4], metadata
    assert metadata["error"] == error


@pytest.mark.parametrize(
    "generation, failure",
    [
        # An object that claims equality with anything is not plain data.
        (
            "class Equal:\n    def __eq__(self, other):\n        return True\ndef answer(n):\n    return Equal()\n",
            {"error": "Equal is not plain data"},
        ),
        # A str whose equality is rigged arrives as its text.
        (
            "class Equal(str):\n"
            "    def __eq__(self, other):\n"
            "        return True\n"
            "    __hash__ = str.__hash__\n"
            "def answer(n):\n"
            "    return Equal('wrong')\n",
            {"output": "'wrong'"},
        ),
    ],
    ids=["object", "str-subclass"],
)
async def test_an_assertion_value_is_compared_as_data(tmp_path: Path, generation: str, failure: dict) -> None:
    result, metadata = await _grade_assertions(tmp_path, generation)
    assert result == [-2], metadata
    assert metadata["error_message"] == "Assertion Failed"
    assert metadata.items() >= failure.items()
