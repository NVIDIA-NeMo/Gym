# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
"""Unit tests run the candidate without the expected outputs and grade the result on the server."""

import json
import sys
from pathlib import Path

import pytest
from sandbox_execution import check_correctness_in_sandbox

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
