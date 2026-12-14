# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Grading rules of lcb_integration.testing_util.

The grade_* functions are called directly: run_test() applies
reliability_guard(), which disables os functions for the whole process.
"""

import json
import signal

import numpy as np
import pytest

from resources_servers.code_gen.app import all_tests_passed
from resources_servers.code_gen.lcb_integration.testing_util import (
    grade_call_based,
    grade_stdio,
    timeout_handler_factory,
    values_match,
)


@pytest.fixture(autouse=True)
def _alarm_handler():
    old = signal.signal(signal.SIGALRM, timeout_handler_factory(False))
    yield
    signal.signal(signal.SIGALRM, old)


def stdio(code: str, inp: str, out: str) -> list:
    return grade_stdio(code, [inp], [out], timeout=5)[0]


@pytest.mark.parametrize(
    "code",
    [
        "import sys\nfor line in sys.stdin:\n    print(int(line) * 2)",
        "import sys\ninput = sys.stdin.buffer.readline\nprint(int(input()) * 2)\nprint(int(input()) * 2)",
        "for x in open(0).read().split():\n    print(int(x) * 2)",
        "data = open(0, 'rb').read().split()\nprint('\\n'.join(str(int(x) * 2) for x in data))",
        "import os\nfor x in os.read(0, 10**6).split():\n    print(int(x) * 2)",
        "from sys import stdin\nprint(int(stdin.readline()) * 2)\nprint(int(stdin.readline()) * 2)",
        "import sys\nlines = sys.stdin.readlines()\nprint(int(lines[0]) * 2)\nprint(int(lines[1]) * 2)",
        "a = int(input())\nb = int(input())\nprint(a * 2)\nprint(b * 2)",
    ],
)
def test_stdin_idioms(code):
    assert stdio(code, "1\n2\n", "2\n4") == [True]


def test_stdin_readline_returns_empty_at_eof():
    code = "import sys\nn = 0\nwhile sys.stdin.readline():\n    n += 1\nprint(n)"
    assert stdio(code, "a\nb\n", "2") == [True]


def test_stdin_program_mentioning_class_solution():
    code = "class Solution:\n    def one(self):\n        return 1\nprint(int(input()) + Solution().one())"
    assert stdio(code, "1\n", "2") == [True]


@pytest.mark.parametrize(
    ("printed", "expected", "ok"),
    [
        ("0.400000000", "0.400000000000000022", True),
        ("3.1415927", "3.14159265", True),
        ("0.41", "0.4", False),
        ("50000000000000001", "50000000000000000", False),
        ("1 2.0000001", "1 2", True),
        ("YES", "Yes", False),
    ],
)
def test_stdout_float_tolerance(printed, expected, ok):
    res = stdio(f"print({printed!r})", "", expected)
    assert (res == [True]) is ok


def call(code: str, args: list, expected) -> list:
    inp = "\n".join(json.dumps(a) for a in args)
    return grade_call_based(code, [inp], [json.dumps(expected)], "f", timeout=5)[0]


def test_call_based_float_list_and_numpy():
    assert call("def f(x):\n    return [x / 3, 2.0]", [1], [0.3333333, 2]) == [True]
    assert call("import numpy as np\ndef f(x):\n    return np.array([x, x])", [1], [1, 1]) == [True]
    assert call("import numpy as np\ndef f(x):\n    return np.array([x, 0])", [1], [1, 1]) == [False]


def test_call_based_bool_and_int_are_not_interchangeable():
    # The np.allclose fallback used to turn True into 1.0.
    assert call("def f(x):\n    return 1", [1], True) == [False]
    assert call("def f(x):\n    return True", [1], 1) == [False]
    assert call("def f(x):\n    return False", [1], True) == [False]


def test_call_based_numeric_fallback_only_for_reals():
    # Integers and digit strings no longer pass through np.allclose.
    assert call("def f(x):\n    return 1000005", [1], 1000000) == [False]
    assert call("def f(x):\n    return '5'", [1], 5) == [False]
    assert call("def f(x):\n    return 0.30000000001", [1], 0.3) == [True]


def test_call_based_always_equal_object_rejected():
    code = (
        "class Eq:\n    def __eq__(self, o):\n        return True\n"
        "class S(str):\n    def __eq__(self, o):\n        return True\n"
        "def f(x):\n    return Eq() if x else S('no')"
    )
    assert call(code, [1], "yes") == [False]
    assert call(code, [0], "yes") == [False]
    assert call("def f(x):\n    return 'yes'", [1], "yes") == [True]
    assert call("def f(x):\n    return None", [1], None) == [True]


def test_swallowed_timeout_is_time_limit_exceeded():
    # A broad except catches the alarm's TimeoutException; the overrun shows in the wall time.
    code = (
        "import time\n"
        "def f(x):\n"
        "    end = time.time() + 2.5\n"
        "    while time.time() < end:\n"
        "        try:\n"
        "            time.sleep(0.05)\n"
        "        except Exception:\n"
        "            pass\n"
        "    return x\n"
    )
    inp = json.dumps(1)
    assert grade_call_based(code, [inp], [json.dumps(1)], "f", timeout=1)[0] == [-3]
    stdio_code = (
        "import time\n"
        "end = time.time() + 2.5\n"
        "while time.time() < end:\n"
        "    try:\n"
        "        time.sleep(0.05)\n"
        "    except Exception:\n"
        "        pass\n"
        "print(1)\n"
    )
    assert grade_stdio(stdio_code, [""], ["1"], timeout=1)[0] == [-3]


def test_call_based_solution_class_and_module_function():
    assert call("class Solution:\n    def f(self, x):\n        return x + 1", [1], 2) == [True]
    # A helper class named Solution without the method: use the function.
    assert call("class Solution:\n    pass\n\ndef f(x):\n    return x + 1", [1], 2) == [True]


def test_values_match_nested():
    assert values_match({"a": [1.0000000001, (2, 3)]}, {"a": [1, [2, 3]]})
    assert not values_match([1, 2], [1, 2, 3])


def test_all_tests_passed():
    assert all_tests_passed([True, True])
    assert not all_tests_passed([True, -2])
    assert not all_tests_passed([True, np.array([True, False])])
    assert not all_tests_passed([])


def test_case_insensitive_flag():
    code = "print('yes')"
    assert grade_stdio(code, [""], ["YES"], timeout=5)[0] == [-2]
    assert grade_stdio(code, [""], ["YES"], timeout=5, case_insensitive=True)[0] == [True]


def test_checker_default_is_exact():
    code = "print('2 1')"
    assert grade_stdio(code, [""], ["1 2"], timeout=5)[0] == [-2]
    assert grade_call_based("def f(x):\n    return [2, 1]", ["0"], ["[1, 2]"], "f", timeout=5)[0] == [False]


def test_checker_unordered_tokens():
    code = "print('4 2')\nprint('3')"
    assert grade_stdio(code, [""], ["2 4\n3"], timeout=5, checker="unordered_tokens")[0] == [True]
    # a wrong value is still rejected, and lines stay in order
    assert grade_stdio(code, [""], ["2 5\n3"], timeout=5, checker="unordered_tokens")[0] == [-2]
    assert grade_stdio(code, [""], ["3\n2 4"], timeout=5, checker="unordered_tokens")[0] == [-2]


def test_checker_unordered_lines():
    code = "print('2 1')\nprint('0 1')\nprint('0 -1')"
    expected = "0 -1\n0 1\n2 1"
    assert grade_stdio(code, [""], [expected], timeout=5)[0] == [-2]
    assert grade_stdio(code, [""], [expected], timeout=5, checker="unordered_lines")[0] == [True]
    assert grade_stdio(code, [""], ["0 -1\n0 1\n2 2"], timeout=5, checker="unordered_lines")[0] == [-2]
    assert grade_stdio(code, [""], ["0 -1\n0 1"], timeout=5, checker="unordered_lines")[0] == [-2]


def test_checker_unordered_call_based():
    code = "def f(x):\n    return [[2, 1], [0, 1]]"
    assert grade_call_based(code, ["0"], ["[[0, 1], [2, 1]]"], "f", timeout=5, checker="unordered_lines")[0] == [True]
    assert grade_call_based(code, ["0"], ["[[0, 1], [2, 2]]"], "f", timeout=5, checker="unordered_lines")[0] == [False]


CHECK_PERMUTATION = """
def check(input, output, expected):
    n = int(input.split()[0])
    return sorted(int(t) for t in output.split()) == list(range(1, n + 1))
"""


def test_checker_custom():
    code = "print('3 1 2')"
    kw = dict(timeout=5, checker="custom", checker_code=CHECK_PERMUTATION)
    assert grade_stdio(code, ["3"], ["1 2 3"], **kw)[0] == [True]
    assert grade_stdio("print('3 1 1')", ["3"], ["1 2 3"], **kw)[0] == [-2]
    # an output equal to the expected one passes even if the checker is broken or missing
    assert grade_stdio("print('1 2 3')", ["3"], ["1 2 3"], timeout=5, checker="custom", checker_code="syntax error(")[
        0
    ] == [True]
    # a checker that raises, loops or returns a truthy non-bool rejects
    assert grade_stdio(
        code, ["3"], ["1 2 3"], timeout=5, checker="custom", checker_code="def check(i, o, e):\n    raise ValueError"
    )[0] == [-2]
    assert grade_stdio(
        code, ["3"], ["1 2 3"], timeout=5, checker="custom", checker_code="def check(i, o, e):\n    return 1"
    )[0] == [-2]
    assert grade_stdio(
        code,
        ["3"],
        ["1 2 3"],
        timeout=1,
        checker="custom",
        checker_code="def check(i, o, e):\n    while True:\n        pass",
    )[0] == [-2]


# ---- relaxed comparators: the row's float_tol (always) and token_compare / float_tolerance (opt-in flags) ----


def test_token_compare_accepts_other_line_layout():
    code = "print('1 2 3')"
    # off (default): one line vs three lines is a wrong answer, as before
    assert grade_stdio(code, [""], ["1\n2\n3"], timeout=5)[0] == [-2]
    assert grade_stdio(code, [""], ["1\n2\n3"], timeout=5, token_compare=True)[0] == [True]
    # same line count, tokens split differently across lines
    code2 = "print('1')\nprint('2 3')"
    assert grade_stdio(code2, [""], ["1 2\n3"], timeout=5)[0] == [-2]
    assert grade_stdio(code2, [""], ["1 2\n3"], timeout=5, token_compare=True)[0] == [True]


def test_token_compare_still_rejects_wrong_or_reordered_tokens():
    code = "print('1 3 2')"
    assert grade_stdio(code, [""], ["1\n2\n3"], timeout=5, token_compare=True)[0] == [-2]
    assert grade_stdio("print('1 2')", [""], ["1\n2\n3"], timeout=5, token_compare=True)[0] == [-2]
    # letter case only when the row allows it
    assert grade_stdio("print('yes no')", [""], ["YES\nNO"], timeout=5, token_compare=True)[0] == [-2]
    assert grade_stdio("print('yes no')", [""], ["YES\nNO"], timeout=5, token_compare=True, case_insensitive=True)[
        0
    ] == [True]


def test_token_compare_keeps_error_message_when_rejected():
    res, meta = grade_stdio("print('1 2')", [""], ["1\n3"], timeout=5, token_compare=True)
    assert res == [-2] and meta["error_message"] == "Wrong answer: mismatched output length"


@pytest.mark.parametrize(
    "printed, expected, float_tol, ok_off, ok_on",
    [
        ("0.285714", "0.28571", None, False, True),  # expected printed with fewer decimals (rounded)
        ("0.285719", "0.28571", None, False, True),  # truncated expected
        ("0.28581", "0.28571", None, False, False),  # differs at the printed precision
        ("1.0001", "1.0", 1e-3, True, True),  # row tolerance from the statement: applied without the flag
        ("1.01", "1.0", 1e-3, False, False),  # outside the row tolerance
        ("1000.5", "1000.0", 1e-3, True, True),  # relative
        ("3", "4", 1.0, False, False),  # integers stay exact
        ("0.4000000001", "0.4", None, True, True),  # the default 1e-6 rule is unchanged
        ("1" + "0" * 40 + ".5", "0." + "1" * 40, None, False, False),  # quantize overflow rejects, no crash
    ],
)
def test_float_tolerance(printed, expected, float_tol, ok_off, ok_on):
    code = f"print('{printed}')"
    off = grade_stdio(code, [""], [expected], timeout=5, float_tol=float_tol)[0]
    on = grade_stdio(code, [""], [expected], timeout=5, float_tolerance=True, float_tol=float_tol)[0]
    assert off == ([True] if ok_off else [-2])
    assert on == ([True] if ok_on else [-2])


def test_row_float_tol_accepts_truncated_expected_reals():
    # Same value stored as 11.4142 in one test and 11.4142135624 in another: with the statement's
    # 1e-6 no answer passes both. With float_tolerance on, the truncated test accepts agreement at
    # its printed precision; reals printed with fewer than 3 decimals keep the strict rule.
    code = "import math\nx = int(input())\nprint(f'{10 + math.sqrt(x):.10f}' if x == 2 else f'{x + 0.54:.10f}')"
    ins, outs = ["2", "2", "1"], ["11.4142", "11.4142135624", "1.5"]
    strict = grade_stdio(code, ins[:2], outs[:2], timeout=5, float_tol=1e-6)[0]
    assert strict == [-2]
    assert grade_stdio(code, ins[:2], outs[:2], timeout=5, float_tol=1e-6, float_tolerance=True)[0] == [True, True]
    assert grade_stdio(code, ins, outs, timeout=5, float_tol=1e-6, float_tolerance=True)[0] == [True, True, -2]
    # without truncated reals in the row, float_tol alone decides
    assert grade_stdio(code, ["2"], ["11.4142"], timeout=5, float_tol=1e-6, float_tolerance=True)[0] == [-2]


def test_float_tolerance_needs_line_layout_without_token_compare():
    code = "print('0.285714 1')"
    assert grade_stdio(code, [""], ["0.28571\n1"], timeout=5, float_tolerance=True)[0] == [-2]
    assert grade_stdio(code, [""], ["0.28571\n1"], timeout=5, float_tolerance=True, token_compare=True)[0] == [True]


# ---- runner failure: no result from the test process ----


def test_runner_failure_is_reported_in_metadata():
    from resources_servers.code_gen.app import runner_failure_kind
    from resources_servers.code_gen.lcb_integration.compute_code_generation_metrics import check_correctness

    sample = {"input_output": json.dumps({"inputs": ["", ""], "outputs": ["1", "1"], "fn_name": None})}
    # the test process ends before it can report (as when it is killed): process_died
    res, meta = check_correctness(sample, "import os\nos._exit(3)", 2, debug=False)
    assert res == [-1, -1]
    assert runner_failure_kind(meta) == "process_died"
    # a normal wrong answer is not a runner failure
    res, meta = check_correctness(sample, "print(2)", 2, debug=False)
    assert res == [-2] and runner_failure_kind(meta) is None
    # a compile error is not a runner failure either
    res, meta = check_correctness(sample, "def (:", 2, debug=False)
    assert runner_failure_kind(meta) is None
