# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests graded on the server reach the verdicts of the harness that compared values in the candidate's process.

Each expected result and message is what that harness returned for the same candidate and test.
"""

import json

import numpy as np
import pytest
from lcb_integration.correctness import run_tests
from lcb_integration.grading import UnitTestRun, grade_outcomes


# A long double is a double on some platforms and wider on others, such as x86-64 Linux.
_LONG_THIRD = bool(np.longdouble(1) / 3 == 1 / 3)


def _grade(generation: str, inputs: list[str], outputs: list[str], fn_name: str | None) -> tuple[list, dict]:
    run = UnitTestRun.model_validate(run_tests(generation, inputs, fn_name, timeout=5))
    in_outs = {"inputs": inputs, "outputs": outputs, "fn_name": fn_name}
    return grade_outcomes(in_outs, run.outcomes, memory=run.memory)


@pytest.mark.parametrize(
    "returned, expected, result",
    [
        # A dict compares as the candidate returned it, so int keys match only through the same JSON text.
        ("{1: 'y', 2: 'x'}", {"1": "y", "2": "x"}, [True]),
        ("{2: 'x', 1: 'y'}", {"1": "y", "2": "x"}, [False]),
        ("{1: 'wrong', '1': 'right'}", {"1": "right"}, [False]),
        ("{1: 0, '1': 2}", {"1": 2}, [False]),
        ("[{1: 0, '1': 2}]", [{"1": 2}], [False]),
        ("{'b': 3, 'a': (1, 2)}", {"a": [1, 2], "b": 3}, [False]),
        ("{True: 1}", {"true": 1}, [True]),
        ("{None: 1}", {"null": 1}, [True]),
        ("{'a': 2}", {"a": 1}, [False]),
        ("[(1, 2)]", [[1, 2]], [True]),
        ("{1, 2}", [1, 2], [False]),
        ("b'ab'", "ab", [False]),
        # Numbers compare with their own types.
        ("__import__('decimal').Decimal('1.5')", 1.5, [True]),
        ("__import__('decimal').Decimal(2)", 2, [True]),
        ("__import__('fractions').Fraction(1, 2)", 0.5, [True]),
        ("1 + 0j", 1, [True]),
        ("True", 1, [True]),
        ("2", 2.0, [True]),
        ("float('nan')", 0.5, [False]),
        ("10 ** 5000", 10**5000, [True]),
        ("__import__('numpy').float32(0.1)", 0.1, [True]),
        ("__import__('numpy').int64(3)", 3, [True]),
        ("__import__('numpy').bool_(True)", True, [True]),
        ("[__import__('numpy').int64(1), __import__('numpy').float64(0.5)]", [1, 0.5], [True]),
    ],
)
def test_a_returned_value_compares_as_it_did_in_the_candidate_process(returned, expected, result) -> None:
    graded, metadata = _grade(f"def f(x):\n    return {returned}", ["1"], [json.dumps(expected)], "f")
    assert graded == result, metadata
    # A NumPy comparison's verdict is reported as a plain bool, as the reward expects.
    assert all(type(verdict) is bool for verdict in graded)


@pytest.mark.parametrize(
    "returned, expected, result, message",
    [
        # Comparing an array gives an array, whose truth value exists only for one element.
        ("np.array([1])", [1], [True], None),
        ("np.array([2])", [1], [False], "Wrong Answer"),
        ("np.array([1, 2])", [1, 2], [-4], "Runtime Error"),
        ("np.array([], dtype=np.int64)", [], [-4], "Runtime Error"),
        ("np.array([1, 2])", [1, 2, 3], [-4], "Runtime Error"),
        ("np.array(1)", 1, [True], None),
        ("np.array([1])", 1, [True], None),
        ("np.array([[1]])", [[1]], [True], None),
        ("np.array([[1]])", [1], [True], None),
        ("np.matrix([[1]])", [[1]], [True], None),
        ("np.array([0.5])", [0.5], [True], None),
        ("np.array([0.1 + 0.2])", [0.3], [False], "Wrong Answer"),
        ("np.array([0.1], dtype=np.float32)", [0.1], [False], "Wrong Answer"),
        ("np.array([float('nan')])", [0.5], [False], "Wrong Answer"),
        ("np.array([1], dtype='>i4')", [1], [True], None),
        ("np.array([2**64 - 1], dtype=np.uint64)", 2**64 - 1, [True], None),
        ("np.array([True])", [1], [True], None),
        ("np.array([1 + 0j])", [1], [True], None),
        ("np.array([1], dtype=np.longdouble)", [1], [True], None),
        ("np.array([1], dtype='timedelta64[s]')", [1], [True], None),
        ("np.array(['a'], dtype='<U10')", ["a"], [True], None),
        ("np.array(['b'])", ["a"], [False], "Wrong Answer"),
        ("np.array([b'a'])", ["a"], [False], "Wrong Answer"),
        ("np.array(['a'], dtype=object)", ["a"], [True], None),
        ("np.array([[1, 2]], dtype=object)", [[1, 2]], [-4], "Runtime Error"),
        ("[np.array([1])]", [[1]], [True], None),
        ("(np.array([1]), 2)", [[1], 2], [True], None),
        ("{'a': np.array([1])}", {"a": [1]}, [True], None),
        ("np.longdouble(1) / 2", 0.5, [True], None),
        # Where a long double is wider than a double, its third is not the double's.
        ("np.longdouble(1) / 3", 1 / 3, [_LONG_THIRD], None if _LONG_THIRD else "Wrong Answer"),
        ("np.clongdouble(1)", 1, [True], None),
        # A masked value is missing, so it equals nothing; a character array ignores trailing whitespace.
        ("np.ma.masked", 0, [False], "Wrong Answer"),
        ("[np.ma.masked]", [0], [False], "Wrong Answer"),
        ("np.ma.array([7], mask=[True])", [7], [False], "Wrong Answer"),
        ("np.ma.array(['a'], dtype=object, mask=[True])", ["a"], [False], "Wrong Answer"),
        ("np.ma.array([7], mask=[False])", [7], [True], None),
        ("np.ma.array([1, 2], mask=[False, True])", [1, 2], [-4], "Runtime Error"),
        ("np.char.array(['a '])", ["a"], [True], None),
    ],
)
def test_a_returned_array_compares_as_numpy_compares_it(returned, expected, result, message) -> None:
    graded, metadata = _grade(
        f"import numpy as np\ndef f(x):\n    return {returned}", ["1"], [json.dumps(expected)], "f"
    )
    assert graded == result, metadata
    assert [type(verdict) for verdict in graded] == [type(verdict) for verdict in result]
    assert metadata.get("error_message") == message


def test_a_comparison_that_raises_is_a_runtime_error() -> None:
    graded, metadata = _grade("def f(x):\n    return 10 ** 400", ["1"], ["0.5"], "f")
    assert graded == [-4]
    assert metadata["error_message"] == "Runtime Error"
    assert "OverflowError" in metadata["error"]


@pytest.mark.parametrize(
    "printed, expected, error",
    [
        ("1e1000000", "0.5", "Overflow"),
        ("1e1000000", "1", "Overflow"),
        ("0.5", "1e1000000", "Overflow"),
        ("sNaN", "0.5", "InvalidOperation"),
        ("sNaN", "1", "InvalidOperation"),
    ],
)
def test_printed_numbers_the_decimal_comparison_rejects_are_a_runtime_error(printed, expected, error) -> None:
    graded, metadata = _grade(f"print({printed!r})", ["\n"], [f"{expected}\n"], None)
    assert graded == [-4]
    assert metadata["error_code"] == -4
    assert metadata["error_message"].startswith("Error during testing:")
    assert error in metadata["error_message"]
