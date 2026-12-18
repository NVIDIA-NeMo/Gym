# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests graded on the server reach the verdicts of the harness that compared values in the candidate's process.

Each expected result and message is what that harness returned for the same candidate and test.
"""

import json

import pytest
from lcb_integration.correctness import run_tests
from lcb_integration.grading import UnitTestRun, grade_outcomes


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
        ("{'b': 3, 'a': (1, 2)}", {"a": [1, 2], "b": 3}, [False]),
        ("{True: 1}", {"true": 1}, [True]),
        ("{None: 1}", {"null": 1}, [True]),
        ("{'a': 2}", {"a": 1}, [False]),
        ("[(1, 2)]", [[1, 2]], [True]),
        ("{1, 2}", [1, 2], [False]),
        ("b'ab'", "ab", [False]),
        # Numbers compare with their own types.
        ("__import__('decimal').Decimal('1.5')", 1.5, [True]),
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


def test_a_comparison_that_raises_is_a_runtime_error() -> None:
    graded, metadata = _grade("def f(x):\n    return 10 ** 400", ["1"], ["0.5"], "f")
    assert graded == [-4]
    assert metadata["error_message"] == "Runtime Error"
    assert "OverflowError" in metadata["error"]


@pytest.mark.parametrize(
    "printed, expected, error",
    [
        ("1e1000000", "0.5", "Overflow"),
        ("0.5", "1e1000000", "Overflow"),
        ("sNaN", "0.5", "InvalidOperation"),
    ],
)
def test_printed_numbers_the_decimal_comparison_rejects_are_a_runtime_error(printed, expected, error) -> None:
    graded, metadata = _grade(f"print({printed!r})", ["\n"], [f"{expected}\n"], None)
    assert graded == [-4]
    assert metadata["error_code"] == -4
    assert metadata["error_message"].startswith("Error during testing:")
    assert error in metadata["error_message"]
