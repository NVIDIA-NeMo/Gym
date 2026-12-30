# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Judge a candidate's assertion tests from the values its sandbox reported.

Runs only in the Resources Server and is never uploaded to the sandbox. The server splits each test
(``task_data.split_assertion_test``); the sandbox evaluates the candidate's side and reports its value as plain data
(``check.check_assertions``). Here each value is decoded into the value the candidate returned (``plain_values``) and
compared with the expected value the server kept, so the candidate's code can neither see the expected values nor take
part in the comparison.
"""

import json
import math
from typing import Any, Literal

from plain_values import decode_value
from pydantic import BaseModel, ConfigDict, StrictInt
from task_data import COMPARISON_OPERATORS, AssertionCheck


_MAX_SHOWN_CHARS = 300


class StepOutcome(BaseModel):
    """What one step of an assertion run produced, as ``check.check_assertions`` reports it."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "unserializable", "output_limit", "runtime_error", "timeout"]
    # ok for an evaluated step: the value as tagged JSON text.
    value: str | None = None
    error: str | None = None
    # unserializable: the value's type name.
    type: str | None = None


class AssertionRun(BaseModel):
    """The sandbox runner's result for assertion tests."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "compile_error", "runtime_error", "timeout", "exited", "deadline"]
    error: str | None = None
    exit_code: StrictInt | None = None
    outcomes: list[StepOutcome]
    memory: dict[str, Any] | None = None


def parse_assertion_run(text: str, *, checks: tuple[AssertionCheck, ...]) -> AssertionRun:
    """Parse the runner's result, raising ``ValueError`` unless it is one the runner can produce for *checks*."""
    run = AssertionRun.model_validate(json.loads(text))
    outcomes = run.outcomes
    stopping = ("output_limit", "runtime_error", "timeout")
    if (
        (run.status != "ok" and outcomes)
        or len(outcomes) > len(checks)
        or any(outcome.status in stopping for outcome in outcomes[:-1])
        or (run.status == "ok" and len(outcomes) < len(checks) and not (outcomes and outcomes[-1].status in stopping))
        or any(
            (outcome.value is not None) != (outcome.status == "ok" and check.step == "eval")
            for check, outcome in zip(checks, outcomes)
        )
    ):
        raise ValueError(f"the runner's {len(outcomes)} outcomes are not a run of {len(checks)} assertion tests")
    return run


def _holds(check: AssertionCheck, actual: Any) -> bool:
    if check.judge == "compare":
        left, right = (check.expected, actual) if check.expected_first else (actual, check.expected)
        return bool(COMPARISON_OPERATORS[check.op](left, right))
    if check.judge == "truthy":
        return bool(actual)
    if check.judge == "falsy":
        return not actual
    if check.judge == "isclose":
        return math.isclose(actual, check.expected, rel_tol=check.rel_tol, abs_tol=check.abs_tol)
    if check.judge == "within":
        return bool(COMPARISON_OPERATORS[check.op](abs(actual - check.expected), check.abs_tol))
    raise ValueError(f"unknown judge {check.judge!r}")


def _passes(check: AssertionCheck, actual: Any) -> bool:
    # ``assert not <condition>``: the condition is evaluated, and can raise, the same way.
    return _holds(check, actual) != check.negated


def _failed(message: str = "Assertion Failed", **details: Any) -> tuple[int, dict[str, Any]]:
    return -2, {"error_code": -2, "error_message": message, **details}


def _shown(value: object) -> str:
    try:
        return repr(value)[:_MAX_SHOWN_CHARS]
    except Exception:
        # Only explains the verdict, which stands: NumPy cannot show a string array holding a code point past
        # U+10FFFF.
        return f"<{type(value).__name__} that cannot be shown>"


def _judge(check: AssertionCheck, outcome: StepOutcome) -> tuple[bool | int, dict[str, Any]]:
    if check.judge == "ran":
        return True, {}
    if check.judge == "constant":
        return (True, {}) if check.expected else _failed()
    if outcome.status == "output_limit":
        return _failed(error="value over the size limit")
    if outcome.status == "unserializable":
        # Only plain data is compared, so an object that claims to equal anything cannot pass.
        return _failed(error=f"{outcome.type} is not plain data")
    try:
        actual = decode_value(outcome.value)
    except ValueError as error:
        return _failed(error=str(error)[:_MAX_SHOWN_CHARS])
    try:
        passed = _passes(check, actual)
    except Exception as error:
        # As the assert would have raised in the candidate's process, such as comparing a str with a number.
        return -4, {"error_code": -4, "error_message": "Runtime Error", "error": _shown(error)}
    return (True, {}) if passed else _failed(output=_shown(actual))


def grade_assertion_run(checks: tuple[AssertionCheck, ...], run: AssertionRun) -> tuple[list[bool | int], dict]:
    """Return the result list, ``True`` for each test that passed and then the first failure's code, and the
    metadata that explains it, with the memory cap the run applied."""
    if run.status == "exited":
        return [-4], {"error_code": -4, "error_message": "Exited before its assertions completed"}
    if run.status == "deadline":
        return [-3], {"error_code": -3, "error_message": "Time Limit Exceeded"}
    results: list[bool | int] = []
    metadata: dict[str, Any] = {}
    if run.status == "compile_error":
        results, metadata = [-1], {"error_code": -1, "error_message": "Compilation Error", "error": run.error}
    elif run.status == "runtime_error":
        results, metadata = [-4], {"error_code": -4, "error_message": "Runtime Error", "error": run.error}
    elif run.status == "timeout":
        results, metadata = [-3], {"error_code": -3, "error_message": "Time Limit Exceeded"}
    for check, outcome in zip(checks, run.outcomes):
        if outcome.status == "timeout":
            verdict, metadata = -3, {"error_code": -3, "error_message": "Time Limit Exceeded"}
        elif outcome.status == "runtime_error":
            verdict, metadata = -4, {"error_code": -4, "error_message": "Runtime Error", "error": outcome.error}
        else:
            verdict, metadata = _judge(check, outcome)
        results.append(verdict)
        if verdict is not True:
            break
    if run.memory is not None:
        metadata = {**metadata, "memory": run.memory}
    return results, metadata
