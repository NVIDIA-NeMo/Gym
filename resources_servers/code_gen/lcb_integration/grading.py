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

"""Grade a candidate's unit-test outcomes against the expected outputs.

Runs in a trusted process outside the sandbox. The sandbox runs the candidate on each test's
input and returns what it printed or returned (``correctness.run_tests``); the expected outputs stay here, so the
candidate's code can neither read them nor change how they are compared. The comparisons are the harness's own
(``testing_util``).
"""

import json
import signal
import sys
import traceback
from collections.abc import Iterable, Iterator
from multiprocessing.connection import Connection
from typing import Any, Literal

import numpy as np
from plain_values import decode_value
from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt
from sandbox_limits import limit_address_space

from lcb_integration.testing_util import (
    convert_line_to_decimals,
    decimal_lines_match,
    get_stripped_lines,
    is_case_insensitive_verdict,
    truncatefn,
    values_are_close,
)


# Expected and returned values may hold integers as long as the prelude lets candidates print (process-wide).
_INT_MAX_STR_DIGITS = 1 << 20
if 0 < sys.get_int_max_str_digits() < _INT_MAX_STR_DIGITS:
    sys.set_int_max_str_digits(_INT_MAX_STR_DIGITS)

# Failures that leave no test to grade: the run itself ended, or the candidate could not be prepared.
_NO_TEST_FAILURES = frozenset({"exited", "deadline", "preparation_error"})


class CaseOutcome(BaseModel):
    """What running one test produced, as ``correctness.run_tests`` reports it."""

    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "ok", "timeout", "runtime_error", "preparation_error", "unserializable", "output_limit", "exited", "deadline"
    ]
    # ok: the candidate's stdout, or its return value as JSON; unserializable: the return value as text.
    output: str | None = None
    execution_time: StrictFloat | StrictInt | None = None
    stage: Literal["compilation", "preparation", "test"] | None = None
    error: str | None = None
    error_message: str | None = None
    traceback: str | None = None
    exit_code: StrictInt | None = None


class UnitTestRun(BaseModel):
    """The sandbox runner's result: the outcome of each test run, in order, and the memory cap applied."""

    model_config = ConfigDict(extra="forbid")

    outcomes: list[CaseOutcome]
    memory: dict[str, Any] | None = None


def parse_unit_test_run(text: str | bytes, *, num_tests: int) -> UnitTestRun:
    """Parse the runner's result, raising ``ValueError`` unless it is a run of *num_tests* tests the runner can
    produce: every test passed in order, or the run stopped at its first failure."""
    # Decode under the worker's memory cap using Python allocations, which can report MemoryError.
    run = UnitTestRun.model_validate(json.loads(text))
    outcomes = run.outcomes
    stopped = bool(outcomes) and outcomes[-1].status != "ok"
    if (
        len(outcomes) > num_tests
        or not (len(outcomes) == num_tests or stopped)
        or any(outcome.status != "ok" for outcome in outcomes[:-1])
        or any(outcome.status == "ok" and outcome.output is None for outcome in outcomes)
    ):
        raise ValueError(f"the runner's {len(outcomes)} outcomes are not a run of {num_tests} tests")
    return run


def _failure(
    outcome: CaseOutcome, all_results: list, gt_inp: Any, gt_out: Any, num_tests: int
) -> tuple[list[bool | int], dict[str, Any]]:
    """The result list and metadata for a test that failed to produce an output."""
    if outcome.status == "deadline":
        return [-3] * num_tests, {"error_code": -3, "error_message": "Time Limit Exceeded", "stage": "grading"}
    if outcome.status == "exited":
        return [-1] * num_tests, {
            "error_code": -1,
            "error_message": "Worker exited without a result",
            "stage": "worker",
            "exit_code": outcome.exit_code,
        }
    if outcome.status == "preparation_error":
        return [-4], {"error_code": -4, "error_message": outcome.error_message}
    if outcome.status == "timeout" and outcome.stage != "test":
        return [-3], {
            "error": outcome.error,
            "error_code": -3,
            "error_message": "Time Limit Exceeded",
            "stage": outcome.stage,
        }
    if outcome.status == "timeout":
        return all_results + [-3], {
            "error": outcome.error,
            "error_code": -3,
            "error_message": "Time Limit Exceeded",
            "stage": "test",
            "inputs": truncatefn(gt_inp),
            "expected": truncatefn(gt_out),
        }
    return all_results + [-4], {
        "error": outcome.error,
        "error_code": -4,
        "error_message": "Runtime Error",
        "inputs": truncatefn(gt_inp),
        "expected": truncatefn(gt_out),
        "traceback": outcome.traceback,
    }


def _before_test(outcome: CaseOutcome) -> bool:
    return outcome.status in _NO_TEST_FAILURES or (outcome.status == "timeout" and outcome.stage != "test")


def _grade_stdio(
    all_inputs: list, all_outputs: list, outcomes: Iterable[CaseOutcome]
) -> tuple[list[bool | int], dict[str, Any]]:
    all_results = []
    total_execution_time = 0
    for gt_inp, gt_out, outcome in zip(all_inputs, all_outputs, outcomes):
        if outcome.status not in ("ok", "output_limit"):
            return _failure(outcome, all_results, gt_inp, gt_out, len(all_inputs))
        if outcome.status == "output_limit":
            all_results.append(-2)
            return all_results, {
                "inputs": truncatefn(gt_inp),
                "expected": truncatefn(gt_out),
                "error_code": -2,
                "error_message": "Wrong answer: output over the size limit",
            }
        total_execution_time += outcome.execution_time or 0

        prediction = outcome.output

        stripped_prediction_lines = get_stripped_lines(prediction)
        stripped_gt_out_lines = get_stripped_lines(gt_out)

        ## WA happens in multiple circumstances
        ## so cache the return to make it clean!
        WA_send_args = {
            "output": truncatefn(prediction),
            "inputs": truncatefn(gt_inp),
            "expected": truncatefn(gt_out),
            "error_code": -2,
        }

        if len(stripped_prediction_lines) != len(stripped_gt_out_lines):
            all_results.append(-2)
            WA_send_args["error_message"] = "Wrong answer: mismatched output length"
            return all_results, WA_send_args

        for output_line_idx, (
            stripped_prediction_line,
            stripped_gt_out_line,
        ) in enumerate(zip(stripped_prediction_lines, stripped_gt_out_lines)):
            WA_send_args["error_message"] = (
                f"Wrong answer at {output_line_idx=}: {truncatefn(stripped_prediction_line)} != {truncatefn(stripped_gt_out_line)}"
            )

            ## CASE 1: exact match
            if stripped_prediction_line == stripped_gt_out_line:
                continue

            if is_case_insensitive_verdict(stripped_gt_out_line, stripped_prediction_line):
                continue

            ## CASE 2: element-wise comparision
            ## if there are floating elements
            ## use `decimal` library for good floating point comparision
            ## otherwise gotcha: np.isclose(50000000000000000, 50000000000000001) = True
            ## note that we should always be able to convert to decimals

            success, decimal_prediction_line = convert_line_to_decimals(stripped_prediction_line)
            if not success:
                all_results.append(-2)
                return all_results, WA_send_args
            success, decimal_gtout_line = convert_line_to_decimals(stripped_gt_out_line)
            if not success:
                all_results.append(-2)
                return all_results, WA_send_args

            if decimal_lines_match(
                stripped_gt_out_line.split(),
                stripped_prediction_line.split(),
                decimal_gtout_line,
                decimal_prediction_line,
            ):
                continue

            all_results.append(-2)
            return all_results, WA_send_args
        all_results.append(True)

    return all_results, {"execution time": total_execution_time}


def _verdict(result: Any) -> bool:
    # A NumPy value's comparison can return a NumPy bool or a one-element array; the reward needs a bool.
    if isinstance(result, np.ndarray):
        result = result.item(0)
    if isinstance(result, np.generic):
        result = result.item()
    return result if isinstance(result, bool) else False


def _grade_call_based(
    all_inputs: list, all_outputs: list, outcomes: Iterable[CaseOutcome]
) -> tuple[list[bool | int], dict[str, Any]]:
    total_execution = 0
    all_results = []
    for inputs, output, outcome in zip(all_inputs, all_outputs, outcomes):
        if _before_test(outcome):
            return _failure(outcome, all_results, None, None, len(all_inputs))
        try:
            gt_inp = [json.loads(line) for line in inputs.split("\n")]
            gt_out = json.loads(output)
        except Exception as e:
            return [-4], {"error_code": -4, "error_message": f"Error during testing: {e}"}
        if outcome.status not in ("ok", "unserializable", "output_limit"):
            return _failure(outcome, all_results, gt_inp, gt_out, len(all_inputs))
        total_execution += outcome.execution_time or 0

        if outcome.status == "ok":
            try:
                # The value the candidate returned, of its own type, so it compares as it did in its process.
                prediction = decode_value(outcome.output)
            except ValueError:
                # Only a candidate that writes its own report can send text that is not JSON.
                prediction, tmp_result = outcome.output, False
            else:
                try:
                    tmp_result = prediction == gt_out

                    # handle floating point comparisons
                    # Adopted improved floating point comparison from https://huggingface.co/nvidia/Nemotron-Cascade-8B/blob/main/evaluation/eval/tools/code_verifier_utils.py#L326-L335
                    try:
                        tmp_result = tmp_result or (json.dumps(prediction) == json.dumps(gt_out))
                    except Exception:
                        pass

                    if not tmp_result:
                        tmp_result = values_are_close(gt_out, prediction)

                    if not tmp_result and isinstance(prediction, list) and isinstance(gt_out, list):
                        tmp_result = len(prediction) == len(gt_out) and all(
                            values_are_close(expected_item, predicted_item)
                            for predicted_item, expected_item in zip(prediction, gt_out)
                        )
                    tmp_result = _verdict(tmp_result)
                except Exception as e:
                    all_results.append(-4)
                    return all_results, {
                        "error": repr(e),
                        "error_code": -4,
                        "error_message": "Runtime Error",
                        "inputs": truncatefn(gt_inp),
                        "expected": truncatefn(gt_out),
                        "traceback": traceback.format_exc(),
                    }
        else:
            # A return value JSON cannot carry, or one over the size limit, cannot equal the expected output.
            prediction, tmp_result = outcome.output or "", False

        all_results.append(tmp_result)

        if not tmp_result:
            return all_results, {
                "output": truncatefn(prediction),
                "inputs": truncatefn(gt_inp),
                "expected": truncatefn(gt_out),
                "error_code": -2,
                "error_message": "Wrong Answer",
            }

    return all_results, {"execution time": total_execution}


def grade_outcomes(
    in_outs: dict[str, Any], outcomes: Iterable[CaseOutcome], *, memory: dict[str, Any] | None = None
) -> tuple[list[bool | int], dict[str, Any]]:
    """Grade the outcomes of running a candidate on ``in_outs["inputs"]`` against ``in_outs["outputs"]``.

    Returns the result list, ``True`` for each test that passed and then the first failure's code (``False`` for a
    wrong call-based answer), and the metadata that explains it. Compilation and preparation failures return
    ``[-3]`` or ``[-4]`` alone; a run that hit its deadline, or lost a test's process without a report, returns
    ``-3`` or ``-1`` for every test. *memory*, the cap a task memory limit applied, joins the metadata of every
    other result.
    """
    try:
        if in_outs.get("fn_name") is None:
            results, metadata = _grade_stdio(in_outs["inputs"], in_outs["outputs"], outcomes)
        else:
            results, metadata = _grade_call_based(in_outs["inputs"], in_outs["outputs"], outcomes)
    except Exception as e:
        # A comparison can raise on what the candidate printed, such as a number too large for the decimal tolerance.
        # The harness graded that as a runtime error when it compared in the candidate's process.
        results, metadata = [-4], {"error_code": -4, "error_message": f"Error during testing: {e}"}
    # Only these two stages end a run without a graded test.
    if memory is not None and metadata.get("stage") not in ("grading", "worker"):
        metadata = {**metadata, "memory": memory}
    return results, metadata


def _timed_outcomes(run: UnitTestRun, timeout: float) -> Iterator[CaseOutcome]:
    for outcome in run.outcomes:
        if timeout:
            signal.setitimer(signal.ITIMER_REAL, timeout)
        yield outcome


def _grade_request(request: Connection, timeout: float, memory_limit_mb: int) -> bytes:
    # The first message is trusted task data. Limit the worker before receiving any sandbox output.
    in_outs = json.loads(request.recv_bytes())
    if sys.platform.startswith("linux"):
        limit_address_space(memory_limit_mb)
    # The default disposition terminates even a comparison stuck in native code.
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, timeout or len(in_outs["inputs"]) + 5)
    try:
        run = parse_unit_test_run(request.recv_bytes(), num_tests=len(in_outs["inputs"]))
    except ValueError:
        # A malformed outer result means the runner failed to report what ran.
        sys.exit("Invalid sandbox runner result")
    result = grade_outcomes(in_outs, _timed_outcomes(run, timeout), memory=run.memory)
    return json.dumps(result, ensure_ascii=False).encode("utf-8", errors="replace")


def grade_request(request: Connection, response: Connection, timeout: float, memory_limit_mb: int) -> None:
    """Grade exactly one report in a fresh child. Only JSON bytes cross the pipes."""
    with request, response:
        try:
            output = _grade_request(request, timeout, memory_limit_mb)
        except MemoryError:
            output = (
                b'[[-4], {"error_code": -4, "error_message": "Grading memory limit exceeded", "stage": "grading"}]'
            )
        finally:
            # A slow reader or interpreter shutdown must not turn a completed comparison into a timeout.
            signal.setitimer(signal.ITIMER_REAL, 0)
        response.send_bytes(output)
