# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Symbolic grading for the Math-Verify family of Resources Servers."""

import contextlib
from io import StringIO
from typing import Any


class LibraryVerifierError(Exception):
    """Math-Verify returned no usable grade."""


class LibraryVerifierTimeout(LibraryVerifierError):
    """The worker stopped its child at the grading deadline."""


def strip_math_delimiters(s: str) -> str:
    """Strip outer math delimiters from expected answers.

    Many expected_answer values are wrapped in \\(...\\) or $...$,
    which causes the math_verify parser to fail when we wrap them
    in \\boxed{}.  Removing these outer delimiters fixes parsing.
    """
    s = s.strip()
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    if s.startswith("$") and s.endswith("$") and len(s) > 1:
        s = s[1:-1].strip()
    return s


def boxed_reference(expected_answer: str) -> str:
    return "\\boxed{" + strip_math_delimiters(expected_answer) + "}"


@contextlib.contextmanager
def mute_output():
    devnull_out, devnull_err = StringIO(), StringIO()
    with (
        contextlib.redirect_stdout(devnull_out),
        contextlib.redirect_stderr(devnull_err),
    ):
        yield


def build_library_verifier() -> Any:
    from math_verify.metric import math_metric
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

    return math_metric(
        gold_extraction_target=(LatexExtractionConfig(),),
        pred_extraction_target=(
            ExprExtractionConfig(),
            LatexExtractionConfig(),
        ),
    )


def run_math_verify(library_verifier: Any, expected_answer: str, generated_answer: str) -> tuple[float, str | None]:
    from math_verify import grader
    from math_verify.errors import TimeoutException

    # This functionality is migrated from Nemo RL.
    # https://github.com/NVIDIA-NeMo/RL/blob/e1f56c42ae175d3863ccaf4e21b7de7e9c46c2e1/nemo_rl/environments/math_environment.py
    ground_truth_parsable = boxed_reference(expected_answer)
    try:
        with mute_output():
            ret_score, extracted_answer = library_verifier([ground_truth_parsable], [generated_answer])

        reward = float(ret_score)

        if extracted_answer is not None:
            # Make sure the extracted answer has two elements.
            assert len(extracted_answer) == 2

            extracted_gold, extracted_prediction = extracted_answer

            # Get the extracted answer.
            for pred in extracted_prediction:
                if any(grader.verify(gold, pred) for gold in extracted_gold):
                    extracted_answer = pred
                    break
            else:
                # If no match is found, that means all the answers are
                # incorrect.  The first prediction is used as the extracted
                # answer.
                extracted_answer = extracted_prediction[0] if extracted_prediction else None

        return reward, extracted_answer

    # It's possible to emit a TimeoutException and that wouldn't be caught since
    # it actually subclasses from BaseException and math-verify itself does not
    # catch it.
    except (Exception, TimeoutException) as error:
        # A bad candidate can still be scored if the same verifier can grade the reference.
        try:
            with mute_output():
                control, _ = library_verifier([ground_truth_parsable], [ground_truth_parsable])
            if float(control) == 1.0:
                return 0.0, None
        except (Exception, TimeoutException):
            pass
        raise LibraryVerifierError(f"math-verify raised {type(error).__name__}: {str(error)[:500]}") from error


def grade(request: dict[str, str]) -> dict[str, float | str | None]:
    """Score a generated answer and return the matched or first extracted prediction."""
    reward, answer = run_math_verify(build_library_verifier(), request["expected_answer"], request["generated_answer"])
    return {"reward": reward, "extracted_answer": answer}
