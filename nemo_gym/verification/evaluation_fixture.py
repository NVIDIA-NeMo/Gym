# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact-value verifier fixtures for evaluation-only scores."""

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from nemo_gym.core.evaluation_score import EvaluationScore
from nemo_gym.verification.verifier_fixture import (
    VerifierFixture,
    VerifierFixtureError,
    VerifierFixtureResult,
    _observe,
)


class EvaluationFixtureCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    kind: Literal["score", "malformed", "determinism"]
    request: dict[str, object]
    expected_reward: EvaluationScore | None = None
    expected_error: str | None = None

    @model_validator(mode="after")
    def validate_expectation(self) -> "EvaluationFixtureCase":
        if self.kind == "malformed":
            if not self.expected_error or self.expected_reward is not None:
                raise ValueError("malformed cases require an error and no score")
        elif self.expected_reward is None or self.expected_error is not None:
            raise ValueError("score cases require an exact evaluation score and no error")
        return self


async def exercise_evaluation_fixture(
    fixture: VerifierFixture, *, determinism: str, update_expected: bool = False
) -> tuple[VerifierFixtureResult, ...]:
    """Check exact values and native errors without inventing maximum or minimum scores."""
    if update_expected:
        raise VerifierFixtureError("Evaluation-only expected scores must be reviewed, not regenerated")
    if determinism not in {"seeded", "stochastic", "unknown"}:
        raise VerifierFixtureError("Unsupported evaluation determinism")
    try:
        with open(fixture.cases_path, encoding="utf-8") as stream:
            cases = [EvaluationFixtureCase.model_validate(json.loads(line)) for line in stream if line.strip()]
    except (OSError, ValueError, ValidationError) as error:
        raise VerifierFixtureError(f"Could not load evaluation fixture: {error}") from error
    required = {"score", "malformed"} | ({"determinism"} if determinism == "seeded" else set())
    if required - {case.kind for case in cases}:
        raise VerifierFixtureError(
            "Evaluation fixtures require exact score, malformed and applicable determinism cases"
        )
    results = []
    for case in cases:
        if case.kind == "determinism" and determinism != "seeded":
            continue
        if case.kind == "malformed":
            try:
                await _observe(fixture, case, expect_error=True, evaluation_only=True)
            except VerifierFixtureError:
                raise
            except Exception as error:
                if case.expected_error not in str(error):
                    raise VerifierFixtureError(f"Malformed case '{case.name}' raised the wrong error") from error
            else:
                raise VerifierFixtureError(f"Malformed case '{case.name}' did not raise")
            results.append(VerifierFixtureResult(case.name, case.kind))
        else:
            observed = await _observe(fixture, case, reseed=case.kind == "determinism", evaluation_only=True)
            if observed != case.expected_reward:
                raise VerifierFixtureError(f"Case '{case.name}' evaluation score mismatch")
            observations = [observed]
            if case.kind == "determinism":
                repeated = await _observe(fixture, case, reseed=True, evaluation_only=True)
                if repeated != observed:
                    raise VerifierFixtureError(f"Case '{case.name}' changed on a fresh server")
                observations.append(repeated)
            results.append(VerifierFixtureResult(case.name, case.kind, tuple(observations)))
    return tuple(results)
