# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark-authorized exclusions of retained, unmeasured rollouts."""

from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EvaluationExclusion(BaseModel):
    """A benchmark policy accepts this unmeasured result without scoring or retrying it."""

    model_config = ConfigDict(extra="forbid")
    reason: Literal["judge_refused"]
    policy: str = Field(min_length=1)


def accepted_evaluation_exclusion(row: Mapping[str, object]) -> EvaluationExclusion | None:
    """Read an explicit exclusion; contradictory score or failure routing is an invalid result."""
    value = row.get("evaluation_exclusion")
    if value is None:
        return None
    exclusion = EvaluationExclusion.model_validate(value)
    if (
        row.get("mask_sample") is not True
        or row.get("evaluation_completed") is not False
        or row.get("reward") != 0.0
        or isinstance(row.get("reward"), bool)
        or row.get("failure_kind") is not None
        or row.get("_ng_failure_class") is not None
        or row.get("judge_failure_cause") != exclusion.reason
    ):
        raise ValueError("An evaluation exclusion must be an unmeasured masked zero with its matching judge cause")
    return exclusion
