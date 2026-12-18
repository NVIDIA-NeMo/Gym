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
