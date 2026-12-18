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
"""Task-data schema for the proof_jury_judge server: an olympiad problem whose proof the jury grades."""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    problem: str = Field(
        description="Problem statement (LaTeX/markdown); fills the policy prompt and the judge prompt's {problem}.",
        json_schema_extra={"consumed_by": ["prompt", "verify"]},
    )
    task_id: Optional[str] = Field(
        default=None,
        description="Stable upstream task identifier, when the benchmark provides one.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    problem_idx: Optional[str] = Field(
        default=None,
        description="Stable problem identifier (e.g. 'G50').",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    source_dataset: Optional[str] = Field(
        default=None,
        description="URL of the dataset the problem was taken from.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    source_id: Optional[str] = Field(
        default=None,
        description="Problem identifier within the source dataset.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    dataset_license: Optional[str] = Field(
        default=None,
        description="License of the source dataset (e.g. 'CC-BY-4.0').",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    tier: Optional[str] = Field(
        default=None,
        description="Difficulty tier (EASY/MEDIUM/HARD/UNSOLVED); used by compute_metrics for subset breakdowns.",
        json_schema_extra={"consumed_by": ["metrics"]},
    )
