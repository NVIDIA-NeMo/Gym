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
"""Dependency-light schema for geobenchx_synth dataset rows (written by catalog.dataset_row)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class TaskData(BaseModel):
    """Row fields that the verifier reads, plus the task's place in the split."""

    model_config = ConfigDict(extra="allow")

    task_id: str
    activity: Literal["geobenchx_synth"]
    template: str
    task_kind: Literal["solve", "reject", "control"]
    state: str
    county: str | None
    split: Literal["train", "heldout"]
    answers: list[float]
    rel_tol: float
    abs_tol: float
