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
"""Task-data schema for the math_with_judge server.

Family parent for the library-judge math servers: math_with_autograder, physics_judge, polymath,
ugphysics_judge, and finance_sec_search all inherit or mirror this two-field core on the wire
(``LibraryJudgeMathRunRequest`` at app.py:54: ``question`` + ``expected_answer``, both required).
verify() runs math-verify symbolically against ``expected_answer`` first, then falls back to an
Arena-Hard-style bidirectional judge whose prompt is filled from ``question`` and
``expected_answer``. Rows carry both fields at the top level; no ``verifier_metadata`` bucket.
"""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    question: str = Field(
        description="The math problem statement; fills the judge prompt on a symbolic-check miss.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    expected_answer: str = Field(
        description=(
            "Ground-truth answer, often LaTeX wrapped in \\(...\\) or $...$ (delimiters are stripped "
            "before math-verify); also fills the judge prompt."
        ),
        json_schema_extra={"consumed_by": ["verify"]},
    )
    task_id: Optional[str] = Field(
        default=None,
        description="Stable upstream task identifier, when the benchmark provides one.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
