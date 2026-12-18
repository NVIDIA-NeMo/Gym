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
"""Task-data schema for the mrcr server (OpenAI MRCR long-context retrieval).

All four task fields live at the row top level (no ``verifier_metadata``) and all four are
required, mirroring ``MRCRVerifyRequest`` (app.py) which declares them without defaults.
``verify()`` scores with ``expected_answer`` + ``random_string_to_prepend`` (prefix gate then
SequenceMatcher ratio); ``n_needles`` feeds the per-needle subset breakdown in
``compute_metrics``; ``n_tokens`` is wire-required but never read (carried through only).
"""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    expected_answer: str = Field(
        description="Reference answer; graded against the response via SequenceMatcher ratio after prefix strip.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    random_string_to_prepend: str = Field(
        description="Random prefix the response must start with (hard gate: no prefix means reward 0.0).",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    n_needles: int = Field(
        description="Number of needles in the haystack; subset key for per-needle metric breakdowns.",
        json_schema_extra={"consumed_by": ["metrics"]},
    )
    n_tokens: int = Field(
        description="Approximate context length of the task. Wire-required but never read by the server.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
