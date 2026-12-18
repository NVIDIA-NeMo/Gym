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
"""Task-data and verifier-metadata schemas for the zerobench resources server.

``ZerobenchVerifierMetadata`` is the shared contract validated inside ``verifier_metadata`` on
``ZerobenchVerifyRequest`` (imported by ``app.py``). ``TaskData`` extends it with the top-level
``task_id`` field so dataset validation and runtime verification share one declaration and set of
constraints.
"""

from pydantic import BaseModel, ConfigDict, Field


class ZerobenchVerifierMetadata(BaseModel):
    """Verifier metadata carried inside ``verifier_metadata`` on each ZeroBench row/request."""

    model_config = ConfigDict(extra="allow")

    question_id: str = Field(
        min_length=1,
        description="Upstream ZeroBench question_id ('1'..'100' for main, '<parent>_<sub>' for subquestions).",
        json_schema_extra={"consumed_by": ["provenance", "metrics"], "legacy_location": "verifier_metadata"},
    )
    question: str = Field(
        min_length=1,
        description="Raw upstream question_text without the appended answer-format instruction.",
        json_schema_extra={"consumed_by": ["prompt", "provenance"], "legacy_location": "verifier_metadata"},
    )
    answer: str = Field(
        min_length=1,
        description="Upstream reference question_answer used for exact-match verification (never shown to policy).",
        json_schema_extra={"consumed_by": ["verify"], "legacy_location": "verifier_metadata"},
    )
    split: str = Field(
        default="zerobench",
        min_length=1,
        description="Source split name ('zerobench' or 'zerobench_subquestions').",
        json_schema_extra={"consumed_by": ["provenance"], "legacy_location": "verifier_metadata"},
    )
    parent_question_id: str | None = Field(
        default=None,
        description="Parent main question ID ('1'..'100'); equals question_id on main split and prefix before '_' on subquestions.",
        json_schema_extra={"consumed_by": ["metrics", "provenance"], "legacy_location": "verifier_metadata"},
    )
    num_images: int | None = Field(
        default=None,
        ge=1,
        description="Number of images attached to the question.",
        json_schema_extra={"consumed_by": ["provenance"], "legacy_location": "verifier_metadata"},
    )
    dataset_revision: str | None = Field(
        default=None,
        description="Pinned Hugging Face dataset revision commit SHA.",
        json_schema_extra={"consumed_by": ["provenance"], "legacy_location": "verifier_metadata"},
    )


class TaskData(ZerobenchVerifierMetadata):
    """Prepared ZeroBench task row fields: verifier metadata plus top-level ``task_id``."""

    task_id: str | None = Field(
        default=None,
        description="Stable upstream task identifier (zerobench_<question_id> or zerobench_subquestions_<question_id>).",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
