# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task-data schema for the zerobench resources server."""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str | None = Field(
        default=None,
        description="Stable upstream task identifier (zerobench_<question_id> or zerobench_subquestions_<question_id>).",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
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
