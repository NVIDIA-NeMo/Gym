# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BTF-3 open rows: one question, what the verifier scores it with, and the release it was prepared from.

The model never sees these fields: they travel in `verifier_metadata`. The server's seed and verify request models use
`QuestionMetadata` itself, so the schema and the wire cannot drift apart.
"""

from pydantic import BaseModel, ConfigDict, Field


def _metadata(description: str, *consumed_by: str) -> dict:
    return {
        "description": description,
        "json_schema_extra": {"consumed_by": list(consumed_by), "legacy_location": "verifier_metadata"},
    }


class QuestionMetadata(BaseModel):
    """The fields of a row's `verifier_metadata`."""

    model_config = ConfigDict(extra="allow")

    question_id: str = Field(**_metadata("The question's id in the BTF-3 open release.", "verify", "provenance"))
    resolution: float = Field(**_metadata("The question's outcome: 1.0 for YES, 0.0 for NO.", "verify"))
    present_date: str = Field(
        **_metadata("The moment the question was posed (UTC); today's date for the model.", "provenance")
    )
    closed_book: bool = Field(**_metadata("Whether the question is run without the research tools.", "verify"))
    release_index: int = Field(
        **_metadata("The question's position in the release, the bootstrap's order.", "metrics")
    )
    release_questions: int = Field(
        **_metadata("Questions in the release, so a run's missing ones are counted.", "metrics")
    )
    questions_revision: str | None = Field(
        default=None, **_metadata("The questions dataset revision the row was prepared from.", "verify", "provenance")
    )
    corpus_revision: str | None = Field(
        default=None, **_metadata("The corpus dataset revision the row was prepared from.", "verify", "provenance")
    )
    canary: str | None = Field(
        default=None,
        **_metadata("The release's canary line, which its licence asks shared copies to keep.", "provenance"),
    )


class TaskData(QuestionMetadata):
    """A BTF-3 open row's task-owned fields, flat."""

    task_id: str | None = Field(
        default=None,
        description="The question's id, so a run can select questions by it (--task-ids).",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
