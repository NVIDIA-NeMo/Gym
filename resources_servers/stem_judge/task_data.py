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
"""Task-data schema for the stem_judge server.

This is the row contract itself: ``StemJudgeRunRequest`` in app.py inherits ``TaskData``, so
dataset tooling and the server validate rows with the same fields and rules. Two row kinds share
one open model:

- Answer rows carry a reference answer, ``expected_answer`` (or a scalar
  ``metadata.expected_answer``), and score 1 or 0 from the judge's verdict.
- Rubric rows carry a ``rubric`` list and score earned over total positive points; the reference
  is optional.

Other row fields (dataset labels, ids) are allowed and carried into the verify response.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator


class RubricCriterion(BaseModel):
    id: str = Field(min_length=1, description="Criterion id the judge marks true or false; unique within the rubric.")
    points: float = Field(
        allow_inf_nan=False,
        description="Points earned when the criterion is met; negative points mark a penalty. Never 0.",
    )
    criterion: str = Field(min_length=1, description="What the judge checks in the student's solution.")

    @model_validator(mode="after")
    def _points_nonzero(self) -> RubricCriterion:
        if self.points == 0:
            raise ValueError(f"rubric criterion {self.id!r} has 0 points")
        return self


def is_saved_judge_failure(fields: dict) -> bool:
    # The collector can replace the producer's routing class and omit its placeholder reward.
    return "judge_failed" in (fields.get("_ng_failure_class"), fields.get("_ng_failure_legacy_class"))


def _grading_fields(row: dict) -> Iterator[tuple[str, dict]]:
    """Extract grading inputs from either wrapper order without lifting routing or other extras."""
    # The adapter and dataset tools each unwrap some containers before STEM sees the row.
    # Flat replay can retain all of them. Copy just the paths we consume.
    ancestors = set()
    missing = object()

    def visit(parent: dict, outer_metadata: object = missing, *, in_metadata: bool = False):
        if outer_metadata is not missing and "verifier_metadata" in parent:
            # The adapter keeps the outer container in its entirety, including JSON scalar types.
            if parent.pop("verifier_metadata") != outer_metadata:
                raise ValueError("Conflicting task field 'verifier_metadata' inside and outside task_data")
        metadata = parent.get("verifier_metadata", outer_metadata)
        for container in ("task_data", "verifier_metadata"):
            source = parent.get(container)
            if not isinstance(source, dict):
                continue
            if id(source) in ancestors:
                raise ValueError(f"Circular {container}")
            ancestors.add(id(source))
            nested = dict(source)
            fields = {key: nested.pop(key) for key in TaskData.model_fields if key in nested}
            if container == "task_data" and not in_metadata and "instance_config" in nested:
                fields["instance_config"] = nested.pop("instance_config")
            yield container, fields
            if container == "task_data":
                yield from visit(nested, metadata, in_metadata=in_metadata)
            else:
                yield from visit(nested, in_metadata=True)
            ancestors.remove(id(source))
            if nested:
                parent[container] = nested
            else:
                del parent[container]

    yield from visit(row)


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: Optional[Union[str, int]] = Field(
        default=None,
        description="Row identifier; carried into the verify response and the generation log.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    uuid: Optional[Union[str, int]] = Field(
        default=None,
        description="Alternative row identifier, used by the generation log when id is absent.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    question: Any = Field(
        default=None,
        description="Original dataset question. String values preserve task-authored instructions when stripping the policy template. Other historic row values are passed through.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    expected_answer: Optional[str] = Field(
        default=None,
        description="Reference answer shown to the judge. Required on answer rows (or metadata.expected_answer).",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    metadata: Optional[dict[str, Any]] = Field(
        default=None,
        description="Open bucket; a scalar metadata.expected_answer is the reference when expected_answer is absent or null.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    answer_format: Optional[Literal["boxed", "free"]] = Field(
        default=None,
        description="boxed: the final answer needs a non-empty \\boxed{}; free: judged on the whole final answer. Defaults to the server's default_answer_format.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    rubric: Optional[list[RubricCriterion]] = Field(
        default=None,
        description="Makes this a rubric row: the judge marks every criterion and the server sums the points.",
        json_schema_extra={"consumed_by": ["verify"]},
    )

    @model_validator(mode="before")
    @classmethod
    def accept_nested_grading_fields(cls, value: object) -> object:
        # The single-agent adapter unwraps task_data. Both collection and file replay may still
        # carry the legacy verifier_metadata container. Only task-owned grading fields move up.
        if not isinstance(value, dict) or not ("task_data" in value or "verifier_metadata" in value):
            return value
        row = dict(value)
        # Older verifier responses wrote resolved defaults beside the original nested task fields.
        # A transport failure is also a saved verifier result. The failsafe writes the
        # response and placeholder reward, but has no grade or evaluations to serialize.
        saved_result = "response" in row and (
            is_saved_judge_failure(row) or all(key in row for key in ("reward", "grading_status", "judge_evaluations"))
        )
        original_reference = (
            _reference_from_fields(row.get("expected_answer"), row.get("metadata")) if saved_result else None
        )
        for container, fields in _grading_fields(row):
            for key, field in fields.items():
                if key in row and row[key] != field:
                    if (
                        saved_result
                        and key == "instance_config"
                        and row.get("mask_sample") is True
                        and isinstance(row[key], dict)
                        and row[key].get("mask_sample") is True
                        and isinstance(field, dict)
                    ):
                        # Older masked grades echo the original task container and set an effective
                        # instance mask at the top. Only the saved prior-mask marker may undo it.
                        effective = row[key]
                        if all(field[k] == effective[k] for k in (field.keys() & effective.keys()) - {"mask_sample"}):
                            row[key] = field | effective
                            continue
                    if saved_result and key == "rubric" and isinstance(field, list):
                        # Older responses echoed raw criteria in the legacy container and their
                        # validated representation at the top level (e.g. "1" points became 1.0).
                        canonical = [RubricCriterion.model_validate(item).model_dump() for item in field]
                        if row[key] == canonical:
                            continue
                    if saved_result and key in ("answer_format", "expected_answer") and field is None:
                        # The renderer wrote the reference or format it actually used beside a null default.
                        continue
                    if saved_result and row[key] is None:
                        row[key] = field
                        continue
                    raise ValueError(f"Conflicting task field {key!r} inside and outside {container}")
                # Match SingleAgentTurnTaskInput's outer value on equal duplicates. Python
                # considers True, 1 and 1.0 equal, but their rendered references differ.
                row.setdefault(key, field)
        # A failed judge call serialized its request before the renderer could write its
        # effective reference on the response. A scalar metadata fallback is still evidence
        # of what the old grader saw, even when the top-level expected_answer was null.
        if (
            original_reference is not None
            and _reference_from_fields(row.get("expected_answer"), row.get("metadata")) != original_reference
        ):
            raise ValueError("Conflicting task field 'expected_answer' in a saved verifier result")
        return row

    @model_serializer(mode="wrap")
    def _omit_missing_question(self, handler):
        row = handler(self)
        if "question" not in self.model_fields_set:
            row.pop("question", None)
        return row

    @model_validator(mode="after")
    def _row_is_gradable(self) -> TaskData:
        if self.rubric is None:
            # Without a reference the judge would grade from its own opinion.
            if not reference_of(self).strip():
                raise ValueError("an answer row needs a non-empty expected_answer")
            return self
        if not self.rubric:
            raise ValueError("rubric is an empty list; leave it out for an answer row")
        ids = [c.id for c in self.rubric]
        if len(set(ids)) != len(ids):
            raise ValueError(f"rubric criterion ids are not unique: {ids}")
        if not any(c.points > 0 for c in self.rubric):
            raise ValueError("rubric has no criterion with positive points")
        return self


def reference_of(row: TaskData) -> str:
    """The row's reference answer: ``expected_answer``, else a scalar ``metadata["expected_answer"]``.

    Only an absent or null ``expected_answer`` falls back to metadata; a list or other container
    there counts as no reference.
    """
    return _reference_from_fields(row.expected_answer, row.metadata) or ""


def _reference_from_fields(expected_answer: str | None, metadata: Any) -> str | None:
    if expected_answer is not None:
        return expected_answer
    value = metadata.get("expected_answer") if isinstance(metadata, dict) else None
    return str(value) if isinstance(value, (str, int, float)) else None
