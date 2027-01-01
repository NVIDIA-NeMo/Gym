# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task fields shared by CodiEsp ICD-10 diagnosis coding preparation, collation, and verification."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, model_validator


ICD10_DIAGNOSIS_PATTERN = re.compile(r"^[A-Z][0-9][0-9A-Z](?:\.?[0-9A-Z]{1,4})?$")


def normalize_icd10_code(raw: str) -> str | None:
    """Return canonical uppercase dotted ICD-10-CM code, or ``None`` when malformed.

    Both dotted (``E11.9``, ``S22.49XA``) and dotless (``e119``, ``s2249xa``) spellings map to one canonical form
    (``E11.9``, ``S22.49XA``; 3-character categories like ``R69`` stay dotless), matching CodiEsp-D annotations and
    Health Pulse code-set equivalence.
    """
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().upper()
    if cleaned.endswith("."):
        cleaned = cleaned[:-1]
    if not cleaned or not ICD10_DIAGNOSIS_PATTERN.fullmatch(cleaned):
        return None
    compact = cleaned.replace(".", "")
    if len(compact) == 3:
        return compact
    return f"{compact[:3]}.{compact[3:]}"


def normalized_gold_codes(codes: list[str]) -> list[str]:
    """Deduplicated canonical ICD-10 diagnosis codes in first-seen order; raises on malformed gold entries."""
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in codes:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"expected_codes entry must be a non-empty string, got {raw!r}")
        canonical = normalize_icd10_code(raw)
        if canonical is None:
            raise ValueError(f"expected_codes entry is not a valid ICD-10 diagnosis code: {raw!r}")
        if canonical not in seen:
            seen.add(canonical)
            normalized.append(canonical)
    return normalized


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    uuid: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    task_id: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    case_id: str = Field(min_length=1, json_schema_extra={"consumed_by": ["verify", "provenance"]})
    split: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    language: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    clinical_case: str = Field(min_length=1, json_schema_extra={"consumed_by": ["prompt"]})
    expected_codes: list[str] = Field(min_length=1, json_schema_extra={"consumed_by": ["verify"]})

    @model_validator(mode="after")
    def validate_expected_codes(self) -> "TaskData":
        """Every CodiEsp-D case carries at least one valid ICD-10 diagnosis code."""
        if not self.case_id.strip():
            raise ValueError("case_id must not be blank")
        if not self.clinical_case.strip():
            raise ValueError("clinical_case must not be blank")
        if not normalized_gold_codes(self.expected_codes):
            raise ValueError("expected_codes holds no valid ICD-10 diagnosis code")
        return self
