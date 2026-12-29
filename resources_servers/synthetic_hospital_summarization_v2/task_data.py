# SPDX-FileCopyrightText: Copyright (c) 2026 sparkcpark
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

# Original Synthetic Hospital portions remain under MIT; NVIDIA modifications follow.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Synthetic Hospital source (MIT): https://github.com/sparkcpark/synthetic_hospital/blob/
# 911f34c4ac65a508543c4b3b90c373a0cd16534d/eval/scoring.py (_finding_names).
# Changes: `finding_names` validates string names; `TaskData` omits key_findings_hint and structured_hints so v2
# tasks carry no hint leakage.
"""Task fields shared by Synthetic Hospital summarization v2 preparation, collation, and verification."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


def finding_names(findings: list[Any]) -> list[str]:
    """The names to evaluate: each finding's display name, without entries marked as non-diagnostic."""
    names = []
    for finding in findings or []:
        if isinstance(finding, str):
            cleaned = finding.strip()
            if cleaned:
                names.append(cleaned)
        elif isinstance(finding, dict):
            if finding.get("excluded_nondiagnostic"):
                continue
            name = finding.get("display_name") or finding.get("name") or ""
            if name:
                if not isinstance(name, str):
                    raise ValueError(f"finding name must be a string, got {name!r}")
                cleaned = name.strip()
                if cleaned:
                    names.append(cleaned)
    return names


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    uuid: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    task_id: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    gt_id: int = Field(json_schema_extra={"consumed_by": ["verify", "provenance"]})
    patient_id: int = Field(json_schema_extra={"consumed_by": ["provenance"]})
    split: str | None = Field(default=None, json_schema_extra={"consumed_by": ["provenance"]})
    clinical_question: str = Field(min_length=1, json_schema_extra={"consumed_by": ["prompt"]})
    ehr_text: str = Field(min_length=1, json_schema_extra={"consumed_by": ["verify", "prompt"]})
    must_include_findings: list[Any] = Field(min_length=1, json_schema_extra={"consumed_by": ["verify"]})
    reference_summary: str = Field(json_schema_extra={"consumed_by": ["verify"]})

    @model_validator(mode="after")
    def validate_scored_findings(self) -> "TaskData":
        """The score is a share of the named findings, so a task needs at least one."""
        if not finding_names(self.must_include_findings):
            raise ValueError("must_include_findings holds no finding with a name to score")
        return self
