# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task-data schema for the regllm server.

``task_type``, ``reference`` and ``citations`` are the fields ``verify()`` reads; they mirror
``RegllmRunRequest`` (app.py). ``record_id`` and ``citation_hashes`` trace a row back to the regllm
record and the exact provision text it was built from; nothing reads them.
"""

from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_type: str = Field(
        description=(
            "regllm task type: 'qa', 'definition', 'compliance_check' or 'comparison'. Only "
            "'compliance_check' rows whose reference opens with Yes or No are scored on the verdict."
        ),
        json_schema_extra={"consumed_by": ["verify"]},
    )
    reference: str = Field(
        description="Reference answer quoting the provision; the reply is scored on recall of its content words.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    citations: List[str] = Field(
        description="Provision ids the reply must name, such as '17 CFR 240.10b-5'.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    record_id: Optional[str] = Field(
        default=None,
        description="Id of the regllm record the row was built from; provenance only.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    citation_hashes: Optional[Dict[str, str]] = Field(
        default=None,
        description="SHA-256 of each cited provision's source text, keyed by citation; provenance only.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
