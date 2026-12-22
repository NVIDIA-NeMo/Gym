# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/native_reporting.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/native_reporting.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Typed native report submission with evidence validation and actor-visible feedback."""

from __future__ import annotations

import json
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, create_model

from .common import read, write
from .object_journal import build_journal


REPORT_TOOL = "saas_browser_submit_object_report"


class StrictObject(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Snapshot(StrictObject):
    status: Literal["observed", "not_observed"]
    step: Optional[StrictInt]
    timing: Optional[Literal["pre_action", "post_action"]]
    fields: dict[str, Any]


class Identity(StrictObject):
    type: StrictStr
    id: Optional[StrictStr]
    name: Optional[StrictStr]
    url: Optional[StrictStr]
    context: dict[str, Any] = Field(default_factory=dict)


class Operation(StrictObject):
    operation: Literal["create", "read", "update"]
    phase: Literal["setup", "primary"]
    operation_status: Literal["succeeded", "failed", "canceled", "unavailable", "attempted"]
    focus_object: Optional[StrictStr]
    object: Identity
    before: Snapshot
    after: Snapshot
    unobserved_fields: list[str]
    outcome: str
    evidence_kind: Literal["direct_observation", "audit_history"] = "direct_observation"
    audit_events: list[dict[str, Any]] = Field(default_factory=list)


class Report(StrictObject):
    schema_version: Literal["object_evidence_v2"]
    summary: str
    objects: list[Operation]


def is_browser_tool(name):
    return name.startswith("saas_browser_") and name != REPORT_TOOL


def register_report_tool(server, capture):
    context = capture.context
    choices = tuple(context["objects_of_interest"])
    Focus = Literal[choices]
    FocusOperation = create_model("FocusedObjectOperation", __base__=Operation, focus_object=(Optional[Focus], ...))
    FocusReport = create_model("FocusedObjectReport", __base__=Report, objects=(list[FocusOperation], ...))

    async def submit_object_report(report):
        """Submit the final object report AFTER saved-state readback, before finishing.

        phase is primary for the assigned operation (including reads), or setup.
        focus_object is an assigned object CATEGORY STRING, never a boolean.
        Invalid evidence returns correction feedback. Do not perform further app
        actions after a recorded report; resubmit if more app actions are needed.
        This tool records claims and does not admit them as successful training data.
        """
        async with capture.tools.lock:
            value = report.model_dump(exclude_unset=True)
            journal = build_journal(
                capture.root,
                {"agent_output": json.dumps(value)},
                context,
                output_path=capture.root / "report_validation.json",
            )
            path = capture.root / "object_report_attempts.json"
            attempts = read(path) if path.exists() else []
            attempts.append(
                {
                    "report": value,
                    "status": journal["status"],
                    "errors": journal.get("errors", []),
                    "report_error": journal.get("report_error"),
                }
            )
            write(path, attempts)
            if journal["status"] != "recorded":
                return {
                    "recorded": False,
                    "errors": journal.get("errors", []),
                    "report_error": journal.get("report_error"),
                    "instruction": "Correct the report from actual captured evidence; do not invent values or weaken the schema.",
                }
            write(capture.root / "submitted_object_report.json", value)
            return {
                "recorded": True,
                "primary_operation_claimed_succeeded": journal["primary_operation_claimed_succeeded"],
                "admission_status": "independent_review_required",
                "instruction": "Finish with a short factual final response. This is structural recording, not independent success verification.",
            }

    submit_object_report.__annotations__ = {"report": FocusReport, "return": dict}
    server.tool()(submit_object_report)
