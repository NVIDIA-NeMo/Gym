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

import json
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from nemo_gym.server_runtime import BaseVerifyRequest, BaseVerifyResponse


FINISH_TOOL_DESCRIPTION = (
    "Signal task completion with a reason. Use when the task is finished or cannot proceed further. "
    "Note that you will need a separate turn to finish."
)


ABANDON_TASK_FINISH_TOOL_DESCRIPTION = (
    "Signal that you do not believe the task can be completed, with a brief reason, instead of submitting "
    "files. Use only when required inputs are missing, a hard dependency is unavailable, or the request is "
    "incoherent. Do not use it to escape difficulty. Note that you will need a separate turn to finish."
)


WEB_SEARCH_TOOL_DESCRIPTION = "Search the web using Tavily. Returns top results with content snippets."


FETCH_WEB_PAGE_TOOL_DESCRIPTION = "Fetch and extract the main content from a web page as markdown."


class FinishRequest(BaseModel):
    """Same shape as stirrup.tools.finish.FinishParams, with ``paths`` coercion."""

    model_config = ConfigDict(title="CoercingFinishParams")

    reason: Annotated[str, Field(description="Reason for finishing.")]
    paths: Annotated[
        list[str],
        Field(description="List of file paths created or modified. Do not include directories, only files."),
    ]

    @field_validator("paths", mode="before")
    @classmethod
    def _coerce_paths(cls, v):
        # Some tool-call parsers deliver the list as a JSON-encoded string or a bare filename.
        if isinstance(v, list):
            return [str(p) for p in v]
        if isinstance(v, str):
            stripped = v.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, list):
                    return [str(p) for p in parsed]
            if stripped:
                return [stripped]
            return []
        return v


class AbandonTaskFinishRequest(BaseModel):
    """Early-exit finish tool: abandon the task without submitting deliverables."""

    model_config = ConfigDict(title="AbandonFinishParams")

    reason: Annotated[str, Field(description="Brief reason the task cannot be completed.")]


class WebSearchRequest(BaseModel):
    model_config = ConfigDict(title="_SearchParams")

    query: Annotated[str, Field(description="Natural language search query.")]


class FetchWebPageRequest(BaseModel):
    model_config = ConfigDict(title="_FetchParams")

    url: Annotated[str, Field(description="Full HTTP or HTTPS URL of the web page to fetch.")]


class GDPValVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(populate_by_name=True)

    task_id: str
    sector: Optional[str] = None
    occupation: Optional[str] = None
    prompt: Optional[str] = None
    rubric_json: Optional[Any] = None
    rubric_pretty: Optional[str] = None
    reference_file_urls: Optional[List[str]] = None
    deliverables_dir: Optional[str] = None
    # Optional per-request filter (comparison mode): judge the eval deliverable
    # only against this subset of the configured ``reference_models``. Unknown
    # ids are ignored; ``None`` (default) judges against every configured
    # reference. Used by the multi-stage ELO driver to select a different set of
    # reference models per judgementstage without reconfiguring the server.
    reference_ids: Optional[List[str]] = None
    # Without a session or ``deliverables_dir``: score the deliverable an earlier rollout of this task repeat
    # persisted, or answer 404 when there is none.
    reuse_cached_deliverable: bool = False
    # Preserve multistage identity through /verify so the incrementally tagged output remains auditable.
    stage_index: Optional[int] = None
    expected_final_stage_index: Optional[int] = None
    expected_stage_row_count: Optional[int] = None
    accepted_stage_row_count: Optional[int] = None
    ng_task_index: Optional[int] = Field(default=None, alias="_ng_task_index", exclude_if=lambda value: value is None)
    ng_rollout_index: Optional[int] = Field(
        default=None, alias="_ng_rollout_index", exclude_if=lambda value: value is None
    )
    ng_attempt_index: Optional[int] = Field(
        default=None, alias="_ng_attempt_index", exclude_if=lambda value: value is None
    )


class GDPValVerifyResponse(GDPValVerifyRequest, BaseVerifyResponse):
    # Underscore-prefixed harness keys (``_ng_failure_class``,
    # ``_ng_failure_terminal``) cannot be declared as pydantic fields, and the
    # default ``extra="ignore"`` drops them silently -- a verify response that
    # tried to stamp a failure class was serialised without it.
    model_config = ConfigDict(extra="allow")

    verify_mode: Literal["rubric", "comparison"] = "rubric"
    judge_response: Optional[Dict[str, Any]] = None
    # Majority-decision flags across all (ref_repeat × trial) judge votes —
    # kept for back-compat with older verify responses (still bool-valued).
    win: Optional[bool] = None
    loss: Optional[bool] = None
    tie: Optional[bool] = None
    # Raw judge vote counts aggregated over every reference (model × repeat ×
    # trial). ``aggregate_metrics`` prefers these so the win rate reflects all
    # comparisons rather than treating each verify call as a single vote.
    total_wins: Optional[int] = None
    total_losses: Optional[int] = None
    total_ties: Optional[int] = None
    # Per-reference-model vote breakdown for multi-reference comparison mode.
    # Maps reference id -> {wins, losses, ties, reference_elo, ref_repeat_count}.
    # ``aggregate_metrics`` uses these to build the per-reference battle table
    # that the anchored Bradley-Terry MLE is fit over.
    per_reference: Optional[Dict[str, Dict[str, Any]]] = None
