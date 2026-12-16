# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDPVal tool schemas shared by the resources server and the sandbox runtimes."""

import json
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator


# Tool descriptions and request-model titles reproduce the tool JSON of the certified runs.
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
