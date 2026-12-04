# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Request and response types for BrowseComp search, page reading and grading."""

import json
from typing import Any, List, Optional

from pydantic import BaseModel, Field, model_validator

from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyRequest, BaseVerifyResponse


class TavilySearchRequest(BaseModel):
    queries: Optional[List[str]] = None  # Make optional to handle missing args gracefully
    # None = fall back to the server's search_max_total_length (30000 unless configured).
    # Kept settable so a programmatic caller or a test can still pin the budget per call.
    max_total_length: Optional[int] = None

    @model_validator(mode="before")
    @classmethod
    def coerce_queries(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        queries = data.get("queries")
        if queries is None:
            return data

        # Case 1: JSON-encoded string → parse it
        if isinstance(queries, str):
            try:
                queries = json.loads(queries)
            except (json.JSONDecodeError, ValueError):
                queries = [queries]

        # Case 2: nested list e.g. [["q1", "q2"]] → flatten one level
        if isinstance(queries, list) and queries and isinstance(queries[0], list):
            queries = [q for sublist in queries for q in sublist if isinstance(q, str)]

        data = dict(data)
        data["queries"] = queries
        return data


class TavilySearchResponse(BaseModel):
    results_string: str


class BrowseRequest(BaseModel):
    urls: List[str]
    goal: Optional[str] = None
    max_total_length: int = 30000

    @model_validator(mode="before")
    @classmethod
    def coerce_urls(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        urls = data.get("urls")
        if urls is None:
            return data

        # Case 1: JSON-encoded string → parse it
        if isinstance(urls, str):
            try:
                urls = json.loads(urls)
            except (json.JSONDecodeError, ValueError):
                urls = [urls]

        # Case 2: nested list e.g. [["q1", "q2"]] → flatten one level
        if isinstance(urls, list) and urls and isinstance(urls[0], list):
            urls = [q for sublist in urls for q in sublist if isinstance(q, str)]

        data = dict(data)
        data["urls"] = urls
        return data


class BrowseResponse(BaseModel):
    results_string: str


class BashCommandRequest(BaseModel):
    keystrokes: Optional[str] = None
    duration: float = 10.0


class BashCommandResponse(BaseModel):
    results_string: str


class TavilySearchRunRequest(BaseRunRequest):
    ground_truth: str
    question: str


class TavilySearchVerifyRequest(TavilySearchRunRequest, BaseVerifyRequest):
    pass


class BrowsecompTaskData(BaseModel):
    """The task fields /verify reads, checked when an Environment Server seeds the session."""

    question: str
    ground_truth: str


class JudgeEvaluation(BaseModel):
    judge_response_create_params: Optional[NeMoGymResponseCreateParamsNonStreaming] = None
    reasoning: str
    extracted_final_answer: str
    reward: float
    judge_response: Optional[NeMoGymResponse] = None


class TavilySearchSingleAsyncTavilyMetrics(BaseModel):
    function: str  # "search" | "browse"
    provider: str = "tavily"  # "tavily" | "exa"
    status: str
    start_time: float
    end_time: float
    time_taken: Optional[float] = None
    # Retry counts for THIS provider request: true 429s exactly (the reference harness
    # parity: status == 429), everything else retryable (500/502/503/504/520)
    # separately — never conflated.
    num_429_retries: int = 0
    num_other_retries: int = 0
    # Per-query search yield. None = not applicable / never reached (a failed call, or a
    # browse record) — deliberately NOT 0, which would read as "the provider had nothing".
    # These separate the three cases the old records conflated: provider returned nothing,
    # the character budget dropped results, and everything asked for came back.
    num_results_offered: Optional[int] = None  # results the provider handed us
    num_results_returned: Optional[int] = None  # results that fit the budget
    num_results_truncated: Optional[int] = None  # offered - returned
    chars_returned: Optional[int] = None  # size of the block handed to the model

    @model_validator(mode="after")
    def compute_time_taken(self):
        self.time_taken = self.end_time - self.start_time
        return self


class TavilySearchMetrics(BaseModel):
    async_tavily_calls: List[TavilySearchSingleAsyncTavilyMetrics] = Field(default_factory=list)


class TavilySearchVerifyResponse(TavilySearchVerifyRequest, BaseVerifyResponse, JudgeEvaluation):
    num_tool_calls: int
    reset_count: int = 0
    metrics: TavilySearchMetrics
    # Top-level ints so Gym's aggregate_other_metrics reports them alongside
    # reward in <split>_metrics.json (nested metrics.* records are not recursed).
    num_provider_429s: int = 0
    num_provider_other_retries: int = 0
    # 1 when the agent stopped at its rollout_timeout_s, so the mean is the share of samples it stopped.
    timed_out: int = 0
