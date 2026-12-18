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
"""Task-data schema for the gdp_pdf server.

All fields currently live inside ``verifier_metadata`` (``GdpPdfVerifyRequest`` in app.py declares
it as a loosely-typed dict), so every field below is annotated ``legacy_location:
verifier_metadata``. ``criteria`` is what ``extract_criteria`` in
``benchmarks/gdp_pdf/prepare.py`` derives from the upstream 30-slot wide rubric; ``verify()``
judges each entry independently. ``document_manifest`` points at a manifest.json (page text +
pre-rendered 150 DPI page images) produced once at prepare time by
``benchmarks/gdp_pdf/prepare.py``'s ``prepare_document()``; ``gdp_pdf_agent``
(``responses_api_agents/gdp_pdf_agent/app.py``) reads it at rollout time -- it is not read by
``verify()`` itself.

The judge is shown the model's response, the task ``prompt``, and one criterion's ``criterion``
text -- never ``type``, ``severity``, ``implicitness``, or ``subjectiveness``. Including the task
prompt is a deliberate deviation from Surge AI's own scorer (surge-ai/gdp-pdf,
``src/gdp_pdf/scorer.py``), which withholds it entirely; it gives the judge context for criteria
that are only meaningful relative to what was actually asked. The rubric metadata fields (type,
severity, implicitness, subjectiveness) are kept for provenance and analysis but never reach the
judge prompt.
"""

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class Criterion(BaseModel):
    model_config = ConfigDict(extra="allow")

    index: int = Field(
        description="1-based slot number in the upstream 30-column wide rubric; traces a verdict back to its source column.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    criterion: str = Field(
        description="The atomic rubric statement graded independently by the judge.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    type: Optional[str] = Field(
        default=None,
        description="'Primary Intent' or 'Dodged Bullet' -- the latter must NOT be committed, not merely "
        "satisfied. Informational only: the judge is not shown this field, matching upstream.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    severity: Optional[str] = Field(
        default=None,
        description="Dealbreaker severity if this criterion is missed; informational only, not read by verify().",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    implicitness: Optional[str] = Field(
        default=None,
        description="Whether the document states this explicitly or requires inference.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    subjectiveness: Optional[str] = Field(
        default=None,
        description="Whether the criterion is objectively checkable or requires judgment.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    failure_mode: Optional[str] = Field(
        default=None,
        description="'Binary' or 'Scalar' scoring intent upstream; gdp_pdf's judge always grades pass/fail.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = Field(
        description="Upstream GDP.pdf task identifier.",
        json_schema_extra={"consumed_by": ["provenance"], "legacy_location": "verifier_metadata"},
    )
    task_response_id: Optional[str] = Field(
        default=None,
        description="Upstream worker-response identifier; echo-only.",
        json_schema_extra={"consumed_by": ["provenance"], "legacy_location": "verifier_metadata"},
    )
    domain: Optional[str] = Field(
        default=None,
        description="One of the ten GDP.pdf professional domains; keys the per-domain metrics breakdown.",
        json_schema_extra={"consumed_by": ["metrics"], "legacy_location": "verifier_metadata"},
    )
    prompt: str = Field(
        description="The task prompt shown to the policy model. Also read by verify() and included "
        "in the judge prompt, giving the judge context for criteria only meaningful relative to "
        "what was actually asked -- a deliberate deviation from upstream's scorer, which withholds it.",
        json_schema_extra={"consumed_by": ["prompt", "verify"], "legacy_location": "verifier_metadata"},
    )
    document_manifest: str = Field(
        description="Path to the document's prepare-time manifest.json (page text + pre-rendered "
        "150 DPI page images), relative to the agent's documents_base_dir. Required for the "
        "single-turn agent; use an empty string for the raw-PDF OpenCode path.",
        json_schema_extra={"consumed_by": ["prompt"], "legacy_location": "verifier_metadata"},
    )
    source_pdf: Optional[str] = Field(
        default=None,
        description="Path to the original source PDF the manifest was rendered from, relative to "
        "documents_base_dir. Required by the OpenCode resources server to seed the sandbox; "
        "optional provenance for the single-turn path.",
        json_schema_extra={"consumed_by": ["seed_session", "provenance"], "legacy_location": "verifier_metadata"},
    )
    criteria: List[Criterion] = Field(
        description="Atomic rubric criteria for this task (3-30), judged independently. An empty "
        "list scores reward=0.0 with missing_rubric=True rather than a vacuous all-pass.",
        json_schema_extra={"consumed_by": ["verify"], "legacy_location": "verifier_metadata"},
    )
