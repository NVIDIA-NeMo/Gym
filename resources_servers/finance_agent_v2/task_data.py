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
"""Task-data schema for the finance_agent_v2 server.

Rubric-judged finance research rows with all task fields at the top level (no ``verifier_metadata``).
Required-ness mirrors ``FinanceAgentV2RunRequest``/``FinanceAgentV2VerifyRequest`` (app.py:217/228):
``question`` defaults to '' and ``expected_answer``/``rubric`` are Optional to support unlabeled dry
runs (no rubric -> unscoreable dry run, not an error). Scoring reads only ``rubric``; the judge
question is re-extracted from ``responses_create_params.input`` and the model answer from the last
``submit_final_result`` tool call. ``question_type`` and ``expert_time_mins`` exist in the committed
data but are UNDECLARED on the wire model (which is not ``extra="allow"``), so today Pydantic's
default ``extra="ignore"`` silently drops them at the verify boundary — they are declared here as
Optional provenance so the dataset columns stop being invisible to tooling.

FrontierFinance rows carry ``rubrics`` (a list) and ``as_of_date`` instead of ``rubric``; their
fields are in ``FrontierFinanceTaskFields``.
"""

from datetime import date
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FrontierFinanceRubric(BaseModel):
    rubric_id: int
    rubric_text: str
    must_have: bool = False
    rubric_type: Optional[str] = None
    rubric_subtype: Optional[str] = None
    data_source_type: Optional[str] = None
    data_source_subtype: Optional[str] = None
    data_source_detailed: List[str] = Field(default_factory=list)


class AsOfDateField(BaseModel):
    """Also a base of the server's seed request, so the seed validates the date the same way."""

    # Tool date caps compare strings, so only the dashed form orders correctly.
    as_of_date: Optional[str] = Field(
        default=None,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="YYYY-MM-DD date the query is answered as of. Caps dated tool calls and, with the "
        "FrontierFinance grader, is passed to the judges. Null leaves tool dates uncapped.",
        json_schema_extra={"consumed_by": ["verify"]},
    )

    @field_validator("as_of_date")
    @classmethod
    def _check_calendar_date(cls, value: Optional[str]) -> Optional[str]:
        if value is not None:
            date.fromisoformat(value)
        return value


class FrontierFinanceTaskFields(AsOfDateField):
    """FrontierFinance row fields. Also a base of the server's run request, so both share one definition."""

    query_id: str = Field(default="", json_schema_extra={"consumed_by": ["verify", "metrics"]})
    use_cases: List[str] = Field(default_factory=list, json_schema_extra={"consumed_by": ["metrics"]})
    capabilities: List[str] = Field(default_factory=list, json_schema_extra={"consumed_by": ["provenance"]})
    rubrics: List[FrontierFinanceRubric] = Field(
        default_factory=list,
        description="FrontierFinance binary grading criteria, scored by the FrontierFinance grader. An empty "
        "list masks the sample under that grader.",
        json_schema_extra={"consumed_by": ["verify", "metrics"]},
    )


class TaskData(FrontierFinanceTaskFields):
    model_config = ConfigDict(extra="allow")

    question: str = Field(
        default="",
        description=(
            "Finance research question; typed on the wire and echoed into the verify response. The Finance "
            "Agent v2 judge re-extracts the question from the last user message in "
            "responses_create_params.input; the FrontierFinance grader passes this field to its judges."
        ),
        json_schema_extra={"consumed_by": ["provenance", "verify"]},
    )
    expected_answer: Optional[str] = Field(
        default=None,
        description=(
            "Expert reference answer ('A complete answer must establish...'); echoed into the verify "
            "response only, never fed to the judge (the rubric is the scoring input)."
        ),
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    rubric: Optional[str] = Field(
        default=None,
        description=(
            "The scoring input: a JSON-encoded string (stays str on the wire) of rubric criterion entries, "
            "each {'criteria': str, 'operator': str, optional 'modifiers': {'severity': ..., 'category': "
            "'must_pass'}}. Parsed defensively by _parse_rubric (app.py:670); None/empty/unparsable means an "
            "unscoreable dry run."
        ),
        json_schema_extra={"consumed_by": ["verify"]},
    )
    question_type: Optional[str] = Field(
        default=None,
        description=(
            "Question category (e.g. 'General Qualitative Analysis'). In the committed data but undeclared "
            "on the wire model, so it is silently dropped at request validation today and never reaches "
            "verify() or the rollout echo."
        ),
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    expert_time_mins: Optional[int] = Field(
        default=None,
        description=(
            "Estimated expert completion time in minutes. In the committed data but undeclared on the wire "
            "model, so it is silently dropped at request validation today."
        ),
        json_schema_extra={"consumed_by": ["provenance"]},
    )
