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
"""Task-data schema for the BioNeMo-SynClaw server.

Retrosynthesis rows carry their task fields top-level (there is no verifier_metadata).
Required-ness mirrors ``SynClawRunRequest`` (schema.py): ``task_id``, ``target_smiles``,
``system_prompt`` and ``question`` are required on the wire. The row's ``excluded_tools``
adds to the agent's exclusions; ``available_tools`` remains informational.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


TaskBudget = Annotated[int, Field(strict=True, gt=0)] | Literal["inf"]


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str = Field(
        description="BioNeMo-SynClaw task identifier (e.g. 'enamine-0249'); forwarded to the rollout loop for tracing.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    target_smiles: str = Field(
        description=(
            "SMILES of the molecule to synthesize. Passed to tool calls as the target and scored against "
            "the submitted pathway's final product in verify()."
        ),
        json_schema_extra={"consumed_by": ["verify", "prompt"]},
    )
    system_prompt: str = Field(
        description="System prompt text; the agent builds the initial messages from it.",
        json_schema_extra={"consumed_by": ["prompt"]},
    )
    question: str = Field(
        description="User prompt naming the target molecule; the agent builds the initial messages from it.",
        json_schema_extra={"consumed_by": ["prompt"]},
    )
    excluded_tools: list[str] = Field(
        default_factory=list,
        description="Tools hidden from the model for this task, on top of the agent's excluded_tools config.",
        json_schema_extra={"consumed_by": ["prompt", "tools"]},
    )
    available_tools: list[str] | None = Field(
        default=None,
        description=(
            "Tool names derived from the task's excluded_tools by BioNeMo-SynClaw's dataset builder; "
            "informational only."
        ),
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    prompt_fingerprint: str | None = Field(
        None,
        description=(
            "Fingerprint of the BioNeMo-SynClaw prompts the task was built with; a task built with other prompts "
            "is refused. null skips the check."
        ),
        json_schema_extra={"consumed_by": ["prompt"]},
    )
    dataset: str | None = Field(
        None,
        description="Name of the task set the task came from (e.g. 'chembl').",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    source_file: str | None = Field(
        None,
        description="File the target was read from when the task set was built.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    canonical_target_smiles: str | None = Field(
        None,
        description="RDKit canonical form of target_smiles, recorded when the task set was built.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    original_target_smiles: str | None = Field(
        None,
        description="The source target before isotope labels were stripped; set only on targets that had them.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    max_turns: TaskBudget | None = Field(
        None,
        description="Assistant-turn budget, stated in the prompt; 'inf' removes the cap.",
        json_schema_extra={"consumed_by": ["prompt", "policy", "transport"]},
    )
    max_tool_calls: TaskBudget | None = Field(
        None,
        description="Tool-call budget, stated in the prompt; 'inf' removes the cap.",
        json_schema_extra={"consumed_by": ["prompt", "policy", "transport"]},
    )
    max_model_len: TaskBudget | None = Field(
        None,
        description=(
            "Context limit, stated in the prompt; the endpoint must serve at least this. 'inf' leaves it unstated "
            "and enforces the endpoint's limit."
        ),
        json_schema_extra={"consumed_by": ["prompt", "policy", "transport"]},
    )
    max_tokens: TaskBudget | None = Field(
        None,
        description="Per-response output cap including reasoning, stated in the prompt; 'inf' uses remaining context.",
        json_schema_extra={"consumed_by": ["prompt", "policy", "transport"]},
    )
    budget_feedback: bool | None = Field(
        None,
        strict=True,
        description="Include budget progress reminders; enforcement always applies. null inherits the agent setting.",
        json_schema_extra={"consumed_by": ["prompt", "policy", "transport"]},
    )


# The budgets a task's prompt states. Each task sets all four, so the prompt it was built with is the one the agent
# enforces.
TASK_BUDGET_FIELDS = ("max_turns", "max_tool_calls", "max_model_len", "max_tokens")


class SynClawAgentContext(BaseModel):
    """The task fields the BioNeMo-SynClaw agent reads, sent to its agent session as ``agent_context`` values.

    The agent builds the task's rollout policy from them and checks that the row's prompt states its budgets. The
    Resources Server reads its own copy of the task in ``task_data``, so these fields stay on the row as well.
    """

    model_config = ConfigDict(extra="forbid")

    task_id: str
    target_smiles: str
    system_prompt: str
    question: str
    prompt_fingerprint: str | None = None
    excluded_tools: list[str] = Field(default_factory=list)
    max_turns: TaskBudget
    max_tool_calls: TaskBudget
    max_model_len: TaskBudget
    max_tokens: TaskBudget
    budget_feedback: bool | None = Field(None, strict=True)
