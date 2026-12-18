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
"""Gym dataset rows for BioNeMo-SynClaw tasks.

This module renders prompts with BioNeMo-SynClaw, so it runs in the Resources Server's environment, unlike the
dependency-light ``task_data`` schemas.
"""

from typing import Any

from synclaw.rollout.policy import (
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_MAX_TURNS,
    RolloutPolicyConfig,
    task_budget_config,
)
from synclaw.rollout.prompts import build_initial_messages

from resources_servers.synclaw.task_data import SynClawAgentContext


# BioNeMo-SynClaw's own defaults, for a task that leaves a budget unset.
DEFAULT_BUDGETS = {
    "max_turns": DEFAULT_MAX_TURNS,
    "max_tool_calls": DEFAULT_MAX_TOOL_CALLS,
    "max_model_len": DEFAULT_MAX_MODEL_LEN,
    "max_tokens": DEFAULT_MAX_TOKENS,
}


def dataset_row(task: dict[str, Any], *, agent_name: str) -> dict[str, Any]:
    """The Gym dataset row for one task from ``synclaw make-taskset``, routed to the agent ``agent_name``.

    A budget the task leaves unset takes BioNeMo-SynClaw's default, and the row records all four. The row's model input
    is the prompt that states them; the agent enforces the same budgets and refuses a row whose prompt does not match.
    The row keeps the task's fields for the Resources Server and copies the ones the agent reads into its
    ``agent_context``.
    """
    task = task | {name: value for name, value in DEFAULT_BUDGETS.items() if task.get(name) is None}
    values = {name: task[name] for name in SynClawAgentContext.model_fields if task.get(name) is not None}
    SynClawAgentContext.model_validate(values)
    # The prompt states the task's own budgets. An unstated ('inf') context is left out of it, so the limit standing
    # in for it here, BioNeMo-SynClaw's default, does not reach the prompt; the agent enforces the endpoint's.
    context = task["max_model_len"]
    base = RolloutPolicyConfig(max_model_len=context if isinstance(context, int) else DEFAULT_MAX_MODEL_LEN)
    config = task_budget_config(task, base)
    prompt = build_initial_messages(task=task, config=config)
    return {
        **task,
        "responses_create_params": {"input": [{"type": "message", **message} for message in prompt]},
        "agent_ref": {"type": "responses_api_agents", "name": agent_name},
        "agent_context": {"agent": {"values": values}},
    }
