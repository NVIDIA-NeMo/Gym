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
"""The task rows of the ClusterGym resources server: which scenario to play, and the text the model reads first."""

from typing import Any, Literal

from clustergym.benchmark import V2_CONFIG
from clustergym.env import SPLIT_SIZES
from clustergym.llm.briefing import first_message
from clustergym.llm.formats import Format
from clustergym.llm.prompt import system_message
from clustergym.llm.tools import tool_definitions
from pydantic import BaseModel, Field


SPLIT = "train"


class TaskData(BaseModel):
    """One scenario of ClusterGym's train split. The server derives its seed, which no row or reply carries."""

    level: Literal["easy", "medium", "hard"] = Field(description="Difficulty, which the prompt also names.")
    position: int = Field(ge=0, lt=SPLIT_SIZES[SPLIT], description="Place of the scenario in the train split.")


def task_row(task: TaskData) -> dict[str, Any]:
    """The task with ClusterGym's own rules, first message and tools, in Responses API form."""
    return {
        "task_id": f"{task.level}-{task.position}",
        **task.model_dump(),
        "responses_create_params": {
            "input": [dict(system_message(Format.EVENTS, v2=True)), dict(first_message(task.level, V2_CONFIG))],
            # Not strict: `wait` has an optional argument, and a strict schema must require every argument.
            "tools": [{"type": "function", **tool["function"], "strict": False} for tool in tool_definitions(v2=True)],
        },
    }
