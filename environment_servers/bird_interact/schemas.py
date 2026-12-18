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

"""The tools' arguments and a-Interact's replies, and the per-phase results. The task rows are in ``task_input.py``."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


InteractionMode = Literal["c_interact", "a_interact"]


class NoArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AskArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(description="The question.")


class SQLArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sql: str = Field(description="The SQL query.")


class ColumnMeaningArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table_name: str = Field(description="The table.")
    column_name: str = Field(description="The column.")


class KnowledgeArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    knowledge_name: str = Field(description="The entry's name.")


class ToolObservation(BaseModel):
    """What an a-Interact tool returns to the agent."""

    model_config = ConfigDict(extra="forbid")

    observation: str
    coins_left: float


class PhaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phase: int
    passed: bool
    attempts: int
    reward: float
