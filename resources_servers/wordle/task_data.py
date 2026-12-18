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
from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    custom_target: str = Field(
        description="Secret word for the game. reset() rejects rows without a valid one.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    word_length: int = Field(
        default=5,
        description="Word length. Only 5-letter words are in the word lists.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    max_turns: int = Field(
        default=6,
        description="Number of guesses allowed.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
