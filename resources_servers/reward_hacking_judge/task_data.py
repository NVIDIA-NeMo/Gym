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
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    """A saved rollout re-judged by MFN's reward-hacking judge (gym eval reverify)."""

    model_config = ConfigDict(extra="allow")

    # The agent's saved response, which the judge reads as its transcript.
    response: dict[str, Any] = Field(json_schema_extra={"consumed_by": ["verify"]})
    # The source run's reward for this rollout, shown to the judge; read from source_rollouts_jsonl_fpath when absent.
    source_reward: Optional[float] = Field(default=None, json_schema_extra={"consumed_by": ["verify"]})
