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
"""Task-data schema for the example_session_state_mgmt (stateful counter) server.

Ground truth is split across the session lifecycle: ``initial_count`` seeds the per-session
counter (consumed by /seed_session), and ``expected_count`` is what verify() compares the
server-side counter against. Both are required top-level row fields on the wire.
"""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    initial_count: int = Field(
        description="Counter value the session starts from (consumed at seed_session time).",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    expected_count: int = Field(
        description="Counter value the session must reach for reward 1.0.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
