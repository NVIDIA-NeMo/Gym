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
"""Task-data schema for the proof_judge server (judge-scored proof generation).

Reward is judge-driven (verifier + optional meta-verifier), so the only task datum is
``problem``. Mirrors ``ProofWithJudgeVerifyRequest`` (app.py), where ``problem`` is optional with
an empty-string default — but note that when ``config.zero_reward_incorrect_groups`` is enabled,
``problem`` doubles as the rollout-group identity key and an empty value raises at verify time.
"""

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    problem: str = Field(
        default="",
        description=(
            "Problem statement; fills the verifier/meta-verifier judge prompts and serves as the grouping key "
            "in zero_reward_incorrect_groups mode (where an empty problem is a hard error)."
        ),
        json_schema_extra={"consumed_by": ["verify"]},
    )
