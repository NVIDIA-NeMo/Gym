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

from typing import Any, Dict, Literal, Optional

from pydantic import ConfigDict

from nemo_gym.server_runtime import BaseVerifyResponse
from resources_servers.gdpval.models import GDPValVerifyRequest


class AABriefcaseLiteVerifyRequest(GDPValVerifyRequest):
    """GDPVal's request: the task id, the deliverable directory, and the rollout and attempt indices."""


class AABriefcaseLiteVerifyResponse(AABriefcaseLiteVerifyRequest, BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    verify_mode: Literal["binary", "pairwise", "all"]
    judge_response: Optional[Dict[str, Any]] = None
    rubric_passed: int = 0
    rubric_total: int = 0
    pairwise_wins: int = 0
    pairwise_losses: int = 0
    pairwise_ties: int = 0
    # References that were not judged for this task; their votes are absent from the counts above.
    pairwise_references_skipped: int = 0
