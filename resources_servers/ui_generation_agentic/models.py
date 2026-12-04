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

from pydantic import ConfigDict, Field

from nemo_gym.server_runtime import BaseMultiRewardVerifyResponse, BaseSeedSessionRequest, BaseVerifyRequest
from resources_servers.ui_generation_agentic.task_data import UiGenTaskFields


class UiGenTask(UiGenTaskFields, BaseSeedSessionRequest):
    """The task fields this server reads from ``task_data`` at seed (other fields are ignored)."""

    model_config = ConfigDict(extra="ignore")


class UiGenVerifyRequest(UiGenTaskFields, BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")


class UiGenVerifyResponse(BaseMultiRewardVerifyResponse):
    model_config = ConfigDict(extra="allow")

    build_passed: bool = False
    build_exit_code: Optional[int] = None
    build_seconds: float = 0.0
    build_log_tail: str = ""
    final_code: Optional[str] = None
    final_code_sha256: Optional[str] = None
    tamper_detected: bool = False
    tamper_details: list[str] = Field(default_factory=list)
    judge_quality: Optional[int] = None
    judge_prompt_adherence: Optional[int] = None
    judge_verdict: Optional[dict[str, Any]] = None
    judge_reasoning: Optional[str] = None
    guard_mode: str = ""
    agent_network_mode: str = ""
    egress_enforcement: str = ""
    failure_reason: Optional[str] = None
    agent_stop_reason: Optional[str] = None
