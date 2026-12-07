# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pydantic import ConfigDict, Field

from nemo_gym.server_runtime import BaseSeedSessionRequest, BaseVerifyRequest, BaseVerifyResponse
from resources_servers.toolathlon_verified.task_data import TaskData


ToolathlonTask = TaskData


class ToolathlonSeedRequest(BaseSeedSessionRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: ToolathlonTask


class ToolathlonVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")

    verifier_metadata: ToolathlonTask


class ToolathlonVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    evaluation_completed: bool
    agent_status: str | None = None
    evaluation_pass: bool | None = None
    evaluation_details: str | None = None
    tool_calls: int = 0
    account_errors: list[str] = Field(default_factory=list)
    setup_s: float = 0
    elapsed_s: float = 0
