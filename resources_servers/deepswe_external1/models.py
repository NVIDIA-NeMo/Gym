# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public session and grading contract for deepswe_external1."""

from typing import Literal

from pydantic import Field

from nemo_gym.server_runtime import BaseSeedSessionRequest, BaseVerifyRequest
from resources_servers.deepswe.models import DeepSWEVerifyResponse
from resources_servers.deepswe_external1.task_data import TaskData


class DeepsweExternal1SeedSessionRequest(TaskData, BaseSeedSessionRequest):
    pass


class DeepsweExternal1VerifyRequest(TaskData, BaseVerifyRequest):
    sandbox_handle: str | None = None


class DeepsweExternal1VerifyResponse(DeepSWEVerifyResponse):
    validation_mode: Literal["agent", "golden", "null"]
    agent_sandbox_id: str | None = None
    verifier_sandbox_id: str | None = None
    golden_execution_time_s: float = 0.0
    failure_stage: str | None = None
    cleanup_errors: list[str] = Field(default_factory=list)
