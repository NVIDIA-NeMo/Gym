# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from typing import List

from pydantic import BaseModel, Field, JsonValue

from nemo_gym.server_runtime import BaseVerifyRequest, BaseVerifyResponse
from resources_servers.enterpriseops_gym.verifier import VerifierResult


class GymToolCall(BaseModel):
    tool_name: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class EnterpriseOpsGymVerifyRequest(BaseVerifyRequest):
    task_id: str
    domain: str


class EnterpriseOpsGymVerifyResponse(EnterpriseOpsGymVerifyRequest, BaseVerifyResponse):
    # False when the database rejected a verifier's query: a defect of the task, not a hard task.
    evaluation_completed: bool
    verifier_pass_rate: float
    num_verifiers: int
    num_verifiers_passed: int
    verifier_results: List[VerifierResult]
