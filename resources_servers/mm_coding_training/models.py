# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pydantic import ConfigDict, Field

from nemo_gym.server_runtime import BaseSeedSessionRequest, BaseVerifyRequest, BaseVerifyResponse
from resources_servers.mm_coding_training.task_data import TaskData


class CodingRequest(TaskData, BaseVerifyRequest):
    """Policy response plus separately carried task-owned grading metadata."""

    # The legacy agent forwards routing/index fields alongside the strict task.
    model_config = ConfigDict(extra="allow")
    evaluation_completed: bool = False
    source_artifact: str | None = Field(default=None, repr=False)
    source_sha256: str | None = None
    source_binding_sha256: str | None = None


class CodingSeedRequest(TaskData, BaseSeedSessionRequest):
    """Validate the verifier-owned task at the public episode seed boundary."""


class CodingResponse(TaskData, BaseVerifyResponse):
    """Training reward and component diagnostics, bound to the graded artifacts."""

    model_config = ConfigDict(extra="allow")

    task_id: str
    evaluation_completed: bool = False
    execution: float = 0.0
    task_fidelity: float | None = None
    visual_fidelity: float | None = None
    judge_reason: str | None = None
    answer_sha256: str | None = None
    source_artifact: str | None = Field(default=None, repr=False)
    source_sha256: str | None = None
    source_binding_sha256: str | None = None
    render_sha256: str | None = None
    reference_sha256: str | None = None
