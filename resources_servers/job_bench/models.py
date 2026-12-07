# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from pydantic import ConfigDict, Field

from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
)
from resources_servers.job_bench.task_data import TaskData


class JobBenchRequest(TaskData, BaseSeedSessionRequest):
    """The row an agent's ``/run`` seeds with."""


class JobBenchSeedResponse(BaseSeedSessionResponse):
    sandbox_handle: str
    sandbox_descriptor: dict[str, Any]


class JobBenchVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    task_id: str
    task_dir: str
    rubrics_file: str
    artifact_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class JobBenchVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    task_id: str
    score: float
    max_score: float
    passed_count: int
    total_count: int
    judge_model: str
    judge_max_completion_tokens: int | None = None
    rubrics: list[dict[str, Any]]
