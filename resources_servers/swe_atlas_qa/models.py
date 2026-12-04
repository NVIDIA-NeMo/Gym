# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from nemo_gym.server_runtime import BaseRunRequest, BaseSeedSessionResponse, BaseVerifyRequest, BaseVerifyResponse


class SWEAtlasQARequest(BaseRunRequest):
    task_id: str


class SWEAtlasQASeedSessionResponse(BaseSeedSessionResponse):
    resources_session_id: str
    sandbox_descriptor: dict[str, Any]


class SWEAtlasQAVerifyRequest(SWEAtlasQARequest, BaseVerifyRequest):
    pass


class SWEAtlasQAVerifyResponse(BaseVerifyResponse):
    task_id: str
    evaluation_completed: bool
    answer: str | None = None
    agg_score: float = 0.0
    num_rubrics: int = 0
    num_scored: int = 0
    num_unscored: int = 0
    num_passed: int = 0
    all_rubrics_scored: bool = False
