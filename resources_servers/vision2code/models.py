# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2026 Vision2Code Authors
# SPDX-License-Identifier: Apache-2.0
# Judge recovery adapted from https://github.com/image2code/vision2code
# Source: vision2code/benchmark/run_benchmark.py; revision 000f2e162dd62fac5637c718e018d7123b3aff1e.
# License: Apache-2.0; see NOTICE.
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from nemo_gym.server_runtime import BaseVerifyRequest, BaseVerifyResponse
from resources_servers.vision2code.prepare import Reference


class RenderResult(BaseModel):
    status: str = "infrastructure_failure"
    diagnostics: dict[str, JsonValue] = Field(default_factory=dict)
    timings: dict[str, float] = Field(default_factory=dict)
    width: int | None = None
    height: int | None = None
    dimension_mismatch: bool | None = None


class Vision2CodeVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    id: str | None = None
    verifier_metadata: Reference
    include_rendered_image: bool = False
    include_pixel_scores: bool = False


class Vision2CodeVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    id: str | None = None
    verifier_metadata: Reference
    rendered_image: str | None = None
    pixel_scores: dict[str, JsonValue] | None = None
    render: RenderResult | None = None
    render_attempts: list[dict[str, JsonValue]] = Field(default_factory=list)
    rubric_result: dict[str, JsonValue] | None = None
    reward_power: float = 2.0
    use_blended_reward: bool = False
    blended_reward_apply_judge_caps: bool = False
    spatial_uncapped_judge_squared: bool = False
    judge_diagnostics: dict[str, JsonValue] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)
    timings: dict[str, float] = Field(default_factory=dict)
