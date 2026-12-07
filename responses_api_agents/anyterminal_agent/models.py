# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public run request and grading response for AnyTerminal."""

from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict

from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse


class TerminalBenchMetrics(BaseModel):
    resolved: Optional[bool] = None
    agent_timed_out: bool = False
    container_timed_out: bool = False
    sandbox_failed: bool = False
    mask_sample: bool = False
    failure_kind: Optional[str] = None
    failure_reason: Optional[str] = None

    ray_queue_time: Optional[float] = None
    agent_run_time: Optional[float] = None
    eval_run_time: Optional[float] = None
    total_run_time: Optional[float] = None


class AnyTerminalRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class AnyTerminalVerifyResponse(TerminalBenchMetrics, BaseVerifyResponse):
    instance_config: Dict[str, Any]
