# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public run request and grading response for AnySwe."""

from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict

from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse


class SWEBenchMetrics(BaseModel):
    resolved: Optional[bool] = None
    patch_exists: Optional[bool] = None
    model_patch: Optional[str] = None

    agent_timed_out: Optional[bool] = None
    agent_error_kind: Optional[str] = None
    eval_timed_out: Optional[bool] = None
    error_kind: Optional[str] = None
    mask_sample: Optional[bool] = None
    failure_kind: Optional[str] = None
    failure_reason: Optional[str] = None

    agent_run_time: Optional[float] = None


class AnySweRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class AnySweVerifyResponse(SWEBenchMetrics, BaseVerifyResponse):
    instance_config: Dict[str, Any]

    # `SWEBenchMetrics` declares `mask_sample` too, to parse the metrics file where the key
    # may be absent, and it wins the MRO. Restate the contract field so a consumer reading
    # this response's schema sees the contract's type, default and description.
    mask_sample: bool = BaseVerifyResponse.model_fields["mask_sample"]
    # The same holds for the failure fields `SWEBenchMetrics` declares to parse the metrics file.
    failure_kind: Optional[str] = BaseVerifyResponse.model_fields["failure_kind"]
    failure_reason: Optional[str] = BaseVerifyResponse.model_fields["failure_reason"]
