# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public session and grading contract for deepswe."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from nemo_gym.core import FailureReport
from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
)


class DeepSWEInstanceRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    task_id: str | None = None
    image: str
    verifier_metadata: dict[str, Any] | None = None


class DeepSWESeedSessionRequest(DeepSWEInstanceRequest, BaseSeedSessionRequest):
    pass


class DeepSWESeedSessionResponse(BaseSeedSessionResponse):
    sandbox_handle: str
    sandbox_descriptor: dict[str, Any]


class DeepSWEVerifyRequest(DeepSWEInstanceRequest, BaseVerifyRequest):
    sandbox_handle: str | None = None
    # A re-verification of a saved result whose verifier produced no verdict: the workspace patch that verifier was
    # given, with its saved sha256. It is verified on a fresh sandbox only when no agent session exists.
    saved_model_patch: str | None = None
    saved_model_patch_sha256: str | None = None
    failure_report: FailureReport | None = None


class DeepSWEVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    failure_report: FailureReport | None = Field(default=None, exclude_if=lambda value: value is None)

    task_id: str
    evaluation_completed: bool
    apply_failed: bool = False
    verifier_exit_code: int | None = None
    verifier_error: str | None = None
    # Set when the tests did not finish within this limit (seconds) on the model's patch, which scores 0.
    verifier_timeout_s: float | None = None

    f2p_total: int = 0
    f2p_passed: int = 0
    p2p_total: int = 0
    p2p_passed: int = 0
    f2p: float = 0.0
    p2p: float = 0.0
    partial: float = 0.0

    model_patch: str | None = None
    model_patch_sha256: str
    model_patch_bytes: int
    log_dir: str
    patch_collection_time_s: float
    sandbox_start_time_s: float
    verification_time_s: float
    # How many verifier attempts ran (0 when the patch was never collected), and why each one before the last
    # produced no verdict (``inconclusive_verification_retries``).
    verification_attempts: int = 0
    inconclusive_attempts: list[str] = Field(default_factory=list)
    # Whether the verified patch is a saved one, re-verified without its agent session.
    replayed_saved_patch: bool = False
