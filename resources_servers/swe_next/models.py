# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public request and result models for swe_next."""

from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue

from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
)


class SWENextInstanceRequest(BaseModel):
    """One row of TIGER-Lab/SWE-Next."""

    model_config = ConfigDict(extra="allow")

    instance_id: str
    repo: str = ""
    language: str = "python"
    workdir: str = "/testbed"
    image_ref: str
    base_commit: str = ""
    patch: str = ""
    test_patch: str = ""
    problem_statement: str = ""
    # Carried for provenance only now -- grading uses expected_output_json (see verification.py).
    FAIL_TO_PASS: list[str] = []
    PASS_TO_PASS: list[str] = []
    expected_output_json: str = "{}"


class SWENextSeedSessionRequest(SWENextInstanceRequest, BaseSeedSessionRequest):
    sandbox_spec: dict[str, Any] | None = None


class SWENextSeedSessionResponse(BaseSeedSessionResponse):
    sandbox_handle: str
    workdir: str
    sandbox_descriptor: dict[str, JsonValue]


class SWENextVerifyRequest(SWENextInstanceRequest, BaseVerifyRequest):
    pass


class SWENextVerifyResponse(BaseVerifyResponse):
    evaluation_completed: bool
    resolved: bool
    patch_applied: bool
    instance_id: str
    language: str
    test_results: dict[str, Any] | None
    test_output: str
    error: str | None
    eval_sandbox_start_time_taken: float
    patch_verification_time_taken: float
    # Patch-capture provenance; see resources_servers/swebench/patch_capture.py.
    patch_source: str = "none"
    patch_branch: str | None = None
    patch_commits: int = 0
    worktree_dirty: bool = False
    model_patch_bytes: int = 0
    model_patch: str | None = None
    model_patch_sha256: str = ""
    model_patch: str | None = None
