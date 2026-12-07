# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public request and result models for swe_internal_v1."""

from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue

from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
)


class SweInternalV1InstanceRequest(BaseModel):
    """One row of ``data/swe_internal_v1_training.jsonl``, an internal-v1 SWE task."""

    model_config = ConfigDict(extra="allow")

    instance_id: str
    delivery: str = ""
    language: str = ""
    repo: str = ""
    workdir: str = "/app"
    image_ref: str
    base_commit: str = ""
    solution_commit: str = ""
    patch: str = ""
    test_patch: str = ""
    problem_statement: str = ""
    run_script: str
    parsing_script: str
    test_files: list[str] = []
    test_patch_checkout_cmd: str = ""
    env_exports: list[str] = []
    test_framework: str = ""
    FAIL_TO_PASS: list[str] = []
    PASS_TO_PASS: list[str] = []


class SweInternalV1SeedSessionRequest(SweInternalV1InstanceRequest, BaseSeedSessionRequest):
    sandbox_spec: dict[str, Any] | None = None


class SweInternalV1SeedSessionResponse(BaseSeedSessionResponse):
    sandbox_handle: str
    sandbox_descriptor: dict[str, JsonValue]
    workdir: str


class SweInternalV1VerifyRequest(SweInternalV1InstanceRequest, BaseVerifyRequest):
    pass


class SweInternalV1VerifyResponse(BaseVerifyResponse):
    verification_log_dir: str | None = None
    evaluation_completed: bool
    resolved: bool
    patch_applied: bool
    instance_id: str
    language: str
    test_framework: str
    test_results: dict[str, Any] | None
    test_output: str
    error: str | None
    eval_sandbox_start_time_taken: float
    patch_verification_time_taken: float
    test_patch_failed: bool = False
    # Patch-capture provenance; see resources_servers/swebench/patch_capture.py.
    patch_source: str = "none"
    patch_branch: str | None = None
    patch_commits: int = 0
    worktree_dirty: bool = False
    model_patch_bytes: int = 0
    model_patch: str | None = None
