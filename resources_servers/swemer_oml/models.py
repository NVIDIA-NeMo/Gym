# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public request and result models for swemer_oml."""

from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue

from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
)


class SwemerOmlInstanceRequest(BaseModel):
    """One row of ``data/swemer_oml_training.jsonl``, a OML SWE-bench Extended task package."""

    model_config = ConfigDict(extra="allow")

    instance_id: str
    delivery: str = ""
    language: str = ""
    repo: str = ""
    workdir: str = "/workspace/repo"
    image_ref: str
    base_commit: str = ""
    patch: str = ""
    test_patch: str = ""
    problem_statement: str = ""
    test_sh: str
    config_json: str
    grade_py: str
    test_framework: str = ""
    FAIL_TO_PASS: list[str] = []
    PASS_TO_PASS: list[str] = []


class SwemerOmlSeedSessionRequest(SwemerOmlInstanceRequest, BaseSeedSessionRequest):
    sandbox_spec: dict[str, Any] | None = None


class SwemerOmlSeedSessionResponse(BaseSeedSessionResponse):
    sandbox_handle: str
    sandbox_descriptor: dict[str, JsonValue]
    workdir: str


class SwemerOmlVerifyRequest(SwemerOmlInstanceRequest, BaseVerifyRequest):
    pass


class SwemerOmlVerifyResponse(BaseVerifyResponse):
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
