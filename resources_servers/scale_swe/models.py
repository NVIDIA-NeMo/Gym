# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public request and result models for scale_swe."""

from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue

from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
)


class ScaleSWEInstanceRequest(BaseModel):
    """One row of AweAI-Team/Scale-SWE."""

    model_config = ConfigDict(extra="allow")

    instance_id: str
    repo: str = ""
    language: str = "python"
    workdir: str
    image_url: str
    patch: str = ""
    pre_commands: str = ""
    problem_statement: str = ""
    f2p_patch: str = ""
    f2p_script: str = ""
    # Upstream spells these in caps and JSON-encodes the list; keep both as-received so a row
    # round-trips unchanged.
    FAIL_TO_PASS: str | list[str] = []
    PASS_TO_PASS: str | list[str] = []


class ScaleSWESeedSessionRequest(ScaleSWEInstanceRequest, BaseSeedSessionRequest):
    sandbox_spec: dict[str, Any] | None = None


class ScaleSWESeedSessionResponse(BaseSeedSessionResponse):
    sandbox_handle: str
    sandbox_descriptor: dict[str, JsonValue]


class ScaleSWEVerifyRequest(ScaleSWEInstanceRequest, BaseVerifyRequest):
    pass


class ScaleSWEVerifyResponse(BaseVerifyResponse):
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
    test_patch_failed: bool = False
    # Patch-capture provenance; see resources_servers/swebench/patch_capture.py.
    patch_source: str = "none"
    patch_branch: str | None = None
    patch_commits: int = 0
    worktree_dirty: bool = False
    model_patch_bytes: int = 0
    model_patch: str | None = None
    model_patch_sha256: str = ""
    model_patch: str | None = None
