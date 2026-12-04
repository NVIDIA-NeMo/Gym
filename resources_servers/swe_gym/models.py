# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public request and result models for swe_gym."""

from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue

from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
)


class SWEGymInstanceRequest(BaseModel):
    """One row of SWE-Gym/SWE-Gym, as written by prepare_swe_gym.py."""

    model_config = ConfigDict(extra="allow")

    instance_id: str
    repo: str
    version: str
    base_commit: str
    patch: str = ""
    test_patch: str = ""
    problem_statement: str = ""
    language: str = "python"
    image_name: str
    # Upstream spells these in caps; keep the dataset's own names so a row round-trips unchanged.
    FAIL_TO_PASS: list[str] | str = []
    PASS_TO_PASS: list[str] | str = []


class SWEGymSeedSessionRequest(SWEGymInstanceRequest, BaseSeedSessionRequest):
    sandbox_spec: dict[str, Any] | None = None


class SWEGymSeedSessionResponse(BaseSeedSessionResponse):
    sandbox_handle: str
    sandbox_descriptor: dict[str, JsonValue]
    workdir: str


class SWEGymVerifyRequest(SWEGymInstanceRequest, BaseVerifyRequest):
    pass


class SWEGymVerifyResponse(BaseVerifyResponse):
    evaluation_completed: bool
    resolved: bool
    patch_applied: bool
    instance_id: str
    # Echoed so per-row sweep outputs can be grouped without re-reading the training jsonl.
    repo: str = ""
    version: str = ""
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
