# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public request and result models for r2e_gym."""

from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue

from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
)


class R2EGymInstanceRequest(BaseModel):
    """One row of R2E-Gym-Subset, as written by prepare_r2e_gym.py."""

    model_config = ConfigDict(extra="allow")

    instance_id: str
    repo_name: str
    commit_hash: str = ""
    patch: str = ""
    problem_statement: str = ""
    language: str = "python"
    image_name: str
    # The Hub ships this as a JSON string; the prepare script keeps it that way so a row round-trips.
    expected_output_json: str | dict[str, Any] = ""


class R2EGymSeedSessionRequest(R2EGymInstanceRequest, BaseSeedSessionRequest):
    sandbox_spec: dict[str, Any] | None = None


class R2EGymSeedSessionResponse(BaseSeedSessionResponse):
    sandbox_handle: str
    sandbox_descriptor: dict[str, JsonValue]
    workdir: str


class R2EGymVerifyRequest(R2EGymInstanceRequest, BaseVerifyRequest):
    pass


class R2EGymVerifyResponse(BaseVerifyResponse):
    evaluation_completed: bool
    resolved: bool
    patch_applied: bool
    instance_id: str
    # Echoed so per-row sweep outputs can be grouped without re-reading the training jsonl.
    repo_name: str = ""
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
