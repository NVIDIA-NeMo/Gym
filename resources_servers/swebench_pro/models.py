# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Public request and response models for SWE-bench Pro task and verification sessions."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
)


class SWEBenchProInstanceRequest(BaseModel):
    """One row from ScaleAI/SWE-bench_Pro plus pinned evaluator assets."""

    model_config = ConfigDict(extra="allow")

    repo: str
    instance_id: str
    base_commit: str
    patch: str
    test_patch: str = ""
    problem_statement: str
    requirements: str = ""
    interface: str = ""
    repo_language: str = ""
    fail_to_pass: str | list[str]
    pass_to_pass: str | list[str]
    issue_specificity: str = ""
    issue_categories: str = ""
    before_repo_set_cmd: str = ""
    selected_test_files_to_run: str | list[str]
    dockerhub_tag: str
    image_digest: str = ""
    run_script: str
    parser_script: str
    base_dockerfile: str = ""
    instance_dockerfile: str = ""
    subset: str = "pro"
    split: str = "test"


class SWEBenchProSeedSessionRequest(SWEBenchProInstanceRequest, BaseSeedSessionRequest):
    sandbox_spec: dict[str, Any] | None = None


class SWEBenchProSeedSessionResponse(BaseSeedSessionResponse):
    sandbox_handle: str
    workdir: str = "/app"
    sandbox_descriptor: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)
    image_provenance: dict[str, Any] = Field(default_factory=dict)


class SWEBenchProVerifyRequest(SWEBenchProInstanceRequest, BaseVerifyRequest):
    pass


class SWEBenchProVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(serialize_by_alias=True)

    verification_attempts: int | None = Field(default=None, exclude_if=lambda value: value is None)
    image_provenance: dict[str, Any] = Field(default_factory=dict)
    evaluation_completed: bool
    eval_timed_out: bool = False
    resolved: bool
    patch_applied: bool
    eval_sandbox_start_time_taken: float
    patch_verification_time_taken: float
    instance_id: str
    model_patch: str | None
    test_results: dict[str, Any] | None
    test_output: str
    error: str | None
    log_dir: str
    # Lifecycle facts of the sandbox that produced this grade; the agent attaches it as a verifier SandboxObservation.
    verifier_sandbox_observation: dict[str, Any] | None = None
    verifier_sandbox_observations: list[dict[str, Any] | None] | None = None


class SWEBenchProV2InstanceRequest(SWEBenchProInstanceRequest):
    docker_image: str
    image_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    test_sh: str
    test_config: str


class SWEBenchProV2SeedSessionRequest(SWEBenchProV2InstanceRequest, SWEBenchProSeedSessionRequest):
    pass


class SWEBenchProV2VerifyRequest(SWEBenchProV2InstanceRequest, SWEBenchProVerifyRequest):
    pass
