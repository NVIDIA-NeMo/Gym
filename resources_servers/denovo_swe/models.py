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
"""Public session and grading contract for denovo_swe."""

from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue

from nemo_gym.server_runtime import (
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
)


class DeNovoSWEInstanceRequest(BaseModel):
    """One row of AweAI-Team/DeNovoSWE."""

    model_config = ConfigDict(extra="allow")

    instance_id: str
    repo: str = ""
    github_url: str = ""
    language: str = "python"
    workdir: str
    image_ref: str
    base_commit: str
    patch: str = ""
    test_patch: str = ""
    document: str = ""
    problem_statement: str = ""
    pypi_name: str = ""
    import_names: list[str] = []
    passed_ptp: list[str] = []
    failed_ptp: list[str] = []
    test_binary_archive_b64: str = ""
    expected_coverage_percent: float = 0.0


class DeNovoSWESeedSessionRequest(DeNovoSWEInstanceRequest, BaseSeedSessionRequest):
    sandbox_spec: dict[str, Any] | None = None


class DeNovoSWESeedSessionResponse(BaseSeedSessionResponse):
    sandbox_handle: str
    sandbox_descriptor: dict[str, JsonValue]


class DeNovoSWEVerifyRequest(DeNovoSWEInstanceRequest, BaseVerifyRequest):
    pass


class DeNovoSWEVerifyResponse(BaseVerifyResponse):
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
