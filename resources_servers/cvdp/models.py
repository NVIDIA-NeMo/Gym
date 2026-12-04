# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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


from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from nemo_gym.server_runtime import BaseResourcesServerConfig, BaseRunRequest, BaseVerifyRequest, BaseVerifyResponse
from resources_servers.cvdp.repository_workspace import RepositoryChanges


class CVDPResourcesServerConfig(BaseResourcesServerConfig):
    resources_name: str | None = None
    oss_sim_image: str = "ghcr.io/hdl/sim/osvb"
    oss_pnr_image: str = Field(default_factory=lambda data: data["oss_sim_image"])
    eda_sim_image: str = ""  # Set to a commercial EDA image (e.g. Cadence Xcelium)
    cocotb_bus_version: str | None = None  # Pin legacy cocotb.runner users in prepared task images.
    container_timeout: int = 600
    num_processes: int = 4  # Max concurrent verifier sandboxes
    inconclusive_verification_retries: int = Field(default=1, ge=0)
    harness_workspace_dir: str = ""  # Optional host directory for per-rollout temp workspaces
    container_workspace: str = "/code"
    container_transfer_dir: str = "/sandbox"
    container_tmp_bind_path: str = ""  # If set, redirect temp into the uploaded per-rollout workspace
    sandbox_provider: str | Dict[str, Any] = Field(default_factory=lambda: {"apptainer": {}})
    sandbox_spec: Dict[str, Any] = Field(default_factory=dict)
    prepared_images: Dict[str, str] = Field(default_factory=dict)
    prepared_image_manifest: str = ""
    prepared_repository_dir: str = ""
    image_overrides: Dict[str, str] = Field(default_factory=dict)


# ----------------------------
# Schemas
# ----------------------------


class CVDPVerifierMetadata(BaseModel):
    task_id: str
    categories: List[str] = []
    difficulty: str = ""
    target_files: List[str] = []  # Empty for code-comprehension categories
    harness_files: Dict[str, Optional[str]] = {}  # Empty for code-comprehension categories
    context_files: Dict[str, str] = {}  # Starting files, including target RTL that the agent must repair
    repository_workspace_sha256: str = ""
    subjective_reference: Optional[str] = None  # Reference answer for code-comprehension categories (6,8,9,10)


class CVDPRunRequest(BaseRunRequest):
    pass


class CVDPVerifyRequest(CVDPRunRequest, BaseVerifyRequest):
    verifier_metadata: Dict[str, Any]
    repository_changes: Optional[RepositoryChanges] = None
    rtl_files: Optional[Dict[str, str]] = (
        None  # files the agent already wrote to disk in the sandbox (agentic flow). When present, these are graded directly instead of re-parsing RTL out of the model's chat text.
    )


class CVDPVerifyResponse(BaseVerifyResponse):
    evaluation_completed: bool = True
    repository_changes: Optional[RepositoryChanges] = Field(default=None, exclude_if=lambda value: value is None)
    task_id: Optional[str] = None
    category: Optional[str] = None  # e.g. "cid003" — for CVDP report
    difficulty: Optional[str] = None  # e.g. "easy" — for CVDP report
    extracted_rtl: Optional[Dict[str, str]] = None
    container_exit_code: Optional[int] = None
    container_stderr: Optional[str] = None
    container_services: Optional[List[Dict]] = None  # per-service results: [{"service", "exit_code", "stderr"}]
    execution_time: Optional[float] = None  # total harness wall time in seconds
    parse_failed: bool = False  # True when model produced output but RTL extraction failed
    bleu_score: Optional[float] = None  # BLEU score for code-comprehension categories
    rouge_score: Optional[float] = None  # ROUGE score for code-comprehension categories
