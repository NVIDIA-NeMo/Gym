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
"""Backend-neutral configuration for stateful web resource servers."""

from __future__ import annotations

import os
from typing import Any, Literal

from pydantic import Field, model_validator

from nemo_gym.server_runtime.base_resources_server import BaseResourcesServerConfig
from nemo_gym.web.models import WebBenchmark


class WebResourcesServerConfig(BaseResourcesServerConfig):
    """Configuration shared by stateful visual-browser backends."""

    max_sessions: int = Field(default=1, ge=1)
    artifact_dir: str = "cache/web/artifacts"
    inline_screenshots: bool = True
    max_evidence_screenshots: int = Field(default=3, ge=1, le=20)
    session_ttl_seconds: int = Field(default=3600, ge=60)
    reaper_interval_seconds: int = Field(default=60, ge=5)
    browser_session_provider: dict[str, dict[str, Any]] = Field(default_factory=lambda: {"local_process": {}})
    browser_session_options: dict[str, Any] = Field(default_factory=dict)
    browser_lease_ttl_seconds: int = Field(default=900, ge=60)
    browser_acquire_timeout_seconds: float = Field(default=300.0, gt=0.0)
    browser_release_timeout_seconds: float = Field(default=60.0, gt=0.0)
    browser_heartbeat_interval_seconds: float = Field(default=60.0, ge=5.0)
    browser_heartbeat_timeout_seconds: float = Field(default=30.0, gt=0.0)
    browser_heartbeat_failure_limit: int = Field(default=3, ge=1, le=20)
    require_auth: bool = False
    auth_token_env: str = "VISUAL_BROWSER_RESOURCES_TOKEN"
    site_pool_mode: Literal["unmanaged", "local_locks", "site_limits"] = "unmanaged"
    # site_limits: concurrent sessions allowed per site (task.sites), see SiteConcurrencyLimitPool.
    max_sessions_per_site: int = Field(default=4, ge=1)
    allowed_benchmarks: list[WebBenchmark] = Field(default_factory=lambda: list(WebBenchmark))

    @model_validator(mode="after")
    def validate_stateful_server(self) -> "WebResourcesServerConfig":
        if self.num_workers not in {None, 1}:
            raise ValueError("web sessions are process-local; num_workers must be 1")
        if len(set(self.allowed_benchmarks)) != len(self.allowed_benchmarks):
            raise ValueError("allowed_benchmarks must not contain duplicates")
        if len(self.browser_session_provider) != 1:
            raise ValueError("browser_session_provider must select exactly one provider")
        if self.browser_heartbeat_interval_seconds >= self.browser_lease_ttl_seconds:
            raise ValueError("browser heartbeat interval must be shorter than the provider lease TTL")
        if self.browser_heartbeat_timeout_seconds >= self.browser_lease_ttl_seconds:
            raise ValueError("browser heartbeat timeout must be shorter than the provider lease TTL")
        return self

    def resolved_artifact_dir(self) -> str:
        return os.path.abspath(os.path.expanduser(self.artifact_dir))

    def auth_token(self) -> str:
        return os.environ.get(self.auth_token_env, "").strip()
