# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
    # Optional per-replica concurrency cap for local_locks (waits instead of rejecting).
    local_locks_max_sessions_per_site: int | None = Field(default=None, ge=1)
    max_sessions_by_site: dict[str, int] = Field(default_factory=dict)
    # Optional stricter per-replica cap applied only to state-changing writers.
    max_writers_by_site: dict[str, int] = Field(default_factory=dict)
    # Optional multi-replica site URLs (e.g. {"shopping": ["http://127.0.0.1:7770", ...]}).
    site_replicas: dict[str, list[str]] = Field(default_factory=dict)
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
        normalized_limits: dict[str, int] = {}
        for site, limit in self.max_sessions_by_site.items():
            key = str(site).strip().lower()
            if not key or limit < 1:
                raise ValueError("max_sessions_by_site keys must be non-empty and limits must be at least 1")
            normalized_limits[key] = int(limit)
        self.max_sessions_by_site = normalized_limits
        normalized_writer_limits: dict[str, int] = {}
        for site, limit in self.max_writers_by_site.items():
            key = str(site).strip().lower()
            if not key or limit < 1:
                raise ValueError("max_writers_by_site keys must be non-empty and limits must be at least 1")
            normalized_writer_limits[key] = int(limit)
        self.max_writers_by_site = normalized_writer_limits
        normalized_replicas: dict[str, list[str]] = {}
        for site, urls in self.site_replicas.items():
            key = str(site).strip().lower()
            cleaned = [str(url).strip().rstrip("/") for url in urls if str(url).strip()]
            if not key or not cleaned:
                raise ValueError("site_replicas keys and URL lists must be non-empty")
            normalized_replicas[key] = cleaned
        self.site_replicas = normalized_replicas
        return self

    def resolved_artifact_dir(self) -> str:
        return os.path.abspath(os.path.expanduser(self.artifact_dir))

    def auth_token(self) -> str:
        return os.environ.get(self.auth_token_env, "").strip()
