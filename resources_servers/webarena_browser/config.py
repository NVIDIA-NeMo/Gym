# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the WebArena visual-browser resource server."""

from __future__ import annotations

from pydantic import Field

from nemo_gym.web import VisualBrowserDriverConfig, WebBenchmark


class WebArenaBrowserResourcesServerConfig(VisualBrowserDriverConfig):
    """Shared visual-browser mechanics plus WebArena-family site policy."""

    artifact_dir: str = "cache/webarena-browser/artifacts"
    visualwebarena_require_clean_state: bool = False
    visualwebarena_state_root: str | None = None
    # Immediately refuse unroutable external internet hosts on self-hosted Arena
    # sites instead of waiting ~130s per click for OS TCP SYN retries to time out.
    block_external_hosts: bool = True
    allowed_benchmarks: list[WebBenchmark] = Field(
        default_factory=lambda: [WebBenchmark.WEBARENA, WebBenchmark.VISUALWEBARENA]
    )
