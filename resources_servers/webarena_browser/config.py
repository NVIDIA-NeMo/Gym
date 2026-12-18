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
"""Configuration for the WebArena visual-browser resource server."""

from __future__ import annotations

from pydantic import Field

from nemo_gym.web import VisualBrowserDriverConfig, WebBenchmark


class WebArenaBrowserResourcesServerConfig(VisualBrowserDriverConfig):
    """Shared visual-browser mechanics plus WebArena-family site policy."""

    artifact_dir: str = "cache/webarena-browser/artifacts"
    visualwebarena_require_clean_state: bool = False
    visualwebarena_state_root: str | None = None
    allowed_benchmarks: list[WebBenchmark] = Field(
        default_factory=lambda: [WebBenchmark.WEBARENA, WebBenchmark.VISUALWEBARENA]
    )
