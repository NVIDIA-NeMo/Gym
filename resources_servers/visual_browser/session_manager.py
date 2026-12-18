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
"""Session manager for the dedicated WebVoyager visual browser."""

from __future__ import annotations

from functools import partial

from nemo_gym.web import WebActionProfile, WebBenchmark, WebRuntimeProfile, WebSessionManager, WebTask, ensure_chromium
from resources_servers.visual_browser.backend import visual_browser_backend_factory
from resources_servers.visual_browser.config import VisualBrowserResourcesServerConfig


class VisualBrowserSessionManager(WebSessionManager):
    def __init__(self, config: VisualBrowserResourcesServerConfig) -> None:
        super().__init__(
            config,
            backend_factory=visual_browser_backend_factory,
            prepare_runtime=partial(
                ensure_chromium, channel=config.browser_channel, allow_install=config.browser_auto_install
            ),
        )

    def _validate_task(self, task: WebTask) -> None:
        super()._validate_task(task)
        if task.benchmark != WebBenchmark.WEBVOYAGER:
            raise ValueError("visual_browser only accepts benchmark=webvoyager")
        if task.runtime_profile != WebRuntimeProfile.VISUAL_BROWSER:
            raise ValueError("visual_browser requires runtime_profile=visual_browser")
        if task.action_profile != WebActionProfile.COMPUTER_USE:
            raise ValueError("visual_browser requires action_profile=computer_use")
        if task.verifier_profile != "webvoyager_gemini":
            raise ValueError("visual_browser requires verifier_profile=webvoyager_gemini")
