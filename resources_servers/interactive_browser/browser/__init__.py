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
"""Browser backends for the interactive-browser environment."""

from .base import (
    BrowserBackend,
    BrowserSessionError,
    BrowserSessionHandle,
    BrowserSessionProvider,
    BrowserSessionSpec,
    Element,
    Observation,
)
from .local_playwright import LocalPlaywrightBackend
from .page import PlaywrightConnectedBackend, PlaywrightPageDriver
from .registry import (
    create_backend,
    create_session_provider,
    list_backends,
    list_session_providers,
    register_backend,
    register_session_provider,
)
from .remote_cdp import RemoteCDPBackend, StaticCDPProvider


__all__ = [
    "BrowserBackend",
    "BrowserSessionError",
    "BrowserSessionHandle",
    "BrowserSessionProvider",
    "BrowserSessionSpec",
    "Element",
    "LocalPlaywrightBackend",
    "Observation",
    "PlaywrightConnectedBackend",
    "PlaywrightPageDriver",
    "RemoteCDPBackend",
    "StaticCDPProvider",
    "create_backend",
    "create_session_provider",
    "list_backends",
    "list_session_providers",
    "register_backend",
    "register_session_provider",
]
