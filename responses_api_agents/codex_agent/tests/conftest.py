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
import sys

import pytest

from responses_api_agents.codex_agent.setup_codex import ensure_node


def pytest_configure(config: pytest.Config) -> None:
    # The sandbox launcher runs on Node; install it before collection so skip guards see it. A failed install
    # fails the run, so the launcher and runner tests never skip silently on Linux.
    if sys.platform == "linux":
        ensure_node()
