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
"""Standalone Terminus-2 agent server."""

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from responses_api_agents.terminus_2_agent.app import Terminus2Agent, Terminus2AgentConfig

_APP_EXPORTS = {"Terminus2Agent", "Terminus2AgentConfig"}


def __getattr__(name: str) -> object:
    # A model server imports this package to read the harness's assistant-message header
    # (`ServerClient.assistant_message_header`) in its own environment, which has no Harbor; load the app on first use.
    if name in _APP_EXPORTS:
        from responses_api_agents.terminus_2_agent import app

        return getattr(app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Terminus2Agent", "Terminus2AgentConfig"]
