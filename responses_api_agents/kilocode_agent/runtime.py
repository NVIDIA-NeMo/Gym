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

"""Bundled runtime files staged into Kilo sessions."""

from pathlib import Path

# Kilo shares OpenCode's correlation hook; keep this cross-agent dependency explicit.
from responses_api_agents.opencode_agent.runtime import (
    ASSISTANT_MESSAGE_PLUGIN_SOURCE as ASSISTANT_MESSAGE_PLUGIN_SOURCE,
)


RUNTIME_INSTALLER_SOURCE = Path(__file__).with_name("install_kilo_runtime.sh")
RUNTIME_INSTALLER_FILE = RUNTIME_INSTALLER_SOURCE.name
TASK_ENVIRONMENT_PLUGIN_SOURCE = Path(__file__).with_name("task_environment.mjs")
TASK_ENVIRONMENT_PLUGIN_FILE = TASK_ENVIRONMENT_PLUGIN_SOURCE.name
# Kilo's task-environment module imports the shared hook as an ES module.
ASSISTANT_MESSAGE_PLUGIN_FILE = ASSISTANT_MESSAGE_PLUGIN_SOURCE.with_suffix(".mjs").name
