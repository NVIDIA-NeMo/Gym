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
"""Built-in tool selections; never executable config."""

from resources_servers.agentic_if.task_variants.catalog import BUILTIN_TOOLS


def configurable_tools(tool_names: dict[str, str] | None) -> frozenset[str]:
    """Omission retains the built-in tools; a mapping selects exactly its installed IDs."""
    builtin = BUILTIN_TOOLS
    if tool_names is None:
        return builtin
    if not set(tool_names) <= builtin:
        raise ValueError(f"unsupported tool for opencode: {sorted(set(tool_names) - builtin)}")
    return frozenset(tool_names)
