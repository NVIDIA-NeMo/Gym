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
"""Installed interfaces of OpenCode's built-in tools, not executable mappings supplied by task rows."""

import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _catalogue() -> dict:
    return json.loads(Path(__file__).with_name("data").joinpath("opencode_interfaces.json").read_text())


def installed_interfaces(selection: dict[str, str]) -> dict:
    """Resolve selected tool -> interface ID to independent trusted definitions."""
    result = {}
    for tool, identity in selection.items():
        if not isinstance(identity, str) or identity not in _catalogue():
            raise ValueError(f"unknown installed interface for {tool}: {identity!r}")
        item = _catalogue()[identity]
        if item["tool"] != tool:
            raise ValueError(f"interface {identity} belongs to {item['tool']}, not {tool}")
        result[tool] = deepcopy(item) | {"id": identity}
    return result
