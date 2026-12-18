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

"""The config overrides a Python caller passes to planning and serving."""

from collections.abc import Mapping
from typing import Any, Optional

from nemo_gym.config.config_types import ConfigError


def _checked_overrides(overrides: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """The overrides as a dict, refusing a dotted key at any depth.

    Merged as a dict, `"judge.model"` would be one key with a dot in its name, while `++judge.model=x` on the
    command line sets `model` inside `judge`. Refusing it keeps the dict and the command line from disagreeing.
    """
    checked = dict(overrides or {})
    _refuse_dotted_keys(checked)
    return checked


def _refuse_dotted_keys(node: Any) -> None:
    if isinstance(node, Mapping):
        for key, value in node.items():
            if "." in str(key):
                raise ConfigError(f"Override key {key!r} is dotted: nest the keys as dicts instead.")
            _refuse_dotted_keys(value)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _refuse_dotted_keys(item)
