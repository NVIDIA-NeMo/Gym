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
"""Key-name normalization for the ``key_press`` action.

pyautogui on X11 drops ``cmd``, ``command``, ``control`` and ``option`` (no X11
binding), so ``["cmd", "t"]`` types a plain "t" instead of opening a new tab,
and ``["ctrl", "A"]`` becomes Ctrl+Shift+A instead of select-all. Normalizing
each key name to lower-case and mapping common modifier/key aliases first keeps
X11 key combinations consistent.
"""

from __future__ import annotations

from collections.abc import Iterable


HARNESS_KEY_ALIASES: dict[str, str] = {
    "cmd": "ctrl",
    "command": "ctrl",
    "control": "ctrl",
    "return": "enter",
    "escape": "esc",
    "option": "alt",
}


def normalize_key_names(keys: Iterable[object]) -> list[str]:
    """Normalize key names for a ``key_press`` action."""
    return [HARNESS_KEY_ALIASES.get(str(key).lower(), str(key).lower()) for key in keys]
