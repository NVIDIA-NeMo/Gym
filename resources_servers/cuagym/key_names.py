# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
