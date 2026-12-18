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
# Adapted from core/inputs.py, Apache-2.0, revision ed9b49432de0b9c0ef3cadcb242f121edfc5acb4.
# https://github.com/gaoypeng/3dcodebench/blob/ed9b49432de0b9c0ef3cadcb242f121edfc5acb4/core/inputs.py
"""Published image instruction and Blender submission extraction for single-turn evaluation."""

import ast
import re


IMAGE_TASK_USER_TEXT = (
    "Reconstruct the object shown in the following reference image(s) as a "
    "Blender 5.0 Python script. Treat all images as views of the SAME object."
)


_FENCE_LINE_RE = re.compile(r"^\s*```(?:python|py)?\s*$")


def strip_code_fence(text: str) -> str:
    """Sanitize a model response into runnable Python.

    Always drops standalone ``` / ```python / ```py fence lines. If the
    surrounding text still doesn't parse, search for the smallest pair
    of (head, tail) line trims that yields a parseable Python block —
    this catches prose preambles ("This script generates...") and
    postambles ("Hope this helps!") that the model adds despite the
    system prompt's "no prose" rule. Falls back to fence-stripped text
    if no trim parses (caller should detect and retry).
    """
    lines = [ln for ln in text.splitlines() if not _FENCE_LINE_RE.match(ln)]
    end_nl = text.endswith("\n")
    n = len(lines)

    def _emit(s):
        s = s.lstrip("\n")
        if end_nl and not s.endswith("\n"):
            s += "\n"
        return s

    base = "\n".join(lines)
    try:
        ast.parse(base)
        return _emit(base)
    except SyntaxError:
        pass

    # Search (skip_head, skip_tail) pairs by ascending total trim. Cap
    # the search depth at min(n, 60) lines on each side to keep this
    # bounded for pathological outputs.
    cap = min(n, 60)
    for total in range(1, 2 * cap + 1):
        for skip_head in range(min(total, cap) + 1):
            skip_tail = total - skip_head
            if skip_tail > cap or skip_head + skip_tail > n:
                continue
            stop = n - skip_tail if skip_tail else n
            candidate = "\n".join(lines[skip_head:stop])
            if not candidate.strip():
                continue
            try:
                ast.parse(candidate)
                return _emit(candidate)
            except SyntaxError:
                continue
    return _emit(base)
