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
"""Identical rendering for sandbox and explicitly enabled development execution."""

_BASH_HEAD_BYTES = 8192
_BASH_TAIL_BYTES = 4096


def _bash_truncate(s: str) -> str:
    if len(s) <= _BASH_HEAD_BYTES + _BASH_TAIL_BYTES + 64:
        return s
    omitted = len(s) - _BASH_HEAD_BYTES - _BASH_TAIL_BYTES
    return (
        f"{s[:_BASH_HEAD_BYTES]}\n"
        f"[...truncated {omitted} bytes; head shown above, tail follows...]\n"
        f"{s[-_BASH_TAIL_BYTES:]}"
    )


def format_shell_output(stdout: str, stderr: str, exit_code: int) -> str:
    """Preserve the read-only tool's historical output, including truncation markers."""
    truncated = (len(stdout) + len(stderr)) > (_BASH_HEAD_BYTES + _BASH_TAIL_BYTES) * 2
    parts = []
    if stdout:
        parts.append(_bash_truncate(stdout))
    if stderr:
        parts.extend(("--- stderr ---", _bash_truncate(stderr)))
    parts.append(f"[exit_code={exit_code}{' truncated' if truncated else ''}]")
    return "\n".join(parts)
