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
"""Actual executor measurements, separate from model-visible frozen fixtures."""

from time import perf_counter, time


def tool_observation(
    call: dict,
    result: str,
    kind: str,
    state,
    started_at: float,
    started_monotonic: float,
    *,
    conversation_id: str = "parent",
) -> dict:
    failed = kind in {"fixture_gap", "invalid_call", "file_error"}
    exit_code = state.readonly.last_status if kind == "readonly_tool_result" and state.readonly is not None else None
    failed = failed or (exit_code is not None and exit_code != 0)
    return {
        "conversation_id": conversation_id,
        "tool_call_id": call["id"],
        "function": call["function"],
        "kind": kind,
        "result": result,
        "started_at": started_at,
        "completed_at": max(started_at, time()),
        "duration_ms": (perf_counter() - started_monotonic) * 1000,
        "status": "failed" if failed else "completed",
        "error_type": (f"tool_exit_{exit_code}" if exit_code else kind) if failed else None,
    }
