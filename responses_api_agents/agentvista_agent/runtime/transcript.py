"""Native OpenCode events to Gym typed items. Adapted from SaaS harness 2.1.1."""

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
import json


def response_items(events: list[dict]) -> list[dict]:
    """Translate native CLI events into Gym's typed message/tool transcript."""
    items = []
    for index, event in enumerate(events):
        part = event.get("part") or {}
        event_type = event.get("type")
        if event_type == "text" and part.get("text"):
            items.append(
                {
                    "id": part.get("id", f"msg_{index}"),
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": part["text"], "annotations": []}],
                }
            )
        elif event_type == "reasoning" and part.get("text"):
            items.append(
                {
                    "id": part.get("id", f"reasoning_{index}"),
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": part["text"]}],
                }
            )
        elif event_type == "tool_use":
            state = part.get("state") or {}
            call_id = part.get("callID", f"call_{index}")
            items.append(
                {
                    "type": "function_call",
                    "id": call_id,
                    "call_id": call_id,
                    "name": part.get("tool", "unknown"),
                    "arguments": json.dumps(state.get("input", {})),
                    "status": "completed" if state.get("status") == "completed" else "incomplete",
                }
            )
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": str(state.get("output", state.get("error", ""))),
                }
            )
    return items
