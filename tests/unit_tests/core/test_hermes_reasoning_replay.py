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

import pytest

from nemo_gym.core.responses_api_types import NeMoGymChatCompletionCreateParamsNonStreaming


@pytest.mark.parametrize("reasoning", [None, "I should inspect the repository first."])
def test_hermes_assistant_history_preserves_reasoning_content(reasoning):
    payload = {
        "model": "policy",
        "messages": [
            {"role": "user", "content": "Fix the bug"},
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": reasoning,
                "tool_calls": [
                    {
                        "id": "inspect",
                        "type": "function",
                        "function": {"name": "terminal", "arguments": '{"command":"pwd"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "inspect", "content": "/app"},
        ],
    }
    params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(payload)
    wire = params.model_dump(mode="json")
    assert wire["messages"][1]["reasoning_content"] == reasoning
    assert wire["messages"][2]["tool_call_id"] == "inspect"
