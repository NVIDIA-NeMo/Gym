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

"""Scripted Messages responses, including deliberately absent usage."""

from nemo_gym.core import NeMoGymResponse
from nemo_gym.models import AnthropicConverter


def messages_response(
    model: str,
    response_id: str,
    output: list[dict],
    *,
    usage: bool,
    index: int,
    input_tokens: int | None = None,
    output_tokens: int = 8,
) -> dict:
    response = AnthropicConverter().responses_to_anthropic_response(
        NeMoGymResponse(
            id=response_id,
            created_at=1,
            model=model,
            object="response",
            output=output,
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        ),
        model=model,
    )
    # Prescribed provider usage is test data, including its deliberate absence.
    if usage:
        response["usage"] = {
            "input_tokens": 20 + index if input_tokens is None else input_tokens,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": 3,
            "cache_creation_input_tokens": 2,
        }
    else:
        response.pop("usage", None)
    return response
