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
"""Restore Gym's reasoning field convention for the unchanged OpenCode client."""

import re

from fastapi import Body, Request

from nemo_gym.core import (
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_models.vllm_model.app import VLLMModel


class AgentVistaOpenCodeModel(VLLMModel):
    ray_enabled = False

    async def chat_completions(self, request: Request, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()):
        response = await super().chat_completions(request, body)
        payload = response.model_dump(exclude_unset=True)
        for choice in payload["choices"]:
            message = choice["message"]
            content = message.get("content")
            match = (
                re.fullmatch(r"<think>\n?(.*?)</think>(.*)", content, re.DOTALL) if isinstance(content, str) else None
            )
            if match:
                reasoning, text = match.groups()
                message.update(reasoning_content=reasoning, reasoning=reasoning, content=text or None)
        return NeMoGymChatCompletion.model_validate(payload)


if __name__ == "__main__":
    AgentVistaOpenCodeModel.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = AgentVistaOpenCodeModel.run_webserver()
