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
import os
import time

from nemo_gym.base_responses_api_agent import BaseResponsesAPIAgentConfig
from nemo_gym.config_types import ModelServerRef
from nemo_gym.openai_utils import NeMoGymResponse, NeMoGymResponseOutputMessage, NeMoGymResponseOutputText


class SampleHarnessConfig(BaseResponsesAPIAgentConfig):
    model_server: ModelServerRef
    answer_prefix: str = ""


class SampleHarness:
    def __init__(self, config, server_client):
        self.config = config
        self.server_client = server_client

    async def responses(self, request, body):
        return NeMoGymResponse(
            id="smoke",
            created_at=int(time.time()),
            model=body.model,
            object="response",
            output=[
                NeMoGymResponseOutputMessage(
                    id="message",
                    content=[
                        NeMoGymResponseOutputText(
                            annotations=[],
                            text=self.config.answer_prefix + os.environ["MOCK_EXA_SEARCH_RESULT"],
                            type="output_text",
                        )
                    ],
                    role="assistant",
                    status="completed",
                    type="message",
                )
            ],
            parallel_tool_calls=False,
            tool_choice="none",
            tools=[],
        )
