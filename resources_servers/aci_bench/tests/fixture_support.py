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

"""Offline fixtures: script only the judges' HTTP replies, exercising the real verifier."""

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from nemo_gym.client import ServerClient
from resources_servers.aci_bench.app import AciBenchResourcesServer, AciBenchResourcesServerConfig
from resources_servers.aci_bench.verification import CRITERIA


JUDGE_NAMES = ("aci_bench_judge_gpt", "aci_bench_judge_llama", "aci_bench_judge_claude")


def make_server(**overrides: Any) -> AciBenchResourcesServer:
    settings: dict[str, Any] = {
        "judges": [{"type": "responses_api_models", "name": name} for name in JUDGE_NAMES],
        "judge_chat_completion_params": {"messages": [], "temperature": 0.0, "max_tokens": 4096},
    } | overrides
    config = AciBenchResourcesServerConfig(
        host="127.0.0.1", port=11000, entrypoint="app.py", name="aci_bench", **settings
    )
    return AciBenchResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def judge_http_reply(text: str, *, completion_id: str = "fixture-judgement", model: str = "scripted") -> MagicMock:
    """A judge model server's HTTP reply carrying one chat completion."""
    body = json.dumps(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        }
    ).encode()
    reply = MagicMock(ok=True, status=200)
    reply.read = AsyncMock(return_value=body)
    reply.content.read = AsyncMock(return_value=body)
    return reply


def fixture_server() -> AciBenchResourcesServer:
    """A server whose judges rate the answer "fixture correct" 5 on every criterion and anything else 1."""
    server = make_server()

    async def post(**request: Any) -> MagicMock:
        prompt = request["json"].messages[0]["content"]
        score = 5 if "<response>\nfixture correct\n</response>" in prompt else 1
        ratings = {criterion: {"score": score, "explanation": "Scripted judge"} for criterion in CRITERIA}
        return judge_http_reply(json.dumps(ratings))

    server.server_client.post = AsyncMock(side_effect=post)
    return server
