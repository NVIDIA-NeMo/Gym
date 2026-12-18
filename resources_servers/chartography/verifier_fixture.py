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
"""Service-free chartography checks using a fixed judge reply (``gym env test chartography``)."""

from pathlib import Path
from typing import TYPE_CHECKING, Optional
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from omegaconf import OmegaConf
from starlette.requests import Request

from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.core import NeMoGymChatCompletion, NeMoGymChatCompletionMessage, NeMoGymChoice


if TYPE_CHECKING:
    from resources_servers.chartography.app import (
        ChartographyResourcesServer,
        ChartographyVerifyRequest,
        ChartographyVerifyResponse,
    )

CONFIG_FPATH = Path(__file__).resolve().parent / "configs/chartography.yaml"


def create_chartography_server() -> "ChartographyResourcesServer":
    """Build the verifier from its shipped config without starting the judge model server."""
    from resources_servers.chartography.app import ChartographyConfig, ChartographyResourcesServer

    shipped = OmegaConf.to_container(OmegaConf.load(CONFIG_FPATH), resolve=True)
    values = dict(shipped["chartography"]["resources_servers"]["chartography"])
    config = ChartographyConfig.model_validate({**values, "name": "chartography", "host": "127.0.0.1", "port": 8080})
    return ChartographyResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def verify_http_request(session_id: Optional[str] = None) -> Request:
    """The HTTP request verify() reads its session from, as served with a session cookie (a fresh ID by default)."""
    return Request({"type": "http", "session": {SESSION_ID_KEY: session_id or f"verify-{uuid4().hex}"}})


async def invoke_chartography(
    server: "ChartographyResourcesServer", request: "ChartographyVerifyRequest"
) -> "ChartographyVerifyResponse":
    """Run verification with the judge returning the fixed reply stored in the fixture case."""
    completion = NeMoGymChatCompletion(
        id="fixture_judge",
        created=0,
        model="fixture",
        object="chat.completion",
        choices=[
            NeMoGymChoice(
                index=0,
                finish_reason="stop",
                message=NeMoGymChatCompletionMessage(role="assistant", content=request.fixture_judge_output),
            )
        ],
    )
    reply = MagicMock(status=200)
    reply.read = AsyncMock(return_value=completion.model_dump_json().encode())
    server.server_client.post = AsyncMock(return_value=reply)

    result = await server.verify(verify_http_request(), request)

    # One judge call: the fixed reply always parses.
    assert server.server_client.post.await_count == 1
    return result
