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
"""Regression: a crash during /step retires the session, and WebAgent.run() still
returns a masked 0.0 rollout instead of turning /finalize's 404 into HTTP 500."""

from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import orjson
import pytest
from fastapi import HTTPException, Request
from PIL import Image

from nemo_gym.config_types import ModelServerRef, ResourcesServerRef
from nemo_gym.server_utils import ServerClient
from resources_servers.cuagym.app import WebArenaResourcesServer
from resources_servers.cuagym.schemas import (
    WebArenaAgentRunRequest,
    WebArenaResourcesServerConfig,
    WebArenaTaskRow,
)
from responses_api_agents.webarena_agent.app import WebAgent, WebAgentConfig


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color="blue").save(buf, format="PNG")
    return buf.getvalue()


def _task() -> WebArenaTaskRow:
    return WebArenaTaskRow(
        task_id="webarena-test",
        sites=["map"],
        start_urls=["http://example.test"],
        intent="Click.",
        eval={"eval_types": ["string_match"], "reference_answers": {"exact_match": "done"}},
    )


class _CrashingStepActor:
    def __init__(self) -> None:
        self.reset = SimpleNamespace(
            remote=AsyncMock(
                return_value={
                    "task": _task().model_dump(mode="json"),
                    "screenshot": _png(),
                    "tab_context": {"current_tab_id": 0, "tab_count": 1, "tabs": []},
                }
            )
        )
        self.step = SimpleNamespace(remote=AsyncMock(side_effect=RuntimeError("actor died")))


@pytest.mark.asyncio
async def test_step_crash_retires_session_and_agent_masks_instead_of_500() -> None:
    rs_config = WebArenaResourcesServerConfig(
        name="cuagym",
        host="127.0.0.1",
        port=18080,
        entrypoint="app.py",
        num_workers=1,
    )
    server = WebArenaResourcesServer(config=rs_config, server_client=MagicMock(spec=ServerClient))
    actor = _CrashingStepActor()
    retired: list[str] = []
    server._pool = SimpleNamespace(
        checkout=AsyncMock(return_value=actor),
        release=AsyncMock(),
        retire=AsyncMock(side_effect=retired.append),
    )
    rs_app = server.setup_webserver()
    routes = {route.path: route.endpoint for route in rs_app.routes if hasattr(route, "endpoint")}

    model_payload = {
        "id": "resp-1",
        "created_at": 0.0,
        "model": "test-model",
        "object": "response",
        "output": [
            {
                "id": "fc_call-1",
                "type": "function_call",
                "call_id": "call-1",
                "name": "computer",
                "arguments": '{"actions":[{"action":"left_click","coordinate":[0.5,0.5]}]}',
                "status": "completed",
            }
        ],
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
    }

    class _HTTPResponse:
        def __init__(self, status: int, body: bytes) -> None:
            self.status = status
            self.ok = 200 <= status < 300
            self.cookies: dict[str, str] = {}
            self._body = body
            self.content = SimpleNamespace(read=self.read)
            self.request_info = SimpleNamespace(
                url="http://127.0.0.1:18080/finalize",
                method="POST",
                headers={},
                real_url="http://127.0.0.1:18080/finalize",
            )
            self.history = ()

        async def read(self) -> bytes:
            return self._body

        def raise_for_status(self) -> None:
            if not self.ok:
                raise aiohttp.ClientResponseError(self.request_info, self.history, status=self.status, message="err")

    async def fake_post(server_name: str, url_path: str, json: dict | None = None, cookies=None):
        if server_name == "policy_model":
            return _HTTPResponse(200, orjson.dumps(model_payload))
        endpoint = routes[url_path]
        ann = endpoint.__annotations__
        body_cls = next(v for k, v in ann.items() if k not in {"request", "return"})
        if isinstance(body_cls, str):
            import resources_servers.cuagym.schemas as sc

            body_cls = getattr(sc, body_cls)
        req = MagicMock(spec=Request)
        try:
            res = await endpoint(req, body_cls.model_validate(json))
            return _HTTPResponse(200, orjson.dumps(res.model_dump(mode="json")))
        except HTTPException as exc:
            return _HTTPResponse(exc.status_code, orjson.dumps({"detail": exc.detail}))

    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {}
    client.post = AsyncMock(side_effect=fake_post)
    agent = WebAgent(
        config=WebAgentConfig(
            host="127.0.0.1",
            port=18081,
            entrypoint="app.py",
            name="cuagym_agent",
            resources_server=ResourcesServerRef(type="resources_servers", name="cuagym"),
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        ),
        server_client=client,
    )
    run_req = WebArenaAgentRunRequest.model_validate(
        {
            "responses_create_params": {"input": [{"role": "user", "content": "Click."}]},
            "task_payload": _task().model_dump(mode="json"),
        }
    )

    verified = await agent.run(SimpleNamespace(cookies={}), run_req)
    dumped = verified.model_dump(mode="json")

    assert len(retired) == 1
    assert verified.reward == 0.0
    assert dumped["mask_sample"] is True
    assert dumped["failure_kind"] == "webarena:environment_error"
    assert dumped["instance_config"] == {"mask_sample": True}
    assert dumped["webarena_termination_reason"] == "environment_error"
