# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from contextlib import contextmanager
from http.cookies import SimpleCookie
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient

from environment_servers.single_agent_turn_legacy.app import (
    SingleAgentTurnLegacyEnvironmentServer,
    SingleAgentTurnLegacyEnvironmentServerConfig,
)
from nemo_gym.client import ServerClient
from resources_servers.vs_bench_reference.app import VSBenchReferenceConfig, VSBenchReferenceServer


@contextmanager
def episode_client(agent, *, task_image=None):
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {
        "agent": {"responses_api_agents": {"vs_bench": {}}},
        "sandbox": {"docker": {"create": {"use_init": True}}},
    }
    agent.server_client.global_config_dict = client.global_config_dict
    if task_image is None:
        task_image = os.environ["VS_BENCH_TEST_TASK_IMAGE"]
        author_root, author_python = agent.config.author_root, agent.config.author_python
    else:
        author_root, author_python = None, None
    agent.config.author_root, agent.config.author_python = "/opt/vs-bench/author", "python3"
    resources = VSBenchReferenceServer(
        config=VSBenchReferenceConfig(
            name="resource",
            host="127.0.0.1",
            port=8002,
            entrypoint="",
            author_root=author_root,
            author_python=author_python,
            verifier_image=task_image,
        ),
        server_client=client,
    )
    with (
        TestClient(agent.setup_webserver(), raise_server_exceptions=False) as agent_http,
        TestClient(resources.setup_webserver()) as resource_http,
    ):

        async def post(**kwargs):
            destination = agent_http if kwargs["server_name"] == "agent" else resource_http
            body = kwargs["json"]
            if hasattr(body, "model_dump"):
                body = body.model_dump(mode="json")
            destination.cookies.clear()
            result = destination.post(
                kwargs["url_path"],
                json=body,
                cookies=kwargs.get("cookies"),
                headers=kwargs.get("headers"),
            )
            headers = result.headers
            cookies = SimpleCookie()
            for value in headers.get_list("set-cookie"):
                cookies.load(value)
            return SimpleNamespace(
                ok=result.is_success,
                status=result.status_code,
                headers=headers,
                cookies=cookies,
                read=AsyncMock(return_value=result.content),
                content=SimpleNamespace(read=AsyncMock(return_value=result.content)),
            )

        client.post = AsyncMock(side_effect=post)
        client._resolve_base_url.return_value = "http://testserver"
        environment = SingleAgentTurnLegacyEnvironmentServer(
            config=SingleAgentTurnLegacyEnvironmentServerConfig(
                name="environment",
                host="127.0.0.1",
                port=8081,
                entrypoint="",
                agent_server={"type": "responses_api_agents", "name": "agent"},
                resources_server={"type": "resources_servers", "name": "resource"},
                sandbox_provider="sandbox",
                sandbox_config={"image": task_image, "workdir": "/tmp", "network": "no_network", "ttl_s": 25200},
            ),
            server_client=client,
        )
        with TestClient(environment.setup_webserver()) as environment_http:
            yield environment_http, resources


def run_row(http, row, *, index=0):
    return http.post("/run", json={**row, "_ng_task_index": index, "_ng_rollout_index": 0})
