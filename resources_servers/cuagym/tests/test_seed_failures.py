# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A task setup error and an unavailable browser must stay distinguishable across both HTTP hops."""

import asyncio
import json
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import pytest
import uvicorn
from omegaconf import OmegaConf
from ray.exceptions import RayTaskError

from nemo_gym.client import ServerClient, raise_for_status
from nemo_gym.core import FailureHeader
from resources_servers.cuagym.app import CuaGymResourcesServer
from resources_servers.cuagym.browser_worker import CuaGymBrowserWorker
from resources_servers.cuagym.hub_apps import APP_DIRS
from resources_servers.cuagym.schemas import CUAGYM_EVAL_STUB, CuaGymResourcesServerConfig
from responses_api_agents.webarena_agent.app import WebAgent, WebAgentConfig, _seed_failure


async def _failed_run(initial_setup: str | None) -> aiohttp.ClientResponseError:
    config = CuaGymResourcesServerConfig(name="cuagym", host="127.0.0.1", port=8080, entrypoint="app.py")
    client = ServerClient(head_server_config=config, global_config_dict=OmegaConf.create({}))
    resources = CuaGymResourcesServer(config=config, server_client=client)
    browser = AsyncMock()
    browser.new_context.side_effect = ConnectionRefusedError("browser unavailable")

    def reset(task: dict) -> None:
        # Exercise the worker's actual setup subprocess, without starting Chromium or a Ray cluster.
        worker = object.__new__(CuaGymBrowserWorker.__ray_metadata__.modified_class)
        worker.config = config
        worker.close_episode = Mock()
        worker.browser = browser
        with asyncio.Runner() as runner:
            worker.loop = runner.get_loop()
            try:
                worker.reset(task)
            except RuntimeError as exc:
                raise RayTaskError("reset", "traceback", exc).as_instanceof_cause() from exc

    actor = SimpleNamespace(reset=SimpleNamespace(remote=lambda task: asyncio.to_thread(reset, task)))
    resources._pool = SimpleNamespace(checkout=AsyncMock(return_value=actor), retire=AsyncMock())
    agent = WebAgent(
        config=WebAgentConfig(
            name="web",
            host="127.0.0.1",
            port=8081,
            entrypoint="app.py",
            resources_server={"type": "resources_servers", "name": "cuagym"},
            model_server={"type": "responses_api_models", "name": "policy"},
        ),
        server_client=client,
    )
    body = {
        "responses_create_params": {"input": [{"role": "user", "content": "Click."}]},
        "task_payload": {
            "task_id": "seed-test",
            "sites": [APP_DIRS[0]],
            "start_urls": [],
            "intent": "Click.",
            "eval": CUAGYM_EVAL_STUB,
            "cuagym": {
                "bundle_id": "seed-test",
                "app_dir": APP_DIRS[0],
                "initial_setup": initial_setup,
                "eval_reward_code": "print('REWARD: 0')",
            },
        },
    }

    # Serve both FastAPI apps on loopback so the real ServerClient, aiohttp exception
    # representation and FastAPI serialization decide which fields reach /run.
    app = agent.setup_webserver()
    app.mount("/resources", resources.setup_webserver())
    server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_config=None, access_log=False, ws="none"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        client._server_base_urls.update(web=url, cuagym=f"{url}/resources")
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(10), aiohttp.ClientSession() as session:
                while not server.started:
                    await asyncio.sleep(0.01)
                with patch("nemo_gym.client.http_client.get_global_aiohttp_client", return_value=session):
                    reply = await client.post("web", "/run", json=body)
                    with pytest.raises(aiohttp.ClientResponseError) as error:
                        await raise_for_status(reply)
        finally:
            server.should_exit = True
            await serving

    resources._pool.retire.assert_awaited_once()
    assert not resources._sessions
    assert browser.new_context.await_count == int(initial_setup is None)
    return error.value


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup", "code", "inner_status"),
    [
        ("print('connection refused'); raise SystemExit(17)", "webarena_initial_setup_failed", 422),
        (None, "webarena_seed_unavailable", 500),
    ],
)
async def test_seed_failure_reason_survives_run(setup: str | None, code: str, inner_status: int) -> None:
    error = await _failed_run(setup)
    assert error.status == 422
    assert json.loads(error.response_content)["detail"] == {
        "code": code,
        "message": f"WebArena seed failed: status={inner_status}",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup", "kind", "status"),
    [
        ("print('connection refused'); raise SystemExit(17)", "cuagym:initial_setup_failed", 422),
        (None, "cuagym:seed_unavailable", 500),
    ],
)
async def test_seed_failure_uses_shared_report(setup: str | None, kind: str, status: int) -> None:
    error = await _failed_run(setup)
    report = FailureHeader.decode(error.headers)
    assert report is not None
    assert not report.omitted
    assert report.failure_id is not None
    event = report.events[report.failure_id]
    assert event.boundary == "resources_server"
    assert event.failure_kind == kind
    assert event.stage == "seed"
    assert event.operation == "seed_session"
    assert event.http_status == status
    assert "connection refused" not in event.failure_reason
    assert "connection refused" not in report.model_dump_json()
    assert "x-ng-webarena-seed-failure" not in error.headers


@pytest.mark.parametrize("headers", [None, {}, {FailureHeader.NAME: "not-json"}])
def test_seed_failure_without_shared_event_is_unclassified(headers: dict[str, str] | None) -> None:
    error = aiohttp.ClientResponseError(Mock(), (), status=500, headers=headers)
    assert _seed_failure(error) is None
