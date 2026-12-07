# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import sys
import tarfile
import time
from pathlib import Path
from unittest.mock import MagicMock

from aiohttp import ClientSession, web
from fastapi import Request
from fastapi.testclient import TestClient
from pytest import fixture, mark, raises

from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymEasyInputMessage, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.sandbox import AsyncSandbox, SandboxEndpoint, SandboxSpec
from responses_api_agents.harness_exa_search.agent_runner import start_model_relay
from responses_api_agents.harness_exa_search.app import (
    HarnessExaSearchAgent,
    HarnessExaSearchConfig,
    _pump_model_relay,
)


@fixture
async def search_sandbox(tmp_path):
    async with AsyncSandbox({"local": {}}, SandboxSpec(image="test", workdir=str(tmp_path))) as sandbox:
        await sandbox.start()
        yield sandbox


async def test_model_relay_round_trip(unused_tcp_port_factory) -> None:
    relay_port = unused_tcp_port_factory()
    upstream_port = unused_tcp_port_factory()
    observed = {}

    async def upstream(request: web.Request) -> web.Response:
        observed.update(path=request.raw_path, body=await request.read(), header=request.headers["x-test"])
        return web.Response(status=201, body=b"model response", headers={"x-upstream": "yes"})

    upstream_app = web.Application()
    upstream_app.router.add_route("*", "/{path:.*}", upstream)
    upstream_runner = web.AppRunner(upstream_app)
    await upstream_runner.setup()
    await web.TCPSite(upstream_runner, "127.0.0.1", upstream_port).start()
    relay_runner = await start_model_relay(relay_port)
    pump = asyncio.create_task(
        _pump_model_relay(
            SandboxEndpoint(endpoint=f"http://127.0.0.1:{relay_port}"),
            f"http://127.0.0.1:{upstream_port}/ng-rollout/example",
        )
    )
    try:
        async with ClientSession() as session:
            async with session.post(
                f"http://127.0.0.1:{relay_port}/v1/messages?stream=true",
                headers={"x-test": "kept"},
                data=b"model request",
            ) as response:
                assert response.status == 201
                assert response.headers["x-upstream"] == "yes"
                assert await response.read() == b"model response"
        assert observed == {
            "path": "/ng-rollout/example/v1/messages?stream=true",
            "body": b"model request",
            "header": "kept",
        }
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
        await relay_runner.cleanup()
        await upstream_runner.cleanup()


@mark.parametrize("task_index", [0, 1])
@mark.parametrize("setup_fails", [False, True])
async def test_smoke_rollout_runs_harness_through_sandbox_api(
    search_sandbox, monkeypatch, task_index: int, setup_fails: bool
) -> None:
    lines = (Path(__file__).parents[3] / "resources_servers/deepsearchqa/data/example.jsonl").read_text().splitlines()
    task = json.loads(lines[task_index])
    monkeypatch.setattr(
        "responses_api_agents.harness_exa_search.app.resolve_agent",
        lambda _: (
            "responses_api_agents.harness_exa_search.tests.sample_harness",
            "SampleHarness",
            "SampleHarnessConfig",
        ),
    )
    monkeypatch.setenv("MOCK_EXA_SEARCH_RESULT", task["answer"])
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {"policy_model": {"responses_api_models": {"model": {}}}}
    client._build_server_base_url.return_value = "http://model"
    config = HarnessExaSearchConfig(
        host="0.0.0.0",
        port=0,
        entrypoint="app.py",
        name="test",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        agent="sample",
        agent_kwargs={"answer_prefix": "forwarded:"},
        setup_command="exit 7" if setup_fails else "true",
        python=sys.executable,
        exa_api_key="temporary-test-key",
    )
    agent = HarnessExaSearchAgent(config=config, server_client=client)
    if setup_fails:
        with raises(RuntimeError, match="sandbox dependency setup failed"):
            await agent._run_in_sandbox(
                search_sandbox,
                Request({"type": "http", "path": "/v1/responses", "path_params": {}, "headers": []}),
                NeMoGymResponseCreateParamsNonStreaming(input=[], model="model"),
            )
        return
    result = await agent._run_in_sandbox(
        search_sandbox,
        Request({"type": "http", "path": "/v1/responses", "path_params": {}, "headers": []}),
        NeMoGymResponseCreateParamsNonStreaming(
            input=[NeMoGymEasyInputMessage(role="user", content=task["problem"])], model="model"
        ),
    )
    assert result.output[0].content[0].text == "forwarded:" + task["answer"]
    assert result.model_dump()["object"] == "response"
    diagnostics = json.loads(result.metadata["agent_run"])
    assert diagnostics["agent_class"] == "SampleHarness"
    assert diagnostics["runner_status"] == "returned"
    assert diagnostics["runner_duration_ms"] >= 0
    assert "temporary-test-key" not in config.model_dump_json()


async def test_smoke_rollout_uses_prebuilt_runtime(search_sandbox, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "responses_api_agents.harness_exa_search.app.resolve_agent",
        lambda _: (
            "responses_api_agents.harness_exa_search.tests.sample_harness",
            "SampleHarness",
            "SampleHarnessConfig",
        ),
    )
    monkeypatch.setenv("MOCK_EXA_SEARCH_RESULT", "Say hello")
    deps = tmp_path / "deps" / "bin"
    deps.mkdir(parents=True)
    python = deps / "python"
    python.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    python.chmod(0o755)
    archive = tmp_path / "runtime.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(deps.parent, arcname=".")

    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {"policy_model": {"responses_api_models": {"model": {}}}}
    client._build_server_base_url.return_value = "http://model"
    config = HarnessExaSearchConfig(
        host="0.0.0.0",
        port=0,
        entrypoint="app.py",
        name="test",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        agent="sample",
        runtime_archive=archive,
    )
    agent = HarnessExaSearchAgent(config=config, server_client=client)
    result = await agent._run_in_sandbox(
        search_sandbox,
        Request({"type": "http", "path": "/v1/responses", "path_params": {}, "headers": []}),
        NeMoGymResponseCreateParamsNonStreaming(
            input=[NeMoGymEasyInputMessage(role="user", content="Say hello")], model="model"
        ),
    )
    assert result.output[0].content[0].text == "Say hello"


def _hung_harness_agent(monkeypatch, tmp_path: Path, **overrides) -> HarnessExaSearchAgent:
    """An agent whose harness command sleeps for 30 s, standing in for a harness that never returns."""
    monkeypatch.setattr(
        "responses_api_agents.harness_exa_search.app.resolve_agent",
        lambda _: (
            "responses_api_agents.harness_exa_search.tests.sample_harness",
            "SampleHarness",
            "SampleHarnessConfig",
        ),
    )
    monkeypatch.setenv("MOCK_EXA_SEARCH_RESULT", "unused")
    hung = tmp_path / "hung_python"
    hung.write_text("#!/bin/sh\nexec sleep 30\n")
    hung.chmod(0o755)
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {"policy_model": {"responses_api_models": {"model": {}}}}
    client._build_server_base_url.return_value = "http://model"
    config = HarnessExaSearchConfig(
        host="0.0.0.0",
        port=0,
        entrypoint="app.py",
        name="test",
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        agent="sample",
        python=str(hung),
        **overrides,
    )
    return HarnessExaSearchAgent(config=config, server_client=client)


async def test_a_harness_that_outlasts_the_runner_timeout_fails_the_rollout(
    search_sandbox, monkeypatch, tmp_path: Path
) -> None:
    agent = _hung_harness_agent(monkeypatch, tmp_path, runner_timeout_seconds=1)

    started = time.monotonic()
    with raises(RuntimeError, match="sandboxed harness failed"):
        await agent._run_in_sandbox(
            search_sandbox,
            Request({"type": "http", "path": "/v1/responses", "path_params": {}, "headers": []}),
            NeMoGymResponseCreateParamsNonStreaming(input=[], model="model"),
        )

    assert time.monotonic() - started < 15  # the harness sleeps for 30 s


def test_the_runner_has_no_time_limit_unless_one_is_configured() -> None:
    assert HarnessExaSearchConfig.model_fields["runner_timeout_seconds"].default is None
    with raises(ValueError):
        HarnessExaSearchConfig(
            host="0.0.0.0",
            port=0,
            entrypoint="app.py",
            name="test",
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
            agent="sample",
            runner_timeout_seconds=0,
        )


def test_upstream_model_url_carries_the_rollout_prefix_and_the_current_span(monkeypatch) -> None:
    from types import SimpleNamespace

    segment = "/ng-trace/00-" + "a" * 32 + "-" + "b" * 16 + "-01"
    monkeypatch.setattr("responses_api_agents.harness_exa_search.app.trace_context_path_segment", lambda: segment)
    monkeypatch.setattr(
        "responses_api_agents.harness_exa_search.app.resolve_agent",
        lambda _: (
            "responses_api_agents.harness_exa_search.tests.sample_harness",
            "SampleHarness",
            "SampleHarnessConfig",
        ),
    )
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {"policy_model": {"responses_api_models": {"model": {}}}}
    client._build_server_base_url.return_value = "http://model"

    def agent(**overrides):
        config = HarnessExaSearchConfig(
            host="0.0.0.0",
            port=0,
            entrypoint="app.py",
            name="test",
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
            agent="sample",
            **overrides,
        )
        return HarnessExaSearchAgent(config=config, server_client=client)

    prefixed = SimpleNamespace(
        path_params={"rollout_id": "3-0"}, url=SimpleNamespace(path="/ng-rollout/3-0/v1/responses")
    )
    plain = SimpleNamespace(path_params={}, url=SimpleNamespace(path="/v1/responses"))
    assert agent()._upstream_model_url(prefixed) == f"http://model/ng-rollout/3-0{segment}"
    assert agent()._upstream_model_url(plain) == f"http://model{segment}"
    assert agent(sandbox_model_base_url="http://gateway:9000/")._upstream_model_url(prefixed) == (
        f"http://gateway:9000/ng-rollout/3-0{segment}"
    )


def test_search_session_requires_a_sandbox_and_reuses_the_grant_on_retry(monkeypatch, tmp_path):
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from nemo_gym.core import NeMoGymResponse

    agent = _hung_harness_agent(monkeypatch, tmp_path)
    grants = []

    @asynccontextmanager
    async def connection():
        yield object()

    async def connect(access, *, named_configs):
        grants.append(access.connection.descriptor)
        return connection()

    run = AsyncMock(
        return_value=NeMoGymResponse(
            id="search",
            created_at=0,
            model="sample",
            output=[],
            object="response",
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        )
    )
    monkeypatch.setattr("responses_api_agents.harness_exa_search.app.borrow", connect)
    monkeypatch.setattr(HarnessExaSearchAgent, "_run_in_sandbox", run)
    seed = {
        "agent_session_id": "search",
        "episode_id": {"rollout_id": "research", "attempt": 1},
        "task_id": {"taskset": "test", "task_id": "one"},
    }
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=seed).status_code == 422
        seed["agent_session_id"] = "seeded-search"
        seed["sandbox_access"] = {
            "connection": {"provider_config_ref": "sandbox", "descriptor": {"sandbox_id": "environment-group"}},
            "workdir": "/workspace",
        }
        seeded = client.post("/v1/agent_sessions", json=seed)
        assert seeded.status_code == 200, seeded.text
        path = "/ng-rollout/research-a1/v1/responses"
        body = {"model": "sample", "input": []}
        for _ in range(2):
            response = client.post(path, json=body)
            assert response.status_code == 200, response.text
        run.assert_awaited_once()
        assert grants == [{"sandbox_id": "environment-group"}]
        assert (
            client.post(
                "/v1/agent_sessions/close",
                json={"agent_session_id": seed["agent_session_id"], "episode_id": seed["episode_id"]},
            ).status_code
            == 200
        )
