# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from resources_servers.opencode_multimodal_benchmarks.agentx_exa_cache import (
    AgentXExaCache,
    AgentXExaCacheConfig,
    search_result,
)


RESULT = {"content": [{"type": "text", "text": "An ordinary search result."}]}


def payload(query="What is a quasar?", **args):
    return {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "web_search_exa",
            "arguments": {"query": query, "numResults": 8, **args},
        },
    }


def client(proxy):
    app = FastAPI()
    app.post("/agentx_exa_cache")(proxy.call)
    return TestClient(app)


@pytest.fixture
def setup_cache(tmp_path, monkeypatch):
    response = MagicMock(status=200)
    response.text = AsyncMock(return_value="event: message\ndata: " + json.dumps({"result": RESULT}) + "\n\n")
    upstream = AsyncMock(return_value=response)
    monkeypatch.setattr("resources_servers.opencode_multimodal_benchmarks.agentx_exa_cache.request", upstream)
    config = AgentXExaCacheConfig(root=tmp_path, api_key="test-key")
    return AgentXExaCache(config), upstream, response


def test_persistent_hit_preserves_content_and_current_request_id(setup_cache):
    proxy, upstream, _ = setup_cache
    with client(proxy) as http:
        first = http.post("/agentx_exa_cache", json=payload())
    with client(AgentXExaCache(proxy.config)) as http:
        second = http.post("/agentx_exa_cache", json=payload() | {"id": 99})
    assert first.headers["X-AgentX-Exa-Cache"] == "miss"
    assert second.headers["X-AgentX-Exa-Cache"] == "hit"
    assert first.json()["result"] == second.json()["result"] == RESULT
    assert second.json()["id"] == 99
    assert upstream.await_count == 1
    assert upstream.call_args.kwargs["headers"]["x-api-key"] == "test-key"
    assert "test-key" not in "".join(p.read_text() for p in proxy.config.root.rglob("*.json"))


@pytest.mark.parametrize(
    "change",
    [
        {"query": "What is a quasar!"},
        {"query": "What is a Quasar?"},
        {"numResults": 5},
        {"type": "deep"},
        {"livecrawl": "preferred"},
        {"contextMaxCharacters": 123},
    ],
)
def test_distinct_queries_and_settings_do_not_reuse_results(setup_cache, change):
    proxy, upstream, _ = setup_cache
    with client(proxy) as http:
        assert http.post("/agentx_exa_cache", json=payload()).status_code == 200
        changed = payload()
        changed["params"]["arguments"].update(change)
        assert http.post("/agentx_exa_cache", json=changed).headers["X-AgentX-Exa-Cache"] == "miss"
    assert upstream.await_count == 2


@pytest.mark.parametrize(
    "status,body",
    [
        (429, "do not expose test-key"),
        (503, "unavailable"),
        (200, '{"error":{"message":"bad"}}'),
        (200, '{"result":{"isError":true,"content":[{"type":"text","text":"bad"}]}}'),
        (200, "bad JSON"),
    ],
)
def test_errors_are_not_cached_and_do_not_expose_upstream_body(setup_cache, status, body):
    proxy, upstream, response = setup_cache
    response.status = status
    response.text.return_value = body
    with client(proxy) as http:
        for _ in range(2):
            result = http.post("/agentx_exa_cache", json=payload())
            assert result.status_code == (status if status != 200 else 502)
            assert "test-key" not in result.text
    assert upstream.await_count == 2
    assert not list(proxy.config.root.rglob("*.json"))


@pytest.mark.parametrize("operation", ["get", "put"])
def test_broken_cache_falls_back_to_real_search(setup_cache, monkeypatch, operation):
    proxy, upstream, _ = setup_cache
    monkeypatch.setattr(proxy.store, operation, MagicMock(side_effect=OSError("disk unavailable")))
    with client(proxy) as http:
        result = http.post("/agentx_exa_cache", json=payload())
    assert result.status_code == 200
    assert result.json()["result"] == RESULT
    upstream.assert_awaited_once()


def test_upstream_timeout_is_not_cached(setup_cache):
    proxy, upstream, _ = setup_cache
    upstream.side_effect = TimeoutError()
    with client(proxy) as http:
        assert http.post("/agentx_exa_cache", json=payload()).status_code == 502
    assert not list(proxy.config.root.rglob("*.json"))


@pytest.mark.parametrize("body", [{}, [], {"params": []}, payload() | {"method": "initialize"}])
def test_only_search_calls_are_forwarded(setup_cache, body):
    proxy, upstream, _ = setup_cache
    with client(proxy) as http:
        assert http.post("/agentx_exa_cache", json=body).status_code == 400
    upstream.assert_not_awaited()


def test_both_exa_response_formats():
    envelope = json.dumps({"result": RESULT})
    assert search_result(envelope) == RESULT
    assert search_result("event: message\ndata: " + envelope + "\n\n") == RESULT
    assert search_result("[]") is None


@pytest.mark.parametrize("training", [False, True])
def test_route_is_opt_in_for_eval_and_training(tmp_path, training):
    from nemo_gym.client import ServerClient
    from resources_servers.opencode_multimodal_benchmarks.agentx import AgentXConfig, AgentXServer
    from resources_servers.opencode_multimodal_benchmarks.agentx_tool_rewards import (
        AgentXToolRewardConfig,
        AgentXToolRewardServer,
    )

    config_cls, server_cls = (
        (AgentXToolRewardConfig, AgentXToolRewardServer) if training else (AgentXConfig, AgentXServer)
    )
    for enabled in [False, True]:
        config = config_cls(
            name="agentx",
            host="127.0.0.1",
            port=1234,
            entrypoint="agentx.py",
            exa_search_cache={"root": tmp_path} if enabled else None,
        )
        server = server_cls(config=config, server_client=MagicMock(spec=ServerClient))
        paths = {r.path for r in server.setup_webserver().routes}
        assert ("/agentx_exa_cache" in paths) == enabled
        assert ("/agentx_webfetch_cache" in paths) == enabled


@pytest.mark.parametrize("preset", ["config", "training"])
def test_cache_overlay_keeps_filter_and_training_settings(tmp_path, monkeypatch, preset):
    from pathlib import Path

    from omegaconf import OmegaConf

    from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig

    root = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("AGENTX_EXA_CACHE_ROOT", str(tmp_path))
    monkeypatch.setenv("EXA_API_KEY", "test-secret")
    monkeypatch.setenv("OPENSANDBOX_API_KEY", "test-only")
    monkeypatch.setenv("OPENSANDBOX_DOMAIN", "https://sandbox.invalid")
    parser = GlobalConfigDictParser()
    merged = parser.parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": [
                        str(root / "responses_api_models/vllm_model/configs/vllm_model_for_training.yaml"),
                        str(root / f"benchmarks/opencode_multimodal_benchmarks/agentx/{preset}.yaml"),
                        str(root / "benchmarks/opencode_multimodal_benchmarks/agentx/search_cache.yaml"),
                    ],
                    "policy_model_name": "test-model",
                    "policy_base_url": "http://localhost:9999/v1",
                    "policy_api_key": "test",
                    "visual_agent": {
                        "responses_api_agents": {"opencode_agent": {"sandbox_config": {"image": "test-image"}}}
                    },
                }
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            skip_exporters=True,
            offline=True,
        )
    )
    config = OmegaConf.to_container(merged, resolve=True)
    agent = config["visual_agent"]["responses_api_agents"]["opencode_agent"]
    resource = config["opencode_multimodal_benchmarks"]["resources_servers"]["opencode_multimodal_benchmarks"]
    assert agent["plugins"] == [
        "/opt/nemo-gym/web-filter.mjs",
        "/opt/nemo-gym/agentx-exa-cache.mjs",
        "/opt/nemo-gym/agentx-webfetch-cache/index.mjs",
    ]
    assert all(p in agent["sandbox_config"]["files"] for p in agent["plugins"])
    assert "/opt/nemo-gym/web-filter.json" in agent["sandbox_config"]["files"]
    assert (
        agent["sandbox_config"]["env"]["AGENTX_EXA_CACHE_URL"]
        == f"http://{resource['host']}:{resource['port']}/agentx_exa_cache"
    )
    assert "test-secret" not in json.dumps(agent)
    assert resource["exa_search_cache"]["api_key"] == "test-secret"
    assert resource["entrypoint"] == ("agentx_tool_rewards.py" if preset == "training" else "agentx.py")
    assert agent["opencode_config"]["permission"]["websearch"] == "allow"


def test_cache_plugin_and_existing_filter(tmp_path, monkeypatch):
    import os
    import shutil
    import subprocess
    from pathlib import Path

    import yaml

    runtime = os.environ.get("GYM_TEST_JS_RUNTIME") or shutil.which("node") or shutil.which("bun")
    if runtime is None:
        pytest.skip("Node.js or Bun is required for the plugin checks")
    root = Path(__file__).resolve().parents[3]
    for overlay in ["web_filter", "search_cache"]:
        config = yaml.safe_load(
            (root / f"benchmarks/opencode_multimodal_benchmarks/agentx/{overlay}.yaml").read_text()
        )
        files = config["visual_agent"]["responses_api_agents"]["opencode_agent"]["sandbox_config"]["files"]
        for path, contents in files.items():
            (tmp_path / Path(path).name).write_text(contents)
    monkeypatch.setenv("AGENTX_EXA_CACHE_URL", "http://cache.invalid/agentx_exa_cache")
    result = subprocess.run(
        [runtime, str(Path(__file__).with_name("agentx_exa_cache_checks.mjs")), str(tmp_path)],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cache plugin checks passed" in result.stdout
