# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from resources_servers.opencode_multimodal_benchmarks.agentx_exa_cache import AgentXExaCacheConfig
from resources_servers.opencode_multimodal_benchmarks.agentx_webfetch_cache import AgentXWebFetchCache


RESULT = {"title": "Page", "output": "# A page\n\nHello", "metadata": {}}
KEY = {"url": "https://example.org/Page?a=1", "format": "markdown"}


def client(config):
    cache = AgentXWebFetchCache(config)
    app = FastAPI()
    app.post("/cache")(cache.call)
    return TestClient(app)


def test_persistence_exact_keys_expiry_and_images(tmp_path, monkeypatch):
    now = 1000.0
    monkeypatch.setattr(
        "resources_servers.opencode_multimodal_benchmarks.agentx_webfetch_cache.time.time", lambda: now
    )
    config = AgentXExaCacheConfig(root=tmp_path, webfetch_ttl_seconds=60)
    with client(config) as http:
        assert http.post("/cache", json=KEY | {"operation": "get"}).json() == {"hit": False}
        assert http.post("/cache", json=KEY | {"operation": "put", "result": RESULT}).json() == {"stored": True}
    with client(config) as http:
        assert http.post("/cache", json=KEY | {"operation": "get"}).json() == {"hit": True, "result": RESULT}
        for change in ({"format": "text"}, {"format": "html"}, {"url": KEY["url"].lower()}, {"url": KEY["url"] + "2"}):
            assert http.post("/cache", json=KEY | change | {"operation": "get"}).json() == {"hit": False}
        image = RESULT | {"attachments": [{"type": "file", "mime": "image/png", "url": "data:image/png;base64,AA=="}]}
        http.post("/cache", json=KEY | {"operation": "put", "result": image})
        assert http.post("/cache", json=KEY | {"operation": "get"}).json()["result"] == image
        now += 60
        assert http.post("/cache", json=KEY | {"operation": "get"}).json() == {"hit": False}


@pytest.mark.parametrize(
    "mutation",
    [
        {"url": "file:///etc/passwd"},
        {"url": "https://user:secret@example.org"},  # pragma: allowlist secret -- dummy credential-rejection fixture
        {"format": "pdf"},
        {"operation": "fetch"},
        {"result": RESULT | {"metadata": {"outputPath": "/tmp/other-task"}}},
        {"result": RESULT | {"attachments": [{"type": "file", "mime": "image/png", "url": "file:///tmp/img"}]}},
    ],
)
def test_invalid_entries_rejected(tmp_path, mutation):
    with client(AgentXExaCacheConfig(root=tmp_path)) as http:
        response = http.post("/cache", json=KEY | {"operation": "put", "result": RESULT} | mutation)
    assert response.status_code == 400
    assert not list(tmp_path.rglob("*.json"))


def test_size_limit_and_cache_failure(tmp_path, monkeypatch):
    config = AgentXExaCacheConfig(root=tmp_path)
    with client(config) as http:
        monkeypatch.setattr(
            "resources_servers.opencode_multimodal_benchmarks.agentx_webfetch_cache.MAX_ENTRY_BYTES", 10
        )
        assert http.post("/cache", json=KEY | {"operation": "get"}).status_code == 413
    monkeypatch.undo()

    def broken(*args):
        raise OSError("unavailable")

    monkeypatch.setattr("resources_servers.opencode_multimodal_benchmarks.agentx_webfetch_cache.ExaCache.get", broken)
    with client(config) as http:
        assert http.post("/cache", json=KEY | {"operation": "get"}).json() == {"hit": False}


def test_webfetch_plugin(tmp_path, monkeypatch):
    # OpenCode embeds Bun; Bun's runtime resolves the pinned HTML conversion dependencies.
    runtime = os.environ.get("GYM_TEST_JS_RUNTIME") or shutil.which("bun")
    if not runtime:
        pytest.skip("Bun (or OpenCode with BUN_BE_BUN=1) is required")
    root = Path(__file__).resolve().parents[3]
    for name in ("web_filter", "search_cache"):
        config = yaml.safe_load((root / f"benchmarks/opencode_multimodal_benchmarks/agentx/{name}.yaml").read_text())
        for path, content in config["visual_agent"]["responses_api_agents"]["opencode_agent"]["sandbox_config"][
            "files"
        ].items():
            destination = tmp_path / Path(path).relative_to("/opt/nemo-gym")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content)
    monkeypatch.setenv("AGENTX_WEBFETCH_CACHE_URL", "http://cache.invalid/cache")
    result = subprocess.run(
        [runtime, str(Path(__file__).with_name("agentx_webfetch_cache_checks.mjs")), str(tmp_path)],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "webfetch checks passed" in result.stdout
