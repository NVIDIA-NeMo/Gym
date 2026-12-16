# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Egress of the sandboxes the SWE-bench resources server starts: only a benchmark that declares
``verification_network_mode: public`` gives its verification sandbox the internet, and never the agent's sandbox."""

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pytest import MonkeyPatch

import resources_servers.swebench.app as app_module
from nemo_gym.client import ServerClient
from resources_servers.swebench.app import SwebenchResourcesServer, SwebenchResourcesServerConfig


TEST_SPEC = SimpleNamespace(
    instance_image_key="img:key", instance_id="processing__p5.js-6069", repo="processing/p5.js"
)
ALLOW_ALL = {"defaultAction": "allow", "egress": []}


def make_server(provider_options: dict[str, Any] | None = None, *, mode: str = "public") -> SwebenchResourcesServer:
    sandbox_config = {"provider_options": provider_options} if provider_options is not None else {}
    return SwebenchResourcesServer(
        config=SwebenchResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            sandbox_provider="sandbox",
            sandbox_config=sandbox_config,
            is_verifying_golden_patch=False,
            verification_network_mode=mode,
        ),
        server_client=MagicMock(spec=ServerClient),
    )


def started_spec(
    monkeypatch: MonkeyPatch, server: SwebenchResourcesServer, provider: dict[str, Any], *, task: bool
) -> Any:
    sandbox = MagicMock()
    sandbox.start_with_setup = AsyncMock(side_effect=lambda spec, setup: sandbox)
    monkeypatch.setattr(app_module, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(app_module, "resolve_provider_config", lambda *_: provider)
    monkeypatch.setattr(app_module, "resolve_provider_metadata", lambda *_: {})
    monkeypatch.setattr(app_module, "AsyncSandbox", MagicMock(return_value=sandbox))
    monkeypatch.setattr(SwebenchResourcesServer, "new_task_sandbox", lambda self, session_id, spec: sandbox)
    monkeypatch.setattr(app_module, "patch_swebench_multilingual_sandbox", AsyncMock())
    asyncio.run(server._create_sandbox(TEST_SPEC, task_session_id="session-1" if task else None))
    return sandbox.start_with_setup.await_args.args[0]


def test_a_public_verification_sandbox_keeps_the_internet_under_the_default_deny_rule(
    monkeypatch: MonkeyPatch,
) -> None:
    provider = {"opensandbox": {"create": {"network_rule": "model_only", "allowed_hosts": ["archive.ubuntu.com"]}}}
    spec = started_spec(monkeypatch, make_server(), provider, task=False)
    assert spec.provider_options["network_policy"] == ALLOW_ALL


def test_by_default_the_verification_sandbox_keeps_the_provider_rule(monkeypatch: MonkeyPatch) -> None:
    provider = {"opensandbox": {"create": {"network_rule": "model_only"}}}
    spec = started_spec(monkeypatch, make_server(mode="default"), provider, task=False)
    assert "network_policy" not in spec.provider_options


def test_the_agent_task_sandbox_keeps_the_provider_rule(monkeypatch: MonkeyPatch) -> None:
    provider = {"opensandbox": {"create": {"network_rule": "model_only"}}}
    spec = started_spec(monkeypatch, make_server(), provider, task=True)
    assert "network_policy" not in spec.provider_options


@pytest.mark.parametrize("rule", ["no_network", "hosts_only", "inherit"])
def test_an_operator_rule_other_than_the_default_is_kept_for_verification(monkeypatch: MonkeyPatch, rule: str) -> None:
    provider = {"opensandbox": {"create": {"network_rule": rule}}}
    spec = started_spec(monkeypatch, make_server(), provider, task=False)
    assert "network_policy" not in spec.provider_options


def test_an_explicit_network_policy_in_sandbox_config_wins(monkeypatch: MonkeyPatch) -> None:
    policy = {"defaultAction": "deny", "egress": []}
    provider = {"opensandbox": {"create": {}}}
    spec = started_spec(monkeypatch, make_server({"network_policy": policy}), provider, task=False)
    assert spec.provider_options["network_policy"] == policy
