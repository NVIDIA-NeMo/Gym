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

import asyncio
import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef, ResourcesServerRef
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming, NgFailureEvent
from nemo_gym.sandbox import (
    ConnectableProvider,
    LocalProvider,
    SandboxCreateError,
    SandboxExecResult,
    SandboxSpec,
)
from nemo_gym.utils import IS_NEMO_GYM_FASTAPI_WORKER_KEY_NAME
from responses_api_agents.harness_agent import app
from responses_api_agents.harness_agent.app import (
    _RUN_CONTEXT,
    HarnessAgent,
    HarnessAgentConfig,
    HarnessAgentRunRequest,
    SandboxEvaluationFailed,
    resolve_agent,
    sandbox_infra_failure_kind,
    stage_and_run_eval,
)


def _response() -> dict:
    return {
        "id": "response-1",
        "created_at": 0,
        "model": "model",
        "object": "response",
        "output": [],
        "parallel_tool_calls": False,
        "tool_choice": "none",
        "tools": [],
    }


def test_runner_prefers_staged_agent_after_gym_import(tmp_path):
    root = Path(__file__).resolve().parents[3]
    mount = tmp_path / "gym_mount"
    mount.mkdir()
    (mount / "nemo_gym").symlink_to(root / "nemo_gym", target_is_directory=True)
    installed = tmp_path / "installed"
    for directory, value in [(mount, "staged"), (installed, "installed")]:
        package = directory / "responses_api_agents"
        package.mkdir(parents=True)
        (package / "runner_probe.py").write_text(f"source = {value!r}\n")
    runner = tmp_path / "agent_runner.py"
    runner.write_text((root / "responses_api_agents/harness_agent/agent_runner.py").read_text())
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys, runpy\nsys.path.insert(0, {str(installed)!r})\n"
            f"runpy.run_path({str(runner)!r})\n"
            "from responses_api_agents.runner_probe import source\nassert source == 'staged'",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _config(**kwargs) -> HarnessAgentConfig:
    base = dict(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="sbx",
        resources_server=ResourcesServerRef(type="resources_servers", name="rs"),
        model_server=ModelServerRef(type="responses_api_models", name="model"),
        agent="opencode",
        sandbox_provider={"opensandbox": {}},
    )
    base.update(kwargs)
    return HarnessAgentConfig(**base)


def _make_agent(**cfg_kwargs) -> HarnessAgent:
    server_client = MagicMock(spec=ServerClient)
    server_client.global_config_dict = {}
    provider = MagicMock(spec=ConnectableProvider)
    with (
        patch("responses_api_agents.harness_agent.app.create_provider", return_value=provider),
        patch.object(HarnessAgent, "_build_gym_tar", return_value=None),
    ):
        return HarnessAgent(config=_config(**cfg_kwargs), server_client=server_client)


@pytest.mark.parametrize("worker", [False, True])
def test_only_the_main_process_logs_the_deprecation_once(caplog, monkeypatch, worker):
    """Workers of a multi-worker server rebuild it after the main process has logged the warning."""
    app._warn_deprecated_once.cache_clear()
    monkeypatch.setenv(IS_NEMO_GYM_FASTAPI_WORKER_KEY_NAME, "1" if worker else "")
    with caplog.at_level(logging.WARNING, logger=app.__name__):
        for _ in range(2):
            _make_agent()

    warnings = [record.getMessage() for record in caplog.records if record.name == app.__name__]
    assert warnings == ([] if worker else [app.DEPRECATION_WARNING])
    for phrase in ("harness_agent", "legacy /run", "claude_code_agent", "swe_atlas_qa", "harness_agent/README.md"):
        assert phrase in app.DEPRECATION_WARNING


def test_config_defaults():
    cfg = _config()
    assert cfg.sandbox_image == "python:3.12-slim"
    assert cfg.sandbox_python == "python3"
    assert cfg.score_failed_runs is False
    assert cfg.require_tool_call is False


def test_registry_exposes_all_harness_agents():
    assert resolve_agent("simple_strands") == (
        "responses_api_agents.simple_strands_agent.app",
        "SimpleStrandsAgent",
        "SimpleStrandsAgentConfig",
    )
    assert resolve_agent("opencode") == (
        "responses_api_agents.opencode_agent.app",
        "OpenCodeAgent",
        "OpenCodeAgentConfig",
    )
    for name in ("deepagents", "mini_swe"):
        assert resolve_agent(name) == (
            "responses_api_agents.nemo_fabric_agent.app",
            "NeMoFabricAgent",
            "NeMoFabricAgentConfig",
        )


def test_unknown_agent_is_rejected():
    with pytest.raises(ValueError, match="Unknown agent: unknown"):
        resolve_agent("unknown")


def test_named_sandbox_provider_is_resolved_with_metadata():
    provider = MagicMock()
    global_config = {
        "sandbox": {
            "default_metadata": {"cluster": "cell3"},
            "opensandbox": {"connection": {"domain": "sandbox.example"}},
        }
    }
    server_client = MagicMock(spec=ServerClient)
    server_client.global_config_dict = global_config
    with (
        patch("responses_api_agents.harness_agent.app.create_provider", return_value=provider) as create,
        patch.object(HarnessAgent, "_build_gym_tar", return_value=None),
    ):
        agent = HarnessAgent(config=_config(sandbox_provider="sandbox"), server_client=server_client)
    create.assert_called_once_with({"opensandbox": {"connection": {"domain": "sandbox.example"}}})
    assert agent._sandbox_metadata == {"cluster": "cell3"}


def test_sandbox_model_url_preserves_remote_hostname_and_port():
    agent = _make_agent(model_server={"type": "responses_api_models", "name": "policy_model"})
    agent.server_client._build_server_base_url = MagicMock(return_value="http://model-host:8000")
    agent.server_client.global_config_dict = MagicMock()
    with patch("responses_api_agents.harness_agent.app.get_first_server_config_dict", return_value={}):
        url = agent._sandbox_model_url(MagicMock())
    assert url == "http://model-host:8000"


def test_sandbox_model_url_defaults_to_model_server_not_backend():
    agent = _make_agent(model_server={"type": "responses_api_models", "name": "policy_model"})
    agent.server_client.global_config_dict = MagicMock()
    agent.server_client._build_server_base_url = MagicMock(return_value="http://model-host:6990")
    backends = {"base_url": ["http://vllm-a:8000/v1", "http://vllm-b:8000/v1"]}
    with patch("responses_api_agents.harness_agent.app.get_first_server_config_dict", return_value=backends):
        url = agent._sandbox_model_url(MagicMock())
    assert url == "http://model-host:6990"
    agent.server_client._build_server_base_url.assert_called_once_with(backends)


@pytest.mark.parametrize("hostname", ["sandbox-gateway", "localhost"])
def test_sandbox_model_url_uses_explicit_override(hostname):
    agent = _make_agent(sandbox_model_base_url=f"http://{hostname}:8000/v1")
    token = _RUN_CONTEXT.set({"url_prefix": "/ng-rollout/rollout-1"})
    try:
        with (
            patch("responses_api_agents.harness_agent.app.get_first_server_config_dict") as get_config,
            patch("responses_api_agents.harness_agent.app.socket.gethostbyname") as resolve,
        ):
            url = agent._sandbox_model_url(MagicMock())
    finally:
        _RUN_CONTEXT.reset(token)
    assert url == f"http://{hostname}:8000/ng-rollout/rollout-1"
    get_config.assert_not_called()
    resolve.assert_not_called()


def test_sandbox_model_url_preserves_training_rollout_prefix():
    agent = _make_agent()
    agent.server_client.global_config_dict = MagicMock()
    request = SimpleNamespace(path_params={}, url=SimpleNamespace(path="/run"))
    token = _RUN_CONTEXT.set({"url_prefix": "/ng-rollout/rollout-1/training-token-capture"})
    agent.server_client._build_server_base_url = MagicMock(return_value="http://model:6990")
    try:
        with patch(
            "responses_api_agents.harness_agent.app.get_first_server_config_dict",
            return_value={"base_url": "http://vllm:8000/v1"},
        ):
            url = agent._sandbox_model_url(request)
    finally:
        _RUN_CONTEXT.reset(token)
    assert url == "http://model:6990/ng-rollout/rollout-1/training-token-capture"


async def test_run_preserves_rollout_path_and_verifier_fields():
    agent = _make_agent()
    agent.server_client.post = AsyncMock(side_effect=[MagicMock(cookies={}), MagicMock(cookies={})])
    body = HarnessAgentRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="hello"),
        _ng_rollout_id="rollout-1",
    )
    response = _response()
    verify = body.model_dump() | {"response": response, "reward": 1.0, "custom_metric": 7}
    seen = {}

    async def responses(_, __, ___):
        seen.update(_RUN_CONTEXT.get())
        return NeMoGymResponse.model_validate(response)

    with (
        patch.object(HarnessAgent, "responses", new=responses),
        patch.object(
            HarnessAgent,
            "url_path_for_run",
            return_value="/ng-rollout/rollout-1/training-token-capture",
        ) as path,
        patch("responses_api_agents.harness_agent.app.raise_for_status", new=AsyncMock()),
        patch(
            "responses_api_agents.harness_agent.app.get_response_json",
            new=AsyncMock(side_effect=[{"sandbox_handle": "box-1"}, verify]),
        ),
    ):
        result = await agent.run(MagicMock(cookies={}), body)
    path.assert_called_once_with("", body)
    assert seen == {
        "sandbox_descriptor": {"sandbox_id": "box-1"},
        "url_prefix": "/ng-rollout/rollout-1/training-token-capture",
    }
    assert result.custom_metric == 7


async def test_verify_failure_closes_resource_sandbox():
    agent = _make_agent()
    agent.server_client.post = AsyncMock(side_effect=[MagicMock(cookies={}), MagicMock(cookies={})])
    agent._provider.close = AsyncMock()
    body = HarnessAgentRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="hello"),
    )
    response = _response()
    handle = MagicMock(provider_name="opensandbox")
    agent._provider.connect = AsyncMock(return_value=handle)

    async def responses(_, __, ___):
        return NeMoGymResponse.model_validate(response)

    with (
        patch.object(HarnessAgent, "responses", new=responses),
        patch(
            "responses_api_agents.harness_agent.app.raise_for_status",
            new=AsyncMock(side_effect=[None, RuntimeError("verify failed")]),
        ),
        patch(
            "responses_api_agents.harness_agent.app.get_response_json",
            new=AsyncMock(return_value={"sandbox_handle": "box-1"}),
        ),
    ):
        with pytest.raises(RuntimeError, match="verify failed"):
            await agent.run(MagicMock(cookies={}), body)
    agent._provider.close.assert_awaited_once_with(handle)


async def test_failed_run_is_verified_as_empty_response_when_scored():
    agent = _make_agent(score_failed_runs=True)
    handle = MagicMock(provider_name="opensandbox")
    agent._provider.connect = AsyncMock(return_value=handle)
    agent._provider.close = AsyncMock()

    async def post(**kwargs):
        if kwargs["url_path"] == "/verify":
            # a stateful verifier reads the resource-owned sandbox, so it must still be up
            agent._provider.close.assert_not_awaited()
        return MagicMock(cookies={})

    agent.server_client.post = AsyncMock(side_effect=post)
    body = HarnessAgentRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="hello"),
    )
    with (
        patch.object(HarnessAgent, "responses", new=AsyncMock(side_effect=RuntimeError("runner died"))),
        patch("responses_api_agents.harness_agent.app.raise_for_status", new=AsyncMock()),
        patch(
            "responses_api_agents.harness_agent.app.get_response_json",
            new=AsyncMock(
                side_effect=[{"sandbox_handle": "box-1"}, body.model_dump() | {"response": _response(), "reward": 0.0}]
            ),
        ),
    ):
        result = await agent.run(MagicMock(cookies={}), body)
    assert result.reward == 0.0
    verified = agent.server_client.post.await_args_list[1].kwargs
    assert verified["url_path"] == "/verify"
    assert verified["json"]["response"]["output"] == []
    agent._provider.close.assert_awaited_once_with(handle)


@pytest.mark.parametrize("score_failed_runs", [True, False])
@pytest.mark.parametrize("error", ["eval command failed: grader crashed", "reward file is empty"])
async def test_grading_failure_is_not_scored_as_failed_run(score_failed_runs, error):
    agent = _make_agent(score_failed_runs=score_failed_runs)
    agent._gym_tar = None
    agent.server_client.post = AsyncMock(return_value=MagicMock(cookies={}))
    handle = MagicMock(provider_name="opensandbox")
    agent._provider.connect = AsyncMock(return_value=handle)
    agent._provider.exec = AsyncMock(
        side_effect=[
            SandboxExecResult("", "", 0),
            SandboxExecResult("/testbed\n", "", 0),
            SandboxExecResult("", "", 0),
            SandboxExecResult("RUNNER_DONE", "", 0),
        ]
    )
    agent._provider.upload_file = AsyncMock()
    agent._provider.download_file = AsyncMock(side_effect=lambda _, __, path: path.write_text(json.dumps(_response())))
    agent._provider.close = AsyncMock()
    body = HarnessAgentRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
            input="hello", metadata={"sandbox_eval": json.dumps({"eval_command": "false"})}
        ),
    )
    with (
        patch.object(agent, "_sandbox_model_url", return_value="https://model.example"),
        patch.object(agent, "_grade_in_box", new=AsyncMock(side_effect=RuntimeError(error))),
        patch("responses_api_agents.harness_agent.app.raise_for_status", new=AsyncMock()),
        patch(
            "responses_api_agents.harness_agent.app.get_response_json",
            new=AsyncMock(return_value={"sandbox_handle": "box-1"}),
        ),
        pytest.raises(RuntimeError, match=error) as raised,
    ):
        await agent.run(MagicMock(cookies={}), body)
    assert isinstance(raised.value, SandboxEvaluationFailed) is score_failed_runs
    assert [c.kwargs["url_path"] for c in agent.server_client.post.await_args_list] == ["/seed_session"]
    agent._provider.close.assert_awaited_once_with(handle)


@pytest.mark.parametrize(
    ("output", "reward"),
    [
        ([], 0.0),
        (
            [
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "42"}],
                }
            ],
            0.0,
        ),
        ([{"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"}], 1.0),
        ([{"type": "custom_tool_call", "call_id": "c1", "name": "apply_patch", "input": ""}], 1.0),
    ],
)
async def test_require_tool_call_zeroes_runs_without_tool_calls(output, reward):
    agent = _make_agent(require_tool_call=True)
    agent.server_client.post = AsyncMock(side_effect=[MagicMock(cookies={}), MagicMock(cookies={})])
    body = HarnessAgentRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="hello"),
    )
    response = NeMoGymResponse.model_validate(_response() | {"output": output})
    with (
        patch.object(HarnessAgent, "responses", new=AsyncMock(return_value=response)),
        patch("responses_api_agents.harness_agent.app.raise_for_status", new=AsyncMock()),
        patch(
            "responses_api_agents.harness_agent.app.get_response_json",
            new=AsyncMock(side_effect=[{}, body.model_dump() | {"response": response.model_dump(), "reward": 1.0}]),
        ),
    ):
        result = await agent.run(MagicMock(cookies={}), body)
    assert result.reward == reward
    assert result.harness_pre_gate_reward == 1.0


@pytest.mark.parametrize("exception_type", [RuntimeError, asyncio.CancelledError])
async def test_pre_provision_failure_closes_resource_sandbox(exception_type):
    agent = _make_agent()
    agent.server_client.post = AsyncMock(return_value=MagicMock(cookies={}))
    handle = MagicMock(provider_name="opensandbox")
    agent._provider.connect = AsyncMock(return_value=handle)
    agent._provider.close = AsyncMock()
    responses = AsyncMock(side_effect=exception_type())
    body = HarnessAgentRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="hello"),
    )
    with (
        patch.object(HarnessAgent, "responses", new=responses),
        patch("responses_api_agents.harness_agent.app.raise_for_status", new=AsyncMock()),
        patch(
            "responses_api_agents.harness_agent.app.get_response_json",
            new=AsyncMock(return_value={"sandbox_handle": "box-1"}),
        ),
        pytest.raises(exception_type),
    ):
        await agent.run(MagicMock(cookies={}), body)
    agent._provider.connect.assert_awaited_once_with({"sandbox_id": "box-1"})
    agent._provider.close.assert_awaited_once_with(handle)


@pytest.mark.parametrize("named", [True, False])
async def test_failed_run_closes_the_session_the_seed_names(named):
    agent = _make_agent()
    agent.server_client.post = AsyncMock(return_value=MagicMock(cookies={"session": "s"}))
    agent._provider.connect = AsyncMock(return_value=MagicMock(provider_name="opensandbox"))
    agent._provider.close = AsyncMock()
    seed = {"sandbox_handle": "box-1"} | ({"resources_session_id": "sess-1"} if named else {})
    body = HarnessAgentRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="hello"),
    )
    with (
        patch.object(HarnessAgent, "responses", new=AsyncMock(side_effect=RuntimeError("agent failed"))),
        patch("responses_api_agents.harness_agent.app.raise_for_status", new=AsyncMock()),
        patch("responses_api_agents.harness_agent.app.get_response_json", new=AsyncMock(return_value=seed)),
        pytest.raises(RuntimeError, match="agent failed"),
    ):
        await agent.run(MagicMock(cookies={}), body)
    closes = [c for c in agent.server_client.post.await_args_list if c.kwargs["url_path"] == "/close_session"]
    if named:
        (close,) = closes
        assert close.kwargs["json"]["resources_session_id"] == "sess-1"
        assert close.kwargs["cookies"] == {"session": "s"}
    else:
        assert closes == []


async def test_a_close_that_never_answers_does_not_hide_the_run_error():
    agent = _make_agent()
    seed_resp = MagicMock(cookies={"session": "s"})

    async def post(**kwargs):
        if kwargs["url_path"] == "/close_session":
            await asyncio.Event().wait()
        return seed_resp

    agent.server_client.post = AsyncMock(side_effect=post)
    agent._provider.connect = AsyncMock(return_value=MagicMock(provider_name="opensandbox"))
    agent._provider.close = AsyncMock()
    seed = {"sandbox_handle": "box-1", "resources_session_id": "sess-1"}
    body = HarnessAgentRunRequest(responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="hello"))
    with (
        patch("responses_api_agents.harness_agent.app.CLOSE_SESSION_TIMEOUT_S", 0.05),
        patch.object(HarnessAgent, "responses", new=AsyncMock(side_effect=RuntimeError("agent failed"))),
        patch("responses_api_agents.harness_agent.app.raise_for_status", new=AsyncMock()),
        patch("responses_api_agents.harness_agent.app.get_response_json", new=AsyncMock(return_value=seed)),
        pytest.raises(RuntimeError, match="agent failed"),
    ):
        await asyncio.wait_for(agent.run(MagicMock(cookies={}), body), timeout=5)


async def test_response_serialization_failure_closes_resource_sandbox():
    agent = _make_agent()
    agent.server_client.post = AsyncMock(return_value=MagicMock(cookies={}))
    handle = MagicMock(provider_name="opensandbox")
    agent._provider.connect = AsyncMock(return_value=handle)
    agent._provider.close = AsyncMock()
    response = MagicMock()
    response.model_dump.side_effect = RuntimeError("serialize failed")
    responses = AsyncMock(return_value=response)
    body = HarnessAgentRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="hello"),
    )
    with (
        patch.object(HarnessAgent, "responses", new=responses),
        patch("responses_api_agents.harness_agent.app.raise_for_status", new=AsyncMock()),
        patch(
            "responses_api_agents.harness_agent.app.get_response_json",
            new=AsyncMock(return_value={"sandbox_handle": "box-1"}),
        ),
        pytest.raises(RuntimeError, match="serialize failed"),
    ):
        await agent.run(MagicMock(cookies={}), body)
    agent._provider.connect.assert_awaited_once_with({"sandbox_id": "box-1"})
    agent._provider.close.assert_awaited_once_with(handle)


async def test_resource_sandbox_survives_until_verification():
    agent = _make_agent(agent_kwargs={"repo_dir": "/testbed"})
    agent._gym_tar = None
    handle = MagicMock(provider_name="opensandbox")
    agent._provider.connect = AsyncMock(return_value=handle)
    agent._provider.create = AsyncMock()
    runner = SandboxExecResult("", "", 0)
    logs = SandboxExecResult("RUNNER_DONE", "", 0)
    agent._provider.exec = AsyncMock(
        side_effect=[SandboxExecResult("", "", 0), SandboxExecResult("/testbed\n", "", 0), runner, logs]
    )
    uploaded = {}

    async def upload(_, source, target):
        uploaded[target] = source.read_text()

    agent._provider.upload_file = AsyncMock(side_effect=upload)
    agent._provider.close = AsyncMock()

    response = _response()
    agent._provider.download_file = AsyncMock(side_effect=lambda _, __, path: path.write_text(json.dumps(response)))
    token = _RUN_CONTEXT.set({"sandbox_descriptor": {"sandbox_id": "box-1"}})
    try:
        with patch.object(agent, "_sandbox_model_url", return_value="https://model.example"):
            await agent.responses(MagicMock(), NeMoGymResponseCreateParamsNonStreaming(input="hello"))
            agent._provider.close.assert_not_awaited()
    finally:
        _RUN_CONTEXT.reset(token)
    agent._provider.connect.assert_awaited_once_with({"sandbox_id": "box-1"})
    agent._provider.create.assert_not_awaited()
    assert json.loads(uploaded["/work/runner_config.json"])["cwd"] == "/testbed"
    assert json.loads(uploaded["/work/agent_config.json"])["repo_dir"] == "/testbed"


async def test_mcp_tools_of_the_seed_reach_the_in_box_claude_code():
    """The resources server serves its tools over MCP. The box gets this rollout's session, at a host it reaches."""
    agent = _make_agent(agent="claude_code", forward_mcp_tools=True)
    agent._gym_tar = None
    agent._provider.create = AsyncMock(return_value=MagicMock(provider_name="opensandbox"))
    agent._provider.exec = AsyncMock(
        # mkdir, the model reachability probe, the runner, its log tail
        side_effect=[SandboxExecResult("", "", 0)] * 3 + [SandboxExecResult("RUNNER_DONE", "", 0)]
    )
    uploaded = {}

    async def upload(_, source, target):
        uploaded[target] = source.read_text()

    agent._provider.upload_file = AsyncMock(side_effect=upload)
    agent._provider.close = AsyncMock()
    agent._provider.download_file = AsyncMock(side_effect=lambda _, __, path: path.write_text(json.dumps(_response())))
    seed = {"mcp": {"url_path": "/mcp", "transport": "http", "headers": {"X-NeMo-Gym-Session-Token": "tok-1"}}}
    with patch("responses_api_agents.harness_agent.app.sandbox_server_url", return_value="http://10.0.0.5:9000"):
        token = _RUN_CONTEXT.set({"mcp": agent._mcp_server_entry(seed)})
    try:
        with patch.object(agent, "_sandbox_model_url", return_value="http://10.0.0.5:8000"):
            await agent.responses(MagicMock(), NeMoGymResponseCreateParamsNonStreaming(input="hello"))
    finally:
        _RUN_CONTEXT.reset(token)
    assert json.loads(uploaded["/work/mcp.json"]) == {
        "mcpServers": {
            "rs": {
                "type": "http",
                "url": "http://10.0.0.5:9000/mcp",
                "headers": {"X-NeMo-Gym-Session-Token": "tok-1"},
            }
        }
    }
    assert json.loads(uploaded["/work/agent_config.json"])["mcp_config"] == "__WORK_DIR__/mcp.json"


async def test_forwarding_mcp_tools_does_not_silently_drop_a_users_mcp_config():
    agent = _make_agent(agent="claude_code", forward_mcp_tools=True, agent_kwargs={"mcp_config": "/opt/mine.json"})
    agent._gym_tar = None
    agent._provider.create = AsyncMock(return_value=MagicMock(provider_name="opensandbox"))
    seed = {"mcp": {"url_path": "/mcp", "transport": "http", "headers": {"X-NeMo-Gym-Session-Token": "tok-1"}}}
    with patch("responses_api_agents.harness_agent.app.sandbox_server_url", return_value="http://10.0.0.5:9000"):
        token = _RUN_CONTEXT.set({"mcp": agent._mcp_server_entry(seed)})
    try:
        with (
            patch.object(agent, "_sandbox_model_url", return_value="http://10.0.0.5:8000"),
            pytest.raises(ValueError, match="set only one of them"),
        ):
            await agent.responses(MagicMock(), NeMoGymResponseCreateParamsNonStreaming(input="hello"))
    finally:
        _RUN_CONTEXT.reset(token)
    agent._provider.create.assert_not_awaited()


def test_forwarding_mcp_tools_needs_a_server_that_serves_them():
    agent = _make_agent(agent="claude_code", forward_mcp_tools=True)
    with pytest.raises(ValueError, match="serve its tools over MCP"):
        agent._mcp_server_entry({})


@pytest.mark.parametrize(("agent_kwargs", "expected"), [({}, "/app"), ({"cwd": "/"}, "/")])
async def test_task_workdir_does_not_override_explicit_agent_kwargs(agent_kwargs, expected):
    agent = _make_agent(agent="deepagents", agent_kwargs=agent_kwargs)
    agent._gym_tar = None
    handle = MagicMock(provider_name="opensandbox")
    agent._provider.connect = AsyncMock(return_value=handle)
    agent._provider.exec = AsyncMock(
        side_effect=[
            SandboxExecResult("", "", 0),
            SandboxExecResult("", "", 0),
            SandboxExecResult("RUNNER_DONE", "", 0),
        ]
    )
    uploaded = {}

    async def upload(_, source, target):
        uploaded[target] = source.read_text()

    agent._provider.upload_file = AsyncMock(side_effect=upload)
    response = _response()
    agent._provider.download_file = AsyncMock(side_effect=lambda _, __, path: path.write_text(json.dumps(response)))
    body = NeMoGymResponseCreateParamsNonStreaming(input="hello", metadata={"workdir": "/app"})
    token = _RUN_CONTEXT.set({"sandbox_descriptor": {"sandbox_id": "box-1"}})
    try:
        with patch.object(agent, "_sandbox_model_url", return_value="https://model.example"):
            await agent.responses(MagicMock(), body)
    finally:
        _RUN_CONTEXT.reset(token)
    assert json.loads(uploaded["/work/runner_config.json"])["cwd"] == "/app"
    assert json.loads(uploaded["/work/agent_config.json"])["cwd"] == expected


async def test_resource_sandbox_requires_connectable_provider(tmp_path):
    agent = _make_agent()
    agent._provider = LocalProvider(workspace_root=str(tmp_path))
    token = _RUN_CONTEXT.set({"sandbox_descriptor": {"sandbox_id": "box-1"}})
    try:
        with pytest.raises(TypeError, match="cannot connect"):
            await agent._provision_box("image", {}, "https://model.example")
    finally:
        _RUN_CONTEXT.reset(token)


async def test_cancelled_setup_closes_owned_sandbox():
    agent = _make_agent()
    handle = MagicMock(provider_name="opensandbox")
    agent._provider.create = AsyncMock(return_value=handle)
    agent._provider.exec = AsyncMock(side_effect=asyncio.CancelledError())
    agent._provider.close = AsyncMock()
    with pytest.raises(asyncio.CancelledError):
        await agent._provision_box("image", {}, "https://model.example")
    agent._provider.close.assert_awaited_once_with(handle)


async def test_grading_command_failure_is_not_reward_zero():
    agent = _make_agent()
    agent._provider.exec = AsyncMock(return_value=SandboxExecResult("", "grader crashed", 2))
    agent._provider.download_file = AsyncMock()

    with pytest.raises(RuntimeError, match="eval command failed.*grader crashed"):
        await stage_and_run_eval(agent._provider, MagicMock(), {}, "false", "/reward", 30)
    agent._provider.download_file.assert_not_awaited()


async def test_empty_reward_file_is_not_reward_zero():
    provider = MagicMock()
    provider.exec = AsyncMock(return_value=SandboxExecResult("", "", 0))
    provider.download_file = AsyncMock(side_effect=lambda _, __, path: path.write_text(""))

    with pytest.raises(RuntimeError, match="reward file.*is empty"):
        await stage_and_run_eval(provider, MagicMock(), {}, "true", "/reward", 30)


async def test_setup_failure_closes_sandbox():
    agent = _make_agent(setup_commands=["install deps"])
    handle = MagicMock()
    agent._provider.create = AsyncMock(return_value=handle)
    agent._provider.exec = AsyncMock(
        side_effect=[SandboxExecResult("", "", 0), SandboxExecResult("", "install failed", 2)]
    )
    agent._provider.close = AsyncMock()

    with pytest.raises(RuntimeError, match="setup failed.*install failed"):
        await agent._provision_box("image", {}, "https://model.example")
    agent._provider.close.assert_awaited_once_with(handle)


async def test_local_provider_provisions_in_its_workspace(tmp_path):
    server = await asyncio.start_server(lambda *_: None, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    agent = _make_agent()
    agent._provider = LocalProvider(workspace_root=str(tmp_path))
    agent._gym_tar = None
    try:
        handle = await agent._provision_box("", {"/work/request.json": "{}"}, f"http://127.0.0.1:{port}")
        assert (handle.raw["workspace"] / "work" / "request.json").read_text() == "{}"
        await agent._close_box(handle)
        assert not handle.raw["workspace"].exists()
    finally:
        server.close()
        await server.wait_closed()


async def test_local_grading_stays_in_workspace(tmp_path):
    provider = LocalProvider(workspace_root=str(tmp_path))
    handle = await provider.create(SandboxSpec(image=""))
    try:
        reward = await stage_and_run_eval(
            provider,
            handle,
            {"/tests/test.sh": "true"},
            "bash /tests/test.sh && mkdir -p /logs/verifier && echo 1 > /logs/verifier/reward.txt",
            "/logs/verifier/reward.txt",
            30,
        )
        assert reward == 1.0
        assert (handle.raw["workspace"] / "logs" / "verifier" / "reward.txt").is_file()
    finally:
        await provider.close(handle)


async def test_agent_runner_failure_reports_its_log():
    agent = _make_agent(agent="opencode")
    handle = MagicMock(provider_name="opensandbox")
    agent._provision_box = AsyncMock(return_value=handle)
    agent._provider.exec = AsyncMock(
        side_effect=[SandboxExecResult("", "exit status 1", 1), SandboxExecResult("runner traceback", "", 0)]
    )
    agent._provider.close = AsyncMock()
    body = NeMoGymResponseCreateParamsNonStreaming(input="hello")
    with (
        patch.object(agent, "_sandbox_model_url", return_value="https://model.example"),
        pytest.raises(RuntimeError, match="runner failed.*runner traceback"),
    ):
        await agent.responses(MagicMock(), body)
    files = agent._provision_box.await_args.args[1]
    config = json.loads(files["/work/agent_config.json"])
    assert config["resources_server"]["name"] == "rs"
    assert config["model_server"]["name"] == "model"
    assert "adapter_id" not in config


def test_gym_tar_built_on_init():
    server_client = MagicMock(spec=ServerClient)
    server_client.global_config_dict = {}
    with (
        patch("responses_api_agents.harness_agent.app.create_provider", return_value=MagicMock()),
        patch.object(HarnessAgent, "_build_gym_tar", return_value="/tmp/fake.tar.gz"),
    ):
        agent = HarnessAgent(config=_config(), server_client=server_client)
        assert agent._gym_tar == "/tmp/fake.tar.gz"


@pytest.mark.parametrize("capture", [False, True])
def test_runner_marker_survives_redirected_stdout(tmp_path, capture):
    root = Path(__file__).resolve().parents[3]
    mount = tmp_path / "gym_mount"
    mount.mkdir()
    expected_block = {"enabled": True, "all_agents": True} if capture else None
    (mount / "nemo_gym").symlink_to(root / "nemo_gym", target_is_directory=True)
    (mount / "stub_agent.py").write_text(
        "import io, sys\nfrom types import SimpleNamespace\n"
        "Config = SimpleNamespace\n"
        "class Agent:\n"
        "    def __init__(self, **kwargs):\n"
        "        block = kwargs['server_client'].global_config_dict.get('token_id_capture')\n"
        f"        assert block == {expected_block!r}\n"
        "    async def responses(self, request, params):\n"
        "        sys.stdout = io.StringIO()\n"
        "        return SimpleNamespace(model_dump_json=lambda: '{}')\n"
    )
    for name, body in {
        "runner_config.json": {
            "agent_module": "stub_agent",
            "agent_class": "Agent",
            "agent_config_class": "Config",
            "token_id_capture": capture,
        },
        "agent_config.json": {},
        "request.json": {"input": "hello"},
    }.items():
        (tmp_path / name).write_text(json.dumps(body))
    (tmp_path / "model_url.txt").write_text("http://127.0.0.1:8000/v1")
    runner = tmp_path / "agent_runner.py"
    runner.write_text((root / "responses_api_agents/harness_agent/agent_runner.py").read_text())
    result = subprocess.run([sys.executable, str(runner)], capture_output=True, text=True, check=True)
    assert "RUNNER_DONE" in result.stdout
    assert json.loads((tmp_path / "response.json").read_text()) == {}


def test_runner_config_carries_the_resolved_hermes_fork():
    sha = "b" * 40
    agent = _make_agent(agent="hermes", agent_kwargs={"hermes_version": sha, "hermes_repo": "https://github.com/f/r"})
    _, runner_config, _ = agent._runner()
    assert runner_config["hermes_source"] == f"git+https://github.com/f/r.git@{sha}"


@pytest.mark.parametrize("capture", [False, True])
def test_runner_config_carries_agent_symbols(capture):
    agent = _make_agent(
        agent="opencode",
        sandbox_python="/deps/bin/python3",
    )
    agent.server_client.global_config_dict = {
        "token_id_capture": {"enabled": capture, "all_agents": True, "control_auth_token": "not-for-the-runner"}
    }
    script, runner_config, cmd = agent._runner()
    assert runner_config["agent_module"] == "responses_api_agents.opencode_agent.app"
    assert runner_config["agent_class"] == "OpenCodeAgent"
    assert runner_config["agent_config_class"] == "OpenCodeAgentConfig"
    assert runner_config["token_id_capture"] is capture
    assert "not-for-the-runner" not in json.dumps(runner_config)
    assert "runner_config.json" in script
    compile(script, "<agent_runner>", "exec")
    assert cmd == "/deps/bin/python3 runner.py"


def test_sandbox_model_url_keeps_loopback_on_dns_failure():
    agent = _make_agent(model_server={"type": "responses_api_models", "name": "policy_model"})
    agent.server_client._build_server_base_url = MagicMock(return_value="http://localhost:8000")
    agent.server_client.global_config_dict = MagicMock()
    with (
        patch("responses_api_agents.harness_agent.app.get_first_server_config_dict", return_value={}),
        patch("responses_api_agents.harness_agent.app.socket.gethostbyname", side_effect=OSError),
    ):
        url = agent._sandbox_model_url(MagicMock())
    assert url == "http://localhost:8000"


async def test_download_json_requires_exactly_one_row():
    agent = _make_agent()
    agent._provider.download_file = AsyncMock(side_effect=lambda _, __, path: path.write_text("{}\n{}\n"))

    with pytest.raises(RuntimeError, match="expected one JSON row.*got 2"):
        await agent._download_json(MagicMock(), "/work/rollouts.jsonl")


async def test_download_json_keeps_unicode_line_separators():
    # A response quoting document text carries U+2028 / U+0085 inside strings; model_dump_json()
    # leaves them unescaped, and they must not split the single JSONL row.
    row = {"output": [{"type": "message", "content": "line\u2028break and\u0085next"}]}
    agent = _make_agent()
    agent._provider.download_file = AsyncMock(
        side_effect=lambda _, __, path: path.write_text(json.dumps(row, ensure_ascii=False) + "\n")
    )

    assert await agent._download_json(MagicMock(), "/work/response.json") == row


def test_gym_source_prebuilt_path_and_url():
    server_client = MagicMock(spec=ServerClient)
    server_client.global_config_dict = {}
    with (
        patch("responses_api_agents.harness_agent.app.create_provider", return_value=MagicMock()),
        patch.object(HarnessAgent, "_build_gym_tar") as build,
    ):
        prebuilt = HarnessAgent(config=_config(gym_source="/tmp/prebuilt.tar.gz"), server_client=server_client)
        assert str(prebuilt._gym_tar) == "/tmp/prebuilt.tar.gz"
        assert prebuilt._gym_source_url is None
        remote = HarnessAgent(config=_config(gym_source="https://example.com/gym.tar.gz"), server_client=server_client)
        assert remote._gym_tar is None
        assert remote._gym_source_url == "https://example.com/gym.tar.gz"
        build.assert_not_called()


def _sdk_exception(message: str) -> Exception:
    """An exception shaped like opensandbox.exceptions.sandbox.SandboxApiException."""
    cls = type("SandboxApiException", (Exception,), {"__module__": "opensandbox.exceptions.sandbox"})
    return cls(message)


@pytest.mark.parametrize(
    "exc,expected",
    [
        (
            _sdk_exception('HTTP 410: {"code":"SANDBOX::ENDED","message":"container sandbox exited with code 137"}'),
            "provider_unavailable",
        ),
        (_sdk_exception('HTTP 410: {"code":"SANDBOX::ENDED","message":"pod evicted"}'), "provider_unavailable"),
        (
            NgFailureEvent(
                boundary="sandbox", failure_kind="provider_unavailable", failure_reason="Backend unavailable"
            ),
            "provider_unavailable",
        ),
        (
            NgFailureEvent(
                boundary="sandbox", failure_kind="provider_oom_killed", failure_reason="Confirmed sandbox OOM"
            ),
            "provider_oom_killed",
        ),
        (SandboxCreateError("pod never scheduled"), "provider_unavailable"),
        (TimeoutError(), "provider_unavailable"),
        # Runner output and exit codes never decide it: the agent's own commands can produce either.
        (RuntimeError('runner failed (1): Traceback ... {"code":"SANDBOX::ENDED"}'), None),
        (RuntimeError("runner failed (137): Killed"), None),
        (RuntimeError("runner failed (-1): signal: terminated"), None),
        (ValueError("bad config"), None),
    ],
)
def test_sandbox_infra_failure_kind(exc, expected):
    assert sandbox_infra_failure_kind(exc) == expected


async def test_sandbox_ending_mid_episode_masks_the_rollout_instead_of_failing_run():
    agent = _make_agent()
    agent.server_client.post = AsyncMock(side_effect=[MagicMock(cookies={})])
    agent._provider.connect = AsyncMock(side_effect=TimeoutError())
    body = HarnessAgentRunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="hello"),
        task_id="task-1",
    )

    async def responses(_, __, ___):
        raise _sdk_exception(
            'Get command status failed: HTTP 410: {"code":"SANDBOX::ENDED","message":"... exited with code 137 (Error)"}'
        )

    with (
        patch.object(HarnessAgent, "responses", new=responses),
        patch("responses_api_agents.harness_agent.app.raise_for_status", new=AsyncMock()),
        patch(
            "responses_api_agents.harness_agent.app.get_response_json",
            new=AsyncMock(return_value={"sandbox_handle": "box-1"}),
        ),
    ):
        result = await agent.run(MagicMock(cookies={}), body)
    assert result.mask_sample is True
    assert result.reward == 0.0
    assert result.evaluation_completed is False
    assert result.failure_kind == "provider_unavailable"
    assert "SANDBOX::ENDED" in result.failure_reason
    # Where and on which sandbox it ended; the kind and the mask are unchanged.
    assert result.failure_reason.startswith("[sandbox phase=agent sandbox=box-1 reason=SandboxApiException] ")
    assert result.task_id == "task-1"


async def test_non_infra_errors_still_fail_the_run():
    agent = _make_agent()
    agent.server_client.post = AsyncMock(side_effect=[MagicMock(cookies={})])
    agent._provider.connect = AsyncMock(side_effect=TimeoutError())
    body = HarnessAgentRunRequest(responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="hello"))

    async def responses(_, __, ___):
        raise RuntimeError("runner failed (1): agent crashed")

    with (
        patch.object(HarnessAgent, "responses", new=responses),
        patch("responses_api_agents.harness_agent.app.raise_for_status", new=AsyncMock()),
        patch(
            "responses_api_agents.harness_agent.app.get_response_json",
            new=AsyncMock(return_value={"sandbox_handle": "box-1"}),
        ),
        pytest.raises(RuntimeError, match="runner failed"),
    ):
        await agent.run(MagicMock(cookies={}), body)


async def test_backend_loss_masks_the_rollout():
    agent = _make_agent()
    agent.server_client.post = AsyncMock(side_effect=[MagicMock(cookies={})])
    agent._provider.connect = AsyncMock(side_effect=TimeoutError())
    body = HarnessAgentRunRequest(responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="hello"))

    async def responses(_, __, ___):
        raise NgFailureEvent(
            boundary="sandbox", failure_kind="provider_oom_killed", failure_reason="Confirmed sandbox OOM"
        )

    with (
        patch.object(HarnessAgent, "responses", new=responses),
        patch("responses_api_agents.harness_agent.app.raise_for_status", new=AsyncMock()),
        patch(
            "responses_api_agents.harness_agent.app.get_response_json",
            new=AsyncMock(return_value={"sandbox_handle": "box-1"}),
        ),
    ):
        result = await agent.run(MagicMock(cookies={}), body)
    assert result.mask_sample is True and result.evaluation_completed is False and result.reward == 0.0
    assert result.failure_kind == "provider_oom_killed"


async def test_runner_killed_by_a_signal_is_still_a_runner_failure():
    agent = _make_agent(agent="opencode")
    agent._provision_box = AsyncMock(return_value=MagicMock(provider_name="opensandbox"))
    agent._provider.exec = AsyncMock(
        side_effect=[SandboxExecResult("", "signal: terminated", -1), SandboxExecResult("", "", 0)]
    )
    agent._provider.close = AsyncMock()
    with (
        patch.object(agent, "_sandbox_model_url", return_value="https://model.example"),
        pytest.raises(RuntimeError, match=r"runner failed \(-1\)") as raised,
    ):
        await agent.responses(MagicMock(), NeMoGymResponseCreateParamsNonStreaming(input="hello"))
    assert sandbox_infra_failure_kind(raised.value) is None


_SEGMENT = "/ng-trace/00-" + "a" * 32 + "-" + "b" * 16 + "-01"


def test_sandbox_model_url_names_the_current_span_after_the_prefix(monkeypatch):
    monkeypatch.setattr("responses_api_agents.harness_agent.app.trace_context_path_segment", lambda: _SEGMENT)
    agent = _make_agent(model_server={"type": "responses_api_models", "name": "policy_model"})
    agent.server_client._build_server_base_url = MagicMock(return_value="http://model-host:8000")
    agent.server_client.global_config_dict = MagicMock()
    with patch("responses_api_agents.harness_agent.app.get_first_server_config_dict", return_value={}):
        bare = agent._sandbox_model_url(MagicMock())
        token = _RUN_CONTEXT.set({"url_prefix": "/ng-rollout/rollout-1"})
        try:
            prefixed = agent._sandbox_model_url(MagicMock())
        finally:
            _RUN_CONTEXT.reset(token)
    assert bare == f"http://model-host:8000{_SEGMENT}"
    assert prefixed == f"http://model-host:8000/ng-rollout/rollout-1{_SEGMENT}"


def test_sandbox_model_url_override_keeps_the_span(monkeypatch):
    monkeypatch.setattr("responses_api_agents.harness_agent.app.trace_context_path_segment", lambda: _SEGMENT)
    agent = _make_agent(sandbox_model_base_url="http://sandbox-gateway:8000/v1")
    token = _RUN_CONTEXT.set({"url_prefix": "/ng-rollout/rollout-1"})
    try:
        url = agent._sandbox_model_url(MagicMock())
    finally:
        _RUN_CONTEXT.reset(token)
    assert url == f"http://sandbox-gateway:8000/ng-rollout/rollout-1{_SEGMENT}"


def test_gym_tar_ships_the_data_package_but_not_the_agents_datasets(monkeypatch: pytest.MonkeyPatch) -> None:
    import tarfile

    import responses_api_agents.harness_agent.app as harness_app

    monkeypatch.setattr(
        harness_app, "resolve_agent", lambda name: ("responses_api_agents.anyswe_agent.agent", "Agent", "Config")
    )
    agent = SimpleNamespace(config=SimpleNamespace(agent="anyswe"))
    tar_path = harness_app.HarnessAgent._build_gym_tar(agent)
    try:
        with tarfile.open(tar_path) as archive:
            names = archive.getnames()
    finally:
        tar_path.unlink()
    assert "nemo_gym/data/__init__.py" in names
    assert any(name.startswith("responses_api_agents/anyswe_agent/") for name in names)
    assert not any(name.startswith("responses_api_agents/anyswe_agent/data") for name in names)


@pytest.mark.parametrize("kind", ["provider_create_pending", "provider_setup_failed", "provider_pty_busy"])
def test_typed_sandbox_failure_keeps_its_kind_without_message_inference(kind):
    from nemo_gym.core import NgFailureEvent
    from responses_api_agents.harness_agent.app import sandbox_infra_failure_kind

    assert (
        sandbox_infra_failure_kind(
            NgFailureEvent(
                boundary="sandbox",
                failure_kind=kind,
                failure_reason="OOMKilled text does not override the explicit kind",
            )
        )
        == kind
    )
    assert (
        sandbox_infra_failure_kind(
            NgFailureEvent(boundary="harness", failure_kind="agent_run_error", failure_reason="OOMKilled")
        )
        is None
    )
