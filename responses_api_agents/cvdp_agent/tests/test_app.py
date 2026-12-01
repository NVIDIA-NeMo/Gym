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
import asyncio
import json
import multiprocessing
import os
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
import yaml
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from pytest import MonkeyPatch

from nemo_gym.client import ServerClient
from nemo_gym.config import AggregateMetricsRequest, BaseServerConfig, ModelServerRef, ResourcesServerRef
from nemo_gym.core import (
    AGENT_ROUTE_FAILED,
    FailureHeader,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseReasoningItem,
    NeMoGymSummary,
    NgFailureEvent,
    observe_scored_despite_failure,
)
from responses_api_agents.cvdp_agent import app as cvdp_app
from responses_api_agents.cvdp_agent.app import (
    CVDPAgent,
    CVDPAgentConfig,
    CVDPAgentRunRequest,
    agent_key,
    deps_build_env,
    harvest,
)


def _drop_nulls(value):
    """Remove dictionary entries with a value of ``None`` recursively.

    SDK releases can add optional response fields at any depth.
    Exact comparisons should ignore these unset fields.
    Expected non-null values remain part of the comparison.
    """
    if isinstance(value, dict):
        return {k: _drop_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_nulls(v) for v in value]
    return value


class TestHarvest:
    def test_collects_project_text_changes_without_restricting_extensions(self, tmp_path) -> None:
        files = {
            "docs/spec.md": "updated specification",
            "rtl/coefficients.mem": "00\n01\n",
            "verif/check.py": "assert True\n",
            "rtl/unchanged.sv": "module old; endmodule",
            "rtl/.cache/generated.txt": "cache",
            "rtl/__pycache__/generated.pyc": "cache",
        }
        for rel, content in files.items():
            path = tmp_path / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        assert harvest(
            tmp_path,
            ["docs/**/*", "rtl/**/*", "verif/**/*"],
            seeded={"rtl/unchanged.sv": files["rtl/unchanged.sv"]},
        ) == {key: files[key] for key in ["docs/spec.md", "rtl/coefficients.mem", "verif/check.py"]}

    def test_does_not_collect_root_level_rtl_outside_project_roots(self, tmp_path) -> None:
        (tmp_path / "top.sv").write_text("module top; endmodule")
        assert harvest(tmp_path, CVDPAgentConfig.model_fields["harvest_globs"].default) == {}


class TestApp:
    def test_sanity(self) -> None:
        config = CVDPAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            simple_agent=True,
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="",
            ),
            model_server=ModelServerRef(
                type="responses_api_models",
                name="",
            ),
        )
        CVDPAgent(config=config, server_client=MagicMock(spec=ServerClient))

    async def test_responses(self, monkeypatch: MonkeyPatch) -> None:
        config = CVDPAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            simple_agent=True,
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my server name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="",
            ),
        )
        server = CVDPAgent(config=config, server_client=MagicMock(spec=ServerClient))
        app = server.setup_webserver()
        client = TestClient(app)

        mock_response_data = {
            "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                    "content": [
                        {
                            "annotations": [],
                            "text": "Hello! How can I help you today?",
                            "type": "output_text",
                        }
                    ],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }

        dotjson_mock = AsyncMock()
        dotjson_mock.read.return_value = json.dumps(mock_response_data)
        dotjson_mock.cookies = MagicMock()
        server.server_client.post.return_value = dotjson_mock

        # No model provided should use the one from the config
        res_no_model = client.post("/v1/responses", json={"input": [{"role": "user", "content": "hello"}]})
        assert res_no_model.status_code == 200
        server.server_client.post.assert_called_with(
            server_name="my server name",
            url_path="/v1/responses",
            json=NeMoGymResponseCreateParamsNonStreaming(
                input=[NeMoGymEasyInputMessage(content="hello", role="user", type="message")]
            ),
            cookies=None,
        )

        actual_responses_dict = res_no_model.json()
        expected_responses_dict = {
            "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
            "created_at": 1753983920.0,
            "error": None,
            "incomplete_details": None,
            "instructions": None,
            "metadata": None,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                    "content": [
                        {
                            "annotations": [],
                            "text": "Hello! How can I help you today?",
                            "type": "output_text",
                            "logprobs": None,
                        }
                    ],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
            "parallel_tool_calls": True,
            "temperature": None,
            "tool_choice": "auto",
            "tools": [],
            "top_p": None,
            "background": None,
            "max_output_tokens": None,
            "max_tool_calls": None,
            "previous_response_id": None,
            "prompt": None,
            "reasoning": None,
            "service_tier": None,
            "status": None,
            "text": None,
            "top_logprobs": None,
            "truncation": None,
            "usage": None,
            "user": None,
            "conversation": None,
            "prompt_cache_key": None,
            "safety_identifier": None,
        }
        assert _drop_nulls(expected_responses_dict) == _drop_nulls(actual_responses_dict)


FAKE_POLICY_KEY = "fake-policy-key-cvdp-0001"  # pragma: allowlist secret


class TestShippedConfigsKeepPolicyKeyOutOfSandbox:
    @pytest.mark.parametrize(
        "config_name",
        ["cvdp_agent_generic_claude", "cvdp_agent_generic_hermes", "cvdp_agent_generic_opencode"],
    )
    def test_public_run_delivers_only_model_server_settings_to_the_sandbox(
        self, config_name: str, monkeypatch: MonkeyPatch
    ) -> None:
        import nemo_gym.client.server_client as client_module
        import responses_api_agents.cvdp_agent.app as cvdp_module

        path = Path(__file__).parents[1] / "configs" / f"{config_name}.yaml"
        globals_ = {
            "policy_api_key": FAKE_POLICY_KEY,
            "policy_base_url": "https://policy.example.test/v1",
            "policy_model_name": "policy-model",
            "anthropic_model_name": "claude-model",
            "cvdp_sim_image": "docker://fixture-image",
        }
        resolved = OmegaConf.to_container(
            OmegaConf.create({**globals_, **yaml.safe_load(path.read_text())}), resolve=True
        )
        block = resolved[config_name]["responses_api_agents"]["cvdp_agent"]
        block.pop("datasets")
        specs, calls, verification = [], [], []
        reply = {
            "id": "response-sandbox",
            "created_at": 0,
            "object": "response",
            "model": "policy-model",
            "output": [
                {
                    "id": "message-done",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "module a; endmodule", "annotations": []}],
                }
            ],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        }

        class Sandbox:
            def __init__(self, provider: object, spec: object) -> None:
                specs.append(spec)

            async def __aenter__(self) -> "Sandbox":
                return self

            async def __aexit__(self, *args: object) -> bool:
                return False

            async def start(self) -> None:
                return None

            async def exec(self, command: str, **kwargs: object) -> SimpleNamespace:
                calls.append((command, kwargs))
                return SimpleNamespace(return_code=0, error_type=None, stdout="", stderr="")

            async def download(self, source: str, target: Path) -> None:
                Path(target).write_text(json.dumps(reply))

        async def request(method: str, url: str, **kwargs: object) -> MagicMock:
            verification.append((method, url, kwargs["json"]))
            response = MagicMock(status=200, cookies={})
            response.read = AsyncMock(return_value=json.dumps(kwargs["json"] | {"reward": 1.0}).encode())
            return response

        monkeypatch.setattr(cvdp_module, "AsyncSandbox", Sandbox)
        monkeypatch.setattr(client_module, "request", request)
        server_client = ServerClient(
            head_server_config=BaseServerConfig(host="127.0.0.1", port=11000),
            global_config_dict=OmegaConf.create(
                {
                    "observability_enabled": False,
                    "policy_model": {
                        "responses_api_models": {
                            "vllm_model": {
                                "host": "model.example.test",
                                "port": 8000,
                                "entrypoint": "app.py",
                            }
                        }
                    },
                    "cvdp": {
                        "resources_servers": {
                            "cvdp": {
                                "host": "resources.example.test",
                                "port": 8001,
                                "entrypoint": "app.py",
                            }
                        }
                    },
                }
            ),
        )
        agent = CVDPAgent(
            config=CVDPAgentConfig(
                **{
                    **block,
                    "host": "127.0.0.1",
                    "port": 8080,
                    "name": "cvdp_agent",
                    "sandbox_provider": {"opensandbox": {}},
                    "deps_provision": "baked",
                }
            ),
            server_client=server_client,
        )
        result = TestClient(agent.setup_webserver()).post(
            "/run",
            json={
                "responses_create_params": {"input": "build rtl", "model": "policy-model"},
            },
        )
        assert result.status_code == 200, result.text
        assert result.json()["reward"] == 1.0
        assert result.json()["response"]["output"][0]["content"][0]["text"] == "module a; endmodule"
        [spec] = specs
        delivered = json.dumps({"env": spec.env, "files": spec.files, "calls": calls})
        assert FAKE_POLICY_KEY not in delivered
        assert "policy.example.test" not in delivered
        assert spec.env["NV_MODEL_URL"] == "http://model.example.test:8000"
        assert spec.env["NV_MODEL_NAME"] == "policy-model"
        assert verification[0][:2] == ("POST", "http://resources.example.test:8001/verify")
        assert _drop_nulls(verification[0][2]["response"]) == reply


class TestAgenticSandboxSpec:
    def _agent(self, **overrides) -> CVDPAgent:
        values = {
            "image": "docker://ghcr.io/hdl/sim/osvb",
            "sandbox_provider": {"opensandbox": {}},
            **overrides,
        }
        config = CVDPAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="cvdp_agent",
            simple_agent=False,
            resources_server=ResourcesServerRef(type="resources_servers", name="cvdp"),
            **values,
        )
        return CVDPAgent(config=config, server_client=MagicMock(spec=ServerClient))

    @staticmethod
    def _run_request() -> CVDPAgentRunRequest:
        return CVDPAgentRunRequest.model_validate(
            {
                "responses_create_params": {
                    "input": [{"role": "user", "content": "build rtl"}],
                    "model": "test-model",
                },
                "verifier_metadata": {
                    "task_id": "task-1",
                    "categories": ["cid001"],
                    "difficulty": "easy",
                },
            }
        )

    @staticmethod
    def _sandbox_context(box):
        context = MagicMock()
        context.__aenter__ = AsyncMock(return_value=box)
        context.__aexit__ = AsyncMock(return_value=False)
        return context

    def test_open_sandbox_uses_oci_ref_without_provider_options(self) -> None:
        agent = self._agent(deps_provision="archive")
        agent._model_url = MagicMock(return_value="https://model.example/v1")
        body = MagicMock()
        body.responses_create_params.model = "model"
        spec = agent._build_spec(body, "build rtl", {}, agent._resolve_image())
        assert spec.image == "ghcr.io/hdl/sim/osvb"
        assert spec.provider_options == {}
        assert spec.env["NV_AGENT_HOME"] == "/code/.home"

    def test_sandbox_model_url_carries_the_current_span(self, monkeypatch) -> None:
        segment = "/ng-trace/00-" + "a" * 32 + "-" + "b" * 16 + "-01"
        monkeypatch.setattr("nemo_gym.client.server_client.trace_context_path_segment", lambda: segment)
        agent = self._agent(deps_provision="archive")
        agent._model_url = MagicMock(return_value="http://model.example")
        spec = agent._build_spec(self._run_request(), "build rtl", {}, agent._resolve_image())
        assert spec.env["NV_MODEL_URL"] == f"http://model.example{segment}"

    def test_sandbox_model_url_carries_the_rollout_prefix_when_capture_is_on(self, monkeypatch) -> None:
        segment = "/ng-trace/00-" + "a" * 32 + "-" + "b" * 16 + "-01"
        monkeypatch.setattr("nemo_gym.client.server_client.trace_context_path_segment", lambda: segment)
        agent = self._agent(deps_provision="archive")
        agent.server_client.global_config_dict = {"observability_enabled": True}
        agent._model_url = MagicMock(return_value="http://model.example")
        body = CVDPAgentRunRequest.model_validate(
            {
                "responses_create_params": {"input": [{"role": "user", "content": "build rtl"}], "model": "m"},
                "_ng_task_index": 3,
                "_ng_rollout_index": 0,
            }
        )
        spec = agent._build_spec(body, "build rtl", {}, agent._resolve_image())
        assert spec.env["NV_MODEL_URL"] == f"http://model.example/ng-rollout/3-0{segment}"

    def test_sandbox_untrained_model_url_keeps_the_model_servers_sampling(self, monkeypatch) -> None:
        monkeypatch.setattr(
            "nemo_gym.agents.base_responses_api_agent.current_model_sampling_segment", lambda: "temperature-1"
        )
        agent = self._agent(deps_provision="archive")
        agent._model_url = MagicMock(return_value="http://model.example")
        spec = agent._build_spec(self._run_request(), "build rtl", {}, agent._resolve_image())
        assert spec.env["NV_MODEL_URL"].endswith("/ng-sampling/temperature-1")
        assert spec.env["NV_UNTRAINED_MODEL_URL"].endswith("/ng-sampling/null")

    def test_local_sif_rejected_for_open_sandbox(self) -> None:
        agent = self._agent(image="/tmp/cvdp.sif")
        with pytest.raises(ValueError, match="Apptainer"):
            agent._resolve_image()

    async def test_harness_failure_returns_zero_reward(self) -> None:
        agent = self._agent(deps_provision="baked")
        agent._image = "ghcr.io/hdl/sim/osvb"
        box = MagicMock()
        box.start = AsyncMock()
        box.exec = AsyncMock(
            side_effect=[
                SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None),
                SimpleNamespace(return_code=7, stdout="", stderr="harness failed", error_type=None),
            ]
        )

        with patch(
            "responses_api_agents.cvdp_agent.app.AsyncSandbox",
            return_value=self._sandbox_context(box),
        ):
            result = await agent.run(MagicMock(cookies={}), self._run_request())

        assert result.reward == 0.0
        assert result.task_id == "task-1"
        assert result.container_exit_code == 7
        assert "harness failed" in result.container_stderr
        agent.server_client.post.assert_not_called()

    async def test_missing_harness_response_is_an_agent_route_failure(self) -> None:
        agent = self._agent(deps_provision="baked")
        agent._image = "ghcr.io/hdl/sim/osvb"
        box = MagicMock()
        box.start = AsyncMock()
        box.exec = AsyncMock(
            side_effect=[
                SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None),
                SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None),
            ]
        )
        box.download = AsyncMock(side_effect=FileNotFoundError("response.json"))

        with patch(
            "responses_api_agents.cvdp_agent.app.AsyncSandbox",
            return_value=self._sandbox_context(box),
        ):
            with pytest.raises(NgFailureEvent, match="response.json") as caught:
                await agent.run(MagicMock(cookies={}), self._run_request())
        assert caught.value.failure_kind == AGENT_ROUTE_FAILED
        agent.server_client.post.assert_not_called()

    @pytest.mark.parametrize(
        "result",
        [
            SimpleNamespace(return_code=None, stdout="", stderr="vanished", error_type="provider_error"),
            SimpleNamespace(return_code=-9, stdout="", stderr="", error_type=None),
        ],
        ids=["provider_error", "signal"],
    )
    async def test_sandbox_level_harness_exit_is_an_agent_route_failure(self, result) -> None:
        agent = self._agent(deps_provision="baked")
        agent._image = "ghcr.io/hdl/sim/osvb"
        box = MagicMock()
        box.start = AsyncMock()
        box.exec = AsyncMock(
            side_effect=[SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None), result]
        )
        with patch(
            "responses_api_agents.cvdp_agent.app.AsyncSandbox",
            return_value=self._sandbox_context(box),
        ):
            with pytest.raises(NgFailureEvent) as caught:
                await agent.run(MagicMock(cookies={}), self._run_request())
        assert caught.value.failure_kind == AGENT_ROUTE_FAILED
        agent.server_client.post.assert_not_called()

    async def test_harvest_download_error_is_an_agent_route_failure(self, tmp_path) -> None:
        agent = self._agent()
        box = MagicMock()
        box.exec = AsyncMock(
            return_value=SimpleNamespace(stdout="rtl/a.sv\n", stderr="", return_code=0, error_type=None)
        )
        box.download = AsyncMock(side_effect=OSError("transfer broke"))
        with pytest.raises(NgFailureEvent, match="transfer broke") as caught:
            await agent._remote_harvest(box, "/code", ["rtl/*.sv"], {}, tmp_path)
        assert caught.value.failure_kind == AGENT_ROUTE_FAILED

    @pytest.mark.parametrize(
        "listing",
        [
            SimpleNamespace(stdout="", stderr="vanished", return_code=None, error_type="provider_error"),
            SimpleNamespace(stdout="", stderr="", return_code=0, error_type="timeout"),
            SimpleNamespace(stdout="", stderr="sh: 1: cd: can't cd", return_code=2, error_type=None),
            SimpleNamespace(stdout="", stderr="", return_code=-9, error_type=None),
        ],
        ids=["provider_error", "timeout", "shell_error", "signal"],
    )
    async def test_harvest_listing_failure_is_an_agent_route_failure(self, tmp_path, listing) -> None:
        agent = self._agent()
        box = MagicMock()
        box.exec = AsyncMock(return_value=listing)
        box.download = AsyncMock()
        with pytest.raises(NgFailureEvent, match="harvest listing failed") as caught:
            await agent._remote_harvest(box, "/code", ["rtl/*.sv"], {}, tmp_path)
        assert caught.value.failure_kind == AGENT_ROUTE_FAILED
        box.download.assert_not_called()

    async def test_absent_harvest_directory_is_a_genuine_miss(self, tmp_path) -> None:
        # find exits 1 with no output when the optional directory does not exist.
        agent = self._agent()
        box = MagicMock()
        box.exec = AsyncMock(return_value=SimpleNamespace(stdout="", stderr="", return_code=1, error_type=None))
        box.download = AsyncMock()
        assert await agent._remote_harvest(box, "/code", ["rtl/*.sv"], {}, tmp_path) == {}
        box.download.assert_not_called()

    @staticmethod
    def _target_run_request() -> CVDPAgentRunRequest:
        return CVDPAgentRunRequest.model_validate(
            {
                "responses_create_params": {"input": [{"role": "user", "content": "build rtl"}], "model": "m"},
                "verifier_metadata": {"task_id": "task-1", "target_files": ["rtl/top.sv"]},
            }
        )

    @staticmethod
    def _target_box(probe, download_target=None):
        """A sandbox whose harness ran cleanly; probe is the result of the target file existence check."""
        response_json = NeMoGymResponse(
            id="r",
            created_at=0.0,
            model="m",
            object="response",
            output=[],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        ).model_dump_json()

        async def download(src, dest):
            if str(src).endswith("response.json"):
                dest.write_text(response_json)
            elif download_target is not None:
                download_target(dest)

        ok = SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None)
        box = MagicMock()
        box.start = AsyncMock()
        # runtime check, harness run, harvest listing (nothing found), then the target file probe
        box.exec = AsyncMock(side_effect=[ok, ok, ok, probe])
        box.download = AsyncMock(side_effect=download)
        return box

    def _target_agent(self) -> CVDPAgent:
        agent = self._agent(deps_provision="baked")
        agent._image = "ghcr.io/hdl/sim/osvb"
        agent.server_client.post = AsyncMock()
        return agent

    async def _run_to_verification(self, agent, box, body=None):
        with (
            patch("responses_api_agents.cvdp_agent.app.AsyncSandbox", return_value=self._sandbox_context(box)),
            patch("responses_api_agents.cvdp_agent.app.raise_for_status", AsyncMock()),
            patch("responses_api_agents.cvdp_agent.app.get_response_json", AsyncMock(return_value={"reward": 0.0})),
        ):
            return await agent.run(MagicMock(cookies={}), body if body is not None else self._target_run_request())

    async def test_absent_target_file_reaches_verification_without_it(self) -> None:
        box = self._target_box(SimpleNamespace(return_code=1, stdout="", stderr="", error_type=None))
        agent = self._target_agent()
        assert await self._run_to_verification(agent, box) == {"reward": 0.0}
        sent = agent.server_client.post.call_args.kwargs["json"]
        assert "rtl_files" not in sent  # the model wrote nothing: scored as a miss, not masked

    @pytest.mark.parametrize("deps_provision", ["archive", "baked"])
    async def test_heavy_agent_sends_replayable_project_changes(self, tmp_path, deps_provision) -> None:
        import base64
        import hashlib

        from resources_servers.cvdp.repository_workspace import apply_changes, collect_changes, snapshot

        project = tmp_path / "project"
        (project / "src").mkdir(parents=True)
        (project / "src/core.v").write_text("starting RTL")
        (project / "deleted.v").write_text("old RTL")
        archive = tmp_path / "baseline.tar.gz"
        with tarfile.open(archive, "w:gz") as stream:
            stream.add(project / "src", arcname="src")
            stream.add(project / "deleted.v", arcname="deleted.v")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        archive = archive.rename(tmp_path / f"{digest}.tar.gz")
        before = snapshot(project)
        (project / "src/core.v").write_text("fixed RTL")
        (project / "deleted.v").unlink()
        delta = tmp_path / "delta.tar.gz"
        changes = collect_changes(project, before, delta)
        box = self._target_box(None)
        original_download = box.download.side_effect

        async def download(source, destination):
            if source.endswith("changes.tar.gz"):
                destination.write_bytes(delta.read_bytes())
            elif source.endswith("changes.tar.json"):
                destination.write_text(json.dumps(changes))
            else:
                await original_download(source, destination)

        async def start_with_setup(spec, setup):
            await setup(box)

        box.start_with_setup = AsyncMock(side_effect=start_with_setup)
        box.upload = AsyncMock()
        box.download.side_effect = download
        box.exec.side_effect = None
        box.exec.return_value = SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None)
        agent = self._target_agent()
        agent.config.prepared_repository_dir = str(tmp_path)
        agent.config.deps_provision = deps_provision
        agent._deps_archive = tmp_path / "agent-deps.tar.gz"
        body = self._target_run_request()
        body.verifier_metadata["repository_workspace_sha256"] = digest
        await self._run_to_verification(agent, box, body)
        sent = agent.server_client.post.call_args.kwargs["json"]
        assert sent["verifier_metadata"]["repository_workspace_sha256"] == digest
        assert sent["repository_changes"]["deleted"] == ["deleted.v"]
        assert base64.b64decode(sent["repository_changes"]["archive"]) == delta.read_bytes()
        replay = tmp_path / "replay"
        with tarfile.open(archive) as stream:
            stream.extractall(replay, filter="data")
        apply_changes(replay, sent["repository_changes"])
        assert snapshot(replay) == snapshot(project)
        box.start_with_setup.assert_awaited_once()
        box.upload.assert_any_await(archive, "/code/.nv/repository.tar.gz")
        commands = [call.args[0] for call in box.exec.await_args_list]
        python = f"{agent._agent_deps_dir()}/bin/python"
        restore = next(i for i, command in enumerate(commands) if "repository_workspace.py restore" in command)
        collect = next(i for i, command in enumerate(commands) if "repository_workspace.py collect" in command)
        harness = next(i for i, command in enumerate(commands) if "agent_runner.py" in command)
        assert commands[restore].startswith(python + " ")
        assert commands[collect].startswith(python + " ")
        assert restore < harness < collect
        if deps_provision == "archive":
            unpack = next(i for i, command in enumerate(commands) if command.startswith("tar -xzf "))
            assert unpack < restore
            box.upload.assert_any_await(agent._deps_archive, "/code/.nv/agent-deps.tar.gz")
        else:
            assert commands[0] == f"test -x {python}"

    async def test_present_target_file_is_sent_to_verification(self) -> None:
        box = self._target_box(
            SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None),
            download_target=lambda dest: dest.write_text("module top; endmodule"),
        )
        agent = self._target_agent()
        await self._run_to_verification(agent, box)
        sent = agent.server_client.post.call_args.kwargs["json"]
        assert sent["rtl_files"] == {"rtl/top.sv": "module top; endmodule"}

    async def test_project_roots_and_deleted_context_reach_verifier(self) -> None:
        body = self._target_run_request()
        body.verifier_metadata["context_files"] = {
            "docs/spec.md": "original spec",
            "hardware/old.sv": "module old; endmodule",
            "README.md": "project readme",
            "rtl/deleted.sv": "module deleted; endmodule",
        }
        final_files = {
            "docs/spec.md": "updated spec",
            "hardware/old.sv": "module old; endmodule",
            "hardware/new.mem": "abcd",
            "README.md": "project readme",
        }
        box = self._target_box(SimpleNamespace(return_code=1, stdout="", stderr="", error_type=None))
        original_download = box.download.side_effect

        async def download(src, dest):
            rel = str(src).removeprefix("/code/")
            if rel in final_files:
                dest.write_text(final_files[rel])
            else:
                await original_download(src, dest)

        box.download.side_effect = download
        ok = SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None)
        box.exec.side_effect = [
            ok,
            ok,
            SimpleNamespace(return_code=0, stdout="\n".join(final_files), stderr="", error_type=None),
            SimpleNamespace(return_code=1, stdout="", stderr="", error_type=None),
        ]
        agent = self._target_agent()
        await self._run_to_verification(agent, box, body)
        sent = agent.server_client.post.call_args.kwargs["json"]
        assert sent["rtl_files"] == {"docs/spec.md": "updated spec", "hardware/new.mem": "abcd"}
        assert sent["verifier_metadata"]["context_files"] == {
            key: value for key, value in body.verifier_metadata["context_files"].items() if key != "rtl/deleted.sv"
        }

    async def test_unchanged_seeded_target_is_still_verified(self) -> None:
        starting = "module top; // starting RTL left unchanged\nendmodule"
        body = self._target_run_request()
        body.verifier_metadata["context_files"] = {"rtl/top.sv": starting}
        box = self._target_box(
            SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None),
            download_target=lambda dest: dest.write_text(starting),
        )
        agent = self._target_agent()
        with patch.object(agent, "_build_spec", wraps=agent._build_spec) as build_spec:
            await self._run_to_verification(agent, box, body)
        assert build_spec.call_args.args[2]["/code/rtl/top.sv"] == starting
        assert agent.server_client.post.call_args.kwargs["json"]["rtl_files"] == {"rtl/top.sv": starting}

    @pytest.mark.parametrize(
        "probe",
        [
            SimpleNamespace(return_code=None, stdout="", stderr="vanished", error_type="provider_error"),
            SimpleNamespace(return_code=0, stdout="", stderr="", error_type="timeout"),
            SimpleNamespace(return_code=126, stdout="", stderr="cannot execute", error_type=None),
        ],
        ids=["provider_error", "timeout", "unexpected_exit"],
    )
    async def test_target_probe_fault_is_an_agent_route_failure(self, probe) -> None:
        agent = self._target_agent()
        with pytest.raises(NgFailureEvent, match="could not check target file") as caught:
            await self._run_to_verification(agent, self._target_box(probe))
        assert caught.value.failure_kind == AGENT_ROUTE_FAILED
        agent.server_client.post.assert_not_called()

    async def test_target_download_fault_is_an_agent_route_failure(self) -> None:
        def broken(_dest):
            raise OSError("transfer broke")

        box = self._target_box(
            SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None), download_target=broken
        )
        agent = self._target_agent()
        with pytest.raises(NgFailureEvent, match="target file download of rtl/top.sv failed") as caught:
            await self._run_to_verification(agent, box)
        assert caught.value.failure_kind == AGENT_ROUTE_FAILED
        agent.server_client.post.assert_not_called()

    async def test_invalid_utf8_target_is_a_scored_failure_with_original_response(self) -> None:
        box = self._target_box(
            SimpleNamespace(return_code=0, stdout="", stderr="", error_type=None),
            download_target=lambda dest: dest.write_bytes(bytes([255])),
        )
        agent = self._target_agent()

        result = await self._run_to_verification(agent, box)

        assert result.reward == 0.0 and result.mask_sample is False
        assert result.response.id == "r" and result.response.model == "m"
        assert result.response.output == []
        assert "rtl/top.sv is not UTF-8" in result.container_stderr
        agent.server_client.post.assert_not_called()

    def test_deps_archive_contains_runtime_root(self, tmp_path) -> None:
        agent = self._agent()
        deps = tmp_path / "hermes"
        (deps / "bin").mkdir(parents=True)
        (deps / "bin" / "python").write_text("runtime")
        (deps / ".installed").write_text("recipe")
        archive = agent._archive_deps(deps)
        with tarfile.open(archive, "r:gz") as tar:
            assert "bin/python" in tar.getnames()

    def _fake_build(self, tmp_path: Path):
        """A setup script stand-in that records each run and fills the deps prefix."""

        def run(command, env, check):
            with (tmp_path / "builds").open("a") as log:
                log.write(f"{os.getpid()}\n")
            # Long enough for the other worker to reach the build while this one is still in it.
            time.sleep(0.5)
            (Path(env["DEPS_DIR"]) / "bin").mkdir(parents=True, exist_ok=True)
            (Path(env["DEPS_DIR"]) / "bin" / "python3").write_text("runtime")

        return run

    def _first_rollout_setup(self, agent: CVDPAgent, results) -> None:
        try:
            deps_dir = agent._provision_deps()
            results.put(str(agent._archive_deps(deps_dir)))
        except Exception as error:
            results.put(repr(error))

    def test_concurrent_first_rollouts_in_two_workers_build_the_runtime_once(
        self, tmp_path, monkeypatch: MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cvdp_app, "DEPS_ROOT", tmp_path / "deps", raising=False)
        monkeypatch.setattr(cvdp_app.subprocess, "run", self._fake_build(tmp_path))
        agent = self._agent()
        context = multiprocessing.get_context("fork")
        results = context.Queue()
        workers = [context.Process(target=self._first_rollout_setup, args=(agent, results)) for _ in range(2)]
        for worker in workers:
            worker.start()
        archives = [results.get(timeout=60) for _ in workers]
        for worker in workers:
            worker.join(timeout=60)

        assert archives[0] == archives[1] and Path(archives[0]).is_file()
        assert len((tmp_path / "builds").read_text().splitlines()) == 1

    async def test_concurrent_sandbox_builds_build_the_archive_once(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        # Each call opens its own lock file handle, as two workers do, so the second waits for the first's build.
        monkeypatch.setattr(cvdp_app, "DEPS_ROOT", tmp_path / "deps", raising=False)
        builds = []

        async def build(self, image, script, recipe, archive: Path) -> None:
            builds.append(archive)
            await asyncio.sleep(0.3)
            archive.write_text("runtime")

        monkeypatch.setattr(CVDPAgent, "_build_deps_archive_in_sandbox", build)
        first, second = self._agent(), self._agent()

        archives = await asyncio.gather(
            first._provision_deps_in_sandbox("image"), second._provision_deps_in_sandbox("image")
        )

        assert archives[0] == archives[1] and archives[0].read_text() == "runtime"
        assert builds == [archives[0]]

    def test_an_interrupted_runtime_build_starts_from_an_empty_prefix(
        self, tmp_path, monkeypatch: MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cvdp_app, "DEPS_ROOT", tmp_path / "deps", raising=False)
        monkeypatch.setattr(cvdp_app.subprocess, "run", self._fake_build(tmp_path))
        agent = self._agent()
        target = agent._deps_target_arch()[0]
        # A build that stopped before it wrote its sentinel left a partial file behind.
        partial = tmp_path / "deps" / f"{agent_key(agent.config.agent_server_module)}-{target}" / "partial"
        partial.parent.mkdir(parents=True)
        partial.write_text("half written")

        deps_dir = agent._provision_deps()

        assert not partial.exists()
        assert (deps_dir / "bin" / "python3").is_file()
        assert (deps_dir / ".installed").is_file()

    def test_deps_build_uses_private_host_state(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("HOME", "/full-home")
        deps = tmp_path / "deps" / "claude_code_agent"
        env = deps_build_env(deps, {"ARCH": "x86_64-unknown-linux-gnu", "NODE_ARCH": "linux-x64"})

        build_root = deps.parent / ".claude_code_agent-build"
        assert env["HOME"] == str(build_root / "home")
        assert env["PIP_CACHE_DIR"] == str(build_root / "cache" / "pip")
        assert env["NPM_CONFIG_CACHE"] == str(build_root / "cache" / "npm")
        assert env["TMPDIR"] == str(build_root / "tmp")
        assert env["PYTHONPATH"] == ""
        assert env["ARCH"] == "x86_64-unknown-linux-gnu"
        assert env["NODE_ARCH"] == "linux-x64"
        assert Path(env["TMPDIR"]).is_dir()

    def test_deps_recipe_follows_the_agent_pin(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        """Hermes reads its source pin from its pyproject.toml, so a pin bump must rebuild the cached prefix."""
        hermes_dir = Path(cvdp_app.__file__).resolve().parents[1] / "hermes_agent"
        assert hermes_dir / "pyproject.toml" in cvdp_app.agent_pin_files("hermes_agent")
        pin = tmp_path / "pyproject.toml"
        pin.write_text("source = 'a'")
        monkeypatch.setattr(cvdp_app, "agent_pin_files", lambda key: (pin,))
        agent = self._agent()
        before = agent._deps_recipe("hermes_agent")[1]

        pin.write_text("source = 'b'")
        bumped = agent._deps_recipe("hermes_agent")[1]
        assert bumped != before

        # The deps script also builds from HERMES_SPEC when it is set.
        monkeypatch.setenv("HERMES_SPEC", "git+https://example.invalid/hermes@experiment")
        assert agent._deps_recipe("hermes_agent")[1] != bumped

    async def test_hermes_deps_refuse_a_cross_architecture_sandbox_build(self, monkeypatch: MonkeyPatch) -> None:
        """Hermes builds its runtime on the host with uv and the Gym checkout, which a task sandbox lacks."""
        monkeypatch.setattr("responses_api_agents.cvdp_agent.app.os.uname", lambda: SimpleNamespace(machine="aarch64"))
        agent = self._agent(
            sandbox_provider={"opensandbox": {}}, agent_server_module="responses_api_agents.hermes_agent.app"
        )
        assert agent._deps_needs_sandbox_build() is True

        with pytest.raises(RuntimeError, match=r"run CVDP on a host of the sandbox's architecture \(amd64\)"):
            await agent._provision_deps_in_sandbox("image")

    def test_opensandbox_deps_default_to_amd64_even_on_arm_host(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr("responses_api_agents.cvdp_agent.app.os.uname", lambda: SimpleNamespace(machine="aarch64"))
        agent = self._agent(sandbox_provider={"opensandbox": {}})

        assert agent._deps_target_arch() == ("amd64", "x86_64-unknown-linux-gnu", "linux-x64")
        assert agent._deps_needs_sandbox_build() is True

    def test_opensandbox_deps_honor_explicit_arm64_platform(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr("responses_api_agents.cvdp_agent.app.os.uname", lambda: SimpleNamespace(machine="aarch64"))
        agent = self._agent(
            sandbox_provider={"opensandbox": {}},
            sandbox_spec={"provider_options": {"platform": {"os": "linux", "arch": "arm64"}}},
        )

        assert agent._deps_target_arch() == ("arm64", "aarch64-unknown-linux-gnu", "linux-arm64")
        assert agent._deps_needs_sandbox_build() is False

    def test_named_provider_config_is_resolved(self) -> None:
        config = CVDPAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="cvdp_agent",
            simple_agent=False,
            resources_server=ResourcesServerRef(type="resources_servers", name="cvdp"),
            sandbox_provider="sandbox",
        )
        client = ServerClient.model_construct(
            global_config_dict={
                "sandbox": {
                    "opensandbox": {"connection": {"domain": "sandbox.example"}},
                    "default_metadata": {"sandbox-api": "opensandbox-sdk"},
                }
            }
        )
        agent = CVDPAgent(config=config, server_client=client)
        assert "opensandbox" in agent._sandbox_provider
        assert agent._sandbox_metadata == {"sandbox-api": "opensandbox-sdk"}

    async def test_responses_continues_on_reasoning_only(self, monkeypatch: MonkeyPatch) -> None:
        config = CVDPAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            simple_agent=True,
            model_server=ModelServerRef(
                type="responses_api_models",
                name="my server name",
            ),
            resources_server=ResourcesServerRef(
                type="resources_servers",
                name="",
            ),
        )
        server = CVDPAgent(config=config, server_client=MagicMock(spec=ServerClient))
        app = server.setup_webserver()
        client = TestClient(app)

        mock_response_reasoning_data = {
            "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                    "summary": [
                        {
                            "text": "I'm thinking how to respond",
                            "type": "summary_text",
                        }
                    ],
                    "status": "completed",
                    "type": "reasoning",
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }

        mock_response_chat_data = {
            "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                    "content": [
                        {
                            "annotations": [],
                            "text": "Hello! How can I help you today?",
                            "type": "output_text",
                        }
                    ],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }

        dotjson_mock = AsyncMock()
        dotjson_mock.read.side_effect = [json.dumps(mock_response_reasoning_data), json.dumps(mock_response_chat_data)]
        dotjson_mock.cookies = MagicMock()
        server.server_client.post.return_value = dotjson_mock

        # No model provided should use the one from the config
        res_no_model = client.post("/v1/responses", json={"input": [{"role": "user", "content": "hello"}]})
        assert res_no_model.status_code == 200

        expected_calls = [
            call(
                server_name="my server name",
                url_path="/v1/responses",
                json=NeMoGymResponseCreateParamsNonStreaming(
                    input=[NeMoGymEasyInputMessage(content="hello", role="user", type="message")]
                ),
                cookies=None,
            ),
            call().ok.__bool__(),
            call().read(),
            call(
                server_name="my server name",
                url_path="/v1/responses",
                json=NeMoGymResponseCreateParamsNonStreaming(
                    input=[
                        NeMoGymEasyInputMessage(content="hello", role="user", type="message"),
                        NeMoGymResponseReasoningItem(
                            id="msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                            summary=[NeMoGymSummary(text="I'm thinking how to respond", type="summary_text")],
                            type="reasoning",
                            encrypted_content=None,
                            status="completed",
                        ),
                    ]
                ),
                cookies=dotjson_mock.cookies,
            ),
            call().ok.__bool__(),
            call().read(),
            call().cookies.items(),
            call().cookies.items().__iter__(),
            call().cookies.items().__len__(),
        ]
        server.server_client.post.assert_has_calls(expected_calls)

        actual_responses_dict = res_no_model.json()
        expected_responses_dict = {
            "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
            "created_at": 1753983920.0,
            "error": None,
            "incomplete_details": None,
            "instructions": None,
            "metadata": None,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "id": "msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                    "content": None,
                    "encrypted_content": None,
                    "summary": [
                        {
                            "text": "I'm thinking how to respond",
                            "type": "summary_text",
                        }
                    ],
                    "type": "reasoning",
                },
                {
                    "id": "msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                    "content": [
                        {
                            "annotations": [],
                            "text": "Hello! How can I help you today?",
                            "type": "output_text",
                            "logprobs": None,
                        }
                    ],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                },
            ],
            "parallel_tool_calls": True,
            "temperature": None,
            "tool_choice": "auto",
            "tools": [],
            "top_p": None,
            "background": None,
            "max_output_tokens": None,
            "max_tool_calls": None,
            "previous_response_id": None,
            "prompt": None,
            "reasoning": None,
            "service_tier": None,
            "status": None,
            "text": None,
            "top_logprobs": None,
            "truncation": None,
            "usage": None,
            "user": None,
            "conversation": None,
            "prompt_cache_key": None,
            "safety_identifier": None,
        }
        assert _drop_nulls(expected_responses_dict) == _drop_nulls(actual_responses_dict)


class TestSimpleRunAttemptEvidence:
    """/run owns the model calls of every attempt and accounts their usage, without changing what it dispatches."""

    @staticmethod
    def _reply(response_id: str, text: str | None, usage: tuple[int, int] | None) -> dict:
        output = []
        if text is not None:
            output.append(
                {
                    "id": f"msg_{response_id}",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            )
        body = {
            "id": response_id,
            "created_at": 1.0,
            "model": "synthetic-model",
            "object": "response",
            "output": output,
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        }
        if usage is not None:
            body["usage"] = {
                "input_tokens": usage[0],
                "output_tokens": usage[1],
                "total_tokens": sum(usage),
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            }
        return body

    def _run(
        self,
        model_replies: list,
        parse_failed: list[bool],
        *,
        capture: bool = True,
        max_steps: int | None = None,
        limit_replies: list[bool] | None = None,
    ):
        """Run /run in process: model and resources servers are scripted, the self-call reaches this agent's app.

        ``limit_replies`` names, for each self-call, whether its reply carried a step-limit event. The client merges a
        reply's events into the /run request's failure log; here the script does, and ``self.run_headers`` keeps the
        /run's own reply headers.
        """
        config = CVDPAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="cvdp_agent",
            simple_agent=True,
            max_steps=max_steps,
            resources_server=ResourcesServerRef(type="resources_servers", name="cvdp"),
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        )
        server_client = MagicMock(spec=ServerClient)
        server_client.global_config_dict = {"observability_enabled": capture}
        agent = CVDPAgent(config=config, server_client=server_client)
        app = agent.setup_webserver()
        agent.setup_exception_middleware(app)  # `run_webserver` installs it; it opens the failure log of a request
        client = TestClient(app)
        limit_replies = list(limit_replies or [])
        model_requests, verify_payloads, self_replies = [], [], []
        model_replies, parse_failed = list(model_replies), list(parse_failed)

        def reply(status: int, payload: dict) -> MagicMock:
            response = MagicMock()
            response.ok = status < 400
            response.status = status
            response.cookies = {}
            response.read = AsyncMock(return_value=json.dumps(payload).encode())
            response.raise_for_status.side_effect = None if status < 400 else RuntimeError(f"HTTP {status}")
            return response

        async def post(server_name, url_path, json=None, cookies=None, **kwargs):
            payload = json.model_dump(mode="json", exclude_unset=True) if hasattr(json, "model_dump") else json
            if server_name == "cvdp_agent":
                result = client.post(url_path, json=payload)
                self_replies.append(result.json())
                if limit_replies and limit_replies.pop(0):
                    observe_scored_despite_failure(
                        boundary="agent", failure_kind="agent_limit", failure_reason="cap", stage="agent"
                    )
                return reply(result.status_code, result.json())
            if server_name == "policy_model":
                model_requests.append(payload)
                body = model_replies.pop(0)
                return reply(500, {"error": "synthetic"}) if body is None else reply(200, body)
            if url_path == "/seed_session":
                return reply(200, {})
            verify_payloads.append(payload)
            return reply(200, payload | {"reward": 0.0, "parse_failed": parse_failed.pop(0)})

        server_client.post.side_effect = post
        row = {
            "_ng_task_index": 3,
            "_ng_rollout_index": 1,
            "responses_create_params": {"input": [{"role": "user", "content": "write module a"}], "temperature": 0.6},
            "verifier_metadata": {"task_id": "synthetic_0001"},
        }
        result = client.post("/run", json=row)
        assert result.status_code == 200, result.text
        self.run_headers = result.headers
        return result.json(), model_requests, verify_payloads, self_replies

    def test_parse_retry_owns_both_calls_and_reports_the_episode_usage(self) -> None:
        first, last = self._reply("resp_a", "no code", (10, 7)), self._reply("resp_b", "module a; endmodule", (10, 9))
        result, model_requests, verify_payloads, self_replies = self._run([first, last], [True, False])

        assert len(model_requests) == 2 and model_requests[0] == model_requests[1]
        assert [p["response"]["id"] for p in verify_payloads] == ["resp_a", "resp_b"]
        assert all("_ng_trajectory" not in p["response"] for p in verify_payloads)
        assert [p["response"]["usage"]["output_tokens"] for p in verify_payloads] == [7, 9]
        assert all("_ng_trajectory" in r for r in self_replies)
        assert result["response"]["id"] == "resp_b"
        assert result["response"]["output"][0]["content"][0]["text"] == "module a; endmodule"
        assert (result["response"]["usage"]["input_tokens"], result["response"]["usage"]["output_tokens"]) == (20, 16)
        trajectory = result["ng_trajectory"]
        assert (trajectory["task_id"], trajectory["rollout_id"]) == ("3", "3-1")
        assert [ref["response_id"] for ref in trajectory["invocations"][0]["model_calls"]] == ["resp_a", "resp_b"]
        assert [(t["turn_no"], [r["response_id"] for r in t["model_calls"]]) for t in trajectory["turns"]] == [
            (1, ["resp_a"]),
            (2, ["resp_b"]),
        ]
        assert trajectory["gaps"] == []

    def test_single_call_keeps_its_usage_and_owns_its_call(self) -> None:
        result, model_requests, verify_payloads, _ = self._run(
            [self._reply("resp_a", "module a; endmodule", (10, 5))], [False]
        )

        assert len(model_requests) == 1 and len(verify_payloads) == 1
        assert result["response"]["usage"] == verify_payloads[0]["response"]["usage"]
        assert [ref["response_id"] for ref in result["ng_trajectory"]["invocations"][0]["model_calls"]] == ["resp_a"]

    def test_attempt_without_a_reply_is_a_missing_reference_not_an_invented_one(self) -> None:
        result, model_requests, verify_payloads, _ = self._run(
            [None, self._reply("resp_b", "module a; endmodule", (10, 6))], [False]
        )

        assert len(model_requests) == 2 and len(verify_payloads) == 1
        assert (result["response"]["usage"]["input_tokens"], result["response"]["usage"]["output_tokens"]) == (10, 6)
        trajectory = result["ng_trajectory"]
        assert [ref["response_id"] for ref in trajectory["invocations"][0]["model_calls"]] == ["resp_b"]
        assert [(g["code"], g["detail"]) for g in trajectory["gaps"]] == [
            ("model_call_reference_unavailable", "attempt:1")
        ]

    def test_missing_attempt_usage_makes_the_episode_usage_unknown(self) -> None:
        result, *_ = self._run(
            [self._reply("resp_a", "no code", None), self._reply("resp_b", "module a; endmodule", (10, 9))],
            [True, False],
        )

        assert result["response"]["usage"] is None

    def test_without_capture_the_reply_and_result_carry_no_trajectory(self) -> None:
        result, _, verify_payloads, self_replies = self._run(
            [self._reply("resp_a", "no code", (10, 7)), self._reply("resp_b", "module a; endmodule", (10, 9))],
            [True, False],
            capture=False,
        )

        assert "ng_trajectory" not in result
        assert all("_ng_trajectory" not in r for r in self_replies)
        assert all("_ng_trajectory" not in p["response"] for p in verify_payloads)
        assert (result["response"]["usage"]["input_tokens"], result["response"]["usage"]["output_tokens"]) == (20, 16)

    def test_multi_step_call_without_usage_keeps_the_verify_payload_and_reports_unknown_usage(self) -> None:
        # One attempt, two model calls: the first returns no message and no usage, so the loop continues.
        result, model_requests, verify_payloads, _ = self._run(
            [self._reply("resp_a", None, None), self._reply("resp_b", "module a; endmodule", (10, 9))], [False]
        )

        assert len(model_requests) == 2 and len(verify_payloads) == 1
        # /verify receives the same partial sum it received before this agent reported evidence.
        assert (
            verify_payloads[0]["response"]["usage"]["input_tokens"],
            verify_payloads[0]["response"]["usage"]["output_tokens"],
        ) == (10, 9)
        assert set(verify_payloads[0]["response"]) & {"_ng_trajectory", "_ng_usage_complete"} == set()
        # After verification the episode usage is unknown, not the partial sum.
        assert result["response"]["usage"] is None
        assert [ref["response_id"] for ref in result["ng_trajectory"]["invocations"][0]["model_calls"]] == [
            "resp_a",
            "resp_b",
        ]

    def test_an_evidence_error_is_a_gap_and_never_another_attempt(self, monkeypatch: MonkeyPatch) -> None:
        import responses_api_agents.cvdp_agent.app as cvdp_app

        def refuse(*args, **kwargs):
            raise ValueError("synthetic evidence failure")

        monkeypatch.setattr(cvdp_app.TrajectoryRecord, "model_validate", refuse)
        result, model_requests, verify_payloads, _ = self._run(
            [self._reply("resp_a", "module a; endmodule", (10, 5))], [False]
        )

        assert len(model_requests) == 1 and len(verify_payloads) == 1
        assert result["reward"] == 0.0 and result["response"]["id"] == "resp_a"
        assert [(g["code"], g["detail"]) for g in result["ng_trajectory"]["gaps"]] == [
            ("agent_observations_invalid", "attempt:1:ValueError")
        ]
        assert result["ng_trajectory"]["invocations"][0]["model_calls"] == []
        assert result["ng_trajectory"]["invocations"][0]["status"] == "unknown"

    @pytest.mark.parametrize("usage", [(10, 5), None], ids=["usage", "missing_usage"])
    @pytest.mark.parametrize(
        ("outcome", "expected_status", "expected_stop_reason"),
        [
            ("iteration_limit", "incomplete", "max_iterations"),
            ("failed", "failed", None),
            ("incomplete", "incomplete", "max_output_tokens"),
            ("completed", "completed", None),
            ("legacy", "completed", None),
        ],
    )
    def test_invocation_outcome_preserves_requests_verification_and_results(
        self, outcome: str, expected_status: str, expected_stop_reason: str | None, usage: tuple[int, int] | None
    ) -> None:
        reply = self._reply("resp_a", "module a; endmodule", usage)
        if outcome == "iteration_limit":
            reply["status"] = "completed"
            reply["output"] = [{"id": "reason_a", "type": "reasoning", "summary": []}]
        elif outcome == "failed":
            reply["status"] = "failed"
            reply["error"] = {"code": "server_error", "message": "synthetic failure with partial output"}
        elif outcome == "incomplete":
            reply["status"] = "incomplete"
            reply["incomplete_details"] = {"reason": "max_output_tokens"}
        elif outcome == "completed":
            reply["status"] = "completed"

        result, requests, verified, _ = self._run([reply], [False], max_steps=1)
        without_capture, plain_requests, plain_verified, _ = self._run([reply], [False], capture=False, max_steps=1)

        invocation = result["ng_trajectory"]["invocations"][0]
        assert (invocation["status"], invocation["stop_reason"]) == (expected_status, expected_stop_reason)
        assert [ref["response_id"] for ref in invocation["model_calls"]] == ["resp_a"]
        assert len(requests) == len(verified) == 1
        assert requests == plain_requests
        assert verified == plain_verified
        assert {key: value for key, value in result.items() if key != "ng_trajectory"} == without_capture
        assert result["response"] == verified[0]["response"]
        assert result["reward"] == 0.0

    @pytest.mark.parametrize(("outcome", "limit_recorded"), [("iteration_limit", True), ("completed", False)])
    def test_the_iteration_limit_is_recorded_as_scored_despite_failure(
        self, monkeypatch: pytest.MonkeyPatch, outcome: str, limit_recorded: bool
    ) -> None:
        import responses_api_agents.cvdp_agent.app as agent_module

        recorded = []
        monkeypatch.setattr(agent_module, "observe_scored_despite_failure", lambda **kwargs: recorded.append(kwargs))
        reply = self._reply("resp_a", "module a; endmodule", (10, 5))
        if outcome == "iteration_limit":
            reply["output"] = [{"id": "reason_a", "type": "reasoning", "summary": []}]

        result, _, verified, _ = self._run([reply], [False], max_steps=1)

        assert len(verified) == 1  # verification and the result are as before
        assert [(call["failure_kind"], call["stage"]) for call in recorded] == (
            [("agent_limit", "agent")] if limit_recorded else []
        )

    @pytest.mark.parametrize(
        ("limit_replies", "parse_failed", "marked"),
        [
            ([True, False], [True, False], 0),  # the capped attempt was discarded and the retry finished normally
            ([True, True], [True, False], 1),  # the retry that is scored was capped too
            ([False, True], [False], 1),  # no retry: the one attempt is scored
            ([False, False], [False], 0),
        ],
        ids=["recovered", "terminal-after-retry", "single-capped", "never-capped"],
    )
    @pytest.mark.parametrize("capture", [True, False])
    def test_only_the_scored_attempt_marks_the_rollout_as_capped(
        self, limit_replies: list[bool], parse_failed: list[bool], marked: int, capture: bool
    ) -> None:
        # With one attempt only the last reply is used; the extra scripted flag of a one-attempt case is unused.
        replies = [self._reply(f"resp_{i}", "module a; endmodule", (10, 5)) for i in range(len(parse_failed))]
        limit_replies = limit_replies[-len(parse_failed) :] if len(parse_failed) == 1 else limit_replies

        result, _, verified, _ = self._run(replies, parse_failed, capture=capture, limit_replies=limit_replies)

        report = FailureHeader.decode(self.run_headers)
        events = report.events.values() if report is not None else []
        assert sum(e.operation == "scored_despite_failure" for e in events) == marked
        # A discarded attempt stays in the report as an ordinary diagnostic, and no failure is selected.
        assert sum(e.operation == "discarded_attempt" for e in events) == (
            sum(limit_replies[: len(parse_failed) - 1]) if len(parse_failed) > 1 else 0
        )
        assert report is None or report.failure_id is None
        assert len(verified) == len(parse_failed) and result["reward"] == 0.0  # requests and result as before

    def test_recovered_iteration_limit_uses_final_attempt_outcome_and_keeps_both_calls(self) -> None:
        first = self._reply("resp_a", None, None)
        first["output"] = [{"id": "reason_a", "type": "reasoning", "summary": []}]
        last = self._reply("resp_b", "module a; endmodule", (10, 5))
        result, requests, verified, _ = self._run([first, last], [True, False], max_steps=1)
        invocation = result["ng_trajectory"]["invocations"][0]
        assert (invocation["status"], invocation["stop_reason"]) == ("completed", None)
        assert [ref["response_id"] for ref in invocation["model_calls"]] == ["resp_a", "resp_b"]
        assert len(requests) == len(verified) == 2
        assert requests[0] == requests[1]
        assert result["response"]["usage"] is None
        assert result["response"]["output"] == verified[-1]["response"]["output"]
        assert result["reward"] == 0.0


class TestSandboxEntrypointWithOpenCode:
    def test_opencode_resolves_the_model_url_the_way_it_calls_it(
        self, tmp_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        """Run the shipped entrypoint and real responses path, substituting only OpenCode CLI execution."""
        import importlib
        import os
        import sqlite3
        import sys

        import responses_api_agents.opencode_agent.app as opencode_module

        path = Path(__file__).parents[1] / "configs" / "cvdp_agent_generic_opencode.yaml"
        raw = {"policy_model_name": "policy-model", "cvdp_sim_image": "docker://x", **yaml.safe_load(path.read_text())}
        resolved = OmegaConf.to_container(OmegaConf.create(raw), resolve=True)
        kwargs = resolved["cvdp_agent_generic_opencode"]["responses_api_agents"]["cvdp_agent"]["agent_kwargs"]
        monkeypatch.setattr(os, "environ", {"NEMO_GYM_EXTRA_ROOTS": str(Path(__file__).resolve().parents[3])})
        kwargs.update(repo_dir=str(tmp_path / "project"), workspace_root=str(tmp_path / "work"))
        for name, value in {
            "NV_MODEL_URL": "http://model.example.test:8000",
            "NV_MODEL_NAME": "policy-model",
            "NV_AGENT_KWARGS": json.dumps(kwargs),
            "NV_AGENT_MODULE": "responses_api_agents.opencode_agent.app",
            "NV_AGENT_CLASS": "OpenCodeAgent",
            "NV_AGENT_CFG_CLASS": "OpenCodeAgentConfig",
            "NV_TRAJ_DIR": str(tmp_path),
            "NV_AGENT_HOME": str(tmp_path / "home"),
            "NV_AGENT_DEPS_DIR": str(tmp_path / "deps"),
            "HOME": "",
            "PATH": "",
            "XDG_CACHE_HOME": "",
            "XDG_CONFIG_HOME": "",
            "XDG_DATA_HOME": "",
        }.items():
            monkeypatch.setenv(name, value)
        (tmp_path / "instruction.txt").write_text("build rtl")
        seen = {}

        async def run_opencode(*command: str, env: dict[str, str], cwd: str, **options: object) -> SimpleNamespace:
            seen["command"] = command
            seen["env"] = env
            seen["config"] = json.loads((Path(cwd) / "opencode.json").read_text())
            database = Path(env["XDG_DATA_HOME"]) / "opencode" / "opencode.db"
            database.parent.mkdir(parents=True)
            with sqlite3.connect(database) as connection:
                connection.execute("create table session (id text, parent_id text, time_created integer)")
                connection.execute("create table message (id text, session_id text, data text, time_created integer)")
                connection.execute("insert into session values (?, ?, ?)", ("root", None, 0))
                connection.execute("create table part (id text, message_id text, data text, time_created integer)")
                connection.execute(
                    "insert into message values (?, ?, ?, ?)",
                    ("m", "root", json.dumps({"role": "assistant", "finish": "stop", "time": {"completed": 1}}), 0),
                )
                connection.execute(
                    "insert into part values (?, ?, ?, ?)",
                    (
                        "p",
                        "m",
                        json.dumps({"type": "text", "text": "module a; endmodule"}),
                        0,
                    ),
                )
            return SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))

        monkeypatch.setattr(opencode_module, "ensure_opencode", lambda version: None)
        monkeypatch.setattr(opencode_module.asyncio, "create_subprocess_exec", run_opencode)
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.delitem(sys.modules, "responses_api_agents.cvdp_agent.sandbox_entrypoint", raising=False)
        importlib.import_module("responses_api_agents.cvdp_agent.sandbox_entrypoint").main()

        assert seen["env"]["OPENAI_BASE_URL"] == "http://model.example.test:8000/v1"
        assert seen["config"]["provider"]["nemo"]["options"]["baseURL"] == "http://model.example.test:8000/v1"
        assert seen["env"]["OPENAI_API_KEY"] == "EMPTY"
        assert seen["config"]["provider"]["nemo"]["options"]["apiKey"] == "EMPTY"
        assert seen["command"][1:4] == ("run", "-m", "nemo/policy-model")
        response = json.loads((tmp_path / "response.json").read_text())
        assert response["output"][0]["content"][0]["text"] == "module a; endmodule"


_RESOLVER_PROBE_AGENT = """
import json
from types import SimpleNamespace


class ProbeConfig:
    model_fields = {}

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class ProbeAgent:
    def __init__(self, config, server_client):
        self.config = config

    def resolve_model_base_url(self, model_server_name, rollout_id=None, *, trace_context=True, trained=True):
        raise AssertionError("the entrypoint must replace the resolver")

    async def responses(self, request, body):
        urls = [
            self.resolve_model_base_url("policy", "rollout-1"),
            self.resolve_model_base_url("policy", "rollout-1", trained=False),
        ]
        return SimpleNamespace(output=[], model_dump_json=lambda: json.dumps(urls))
"""


@pytest.mark.parametrize("untrained_url", ["http://model/ng-rollout/rollout-1/ng-sampling/null", None])
def test_sandbox_entrypoint_resolver_routes_the_untrained_role(tmp_path: Path, untrained_url: str | None) -> None:
    """Hermes resolves its compression URL with ``trained=False``; an older parent sends only the run URL."""
    import subprocess
    import sys

    (tmp_path / "resolver_probe_agent.py").write_text(_RESOLVER_PROBE_AGENT)
    traj_dir = tmp_path / "traj"
    traj_dir.mkdir()
    (traj_dir / "instruction.txt").write_text("solve")
    entrypoint = Path(__file__).resolve().parents[1] / "sandbox_entrypoint.py"
    repo_root = Path(__file__).resolve().parents[3]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(tmp_path), str(repo_root), os.environ.get("PYTHONPATH", "")]),
        "NV_AGENT_HOME": str(tmp_path / "home"),
        "NV_MODEL_URL": "http://model/ng-rollout/rollout-1",
        "NV_MODEL_NAME": "policy",
        "NV_TRAJ_DIR": str(traj_dir),
        "NV_AGENT_MODULE": "resolver_probe_agent",
        "NV_AGENT_CLASS": "ProbeAgent",
        "NV_AGENT_CFG_CLASS": "ProbeConfig",
    }
    if untrained_url:
        env["NV_UNTRAINED_MODEL_URL"] = untrained_url

    # The entrypoint creates the CVDP task directories in its working directory.
    completed = subprocess.run(
        [sys.executable, str(entrypoint)], env=env, capture_output=True, text=True, timeout=120, cwd=tmp_path
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads((traj_dir / "response.json").read_text()) == [
        "http://model/ng-rollout/rollout-1/v1",
        f"{untrained_url or 'http://model/ng-rollout/rollout-1'}/v1",
    ]


class TestAggregateMetrics:
    def _agent(self, **overrides) -> CVDPAgent:
        config = CVDPAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="cvdp_agent",
            simple_agent=True,
            model_server=ModelServerRef(type="responses_api_models", name="policy"),
            resources_server=ResourcesServerRef(type="resources_servers", name="cvdp"),
            **overrides,
        )
        return CVDPAgent(config=config, server_client=MagicMock(spec=ServerClient))

    async def test_returns_the_resources_server_metrics(self) -> None:
        agent = self._agent()
        response = AsyncMock()
        response.read.return_value = json.dumps({"key_metrics": {"mean/reward": 0.5, "mean/cid002/reward": 0.25}})
        agent.server_client.post.return_value = response
        body = AggregateMetricsRequest(verify_responses=[{"_ng_task_index": 0, "reward": 0.5, "category": "cid002"}])

        result = await agent.aggregate_metrics(body)

        agent.server_client.post.assert_called_once_with(server_name="cvdp", url_path="/aggregate_metrics", json=body)
        assert result.key_metrics == {"mean/reward": 0.5, "mean/cid002/reward": 0.25}

    async def test_skipped_verification_does_not_call_the_resources_server(self) -> None:
        agent = self._agent(skip_verification=True)
        body = AggregateMetricsRequest(verify_responses=[{"_ng_task_index": 0, "reward": 0.0}])

        with pytest.warns(RuntimeWarning):
            result = await agent.aggregate_metrics(body)

        agent.server_client.post.assert_not_called()
        assert result.key_metrics == {}
