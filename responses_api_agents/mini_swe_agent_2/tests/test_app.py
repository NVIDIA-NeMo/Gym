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
import json
import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, Optional
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_gym.client import ServerClient
from nemo_gym.config import (
    ROLLOUT_INDEX_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    AggregateMetricsRequest,
    BaseServerConfig,
    ModelServerRef,
)
from nemo_gym.core import (
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymResponseCreateParamsNonStreaming,
    RequestFailureLog,
)


try:
    __import__("minisweagent.config")
except ModuleNotFoundError as exc:
    if exc.name not in {"minisweagent", "minisweagent.config"}:
        raise
    minisweagent_module = ModuleType("minisweagent")
    minisweagent_module.__path__ = []
    minisweagent_config_module = ModuleType("minisweagent.config")
    minisweagent_config_module.builtin_config_dir = Path("/tmp/minisweagent/config")
    minisweagent_config_module.get_config_path = Path
    sys.modules["minisweagent"] = minisweagent_module
    sys.modules["minisweagent.config"] = minisweagent_config_module

from responses_api_agents.mini_swe_agent_2 import app as mini_swe_app_module
from responses_api_agents.mini_swe_agent_2.app import (
    E2B_API_KEY_ENV,
    E2B_HEADERS_ENV,
    OPENSANDBOX_API_KEY_ENV,
    MiniSWEAgent,
    MiniSWEAgentConfig,
    MiniSWEAgentRunRequest,
    MiniSWEAgentVerifyResponse,
    _is_resolved,
    _json_dict_from_metadata,
    _message_content_to_text,
    _responses_create_params_to_model_kwargs,
    _restore_sandbox_provider_secrets,
    _run_mini_swe_v2,
    _sandbox_provider_for_config_dump,
    _sandbox_runtime_env,
    _sandbox_spec_for_instance,
    _split_trajectory_for_responses,
    _swebench_config_path,
    _swebench_image_name,
    run_mini_swe_with_sandbox,
)


DEFAULT_RUN_MINI_SWE_RESULT = {
    "test_instance_123": {
        "input_messages": [
            {"type": "message", "role": "system", "content": "You are a helpful assistant."},
            {"type": "message", "role": "user", "content": "Fix this bug."},
        ],
        "response_output": [
            {
                "id": "msg-1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "I'll help you fix the bug.", "annotations": []}],
            }
        ],
        "responses": [
            {
                "id": "resp-1",
                "object": "response",
                "output": [],
            }
        ],
        "eval_report": {
            "eval_report": {
                "test_instance_123": {
                    "resolved": True,
                    "tests_status": {
                        "FAIL_TO_PASS": {"success": ["test1"], "failure": []},
                        "PASS_TO_PASS": {"success": ["test2"], "failure": []},
                    },
                }
            }
        },
    }
}

DEFAULT_CONFIG_YAML = """
model:
  model_kwargs:
    temperature: 0.5
    top_p: 0.8
"""

DEFAULT_CHAT_COMPLETION = {
    "id": "chatcmpl-123",
    "object": "chat.completion",
    "created": 1677652288,
    "model": "test_model",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Hello! How can I help you today?",
            },
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 9, "completion_tokens": 12, "total_tokens": 21},
}


def create_test_config(
    host: str = "0.0.0.0",
    port: int = 8080,
    model_name: str = "test_model",
) -> MiniSWEAgentConfig:
    return MiniSWEAgentConfig(
        name="mini_swe_agent_2",
        host=host,
        port=port,
        entrypoint="",
        model_server=ModelServerRef(
            type="responses_api_models",
            name=model_name,
        ),
        env="sandbox",
        concurrency=1,
        sandbox_provider={"opensandbox": {}},
        sandbox_spec={},
    )


def setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict):
    mock_server_client.global_config_dict = {"policy_model_name": "test_model"}
    mock_get_first_server_config_dict.return_value = {
        "host": "0.0.0.0",
        "port": 8080,
    }


def setup_config_path_mock(mock_get_config_path, config_yaml: str = DEFAULT_CONFIG_YAML):
    mock_config_path = MagicMock()
    mock_config_path.read_text.return_value = config_yaml
    mock_get_config_path.return_value = mock_config_path


class FakeObjectRef:
    """Stand-in for a Ray ObjectRef, which the agent awaits directly."""

    def __init__(self, result: Any = None, error: BaseException | None = None):
        self._result = result
        self._error = error

    def __await__(self):
        async def _resolve() -> Any:
            if self._error is not None:
                raise self._error
            return self._result

        return _resolve().__await__()


def setup_run_mini_swe_mock(
    mock_runner_ray_remote,
    run_mini_swe_result: Dict[str, Any] = None,
):
    """Setup mock for Ray-based run_mini_swe execution"""
    if run_mini_swe_result is None:
        run_mini_swe_result = DEFAULT_RUN_MINI_SWE_RESULT

    # The Ray remote call returns an awaitable ref that resolves to the result.
    mock_future = FakeObjectRef(run_mini_swe_result)
    mock_runner_ray_remote.remote.return_value = mock_future
    mock_runner_ray_remote.options.return_value.remote.return_value = mock_future


def create_run_request(
    instance_id: str = "test_instance_123",
    temperature: float = 0.5,
    top_p: float = 0.8,
    max_output_tokens: int | None = None,
    metadata: dict[str, Any] | None = None,
    subset: str = "gym",
    split: str = "train",
    input_data: list = None,
) -> MiniSWEAgentRunRequest:
    """Create a test run request with default values."""
    if input_data is None:
        input_data = []

    return MiniSWEAgentRunRequest(
        instance_id=instance_id,
        subset=subset,
        split=split,
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            metadata=metadata,
            input=input_data,
        ),
    )


def create_chat_completion_request(
    model: str = "test_model",
    messages: list = None,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
) -> NeMoGymChatCompletionCreateParamsNonStreaming:
    if messages is None:
        messages = [{"role": "user", "content": "Hello!"}]

    kwargs = {"model": model, "messages": messages, "temperature": temperature}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    return NeMoGymChatCompletionCreateParamsNonStreaming(**kwargs)


def assert_run_response(
    response: MiniSWEAgentVerifyResponse,
    expected_reward: float = 1.0,
    expected_temperature: float = 0.5,
    expected_top_p: float = 0.8,
    expected_input_length: int = 2,
):
    assert isinstance(response, MiniSWEAgentVerifyResponse)
    assert response.reward == expected_reward
    assert response.responses_create_params.temperature == expected_temperature
    assert response.responses_create_params.top_p == expected_top_p
    assert len(response.responses_create_params.input) == expected_input_length

    if expected_input_length >= 2:
        assert response.responses_create_params.input[0]["role"] == "system"
        assert response.responses_create_params.input[1]["role"] == "user"


def assert_run_mini_swe_called(
    mock_runner_ray_remote,
    subset: str = "gym",
    split: str = "train",
    instance_id: str = "test_instance_123",
    num_cpus: float = 0.25,
):
    mock_runner_ray_remote.options.assert_called_once()
    assert mock_runner_ray_remote.options.call_args.kwargs["num_cpus"] == num_cpus
    mock_runner_ray_remote.options.return_value.remote.assert_called_once()
    params = mock_runner_ray_remote.options.return_value.remote.call_args.args[1]
    assert params["subset"] == subset
    assert params["split"] == split
    assert params["instance_id"] == instance_id


class TestApp:
    def test_sanity(self) -> None:
        config = create_test_config(model_name="")
        MiniSWEAgent(config=config, server_client=MagicMock(spec=ServerClient))

    @pytest.mark.parametrize("endpoint", [None, "http://proxy/v1"])
    def test_rejects_row_effort_before_routing_to_a_worker(self, endpoint: str | None) -> None:
        server = MiniSWEAgent(config=create_test_config(), server_client=MagicMock(spec=ServerClient))
        row = create_run_request().model_dump(mode="json")
        row.update(policy_base_url=endpoint, _ng_model_sampling={"reasoning_effort": "medium"})
        with TestClient(server.setup_webserver()) as client:
            response = client.post("/run", json=row)
        assert response.status_code == 409, response.text
        assert "reasoning_effort" in response.json()["detail"]

    def test_committed_smoke_data_has_valid_rows(self) -> None:
        data_path = Path(__file__).resolve().parents[1] / "data" / "example.jsonl"
        rows = data_path.read_text(encoding="utf-8").splitlines()

        assert len(rows) >= 5
        required_fields = {
            "instance_id",
            "repo",
            "base_commit",
            "problem_statement",
            "patch",
            "test_patch",
            "FAIL_TO_PASS",
            "PASS_TO_PASS",
            "responses_create_params",
            "subset",
            "split",
        }
        for line in rows:
            row = json.loads(line)
            assert required_fields <= row.keys()
            # Rows must stay SWE-bench Verified; gym-subset rows are not in
            # swebench's spec map and fail grading.
            assert row["subset"] == "verified"
            assert row["split"] == "test"
            assert row["responses_create_params"].get("input") == []

    def test_response_param_helpers_cover_metadata_and_tool_choice_modes(self) -> None:
        assert _json_dict_from_metadata(None, field_name="extra_body") == {}
        assert _json_dict_from_metadata({"top_k": 20}, field_name="extra_body") == {"top_k": 20}

        kwargs = _responses_create_params_to_model_kwargs(
            {
                "temperature": 0.6,
                "top_p": 0.95,
                "max_output_tokens": 123,
                "metadata": {
                    "extra_body": json.dumps({"top_k": 20}),
                    "chat_template_kwargs": json.dumps({"enable_thinking": True}),
                },
                "tool_choice": {"type": "function", "function": {"name": "python"}},
            }
        )

        assert kwargs == {
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tokens": 123,
            "extra_body": {"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}},
            "tool_choice": {"type": "function", "function": {"name": "python"}},
        }
        assert _responses_create_params_to_model_kwargs({"tool_choice": "bash"})["tool_choice"] == {
            "type": "function",
            "function": {"name": "bash"},
        }
        assert (
            _responses_create_params_to_model_kwargs({"tool_choice": "auto"}, default_tool_choice="none")[
                "tool_choice"
            ]
            == "none"
        )

        with pytest.raises(ValueError, match="extra_body"):
            _json_dict_from_metadata("[]", field_name="extra_body")

    def test_sandbox_resource_profiles_override_static_resources(self) -> None:
        spec = _sandbox_spec_for_instance(
            {"resources": {"cpu": 1, "memory_mib": 8192, "disk_gib": 20}},
            resource_profiles=[
                {"cpu": 0.25, "memory_mib": 3072, "disk_gib": 1},
                {"cpu": 0.5, "memory_mib": 4096, "disk_gib": 1},
            ],
            instance_id="django__django-12345",
        )

        assert spec["resources"] in (
            {"cpu": 0.25, "memory_mib": 3072, "disk_gib": 1},
            {"cpu": 0.5, "memory_mib": 4096, "disk_gib": 1},
        )
        assert _sandbox_spec_for_instance(None, resource_profiles=None, instance_id="task") == {}

    def test_sandbox_provider_config_dump_strips_api_key(self) -> None:
        provider = {
            "opensandbox": {
                "connection": {
                    "domain": "sandbox.example",
                    "api_key": "fixture-value",  # pragma: allowlist secret
                }
            }
        }

        provider_for_disk = _sandbox_provider_for_config_dump(provider)
        assert "api_key" not in provider_for_disk["opensandbox"]["connection"]
        assert provider["opensandbox"]["connection"]["api_key"] == "fixture-value"  # pragma: allowlist secret
        assert _sandbox_runtime_env(provider)["env_vars"] == {
            OPENSANDBOX_API_KEY_ENV: "fixture-value"  # pragma: allowlist secret
        }

    def test_e2b_sandbox_provider_secret_is_kept_out_of_config_dump(self, monkeypatch: pytest.MonkeyPatch) -> None:
        headers = {"Authorization": "Bearer header-value"}  # pragma: allowlist secret
        api_headers = {"X-Gateway-Key": "api-header-value"}  # pragma: allowlist secret
        provider = {
            "e2b": {
                "connection": {
                    "api_url": "https://gateway.example",
                    "api_key": "fixture-value",  # pragma: allowlist secret
                    "headers": headers,
                    "api_headers": api_headers,
                }
            }
        }

        provider_for_disk = _sandbox_provider_for_config_dump(provider)
        connection_for_disk = provider_for_disk["e2b"]["connection"]
        assert connection_for_disk == {"api_url": "https://gateway.example"}
        assert provider["e2b"]["connection"]["api_key"] == "fixture-value"  # pragma: allowlist secret
        runtime_env = _sandbox_runtime_env(provider)
        assert runtime_env["env_vars"][E2B_API_KEY_ENV] == "fixture-value"  # pragma: allowlist secret

        config = {"environment": {"provider": provider_for_disk}}
        for name, value in runtime_env["env_vars"].items():
            monkeypatch.setenv(name, value)
        _restore_sandbox_provider_secrets(config)
        assert "api_key" not in connection_for_disk
        assert connection_for_disk["headers"] == headers
        assert connection_for_disk["api_headers"] == api_headers

    def test_split_trajectory_and_resolution_helpers_cover_edge_cases(self) -> None:
        input_messages, output_items, raw_responses = _split_trajectory_for_responses(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "user"},
                {
                    "role": "assistant",
                    "content": "answer",
                    "tool_calls": [{"id": "call-1", "function": {"name": "bash", "arguments": '{"command":"pwd"}'}}],
                },
                {"role": "tool", "tool_call_id": "call-1", "content": "tool output"},
                {"type": "function_call_output", "call_id": "call-2", "output": "raw", "extra": {"ignored": True}},
                {"object": "response", "output": [{"type": "message", "content": "raw"}], "extra": {"ignored": True}},
            ]
        )

        assert input_messages == [
            {"type": "message", "role": "system", "content": "sys"},
            {"type": "message", "role": "user", "content": "user"},
        ]
        assert any(item["type"] == "function_call" and item["call_id"] == "call-1" for item in output_items)
        assert any(item["type"] == "function_call_output" and item["call_id"] == "call-1" for item in output_items)
        assert any(item["type"] == "function_call_output" and item["call_id"] == "call-2" for item in output_items)
        assert raw_responses == [{"object": "response", "output": [{"type": "message", "content": "raw"}]}]

        assert not _is_resolved("task", {})
        assert not _is_resolved("task", {"eval_report": {"task": {"resolved": True}}})
        assert not _is_resolved(
            "task",
            {
                "eval_report": {
                    "task": {
                        "resolved": True,
                        "tests_status": {"FAIL_TO_PASS": {"success": [], "failure": []}},
                    }
                }
            },
        )

    def test_misc_mini_swe_helpers(self, monkeypatch, tmp_path) -> None:
        assert _swebench_image_name({"instance_id": "django__django-1"}, "verified") == (
            "docker.io/swebench/sweb.eval.x86_64.django_1776_django-1:latest"
        )
        assert _swebench_image_name({"instance_id": "django__django-1"}, "lite") == (
            "docker.io/xingyaoww/sweb.eval.x86_64.django_s_django-1:latest"
        )
        assert _swebench_image_name({"instance_id": "x", "image_name": "custom:image"}, "verified") == "custom:image"
        assert _message_content_to_text("hello") == "hello"
        assert _message_content_to_text(None) == ""
        assert _message_content_to_text([{"text": "one"}, {"content": "two"}, 3]) == "one\ntwo\n3"

        builtin_dir = tmp_path / "configs"
        benchmark_dir = builtin_dir / "benchmarks"
        benchmark_dir.mkdir(parents=True)
        (benchmark_dir / "swebench.yaml").write_text("{}", encoding="utf-8")
        monkeypatch.setattr(mini_swe_app_module, "builtin_config_dir", builtin_dir)
        assert _swebench_config_path() == benchmark_dir / "swebench.yaml"
        monkeypatch.setattr(mini_swe_app_module, "builtin_config_dir", tmp_path / "missing")
        assert _swebench_config_path() == tmp_path / "missing" / "extra" / "swebench.yaml"

    def test_run_mini_swe_records_completion_and_errors(self, monkeypatch) -> None:
        monkeypatch.setattr(
            mini_swe_app_module,
            "_run_mini_swe_v2",
            lambda **_params: {
                "task-1": {
                    "eval_report": {
                        "task-1": {"resolved": True},
                    }
                }
            },
        )
        assert run_mini_swe_with_sandbox(
            env="sandbox",
            instance_id="task-1",
        ) == {"task-1": {"eval_report": {"task-1": {"resolved": True}}}}

        def fail_runner(**_params):
            raise RuntimeError("boom")

        monkeypatch.setattr(mini_swe_app_module, "_run_mini_swe_v2", fail_runner)
        with pytest.raises(RuntimeError, match="boom"):
            run_mini_swe_with_sandbox(env="sandbox", instance_id="task-1")

        monkeypatch.setattr(
            mini_swe_app_module,
            "_run_mini_swe_v2",
            lambda **_params: {"task-1": {"eval_report": {"task-1": {"resolved": False}}}},
        )
        assert run_mini_swe_with_sandbox(env="sandbox", instance_id="task-1") == {
            "task-1": {"eval_report": {"task-1": {"resolved": False}}}
        }

        monkeypatch.setattr(mini_swe_app_module, "_run_mini_swe_v2", lambda **_params: {"task-1": "bad"})
        assert run_mini_swe_with_sandbox(env="sandbox", instance_id="task-1") == {"task-1": "bad"}

    def test_run_mini_swe_v2_success_and_golden_paths(self, monkeypatch, tmp_path) -> None:
        holder: dict[str, Any] = {}

        class FakeLogger:
            def info(self, _message: str) -> None:
                return None

        def setup_logger(_instance_id: str, _log_file: Path) -> FakeLogger:
            return FakeLogger()

        def make_test_spec(instance: dict[str, Any]) -> SimpleNamespace:
            return SimpleNamespace(
                instance_id=instance["instance_id"],
                eval_script="#!/bin/bash\npytest -q",
            )

        def get_eval_report(
            *,
            test_spec: SimpleNamespace,
            prediction: dict[str, Any],
            test_log_path: str,
            **_kwargs: Any,
        ):
            assert Path(test_log_path).exists()
            return {test_spec.instance_id: {"resolved": True, "prediction": prediction}}

        class FakeEnv:
            def __init__(self, config: dict[str, Any]) -> None:
                self.config = config
                self.commands: list[tuple[str, bool]] = []
                self.cleaned = False

            def execute(self, command: str, is_eval: bool = False) -> dict[str, Any]:
                self.commands.append((command, is_eval))
                return {"output": "tests passed", "returncode": 0}

            def cleanup(self) -> None:
                self.cleaned = True

        class FakeAgent:
            def __init__(self, model: Any, env: FakeEnv, **agent_config: Any) -> None:
                self.model = model
                self.env = env
                self.agent_config = agent_config
                holder["agent_config"] = agent_config

            def run(self, problem_statement: str) -> dict[str, Any]:
                assert problem_statement == "Fix the bug"
                return {"exit_status": "submitted", "submission": "diff --git a/file b/file"}

            def save(self, path: Path | None, metadata: dict[str, Any]) -> dict[str, Any]:
                holder["save_path"] = path
                holder["save_metadata"] = metadata
                if path is not None:
                    path.write_text("{}", encoding="utf-8")
                return {
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": [{"text": "problem"}]},
                        {
                            "id": "resp-1",
                            "object": "response",
                            "output": [
                                {
                                    "id": "msg-1",
                                    "type": "message",
                                    "role": "assistant",
                                    "status": "completed",
                                    "content": [{"type": "output_text", "text": "answer", "annotations": []}],
                                },
                                {
                                    "type": "function_call",
                                    "name": "bash",
                                    "call_id": "call-1",
                                    "arguments": json.dumps({"command": "echo hi"}),
                                },
                            ],
                            "extra": {"actions": [{"command": "echo hi", "tool_call_id": "call-1"}]},
                        },
                        {
                            "type": "function_call_output",
                            "call_id": "call-1",
                            "output": "tool output",
                            "extra": {"raw_output": "tool output"},
                        },
                    ]
                }

        def get_environment(config: dict[str, Any]) -> FakeEnv:
            env = FakeEnv(config)
            holder["env"] = env
            return env

        def get_model(config: dict[str, Any]) -> SimpleNamespace:
            holder["model_config"] = config
            return SimpleNamespace(config=config, query=MagicMock())

        module_specs = {
            "swebench": ModuleType("swebench"),
            "swebench.harness": ModuleType("swebench.harness"),
            "swebench.harness.constants": ModuleType("swebench.harness.constants"),
            "swebench.harness.docker_build": ModuleType("swebench.harness.docker_build"),
            "swebench.harness.grading": ModuleType("swebench.harness.grading"),
            "swebench.harness.test_spec": ModuleType("swebench.harness.test_spec"),
            "swebench.harness.test_spec.test_spec": ModuleType("swebench.harness.test_spec.test_spec"),
            "minisweagent.agents": ModuleType("minisweagent.agents"),
            "minisweagent.agents.default": ModuleType("minisweagent.agents.default"),
            "minisweagent.environments": ModuleType("minisweagent.environments"),
            "minisweagent.models": ModuleType("minisweagent.models"),
        }
        module_specs["swebench.harness.constants"].SWEbenchInstance = dict
        module_specs["swebench.harness.docker_build"].setup_logger = setup_logger
        module_specs["swebench.harness.grading"].get_eval_report = get_eval_report
        module_specs["swebench.harness.test_spec.test_spec"].make_test_spec = make_test_spec
        module_specs["minisweagent.agents.default"].DefaultAgent = FakeAgent
        module_specs["minisweagent.environments"].get_environment = get_environment
        module_specs["minisweagent.models"].get_model = get_model
        for name, module in module_specs.items():
            monkeypatch.setitem(sys.modules, name, module)

        config_path = tmp_path / "swebench.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "model": {"model_kwargs": {"max_output_tokens": 99}},
                    "environment": {"provider": {"opensandbox": {"connection": {}}}},
                    "agent": {"step_limit": 1, "collapse_limit": 3},
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(mini_swe_app_module, "get_config_path", lambda _config: config_path)
        monkeypatch.setattr(mini_swe_app_module, "uuid4", lambda: "uuid")
        monkeypatch.setattr(mini_swe_app_module.time, "time", lambda: 1234)
        monkeypatch.setenv(OPENSANDBOX_API_KEY_ENV, "worker-value")  # pragma: allowlist secret

        params = {
            "instance_dict": {
                "instance_id": "django__django-123",
                "problem_statement": "Fix the bug",
                "patch": "gold",
            },
            "instance_id": "django__django-123",
            "output": str(tmp_path / "out"),
            "config": "swebench",
            "model": "hosted/model",
            "api_key": "key",  # pragma: allowlist secret
            "base_url": "http://model/v1",
            "subset": "verified",
            "step_timeout": 30,
            "eval_timeout": 60,
            "env": "sandbox",
            "step_limit": 7,
            "run_golden": False,
        }

        result = _run_mini_swe_v2(**params)

        env = holder["env"]
        assert env.cleaned is True
        assert env.config["environment_class"].endswith("MiniSWESandboxEnvironment")
        assert (
            env.config["provider"]["opensandbox"]["connection"]["api_key"]
            == "worker-value"  # pragma: allowlist secret
        )
        assert env.config["image"] == "docker.io/swebench/sweb.eval.x86_64.django_1776_django-123:latest"
        assert holder["model_config"]["model_class"] == "litellm"
        assert holder["model_config"]["model_name"] == "hosted/model"
        assert holder["model_config"]["model_kwargs"]["max_tokens"] == 99
        assert holder["model_config"]["model_kwargs"]["base_url"] == "http://model/v1"
        assert "api_base" not in holder["model_config"]["model_kwargs"]
        assert holder["agent_config"]["step_limit"] == 7
        assert holder["save_metadata"] == {"instance_id": "django__django-123"}
        assert result["django__django-123"]["input_messages"] == [
            {"type": "message", "role": "system", "content": "sys"},
            {"type": "message", "role": "user", "content": "problem"},
        ]
        assert result["django__django-123"]["response_output"] == [
            {
                "id": "msg-1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "answer", "annotations": []}],
            },
            {
                "type": "function_call",
                "name": "bash",
                "call_id": "call-1",
                "arguments": json.dumps({"command": "echo hi"}),
            },
            {"type": "function_call_output", "call_id": "call-1", "output": "tool output"},
        ]
        assert result["django__django-123"]["responses"] == [
            {
                "id": "resp-1",
                "object": "response",
                "output": [
                    {
                        "id": "msg-1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "answer", "annotations": []}],
                    },
                    {
                        "type": "function_call",
                        "name": "bash",
                        "call_id": "call-1",
                        "arguments": json.dumps({"command": "echo hi"}),
                    },
                ],
            }
        ]

        golden_params = params | {"run_golden": True}
        result = _run_mini_swe_v2(**golden_params)

        env = holder["env"]
        assert env.cleaned is True
        assert env.config["environment_class"].endswith("MiniSWESandboxEnvironment")
        assert [command for command, _ in env.commands[:4]] == [
            "cat > patch.diff <<'EOF'\ngold\n\nEOF",
            "git status --porcelain",
            "git apply --check patch.diff",
            "git apply patch.diff",
        ]
        assert result["django__django-123"]["exit_status"] == "Gold Patch Applied"

        string_params = params | {
            "instance_dict": json.dumps(
                {"instance_id": "django__django-123", "problem_statement": "Fix the bug", "patch": "gold"}
            ),
        }
        assert "django__django-123" in _run_mini_swe_v2(**string_params)

        with pytest.raises(ValueError, match="instance_dict"):
            _run_mini_swe_v2(**(params | {"instance_dict": None}))

    @pytest.mark.parametrize(
        "provider",
        [
            {
                "opensandbox": {
                    "connection": {"domain": "sandbox.example", "api_key": "FAKE-SANDBOX-KEY"},
                    "images": {"auth": {"registry.example/": {"password": "FAKE-REGISTRY-PASSWORD"}}},
                }
            },
            {"e2b": {"connection": {"api_key": "FAKE-E2B-KEY", "headers": {"X-Fixture": "FAKE-HEADER"}}}},
            {"daytona": {"connection": {"api_key": "FAKE-DAYTONA-KEY", "jwt_token": "FAKE-JWT"}}},
            {"openshell": {"connection": {"bearer_token": "FAKE-BEARER"}}},
        ],
        ids=["opensandbox", "e2b", "daytona", "openshell"],
    )
    def test_run_endpoint_trajectory_file_omits_credentials(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: dict[str, Any]
    ) -> None:
        # Keep the HTTP handler, public worker and pinned writer; replace external execution and inference.
        from copy import deepcopy
        from dataclasses import asdict

        import litellm
        from minisweagent.exceptions import Submitted

        from responses_api_agents.mini_swe_agent_2.sandbox_environment import (
            MiniSWESandboxEnvironment,
            MiniSWESandboxEnvironmentConfig,
        )

        policy_key = "FAKE-POLICY-KEY-7"  # pragma: allowlist secret
        holder: dict[str, Any] = {"calls": []}

        class FakeEnv:
            def __init__(self, config: dict[str, Any]) -> None:
                self.config = MiniSWESandboxEnvironmentConfig(
                    **{k: v for k, v in config.items() if k != "environment_class"}
                )

            def execute(self, action: dict[str, Any]) -> dict[str, Any]:
                if action["command"] == "submit":
                    raise Submitted(
                        {
                            "role": "exit",
                            "content": "done",
                            "extra": {"exit_status": "submitted", "submission": "diff --git a/f b/f"},
                        }
                    )
                return {"output": "first step works", "returncode": 0, "exception_info": ""}

            def get_template_vars(self) -> dict[str, Any]:
                return asdict(self.config)

            serialize = MiniSWESandboxEnvironment.serialize

        def get_environment(config: dict[str, Any]) -> FakeEnv:
            # E2B's SDK authenticates from the worker environment rather than a restored config key.
            holder["e2b_sdk_key"] = os.environ.get(E2B_API_KEY_ENV)
            holder["env"] = FakeEnv(config)
            return holder["env"]

        def completion(**kwargs: Any) -> litellm.ModelResponse:
            holder["calls"].append(kwargs)
            if len(holder["calls"]) == 2:
                trajectory_path = next((tmp_path / "results").rglob("*.traj.json"))
                holder["after_first_step"] = trajectory_path.read_text()
            command = "echo first" if len(holder["calls"]) == 1 else "submit"
            return litellm.ModelResponse(
                choices=[
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call-{len(holder['calls'])}",
                                    "type": "function",
                                    "function": {"name": "bash", "arguments": json.dumps({"command": command})},
                                }
                            ],
                        }
                    }
                ]
            )

        monkeypatch.setattr("minisweagent.environments.get_environment", get_environment)
        monkeypatch.setattr(litellm, "completion", completion)
        monkeypatch.setattr(
            mini_swe_app_module,
            "_run_eval_v2",
            lambda **_kwargs: {
                "eval_report": {
                    "django__django-123": {
                        "resolved": True,
                        "tests_status": {"FAIL_TO_PASS": {"success": ["test_fixed_bug"], "failure": []}},
                    }
                }
            },
        )
        config_path = tmp_path / "swebench.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "model": {"model_kwargs": {"temperature": 0.5}},
                    "environment": {"provider": deepcopy(provider)},
                    "agent": {"system_template": "Use bash", "instance_template": "{{task}}"},
                }
            )
        )

        def fixture_config_path(value: str | Path) -> Path:
            candidate = Path(value)
            return candidate if candidate.is_relative_to(tmp_path) and candidate.is_file() else config_path

        monkeypatch.setattr(mini_swe_app_module, "get_config_path", fixture_config_path)
        # No inherited credentials should affect the fixture's provider configuration.
        for name in (OPENSANDBOX_API_KEY_ENV, E2B_API_KEY_ENV, E2B_HEADERS_ENV, "NEMO_GYM_E2B_API_HEADERS"):
            monkeypatch.delenv(name, raising=False)

        class RayTransport:
            """Run the supplied worker locally with the environment a Ray worker would receive."""

            def __init__(self) -> None:
                self.runtime_env: dict[str, Any] = {}
                self.num_cpus: float | None = None

            def options(
                self,
                *,
                num_cpus: float | None = None,
                runtime_env: dict[str, Any] | None = None,
            ) -> "RayTransport":
                self.num_cpus = num_cpus
                self.runtime_env = runtime_env or {}
                return self

            def remote(self, runner: Callable[..., dict[str, Any]], params: dict[str, Any]) -> FakeObjectRef:
                with monkeypatch.context() as worker_env:
                    for name, value in self.runtime_env.get("env_vars", {}).items():
                        worker_env.setenv(name, value)
                    return FakeObjectRef(runner(**params))

        monkeypatch.setattr(mini_swe_app_module, "runner_ray_remote", RayTransport())
        monkeypatch.chdir(tmp_path)
        config = create_test_config()
        config.sandbox_provider = deepcopy(provider)
        config.step_limit = 7
        client = ServerClient(
            head_server_config=BaseServerConfig(host="127.0.0.1", port=11000),
            global_config_dict=OmegaConf.create(
                {
                    "policy_model_name": "fixture-model",
                    "test_model": {
                        "responses_api_models": {
                            "vllm_model": {"entrypoint": "app.py", "host": "127.0.0.1", "port": 8333}
                        }
                    },
                }
            ),
        )
        server = MiniSWEAgent(config=config, server_client=client)
        response = TestClient(server.setup_webserver()).post(
            "/run",
            json={
                "instance_id": "django__django-123",
                "problem_statement": "Fix the bug",
                "subset": "verified",
                "split": "test",
                "policy_api_key": policy_key,
                "responses_create_params": {"input": []},
            },
        )

        assert response.status_code == 200
        result = response.json()
        assert result["instance_id"] == "django__django-123"
        assert result["reward"] == 1.0
        assert result["response"]["model"] == "fixture-model"
        assert result["responses_create_params"]["input"][1]["content"] == "Fix the bug"
        calls = [item for item in result["response"]["output"] if item["type"] == "function_call"]
        assert [json.loads(call["arguments"])["command"] for call in calls] == ["echo first", "submit"]
        assert any(
            item["type"] == "function_call_output" and "first step works" in item["output"]
            for item in result["response"]["output"]
        )
        assert len(holder["calls"]) == 2
        assert all(call["api_key"] == policy_key for call in holder["calls"])
        assert all(call["base_url"] == "http://127.0.0.1:8333/v1" for call in holder["calls"])
        expected_provider = deepcopy(provider)
        if "e2b" in expected_provider:
            assert holder["e2b_sdk_key"] == expected_provider["e2b"]["connection"].pop("api_key")
        assert holder["env"].config.provider == expected_provider
        assert server.config.sandbox_provider == provider
        trajectory_files = list((tmp_path / "results").rglob("*.traj.json"))
        assert len(trajectory_files) == 1
        final_text = trajectory_files[0].read_text()
        for text in (holder["after_first_step"], final_text):
            assert policy_key not in text
            for value in json.dumps(provider).split('"'):
                if value.startswith("FAKE-"):
                    assert value not in text
            saved = json.loads(text)
            assert saved["info"]["config"]["environment"]["provider"] == {name: {} for name in provider}
            assert saved["info"]["config"]["model"]["model_kwargs"]["temperature"] == 0.5
            assert saved["messages"][1]["content"] == "Fix the bug"
        trajectory = json.loads(final_text)
        assert trajectory["instance_id"] == "django__django-123"
        assert trajectory["info"]["exit_status"] == "submitted"
        assert trajectory["info"]["model_stats"]["api_calls"] == 2
        assert trajectory["info"]["mini_version"] == "2.1.0"

    def test_run_mini_swe_v2_keeps_policy_api_key_out_of_trajectory(self, monkeypatch, tmp_path) -> None:
        pytest.importorskip("minisweagent.agents.default")
        litellm = pytest.importorskip("litellm")
        import minisweagent.environments

        policy_api_key = "policy-fixture-value"  # pragma: allowlist secret
        completion_kwargs: list[dict[str, Any]] = []

        def completion(**kwargs: Any) -> Any:
            completion_kwargs.append(kwargs)
            return litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "no tool call"}}])

        class FakeEnv:
            def get_template_vars(self) -> dict[str, Any]:
                return {}

            def serialize(self) -> dict[str, Any]:
                return {}

        config_path = tmp_path / "swebench.yaml"
        config_path.write_text(
            yaml.safe_dump({"agent": {"system_template": "sys", "instance_template": "{{ task }}"}}),
            encoding="utf-8",
        )
        monkeypatch.setattr(litellm, "completion", completion)
        monkeypatch.setattr(minisweagent.environments, "get_environment", lambda _config: FakeEnv())
        monkeypatch.setattr(mini_swe_app_module, "get_config_path", lambda _config: config_path)
        monkeypatch.setattr(mini_swe_app_module, "_run_eval_v2", lambda **_kwargs: {})

        _run_mini_swe_v2(
            instance_dict={"instance_id": "django__django-123", "problem_statement": "Fix the bug"},
            output=str(tmp_path / "out"),
            config="swebench",
            model="hosted_vllm/model",
            api_key=policy_api_key,
            base_url="http://model/v1",
            subset="verified",
            step_timeout=30,
            eval_timeout=60,
            step_limit=1,
            run_golden=False,
        )

        assert [kwargs["api_key"] for kwargs in completion_kwargs] == [policy_api_key]
        trajectories = list((tmp_path / "out").rglob("*.traj.json"))
        assert len(trajectories) == 1
        trajectory = json.loads(trajectories[0].read_text())
        assert trajectory["info"]["config"]["model"]["model_kwargs"]["base_url"] == "http://model/v1"
        for path in (tmp_path / "out").rglob("*"):
            if path.is_file():
                assert policy_api_key not in path.read_text(), path

    @patch("responses_api_agents.mini_swe_agent_2.app.get_first_server_config_dict")
    @patch("responses_api_agents.mini_swe_agent_2.app.get_config_path")
    @patch("responses_api_agents.mini_swe_agent_2.app.runner_ray_remote")
    async def test_run_successful_execution(
        self,
        mock_runner_ray_remote,
        mock_get_config_path,
        mock_get_first_server_config_dict,
    ) -> None:
        """Test successful execution of the run method with mocked run_mini_swe."""

        config = create_test_config()
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEAgent(config=config, server_client=mock_server_client)

        setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict)
        # The rollout prefix is only applied when model-call capture is enabled.
        mock_server_client.global_config_dict["observability_enabled"] = True
        setup_config_path_mock(mock_get_config_path)
        setup_run_mini_swe_mock(mock_runner_ray_remote)

        run_request = MiniSWEAgentRunRequest.model_validate(
            create_run_request().model_dump() | {TASK_INDEX_KEY_NAME: 2, ROLLOUT_INDEX_KEY_NAME: 1}
        )

        response = await server.run(run_request)

        assert_run_response(response)

        assert_run_mini_swe_called(mock_runner_ray_remote)
        assert mock_runner_ray_remote.options.return_value.remote.call_args.args[1]["base_url"] == (
            "http://0.0.0.0:8080/ng-rollout/2-1/v1"
        )

    @patch("responses_api_agents.mini_swe_agent_2.app.get_first_server_config_dict")
    @patch("responses_api_agents.mini_swe_agent_2.app.get_config_path")
    @patch("responses_api_agents.mini_swe_agent_2.app.runner_ray_remote")
    async def test_run_writes_generation_params_to_config(
        self,
        mock_runner_ray_remote,
        mock_get_config_path,
        mock_get_first_server_config_dict,
        tmp_path,
        monkeypatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        config = create_test_config()
        config.tool_choice = "bash"
        config.sandbox_provider = {
            "opensandbox": {
                "connection": {
                    "domain": "sandbox.example",
                    "api_key": "fixture-value",  # pragma: allowlist secret
                }
            }
        }
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEAgent(config=config, server_client=mock_server_client)

        setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict)
        setup_config_path_mock(mock_get_config_path)
        setup_run_mini_swe_mock(mock_runner_ray_remote)

        run_request = create_run_request(
            temperature=0.6,
            top_p=0.95,
            max_output_tokens=49152,
            metadata={
                "extra_body": '{"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0}',
                "chat_template_kwargs": '{"enable_thinking":true}',
            },
        )

        await server.run(run_request)

        runtime_env = mock_runner_ray_remote.options.call_args.kwargs["runtime_env"]
        assert runtime_env["env_vars"] == {OPENSANDBOX_API_KEY_ENV: "fixture-value"}  # pragma: allowlist secret
        call_args = mock_runner_ray_remote.options.return_value.remote.call_args
        params = call_args.args[1]
        generated_config = yaml.safe_load(Path(params["config"]).read_text())
        assert "api_key" not in generated_config["environment"]["provider"]["opensandbox"]["connection"]
        model_kwargs = generated_config["model"]["model_kwargs"]
        assert model_kwargs["temperature"] == 0.6
        assert model_kwargs["top_p"] == 0.95
        assert model_kwargs["max_tokens"] == 49152
        assert "max_output_tokens" not in model_kwargs
        assert model_kwargs["tool_choice"] == {"type": "function", "function": {"name": "bash"}}
        assert model_kwargs["extra_body"] == {
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "chat_template_kwargs": {"enable_thinking": True},
        }

    @patch("responses_api_agents.mini_swe_agent_2.app.get_first_server_config_dict")
    @patch("responses_api_agents.mini_swe_agent_2.app.get_config_path")
    @patch("responses_api_agents.mini_swe_agent_2.app.runner_ray_remote")
    async def test_run_keeps_e2b_api_key_out_of_worker_config(
        self,
        mock_runner_ray_remote,
        mock_get_config_path,
        mock_get_first_server_config_dict,
        tmp_path,
        monkeypatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        config = create_test_config()
        config.sandbox_provider = {
            "e2b": {
                "connection": {
                    "api_url": "https://gateway.example",
                    "api_key": "fixture-value",  # pragma: allowlist secret
                },
                "create": {"template": "base"},
            }
        }
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEAgent(config=config, server_client=mock_server_client)

        setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict)
        setup_config_path_mock(mock_get_config_path)
        setup_run_mini_swe_mock(mock_runner_ray_remote)

        await server.run(create_run_request())

        runtime_env = mock_runner_ray_remote.options.call_args.kwargs["runtime_env"]
        assert runtime_env["env_vars"] == {E2B_API_KEY_ENV: "fixture-value"}  # pragma: allowlist secret
        params = mock_runner_ray_remote.options.return_value.remote.call_args.args[1]
        generated_provider = yaml.safe_load(Path(params["config"]).read_text())["environment"]["provider"]
        assert generated_provider["e2b"]["connection"] == {"api_url": "https://gateway.example"}
        assert generated_provider["e2b"]["create"] == {"template": "base"}

    @patch("responses_api_agents.mini_swe_agent_2.app.get_first_server_config_dict")
    @patch("responses_api_agents.mini_swe_agent_2.app.get_config_path")
    @patch("responses_api_agents.mini_swe_agent_2.app.runner_ray_remote")
    async def test_run_resolves_named_sandbox_provider_reference(
        self,
        mock_runner_ray_remote,
        mock_get_config_path,
        mock_get_first_server_config_dict,
        tmp_path,
        monkeypatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        config = create_test_config()
        config.sandbox_provider = "sandbox"
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEAgent(config=config, server_client=mock_server_client)

        mock_server_client.global_config_dict = {
            "policy_model_name": "test_model",
            "sandbox": {
                "default_metadata": {"sandbox-api": "opensandbox-sdk"},
                "opensandbox": {
                    "connection": {
                        "domain": "sandbox.example",
                        "api_key": "fixture-value",  # pragma: allowlist secret
                    }
                },
            },
        }
        mock_get_first_server_config_dict.return_value = {"host": "0.0.0.0", "port": 8080}
        setup_config_path_mock(mock_get_config_path)
        setup_run_mini_swe_mock(mock_runner_ray_remote)

        await server.run(create_run_request())

        runtime_env = mock_runner_ray_remote.options.call_args.kwargs["runtime_env"]
        assert runtime_env["env_vars"] == {OPENSANDBOX_API_KEY_ENV: "fixture-value"}  # pragma: allowlist secret
        call_args = mock_runner_ray_remote.options.return_value.remote.call_args
        params = call_args.args[1]
        generated_config = yaml.safe_load(Path(params["config"]).read_text())
        provider = generated_config["environment"]["provider"]["opensandbox"]
        assert provider["connection"]["domain"] == "sandbox.example"
        assert "api_key" not in provider["connection"]
        # Provider default_metadata flows into the sandbox spec metadata.
        assert generated_config["environment"]["spec"]["metadata"]["sandbox-api"] == "opensandbox-sdk"

    @patch("responses_api_agents.mini_swe_agent_2.app.get_first_server_config_dict")
    @patch("responses_api_agents.mini_swe_agent_2.app.get_config_path")
    @patch("responses_api_agents.mini_swe_agent_2.app.runner_ray_remote")
    async def test_run_failed_execution(
        self,
        mock_runner_ray_remote,
        mock_get_config_path,
        mock_get_first_server_config_dict,
    ) -> None:
        """Test run method when run_mini_swe fails."""

        config = create_test_config()
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEAgent(config=config, server_client=mock_server_client)

        setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict)
        setup_config_path_mock(mock_get_config_path)

        # Awaiting the Ray result raises, standing in for a failed rollout task.
        mock_runner_ray_remote.options.return_value.remote.return_value = FakeObjectRef(
            error=Exception("run_mini_swe failed")
        )

        run_request = create_run_request(instance_id="test_instance_456", temperature=0.3, top_p=0.95)

        with RequestFailureLog.capture() as log:
            response = await server.run(run_request)

        assert_run_response(
            response,
            expected_reward=0.0,
            expected_temperature=0.3,
            expected_top_p=0.95,
            expected_input_length=0,
        )

        (recorded,) = [e for e in log.report.events.values() if e.operation == "scored_despite_failure"]
        assert (recorded.boundary.value, recorded.failure_kind, recorded.stage) == (
            "agent",
            "agent_run_error",
            "agent",
        )
        assert "run_mini_swe failed" in recorded.failure_reason
        assert log.report.failure_id is None

        assert_run_mini_swe_called(mock_runner_ray_remote, instance_id="test_instance_456")

    @patch("responses_api_agents.mini_swe_agent_2.app.get_first_server_config_dict")
    @patch("responses_api_agents.mini_swe_agent_2.app.get_config_path")
    @patch("responses_api_agents.mini_swe_agent_2.app.runner_ray_remote")
    async def test_a_cached_crash_is_recorded_again(
        self,
        mock_runner_ray_remote,
        mock_get_config_path,
        mock_get_first_server_config_dict,
        tmp_path,
        monkeypatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        config = create_test_config().model_copy(update={"skip_if_exists": True})
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEAgent(config=config, server_client=mock_server_client)
        setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict)
        setup_config_path_mock(mock_get_config_path)
        mock_runner_ray_remote.options.return_value.remote.return_value = FakeObjectRef(
            error=Exception("run_mini_swe failed")
        )
        run_request = create_run_request(instance_id="cached_instance")

        with RequestFailureLog.capture() as first:
            await server.run(run_request)
        mock_runner_ray_remote.options.return_value.remote.reset_mock()
        with RequestFailureLog.capture() as replay:
            replayed = await server.run(run_request)

        # The run is not repeated; the cached result is returned with the event it was first saved with.
        mock_runner_ray_remote.options.return_value.remote.assert_not_called()
        assert replayed.reward == 0.0
        assert "ng_saved_failure_report" not in replayed.model_dump()
        original = [e for e in first.report.events.items() if e[1].operation == "scored_despite_failure"]
        cached = [e for e in replay.report.events.items() if e[1].operation == "scored_despite_failure"]
        assert len(cached) == 1 and cached == original
        assert replay.report.failure_id is None

    @patch("responses_api_agents.mini_swe_agent_2.app.get_first_server_config_dict")
    @patch("responses_api_agents.mini_swe_agent_2.app.get_config_path")
    @patch("responses_api_agents.mini_swe_agent_2.app.runner_ray_remote")
    async def test_run_mini_swe_not_found(
        self,
        mock_runner_ray_remote,
        mock_get_config_path,
        mock_get_first_server_config_dict,
    ) -> None:
        config = create_test_config()
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEAgent(config=config, server_client=mock_server_client)

        setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict)
        setup_config_path_mock(mock_get_config_path)

        mock_runner_ray_remote.options.return_value.remote.return_value = FakeObjectRef(
            error=FileNotFoundError("run_mini_swe not found")
        )

        run_request = create_run_request(instance_id="test_instance_789", temperature=0.2, top_p=1.0)

        response = await server.run(run_request)

        assert_run_response(
            response,
            expected_reward=0.0,
            expected_temperature=0.2,
            expected_top_p=1.0,
            expected_input_length=0,
        )

        assert_run_mini_swe_called(mock_runner_ray_remote, instance_id="test_instance_789")

    async def test_responses_not_implemented(self) -> None:
        config = create_test_config()
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEAgent(config=config, server_client=mock_server_client)

        request_body = NeMoGymResponseCreateParamsNonStreaming(temperature=0.7, top_p=0.9, input=[])

        with pytest.raises(NotImplementedError):
            await server.responses(request_body)

    async def test_aggregate_metrics_includes_eval_results(self) -> None:
        config = create_test_config()
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEAgent(config=config, server_client=mock_server_client)

        responses = [
            {
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "instance_id": "task-a",
                "reward": 1.0,
                "metadata": {
                    "instance_id": "task-a",
                    "eval_report": {
                        "task-a": {
                            "resolved": True,
                            "patch_successfully_applied": True,
                            "tests_status": {
                                "FAIL_TO_PASS": {"success": ["test-a"], "failure": []},
                                "PASS_TO_PASS": {"success": ["test-b"], "failure": []},
                            },
                        }
                    },
                },
            },
            {
                TASK_INDEX_KEY_NAME: 0,
                ROLLOUT_INDEX_KEY_NAME: 1,
                "instance_id": "task-a",
                "reward": 0.0,
                "metadata": {
                    "instance_id": "task-a",
                    "eval_report": {
                        "task-a": {
                            "resolved": False,
                            "patch_successfully_applied": True,
                            "tests_status": {
                                "FAIL_TO_PASS": {"success": [], "failure": ["test-a"]},
                                "PASS_TO_PASS": {"success": ["test-b"], "failure": []},
                            },
                        }
                    },
                },
            },
            {
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "instance_id": "task-b",
                "reward": 0.0,
                "metadata": {"error": "boom"},
            },
            {
                TASK_INDEX_KEY_NAME: 1,
                ROLLOUT_INDEX_KEY_NAME: 1,
                "instance_id": "task-b",
                "reward": 0.0,
                "metadata": {"error": "boom"},
            },
        ]

        result = await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=responses))

        assert result.agent_metrics["pass@2/accuracy"] == pytest.approx(50.0)
        assert result.agent_metrics["resolved_task_count"] == 1
        assert result.agent_metrics["eval_error_rollout_count"] == 2
        assert result.agent_metrics["tests_status/fail_to_pass_success"] == 1
        assert result.key_metrics["pass@2/accuracy"] == pytest.approx(50.0)

        groups = {group[TASK_INDEX_KEY_NAME]: group for group in result.group_level_metrics}
        assert groups[0]["instance_id"] == "task-a"
        assert groups[0]["resolved"] is True
        assert groups[0]["tests_status_rollout_count"] == 2
        assert groups[1]["instance_id"] == "task-b"
        assert groups[1]["eval_error_rollout_count"] == 2

    def test_endpoints_registration(self) -> None:
        config = create_test_config()
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEAgent(config=config, server_client=mock_server_client)

        app = server.setup_webserver()
        client = TestClient(app, raise_server_exceptions=False)

        response = client.post("/v1/responses", json={"temperature": 0.7, "top_p": 0.9, "input": []})
        assert response.status_code == 500

        run_response = client.post("/run", json={})
        assert run_response.status_code != 404

        aggregate_response = client.post("/aggregate_metrics", json={"verify_responses": []})
        assert aggregate_response.status_code == 200

    def test_ray_task_num_cpus_default_and_validation(self) -> None:
        base = create_test_config()
        assert base.ray_task_num_cpus == 0.25

        for value in (0, 0.0, 0.05, 1.5):
            cfg = MiniSWEAgentConfig(**(base.model_dump() | {"ray_task_num_cpus": value}))
            assert cfg.ray_task_num_cpus == value

        for invalid in (-0.1, -1, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValidationError):
                MiniSWEAgentConfig(**(base.model_dump() | {"ray_task_num_cpus": invalid}))

    @pytest.mark.parametrize("ray_task_num_cpus", [0.0, 0.05, 1.0])
    @pytest.mark.parametrize("has_env_vars", [False, True])
    @patch("responses_api_agents.mini_swe_agent_2.app.get_first_server_config_dict")
    @patch("responses_api_agents.mini_swe_agent_2.app.get_config_path")
    @patch("responses_api_agents.mini_swe_agent_2.app.runner_ray_remote")
    async def test_run_passes_ray_task_num_cpus_option(
        self,
        mock_runner_ray_remote,
        mock_get_config_path,
        mock_get_first_server_config_dict,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ray_task_num_cpus: float,
        has_env_vars: bool,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        config = create_test_config()
        config.ray_task_num_cpus = ray_task_num_cpus
        if has_env_vars:
            config.sandbox_provider = {
                "opensandbox": {
                    "connection": {
                        "domain": "sandbox.example",
                        "api_key": "fixture-value",  # pragma: allowlist secret
                    }
                }
            }
        mock_server_client = MagicMock(spec=ServerClient)
        server = MiniSWEAgent(config=config, server_client=mock_server_client)

        setup_server_client_mocks(mock_server_client, mock_get_first_server_config_dict)
        setup_config_path_mock(mock_get_config_path)
        setup_run_mini_swe_mock(mock_runner_ray_remote)

        await server.run(create_run_request())

        mock_runner_ray_remote.remote.assert_not_called()
        mock_runner_ray_remote.options.assert_called_once()
        options_kwargs = mock_runner_ray_remote.options.call_args.kwargs
        assert options_kwargs["num_cpus"] == ray_task_num_cpus
        if has_env_vars:
            assert options_kwargs["runtime_env"]["env_vars"] == {
                OPENSANDBOX_API_KEY_ENV: "fixture-value"  # pragma: allowlist secret
            }
        else:
            assert "runtime_env" not in options_kwargs
        mock_runner_ray_remote.options.return_value.remote.assert_called_once()

    @pytest.mark.parametrize(
        ("cluster_cpus", "concurrency", "ray_task_num_cpus", "expected_cap"),
        [
            (8.0, 64, 0.25, 32),
            (8.0, 32, 0.25, None),
            (8.0, 64, 0.0, None),
            (0.0, 4, 0.25, 0),
        ],
    )
    def test_startup_warns_when_ray_cpus_cap_rollouts_below_concurrency(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        cluster_cpus: float,
        concurrency: int,
        ray_task_num_cpus: float,
        expected_cap: int | None,
    ) -> None:
        config = create_test_config().model_copy(
            update={"concurrency": concurrency, "ray_task_num_cpus": ray_task_num_cpus}
        )
        monkeypatch.setattr(mini_swe_app_module.ray, "is_initialized", lambda: True)
        monkeypatch.setattr(mini_swe_app_module.ray, "cluster_resources", lambda: {"CPU": cluster_cpus})

        with caplog.at_level(logging.WARNING, logger=mini_swe_app_module.__name__):
            MiniSWEAgent(config=config, server_client=MagicMock(spec=ServerClient))

        warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
        if expected_cap is not None:
            assert len(warnings) == 1
            message = warnings[0].getMessage()
            assert f"{cluster_cpus:g} CPU(s)" in message
            assert f"ray_task_num_cpus={ray_task_num_cpus:g}" in message
            assert f"caps concurrent rollouts at {expected_cap}" in message
            assert f"concurrency={concurrency}" in message
        else:
            assert warnings == []

    def test_startup_skips_ray_warning_when_ray_not_initialized(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        cluster_resources = MagicMock(return_value={"CPU": 1.0})
        monkeypatch.setattr(mini_swe_app_module.ray, "is_initialized", lambda: False)
        monkeypatch.setattr(mini_swe_app_module.ray, "cluster_resources", cluster_resources)

        with caplog.at_level(logging.WARNING, logger=mini_swe_app_module.__name__):
            MiniSWEAgent(config=create_test_config(), server_client=MagicMock(spec=ServerClient))

        cluster_resources.assert_not_called()
        assert caplog.records == []
