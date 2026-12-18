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
"""Unit tests for the OSWorld rollout client.

The fake env and fake agent keep these tests independent from OSWorld,
Docker, QEMU, and model servers.
"""

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

from responses_api_agents.osworld_agent import client as osworld_client
from responses_api_agents.osworld_agent import remote_environment as osworld_remote
from responses_api_agents.osworld_agent import taskgen_plugins
from responses_api_agents.osworld_agent.runtime_errors import (
    OSWorldActionTimeoutError,
    OSWorldGuestStartTimeoutError,
    OSWorldModelTimeoutError,
)


class FakeController:
    def __init__(self) -> None:
        self.started = 0
        self.ended_paths: List[str] = []
        self.setup_commands: List[Dict[str, Any]] = []

    def _execute_setup(self, command: List[str], **kwargs: Any) -> Dict[str, Any]:
        self.setup_commands.append({"command": command, **kwargs})
        return {
            "returncode": 0,
            "output": osworld_client._IDLE_INHIBITOR_OK,
            "error": "",
        }

    def start_recording(self) -> None:
        self.started += 1
        return None

    def end_recording(self, path: str) -> None:
        self.ended_paths.append(path)
        return None


class FakeEnv:
    instances: List["FakeEnv"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.controller = FakeController()
        self.setup_controller = self.controller
        self.vm_ip = "127.0.0.1"
        self.actions: List[Any] = []
        FakeEnv.instances.append(self)

    def reset(self, task_config: Dict[str, Any]) -> Dict[str, Any]:
        self.task_config = task_config
        return self._get_obs()

    def _get_obs(self) -> Dict[str, Any]:
        return {"screenshot": b"not-black", "accessibility_tree": "<tree />"}

    def step(self, action: Any, _pause: float):
        self.actions.append(action)
        done = action == "DONE" or (isinstance(action, dict) and action.get("action_type") == "DONE")
        return self._get_obs(), 1.0 if done else 0.0, done, {"done": done}

    def evaluate(self) -> float:
        return 1.0 if self.actions else 0.0

    def close(self) -> None:
        self.closed = True


class FakePromptAgent:
    call_llm_responses: List[str] = []
    next_actions: List[Any] = [{"action_type": "DONE"}]

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.reset_calls = []

    def reset(self, *_args: Any, **kwargs: Any) -> None:
        self.reset_calls.append(kwargs)

    def predict(self, instruction: str, obs: Dict[str, Any]):
        response = self.call_llm(
            {
                "model": self.kwargs["model"],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": instruction},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                        ],
                    }
                ],
                "max_tokens": self.kwargs["max_tokens"],
                "temperature": self.kwargs["temperature"],
                "top_p": self.kwargs["top_p"],
            }
        )
        FakePromptAgent.call_llm_responses.append(response)
        assert obs["screenshot"] == b"not-black"
        return response, list(self.next_actions)


class FakePointerAgent:
    instances: List["FakePointerAgent"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.reset_calls = []
        self.predict_calls = 0
        self.log_usage_calls = 0
        FakePointerAgent.instances.append(self)

    def reset(self, instruction: str, task_logger: Any, task_results_dir: str) -> None:
        self.reset_calls.append(
            {
                "instruction": instruction,
                "task_logger": task_logger,
                "task_results_dir": task_results_dir,
            }
        )

    def predict(self, obs: Dict[str, Any]):
        self.predict_calls += 1
        assert obs["screenshot"] == b"not-black"
        return "Pointer response", [{"action_type": "DONE"}]

    def log_usage(self) -> None:
        self.log_usage_calls += 1


class FakeM3Agent:
    instances: List["FakeM3Agent"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.reset_calls = []
        self.api_log_dirs: List[str] = []
        self.predict_calls = 0
        FakeM3Agent.instances.append(self)

    def reset(self, *_args: Any, **kwargs: Any) -> None:
        self.reset_calls.append(kwargs)

    def set_api_log_dir(self, path: str) -> None:
        self.api_log_dirs.append(path)

    def predict(self, instruction: str, obs: Dict[str, Any]):
        self.predict_calls += 1
        assert instruction == "Use official M3Agent."
        assert obs["screenshot"] == b"not-black"
        # Match the real OSWorld M3Agent, which returns a mutable two-item list.
        return ["M3 response", ["DONE"]]


class FakeNemotronAgent:
    instances: List["FakeNemotronAgent"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.reset_calls = 0
        FakeNemotronAgent.instances.append(self)

    def reset(self, *_args: Any, **_kwargs: Any) -> None:
        self.reset_calls += 1

    def predict(self, instruction: str, obs: Dict[str, Any]):
        response = self.call_llm(
            {
                "model": self.kwargs["model"],
                "messages": [{"role": "user", "content": instruction}],
                "_nemo_gym_return_message": True,
            },
            self.kwargs["model"],
        )
        assert obs["screenshot"] == b"not-black"
        return response["content"], ["DONE"], {"thought": response["reasoning_content"]}


class FakeQwenAgent:
    instances: List["FakeQwenAgent"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.reset_calls = 0
        FakeQwenAgent.instances.append(self)

    def reset(self, *_args: Any, **_kwargs: Any) -> None:
        self.reset_calls += 1

    def predict(self, instruction: str, obs: Dict[str, Any]):
        response = self.call_llm(
            {
                "model": self.kwargs["model"],
                "messages": [{"role": "user", "content": instruction}],
            },
            self.kwargs["model"],
        )
        assert obs["screenshot"] == b"not-black"
        return response, ["pyautogui.click(1, 2)", "pyautogui.press('enter')", "DONE"]


class FakePointerEnv(FakeEnv):
    def evaluate(self, eval_logger: Any) -> float:
        assert eval_logger is not None
        return 1.0 if self.actions else 0.0


def _patch_client_for_fake_runtime(monkeypatch) -> None:
    FakeEnv.instances.clear()
    FakePromptAgent.call_llm_responses.clear()
    FakePromptAgent.next_actions = [{"action_type": "DONE"}]
    FakePointerAgent.instances.clear()
    FakeM3Agent.instances.clear()
    FakeNemotronAgent.instances.clear()
    FakeQwenAgent.instances.clear()

    def fake_load_attr(import_path: str):
        if import_path == "fake.FakeEnv":
            return FakeEnv
        if import_path == "fake.FakePointerEnv":
            return FakePointerEnv
        if import_path == osworld_client.SANDBOX_POINTER_DESKTOP_ENV_CLASS:
            return FakePointerEnv
        if import_path == "fake.FakePromptAgent":
            return FakePromptAgent
        if import_path == "fake.FakePointerAgent":
            return FakePointerAgent
        if import_path == "fake.FakeM3Agent":
            return FakeM3Agent
        if import_path == "fake.FakeNemotronAgent":
            return FakeNemotronAgent
        if import_path == "fake.FakeQwenAgent":
            return FakeQwenAgent
        raise AssertionError(f"unexpected import path: {import_path}")

    monkeypatch.setattr(osworld_client, "load_attr", fake_load_attr)
    monkeypatch.setattr(osworld_client.time, "sleep", lambda _seconds: None)
    monkeypatch.setenv("OSWORLD_COLD_BOOT_MIN_PNG_BYTES", "1")


def test_prompt_agent_template_escape_preserves_json_and_password_placeholder() -> None:
    template = """Password: {CLIENT_PASSWORD}
{
    "action_type": "click",
    "x": 1
}
"""

    escaped = osworld_client._escape_prompt_agent_format_template(template)

    assert (
        escaped.format(CLIENT_PASSWORD="pw")  # pragma: allowlist secret
        == """Password: pw
{
    "action_type": "click",
    "x": 1
}
"""
    )


def test_prompt_agent_computer_13_action_normalization() -> None:
    assert osworld_client._normalize_prompt_agent_computer_13_action(
        {"action_type": "LEFT_CLICK", "x": 753, "varies": 45}
    ) == {"action_type": "CLICK", "parameters": {"x": 753, "y": 45, "button": "left"}}

    assert osworld_client._normalize_prompt_agent_computer_13_action(
        {"action_type": "TYPE", "parameters": {"text": "hello"}}
    ) == {"action_type": "TYPING", "parameters": {"text": "hello"}}

    assert osworld_client._normalize_prompt_agent_computer_13_action(
        {"action_type": "CLICK", "parameters": {"click_type": "RIGHT", "x": 1, "y": 2}}
    ) == {"action_type": "CLICK", "parameters": {"x": 1, "y": 2, "button": "right"}}

    assert osworld_client._normalize_prompt_agent_computer_13_action(
        {"action_type": "TRIPLE_CLICK", "parameters": {"x": 1, "y": 2}}
    ) == {"action_type": "CLICK", "parameters": {"x": 1, "y": 2, "button": "left", "num_clicks": 3}}


def test_m3_native_tool_use_is_translated_to_upstream_text_protocol() -> None:
    raw_response = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="Inspect the screenshot."),
            SimpleNamespace(
                type="tool_use",
                name="computer",
                input={"action": "left_click", "coordinate": [516, 71]},
            ),
            SimpleNamespace(type="text", text="Action: Click the address bar."),
        ]
    )

    class Agent:
        def _call_llm(self, _messages):
            return "Action: Click the address bar.", raw_response

    agent = Agent()
    osworld_client._patch_m3_native_tool_use(agent)
    osworld_client._patch_m3_native_tool_use(agent)

    text, returned_response = agent._call_llm([])

    assert returned_response is raw_response
    assert text.count("<tool_call>") == 1
    assert '"name": "computer"' in text
    assert '"arguments": {"action": "left_click", "coordinate": [516, 71]}' in text


def test_gym_policy_runner_preserves_existing_pyautogui_flow(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    def model_fn(_system: str, instruction: str, history: List[Dict[str, Any]]) -> str:
        assert instruction == "Finish the task."
        assert len(history) == 1
        return "```DONE```"

    result = osworld_client.run_osworld_task(
        {"id": "task-1", "instruction": "Finish the task."},
        model_fn=model_fn,
        env_class_path="fake.FakeEnv",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.reward == 1.0
    assert result.finished is True
    assert result.steps[0].actions == ["DONE"]
    assert FakeEnv.instances[0].kwargs["action_space"] == "pyautogui"
    assert FakeEnv.instances[0].kwargs["enable_proxy"] is False
    assert FakeEnv.instances[0].actions == ["DONE"]


@pytest.mark.parametrize(
    "code",
    [
        "if True:\n    marker.append('ran')",
        "for i in range(1):\n    marker.append('ran')",
        "while not marker:\n    marker.append('ran')",
        "with contextlib.nullcontext():\n    marker.append('ran')",
        "try:\n    marker.append('ran')\nexcept Exception:\n    pass",
        "def action():\n    marker.append('ran')\naction()",
    ],
)
def test_super35_executes_compound_python_after_controller_preamble(monkeypatch, code: str) -> None:
    from responses_api_agents.osworld_agent.adapter_agents import OSWorldProtocolAgent

    _patch_client_for_fake_runtime(monkeypatch)
    load_attr = osworld_client.load_attr
    monkeypatch.setattr(
        osworld_client,
        "load_attr",
        lambda path: OSWorldProtocolAgent if path.endswith(".OSWorldProtocolAgent") else load_attr(path),
    )
    preamble = "import contextlib; marker = []; "
    with pytest.raises(SyntaxError):
        compile(preamble + code, "<old-controller>", "exec")

    def step(self, action, pause):
        self.actions.append(action)
        namespace = {}
        exec(preamble + action, namespace)
        assert namespace["marker"] == ["ran"]
        return self._get_obs(), 0.0, False, {}

    monkeypatch.setattr(FakeEnv, "step", step)
    response = {
        "content": f"<tool_call><function=exec_py><parameter=code_block>{code}</parameter></function></tool_call>"
    }
    result = osworld_client.run_osworld_task(
        {"id": "compound-python", "instruction": "Execute a compound statement."},
        model_fn=lambda *_: "unused",
        runner_name="nemotron_super35_agent",
        env_class_path="fake.FakeEnv",
        messages_model_fn=lambda *_: response,
        max_steps=1,
        sleep_after_execution=0,
        task_timeout=10,
    )
    assert result.error is None
    step_record = result.steps[0]
    assert step_record.info["agent"]["original_code"] == code
    assert step_record.info["agent"]["model_calls"][0]["response"] == response
    assert step_record.info["python_execution"] == "exec"
    assert step_record.actions[0] != FakeEnv.instances[0].actions[0]
    assert step_record.info["execution_action"] == FakeEnv.instances[0].actions[0]


@pytest.mark.parametrize(
    "failure_stage", [None, "registration", "reset", "rollout", "evaluate", "close", "close_cancel"]
)
def test_task_plugins_are_cleaned_before_reusing_a_worker(monkeypatch, failure_stage) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    getters = ModuleType("desktop_env.evaluators.getters")
    metrics = ModuleType("desktop_env.evaluators.metrics")
    evaluators = ModuleType("desktop_env.evaluators")
    evaluators.getters, evaluators.metrics = getters, metrics
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators", evaluators)
    monkeypatch.setitem(sys.modules, getters.__name__, getters)
    monkeypatch.setitem(sys.modules, metrics.__name__, metrics)
    monkeypatch.setattr(taskgen_plugins, "_REGISTERED", {})
    monkeypatch.setattr(taskgen_plugins, "_INSTALLED", [], raising=False)

    def generated_task(value: float) -> Dict[str, Any]:
        modules = {
            "getters": "def get_shared(env, config):\n    return config\n",
            "metrics": f"def check_shared(*args):\n    return {value!r}\n",
        }
        return {
            "id": "generated-task",
            "instruction": "Finish the task.",
            "taskgen_plugins": {
                "schema": taskgen_plugins.SCHEMA,
                "getters": ["shared"],
                "metrics": ["check_shared"],
                "modules": modules,
                "sha256": taskgen_plugins.plugin_digest(modules),
            },
        }

    def fail(*args: Any, **kwargs: Any) -> None:
        if failure_stage == "close_cancel":
            raise KeyboardInterrupt("cancelled while closing environment")
        raise RuntimeError(f"injected {failure_stage} failure")

    def evaluate(_env: FakeEnv) -> float:
        return metrics.check_shared()

    monkeypatch.setattr(FakeEnv, "evaluate", evaluate)
    with monkeypatch.context() as scoped:
        task = generated_task(1.0)
        if failure_stage == "registration":
            task["taskgen_plugins"]["metrics"].append("missing_metric")
        if failure_stage in {"reset", "evaluate", "close"}:
            scoped.setattr(FakeEnv, failure_stage, fail)
        elif failure_stage == "close_cancel":
            scoped.setattr(FakeEnv, "close", fail)
        with pytest.raises(KeyboardInterrupt) if failure_stage == "close_cancel" else nullcontext():
            result = osworld_client.run_osworld_task(
                task,
                model_fn=fail if failure_stage == "rollout" else lambda *_args: "```DONE```",
                env_class_path="fake.FakeEnv",
                sleep_after_execution=0,
            )
            if failure_stage is None:
                assert result.score == 1.0
            elif failure_stage != "close":
                assert result.error is not None

    assert not hasattr(getters, "get_shared")
    assert not hasattr(metrics, "check_shared")
    assert taskgen_plugins._REGISTERED == {}
    assert taskgen_plugins._INSTALLED == []

    # Same process, same function names, different evaluator implementation.
    next_result = osworld_client.run_osworld_task(
        generated_task(0.25),
        model_fn=lambda *_args: "```DONE```",
        env_class_path="fake.FakeEnv",
        sleep_after_execution=0,
    )
    assert next_result.score == 0.25
    assert next_result.error is None
    assert not hasattr(metrics, "check_shared")


def test_guest_idle_inhibitor_uses_non_login_shell_without_changing_settings() -> None:
    controller = FakeController()

    osworld_client._install_guest_idle_inhibitor(controller, osworld_client.LOG)

    script = osworld_client._IDLE_INHIBITOR_SCRIPT
    assert 'DBUS_SESSION_BUS_ADDRESS="unix:path=$bus_path"' in script
    assert "gnome-session-inhibit" in script
    assert "--inhibit idle" in script
    assert "org.gnome.SessionManager.IsInhibited 8" in script
    assert "gsettings" not in script
    assert controller.setup_commands == [
        {
            "command": ["/bin/bash", "-c", script],
            "expected_returncodes": [0],
        }
    ]


def test_guest_idle_inhibitor_failure_aborts_before_pointer_starts(monkeypatch, tmp_path: Path) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setenv("OSWORLD_POINTER_RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(
        FakeController,
        "_execute_setup",
        lambda self, command, **kwargs: {
            "returncode": 20,
            "output": "",
            "error": "DBus user session is unavailable",
        },
    )

    result = osworld_client.run_osworld_task(
        {"id": "task-idle-inhibitor", "instruction": "Use Pointer."},
        model_fn=lambda *_args: pytest.fail("model must not run"),
        runner_name="pointer_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakePointerAgent",
        sandbox_provider_config={"docker": {}},
        sandbox_spec={"image": "docker://osworld@sha256:fixed"},
        vm_path="/assets/Ubuntu.qcow2",
        policy_base_url="https://inference-api.nvidia.com",
        policy_api_key="test-key",  # pragma: allowlist secret
        policy_model_name="azure/anthropic/claude-opus-4-7",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.mask_sample is True
    assert "DBus user session is unavailable" in (result.error or "")
    assert FakePointerAgent.instances == []


def test_gym_sandbox_backend_is_passed_as_plain_env_configuration(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    result = osworld_client.run_osworld_task(
        {"id": "task-sandbox", "instruction": "Finish the task."},
        model_fn=lambda *_args: "```DONE```",
        env_class_path="fake.FakeEnv",
        sandbox_provider_config={"docker": {"create": {"use_init": False}}},
        sandbox_spec={"image": "docker://osworld@sha256:fixed"},
        sandbox_vm_path="/assets/Ubuntu.qcow2",
        sandbox_require_kvm=True,
        sandbox_ready_timeout_s=123,
        sandbox_ready_poll_s=0.25,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.finished is True
    kwargs = FakeEnv.instances[0].kwargs
    assert kwargs["sandbox_provider"] == {"docker": {"create": {"use_init": False}}}
    assert kwargs["sandbox_spec"]["image"] == "docker://osworld@sha256:fixed"
    assert kwargs["path_to_vm"] == "/assets/Ubuntu.qcow2"
    assert kwargs["sandbox_require_kvm"] is True
    assert kwargs["sandbox_ready_timeout_s"] == 123
    assert kwargs["sandbox_ready_poll_s"] == 0.25


def test_opensandbox_pool_backend_preserves_sdk_compatibility_image(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    result = osworld_client.run_osworld_task(
        {"id": "task-opensandbox", "instruction": "Finish the task."},
        model_fn=lambda *_args: "```DONE```",
        env_class_path="fake.FakeEnv",
        sandbox_provider_config={"opensandbox": {"connection": {}}},
        sandbox_spec={
            "image": "busybox:1.36",
            "provider_options": {
                "extensions": {"poolRef": "osworld-kvm"},
            },
        },
        vm_path="/opensandbox/Ubuntu.qcow2",
        sandbox_require_kvm=False,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.finished is True
    kwargs = FakeEnv.instances[0].kwargs
    assert kwargs["sandbox_provider"] == {
        "opensandbox": {"connection": {}},
    }
    assert kwargs["sandbox_spec"]["image"] == "busybox:1.36"
    assert kwargs["sandbox_spec"]["provider_options"]["extensions"]["poolRef"] == ("osworld-kvm")
    assert kwargs["path_to_vm"] == "/opensandbox/Ubuntu.qcow2"
    assert kwargs["sandbox_require_kvm"] is False


def test_pointer_gym_sandbox_uses_pointer_environment(monkeypatch, tmp_path: Path) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setenv("OSWORLD_POINTER_RESULTS_DIR", str(tmp_path))

    result = osworld_client.run_osworld_task(
        {"id": "task-pointer-sandbox", "instruction": "Use Pointer."},
        model_fn=lambda *_args: pytest.fail("pointer_agent must not use model_fn"),
        runner_name="pointer_agent",
        agent_class_path="fake.FakePointerAgent",
        sandbox_provider_config={"docker": {}},
        sandbox_spec={"image": "docker://osworld@sha256:fixed"},
        policy_base_url="https://inference-api.nvidia.com",
        policy_api_key="test-key",  # pragma: allowlist secret
        policy_model_name="azure/anthropic/claude-opus-4-7",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.finished is True
    env = FakeEnv.instances[0]
    assert isinstance(env, FakePointerEnv)
    assert env.kwargs["sandbox_provider"] == {"docker": {}}
    assert FakePointerAgent.instances[0].kwargs["env"] is env


def test_explicit_vm_path_is_shared_by_native_and_sandbox_backends(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    result = osworld_client.run_osworld_task(
        {"id": "task-native-vm", "instruction": "Finish the task."},
        model_fn=lambda *_args: "```DONE```",
        env_class_path="fake.FakeEnv",
        vm_path="/assets/Ubuntu.qcow2",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.finished is True
    assert FakeEnv.instances[0].kwargs["path_to_vm"] == "/assets/Ubuntu.qcow2"


def test_conflicting_vm_path_aliases_are_rejected(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    with pytest.raises(ValueError, match="different qcow2"):
        osworld_client.run_osworld_task(
            {"id": "task-conflicting-vm", "instruction": "Finish the task."},
            model_fn=lambda *_args: "```DONE```",
            env_class_path="fake.FakeEnv",
            vm_path="/assets/a.qcow2",
            sandbox_vm_path="/assets/b.qcow2",
        )


def test_gym_sandbox_and_remote_resources_are_mutually_exclusive(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    with pytest.raises(ValueError, match="mutually exclusive"):
        osworld_client.run_osworld_task(
            {"id": "task-invalid", "instruction": "Finish the task."},
            model_fn=lambda *_args: "```DONE```",
            resources_server_url="http://resources.example",
            sandbox_provider_config={"docker": {}},
        )


def test_remote_resources_backend_receives_transport_configuration(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setattr(osworld_remote, "RemoteDesktopEnv", FakeEnv)
    monkeypatch.setattr(
        osworld_client,
        "_stage_setup_cache",
        lambda *_args, **_kwargs: pytest.fail("remote resources own their setup cache"),
    )

    result = osworld_client.run_osworld_task(
        {"id": "task-remote", "instruction": "Finish the task."},
        model_fn=lambda *_args: "```DONE```",
        provider_name="remote_docker",
        env_class_path="fake.FakeEnv",
        resources_server_url="http://resources.example",
        resources_server_auth_token="test-token",  # pragma: allowlist secret
        resources_request_timeout=123,
        resources_connect_timeout=4,
        resources_request_retries=2,
        step_timeout=7,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.finished is True
    kwargs = FakeEnv.instances[0].kwargs
    assert kwargs["resources_server_url"] == "http://resources.example"
    assert kwargs["auth_token"] == "test-token"  # pragma: allowlist secret
    assert kwargs["request_timeout"] == 123
    assert kwargs["connect_timeout"] == 4
    assert kwargs["request_retries"] == 2
    assert kwargs["action_timeout"] == 7
    assert "path_to_vm" not in kwargs


def test_remote_observation_requires_a_valid_png_signature() -> None:
    valid_png = b"\x89PNG\r\n\x1a\nfixture"

    assert (
        osworld_remote.RemoteDesktopEnv._decode_observation(  # noqa: SLF001
            {"screenshot_b64": osworld_client._b64(valid_png)}
        )["screenshot"]
        == valid_png
    )
    with pytest.raises(osworld_remote.OSWorldResourcesServerError, match="PNG signature"):
        osworld_remote.RemoteDesktopEnv._decode_observation(  # noqa: SLF001
            {"screenshot_b64": osworld_client._b64(b"gateway error")}
        )


def test_remote_action_uses_its_own_timeout_and_raises_typed_failure() -> None:
    env = osworld_remote.RemoteDesktopEnv(
        resources_server_url="http://resources.example",
        request_timeout=123,
        action_timeout=7,
        request_retries=1,
    )
    env._seeded = True  # noqa: SLF001
    env._session.request = MagicMock(side_effect=osworld_remote.requests.Timeout("slow action"))  # noqa: SLF001

    with pytest.raises(OSWorldActionTimeoutError, match="exceeded 7s"):
        env.step("pyautogui.click(1, 2)", pause=0)

    assert env._session.request.call_args.kwargs["timeout"] == (10.0, 7.0)  # noqa: SLF001


def test_model_timeout_is_a_typed_runtime_failure(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    def model_timeout(*_args):
        raise OSWorldModelTimeoutError("policy model call exceeded 9s")

    result = osworld_client.run_osworld_task(
        {"id": "task-model-timeout", "instruction": "Inspect the desktop."},
        model_fn=model_timeout,
        env_class_path="fake.FakeEnv",
        sleep_after_execution=0,
        task_timeout=10,
        model_timeout=9,
    )

    assert result.evaluation_completed is True
    assert result.runtime_eligible is False
    assert result.mask_sample is True
    assert result.termination_reason == "model_timeout"


@pytest.mark.parametrize(
    "timeout_error",
    [
        OSWorldActionTimeoutError("environment action exceeded 7s"),
        osworld_client.requests.Timeout("provider action request timed out"),
    ],
)
def test_action_timeout_is_a_typed_runtime_failure(monkeypatch, timeout_error: Exception) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    def action_timeout(_self, _action, _pause):
        raise timeout_error

    monkeypatch.setattr(FakeEnv, "step", action_timeout)
    result = osworld_client.run_osworld_task(
        {"id": "task-action-timeout", "instruction": "Click the desktop."},
        model_fn=lambda *_args: "```python\npyautogui.click(1, 2)\n```",
        env_class_path="fake.FakeEnv",
        sleep_after_execution=0,
        step_timeout=7,
        task_timeout=10,
    )

    assert result.evaluation_completed is True
    assert result.runtime_eligible is False
    assert result.mask_sample is True
    assert result.termination_reason == "action_timeout"


@pytest.mark.parametrize(("name", "value"), [("step_timeout", 0), ("model_timeout", -1)])
def test_operation_timeouts_must_be_positive(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=rf"{name} must be positive"):
        osworld_client.run_osworld_task(
            {"id": "invalid-timeout", "instruction": "Inspect the desktop."},
            model_fn=lambda *_args: "```DONE```",
            **{name: value},
        )


def test_proxy_required_task_runs_directly_when_proxy_is_disabled(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    result = osworld_client.run_osworld_task(
        {"id": "proxy-disabled", "instruction": "Open the website.", "proxy": True},
        model_fn=lambda *_args: "```DONE```",
        env_class_path="fake.FakeEnv",
        enable_proxy=False,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.reward == 1.0
    assert result.mask_sample is False
    assert FakeEnv.instances[0].kwargs["enable_proxy"] is False
    assert FakeEnv.instances[0].task_config["proxy"] is True


def test_proxy_required_task_is_masked_in_explicit_strict_mode() -> None:
    FakeEnv.instances.clear()
    result = osworld_client.run_osworld_task(
        {"id": "proxy-strict", "instruction": "Open the website.", "proxy": True},
        model_fn=lambda *_args: pytest.fail("model must not run"),
        enable_proxy=False,
        allow_direct_proxy_tasks=False,
    )

    assert result.mask_sample is True
    assert result.termination_reason == "proxy_required_but_disabled"
    assert "proxy support is disabled" in (result.error or "")
    assert FakeEnv.instances == []


def test_proxy_required_task_can_run_directly_when_explicitly_allowed(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    result = osworld_client.run_osworld_task(
        {"id": "proxy-direct", "instruction": "Open the website.", "proxy": True},
        model_fn=lambda *_args: "```DONE```",
        env_class_path="fake.FakeEnv",
        enable_proxy=False,
        allow_direct_proxy_tasks=True,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.reward == 1.0
    assert result.mask_sample is False
    assert FakeEnv.instances[0].kwargs["enable_proxy"] is False
    assert FakeEnv.instances[0].task_config["proxy"] is True


def test_direct_proxy_mode_rejects_remote_resources_before_environment_start(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    result = osworld_client.run_osworld_task(
        {"id": "proxy-direct-remote", "instruction": "Open the website.", "proxy": True},
        model_fn=lambda *_args: pytest.fail("model must not run"),
        resources_server_url="http://resources.example",
        enable_proxy=False,
        allow_direct_proxy_tasks=True,
    )

    assert result.mask_sample is True
    assert result.termination_reason == "proxy_configuration_error"
    assert "remote Resources Server" in (result.error or "")
    assert FakeEnv.instances == []


def test_proxy_required_task_passes_enablement_and_config_to_osworld(monkeypatch, tmp_path: Path) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    proxy_path = tmp_path / "proxy.json"
    proxy_path.write_text('[{"host":"proxy.example.com","port":3128}]\n', encoding="utf-8")

    result = osworld_client.run_osworld_task(
        {"id": "proxy-enabled", "instruction": "Open the website.", "proxy": True},
        model_fn=lambda *_args: "```DONE```",
        env_class_path="fake.FakeEnv",
        enable_proxy=True,
        proxy_config_file=str(proxy_path),
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.reward == 1.0
    assert result.mask_sample is False
    assert FakeEnv.instances[0].kwargs["enable_proxy"] is True
    assert osworld_client.os.environ["PROXY_CONFIG_FILE"] == str(proxy_path)


def test_proxy_reset_failure_has_specific_masked_termination(monkeypatch, tmp_path: Path) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    proxy_path = tmp_path / "proxy.json"
    proxy_path.write_text('[{"host":"proxy.example.com","port":3128}]\n', encoding="utf-8")

    def fail_reset(_self, task_config):
        raise RuntimeError("tinyproxy setup failed")

    monkeypatch.setattr(FakeEnv, "reset", fail_reset)
    result = osworld_client.run_osworld_task(
        {"id": "proxy-setup-failure", "instruction": "Open the website.", "proxy": True},
        model_fn=lambda *_args: pytest.fail("model must not run"),
        env_class_path="fake.FakeEnv",
        enable_proxy=True,
        proxy_config_file=str(proxy_path),
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.reward == 0.0
    assert result.mask_sample is True
    assert result.termination_reason == "proxy_setup_error"
    assert "tinyproxy setup failed" in (result.error or "")


def test_raw_reward_mode_preserves_partial_osworld_score(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setattr(FakeEnv, "evaluate", lambda _self: 0.4)

    result = osworld_client.run_osworld_task(
        {"id": "partial-score", "instruction": "Finish the task."},
        model_fn=lambda _system, _instruction, _history: "```DONE```",
        env_class_path="fake.FakeEnv",
        sleep_after_execution=0,
        task_timeout=10,
        reward_mode="raw",
    )

    assert result.score == 0.4
    assert result.reward == 0.4
    assert result.finished is True


@pytest.mark.parametrize(
    ("score", "answer", "expected_reward"),
    [(1.0, "```DONE```", 1.0), (0.4, "```DONE```", -1.0), (0.0, "```FAIL```", 0.0)],
)
def test_signed_v1_reward_mode_penalizes_false_done(monkeypatch, score, answer, expected_reward) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setattr(FakeEnv, "evaluate", lambda _self: score)

    result = osworld_client.run_osworld_task(
        {"id": "signed-score", "instruction": "Finish the task."},
        model_fn=lambda _system, _instruction, _history: answer,
        env_class_path="fake.FakeEnv",
        sleep_after_execution=0,
        task_timeout=10,
        reward_mode="signed_v1",
    )

    assert result.score == score
    assert result.reward == expected_reward


def test_evaluator_failure_remains_runtime_ineligible(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    def fail_evaluation(_self):
        raise RuntimeError("evaluator unavailable")

    monkeypatch.setattr(FakeEnv, "evaluate", fail_evaluation)
    result = osworld_client.run_osworld_task(
        {"id": "evaluator-failure", "instruction": "Finish the task."},
        model_fn=lambda _system, _instruction, _history: "```DONE```",
        env_class_path="fake.FakeEnv",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.finished is True
    assert result.evaluation_completed is False
    assert result.runtime_eligible is False
    assert result.mask_sample is True
    assert result.termination_reason == "evaluator_error"
    assert "evaluator unavailable" in (result.error or "")


def test_rollout_result_rejects_admission_field_drift() -> None:
    with pytest.raises(ValueError, match="mask_sample must equal not runtime_eligible"):
        osworld_client.RolloutResult(
            reward=0.0,
            score=0.0,
            steps=[],
            evaluation_completed=True,
            runtime_eligible=True,
            mask_sample=True,
        )
    with pytest.raises(ValueError, match="before evaluation completes"):
        osworld_client.RolloutResult(
            reward=0.0,
            score=0.0,
            steps=[],
            evaluation_completed=False,
            runtime_eligible=True,
            mask_sample=False,
        )


def test_recording_can_be_limited_to_selected_task_ids(monkeypatch, tmp_path: Path) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setenv("OSWORLD_RECORD_VIDEO_DIR", str(tmp_path / "videos"))
    selected_path = tmp_path / "selected_task_ids.txt"
    selected_path.write_text("record-me\n", encoding="utf-8")
    monkeypatch.setenv("OSWORLD_RECORD_VIDEO_TASK_IDS_FILE", str(selected_path))

    def model_fn(_system: str, _instruction: str, _history: List[Dict[str, Any]]) -> str:
        return "```DONE```"

    selected = osworld_client.run_osworld_task(
        {"id": "record-me", "instruction": "Finish the task."},
        model_fn=model_fn,
        env_class_path="fake.FakeEnv",
        sleep_after_execution=0,
        task_timeout=10,
    )
    skipped = osworld_client.run_osworld_task(
        {"id": "skip-me", "instruction": "Finish the task."},
        model_fn=model_fn,
        env_class_path="fake.FakeEnv",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert selected.reward == 1.0
    assert skipped.reward == 1.0
    assert FakeEnv.instances[0].controller.started == 1
    assert FakeEnv.instances[0].controller.ended_paths == [str(tmp_path / "videos" / "record-me.mp4")]
    assert FakeEnv.instances[1].controller.started == 0
    assert FakeEnv.instances[1].controller.ended_paths == []


def test_task_artifacts_capture_logs_trajectory_screenshots_and_result(monkeypatch, tmp_path: Path) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    artifact_root = tmp_path / "task-artifacts"
    monkeypatch.setenv("OSWORLD_TASK_ARTIFACT_ROOT", str(artifact_root))
    adapter_logger = osworld_client.logging.getLogger("nemo_gym.osworld_agent")
    handlers_before = list(adapter_logger.handlers)

    result = osworld_client.run_osworld_task(
        {
            "id": "artifact-task",
            "snapshot": "chrome",
            "instruction": "Capture complete task logs.",
        },
        model_fn=lambda _system, _instruction, _history: "```DONE```",
        env_class_path="fake.FakeEnv",
        policy_model_name="model-under-test",
        sleep_after_execution=0,
        task_timeout=10,
    )

    artifact_dir = artifact_root / "chrome" / "artifact-task"
    assert result.artifact_dir == str(artifact_dir)
    assert adapter_logger.handlers == handlers_before
    expected_files = {
        "manifest.json",
        "result.json",
        "run.json",
        "runtime.log",
        "step_000.png",
        "step_001.png",
        "task.json",
        "traj.jsonl",
        "worker.log",
    }
    assert expected_files.issubset({path.name for path in artifact_dir.iterdir()})

    trajectory = [
        osworld_client.json.loads(line)
        for line in (artifact_dir / "traj.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["event"] for record in trajectory] == ["initial_state", "step", "evaluation"]
    assert all(record["schema_version"] == 2 for record in trajectory)
    assert all(record["task_id"] == "artifact-task" for record in trajectory)
    assert all(record["domain"] == "chrome" for record in trajectory)
    assert all(record["event_id"] for record in trajectory)
    assert trajectory[0]["screenshot_sha256"]
    assert trajectory[1]["actions"] == ["DONE"]
    assert trajectory[1]["screenshot_file"] == "step_001.png"
    assert trajectory[1]["screenshot_sha256"] == trajectory[0]["screenshot_sha256"]
    assert trajectory[2]["status"] == "completed"
    assert trajectory[2]["agent_terminal_action"] == "DONE"
    assert trajectory[2]["agent_declared_success"] is True
    assert trajectory[2]["evaluation_error"] is None

    result_payload = osworld_client.json.loads((artifact_dir / "result.json").read_text(encoding="utf-8"))
    assert result_payload["reward"] == 1.0
    assert result_payload["score"] == 1.0
    assert result_payload["step_count"] == 1
    assert result_payload["termination_reason"] == "agent_done"
    assert "Starting OSWorld rollout" in (artifact_dir / "worker.log").read_text(encoding="utf-8")
    assert "Starting OSWorld rollout" in (artifact_dir / "runtime.log").read_text(encoding="utf-8")


def test_task_artifact_directory_is_collision_safe(monkeypatch, tmp_path: Path) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setenv("OSWORLD_TASK_ARTIFACT_ROOT", str(tmp_path))
    task = {"id": "same-task", "snapshot": "calc", "instruction": "Repeat safely."}
    kwargs = {
        "model_fn": lambda _system, _instruction, _history: "```DONE```",
        "env_class_path": "fake.FakeEnv",
        "sleep_after_execution": 0,
        "task_timeout": 10,
    }

    first = osworld_client.run_osworld_task(task, **kwargs)
    second = osworld_client.run_osworld_task(task, **kwargs)

    assert first.artifact_dir == str(tmp_path / "calc" / "same-task")
    assert second.artifact_dir is not None
    assert second.artifact_dir != first.artifact_dir
    assert Path(second.artifact_dir).name.startswith("same-task--")


def test_prompt_agent_runner_routes_native_agent_messages_to_policy_model(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    calls: List[Dict[str, Any]] = []

    def model_fn(_system: str, _instruction: str, _history: List[Dict[str, Any]]) -> str:
        raise AssertionError("prompt_agent runner should use messages_model_fn")

    def messages_model_fn(messages: List[Dict[str, Any]], payload: Dict[str, Any]) -> str:
        calls.append({"messages": messages, "payload": payload})
        return "native prompt agent response"

    result = osworld_client.run_osworld_task(
        {"id": "task-2", "instruction": "Use native PromptAgent."},
        model_fn=model_fn,
        runner_name="prompt_agent_computer_13",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakePromptAgent",
        messages_model_fn=messages_model_fn,
        policy_model_name="policy-under-test",
        policy_max_tokens=123,
        policy_temperature=0.4,
        policy_top_p=None,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.reward == 1.0
    assert result.finished is True
    assert result.steps[0].model_text == "native prompt agent response"
    assert result.steps[0].actions == [{"action_type": "DONE"}]
    assert FakeEnv.instances[0].kwargs["action_space"] == "computer_13"
    assert FakeEnv.instances[0].actions == [{"action_type": "DONE"}]
    assert calls[0]["payload"]["model"] == "policy-under-test"
    assert calls[0]["payload"]["max_tokens"] == 123
    assert calls[0]["payload"]["temperature"] == 0.4
    assert calls[0]["payload"]["top_p"] is None


def test_prompt_agent_runner_normalizes_computer_13_actions(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    FakePromptAgent.next_actions = [{"action_type": "LEFT_CLICK", "x": 753, "varies": 45}]

    result = osworld_client.run_osworld_task(
        {"id": "task-normalize", "instruction": "Normalize native PromptAgent action."},
        model_fn=lambda *_args: "unused",
        runner_name="prompt_agent_computer_13",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakePromptAgent",
        messages_model_fn=lambda _messages, _payload: "native response",
        max_steps=1,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.error is None
    assert result.steps[0].actions == [{"action_type": "CLICK", "parameters": {"x": 753, "y": 45, "button": "left"}}]
    assert FakeEnv.instances[0].actions == [
        {"action_type": "CLICK", "parameters": {"x": 753, "y": 45, "button": "left"}}
    ]
    assert result.finished is False
    assert result.horizon_reached is True
    assert result.evaluation_completed is True
    assert result.reward == 1.0
    assert result.runtime_eligible is True
    assert result.mask_sample is False
    assert result.termination_reason == "max_steps"


def test_horizon_preserves_evaluated_zero_as_runtime_eligible(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    FakePromptAgent.next_actions = [{"action_type": "LEFT_CLICK", "x": 753, "varies": 45}]
    monkeypatch.setattr(FakeEnv, "evaluate", lambda _self: 0.0)

    result = osworld_client.run_osworld_task(
        {"id": "task-horizon-zero", "instruction": "Try once, then evaluate."},
        model_fn=lambda *_args: "unused",
        runner_name="prompt_agent_computer_13",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakePromptAgent",
        messages_model_fn=lambda _messages, _payload: "native response",
        max_steps=1,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert len(FakeEnv.instances[0].actions) == 1
    assert result.finished is False
    assert result.horizon_reached is True
    assert result.evaluation_completed is True
    assert result.score == 0.0
    assert result.reward == 0.0
    assert result.runtime_eligible is True
    assert result.mask_sample is False
    assert result.termination_reason == "max_steps"


def test_mask_policy_masks_evaluated_horizon_without_terminal_action(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    FakePromptAgent.next_actions = [{"action_type": "LEFT_CLICK", "x": 753, "varies": 45}]

    result = osworld_client.run_osworld_task(
        {"id": "task-horizon-mask", "instruction": "Try once, then evaluate."},
        model_fn=lambda *_args: "unused",
        runner_name="prompt_agent_computer_13",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakePromptAgent",
        agent_kwargs={"unterminated_episode_policy": "mask"},
        messages_model_fn=lambda _messages, _payload: "native response",
        max_steps=1,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.horizon_reached is True
    assert result.evaluation_completed is True
    assert result.reward == 1.0
    assert result.runtime_eligible is False
    assert result.mask_sample is True
    assert result.runtime_admission_reason == "unterminated_masked"
    assert result.termination_reason == "max_steps"


def test_prompt_agent_runner_strips_thinking_before_native_agent_parse(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    result = osworld_client.run_osworld_task(
        {"id": "task-thinking", "instruction": "Strip thinking before native parse."},
        model_fn=lambda *_args: "unused",
        runner_name="prompt_agent_computer_13",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakePromptAgent",
        messages_model_fn=lambda _messages, _payload: "<think>private reasoning</think>```DONE```",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.reward == 1.0
    assert result.steps[0].model_text == "```DONE```"
    assert FakePromptAgent.call_llm_responses == ["```DONE```"]


@pytest.mark.parametrize(
    "runner_name",
    [
        "prompt_agent",
        "prompt_agent_a11y_tree_pyautogui",
        "prompt_agent_som_pyautogui",
    ],
)
def test_prompt_agent_runners_requiring_a11y_enable_env_a11y_tree(monkeypatch, runner_name: str) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    result = osworld_client.run_osworld_task(
        {"id": "task-a11y", "instruction": "Use native PromptAgent with richer observations."},
        model_fn=lambda *_args: "unused",
        runner_name=runner_name,
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakePromptAgent",
        messages_model_fn=lambda _messages, _payload: "native response",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.reward == 1.0
    assert FakeEnv.instances[0].kwargs["require_a11y_tree"] is True


def test_pointer_agent_runner_uses_native_pointer_predict_loop(monkeypatch, tmp_path) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setenv("OSWORLD_POINTER_RESULTS_DIR", str(tmp_path))

    result = osworld_client.run_osworld_task(
        {"id": "task-pointer", "instruction": "Use Pointer."},
        model_fn=lambda *_args: (_ for _ in ()).throw(AssertionError("pointer_agent should not use model_fn")),
        runner_name="pointer_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakePointerAgent",
        agent_kwargs={"provider_name": "anthropic"},
        policy_base_url="https://inference-api.nvidia.com",
        policy_api_key="test-key",  # pragma: allowlist secret
        policy_model_name="azure/anthropic/claude-opus-4-7",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.reward == 1.0
    assert result.finished is True
    assert result.steps[0].model_text == "Pointer response"
    assert result.steps[0].actions == [{"action_type": "DONE"}]
    assert FakeEnv.instances[0].kwargs["action_space"] == "pyautogui"
    assert FakeEnv.instances[0].actions == [{"action_type": "DONE"}]
    pointer = FakePointerAgent.instances[0]
    assert pointer.kwargs["env"] is FakeEnv.instances[0]
    assert pointer.kwargs["provider_name"] == "anthropic"
    assert pointer.reset_calls[0]["instruction"] == "Use Pointer."
    assert pointer.predict_calls == 1
    assert pointer.log_usage_calls == 1
    assert (Path(pointer.reset_calls[0]["task_results_dir"]) / "pointer.log").exists()


@pytest.mark.parametrize(
    ("task_deadline", "expected_reason"),
    [(True, "timeout"), (False, "rollout_error")],
)
def test_pointer_retry_deadline_is_reported_invalid(
    monkeypatch,
    tmp_path: Path,
    task_deadline: bool,
    expected_reason: str,
) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setenv("OSWORLD_POINTER_RESULTS_DIR", str(tmp_path))

    def stop_retry(_self, _obs):
        reason = "task deadline" if task_deadline else "quota retry window exhausted"
        raise osworld_client._PointerRetryDeadline(reason, task_deadline=task_deadline)

    monkeypatch.setattr(FakePointerAgent, "predict", stop_retry)
    result = osworld_client.run_osworld_task(
        {"id": "task-pointer-retry-deadline", "instruction": "Use Pointer."},
        model_fn=lambda *_args: pytest.fail("model must not run"),
        runner_name="pointer_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakePointerAgent",
        policy_base_url="https://inference-api.nvidia.com",
        policy_api_key="test-key",  # pragma: allowlist secret
        policy_model_name="azure/anthropic/claude-opus-4-7",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.mask_sample is True
    assert result.termination_reason == expected_reason
    assert ("task deadline" if task_deadline else "quota retry window exhausted") in (result.error or "")


@pytest.mark.parametrize(
    ("task_deadline", "expected_reason"),
    [(True, "timeout"), (False, "rollout_error")],
)
def test_pointer_retry_deadline_during_reset_is_reported_invalid(
    monkeypatch,
    tmp_path: Path,
    task_deadline: bool,
    expected_reason: str,
) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setenv("OSWORLD_POINTER_RESULTS_DIR", str(tmp_path))

    def stop_retry(_self, *_args):
        raise osworld_client._PointerRetryDeadline("provider retry stopped", task_deadline=task_deadline)

    monkeypatch.setattr(FakePointerAgent, "reset", stop_retry)
    result = osworld_client.run_osworld_task(
        {"id": "task-pointer-reset-retry-deadline", "instruction": "Use Pointer."},
        model_fn=lambda *_args: pytest.fail("model must not run"),
        runner_name="pointer_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakePointerAgent",
        sandbox_provider_config={"docker": {}},
        sandbox_spec={"image": "docker://osworld@sha256:fixed"},
        vm_path="/assets/Ubuntu.qcow2",
        policy_base_url="https://inference-api.nvidia.com",
        policy_api_key="test-key",  # pragma: allowlist secret
        policy_model_name="azure/anthropic/claude-opus-4-7",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.mask_sample is True
    assert result.termination_reason == expected_reason
    assert "provider retry stopped" in (result.error or "")


def test_m3_agent_runner_uses_messages_endpoint_and_native_predict_loop(monkeypatch, tmp_path) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setenv("OSWORLD_M3_RESULTS_DIR", str(tmp_path))

    result = osworld_client.run_osworld_task(
        {"id": "task-m3", "instruction": "Use official M3Agent."},
        model_fn=lambda *_args: (_ for _ in ()).throw(AssertionError("m3_agent should not use model_fn")),
        runner_name="m3_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakeM3Agent",
        policy_base_url="https://inference-api.nvidia.com/v1/messages",
        policy_api_key="test-key",  # pragma: allowlist secret
        policy_model_name="nvidia/minimaxai/minimax-m3",
        policy_max_tokens=8192,
        policy_temperature=0.6,
        policy_top_p=None,
        max_trajectory_length=10,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.reward == 1.0
    assert result.finished is True
    assert result.steps[0].model_text == "M3 response"
    assert result.steps[0].actions == ["DONE"]
    assert FakeEnv.instances[0].kwargs["action_space"] == "pyautogui"
    assert FakeEnv.instances[0].actions == ["DONE"]

    agent = FakeM3Agent.instances[0]
    assert agent.kwargs == {
        "platform": "ubuntu",
        "model": "nvidia/minimaxai/minimax-m3",
        "max_tokens": 8192,
        "top_p": None,
        "temperature": 0.6,
        "action_space": "pyautogui",
        "observation_type": "screenshot",
        "max_trajectory_length": 10,
        "client_password": "password",  # pragma: allowlist secret
        "base_url": "https://inference-api.nvidia.com",
        "api_key": "test-key",  # pragma: allowlist secret
    }
    assert agent.predict_calls == 1
    assert len(agent.api_log_dirs) == 1
    assert Path(agent.api_log_dirs[0]).name == "api_logs"
    assert Path(agent.api_log_dirs[0]).parent.name.endswith("-task-m3")
    assert Path(agent.api_log_dirs[0]).is_relative_to(tmp_path)


def test_nemotron_v3_nano_omni_runner_uses_gym_messages_transport(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    calls: List[Dict[str, Any]] = []

    def messages_model_fn(messages: List[Dict[str, Any]], payload: Dict[str, Any]) -> Dict[str, str]:
        calls.append({"messages": messages, "payload": payload})
        return {"content": "Nemotron response", "reasoning_content": "Inspect then finish."}

    result = osworld_client.run_osworld_task(
        {"id": "task-nano-omni", "instruction": "Use the Nemotron Nano Omni scaffold."},
        model_fn=lambda *_args: (_ for _ in ()).throw(AssertionError("Nemotron should use messages_model_fn")),
        runner_name="nemotron_v3_nano_omni_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakeNemotronAgent",
        messages_model_fn=messages_model_fn,
        policy_model_name="nemotron-3-nano-omni-under-test",
        policy_max_tokens=8192,
        policy_temperature=0.6,
        policy_top_p=0.95,
        max_steps=100,
        max_trajectory_length=3,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.reward == 1.0
    assert result.finished is True
    assert result.episode_end == "done"
    assert result.steps[0].model_text == "Nemotron response"
    assert result.steps[0].actions == ["DONE"]
    assert result.steps[0].info["agent"]["thought"] == "Inspect then finish."
    assert calls[0]["payload"]["_nemo_gym_return_message"] is True
    assert FakeNemotronAgent.instances[0].kwargs["model"] == "nemotron-3-nano-omni-under-test"
    assert FakeNemotronAgent.instances[0].kwargs["max_steps"] == 100


@pytest.mark.parametrize(
    "agent_outcome",
    ["model_response_invalid", "model_response_unparseable", "model_output_truncated", "model_response_empty"],
)
def test_nemotron_invalid_sample_stops_without_synthetic_fail(monkeypatch, agent_outcome) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    def invalid_sample(_self, _instruction, _obs):
        return (
            "Model response did not finish cleanly: finish_reason='length'",
            [],
            {
                "agent_outcome": agent_outcome,
                "stop_rollout": True,
                "model_call_completed": True,
                "parse_failure": {"last_error": "finish_reason='length'"},
                "model_calls": [],
            },
        )

    monkeypatch.setattr(FakeNemotronAgent, "predict", invalid_sample)
    result = osworld_client.run_osworld_task(
        {"id": "task-nano-length", "instruction": "Use the scaffold."},
        model_fn=lambda *_args: pytest.fail("Nemotron should not use model_fn"),
        runner_name="nemotron_v3_nano_omni_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakeNemotronAgent",
        messages_model_fn=lambda *_args: pytest.fail("predict is stubbed"),
        policy_model_name="nemotron-3-nano-omni-under-test",
        policy_max_tokens=2048,
        policy_temperature=1.0,
        policy_top_p=1.0,
        max_steps=200,
        max_trajectory_length=3,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.finished is False
    assert result.horizon_reached is False
    assert result.evaluation_completed is True
    assert result.runtime_eligible is True
    assert result.mask_sample is False
    assert result.termination_reason == agent_outcome
    assert result.episode_end == "unterminated"
    assert result.steps[0].actions == []
    assert FakeEnv.instances[0].actions == []


@pytest.mark.parametrize("agent_outcome", ["model_response_invalid", "model_call_failed", "model_context_overflow"])
def test_nemotron_model_transport_failure_stops_and_masks(monkeypatch, agent_outcome) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    def unavailable(_self, _instruction, _obs):
        return (
            "policy endpoint unreachable",
            [],
            {
                "agent_outcome": agent_outcome,
                "stop_rollout": True,
                "model_call_completed": False,
                "parse_failure": {"last_error": "policy endpoint unreachable"},
                "model_calls": [],
            },
        )

    monkeypatch.setattr(FakeNemotronAgent, "predict", unavailable)
    result = osworld_client.run_osworld_task(
        {"id": "task-nano-unreachable", "instruction": "Use the scaffold."},
        model_fn=lambda *_args: pytest.fail("Nemotron should not use model_fn"),
        runner_name="nemotron_v3_nano_omni_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakeNemotronAgent",
        messages_model_fn=lambda *_args: pytest.fail("predict is stubbed"),
        policy_model_name="nemotron-3-nano-omni-under-test",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.finished is False
    assert result.evaluation_completed is True
    assert result.runtime_eligible is False
    assert result.mask_sample is True
    assert result.termination_reason == "model_call_failed"
    assert result.episode_end == "aborted"
    assert "policy endpoint unreachable" in (result.error or "")
    assert FakeEnv.instances[0].actions == []


@pytest.mark.parametrize("model_call_completed", [False, True])
def test_nemotron_context_limit_stop_is_evaluated_and_trainable(monkeypatch, model_call_completed) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    def context_limit(_self, _instruction, _obs):
        return (
            "context_length_exceeded",
            [],
            {
                "agent_outcome": "context_limit_reached",
                "stop_rollout": True,
                "model_call_completed": model_call_completed,
                "parse_failure": {"last_error": "context_length_exceeded"},
                "model_calls": [],
            },
        )

    monkeypatch.setattr(FakeNemotronAgent, "predict", context_limit)
    result = osworld_client.run_osworld_task(
        {"id": "task-nano-context-limit", "instruction": "Use the scaffold."},
        model_fn=lambda *_args: pytest.fail("Nemotron should not use model_fn"),
        runner_name="nemotron_v3_nano_omni_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakeNemotronAgent",
        messages_model_fn=lambda *_args: pytest.fail("predict is stubbed"),
        policy_model_name="nemotron-3-nano-omni-under-test",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.evaluation_completed is True
    assert result.runtime_eligible is True
    assert result.mask_sample is False
    assert result.termination_reason == "context_limit_reached"
    assert result.episode_end == "unterminated"
    assert result.error is None
    assert FakeEnv.instances[0].actions == []


def test_nemotron_model_authored_fail_remains_unmasked(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    def explicit_fail(_self, _instruction, _obs):
        return "The task cannot be completed.", ["FAIL"], {"model_calls": []}

    monkeypatch.setattr(FakeNemotronAgent, "predict", explicit_fail)
    result = osworld_client.run_osworld_task(
        {"id": "task-nano-explicit-fail", "instruction": "Use the scaffold."},
        model_fn=lambda *_args: pytest.fail("Nemotron should not use model_fn"),
        runner_name="nemotron_v3_nano_omni_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakeNemotronAgent",
        messages_model_fn=lambda *_args: pytest.fail("predict is stubbed"),
        policy_model_name="nemotron-3-nano-omni-under-test",
        policy_max_tokens=2048,
        policy_temperature=1.0,
        policy_top_p=1.0,
        max_steps=200,
        max_trajectory_length=3,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.finished is True
    assert result.mask_sample is False
    assert result.termination_reason == "agent_fail"
    assert result.episode_end == "agent_fail"
    assert result.steps[0].actions == ["FAIL"]


@pytest.mark.parametrize("forced_terminal", ["max_steps", "context_limit", "model_response_invalid"])
def test_nemotron_adapter_forced_fail_is_reported_as_forced(monkeypatch, capsys, forced_terminal) -> None:
    _patch_client_for_fake_runtime(monkeypatch)

    def forced_fail(_self, _instruction, _obs):
        return "", ["FAIL"], {"forced_terminal": forced_terminal, "model_calls": []}

    monkeypatch.setattr(FakeNemotronAgent, "predict", forced_fail)
    result = osworld_client.run_osworld_task(
        {"id": "task-nano-forced-fail", "instruction": "Use the scaffold."},
        model_fn=lambda *_args: pytest.fail("Nemotron should not use model_fn"),
        runner_name="nemotron_v3_nano_omni_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakeNemotronAgent",
        messages_model_fn=lambda *_args: pytest.fail("predict is stubbed"),
        policy_model_name="nemotron-3-nano-omni-under-test",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.termination_reason == "agent_fail"
    assert result.episode_end == "forced_fail"
    episode_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("OSWORLD_EPISODE_END|")]
    assert len(episode_lines) == 1
    assert "|episode_end=forced_fail|" in episode_lines[0]
    assert f"|forced_terminal={forced_terminal}|" in episode_lines[0]


def test_rollout_result_rejects_unknown_episode_end() -> None:
    with pytest.raises(ValueError, match="episode_end"):
        osworld_client.RolloutResult(reward=0.0, score=0.0, steps=[], episode_end="quit")


def test_qwen3_omni_runner_retries_and_merges_adjacent_pyautogui_actions(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    responses = [
        "No tool call yet.",
        '<tool_call>\n{"name":"computer_use","arguments":{"action":"left_click"}}\n</tool_call>',
    ]
    calls = 0

    def messages_model_fn(_messages: List[Dict[str, Any]], _payload: Dict[str, Any]) -> str:
        nonlocal calls
        response = responses[calls]
        calls += 1
        return response

    result = osworld_client.run_osworld_task(
        {"id": "task-qwen", "instruction": "Use Qwen3-Omni."},
        model_fn=lambda *_args: (_ for _ in ()).throw(AssertionError("Qwen should use messages_model_fn")),
        runner_name="qwen3_omni_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakeQwenAgent",
        agent_kwargs={"model_call_retries": 3, "require_tool_call": True},
        messages_model_fn=messages_model_fn,
        policy_model_name="qwen3-omni-under-test",
        policy_max_tokens=32768,
        policy_temperature=0.0,
        policy_top_p=0.9,
        max_steps=100,
        max_trajectory_length=4,
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert calls == 2
    assert result.reward == 1.0
    assert result.steps[0].actions == ["pyautogui.click(1, 2)\npyautogui.press('enter')", "DONE"]
    assert FakeEnv.instances[0].actions == ["pyautogui.click(1, 2)\npyautogui.press('enter')", "DONE"]
    qwen = FakeQwenAgent.instances[0]
    assert qwen.kwargs["model"] == "qwen3-omni-under-test"
    assert qwen.kwargs["history_n"] == 4


def test_stage_setup_cache_links_task_artifacts_without_patching_osworld(monkeypatch, tmp_path: Path) -> None:
    task_id = "task-with-prestaged-files"
    url = "https://example.test/reference.pdf"
    cache_name = f"{osworld_client.uuid.uuid5(osworld_client.uuid.NAMESPACE_URL, url)}_reference.pdf"
    source_dir = tmp_path / "prestage" / task_id
    source_dir.mkdir(parents=True)
    (source_dir / cache_name).write_bytes(b"pdf")
    monkeypatch.setenv("OSWORLD_SETUP_CACHE_DIR", str(tmp_path / "prestage"))

    linked = osworld_client._stage_setup_cache(
        {
            "id": task_id,
            "instruction": "Use the reference.",
            "config": [
                {
                    "type": "download",
                    "parameters": {"files": [{"url": url, "path": "/home/oai/share/reference.pdf"}]},
                }
            ],
        },
        str(tmp_path / "cache"),
    )

    destination = tmp_path / "cache" / task_id / cache_name
    assert linked == 1
    assert destination.is_symlink()
    assert destination.read_bytes() == b"pdf"


def test_sanitize_setup_task_config_avoids_pkill_self_match_without_mutation() -> None:
    command = "pkill -f 'http.server 8539'; rm -rf /home/user/crosstown && mkdir -p /home/user/crosstown"
    task_config = {
        "config": [{"parameters": {"command": command}}],
        "evaluator": {
            "postconfig": [
                {
                    "type": "execute",
                    "parameters": {
                        "command": ["/bin/bash", "-c", "killall gnome-terminal-server"],
                        "expected_returncodes": [0, 1],
                    },
                }
            ]
        },
    }

    sanitized = osworld_client._sanitize_setup_task_config(task_config)

    assert task_config["config"][0]["parameters"]["command"] == command
    assert sanitized["config"][0]["parameters"]["command"] == (
        "pkill -f '(^|/)python3? -m http[.]server 8539( |$)' 2>/dev/null || true; "
        "rm -rf /home/user/crosstown && mkdir -p /home/user/crosstown"
    )
    assert sanitized["evaluator"]["postconfig"][0]["parameters"]["command"] == [
        "/bin/bash",
        "-c",
        "if command -v killall >/dev/null; then killall gnome-terminal-server; else pkill -x gnome-terminal-; fi",
    ]


def test_stage_setup_cache_does_not_link_evaluator_outputs(monkeypatch, tmp_path: Path) -> None:
    task_id = "task-with-archive-evaluator"
    url = "https://example.test/input.zip"
    cache_name = f"{osworld_client.uuid.uuid5(osworld_client.uuid.NAMESPACE_URL, url)}_input.zip"
    source_dir = tmp_path / "prestage" / task_id
    source_dir.mkdir(parents=True)
    (source_dir / cache_name).write_bytes(b"zip")
    (source_dir / "result_pred").mkdir()
    (source_dir / "result_gold").mkdir()
    monkeypatch.setenv("OSWORLD_SETUP_CACHE_DIR", str(tmp_path / "prestage"))

    linked = osworld_client._stage_setup_cache(
        {
            "id": task_id,
            "config": [
                {
                    "type": "download",
                    "parameters": {"files": [{"url": url, "path": "/home/oai/share/input.zip"}]},
                }
            ],
        },
        str(tmp_path / "cache"),
    )

    task_cache = tmp_path / "cache" / task_id
    assert linked == 1
    assert (task_cache / cache_name).is_symlink()
    assert not (task_cache / "result_pred").exists()
    assert not (task_cache / "result_gold").exists()


def test_stage_setup_cache_links_evaluator_inputs_from_explicit_cache(tmp_path: Path) -> None:
    task_id = "task-with-evaluator-inputs"
    setup_url = "https://example.test/postconfig.bin"
    setup_name = f"{osworld_client.uuid.uuid5(osworld_client.uuid.NAMESPACE_URL, setup_url)}_postconfig.bin"
    source_dir = tmp_path / "prestage" / task_id
    source_dir.mkdir(parents=True)
    (source_dir / setup_name).write_bytes(b"postconfig")
    (source_dir / "gold.bin").write_bytes(b"gold")

    linked = osworld_client._stage_setup_cache(
        {
            "id": task_id,
            "evaluator": {
                "postconfig": [
                    {
                        "type": "download",
                        "parameters": {"files": [{"url": setup_url, "path": "/tmp/postconfig.bin"}]},
                    }
                ],
                "expected": {
                    "type": "cloud_file",
                    "path": "https://example.test/gold.bin",
                    "dest": "gold.bin",
                },
            },
        },
        str(tmp_path / "cache"),
        str(tmp_path / "prestage"),
    )

    task_cache = tmp_path / "cache" / task_id
    assert linked == 2
    assert (task_cache / setup_name).read_bytes() == b"postconfig"
    assert (task_cache / "gold.bin").read_bytes() == b"gold"


def test_stage_setup_cache_supports_flat_spreadsheet_download_cache(monkeypatch, tmp_path: Path) -> None:
    task_id = "spreadsheetbench-task"
    url = "https://example.test/input.xlsx"
    destination_path = "/home/oai/share/input.xlsx"
    cache_name = f"{osworld_client.uuid.uuid5(osworld_client.uuid.NAMESPACE_URL, url)}_input.xlsx"
    source_dir = tmp_path / "spreadsheet-prestage"
    source_dir.mkdir()
    (source_dir / cache_name).write_bytes(b"xlsx")
    monkeypatch.setenv("SPREADSHEETBENCH_SETUP_CACHE_DIR", str(source_dir))

    linked = osworld_client._stage_setup_cache(
        {
            "id": task_id,
            "config": [
                {
                    "type": "download",
                    "parameters": {"files": [{"url": url, "path": destination_path}]},
                }
            ],
        },
        str(tmp_path / "cache"),
    )

    destination = tmp_path / "cache" / task_id / cache_name
    assert linked == 1
    assert destination.is_symlink()
    assert destination.read_bytes() == b"xlsx"


def _install_fake_chrome_setup_module(
    monkeypatch,
    *,
    pages: List[Any] | None = None,
    upstream_cdp_helper: bool = False,
):
    desktop_env = ModuleType("desktop_env")
    controllers = ModuleType("desktop_env.controllers")
    setup_module = ModuleType("desktop_env.controllers.setup")
    context = MagicMock()
    context.pages = pages or [MagicMock(url="about:blank")]
    browser = MagicMock()
    browser.contexts = [context]
    playwright = MagicMock()
    playwright.chromium.connect_over_cdp.return_value = browser
    playwright_context = MagicMock()
    playwright_context.__enter__.return_value = playwright

    class SetupController:
        vm_ip = "127.0.0.1"
        chromium_port = 9223

        def _chrome_open_tabs_setup(self, _urls):
            raise AssertionError("unpatched open-tabs setup called")

        def _chrome_close_tabs_setup(self, _urls):
            raise AssertionError("unpatched close-tabs setup called")

    setup_module.SetupController = SetupController
    setup_module.sync_playwright = MagicMock(return_value=playwright_context)
    setup_module.compare_urls = lambda actual, expected: actual == expected
    setup_module.time = SimpleNamespace(sleep=lambda _seconds: None)
    setup_module.logger = osworld_client.logging.getLogger("desktopenv.setup.fake")
    setup_module.logger.setLevel(osworld_client.logging.DEBUG)
    if upstream_cdp_helper:
        setup_module._connect_chrome_over_cdp = MagicMock()
    controllers.setup = setup_module
    desktop_env.controllers = controllers
    monkeypatch.setitem(sys.modules, "desktop_env", desktop_env)
    monkeypatch.setitem(sys.modules, "desktop_env.controllers", controllers)
    monkeypatch.setitem(sys.modules, "desktop_env.controllers.setup", setup_module)
    return SetupController, browser, context, playwright


def test_chrome_setup_cdp_patch_commits_navigation_and_detaches(monkeypatch) -> None:
    blank_page = MagicMock(url="about:blank")
    opened_page = MagicMock()
    controller_class, browser, context, playwright = _install_fake_chrome_setup_module(
        monkeypatch,
        pages=[blank_page],
    )
    context.new_page.return_value = opened_page

    osworld_client._patch_chrome_setup_cdp_lifecycle()
    patched_method = controller_class._chrome_open_tabs_setup
    osworld_client._patch_chrome_setup_cdp_lifecycle()
    controller_class()._chrome_open_tabs_setup(["https://example.test"])

    assert controller_class._chrome_open_tabs_setup is patched_method
    opened_page.goto.assert_called_once_with("https://example.test", timeout=60000, wait_until="commit")
    blank_page.close.assert_called_once_with()
    playwright.chromium.connect_over_cdp.assert_called_once_with("http://127.0.0.1:9223", timeout=30_000)
    browser.close.assert_called_once_with()


def test_chrome_setup_cdp_patch_preserves_newer_upstream_implementation(monkeypatch) -> None:
    controller_class, _, _, _ = _install_fake_chrome_setup_module(monkeypatch, upstream_cdp_helper=True)
    open_tabs = controller_class._chrome_open_tabs_setup
    close_tabs = controller_class._chrome_close_tabs_setup

    osworld_client._patch_chrome_setup_cdp_lifecycle()

    assert controller_class._chrome_open_tabs_setup is open_tabs
    assert controller_class._chrome_close_tabs_setup is close_tabs


def test_evaluate_osworld_env_centers_pointer_before_evaluate() -> None:
    events: list[str] = []

    class FakeSetupController:
        def _execute_setup(self, command, shell: bool = False):
            assert shell is True
            assert "pyautogui.FAILSAFE=False" in command
            events.append("center_pointer")
            return {"returncode": 0}

    class FakeEnv:
        setup_controller = FakeSetupController()

        def evaluate(self) -> float:
            events.append("evaluate")
            return 1.0

    assert osworld_client._evaluate_osworld_env(FakeEnv(), osworld_client.LOG, disable_gpu=False) == 1.0
    assert events == ["center_pointer", "evaluate"]


def test_evaluate_osworld_env_proceeds_when_center_pointer_fails() -> None:
    class FailingSetupController:
        def _execute_setup(self, command, shell: bool = False):
            raise RuntimeError("guest busy")

    class FakeEnv:
        setup_controller = FailingSetupController()

        def evaluate(self) -> float:
            return 0.75

    assert osworld_client._evaluate_osworld_env(FakeEnv(), osworld_client.LOG, disable_gpu=False) == 0.75


def test_docker_port_lock_timeout_is_configurable(monkeypatch) -> None:
    desktop_env = ModuleType("desktop_env")
    providers = ModuleType("desktop_env.providers")
    docker_package = ModuleType("desktop_env.providers.docker")
    provider = ModuleType("desktop_env.providers.docker.provider")
    provider.LOCK_TIMEOUT = 10
    docker_package.provider = provider
    providers.docker = docker_package
    desktop_env.providers = providers
    monkeypatch.setitem(sys.modules, "desktop_env", desktop_env)
    monkeypatch.setitem(sys.modules, "desktop_env.providers", providers)
    monkeypatch.setitem(sys.modules, "desktop_env.providers.docker", docker_package)
    monkeypatch.setitem(sys.modules, "desktop_env.providers.docker.provider", provider)

    osworld_client._configure_docker_port_lock_timeout(45.0)
    assert provider.LOCK_TIMEOUT == 45.0
    with pytest.raises(ValueError, match="must be positive"):
        osworld_client._configure_docker_port_lock_timeout(0)


def test_extension_alias_patch_updates_both_metric_exports(monkeypatch) -> None:
    desktop_env = ModuleType("desktop_env")
    evaluators = ModuleType("desktop_env.evaluators")
    metrics = ModuleType("desktop_env.evaluators.metrics")
    chrome_metrics = ModuleType("desktop_env.evaluators.metrics.chrome")
    calls: List[tuple[Any, Any]] = []

    def original(installed: Any, expected: Any) -> float:
        calls.append((installed, expected))
        return float(installed == expected["expected"])

    chrome_metrics.is_expected_installed_extensions = original
    metrics.is_expected_installed_extensions = original
    metrics.chrome = chrome_metrics
    evaluators.metrics = metrics
    desktop_env.evaluators = evaluators
    monkeypatch.setitem(sys.modules, "desktop_env", desktop_env)
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators", evaluators)
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators.metrics", metrics)
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators.metrics.chrome", chrome_metrics)

    osworld_client._patch_extension_name_aliases()
    osworld_client._patch_extension_name_aliases()

    result = metrics.is_expected_installed_extensions(
        ["Speechify — Text to Speech"],
        {"expected": ["Speechify — Voice AI Assistant"]},
    )
    assert result == 1.0
    assert calls == [
        (
            ["Speechify — Voice AI Assistant"],
            {"expected": ["Speechify — Voice AI Assistant"]},
        )
    ]
    assert metrics.is_expected_installed_extensions is chrome_metrics.is_expected_installed_extensions


def test_pdf_evaluator_cleanup_patch_preserves_zero_score(monkeypatch) -> None:
    desktop_env = ModuleType("desktop_env")
    evaluators = ModuleType("desktop_env.evaluators")
    metrics = ModuleType("desktop_env.evaluators.metrics")
    chrome_metrics = ModuleType("desktop_env.evaluators.metrics.chrome")

    def original(_actual: Any, _expected: Any) -> float:
        raise FileNotFoundError(2, "missing", "cache/task/temp_pdf_comparison")

    chrome_metrics.compare_pdf_images = original
    metrics.compare_pdf_images = original
    metrics.chrome = chrome_metrics
    evaluators.metrics = metrics
    desktop_env.evaluators = evaluators
    monkeypatch.setitem(sys.modules, "desktop_env", desktop_env)
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators", evaluators)
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators.metrics", metrics)
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators.metrics.chrome", chrome_metrics)

    osworld_client._patch_pdf_image_evaluator_cleanup()
    osworld_client._patch_pdf_image_evaluator_cleanup()

    assert metrics.compare_pdf_images("actual.pdf", "gold.pdf") == 0.0
    assert metrics.compare_pdf_images is chrome_metrics.compare_pdf_images


def test_pdf_evaluator_cleanup_patch_reraises_unrelated_missing_file(monkeypatch) -> None:
    desktop_env = ModuleType("desktop_env")
    evaluators = ModuleType("desktop_env.evaluators")
    metrics = ModuleType("desktop_env.evaluators.metrics")
    chrome_metrics = ModuleType("desktop_env.evaluators.metrics.chrome")

    def original(_actual: Any, _expected: Any) -> float:
        raise FileNotFoundError(2, "missing", "cache/task/receipt.pdf")

    chrome_metrics.compare_pdf_images = original
    metrics.compare_pdf_images = original
    metrics.chrome = chrome_metrics
    evaluators.metrics = metrics
    desktop_env.evaluators = evaluators
    monkeypatch.setitem(sys.modules, "desktop_env", desktop_env)
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators", evaluators)
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators.metrics", metrics)
    monkeypatch.setitem(sys.modules, "desktop_env.evaluators.metrics.chrome", chrome_metrics)

    osworld_client._patch_pdf_image_evaluator_cleanup()

    with pytest.raises(FileNotFoundError, match="receipt.pdf"):
        metrics.compare_pdf_images("actual.pdf", "gold.pdf")


def test_evaluator_result_artifacts_records_zero_byte_output(monkeypatch, tmp_path: Path) -> None:
    task_id = "pdf-task"
    task_cache = tmp_path / task_id
    task_cache.mkdir()
    (task_cache / "receipt.pdf").write_bytes(b"")
    task = {
        "id": task_id,
        "evaluator": {
            "func": "compare_pdf_images",
            "result": {"type": "vm_file", "path": "/home/user/Desktop/receipt.pdf", "dest": "receipt.pdf"},
        },
    }

    records = osworld_client._evaluator_result_artifacts(task, str(tmp_path))

    assert records == [
        {
            "destination": "receipt.pdf",
            "cache_path": str(task_cache / "receipt.pdf"),
            "within_task_cache": True,
            "exists": True,
            "is_file": True,
            "bytes": 0,
            "sha256": osworld_client.hashlib.sha256(b"").hexdigest(),
        }
    ]


def test_evaluator_gpu_visibility_is_restored(monkeypatch) -> None:
    observed_cuda_values: List[str | None] = []
    observed_easyocr_gpu: List[bool] = []
    easyocr_module = ModuleType("easyocr")

    def reader(_languages: List[str], *, gpu: bool = True) -> object:
        observed_easyocr_gpu.append(gpu)
        return object()

    easyocr_module.Reader = reader
    monkeypatch.setitem(sys.modules, "easyocr", easyocr_module)

    class Env:
        def evaluate(self) -> float:
            observed_cuda_values.append(osworld_client.os.environ.get("CUDA_VISIBLE_DEVICES"))
            easyocr_module.Reader(["en"], gpu=True)
            return 1.0

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")

    assert osworld_client._evaluate_osworld_env(Env(), osworld_client.LOG, disable_gpu=True) == 1.0
    assert observed_cuda_values == [""]
    assert observed_easyocr_gpu == [False]
    assert easyocr_module.Reader is reader
    assert osworld_client.os.environ["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_pointer_agent_runner_sets_optional_parallel_placeholder_when_key_missing(monkeypatch, tmp_path) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setenv("OSWORLD_POINTER_RESULTS_DIR", str(tmp_path))
    monkeypatch.delenv("PARALLEL_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)

    result = osworld_client.run_osworld_task(
        {"id": "task-pointer-ih", "instruction": "Use Pointer through InferenceHub."},
        model_fn=lambda *_args: (_ for _ in ()).throw(AssertionError("pointer_agent should not use model_fn")),
        runner_name="pointer_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakePointerAgent",
        policy_base_url="https://inference-api.nvidia.com/v1",
        policy_api_key="test-key",  # pragma: allowlist secret
        policy_model_name="azure/anthropic/claude-opus-4-7",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.reward == 1.0
    assert result.finished is True
    assert (
        osworld_client.os.environ["ANTHROPIC_API_KEY"] == "test-key"  # pragma: allowlist secret
    )
    assert osworld_client.os.environ["ANTHROPIC_BASE_URL"] == "https://inference-api.nvidia.com"
    assert (
        osworld_client.os.environ["PARALLEL_API_KEY"]
        == "__nemo_gym_parallel_tools_disabled__"  # pragma: allowlist secret
    )
    pointer = FakePointerAgent.instances[0]
    assert pointer.kwargs["provider_name"] == "anthropic"
    assert "disable_parallel_tools" not in pointer.kwargs
    assert "use_policy_endpoint" not in pointer.kwargs


def test_pointer_optional_parallel_patch_removes_web_tools(monkeypatch) -> None:
    class Tool:
        def __init__(self, name: str) -> None:
            self.schema = {"name": name}

    mm_agents = ModuleType("mm_agents")
    pointer_pkg = ModuleType("mm_agents.pointer")
    gate_module = ModuleType("mm_agents.pointer.agent_feasibility_gate")
    planner_module = ModuleType("mm_agents.pointer.agent_planner")

    gate_module.GATE_TOOLS = [Tool("probe_bash"), Tool("web_search"), Tool("web_fetch")]
    gate_module._TOOL_DISPATCH = {"probe_bash": object(), "web_search": object(), "web_fetch": object()}
    planner_module.PLANNER_TOOLS = [Tool("submit_plan"), Tool("web_search")]
    planner_module._TOOL_DISPATCH = {"submit_plan": object(), "web_search": object()}
    pointer_pkg.agent_feasibility_gate = gate_module
    pointer_pkg.agent_planner = planner_module

    monkeypatch.setitem(sys.modules, "mm_agents", mm_agents)
    monkeypatch.setitem(sys.modules, "mm_agents.pointer", pointer_pkg)
    monkeypatch.setitem(sys.modules, "mm_agents.pointer.agent_feasibility_gate", gate_module)
    monkeypatch.setitem(sys.modules, "mm_agents.pointer.agent_planner", planner_module)

    osworld_client._patch_pointer_optional_parallel_tools(disable_parallel_tools=True)

    assert [tool.schema["name"] for tool in gate_module.GATE_TOOLS] == ["probe_bash"]
    assert gate_module._TOOL_DISPATCH == {"probe_bash": gate_module._TOOL_DISPATCH["probe_bash"]}
    assert [tool.schema["name"] for tool in planner_module.PLANNER_TOOLS] == ["submit_plan"]
    assert planner_module._TOOL_DISPATCH == {"submit_plan": planner_module._TOOL_DISPATCH["submit_plan"]}


def test_pointer_anthropic_client_options_are_configurable(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")  # pragma: allowlist secret
    monkeypatch.setenv("POINTER_ANTHROPIC_MAX_RETRIES", "6")
    monkeypatch.setenv("POINTER_ANTHROPIC_TIMEOUT_SECONDS", "45.5")

    assert osworld_client._pointer_anthropic_client_options(
        "https://inference-api.nvidia.com/",
        api_key="client-key",  # pragma: allowlist secret
    ) == {
        "api_key": "client-key",  # pragma: allowlist secret
        "base_url": "https://inference-api.nvidia.com",
        "max_retries": 6,
        "timeout": 45.5,
    }

    assert (
        osworld_client._pointer_anthropic_client_options("https://inference-api.nvidia.com")["api_key"]
        == "env-key"  # pragma: allowlist secret
    )


class _PointerResponse:
    def __init__(self, status_code: int, error_type: str | None = None) -> None:
        self.status_code = status_code
        self.error_type = error_type
        self.closed = False

    def json(self) -> Dict[str, Any]:
        return {"error": {"type": self.error_type}}

    def close(self) -> None:
        self.closed = True


class _PointerRequest:
    def __init__(self, url: str) -> None:
        self.url = url
        self.timeouts: List[float] = []

    def copy(self, *, timeout: float):
        self.timeouts.append(timeout)
        return self


def test_pointer_budget_retry_targets_only_budget_message_calls(monkeypatch) -> None:
    clock = SimpleNamespace(now=0.0, sleeps=[])

    def sleep(delay: float) -> None:
        clock.sleeps.append(delay)
        clock.now += delay

    monkeypatch.setattr(osworld_client.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(osworld_client.time, "sleep", sleep)
    monkeypatch.setattr(osworld_client.random, "random", lambda: 0.0)
    budget = [_PointerResponse(400, "budget_exceeded"), _PointerResponse(429, "budget_exceeded")]
    success = _PointerResponse(200)
    responses = iter([*budget, success])
    request = _PointerRequest("/v1/messages?beta=true")
    retry = osworld_client._pointer_budget_retry("executor", 1000.0)

    assert retry(request, lambda _request: next(responses)) is success
    assert clock.sleeps == [30.0, 60.0]
    assert request.timeouts == [120.0, 120.0, 120.0]
    assert all(response.closed for response in budget)

    rate_limit = _PointerResponse(429, "rate_limit")
    assert retry(request, lambda _request: rate_limit) is rate_limit
    marker = object()
    count_request = _PointerRequest("/v1/messages/count_tokens?beta=true")
    assert retry(count_request, lambda _request: marker) is marker
    assert count_request.timeouts == []

    clock.now = 995.0
    deadline_request = _PointerRequest("/v1/messages")
    assert retry(deadline_request, lambda _request: success) is success
    assert deadline_request.timeouts == [5.0]


@pytest.mark.parametrize(
    ("error_code", "error_message", "expected_status"),
    [
        ("content_length_limit", None, 413),
        (None, "Content length exceeded 32 MB", 413),
        ("invalid_model", "Model not found", 400),
    ],
)
def test_pointer_content_length_normalization_matches_anthropic_response_contract(
    error_code: str | None,
    error_message: str | None,
    expected_status: int,
) -> None:
    anthropic = pytest.importorskip("anthropic")
    httpx = pytest.importorskip("httpx")
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(
            400,
            json={
                "error": {
                    "type": "invalid_request_error",
                    "code": error_code,
                    "message": error_message,
                }
            },
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = anthropic.Anthropic(
            api_key="test-key",  # pragma: allowlist secret
            base_url="https://inference-api.nvidia.com",
            max_retries=0,
            http_client=http_client,
            middleware=(osworld_client._pointer_budget_retry("executor", float("inf")),),
        )
        error_class = anthropic.RequestTooLargeError if expected_status == 413 else anthropic.BadRequestError
        with pytest.raises(error_class) as raised:
            client.beta.messages.create(
                max_tokens=1,
                messages=[{"role": "user", "content": "hi"}],
                model="azure/anthropic/claude-sonnet-4-6",
                betas=[],
            )

    assert raised.value.status_code == expected_status
    assert str(expected_status) in str(raised.value)
    assert calls == 1


def test_pointer_budget_retry_stops_at_window_or_task_deadline(monkeypatch) -> None:
    clock = SimpleNamespace(now=0.0, sleeps=[])

    def sleep(delay: float) -> None:
        clock.sleeps.append(delay)
        clock.now += delay

    monkeypatch.setattr(osworld_client.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(osworld_client.time, "sleep", sleep)
    monkeypatch.setattr(osworld_client.random, "random", lambda: 0.0)
    request = _PointerRequest("/v1/messages")
    calls = SimpleNamespace(value=0)

    def budget(_request: Any) -> _PointerResponse:
        calls.value += 1
        return _PointerResponse(429, "budget_exceeded")

    with pytest.raises(osworld_client._PointerRetryDeadline, match="quota retry window exhausted") as quota:
        osworld_client._pointer_budget_retry("planner", 1000.0)(request, budget)
    assert quota.value.task_deadline is False
    assert calls.value == 8
    assert sum(clock.sleeps) == 900.0

    clock.now = 0.0
    clock.sleeps.clear()
    calls.value = 0
    with pytest.raises(osworld_client._PointerRetryDeadline, match="task deadline") as deadline:
        osworld_client._pointer_budget_retry("planner", 20.0)(request, budget)
    assert deadline.value.task_deadline is True
    assert calls.value == 1
    assert clock.sleeps == [20.0]

    clock.now = 0.0
    calls.value = 0
    with pytest.raises(osworld_client._PointerRetryDeadline, match="task deadline"):
        osworld_client._pointer_budget_retry("planner", 0.0)(request, budget)
    assert calls.value == 0


def test_pointer_anthropic_proxy_logs_schema_v2_request_and_response(tmp_path: Path) -> None:
    class Response:
        def model_dump(self, *, mode: str = "python") -> Dict[str, Any]:
            assert mode == "json"
            return {"id": "msg-1", "content": [{"type": "text", "text": "done"}]}

    class Messages:
        def create(self, **kwargs: Any) -> Response:
            content = kwargs["messages"][0]["content"]
            if isinstance(content, list):
                assert content[0]["source"]["data"] == "base64-pixels"
            return Response()

        def count_tokens(self, **_kwargs: Any) -> int:
            return 123

    class Beta:
        messages = Messages()

    class Client:
        beta = Beta()
        messages = Messages()

    log_path = tmp_path / "model-io-agent.jsonl"
    context = osworld_client._PointerModelIOContext(
        log_path=str(log_path),
        identity={
            "run_id": "run-20",
            "adapter": "gym",
            "task_id": "task-1",
            "domain": "chrome",
            "served_model": "azure/anthropic/claude-opus-4-7",
        },
        step_ref=[7],
    )
    proxy = osworld_client._PointerAnthropicClientProxy(
        Client(),
        context=context,
        agent_role="executor",
    )
    response = proxy.beta.messages.create(
        model="azure/anthropic/claude-opus-4-7",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": "base64-pixels"},
                    }
                ],
            }
        ],
        max_tokens=4096,
        extra_headers={
            "authorization": "Bearer secret",  # pragma: allowlist secret
            "x-trace-id": "trace-1",
        },
    )
    second_response = proxy.messages.create(
        model="azure/anthropic/claude-opus-4-7",
        messages=[{"role": "user", "content": "verify"}],
        max_tokens=128,
    )

    assert isinstance(response, Response)
    assert isinstance(second_response, Response)
    assert proxy.beta.messages.count_tokens(messages=[]) == 123
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [record["event"] for record in records] == [
        "model_request",
        "model_response",
        "model_request",
        "model_response",
    ]
    assert all(record["schema_version"] == 2 for record in records)
    assert all(record["task_id"] == "task-1" for record in records)
    assert all(record["agent_role"] == "executor" for record in records)
    assert all(record["step"] == 7 for record in records)
    assert [record["call_index"] for record in records] == [1, 1, 2, 2]
    assert records[0]["api_surface"] == "beta.messages"
    assert records[2]["api_surface"] == "messages"
    request = records[0]["anthropic_request"]
    assert request["kwargs"]["messages"][0]["content"][0]["source"]["data"] == "base64-pixels"
    assert request["kwargs"]["extra_headers"] == {
        "authorization": "<redacted>",
        "x-trace-id": "trace-1",
    }
    assert records[0]["embedded_images"][0]["encoded_chars"] == len("base64-pixels")
    assert records[1]["anthropic_response"]["id"] == "msg-1"
    assert records[0]["call_id"] == records[1]["call_id"]
    assert records[2]["call_id"] == records[3]["call_id"]
    assert records[0]["anthropic_request_sha256"] == osworld_client._pointer_io_sha256(request)


def test_pointer_anthropic_patch_wraps_clients_only_in_logging_context(monkeypatch, tmp_path: Path) -> None:
    class APIProvider:
        ANTHROPIC = "anthropic"

    class LLMClient:
        name = "executor"
        api_key = "test-key"  # pragma: allowlist secret

        def _create_client(self, provider: Any) -> Any:
            return ("original", provider)

    class LLMContextManager:
        def _get_counting_client(self) -> str:
            return "original-counting-client"

    class Anthropic:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.messages = SimpleNamespace(create=lambda **_kwargs: "response")

    mm_agents = ModuleType("mm_agents")
    pointer_package = ModuleType("mm_agents.pointer")
    llm_client_module = ModuleType("mm_agents.pointer.llm_client")
    context_manager_module = ModuleType("mm_agents.pointer.llm_context_manager")
    utils_module = ModuleType("mm_agents.pointer.utils")
    anthropic_module = ModuleType("anthropic")
    llm_client_module.LLMClient = LLMClient
    context_manager_module.LLMContextManager = LLMContextManager
    utils_module.APIProvider = APIProvider
    anthropic_module.Anthropic = Anthropic
    pointer_package.llm_client = llm_client_module
    pointer_package.llm_context_manager = context_manager_module
    pointer_package.utils = utils_module
    mm_agents.pointer = pointer_package
    monkeypatch.setitem(sys.modules, "mm_agents", mm_agents)
    monkeypatch.setitem(sys.modules, "mm_agents.pointer", pointer_package)
    monkeypatch.setitem(sys.modules, "mm_agents.pointer.llm_client", llm_client_module)
    monkeypatch.setitem(sys.modules, "mm_agents.pointer.llm_context_manager", context_manager_module)
    monkeypatch.setitem(sys.modules, "mm_agents.pointer.utils", utils_module)
    monkeypatch.setitem(sys.modules, "anthropic", anthropic_module)

    osworld_client._patch_pointer_anthropic_client(
        "https://inference-api.nvidia.com/",
        deadline_monotonic=1000.0,
    )
    client = LLMClient()
    unlogged = client._create_client(APIProvider.ANTHROPIC)
    assert isinstance(unlogged, Anthropic)
    assert unlogged.kwargs["base_url"] == "https://inference-api.nvidia.com"
    assert len(unlogged.kwargs["middleware"]) == 1
    assert client._create_client("other") == ("original", "other")

    context = osworld_client._PointerModelIOContext(
        log_path=str(tmp_path / "model-io-agent.jsonl"),
        identity={"task_id": "task-1"},
        step_ref=[1],
    )
    token = osworld_client._POINTER_MODEL_IO_CONTEXT.set(context)
    try:
        logged = client._create_client(APIProvider.ANTHROPIC)
    finally:
        osworld_client._POINTER_MODEL_IO_CONTEXT.reset(token)

    assert isinstance(logged, osworld_client._PointerAnthropicClientProxy)
    assert logged.messages.create(model="model", messages=[]) == "response"
    records = [
        json.loads(line) for line in (tmp_path / "model-io-agent.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["event"] for record in records] == ["model_request", "model_response"]


def test_pointer_anthropic_proxy_logs_errors_and_preserves_exception(tmp_path: Path) -> None:
    class Messages:
        def create(self, **_kwargs: Any) -> Any:
            raise RuntimeError("provider unavailable")

    class Client:
        messages = Messages()

    log_path = tmp_path / "model-io-agent.jsonl"
    context = osworld_client._PointerModelIOContext(
        log_path=str(log_path),
        identity={"task_id": "task-error"},
        step_ref=[3],
    )
    proxy = osworld_client._PointerAnthropicClientProxy(
        Client(),
        context=context,
        agent_role="planner",
    )

    with pytest.raises(RuntimeError, match="provider unavailable"):
        proxy.messages.create(model="model", messages=[])

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [record["event"] for record in records] == ["model_request", "model_error"]
    assert records[1]["error_type"] == "RuntimeError"
    assert records[0]["call_id"] == records[1]["call_id"]


def test_pointer_model_io_log_failure_does_not_change_sdk_result(tmp_path: Path) -> None:
    class Messages:
        def create(self, **_kwargs: Any) -> str:
            return "response"

    class Client:
        messages = Messages()

    blocked_parent = tmp_path / "not-a-directory"
    blocked_parent.write_text("file", encoding="utf-8")
    context = osworld_client._PointerModelIOContext(
        log_path=str(blocked_parent / "model-io-agent.jsonl"),
        identity={"task_id": "task-logging-failure"},
        step_ref=[1],
    )
    proxy = osworld_client._PointerAnthropicClientProxy(
        Client(),
        context=context,
        agent_role="verifier",
    )

    assert proxy.messages.create(model="model", messages=[]) == "response"


def test_pointer_model_io_serialization_failure_does_not_change_sdk_result(monkeypatch, tmp_path: Path) -> None:
    class Messages:
        def create(self, **_kwargs: Any) -> str:
            return "response"

    class Client:
        messages = Messages()

    context = osworld_client._PointerModelIOContext(
        log_path=str(tmp_path / "model-io-agent.jsonl"),
        identity={"task_id": "task-serialization-failure"},
        step_ref=[1],
    )
    proxy = osworld_client._PointerAnthropicClientProxy(
        Client(),
        context=context,
        agent_role="verifier",
    )

    def fail_hash(_value: Any) -> str:
        raise RuntimeError("diagnostic serialization failed")

    monkeypatch.setattr(osworld_client, "_pointer_io_sha256", fail_hash)

    assert proxy.messages.create(model="model", messages=[]) == "response"


def test_pointer_model_io_context_is_opt_in_and_task_scoped(monkeypatch, tmp_path: Path) -> None:
    step_ref = [0]
    monkeypatch.delenv("OSWORLD_MODEL_IO_LOG", raising=False)
    assert (
        osworld_client._pointer_model_io_context(
            {"run_id": "run-20", "task_id": "task-1"},
            endpoint="https://inference-api.nvidia.com",
            served_model="azure/anthropic/claude-opus-4-7",
            step_ref=step_ref,
        )
        is None
    )

    log_path = tmp_path / "model-io-agent.jsonl"
    monkeypatch.setenv("OSWORLD_MODEL_IO_LOG", str(log_path))
    monkeypatch.setenv("NEMO_GYM_SOURCE_COMMIT", "09a895d")
    context = osworld_client._pointer_model_io_context(
        {"run_id": "run-20", "task_id": "task-1", "domain": "chrome"},
        endpoint="https://inference-api.nvidia.com",
        served_model="azure/anthropic/claude-opus-4-7",
        step_ref=step_ref,
    )

    assert context is not None
    assert context.log_path == str(log_path)
    assert context.step_ref is step_ref
    assert context.identity == {
        "run_id": "run-20",
        "task_id": "task-1",
        "domain": "chrome",
        "adapter": "gym",
        "endpoint": "https://inference-api.nvidia.com",
        "served_model": "azure/anthropic/claude-opus-4-7",
        "source_commit": "09a895d",
    }


def test_pointer_rollout_sets_and_resets_model_io_context(monkeypatch, tmp_path: Path) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setenv("OSWORLD_POINTER_RESULTS_DIR", str(tmp_path / "pointer"))
    monkeypatch.setenv("OSWORLD_MODEL_IO_LOG", str(tmp_path / "model-io-agent.jsonl"))
    observed_contexts: List[osworld_client._PointerModelIOContext | None] = []
    monkeypatch.setattr(
        osworld_client,
        "_patch_pointer_anthropic_client",
        lambda _base_url, **_kwargs: observed_contexts.append(osworld_client._POINTER_MODEL_IO_CONTEXT.get()),
    )

    result = osworld_client.run_osworld_task(
        {"id": "task-pointer-context", "instruction": "Use Pointer."},
        model_fn=lambda *_args: "unused",
        runner_name="pointer_agent",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakePointerAgent",
        policy_base_url="https://inference-api.nvidia.com",
        policy_api_key="test-key",  # pragma: allowlist secret
        policy_model_name="azure/anthropic/claude-opus-4-7",
        log_context={"run_id": "run-20", "task_attempt": 2},
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.error is None
    assert len(observed_contexts) == 1
    assert observed_contexts[0] is not None
    assert observed_contexts[0].identity["task_id"] == "task-pointer-context"
    assert observed_contexts[0].identity["task_attempt"] == 2
    assert observed_contexts[0].step_ref == [1]
    assert osworld_client._POINTER_MODEL_IO_CONTEXT.get() is None


def test_pointer_config_sync_uses_anthropic_provider_for_policy_endpoint(monkeypatch) -> None:
    class FakeAPIProvider:
        ANTHROPIC = "anthropic"
        BEDROCK = "bedrock"

    class FakePointerConfig:
        provider = FakeAPIProvider.BEDROCK
        executor_model = "claude-opus-4-7"
        gate_model = "claude-sonnet-4-6"
        planner_model = "claude-sonnet-4-6"
        verifier_model = "claude-sonnet-4-6"
        summarization_model = "claude-haiku-4-5"

    config_module = ModuleType("mm_agents.pointer.config")
    utils_module = ModuleType("mm_agents.pointer.utils")
    config_module.config = FakePointerConfig()
    utils_module.APIProvider = FakeAPIProvider

    monkeypatch.setitem(sys.modules, "mm_agents.pointer.config", config_module)
    monkeypatch.setitem(sys.modules, "mm_agents.pointer.utils", utils_module)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://inference-api.nvidia.com")
    monkeypatch.setenv("POINTER_GATE_AGENT_MODEL", "azure/anthropic/claude-sonnet-4-6")
    monkeypatch.setenv("POINTER_PLANNER_AGENT_MODEL", "azure/anthropic/claude-sonnet-4-6")
    monkeypatch.setenv("POINTER_VERIFIER_AGENT_MODEL", "azure/anthropic/claude-sonnet-4-6")
    monkeypatch.setenv("POINTER_SUMMARIZATION_MODEL", "azure/anthropic/claude-haiku-4-5")

    osworld_client._sync_pointer_config("azure/anthropic/claude-opus-4-7")

    pointer_config = config_module.config
    assert pointer_config.provider == FakeAPIProvider.ANTHROPIC
    assert pointer_config.executor_model == "azure/anthropic/claude-opus-4-7"
    assert pointer_config.gate_model == "azure/anthropic/claude-sonnet-4-6"
    assert pointer_config.planner_model == "azure/anthropic/claude-sonnet-4-6"
    assert pointer_config.verifier_model == "azure/anthropic/claude-sonnet-4-6"
    assert pointer_config.summarization_model == "azure/anthropic/claude-haiku-4-5"


def test_pointer_env_evaluate_receives_eval_logger(monkeypatch, tmp_path) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    monkeypatch.setenv("OSWORLD_POINTER_RESULTS_DIR", str(tmp_path))

    result = osworld_client.run_osworld_task(
        {"id": "task-pointer-eval", "instruction": "Evaluate through Pointer env."},
        model_fn=lambda *_args: (_ for _ in ()).throw(AssertionError("pointer_agent should not use model_fn")),
        runner_name="pointer_agent",
        env_class_path="fake.FakePointerEnv",
        agent_class_path="fake.FakePointerAgent",
        policy_base_url="https://inference-api.nvidia.com/v1",
        policy_api_key="test-key",  # pragma: allowlist secret
        policy_model_name="azure/anthropic/claude-opus-4-7",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.reward == 1.0
    assert result.score == 1.0
    assert result.error is None


@pytest.mark.parametrize(("http_status", "reported"), [(502, True), (None, True), (404, False)])
def test_a_guest_start_timeout_is_reported_as_a_sandbox_start_failure(monkeypatch, http_status, reported) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    last_reply = f"HTTP {http_status}, bytes=0" if http_status else "ConnectionError: refused"

    def start_fails(self, **kwargs):
        timeout = OSWorldGuestStartTimeoutError(
            f"OSWorld guest did not become ready within 900s: {last_reply}",
            provider="docker",
            http_status=http_status,
            sandbox_id="sbx-1",
        )
        raise RuntimeError("environment start failed") from timeout  # the OSWorld environment may wrap it

    monkeypatch.setattr(FakeEnv, "__init__", start_fails)

    result = osworld_client.run_osworld_task(
        {"id": "task-start-timeout", "instruction": "Never starts."},
        model_fn=lambda *_args: "unused",
        runner_name="prompt_agent_computer_13",
        env_class_path="fake.FakeEnv",
        agent_class_path="fake.FakePromptAgent",
        messages_model_fn=lambda _messages, _payload: "unused",
        max_steps=1,
        sleep_after_execution=0,
        task_timeout=10,
    )

    expected = {
        "provider": "docker",
        "http_status": http_status,
        "message": f"OSWorld guest did not become ready within 900s: {last_reply}",
        "sandbox_id": "sbx-1",
    }
    assert result.sandbox_start_failure == (expected if reported else None)
    # The score and the runtime mask do not change.
    assert (result.reward, result.mask_sample, result.evaluation_completed) == (0.0, True, False)


def test_rollout_timeout_counts_the_agent_loop_and_masks_the_rollout(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    clock = iter(range(0, 10_000, 100))
    monkeypatch.setattr(osworld_client.time, "monotonic", lambda: float(next(clock)))

    result = osworld_client.run_osworld_task(
        {"id": "task-rollout-timeout", "instruction": "Keep clicking."},
        model_fn=lambda *_args: "```pyautogui.click(1, 1)```",
        env_class_path="fake.FakeEnv",
        sleep_after_execution=0,
        max_steps=50,
        task_timeout=1_000_000,
        rollout_timeout_s=1200,
    )

    assert "rollout_timeout_s exceeded (1200s)" in (result.error or "")
    assert result.mask_sample is True
    assert 0 < len(result.steps) < 50


class FakeSnapshotController(FakeController):
    def __init__(self) -> None:
        super().__init__()
        self.cache_dirs: list[str] = []

    def reset_cache_dir(self, cache_dir: str) -> None:
        self.cache_dirs.append(cache_dir)


class FakeSnapshotEnv(FakeEnv):
    """A DesktopEnv whose guest can be snapshotted, with the state ``_reset_snapshot_env`` binds."""

    snapshots: list[str] = []

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.controller = FakeSnapshotController()
        self.setup_controller = self.controller
        self._traj_no = 3
        self._step_no = 7
        self.action_history = ["stale"]
        self.enable_proxy = kwargs.get("enable_proxy", False)
        self.cache_dir = kwargs.get("cache_dir", "cache")
        self.config: list[Any] = []
        self.resets: list[dict[str, Any]] = []
        self.provider = SimpleNamespace(snapshot=self._snapshot)

    def reset(self, task_config: dict[str, Any]) -> dict[str, Any]:
        self.resets.append(task_config)
        return super().reset(task_config)

    def _set_task_info(self, task_config: dict[str, Any]) -> None:
        self.task_config = task_config
        self.config = task_config.get("config", [])

    def _snapshot(self, *, name: str) -> str:
        FakeSnapshotEnv.snapshots.append(name)
        return f"id-{name}"


def test_a_rollout_from_a_snapshot_binds_the_task_without_rerunning_setup(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    real_load_attr = osworld_client.load_attr
    monkeypatch.setattr(
        osworld_client,
        "load_attr",
        lambda path: FakeSnapshotEnv if path == "fake.FakeSnapshotEnv" else real_load_attr(path),
    )
    task = {"id": "task-snapshot", "instruction": "Finish the task.", "config": [{"type": "launch"}]}

    result = osworld_client.run_osworld_task(
        task,
        model_fn=lambda *_args: "```DONE```",
        env_class_path="fake.FakeSnapshotEnv",
        sandbox_provider_config={"e2b": {}},
        sandbox_spec={"image": "osworld-slim"},
        sandbox_snapshot_id="snap-1",
        sleep_after_execution=0,
        task_timeout=10,
    )

    assert result.finished is True
    env = FakeEnv.instances[0]
    assert env.kwargs["sandbox_snapshot_id"] == "snap-1"
    assert env.resets == []
    assert env.task_config["id"] == "task-snapshot"
    assert (env._traj_no, env._step_no, env.action_history, env.is_environment_used) == (4, 0, [], True)
    assert env.controller.cache_dirs == ["cache"]


def test_a_snapshot_id_requires_a_sandbox_provider(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    with pytest.raises(ValueError, match="sandbox_snapshot_id requires sandbox_provider"):
        osworld_client.run_osworld_task(
            {"id": "task-snapshot", "instruction": "Finish the task."},
            model_fn=lambda *_args: "```DONE```",
            env_class_path="fake.FakeEnv",
            sandbox_snapshot_id="snap-1",
            task_timeout=10,
        )


def test_prepare_snapshot_runs_setup_once_settles_snapshots_and_stops_the_guest(monkeypatch) -> None:
    FakeEnv.instances.clear()
    FakeSnapshotEnv.snapshots.clear()
    sleeps: list[float] = []
    monkeypatch.setattr(
        osworld_client,
        "load_attr",
        lambda path: FakeSnapshotEnv if path == osworld_client.SANDBOX_DESKTOP_ENV_CLASS else pytest.fail(path),
    )
    monkeypatch.setattr(osworld_client, "_patch_chrome_setup_cdp_lifecycle", lambda: None)
    monkeypatch.setattr(osworld_client.time, "sleep", sleeps.append)

    snapshot_id = osworld_client.prepare_osworld_snapshot(
        {"id": "task-snapshot", "instruction": "Finish the task.", "config": [{"type": "launch"}]},
        snapshot_name="osworld-group-abc",
        sandbox_provider_config={"e2b": {}},
        sandbox_spec={"image": "osworld-slim"},
        sandbox_vnc_guest_port=6901,
        post_setup_settle_s=20.0,
    )

    assert snapshot_id == "id-osworld-group-abc"
    env = FakeEnv.instances[0]
    assert env.kwargs["sandbox_provider"] == {"e2b": {}}
    assert env.kwargs["sandbox_vnc_guest_port"] == 6901
    assert env.kwargs.get("sandbox_snapshot_id") is None
    assert [reset["id"] for reset in env.resets] == ["task-snapshot"]
    assert sleeps == [20.0]
    assert FakeSnapshotEnv.snapshots == ["osworld-group-abc"]
    assert env.closed is True


def test_prepare_snapshot_returns_snapshot_id_when_close_raises(monkeypatch) -> None:
    class FailingCloseSnapshotEnv(FakeSnapshotEnv):
        def close(self) -> None:
            raise RuntimeError("close timed out")

    FakeEnv.instances.clear()
    FakeSnapshotEnv.snapshots.clear()
    monkeypatch.setattr(
        osworld_client,
        "load_attr",
        lambda path: (
            FailingCloseSnapshotEnv if path == osworld_client.SANDBOX_DESKTOP_ENV_CLASS else pytest.fail(path)
        ),
    )
    monkeypatch.setattr(osworld_client, "_patch_chrome_setup_cdp_lifecycle", lambda: None)

    snapshot_id = osworld_client.prepare_osworld_snapshot(
        {"id": "task-snapshot", "instruction": "Finish the task.", "config": [{"type": "launch"}]},
        snapshot_name="osworld-group-close-fail",
        sandbox_provider_config={"e2b": {}},
        sandbox_spec={"image": "osworld-slim"},
    )

    assert snapshot_id == "id-osworld-group-close-fail"


def _spy_frozen_evaluators(monkeypatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    def register(task_config: dict[str, Any], root: str) -> list[str]:
        resets = len(getattr(FakeEnv.instances[-1], "resets", [])) if FakeEnv.instances else 0
        calls.append(("register", task_config["id"], root, resets))
        return ["metrics:check_rows"]

    monkeypatch.setattr(osworld_client, "register_frozen_evaluators", register)
    monkeypatch.setattr(osworld_client, "clear_frozen_evaluators", lambda: calls.append(("clear",)))
    return calls


def test_frozen_evaluators_wrap_the_rollout_and_score_binary_tasks(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    calls = _spy_frozen_evaluators(monkeypatch)
    monkeypatch.setattr(FakeEnv, "evaluate", lambda self: 0.5)
    task = {"id": "task-rlvr", "instruction": "Finish the task.", "metadata": {"binary_final_reward": True}}

    result = osworld_client.run_osworld_task(
        task,
        model_fn=lambda *_args: "```DONE```",
        env_class_path="fake.FakeEnv",
        sleep_after_execution=0,
        frozen_evaluator_root="/snapshot/tmp_funcs",
    )
    unscored = osworld_client.run_osworld_task(
        task, model_fn=lambda *_args: "```DONE```", env_class_path="fake.FakeEnv", sleep_after_execution=0
    )

    assert calls == [("register", "task-rlvr", "/snapshot/tmp_funcs", 0), ("clear",), ("clear",)]
    assert result.score == 0.0 and result.error is None
    assert unscored.score == 0.5


def test_frozen_evaluators_refuse_the_remote_resources_path(monkeypatch) -> None:
    _patch_client_for_fake_runtime(monkeypatch)
    calls = _spy_frozen_evaluators(monkeypatch)

    with pytest.raises(ValueError, match="local resources path"):
        osworld_client.run_osworld_task(
            {"id": "task-rlvr", "instruction": "Finish the task."},
            model_fn=lambda *_args: "```DONE```",
            provider_name="remote_docker",
            resources_server_url="http://resources.example",
            frozen_evaluator_root="/snapshot/tmp_funcs",
        )

    assert calls == []


def test_prepare_snapshot_registers_frozen_evaluators_before_setup(monkeypatch) -> None:
    FakeEnv.instances.clear()
    calls = _spy_frozen_evaluators(monkeypatch)
    monkeypatch.setattr(osworld_client, "load_attr", lambda _path: FakeSnapshotEnv)
    monkeypatch.setattr(osworld_client, "_patch_chrome_setup_cdp_lifecycle", lambda: None)

    osworld_client.prepare_osworld_snapshot(
        {"id": "task-rlvr", "instruction": "Finish the task."},
        snapshot_name="osworld-group-abc",
        sandbox_provider_config={"e2b": {}},
        sandbox_spec={"image": "osworld-slim"},
        frozen_evaluator_root="/snapshot/tmp_funcs",
    )

    assert calls == [("register", "task-rlvr", "/snapshot/tmp_funcs", 0), ("clear",)]
    assert len(FakeEnv.instances[0].resets) == 1


def test_prepare_snapshot_stops_the_guest_when_setup_fails(monkeypatch) -> None:
    FakeEnv.instances.clear()

    class FailingSetupEnv(FakeSnapshotEnv):
        def reset(self, task_config: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("setup failed")

    monkeypatch.setattr(osworld_client, "load_attr", lambda _path: FailingSetupEnv)
    monkeypatch.setattr(osworld_client, "_patch_chrome_setup_cdp_lifecycle", lambda: None)

    with pytest.raises(RuntimeError, match="setup failed"):
        osworld_client.prepare_osworld_snapshot(
            {"id": "task-snapshot", "instruction": "Finish the task."},
            snapshot_name="osworld-group-abc",
            sandbox_provider_config={"e2b": {}},
            sandbox_spec={"image": "osworld-slim"},
        )

    assert FakeEnv.instances[0].closed is True
