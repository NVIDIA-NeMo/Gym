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
import base64
import json
import logging
import os
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, call
from uuid import uuid4

import anyio
from fastapi import Request
from pydantic import ValidationError
from pytest import LogCaptureFixture, MonkeyPatch, fixture, mark, raises, skip

from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.config import ModelServerRef, ResourcesServerRef
from nemo_gym.core import (
    PROVIDER_IO_TIMEOUT,
    PROVIDER_OOM_KILLED,
    PROVIDER_STATUS_UNAVAILABLE,
    PROVIDER_UNAVAILABLE,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseInputTokensDetails,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
    NeMoGymResponseOutputTokensDetails,
    NeMoGymResponseReasoningItem,
    NeMoGymResponseUsage,
    NeMoGymSummary,
    NgFailureEvent,
    RequestFailureLog,
    SandboxFailureDetails,
)
from nemo_gym.sandbox import CPU_CAP_ENV_VARS, SandboxHandle
from nemo_gym.sandbox.testing import fake_sandbox
from nemo_gym.trajectory import (
    NG_AGENT_SANDBOX_OBSERVATION_KEY,
    AgentInvocation,
    SandboxObservation,
    ToolCallObservation,
    TrajectoryRecord,
)
from nemo_gym.utils import IS_NEMO_GYM_FASTAPI_WORKER_KEY_NAME
from responses_api_agents.opencode_sandboxed_agent import app as app_module
from responses_api_agents.opencode_sandboxed_agent.app import (
    OpenCodeSandboxedAgent,
    OpenCodeSandboxedAgentConfig,
    OpenCodeSandboxedAgentRunRequest,
)


def sandbox_io_timeout(reason: str) -> NgFailureEvent:
    return NgFailureEvent(boundary="sandbox", failure_kind=PROVIDER_IO_TIMEOUT, failure_reason=reason)


def sandbox_unavailable(reason: str) -> NgFailureEvent:
    return NgFailureEvent(boundary="sandbox", failure_kind=PROVIDER_UNAVAILABLE, failure_reason=reason)


def sandbox_status_unavailable(reason: str) -> NgFailureEvent:
    return NgFailureEvent(boundary="sandbox", failure_kind=PROVIDER_STATUS_UNAVAILABLE, failure_reason=reason)


def sandbox_oom(reason: str, *, sandbox_id: str = "task-5") -> NgFailureEvent:
    return NgFailureEvent(
        boundary="sandbox",
        failure_kind=PROVIDER_OOM_KILLED,
        failure_reason=reason,
        details=SandboxFailureDetails(provider="opensandbox", sandbox_id=sandbox_id),
    )


class TestOpenCodeSandboxedAgent:
    def test_import_only_loads_shared_opencode_modules(self) -> None:
        code = (
            f"import sys; import responses_api_agents; responses_api_agents.__path__ = [{str(Path(__file__).resolve().parents[2])!r}]; "
            "import responses_api_agents.opencode_sandboxed_agent.app; "
            "assert {name for name in sys.modules if name == 'responses_api_agents.opencode_agent' "
            "or name.startswith('responses_api_agents.opencode_agent.')} == "
            "{'responses_api_agents.opencode_agent', 'responses_api_agents.opencode_agent.observability', "
            "'responses_api_agents.opencode_agent.runtime'}"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=30)

    def _create_config(self) -> OpenCodeSandboxedAgentConfig:
        return OpenCodeSandboxedAgentConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            resources_server=ResourcesServerRef(type="resources_servers", name=""),
            model_server=ModelServerRef(type="responses_api_models", name=""),
            opencode_version="",
            sandbox_provider="",
            sandbox_config=dict(),
            sandbox_timeout=60,
            opencode_max_context_window=0,
            token_id_capture=True,
        )

    @mark.parametrize("worker", [False, True])
    def test_only_the_main_process_logs_the_deprecation_once(
        self, caplog: LogCaptureFixture, monkeypatch: MonkeyPatch, worker: bool
    ) -> None:
        """Workers of a multi-worker server rebuild it after the main process has logged the warning."""
        app_module._warn_deprecated_once.cache_clear()
        monkeypatch.setenv(IS_NEMO_GYM_FASTAPI_WORKER_KEY_NAME, "1" if worker else "")
        with caplog.at_level(logging.WARNING, logger=app_module.__name__):
            for _ in range(2):
                OpenCodeSandboxedAgent(config=self._create_config(), server_client=MagicMock(spec=ServerClient))

        warnings = [r.getMessage() for r in caplog.records if r.name == app_module.__name__]
        assert warnings == ([] if worker else [app_module.DEPRECATION_WARNING])
        for phrase in (
            "legacy /run",
            "allowed_agents",
            "sandbox_handle",
            "vibench_agent",
            "opencode_agent/README.md",
        ):
            assert phrase in app_module.DEPRECATION_WARNING

    async def test_start_sandbox_derives_cpu_cap_env_from_cpu_limit(self, monkeypatch: MonkeyPatch) -> None:
        sandbox = MagicMock()
        sandbox.start = AsyncMock()
        sandbox.pty = AsyncMock()
        monkeypatch.setattr(app_module, "get_global_config_dict", lambda: {})
        monkeypatch.setattr(app_module, "create_provider", lambda *_: SimpleNamespace(name="opensandbox"))
        monkeypatch.setattr(app_module, "resolve_provider_config", lambda *_: SimpleNamespace(name="opensandbox"))
        monkeypatch.setattr(app_module, "resolve_provider_metadata", lambda *_: {})
        monkeypatch.setattr(app_module, "AsyncSandbox", MagicMock(return_value=sandbox))

        async def created_spec(sandbox_config: Dict[str, Any]) -> Any:
            config = self._create_config()
            config.sandbox_config = sandbox_config
            server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
            await server._start_sandbox()
            return sandbox.start.await_args.args[0]

        # Floored to whole cores; every cap gets the same value.
        spec = await created_spec({"resources": {"cpu": 2.7, "memory_mib": 8192}})
        assert spec.env == {name: "2" for name in CPU_CAP_ENV_VARS}
        spec = await created_spec({"resources": {"cpu": 0.5}})
        assert spec.env["OMP_NUM_THREADS"] == "1"

        # Opt-out and no-cpu-limit paths inject nothing.
        assert (await created_spec({"resources": {"cpu": 2}, "derive_cpu_env": False})).env == {}
        assert (await created_spec({"resources": {"memory_mib": 8192}})).env == {}

        # Explicit sandbox_config.env is passed through and wins over the derived caps.
        spec = await created_spec(
            {"resources": {"cpu": 2}, "env": {"EXECD_API_GRACE_SHUTDOWN": "50ms", "OMP_NUM_THREADS": "4"}}
        )
        assert spec.env["EXECD_API_GRACE_SHUTDOWN"] == "50ms"
        assert spec.env["OMP_NUM_THREADS"] == "4"
        assert all(spec.env[name] == "2" for name in CPU_CAP_ENV_VARS if name != "OMP_NUM_THREADS")

    async def test_start_sandbox_connects_in_the_seeded_workdir(self, monkeypatch: MonkeyPatch) -> None:
        async_sandbox = MagicMock()
        async_sandbox.connect = AsyncMock(return_value=MagicMock())
        monkeypatch.setattr(app_module, "get_global_config_dict", lambda: {})
        monkeypatch.setattr(app_module, "create_provider", lambda *_: MagicMock())
        monkeypatch.setattr(app_module, "resolve_provider_config", lambda *_: MagicMock())
        monkeypatch.setattr(app_module, "resolve_provider_metadata", lambda *_: {})
        monkeypatch.setattr(app_module, "AsyncSandbox", async_sandbox)
        server = OpenCodeSandboxedAgent(config=self._create_config(), server_client=MagicMock(spec=ServerClient))

        await server._start_sandbox(sandbox_id="sb-1", workdir="/workspace/repo")
        assert async_sandbox.connect.await_args.args[0] == {"sandbox_id": "sb-1", "workdir": "/workspace/repo"}

        await server._start_sandbox(sandbox_id="sb-2")
        assert async_sandbox.connect.await_args.args[0] == {"sandbox_id": "sb-2", "workdir": None}

    @fixture
    def opencode_export_test_data(self) -> Dict[str, Any]:
        test_data_path = Path(__file__).parent / "opencode_export_test_data.json"
        return json.loads(test_data_path.read_text())

    def test_opencode_export_to_output_items(
        self, opencode_export_test_data: Dict[str, Any], monkeypatch: MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "nemo_gym.models.chat_completions_converter.uuid4", MagicMock(return_value=MagicMock(hex=""))
        )

        actual_output_items = OpenCodeSandboxedAgent._opencode_export_to_output_items(None, opencode_export_test_data)
        expected_output_items = [
            NeMoGymEasyInputMessage(content=[{"text": "hello", "type": "input_text"}], role="user", type="message"),
            NeMoGymResponseOutputMessage(
                id="msg_",
                content=[
                    NeMoGymResponseOutputText(
                        annotations=[], text="Hello! How can I help you today?", type="output_text", logprobs=None
                    )
                ],
                role="assistant",
                status="completed",
                type="message",
            ),
            NeMoGymResponseReasoningItem(
                id="rs_",
                summary=[
                    NeMoGymSummary(
                        text="Let me look at the main implementation of `separability_matrix` in `separable.py` and the `_calculate_separability_matrix` method in `core.py`.",
                        type="summary_text",
                    )
                ],
                type="reasoning",
                encrypted_content=None,
            ),
            NeMoGymResponseFunctionToolCall(
                arguments='{"filePath": "/testbed/astropy/modeling/separable.py"}',
                call_id="chatcmpl-tool-944dd9d62f6ccf66",
                name="read",
                type="function_call",
                id=None,
                status=None,
            ),
            NeMoGymFunctionCallOutput(
                call_id="chatcmpl-tool-944dd9d62f6ccf66",
                output="<path>/testbed/astropy/modeling/separable.py</path>\n<type>file</type>\n<content>\n...(End of file - total 317 lines)\n</content>",
                type="function_call_output",
                id=None,
                status=None,
            ),
        ]

        assert expected_output_items == actual_output_items

    def test_null_text_keeps_the_empty_message_with_capture(self) -> None:
        export = {"messages": [{"info": {"role": "assistant"}, "parts": [{"type": "text", "text": None}]}]}
        hint = {}
        for collector in (None, hint):
            output = OpenCodeSandboxedAgent._opencode_export_to_output_items(None, export, terminal_metadata=collector)
            assert [item.type for item in output] == ["message"]
            assert [part.text for part in output[0].content] == [""]
        assert hint == {}

    def test_split_reply_keeps_the_original_text_for_attribution(self) -> None:
        from nemo_gym.models.token_capture import TokenEntry, resolve_terminal

        original = "<think>work</think>\n\nanswer"
        parts = [
            {"type": "text", "text": original},
            {"type": "step-finish"},
            {"type": "step-start"},
            {"type": "text", "text": "<think>later</think>"},
        ]
        export = {"messages": [{"info": {"role": "assistant"}, "parts": parts}]}
        metadata = {}
        output = OpenCodeSandboxedAgent._opencode_export_to_output_items(None, export, terminal_metadata=metadata)
        assert [item.type for item in output] == ["reasoning", "message", "reasoning"]
        assert output[1].content[0].text == "\n\nanswer"
        entry = TokenEntry(
            capture_key="r",
            model_call_id="kept",
            prompt_token_ids=[1],
            generation_token_ids=[2],
            generation_log_probs=[-0.1],
            output_items=[{"role": "assistant", "content": original}],
        )
        response = {**metadata, "output": [i.model_dump() for i in output]}
        assert resolve_terminal([entry], response).model_call_id == "kept"

    def test_opencode_export_to_usages(self, opencode_export_test_data: Dict[str, Any]) -> None:
        actual_usages = OpenCodeSandboxedAgent._opencode_export_to_usages(None, opencode_export_test_data)
        expected_usages = [
            NeMoGymResponseUsage(
                input_tokens=7863,
                input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=7808),
                output_tokens=10,
                output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=0),
                total_tokens=7873,
            ),
            NeMoGymResponseUsage(
                input_tokens=8692,
                input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=0),
                output_tokens=71,
                output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=0),
                total_tokens=8763,
            ),
        ]

        assert expected_usages == actual_usages

    @mark.parametrize(
        "cache_read,cache_write,expected_input",
        [(0, 0, 122), (5760, 0, 5882), (0, 5760, 5882), (5000, 760, 5882)],
    )
    def test_usage_includes_cache_in_input_total(self, cache_read: int, cache_write: int, expected_input: int) -> None:
        export = {
            "messages": [
                {
                    "info": {
                        "role": "assistant",
                        "tokens": {
                            "input": 122,
                            "output": 22,
                            "reasoning": 0,
                            "cache": {"read": cache_read, "write": cache_write},
                            "total": expected_input + 22,
                        },
                    }
                }
            ]
        }
        (usage,) = OpenCodeSandboxedAgent._opencode_export_to_usages(None, export)
        assert usage.input_tokens == expected_input
        assert usage.input_tokens_details.cached_tokens == cache_read
        assert usage.output_tokens == 22
        assert usage.total_tokens == expected_input + 22

    def test_cached_input_aggregate_matches_prompt_usage(self) -> None:
        export = {
            "messages": [
                {
                    "info": {
                        "role": "assistant",
                        "tokens": {
                            "input": 5709,
                            "output": 161,
                            "reasoning": 0,
                            "cache": {"read": 0, "write": 0},
                            "total": 5870,
                        },
                    }
                },
                {
                    "info": {
                        "role": "assistant",
                        "tokens": {
                            "input": 122,
                            "output": 22,
                            "reasoning": 0,
                            "cache": {"read": 5760, "write": 0},
                            "total": 5904,
                        },
                    }
                },
            ]
        }
        usage = NeMoGymResponseUsage.sum_from_list(OpenCodeSandboxedAgent._opencode_export_to_usages(None, export))
        assert usage.input_tokens == 11591
        assert usage.input_tokens_details.cached_tokens == 5760
        assert usage.output_tokens == 183
        assert usage.total_tokens == 11774
        assert usage.total_tokens == usage.input_tokens + usage.output_tokens

    @mark.parametrize("reasoning", [0, 4396])
    def test_usage_includes_reasoning_in_output_total(self, reasoning: int) -> None:
        export = {
            "messages": [
                {"info": {"role": "user"}},
                {"info": {"role": "assistant"}},
                *[
                    {
                        "info": {
                            "role": "assistant",
                            "tokens": {
                                "input": 100,
                                "output": output,
                                "reasoning": reasoning,
                                "cache": {"read": 0, "write": 0},
                                "total": 100 + output + reasoning,
                            },
                        }
                    }
                    for output in (3509, 0)
                ],
            ]
        }
        usages = OpenCodeSandboxedAgent._opencode_export_to_usages(None, export)
        assert len(usages) == 2
        assert usages[0].output_tokens == 3509 + reasoning
        assert usages[1].output_tokens == reasoning
        combined = NeMoGymResponseUsage.sum_from_list(usages)
        assert combined.output_tokens == 3509 + 2 * reasoning
        assert combined.output_tokens_details.reasoning_tokens == 2 * reasoning
        assert combined.total_tokens == combined.input_tokens + combined.output_tokens

    @mark.parametrize("stage_ripgrep", [False, True])
    @mark.parametrize("remaining_context", [False, True])
    @mark.parametrize("observability_enabled", [False, True])
    async def test_responses_sanity(
        self,
        opencode_export_test_data: Dict[str, Any],
        monkeypatch: MonkeyPatch,
        tmp_path: Path,
        stage_ripgrep: bool,
        remaining_context: bool,
        observability_enabled: bool,
    ) -> None:
        config = self._create_config()
        config.artifacts_dir = str(tmp_path)
        config.output_token_policy = "remaining_context" if remaining_context else "fixed"
        if stage_ripgrep:
            binary = tmp_path / "rg with spaces"
            binary.write_text("#!/bin/sh\necho 'ripgrep test'\n")
            config = OpenCodeSandboxedAgentConfig.model_validate(
                config.model_dump() | {"local_ripgrep_binary_path": str(binary)}
            )
            config.preinstalled_opencode = True
            config.opencode_version = "test"
        client = MagicMock(spec=ServerClient)
        client.global_config_dict = {"observability_enabled": observability_enabled}
        server = OpenCodeSandboxedAgent(config=config, server_client=client)

        sandbox_mock = MagicMock(sandbox_id="test-sandbox")
        sandbox_mock.exec = AsyncMock(
            side_effect=[
                SimpleNamespace(
                    stdout="Shell: /bin/bash\nOpenCode run finished", stderr="", return_code=0, error_type=None
                ),
                SimpleNamespace(stdout='[{"id": "session-id"}]', stderr="", return_code=0, error_type=None),
                SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None),
            ]
        )

        async def download(remote: str, local: Path) -> None:
            if remote == "/tmp/opencode_export.json":
                local.write_text(json.dumps(opencode_export_test_data))
                return
            # Serve the plugin upload read-back from the real file; the export download is a no-op.
            # The sandbox path carries a prefix the repo file does not, so strip it before looking:
            # /tmp/nemo-gym-plugin-<name> lives under plugins/, /tmp/nemo-gym-<name> beside app.py.
            name = Path(remote).name
            for prefix, subdir in (("nemo-gym-plugin-", "plugins"), ("nemo-gym-", "")):
                if name.startswith(prefix):
                    stem = name[len(prefix) :]
                    base = Path(app_module.__file__).parent
                    source = base / subdir / stem if subdir else base / stem
                    if source.is_file():
                        local.write_bytes(source.read_bytes())
                    return

        sandbox_mock.download = AsyncMock(side_effect=download)
        sandbox_mock.upload = AsyncMock()
        sandbox_mock._handle = SandboxHandle(
            sandbox_id="responses-sanity-sandbox", provider_name="opensandbox", raw=None
        )
        monkeypatch.setattr(server, "_sandbox_id_to_sandbox", {"": sandbox_mock})
        monkeypatch.setattr(
            server, "_create_opencode_config", AsyncMock(return_value={"plugin": ["file:///user-plugin.js"]})
        )

        monkeypatch.setattr(
            "responses_api_agents.opencode_sandboxed_agent.app.uuid4", MagicMock(return_value=MagicMock(hex=""))
        )
        monkeypatch.setattr(
            "nemo_gym.models.chat_completions_converter.uuid4", MagicMock(return_value=MagicMock(hex=""))
        )
        monkeypatch.setattr("responses_api_agents.opencode_sandboxed_agent.app.time", MagicMock(return_value=0.0))

        actual_response = await server.responses(
            request=MagicMock(
                session={SESSION_ID_KEY: "my session"},
                cookies={"sandbox_id": ""},
                path_params={"rollout_id": "direct-call"},
            ),
            body=NeMoGymResponseCreateParamsNonStreaming(
                input=[{"role": "user", "content": "hello"}],
            ),
        )
        command = sandbox_mock.exec.await_args_list[0].kwargs["command"]
        command_config = next(
            arg.split("=", 1)[1] for arg in shlex.split(command) if arg.startswith("OPENCODE_CONFIG_CONTENT=")
        )
        plugins = json.loads(command_config)["plugin"]
        assert plugins[0] == "file:///user-plugin.js"
        if observability_enabled:
            sandbox_mock.upload.assert_any_await(
                app_module.OBSERVABILITY_PATCH, app_module._REMOTE_ASSISTANT_MESSAGE_PLUGIN
            )
            assert plugins == ["file:///user-plugin.js", f"file://{app_module._REMOTE_ASSISTANT_MESSAGE_PLUGIN}"]
        else:
            assert plugins == ["file:///user-plugin.js"]

        assert sandbox_mock.upload.await_count == (
            len(server._plugin_uploads()) + int(observability_enabled) + int(stage_ripgrep)
        )

        expected_response = NeMoGymResponse(
            id="resp_",
            created_at=0.0,
            error=None,
            incomplete_details=None,
            instructions=None,
            metadata=None,
            model="",
            object="response",
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg_",
                    content=[
                        NeMoGymResponseOutputText(
                            annotations=[], text="Hello! How can I help you today?", type="output_text", logprobs=None
                        )
                    ],
                    role="assistant",
                    status="completed",
                    type="message",
                ),
                NeMoGymResponseReasoningItem(
                    id="rs_",
                    summary=[
                        NeMoGymSummary(
                            text="Let me look at the main implementation of `separability_matrix` in `separable.py` and the `_calculate_separability_matrix` method in `core.py`.",
                            type="summary_text",
                        )
                    ],
                    type="reasoning",
                    encrypted_content=None,
                ),
                NeMoGymResponseFunctionToolCall(
                    arguments='{"filePath": "/testbed/astropy/modeling/separable.py"}',
                    call_id="chatcmpl-tool-944dd9d62f6ccf66",
                    name="read",
                    type="function_call",
                    id=None,
                    status=None,
                ),
                NeMoGymFunctionCallOutput(
                    call_id="chatcmpl-tool-944dd9d62f6ccf66",
                    output="<path>/testbed/astropy/modeling/separable.py</path>\n<type>file</type>\n<content>\n...(End of file - total 317 lines)\n</content>",
                    type="function_call_output",
                    id=None,
                    status=None,
                ),
            ],
            parallel_tool_calls=True,
            temperature=None,
            tool_choice="auto",
            tools=[],
            top_p=None,
            background=None,
            conversation=None,
            max_output_tokens=None,
            max_tool_calls=None,
            previous_response_id=None,
            prompt=None,
            prompt_cache_key=None,
            reasoning=None,
            safety_identifier=None,
            service_tier=None,
            status=None,
            text=None,
            top_logprobs=None,
            truncation=None,
            usage=NeMoGymResponseUsage(
                input_tokens=16555,
                input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=7808),
                output_tokens=81,
                output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=0),
                total_tokens=16636,
            ),
            user=None,
        )

        assert expected_response == actual_response
        # Execution uploads plugins even when a resource supplied this sandbox.
        expected_uploads = []
        if remaining_context:
            expected_uploads.append(
                call(Path(app_module.__file__).with_name("remaining-context.js"), "/tmp/nemo-gym-remaining-context.js")
            )
        if observability_enabled:
            expected_uploads.append(call(app_module.OBSERVABILITY_PATCH, app_module._REMOTE_ASSISTANT_MESSAGE_PLUGIN))
        if stage_ripgrep:
            expected_uploads.append(call(binary, "/tmp/nemo-gym-ripgrep-"))
        assert sandbox_mock.upload.await_args_list == expected_uploads
        # Each plugin upload is followed by its read-back; the patch and ripgrep stay plain uploads.
        expected_calls = ["upload", "download"] * int(remaining_context)
        expected_calls += ["upload"] * (int(observability_enabled) + int(stage_ripgrep))
        assert [mock_call[0] for mock_call in sandbox_mock.mock_calls[: len(expected_calls) + 1]] == [
            *expected_calls,
            "exec",
        ]
        assert not any(key.startswith("_ng_") for key in server._sandbox_id_to_run_result[""])
        assert "XDG_DATA_HOME" not in sandbox_mock.exec.await_args_list[0].kwargs["command"]
        command = sandbox_mock.exec.await_args_list[0].kwargs["command"]
        if stage_ripgrep:
            # Run the generated launch command: a readable upload may not be movable.
            upload_dir = tmp_path / "uploads"
            upload_dir.mkdir()
            uploaded = upload_dir / "rg"
            shutil.copyfile(binary, uploaded)
            uploaded.chmod(0o444)
            upload_dir.chmod(0o555)
            home = tmp_path / "agent home"
            bin_dir = home / ".opencode/bin"
            bin_dir.mkdir(parents=True)
            opencode = bin_dir / "opencode"
            opencode.write_text(
                '#!/bin/sh\nif [ "$1" = --version ]; then echo test; '
                'else rg --version && touch "$HOME/agent-started"; fi\n'
            )
            opencode.chmod(0o755)
            local_command = (
                command.replace("/tmp/nemo-gym-ripgrep-", shlex.quote(str(uploaded)))
                .replace("/tmp/nemo-gym-mcp-setup-error", shlex.quote(str(tmp_path / "mcp-error")))
                .replace(app_module.STABLE_DATE_MARKER, shlex.quote(str(tmp_path / "stable-date")))
            )
            try:
                completed = subprocess.run(
                    ["sh", "-c", local_command],
                    env={"HOME": str(home), "PATH": f"{bin_dir}{os.pathsep}{os.defpath}"},
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=10,
                )
            finally:
                upload_dir.chmod(0o755)
            assert completed.returncode == 0, completed.stderr
            installed = bin_dir / "rg"
            assert installed.read_bytes() == uploaded.read_bytes() == binary.read_bytes()
            assert installed.stat().st_mode & 0o777 == 0o755
            assert installed.stat().st_uid == os.getuid()
            assert (home / "agent-started").is_file()
            (home / "agent-started").unlink()
            opencode.write_bytes(opencode.read_bytes().replace(b"echo test", b"echo wrong-version"))
            mismatched = subprocess.run(
                ["sh", "-c", local_command],
                env={"HOME": str(home), "PATH": f"{bin_dir}{os.pathsep}{os.defpath}"},
                capture_output=True,
                timeout=10,
            )
            assert mismatched.returncode != 0
            assert not (home / "agent-started").is_file()
        else:
            assert "nemo-gym-ripgrep" not in command

    def _responses_request(self):
        return MagicMock(
            session={SESSION_ID_KEY: "my session"},
            cookies={"sandbox_id": ""},
            path_params={"rollout_id": "direct-call"},
        )

    def _mock_sandbox(self, monkeypatch: MonkeyPatch, server: OpenCodeSandboxedAgent) -> MagicMock:
        """A sandbox whose run, session list and export succeed; the export file is read as empty."""
        sandbox_mock = MagicMock(sandbox_id="test-sandbox")
        sandbox_mock.exec = AsyncMock(
            side_effect=[
                SimpleNamespace(
                    stdout="Shell: /bin/bash\nOpenCode run finished", stderr="", return_code=0, error_type=None
                ),
                SimpleNamespace(stdout='[{"id": "session-id"}]', stderr="", return_code=0, error_type=None),
                SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None),
            ]
        )

        async def download(remote_path, local_path):
            if str(remote_path).endswith(".json"):
                Path(local_path).write_text(json.dumps({"messages": [{"info": {"role": "assistant"}, "parts": []}]}))
            else:
                raise FileNotFoundError(remote_path)

        sandbox_mock.download = AsyncMock(side_effect=download)
        sandbox_mock.upload = AsyncMock()
        monkeypatch.setattr(server, "_sandbox_id_to_sandbox", {"": sandbox_mock})
        monkeypatch.setattr(server, "_create_opencode_config", AsyncMock(return_value={}))
        monkeypatch.setattr("responses_api_agents.opencode_sandboxed_agent.app.Path.exists", lambda self: False)
        return sandbox_mock

    async def test_responses_uploads_input_images_and_attaches_them_to_the_run(self, monkeypatch: MonkeyPatch) -> None:
        """Each input_image data URI is decoded, uploaded under the fixed attachments directory with the
        extension OpenCode's mime sniff expects, and passed with -f ahead of the unchanged text query."""
        server = OpenCodeSandboxedAgent(config=self._create_config(), server_client=MagicMock(spec=ServerClient))
        sandbox_mock = self._mock_sandbox(monkeypatch, server)
        uploaded: dict[str, tuple[bytes, int]] = {}

        async def upload(local_path, remote_path):
            # The staging file is deleted after the upload, so record it now.
            uploaded[remote_path] = (Path(local_path).read_bytes(), Path(local_path).stat().st_mode & 0o777)

        sandbox_mock.upload = AsyncMock(side_effect=upload)
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
        jpeg = b"\xff\xd8\xff\xe0" + b"\x01" * 8
        query = "What does the picture show? Answer: {your answer}"

        await server.responses(
            request=self._responses_request(),
            body=NeMoGymResponseCreateParamsNonStreaming(
                input=[
                    {"role": "system", "content": "ignored by the adapter"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": query},
                            {
                                "type": "input_image",
                                "image_url": "data:image/png;base64," + base64.b64encode(png).decode(),
                                "detail": "high",
                            },
                            {
                                "type": "input_image",
                                "image_url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode(),
                                "detail": "auto",
                            },
                        ],
                    },
                ],
            ),
        )

        assert uploaded == {
            "/tmp/nemo-gym-attachments/image-1.png": (png, 0o644),
            "/tmp/nemo-gym-attachments/image-2.jpg": (jpeg, 0o644),
        }
        # Uploads precede the run, which is the only exec carrying the launch command.
        assert [mock_call[0] for mock_call in sandbox_mock.mock_calls[:3]] == ["upload", "upload", "exec"]
        tokens = shlex.split(sandbox_mock.exec.await_args_list[0].kwargs["command"])
        run_tokens = tokens[tokens.index("run") :]
        assert run_tokens[run_tokens.index("--thinking") :][:6] == [
            "--thinking",
            "-f",
            "/tmp/nemo-gym-attachments/image-1.png",
            "-f",
            "/tmp/nemo-gym-attachments/image-2.jpg",
            "--",
        ]
        assert run_tokens[run_tokens.index("--") + 1] == query
        # Neither the image bytes nor their base64 reach the command line.
        command = sandbox_mock.exec.await_args_list[0].kwargs["command"]
        assert base64.b64encode(png).decode() not in command and "detail" not in command
        assert server._sandbox_id_to_run_result[""]["opencode_attachment_count"] == 2
        server._create_opencode_config.assert_awaited_once()
        assert server._create_opencode_config.await_args.kwargs == {"image_input": True}

    async def test_image_input_declares_the_model_vision_capable_only_when_asked(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """OpenCode forwards an attached image only if the model declares image input (otherwise it substitutes
        an ERROR text) and, unless its `attachment.image` limits are lifted, downscales and re-encodes any image
        over 2000 px or 5 MiB of base64; a text-only turn keeps the config exactly as before."""
        server_client = MagicMock(spec=ServerClient)
        server_client.global_config_dict = {}
        server = OpenCodeSandboxedAgent(config=self._create_config(), server_client=server_client)
        monkeypatch.setattr(
            "responses_api_agents.opencode_sandboxed_agent.app.sandbox_server_url",
            lambda _name, **kwargs: "http://model-server",
        )
        request = MagicMock()
        request.json = AsyncMock(return_value={"responses_create_params": {"input": "solve"}})

        plain = await server._create_opencode_config(request)
        vision = await server._create_opencode_config(request, image_input=True)

        plain_model = plain["provider"]["nemo_gym"]["models"]["dummy_model"]
        assert "modalities" not in plain_model
        assert "attachment" not in plain
        assert vision["provider"]["nemo_gym"]["models"]["dummy_model"] == plain_model | {
            "modalities": {"input": ["text", "image"], "output": ["text"]}
        }
        assert vision["attachment"] == {"image": app_module.OPENCODE_IMAGE_LIMITS_UNRESTRICTED}
        assert set(vision["attachment"]["image"]) == {"max_width", "max_height", "max_base64_bytes"}

    @mark.parametrize(
        ("image_part", "message"),
        [
            ({"image_url": "https://example.com/figure.png"}, "remote URL"),
            ({"image_url": "data:image/bmp;base64,Qk0AAAAA"}, "media type 'image/bmp'"),
            ({"image_url": "data:image/png,not-base64"}, "not a base64 data URI"),
            ({"image_url": "data:image/png;base64,@@@"}, "invalid base64"),
            ({"file_id": "file-123"}, "no image_url"),
        ],
    )
    async def test_responses_rejects_images_opencode_cannot_attach_before_running(
        self, monkeypatch: MonkeyPatch, image_part: dict, message: str
    ) -> None:
        """The sandbox has no internet and OpenCode's Read tool shows only PNG/JPEG/GIF/WebP, so such a row
        fails explicitly, without an upload or a run."""
        server = OpenCodeSandboxedAgent(config=self._create_config(), server_client=MagicMock(spec=ServerClient))
        sandbox_mock = self._mock_sandbox(monkeypatch, server)

        with raises(ValueError, match=message):
            await server.responses(
                request=self._responses_request(),
                body=NeMoGymResponseCreateParamsNonStreaming(
                    input=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": "Describe the figure."},
                                {"type": "input_image", "detail": "high", **image_part},
                            ],
                        }
                    ],
                ),
            )

        assert not sandbox_mock.upload.await_count and not sandbox_mock.exec.await_count
        assert "" not in server._sandbox_id_to_run_result

    @mark.parametrize("content", ["hello", [{"type": "input_text", "text": "hello"}]])
    async def test_text_only_turns_launch_without_attachment_flags(self, monkeypatch: MonkeyPatch, content) -> None:
        """A string or single input_text turn stays the bare `-- <query>` launch with nothing uploaded for it."""
        server = OpenCodeSandboxedAgent(config=self._create_config(), server_client=MagicMock(spec=ServerClient))
        sandbox_mock = self._mock_sandbox(monkeypatch, server)

        await server.responses(
            request=self._responses_request(),
            body=NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": content}]),
        )

        command = sandbox_mock.exec.await_args_list[0].kwargs["command"]
        # The f-string's line continuations fold the launch line into one; the query follows `--` directly.
        assert "--thinking -- hello " in command and "nemo-gym-attachments" not in command
        assert sandbox_mock.upload.await_count == 0
        assert server._sandbox_id_to_run_result[""]["opencode_attachment_count"] == 0
        assert server._create_opencode_config.await_args.kwargs == {"image_input": False}

    def test_missing_local_ripgrep_is_rejected(self, tmp_path: Path) -> None:
        with raises(ValidationError, match="Path does not point to a file"):
            OpenCodeSandboxedAgentConfig.model_validate(
                self._create_config().model_dump() | {"local_ripgrep_binary_path": str(tmp_path / "missing-rg")}
            )

    @mark.parametrize("error_type", [TimeoutError, sandbox_io_timeout])
    async def test_ripgrep_upload_timeout_retries_at_new_path_before_agent_execution(
        self,
        tmp_path: Path,
        monkeypatch: MonkeyPatch,
        opencode_export_test_data: Dict[str, Any],
        caplog: LogCaptureFixture,
        error_type: type[Exception],
    ) -> None:
        binary = tmp_path / "rg"
        binary.write_bytes(b"#!/bin/sh\necho ripgrep test\n")
        config = OpenCodeSandboxedAgentConfig.model_validate(
            self._create_config().model_dump() | {"local_ripgrep_binary_path": str(binary)}
        )
        config.artifacts_dir = str(tmp_path)
        config.preinstalled_opencode = True
        config.opencode_version = "test"
        client = MagicMock(spec=ServerClient)
        client.global_config_dict = {"observability_enabled": False}
        server = OpenCodeSandboxedAgent(config=config, server_client=client)
        timeout = error_type("Timed out during OpenSandbox write_file after 300s")

        async def download_export(remote, local):
            if remote == "/tmp/opencode_export.json":
                local.write_text(json.dumps(opencode_export_test_data))

        sandbox = MagicMock(
            upload=AsyncMock(side_effect=[timeout, None]),
            exec=AsyncMock(
                side_effect=[
                    SimpleNamespace(
                        stdout="Shell: /bin/bash\nOpenCode run finished", stderr="", return_code=0, error_type=None
                    ),
                    SimpleNamespace(stdout='[{"id": "session-id"}]', stderr="", return_code=0, error_type=None),
                    SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None),
                    SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None),
                ]
            ),
            download=AsyncMock(side_effect=download_export),
        )
        sandbox._handle = SandboxHandle(sandbox_id="upload-retry-sandbox", provider_name="opensandbox", raw=None)
        sandbox.sandbox_id = "upload-retry-sandbox"
        server._sandbox_id_to_sandbox[""] = sandbox
        monkeypatch.setattr(server, "_create_opencode_config", AsyncMock(return_value={}))
        monkeypatch.setattr(app_module, "uniform", lambda *_: 0.0)
        monkeypatch.setattr(app_module, "_read_opencode_child_messages", lambda *_: [])

        with caplog.at_level("INFO", logger=app_module.__name__):
            response = await server.responses(
                request=MagicMock(
                    session={SESSION_ID_KEY: "upload-retry"},
                    cookies={"sandbox_id": ""},
                    path_params={"rollout_id": "direct-call"},
                ),
                body=NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}]),
            )

        assert response.object == "response"
        assert response.output
        assert server._sandbox_id_to_run_result[""]["opencode_failed"] is False
        assert sandbox.upload.await_count == 2
        first_path, second_path = [upload.args[1] for upload in sandbox.upload.await_args_list]
        assert first_path != second_path
        assert first_path.startswith("/tmp/nemo-gym-ripgrep-")
        assert second_path.startswith("/tmp/nemo-gym-ripgrep-")
        command = sandbox.exec.await_args_list[0].kwargs["command"]
        assert second_path in command
        assert first_path not in command
        assert [mock_call[0] for mock_call in sandbox.mock_calls[:3]] == ["upload", "upload", "exec"]
        assert sandbox.exec.await_count == 4
        assert f"attempt=1/2 size_bytes={binary.stat().st_size}" in caplog.text
        assert f"attempt=2/2 size_bytes={binary.stat().st_size}" in caplog.text
        assert "sandbox_id=upload-retry-sandbox" in caplog.text
        assert f"remote_path={first_path}" in caplog.text
        assert f"remote_path={second_path}" in caplog.text
        assert caplog.text.count("duration_s=") == 2

    async def test_ripgrep_upload_limits_concurrent_staging_per_agent_instance(self, tmp_path: Path) -> None:
        binary = tmp_path / "rg"
        binary.write_bytes(b"ripgrep test")
        server = OpenCodeSandboxedAgent(
            config=self._create_config(),
            server_client=MagicMock(spec=ServerClient),
        )
        two_uploads_started = asyncio.Event()
        allow_uploads_to_finish = asyncio.Event()
        active_uploads = 0
        peak_uploads = 0

        async def upload(_source_path: Path, _remote_path: str) -> None:
            nonlocal active_uploads, peak_uploads
            active_uploads += 1
            peak_uploads = max(peak_uploads, active_uploads)
            if active_uploads == 2:
                two_uploads_started.set()
            try:
                await allow_uploads_to_finish.wait()
            finally:
                active_uploads -= 1

        sandbox = MagicMock(upload=AsyncMock(side_effect=upload))
        sandbox._handle = SandboxHandle(sandbox_id="concurrency-test-sandbox", provider_name="opensandbox", raw=None)
        sandbox.sandbox_id = "concurrency-test-sandbox"
        tasks = [asyncio.create_task(server._stage_ripgrep(sandbox, binary)) for _ in range(3)]
        try:
            await asyncio.wait_for(two_uploads_started.wait(), timeout=1)
            await asyncio.sleep(0)
            assert active_uploads == 2
            assert sandbox.upload.await_count == 2
        finally:
            allow_uploads_to_finish.set()

        remote_paths = await asyncio.gather(*tasks)
        assert peak_uploads == 2
        assert sandbox.upload.await_count == 3
        assert len(set(remote_paths)) == 3

    @mark.asyncio
    async def test_seeded_sandbox_rejects_row_provider_options_and_cleans_up(
        self, tmp_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        seed = SimpleNamespace(ok=True, cookies={}, json=AsyncMock(return_value={"sandbox_handle": "seed"}))
        client = MagicMock(spec=ServerClient)
        client.post = AsyncMock(return_value=seed)
        server = OpenCodeSandboxedAgent(config=self._create_config(), server_client=client)
        sandbox = MagicMock(stop=AsyncMock())
        monkeypatch.setattr(server, "_start_sandbox", AsyncMock(return_value=sandbox))
        request = Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "seeded-opts"}})
        body = OpenCodeSandboxedAgentRunRequest(
            responses_create_params={"input": [{"role": "user", "content": "Solve"}]},
            sandbox_provider_options={"image": "x"},
        )

        with raises(ValueError, match="seed-supplied"):
            await server.run(request, body)

        sandbox.stop.assert_awaited_once()

    @mark.parametrize(
        "error_type,expected_attempts",
        [(TimeoutError, 2), (sandbox_io_timeout, 2), (PermissionError, 1), (FileNotFoundError, 1)],
    )
    async def test_ripgrep_upload_failure_propagates_without_export_and_cleans_up(
        self, tmp_path: Path, monkeypatch: MonkeyPatch, error_type: type[Exception], expected_attempts: int
    ) -> None:
        binary = tmp_path / "rg"
        binary.write_bytes(b"readable upload")
        config = OpenCodeSandboxedAgentConfig.model_validate(
            self._create_config().model_dump() | {"local_ripgrep_binary_path": str(binary)}
        )
        seed = SimpleNamespace(ok=True, cookies={}, json=AsyncMock(return_value={"sandbox_handle": "seed"}))
        client = MagicMock(spec=ServerClient)
        client.post = AsyncMock(return_value=seed)
        server = OpenCodeSandboxedAgent(config=config, server_client=client)
        upload_error = error_type("ripgrep upload failed")
        sandbox = MagicMock(
            upload=AsyncMock(side_effect=upload_error),
            exec=AsyncMock(return_value=SimpleNamespace(stdout="[]", stderr="", return_code=0, error_type=None)),
            download=AsyncMock(),
            stop=AsyncMock(),
        )
        monkeypatch.setattr(server, "_start_sandbox", AsyncMock(return_value=sandbox))
        monkeypatch.setattr(server, "_create_opencode_config", AsyncMock(return_value={}))
        monkeypatch.setattr(app_module, "uniform", lambda *_: 0.0)
        request = Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "upload-failure"}})
        body = OpenCodeSandboxedAgentRunRequest(
            responses_create_params={"input": [{"role": "user", "content": "Solve"}]}
        )

        expected_error_type = NgFailureEvent if error_type is TimeoutError else type(upload_error)
        with raises(expected_error_type) as caught:
            await server.run(request, body)

        if error_type is TimeoutError:
            assert caught.value.__cause__ is upload_error
            assert caught.value.boundary == "harness"
            assert caught.value.failure_kind == "agent_route_failed"
            assert caught.value.operation == "opencode.setup"
            assert caught.value.stage == "seed"
            assert "exhausted its timeout retries" in caught.value.failure_reason
        else:
            assert caught.value is upload_error
        assert sandbox.upload.await_count == expected_attempts
        assert len({upload.args[1] for upload in sandbox.upload.await_args_list}) == expected_attempts
        sandbox.exec.assert_not_awaited()
        sandbox.download.assert_not_awaited()
        sandbox.stop.assert_awaited_once()
        assert client.post.await_count == 1  # Seed only; no verification of an unstarted agent.
        assert server._sandbox_id_to_sandbox == server._sandbox_id_to_run_result == {}
        assert not hasattr(request.state, "_ng_observation_invocation_id")
        assert not hasattr(request.state, "_ng_opencode_mcp")

    @mark.parametrize("return_code,error_type", [(125, "TimeoutError"), (124, "timeout"), (124, None)])
    def test_agent_sandbox_observation_classifies_timeout_errors(self, return_code, error_type) -> None:
        server = OpenCodeSandboxedAgent(
            config=self._create_config(),
            server_client=MagicMock(spec=ServerClient),
        )
        sandbox = MagicMock()
        sandbox._handle = SandboxHandle(sandbox_id="connected-sandbox", provider_name="opensandbox", raw=None)

        observation = server._agent_sandbox_observation(
            sandbox=sandbox,
            return_code=return_code,
            error_type=error_type,
            finished=False,
        )

        assert observation.outcome == "timeout"
        assert observation.exit_code == (None if error_type else return_code)
        assert observation.sandbox_id == "connected-sandbox"
        assert observation.provider == "opensandbox"

        observation = server._agent_sandbox_observation(
            sandbox=sandbox,
            return_code=137,
            error_type="OutOfMemoryError",
            finished=False,
        )
        assert observation.outcome == "sandbox_error"
        assert observation.exit_code is None

    @mark.parametrize(
        ("observability_enabled", "token_capture_enabled", "expected_base_url"),
        [
            (False, False, "http://model-server/v1"),
            (True, False, "http://model-server/ng-rollout/7-2/v1"),
            (False, True, "http://model-server/ng-rollout/7-2/training-token-capture/v1"),
            (True, True, "http://model-server/ng-rollout/7-2/training-token-capture/v1"),
        ],
        ids=("disabled", "observability-only", "token-capture-only", "both"),
    )
    async def test_create_opencode_config_routes_each_capture_state(
        self,
        monkeypatch: MonkeyPatch,
        observability_enabled: bool,
        token_capture_enabled: bool,
        expected_base_url: str,
    ) -> None:
        server_client = MagicMock(spec=ServerClient)
        server_client.global_config_dict = {
            "observability_enabled": observability_enabled,
            "token_id_capture": {"enabled": token_capture_enabled, "all_agents": False},
        }
        server = OpenCodeSandboxedAgent(config=self._create_config(), server_client=server_client)
        monkeypatch.setattr(
            "responses_api_agents.opencode_sandboxed_agent.app.sandbox_server_url",
            lambda _name, **kwargs: "http://model-server",
        )
        request = MagicMock()
        request.json = AsyncMock(
            return_value={
                "responses_create_params": {"input": "solve"},
                "_ng_task_index": 7,
                "_ng_rollout_index": 2,
            }
        )

        config = await server._create_opencode_config(request)

        assert config["provider"]["nemo_gym"]["options"]["baseURL"] == expected_base_url
        stable_date = "file:///tmp/nemo-gym-stable-date.js"
        assert (stable_date in config.get("plugin", [])) == token_capture_enabled

    async def test_create_opencode_config_merges_recursively(self, monkeypatch: MonkeyPatch) -> None:
        """A nested override must not blow away its siblings in the generated config.

        The old top-level dict spread meant `opencode_config.provider` dropped baseURL/apiKey and
        `opencode_config.agent` dropped the generated title-disable, which is exactly what made
        model.limit.input (the compaction trigger) unreachable from a benchmark yaml.
        """
        config_obj = self._create_config()
        config_obj.opencode_max_context_window = 262144
        config_obj.opencode_config = {
            "agent": {"build": {"prompt": "You are a General Agent."}},
            "provider": {"nemo_gym": {"models": {"dummy_model": {"limit": {"input": 65000}}}}},
            "compaction": {"prune": False},
        }
        server = OpenCodeSandboxedAgent(config=config_obj, server_client=MagicMock(spec=ServerClient))
        # Patch BOTH resolvers. get_server_url alone is not enough: the base URL goes through
        # sandbox_server_url, which calls nemo_gym's own get_server_url via its module, so
        # patching only this module's copy leaves the real lookup running against a config that
        # has no registered servers -- ConfigKeyError on an empty key, from inside app code that
        # is upstream and correct.
        monkeypatch.setattr(
            "responses_api_agents.opencode_sandboxed_agent.app.get_server_url",
            lambda _name: "http://model-server",
        )
        monkeypatch.setattr(
            "responses_api_agents.opencode_sandboxed_agent.app.sandbox_server_url",
            lambda _name, **_kwargs: "http://model-server",
        )
        request = MagicMock()
        request.json = AsyncMock(return_value={"responses_create_params": {"input": "solve"}})

        config = await server._create_opencode_config(request)

        nemo_gym = config["provider"]["nemo_gym"]
        assert nemo_gym["options"]["baseURL"] == "http://model-server/v1"
        assert nemo_gym["options"]["apiKey"] == "dummy_key"  # pragma: allowlist secret
        # The one overridden leaf changes; its siblings keep the generated window.
        assert nemo_gym["models"]["dummy_model"]["limit"] == {"context": 262144, "input": 65000, "output": 262144}
        # `agent` is NOT part of the generated config, so there are no siblings to preserve and
        # the override lands whole. This used to assert a generated {"title": {"disable": true}},
        # which no version of _create_opencode_config has ever emitted -- the run title is a CLI
        # flag (`opencode run --title`), not config. The assertion could not fail for the right
        # reason, only pass for a wrong one.
        assert config["agent"]["build"]["prompt"] == "You are a General Agent."
        # A nested override of a key with no generated counterpart still merges rather than being
        # skipped, and `false` survives: only None and "" mean "not set", because false and 0 are
        # meaningful opencode values.
        assert config["compaction"] == {"prune": False}
        assert config["compaction"] == {"prune": False}

    def test_resolve_opencode_env_picks_a_stable_key_per_question(self) -> None:
        config = self._create_config()
        config.opencode_env = {"OPENCODE_ENABLE_EXA": "true", "EXA_API_KEYS": "k0:k1, k2\nk3"}
        server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))

        first = server._resolve_opencode_env("who invented the thing?")
        # The pool itself never reaches the sandbox, only the single resolved key.
        assert "EXA_API_KEYS" not in first
        assert first["OPENCODE_ENABLE_EXA"] == "true"
        assert first["EXA_API_KEY"] in {"k0", "k1", "k2", "k3"}
        # Same question -> same key, so retries do not hop keys.
        assert server._resolve_opencode_env("who invented the thing?") == first
        # Different questions spread over the pool rather than all landing on one key.
        assert len({server._resolve_opencode_env(f"question {i}")["EXA_API_KEY"] for i in range(50)}) == 4

    def test_resolve_opencode_env_exports_provider_id(self) -> None:
        config = self._create_config()
        config.opencode_provider_id = "custom"
        config.opencode_env = {"NEMO_GYM_OPENCODE_PROVIDER_ID": "user"}
        server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
        assert server._resolve_opencode_env("q")["NEMO_GYM_OPENCODE_PROVIDER_ID"] == "custom"

    def test_resolve_opencode_env_edge_cases(self) -> None:
        config = self._create_config()
        server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))

        # No pool configured -> nothing invented.
        config.opencode_env = {"OPENCODE_ENABLE_EXA": "true"}
        assert server._resolve_opencode_env("q") == {
            "OPENCODE_ENABLE_EXA": "true",
            "NEMO_GYM_OPENCODE_PROVIDER_ID": "nemo_gym",
        }
        # An explicit single key wins over the pool.
        config.opencode_env = {"EXA_API_KEY": "pinned", "EXA_API_KEYS": "k0:k1"}
        assert server._resolve_opencode_env("q") == {
            "EXA_API_KEY": "pinned",
            "NEMO_GYM_OPENCODE_PROVIDER_ID": "nemo_gym",
        }
        # An empty pool is not a key.
        config.opencode_env = {"EXA_API_KEYS": "  "}
        assert server._resolve_opencode_env("q") == {"NEMO_GYM_OPENCODE_PROVIDER_ID": "nemo_gym"}

    @mark.parametrize("via_stdin", [False, True], ids=("argv", "stdin"))
    async def test_responses_builds_opencode_command(
        self, opencode_export_test_data: Dict[str, Any], monkeypatch: MonkeyPatch, via_stdin: bool, tmp_path: Path
    ) -> None:
        """The `opencode run` command carries opencode_env, and stdin mode delivers the query verbatim.

        The question below is shaped like a real BrowseComp row: it starts with a quoted proper
        noun, which argv mode mangles because run.ts re-wraps any space-bearing argv in double
        quotes and backslash-escapes the inner ones.
        """
        question = 'Which "Company A" was founded after 2002? Say "unknown" if unsure.'
        config = self._create_config()
        config.artifacts_dir = str(tmp_path)
        config.opencode_env = {"OPENCODE_ENABLE_EXA": "true", "EXA_API_KEYS": "k0:k1"}
        config.opencode_query_via_stdin = via_stdin
        server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))

        sandbox_mock = MagicMock(sandbox_id="test-sandbox")

        # Dispatch on the command rather than a fixed side_effect list. The export path issues
        # several execs (install, session list, export, pwd) and a positional list silently
        # mis-feeds them the moment that sequence changes -- which is how `session list` came to
        # be handed "" and died in json.loads, surfacing as an unrelated assertion about
        # await_args further down.
        async def _exec(command: str = "", **_kwargs: Any) -> SimpleNamespace:
            if "opencode run" in command:
                return SimpleNamespace(
                    stdout="Shell: /bin/bash\nOpenCode run finished", stderr="", return_code=0, error_type=None
                )
            if "session list" in command:
                return SimpleNamespace(
                    stdout=json.dumps([{"id": "ses_123"}]), stderr="", return_code=0, error_type=None
                )
            if "pwd" in command:
                return SimpleNamespace(stdout="my dir", stderr="", return_code=0, error_type=None)
            return SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None)

        sandbox_mock.exec = AsyncMock(side_effect=_exec)

        async def _download(remote: str, local: Path, **_kwargs: Any) -> None:
            if remote == "/tmp/opencode_export.json":
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_text(json.dumps(opencode_export_test_data))

        sandbox_mock.download = AsyncMock(side_effect=_download)
        # Maps sandbox_id -> sandbox. responses() runs opencode through `sandbox.exec`, so every
        # command -- install, the run itself, `session list`, `export` -- lands on the same mock
        # and is told apart by its text. An earlier version of this test stored a
        # (sandbox, pty) tuple and asserted against a `pty.exec`, which no longer exists on this
        # path; both made the run look like it never happened.
        monkeypatch.setattr(server, "_sandbox_id_to_sandbox", {"": sandbox_mock})
        monkeypatch.setattr(server, "_create_opencode_config", AsyncMock(return_value=dict()))
        # responses() also resolves the model/tool server URLs for the MCP wiring, independently
        # of _create_opencode_config above. Without this the real lookup raises, responses()
        # converts it into a failed response, pty.exec is never awaited, and the assertion below
        # fails on await_args being None -- which reads like a command-building bug and is not.
        monkeypatch.setattr(
            "responses_api_agents.opencode_sandboxed_agent.app.sandbox_server_url",
            lambda _name, **_kwargs: "http://model-server",
        )
        # The export path also snapshots opencode's SQLite database to pick up subagent messages.
        # That is a real file open, which Path.exists/read_text below cannot stand in for, and
        # this test is about the COMMAND rather than observations -- those are covered by
        # test_run_builds_observations_from_live_wal_snapshot, which builds an actual database.
        monkeypatch.setattr(
            "responses_api_agents.opencode_sandboxed_agent.app._read_opencode_child_messages",
            lambda _db_path, _root_session_id: [],
        )
        monkeypatch.setattr("responses_api_agents.opencode_sandboxed_agent.app.Path.exists", lambda self: True)
        monkeypatch.setattr(
            "responses_api_agents.opencode_sandboxed_agent.app.Path.read_text",
            lambda self: json.dumps(opencode_export_test_data),
        )

        await server.responses(
            request=MagicMock(session={SESSION_ID_KEY: "s"}, cookies={"sandbox_id": ""}, path_params={}),
            body=NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": question}]),
        )

        # Pick the `opencode run` exec out of the several the export path issues, rather than
        # assuming a position. `next` raises StopIteration if the run never happened, which is a
        # clearer failure than indexing into None.
        run_commands = [
            call.kwargs["command"]
            for call in sandbox_mock.exec.await_args_list
            if "opencode run" in (call.kwargs.get("command") or "")
        ]
        assert len(run_commands) == 1, f"expected exactly one `opencode run` exec, got {len(run_commands)}"
        command = run_commands[0]
        # The pool is resolved away; exactly one key is exported.
        assert "OPENCODE_ENABLE_EXA=true" in command
        assert "EXA_API_KEYS" not in command
        assert re.search(r"EXA_API_KEY=k[01]\b", command)

        # Recover the argv the sandbox shell would build. shlex is the right lexer here (a
        # BrowseComp question contains both spaces and newlines, so neither splitlines nor a naive
        # split survives it); `&&` separates the chained commands.
        def chain(tokens: list[str]) -> list[list[str]]:
            out: list[list[str]] = [[]]
            for token in tokens:
                if token == "&&":
                    out.append([])
                else:
                    out[-1].append(token)
            return out

        commands = chain(shlex.split(command))

        def run_argv(chained: list[list[str]]) -> list[str]:
            # The run is prefixed by VAR=value assignments in the same chain entry, so slice from
            # the binary rather than expecting it first.
            for entry in chained:
                for i in range(len(entry) - 1):
                    if entry[i] == "opencode" and entry[i + 1] == "run":
                        return entry[i:]
            raise AssertionError(f"no `opencode run` in command: {command}")

        argv = run_argv(commands)

        if via_stdin:
            # No positional message at all, so run.ts's `message` is "" and resolveRunInput returns
            # the piped text untouched. A bare "--" would put us back on the quote-rewrapping path.
            assert "--" not in argv, argv
            # The question is piped in, not staged in a file and redirected.
            assert "<" not in argv, argv

            # `printf '%s' <question> | <VAR=value...> opencode run ...`: one && entry, because `|`
            # binds tighter than `&&`. The chain therefore waits on the pipeline -- whose status is
            # opencode's -- so the trailing `&& echo "OpenCode run finished"` still gates on the run.
            pipeline = next(c for c in commands if c and c[0] == "printf")
            assert pipeline[pipeline.index("%s") + 1] == question, pipeline
            assert pipeline[pipeline.index("%s") + 2] == "|", pipeline
            assert pipeline.index("|") < pipeline.index("opencode"), pipeline
        else:
            assert "<" not in argv, argv
            assert argv[-2] == "--", argv
            assert argv[-1] == question, argv

    @mark.parametrize(
        "operation,boundary,kind",
        [
            ("export", "sandbox", PROVIDER_IO_TIMEOUT),
            ("download", "sandbox", PROVIDER_IO_TIMEOUT),
            ("snapshot", "sandbox", PROVIDER_OOM_KILLED),
            ("snapshot_download", "sandbox", PROVIDER_OOM_KILLED),
            ("snapshot", "sandbox", "provider_request_failed"),
            ("snapshot_download", "sandbox", PROVIDER_UNAVAILABLE),
            ("snapshot", "harness", PROVIDER_IO_TIMEOUT),
        ],
    )
    @mark.parametrize("collect_observations", [False, True])
    async def test_capture_does_not_hide_primary_or_non_io_snapshot_failures(
        self, tmp_path, opencode_export_test_data, operation, boundary, kind, collect_observations
    ):
        config = self._create_config()
        config.artifacts_dir = str(tmp_path)
        config.report_agent_sandbox_oom = True
        client = MagicMock(spec=ServerClient)
        client.global_config_dict = {"observability_enabled": collect_observations}
        client.post = AsyncMock(
            return_value=SimpleNamespace(ok=True, cookies={}, json=AsyncMock(return_value={"sandbox_handle": "seed"}))
        )
        server = OpenCodeSandboxedAgent(config=config, server_client=client)
        server._create_opencode_config = AsyncMock(return_value={})
        failure = NgFailureEvent(
            boundary=boundary, failure_kind=kind, failure_reason="capture failed", operation=operation, stage="agent"
        )

        async def execute(command, **kwargs):
            if (operation == "export" and "opencode export" in command) or (
                operation == "snapshot" and "opencode db" in command
            ):
                raise failure
            stdout = '[{"id":"root"}]' if "session list" in command else "Shell: bash\nOpenCode run finished"
            return SimpleNamespace(stdout=stdout, stderr="", return_code=0, error_type=None)

        async def download(remote, local):
            if remote == "/tmp/opencode_export.json":
                if operation == "download":
                    raise failure
                local.write_text(json.dumps(opencode_export_test_data))
            else:
                assert operation == "snapshot_download"
                raise failure

        sandbox = MagicMock(
            upload=AsyncMock(),
            exec=AsyncMock(side_effect=execute),
            download=AsyncMock(side_effect=download),
            stop=AsyncMock(),
        )
        sandbox._handle = SandboxHandle(sandbox_id="capture-sandbox", provider_name="opensandbox", raw=None)
        server._start_sandbox = AsyncMock(return_value=sandbox)
        request = Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "capture-failure"}})
        body = OpenCodeSandboxedAgentRunRequest(
            responses_create_params={"input": [{"role": "user", "content": "Solve"}]}
        )
        with raises(NgFailureEvent) as caught:
            await server.run(request, body)
        assert caught.value is failure
        assert [entry.kwargs["url_path"] for entry in client.post.await_args_list] == ["/seed_session"]
        sandbox.stop.assert_awaited_once()
        assert server._sandbox_id_to_run_result == server._sandbox_id_to_sandbox == {}

    @mark.parametrize(
        "database_name,snapshot_failure",
        [
            ("opencode.db", None),
            ("opencode-gym-correlation.db", None),
            ("custom database.sqlite", None),
            ("opencode.db", "exit"),
            ("opencode.db", "execution"),
            ("opencode.db", "execute_io_timeout"),
            ("opencode.db", "download_io_timeout"),
        ],
    )
    @mark.parametrize("collect_observations", [True, False])
    @mark.parametrize("multiple_verifier_observations", [True, False])
    async def test_run_builds_observations_from_live_wal_snapshot(
        self,
        tmp_path: Path,
        opencode_export_test_data: Dict[str, Any],
        monkeypatch: MonkeyPatch,
        database_name: str,
        snapshot_failure: str | None,
        collect_observations: bool,
        multiple_verifier_observations: bool,
    ) -> None:
        class Response:
            ok = True

            def __init__(self, payload: dict[str, Any], cookies: dict[str, str] | None = None):
                self.payload = payload
                self.cookies = cookies or {}

            async def json(self) -> dict[str, Any]:
                return self.payload

            async def read(self) -> bytes:
                return json.dumps(self.payload).encode()

        class RunRequest:
            def __init__(self) -> None:
                self._cookies: dict[str, str] = {}
                self.session = {SESSION_ID_KEY: "session-1"}
                self.state = SimpleNamespace()

            @property
            def cookies(self) -> dict[str, str]:
                return self._cookies

        db_path = tmp_path / database_name
        connection = sqlite3.connect(db_path)
        connection.execute("pragma journal_mode=wal")
        connection.execute("create table session (id text, parent_id text, time_created integer)")
        connection.execute("create table message (id text, session_id text, data text, time_created integer)")
        connection.execute(
            "create table part (id text, message_id text, session_id text, data text, time_created integer)"
        )
        connection.commit()
        connection.execute("pragma wal_checkpoint(truncate)")
        connection.execute("insert into session values ('root', null, 0)")
        connection.execute(
            "insert into message values (?, ?, ?, ?)",
            ("m1", "root", json.dumps({"role": "assistant", "time": {"created": 1, "completed": 3}}), 1),
        )
        connection.execute(
            "insert into part values (?, ?, ?, ?, ?)",
            (
                "p1",
                "m1",
                "root",
                json.dumps(
                    {
                        "type": "tool",
                        "tool": "bash",
                        "callID": "call-1",
                        "state": {
                            "status": "completed",
                            "input": {"command": "true"},
                            "output": "",
                            "time": {"start": 1_000, "end": 2_000},
                        },
                    }
                ),
                1,
            ),
        )
        for part_id, kind in [("start", "step-start"), ("finish", "step-finish")]:
            connection.execute(
                "insert into part values (?, 'm1', 'root', ?, 2)", (part_id, json.dumps({"type": kind}))
            )
        for session_id, parent_id, tokens in [
            ("child", "root", 10),
            ("grandchild", "child", 20),
            ("other", None, 999),
        ]:
            connection.execute("insert into session values (?, ?, 1)", (session_id, parent_id))
            connection.execute(
                "insert into message values (?, ?, ?, 2)",
                (
                    session_id + "-message",
                    session_id,
                    json.dumps(
                        {
                            "role": "assistant",
                            "tokens": {
                                "input": tokens,
                                "output": tokens,
                                "reasoning": tokens,
                                "cache": {"read": 0, "write": 0},
                            },
                        }
                    ),
                ),
            )
        connection.commit()
        assert db_path.with_name(f"{db_path.name}-wal").stat().st_size > 0
        main_only_path = tmp_path / "main-only.db"
        main_only_path.write_bytes(db_path.read_bytes())
        with sqlite3.connect(main_only_path) as main_only:
            assert main_only.execute("select count(*) from session").fetchone() == (0,)

        server_client = MagicMock(spec=ServerClient)
        server_client.global_config_dict = {
            "observability_enabled": collect_observations,
            "token_id_capture": {"enabled": False, "all_agents": False},
        }
        server = OpenCodeSandboxedAgent(config=self._create_config(), server_client=server_client)
        server._create_opencode_config = AsyncMock(return_value={})

        sandbox = MagicMock()
        sandbox.upload = AsyncMock()
        sandbox._handle = SandboxHandle(sandbox_id="connected-sandbox", provider_name="opensandbox", raw=None)
        snapshot_timeout = sandbox_io_timeout("optional snapshot request timed out")
        sandbox.exec = AsyncMock(
            side_effect=[
                SimpleNamespace(
                    stdout="Shell: /bin/bash\nOpenCode run finished", stderr="", return_code=0, error_type=None
                ),
                SimpleNamespace(stdout='[{"id": "root"}]', stderr="", return_code=0, error_type=None),
                SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None),
                snapshot_timeout
                if snapshot_failure == "execute_io_timeout"
                else SimpleNamespace(
                    stdout="",
                    stderr="snapshot failed" if snapshot_failure else "",
                    return_code=1 if snapshot_failure == "exit" else 0,
                    error_type="execution_failed" if snapshot_failure == "execution" else None,
                ),
            ]
        )
        snapshot_path = tmp_path / "snapshot.db"

        async def download(remote_path: str, local_path: Path) -> None:
            if remote_path == "/tmp/opencode_export.json":
                local_path.write_text(json.dumps(opencode_export_test_data))
            else:
                assert remote_path.endswith("/opencode/nemo-gym-observations.db") or remote_path.startswith(
                    "/tmp/nemo-gym-observations-"
                )
                if snapshot_failure == "download_io_timeout":
                    local_path.write_bytes(b"partial snapshot")
                    raise snapshot_timeout
                command = shlex.split(sandbox.exec.await_args_list[-1].kwargs["command"])
                assert command[:5] == ["export", "PATH=$HOME/.opencode/bin:$PATH", "&&", "opencode", "db"]
                # Exercise the real SQLite query against committed rows still in the WAL.
                # Only map the sandbox destination into this test's temporary directory.
                query = command[5]
                assert query == "VACUUM INTO '" + remote_path.replace("'", "''") + "'"
                with sqlite3.connect(db_path) as snapshot_source:
                    snapshot_source.execute(query.replace(remote_path, str(snapshot_path)))
                local_path.write_bytes(snapshot_path.read_bytes())

        sandbox.download = AsyncMock(side_effect=download)
        sandbox.stop = AsyncMock(side_effect=RuntimeError("resource server already stopped the sandbox"))
        server._start_sandbox = AsyncMock(return_value=sandbox)
        monkeypatch.setattr(
            "responses_api_agents.opencode_sandboxed_agent.app.__file__",
            str(tmp_path / "app.py"),
        )

        verifier_sandbox = SandboxObservation(
            role="verifier",
            provider="opensandbox",
            sandbox_id="verify-sandbox",
            outcome="completed",
            wall_time_s=2.0,
        )

        async def post(server_name, url_path, json=None, cookies=None):
            if url_path == "/seed_session":
                return Response({"sandbox_handle": "seed-sandbox"})
            assert url_path == "/verify"
            export_path = tmp_path / "results/session-1/export.json"
            assert export_path.is_file()
            assert json["response"]["output"]
            return Response(
                json
                | {
                    "reward": 1.0,
                    "verifier_sandbox_observation": verifier_sandbox.model_dump(mode="json"),
                }
                | (
                    {
                        "verifier_sandbox_observations": [
                            verifier_sandbox.model_copy(
                                update={
                                    "sandbox_id": "earlier-verifier",
                                    "outcome": "sandbox_error",
                                    "teardown_confirmed": False,
                                    "cleanup_errors": ["close:TimeoutError"],
                                }
                            ).model_dump(mode="json"),
                            verifier_sandbox.model_dump(mode="json"),
                        ]
                    }
                    if multiple_verifier_observations
                    else {}
                )
            )

        server_client.post = AsyncMock(side_effect=post)
        request = RunRequest()
        body = OpenCodeSandboxedAgentRunRequest.model_validate(
            {
                "responses_create_params": {"input": [{"role": "user", "content": "solve"}]},
                "_ng_task_index": 7,
                "_ng_rollout_index": 2,
            }
        )

        try:
            with RequestFailureLog.capture() as failure_log:
                result = await server.run(request, body)
        finally:
            connection.close()

        assert result.reward == 1.0
        assert [item.model_dump(exclude={"id"}) for item in result.response.output] == [
            item.model_dump(exclude={"id"})
            for item in server._opencode_export_to_output_items(opencode_export_test_data)[1:]
        ]
        assert not (tmp_path / "results" / "session-1" / "opencode.db").exists()
        if snapshot_failure in {"execute_io_timeout", "download_io_timeout"}:
            report = failure_log.report
            assert report.failure_id is None
            assert report.events[snapshot_timeout.event_id].failure_kind == PROVIDER_IO_TIMEOUT
            verify_call = server_client.post.await_args_list[-1].kwargs["json"]
            assert snapshot_timeout.event_id in verify_call["failure_report"]["events"]
        parent_usage = NeMoGymResponseUsage.sum_from_list(server._opencode_export_to_usages(opencode_export_test_data))
        usage = result.response.usage
        assert usage.input_tokens == parent_usage.input_tokens + (0 if snapshot_failure else 30)
        assert usage.output_tokens == parent_usage.output_tokens + (0 if snapshot_failure else 60)
        assert usage.output_tokens_details.reasoning_tokens == parent_usage.output_tokens_details.reasoning_tokens + (
            0 if snapshot_failure else 30
        )
        if not collect_observations:
            assert result.ng_agent_observations is None
            assert getattr(result, "ng_trajectory", None) is None
            assert not (tmp_path / "results" / "session-1" / "opencode.db").exists()
            return
        assert result.ng_agent_observations is not None
        snapshot = sandbox.exec.await_args_list[3].kwargs
        assert "opencode db" in snapshot["command"]
        assert snapshot["env"] == sandbox.exec.await_args_list[1].kwargs["env"]
        assert snapshot["timeout_s"] == server.config.sandbox_timeout
        if snapshot_failure:
            # Snapshot failures must preserve the export but leave ownership unobserved.
            assert not TrajectoryRecord.model_validate(result.ng_trajectory).turns
            assert "observation_capture_failed" in {gap.code for gap in result.ng_agent_observations.gaps}
            assert result.opencode_export_found
            assert sandbox.exec.await_count == 4
            assert sandbox.download.await_count == (2 if snapshot_failure == "download_io_timeout" else 1)
            return
        [turn] = TrajectoryRecord.model_validate(result.ng_trajectory).turns
        assert (turn.task_id, turn.rollout_id, turn.invocation_id) == ("7", "7-2", "root")
        assert turn.answer[0]["call_id"] == "call-1"
        assert not turn.model_calls
        [invocation] = [
            record
            for record in result.ng_agent_observations.records
            if isinstance(record, AgentInvocation) and record.invocation_id == "root"
        ]
        assert invocation.invocation_id == "root"
        assert invocation.status == "completed"
        [tool] = [record for record in result.ng_agent_observations.records if isinstance(record, ToolCallObservation)]
        assert tool.tool_call_id == "call-1"
        assert tool.sandbox_id == "connected-sandbox"
        assert tool.duration_ms == 1_000
        sandbox_records = [
            record for record in result.ng_agent_observations.records if isinstance(record, SandboxObservation)
        ]
        assert [(record.role, record.sandbox_id) for record in sandbox_records] == [
            ("agent", "connected-sandbox"),
            *([("verifier", "earlier-verifier")] if multiple_verifier_observations else []),
            ("verifier", "verify-sandbox"),
        ]
        if multiple_verifier_observations:
            assert sandbox_records[1].cleanup_errors == ["close:TimeoutError"]
        assert sandbox_records[0].provider == "opensandbox"
        assert sandbox_records[0].outcome == "completed"
        assert sandbox_records[0].wall_time_s is None
        gap_codes = {gap.code for gap in result.ng_agent_observations.gaps}
        assert "model_call_ownership_unavailable" not in gap_codes
        assert "sandbox_lifecycle_timing_unavailable" in gap_codes
        assert "sandbox_cleanup_failed" not in gap_codes
        session_list_env = sandbox.exec.await_args_list[1].kwargs["env"]
        export_env = sandbox.exec.await_args_list[2].kwargs["env"]
        remote_data_home = session_list_env["XDG_DATA_HOME"]
        assert remote_data_home.startswith("/tmp/nemo-gym-opencode-")
        assert f"XDG_DATA_HOME={remote_data_home}" in sandbox.exec.await_args_list[0].kwargs["command"]
        assert export_env["XDG_DATA_HOME"] == remote_data_home
        assert "opencode export root > /tmp/opencode_export.json" in sandbox.exec.await_args_list[2].kwargs["command"]
        assert not hasattr(request.state, "_ng_observation_invocation_id")
        assert server._sandbox_id_to_run_result == {}
        assert not (tmp_path / "results" / "session-1" / "opencode.db").exists()

    async def test_a_cancelled_run_stops_its_sandbox(self, monkeypatch: MonkeyPatch) -> None:
        """A caller that disconnects mid-rollout must not leave OpenCode running in its pod.

        The server cancels the handler on disconnect, but OpenCode keeps working, and keeps
        calling the model, until its sandbox is stopped. The cancellation is the anyio
        kind, re-delivered at every await, so this also fails if the stop is not shielded.
        """

        class Response:
            ok = True
            cookies: dict[str, str] = {}

            async def json(self) -> dict[str, Any]:
                return {"sandbox_handle": "seed-sandbox"}

        request = SimpleNamespace(cookies={}, session={SESSION_ID_KEY: "session-1"}, state=SimpleNamespace())
        server_client = MagicMock(spec=ServerClient)
        server_client.post = AsyncMock(return_value=Response())
        server = OpenCodeSandboxedAgent(config=self._create_config(), server_client=server_client)

        sandbox = fake_sandbox()

        async def slow_close() -> None:
            # A close that has to await, so a stop the cancelled handler reaches would never finish.
            await anyio.sleep(0)

        sandbox.provider.on_close.side_effect = slow_close
        server._start_sandbox = AsyncMock(return_value=sandbox)
        rollout_started = anyio.Event()

        async def responses(self, request, params):
            self._sandbox_id_to_run_result["session-1"] = {"_ng_trajectory": "partial"}
            rollout_started.set()
            await anyio.sleep_forever()

        monkeypatch.setattr(OpenCodeSandboxedAgent, "responses", responses)
        body = OpenCodeSandboxedAgentRunRequest.model_validate(
            {"responses_create_params": {"input": [{"role": "user", "content": "solve"}]}}
        )

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(server.run, request, body)
            await rollout_started.wait()
            task_group.cancel_scope.cancel()

        assert sandbox.provider.closed == ["fake-1"], "the pod was left running"
        assert server._sandbox_id_to_sandbox == {}
        assert server._sandbox_id_to_run_result == {}

    async def test_data_home_in_tmp_sets_xdg_for_run_and_session_commands(self, monkeypatch: MonkeyPatch) -> None:
        config = self._create_config().model_copy(update={"opencode_data_home_in_tmp": True})
        server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
        sandbox_mock = self._mock_sandbox(monkeypatch, server)
        monkeypatch.setattr(
            "responses_api_agents.opencode_sandboxed_agent.app.uuid4", MagicMock(return_value=MagicMock(hex="abc"))
        )

        await server.responses(
            request=self._responses_request(),
            body=NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "hello"}]),
        )

        run_call, session_list_call, export_call = sandbox_mock.exec.await_args_list[:3]
        # data, state, cache and config all move off $HOME (pyautogui's image failed on ~/.local/state otherwise)
        expected = {
            "XDG_DATA_HOME": "/tmp/nemo-gym-opencode-abc",
            "XDG_STATE_HOME": "/tmp/nemo-gym-opencode-abc-state",
            "XDG_CACHE_HOME": "/tmp/nemo-gym-opencode-abc-cache",
            "XDG_CONFIG_HOME": "/tmp/nemo-gym-opencode-abc-config",
        }
        for key, value in expected.items():
            assert f"{key}={value}" in run_call.kwargs["command"]
        # the session list/export must read the same dirs the run wrote to
        assert session_list_call.kwargs["env"] == expected
        assert export_call.kwargs["env"] == expected


def _spawn_with_run_marker(args: list[str], run_marker: str | None) -> subprocess.Popen:
    """Start ``args`` in a session of its own, with ``run_marker`` (``NAME=value``) as the only run marker it has."""
    env = {key: value for key, value in os.environ.items() if key != app_module.OPENCODE_RUN_MARKER}
    if run_marker is not None:
        key, value = run_marker.split("=", 1)
        env[key] = value
    return subprocess.Popen(args, env=env, start_new_session=True)


def _process_alive(pid: int) -> bool:
    # A killed child is reparented and may stay a zombie until the container's init reaps it, which is dead for the
    # stop script too, so only a live process counts as left over.
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state != "Z"


def _wait_for_pids(path: Path, count: int) -> list[int]:
    deadline = time.monotonic() + 10
    while (not path.exists() or len(path.read_text().split()) < count) and time.monotonic() < deadline:
        time.sleep(0.05)
    pids = [int(pid) for pid in path.read_text().split()]
    assert len(pids) == count, pids
    return pids


def _kill_process_groups(*procs: subprocess.Popen) -> None:
    # Each one runs in a session of its own, so its process group also holds the children it started.
    for proc in procs:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


class TestBenchmarkLifecycle:
    _create_config = TestOpenCodeSandboxedAgent._create_config

    @mark.parametrize("model_timeout", [None, 3600000])
    async def test_config_overlay_keeps_model_route_and_remaining_budget(self, monkeypatch, model_timeout):
        config = self._create_config()
        config.sandbox_timeout = 14400
        config.opencode_model_call_timeout = model_timeout
        config.output_token_policy = "remaining_context"
        config.opencode_config = {"provider": {"nemo_gym": {"models": {"dummy_model": {"limit": {"output": 65536}}}}}}
        config.opencode_config["agent"] = {"build": {"prompt": "Custom instructions."}}
        server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
        monkeypatch.setattr(app_module, "sandbox_server_url", lambda _, **kwargs: "http://model.example:8000")
        monkeypatch.setattr(
            OpenCodeSandboxedAgent, "base_url_for_run", MagicMock(return_value="http://model.example:8000")
        )
        request = MagicMock()
        request.json = AsyncMock(return_value={})
        result = await server._create_opencode_config(request)
        assert result["provider"]["nemo_gym"]["options"]["baseURL"] == "http://model.example:8000/v1"
        assert result["provider"]["nemo_gym"]["options"]["chunkTimeout"] == 14400000
        assert result["provider"]["nemo_gym"]["options"]["timeout"] == (
            model_timeout if model_timeout is not None else False
        )
        assert result["agent"]["build"]["prompt"] == "Custom instructions."
        assert result["plugin"] == ["file:///tmp/nemo-gym-remaining-context.js"]
        assert "plugin" not in config.opencode_config
        config.opencode_config = {"tools": {"websearch": True}, "permission": {"websearch": "deny"}}
        # Keep the existing adapter's native config contract; benchmark presets use permission only.
        result = await server._create_opencode_config(request)
        assert result["tools"] == {"websearch": True}

    async def test_image_files_and_network_policy(self, monkeypatch):
        sandbox = MagicMock(start=AsyncMock())
        monkeypatch.setattr(app_module, "get_global_config_dict", lambda: {})
        monkeypatch.setattr(app_module, "create_provider", lambda *_: SimpleNamespace(name="opensandbox"))
        monkeypatch.setattr(app_module, "resolve_provider_config", lambda *_: SimpleNamespace(name="opensandbox"))
        monkeypatch.setattr(app_module, "resolve_provider_metadata", lambda *_: {})
        monkeypatch.setattr(app_module, "AsyncSandbox", MagicMock(return_value=sandbox))
        monkeypatch.setattr(app_module, "sandbox_server_url", lambda _, **kwargs: "http://10.0.0.2:8000")
        config = self._create_config()
        config.network_access = "model_only"
        config.output_token_policy = "remaining_context"
        config.sandbox_config = {
            "image": "registry/image@sha256:abc",
            "workdir": "/workspace",
            "files": {"/tmp/test": "contents"},
        }
        server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
        await server._start_sandbox()
        spec = sandbox.start.await_args.args[0]
        assert spec.image == "registry/image@sha256:abc"
        assert spec.workdir == "/workspace"
        assert spec.files["/tmp/test"] == "contents"
        assert spec.provider_options["network_policy"] == {
            "defaultAction": "deny",
            "egress": [{"action": "allow", "target": "10.0.0.2"}],
        }
        assert config.sandbox_config.get("provider_options") is None
        config.network_access = "model_and_tools"
        with raises(ValueError, match="tool_servers"):
            await server._start_sandbox()

    async def test_row_provider_options_are_allowlisted_and_cannot_set_a_restricted_network_policy(self, monkeypatch):
        sandbox = MagicMock(start=AsyncMock())
        monkeypatch.setattr(app_module, "get_global_config_dict", lambda: {})
        monkeypatch.setattr(app_module, "create_provider", lambda *_: SimpleNamespace(name="opensandbox"))
        monkeypatch.setattr(app_module, "resolve_provider_config", lambda *_: SimpleNamespace(name="opensandbox"))
        monkeypatch.setattr(app_module, "resolve_provider_metadata", lambda *_: {})
        monkeypatch.setattr(app_module, "AsyncSandbox", MagicMock(return_value=sandbox))
        monkeypatch.setattr(app_module, "sandbox_server_url", lambda _, **kwargs: "http://10.0.0.2:8000")
        config = self._create_config()
        config.network_access = "model_only"
        config.sandbox_row_option_keys = ["volumes", "network_policy"]
        config.sandbox_config = {
            "provider_options": {
                "a": 1,
                "volumes": ["shared"],
                "network_policy": {"egress": [{"action": "allow", "target": "example.org"}]},
            }
        }
        server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
        await server._start_sandbox(provider_options={"volumes": ["v"]})
        options = sandbox.start.await_args.args[0].provider_options
        assert options["a"] == 1 and options["volumes"] == ["v"]
        assert options["network_policy"]["egress"] == [
            {"action": "allow", "target": "example.org"},
            {"action": "allow", "target": "10.0.0.2"},
        ]
        with raises(ValueError, match="network_access is restricted"):
            await server._start_sandbox(provider_options={"network_policy": {"defaultAction": "deny"}})
        with raises(ValueError, match="sandbox_row_option_keys"):
            await server._start_sandbox(provider_options={"privileged": True})
        config.sandbox_row_option_keys = []
        with raises(ValueError, match="sandbox_row_option_keys"):
            await server._start_sandbox(provider_options={"volumes": ["v"]})
        config.sandbox_config = {"provider_options": {"network_policy": {"defaultAction": "allow"}}}
        with raises(ValueError, match="defaultAction: deny"):
            await server._start_sandbox()

    async def test_run_forwards_row_options_and_uploads_inputs_before_inference(self, tmp_path, monkeypatch):
        (tmp_path / "in.txt").write_text("a")
        config = self._create_config()
        config.sandbox_upload_roots = [str(tmp_path)]
        seed = SimpleNamespace(ok=True, cookies={}, json=AsyncMock(return_value={}))
        client = MagicMock(spec=ServerClient)
        client.post = AsyncMock(return_value=seed)
        server = OpenCodeSandboxedAgent(config=config, server_client=client)
        events = []
        sandbox = MagicMock(stop=AsyncMock())
        sandbox.upload = AsyncMock(side_effect=lambda *_: events.append("upload"))
        start = AsyncMock(return_value=sandbox)
        monkeypatch.setattr(server, "_start_sandbox", start)

        async def responses(self, *_):
            events.append("responses")
            raise RuntimeError("stop here")

        monkeypatch.setattr(OpenCodeSandboxedAgent, "responses", responses)
        request = Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "row-inputs"}})
        body = OpenCodeSandboxedAgentRunRequest(
            responses_create_params={"input": [{"role": "user", "content": "Solve"}]},
            sandbox_provider_options={"volumes": ["v"]},
            sandbox_uploads={"/work/in.txt": str(tmp_path / "in.txt")},
        )
        with raises(RuntimeError, match="stop here"):
            await server.run(request, body)
        assert start.await_args.kwargs["provider_options"] == {"volumes": ["v"]}
        assert events[:2] == ["upload", "responses"]

        events.clear()
        sandbox.stop.reset_mock()
        sandbox.upload.side_effect = PermissionError("rejected")
        with raises(PermissionError):
            await server.run(request, body)
        assert events == []
        sandbox.stop.assert_awaited_once()

    async def test_opencode_config_overrides_must_name_the_configured_ids(self):
        config = self._create_config()
        config.opencode_config = {"provider": {"other": {}}}
        server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
        request = MagicMock(json=AsyncMock(return_value={}))
        with raises(ValueError, match="opencode_provider_id"):
            await server._create_opencode_config(request)
        config.opencode_config = {"provider": {config.opencode_provider_id: {"models": {"other": {}}}}}
        with raises(ValueError, match="opencode_model_id"):
            await server._create_opencode_config(request)

    async def test_upload_inputs_only_from_the_configured_roots(self, tmp_path):
        (tmp_path / "root").mkdir()
        allowed = tmp_path / "root" / "a.txt"
        allowed.write_text("a")
        outside = tmp_path / "b.txt"
        outside.write_text("b")
        config = self._create_config()
        config.sandbox_upload_roots = [str(tmp_path / "root")]
        server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
        sandbox = MagicMock(upload=AsyncMock())
        await server._upload_inputs(sandbox, {"/data/a.txt": str(allowed)})
        sandbox.upload.assert_awaited_once_with(allowed, "/data/a.txt")
        (tmp_path / "root" / "link").symlink_to(outside)
        (tmp_path / "root2").mkdir()
        (tmp_path / "root2" / "c.txt").write_text("c")
        escapes = [
            outside,
            tmp_path / "root" / ".." / "b.txt",
            tmp_path / "root" / "link",
            tmp_path / "root2" / "c.txt",
        ]
        for escape in escapes:
            with raises(ValueError, match="sandbox_upload_roots"):
                await server._upload_inputs(sandbox, {"/data/x": str(escape)})
        config.sandbox_upload_roots = []
        with raises(ValueError, match="sandbox_upload_roots"):
            await server._upload_inputs(sandbox, {"/data/a.txt": str(allowed)})
        assert sandbox.upload.await_count == 1

    @mark.parametrize("error", [RuntimeError("generation failed"), asyncio.CancelledError()])
    async def test_generation_failure_and_cancellation_cleanup(self, monkeypatch, error):
        seed = MagicMock(cookies={})
        seed.json = AsyncMock(return_value={})
        client = MagicMock(spec=ServerClient)
        client.post = AsyncMock(return_value=seed)
        server = OpenCodeSandboxedAgent(config=self._create_config(), server_client=client)
        sandbox = MagicMock(stop=AsyncMock())
        server._start_sandbox = AsyncMock(return_value=sandbox)
        monkeypatch.setattr(OpenCodeSandboxedAgent, "responses", AsyncMock(side_effect=error))
        monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
        request = MagicMock(cookies={}, session={SESSION_ID_KEY: "trial"})
        body = OpenCodeSandboxedAgentRunRequest(
            responses_create_params={"input": [{"role": "user", "content": "Solve"}]}
        )
        server._sandbox_id_to_run_result["trial"] = {"partial": "evidence"}
        with raises(type(error)):
            await server.run(request, body)
        sandbox.stop.assert_awaited_once()
        assert not server._sandbox_id_to_sandbox
        assert not server._sandbox_id_to_run_result

    async def test_native_mcp_uses_per_session_headers(self, monkeypatch):
        client = MagicMock(spec=ServerClient)
        seeded = MagicMock()
        seeded.json = AsyncMock(
            return_value={"mcp": {"url_path": "/mcp", "headers": {"X-NeMo-Gym-Session-Token": "scoped-token"}}}
        )
        seeded.read = AsyncMock(side_effect=lambda: json.dumps(seeded.json.return_value).encode())
        client.post = AsyncMock(return_value=seeded)
        config = self._create_config()
        config.sandbox_timeout = 14400
        config.tool_servers = [ResourcesServerRef(type="resources_servers", name="tavily")]
        server = OpenCodeSandboxedAgent(config=config, server_client=client)
        monkeypatch.setattr(
            "nemo_gym.agents.agent_tools.sandbox_server_url", lambda _, **kwargs: "http://10.0.0.3:63123"
        )
        monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
        request = MagicMock(cookies={"session": "original"})
        body = OpenCodeSandboxedAgentRunRequest(
            responses_create_params={"input": [{"role": "user", "content": "Solve"}]}
        )
        entries = await server._seed_tool_servers(request, body)
        assert entries == {
            "tavily": {
                "type": "remote",
                "url": "http://10.0.0.3:63123/mcp",
                "headers": {"X-NeMo-Gym-Session-Token": "scoped-token"},
                "enabled": True,
                "timeout": 14400000,
            }
        }
        assert client.post.await_args.kwargs["cookies"] == request.cookies
        seeded.json = AsyncMock(return_value={})
        with raises(ValueError, match="authenticated MCP"):
            await server._seed_tool_servers(request, body)

    async def test_the_config_names_a_tool_server_as_its_endpoint_lists_itself(self, monkeypatch):
        """OpenCode names a tool server's tools by its MCP config key, so the key is the name the server's seed
        metadata gives the endpoint; the URL is still resolved through the server's name."""
        mcp = {"server_name": "company", "url_path": "/mcp", "headers": {"Authorization": "Bearer scoped"}}
        seeded = MagicMock(read=AsyncMock(return_value=json.dumps({"mcp": mcp}).encode()))
        client = MagicMock(spec=ServerClient)
        client.post = AsyncMock(return_value=seeded)
        config = self._create_config()
        config.tool_servers = [ResourcesServerRef(type="resources_servers", name="store")]
        server = OpenCodeSandboxedAgent(config=config, server_client=client)
        resolved = []
        monkeypatch.setattr(
            "nemo_gym.agents.agent_tools.sandbox_server_url",
            lambda name, **_: resolved.append(name) or f"http://{name}.example:8000",
        )
        body = OpenCodeSandboxedAgentRunRequest(
            responses_create_params={"input": [{"role": "user", "content": "Solve"}]}
        )

        entries = await server._seed_tool_servers(MagicMock(cookies={}), body)

        assert entries == {
            "company": {
                "type": "remote",
                "url": "http://store.example:8000/mcp",
                "headers": {"Authorization": "Bearer scoped"},
                "enabled": True,
                "timeout": 60000,
            }
        }
        assert resolved == ["store"]
        monkeypatch.setattr(app_module, "sandbox_server_url", lambda _, **kwargs: "http://model.example:8000")
        monkeypatch.setattr(
            OpenCodeSandboxedAgent, "base_url_for_run", MagicMock(return_value="http://model.example:8000")
        )
        request = MagicMock(state=SimpleNamespace(_ng_opencode_mcp=entries))
        request.json = AsyncMock(return_value={})
        assert (await server._create_opencode_config(request))["mcp"] == entries

    @mark.parametrize("export_found", [False, True])
    async def test_execution_failure_requires_captured_export_before_zero_verification(
        self, monkeypatch, export_found
    ):
        config = self._create_config()
        config.execution_failure_reward_zero = True
        seed = MagicMock(cookies={})
        seed.json = AsyncMock(return_value={})
        client = MagicMock(spec=ServerClient)

        async def post(**kwargs):
            if kwargs["url_path"] == "/seed_session":
                return seed
            payload = kwargs["json"] | {"reward": 0.0, "library_reward": 0.0}
            return SimpleNamespace(
                ok=True, read=AsyncMock(return_value=json.dumps(payload).encode()), raise_for_status=lambda: None
            )

        client.post = AsyncMock(side_effect=post)
        server = OpenCodeSandboxedAgent(config=config, server_client=client)
        sandbox = MagicMock(stop=AsyncMock())
        server._start_sandbox = AsyncMock(return_value=sandbox)
        response = NeMoGymResponse(
            id="failed",
            created_at=0,
            model="test",
            object="response",
            output=[],
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=True,
        )

        async def failed_response(*args):
            server._sandbox_id_to_run_result["trial"] = {
                "opencode_results_fpath": "/tmp/captured-export.json" if export_found else "",
                "opencode_run_stdout": "",
                "opencode_run_stderr": "",
                "opencode_finished": False,
                "opencode_export_found": export_found,
                "opencode_failed": True,
                "opencode_error_type": None,
                "opencode_exit_code": -1,
            }
            return response

        monkeypatch.setattr(OpenCodeSandboxedAgent, "responses", failed_response)
        monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
        request = MagicMock(cookies={}, session={SESSION_ID_KEY: "trial"})
        request.state = SimpleNamespace()
        body = OpenCodeSandboxedAgentRunRequest(
            responses_create_params={"input": [{"role": "user", "content": "Solve"}]}
        )
        if export_found:
            result = await server.run(request, body)
            assert result.reward == 0.0
            assert result.opencode_failed
            assert result.opencode_exit_code == -1
            assert result.opencode_export_found
            assert client.post.await_count == 2
            assert client.post.await_args.kwargs["json"]["response"]["output"] == []
            assert result.model_dump()["library_reward"] == 0.0
        else:
            with raises(NgFailureEvent, match="OpenCode export unavailable"):
                await server.run(request, body)
            assert [entry.kwargs["url_path"] for entry in client.post.await_args_list] == ["/seed_session"]
        sandbox.stop.assert_awaited_once()

    @mark.parametrize("verifier_reward", [0.0, 1.0])
    @mark.parametrize("origin_stage", [None, "agent", "seed", "verification"])
    async def test_confirmed_agent_sandbox_oom_keeps_verifier_verdict(
        self, monkeypatch, tmp_path: Path, verifier_reward, origin_stage
    ):
        config = self._create_config()
        config.preinstalled_opencode = True
        config.report_agent_sandbox_oom = True
        config.execution_failure_reward_zero = True
        verify = AsyncMock(wraps=app_module.verify_agent_response)
        monkeypatch.setattr(app_module, "verify_agent_response", verify)
        config.opencode_version = "test"
        ripgrep = tmp_path / "rg"
        ripgrep.write_text("#!/bin/sh\necho rg test\n")
        ripgrep.chmod(0o755)
        config.local_ripgrep_binary_path = ripgrep
        client = MagicMock(spec=ServerClient)
        client.global_config_dict = {"observability_enabled": True}
        seed = MagicMock(cookies={})
        seed.json = AsyncMock(return_value={})

        async def post(**kwargs):
            if kwargs["url_path"] == "/seed_session":
                return seed
            assert kwargs["url_path"] == "/verify"
            payload = kwargs["json"]
            assert payload["response"]["output"] == []
            from nemo_gym.agents import AGENT_OUTCOME_METADATA_KEY, AgentOutcome

            outcome = AgentOutcome.model_validate_json(payload["response"]["metadata"][AGENT_OUTCOME_METADATA_KEY])
            assert outcome.failure_kind == PROVIDER_OOM_KILLED
            assert outcome.status_code is None
            observation = SandboxObservation.model_validate_json(
                payload["response"]["metadata"][NG_AGENT_SANDBOX_OBSERVATION_KEY]
            )
            assert observation.role == "agent"
            assert observation.stage == "agent"
            assert observation.outcome == "oom"
            assert observation.provider == "opensandbox"
            assert observation.sandbox_id == "agent-sandbox"
            assert observation.failure_id == original.event_id
            assert payload["failure_report"]["events"][observation.failure_id].get("stage") == origin_stage
            assert "OOM-killed" in payload["failure_report"]["events"][observation.failure_id]["failure_reason"]
            return SimpleNamespace(
                ok=True,
                read=AsyncMock(
                    return_value=json.dumps(
                        payload
                        | {
                            "reward": verifier_reward,
                            "mask_sample": False,
                            "failure_kind": PROVIDER_OOM_KILLED,
                            "failure_reason": payload["failure_report"]["events"][observation.failure_id][
                                "failure_reason"
                            ],
                        }
                    ).encode()
                ),
                raise_for_status=lambda: None,
            )

        client.post = AsyncMock(side_effect=post)
        server = OpenCodeSandboxedAgent(config=config, server_client=client)
        original = sandbox_oom("Sandbox was OOM-killed. sandbox_id='agent-sandbox'", sandbox_id="agent-sandbox")
        original.stage = origin_stage
        sandbox = MagicMock(
            upload=AsyncMock(),
            stop=AsyncMock(),
            exec=AsyncMock(
                side_effect=[
                    SimpleNamespace(stdout="Installed OpenCode", stderr="", return_code=0, error_type=None),
                    original,
                ]
            ),
        )
        sandbox._handle = SandboxHandle(sandbox_id="agent-sandbox", provider_name="opensandbox", raw=None)
        server._start_sandbox = AsyncMock(return_value=sandbox)
        server._create_opencode_config = AsyncMock(return_value={})
        monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
        request = Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "trial"}})
        body = OpenCodeSandboxedAgentRunRequest(
            responses_create_params={"input": [{"role": "user", "content": "Solve"}]},
            capture_rollout_id="oom-smoke",
        )

        from nemo_gym.core import RequestFailureLog

        with RequestFailureLog.capture():
            if origin_stage not in (None, "agent"):
                with raises(NgFailureEvent, match="OpenCode export unavailable"):
                    await server.run(request, body)
                verify.assert_not_awaited()
                assert original.stage == origin_stage
                sandbox.stop.assert_awaited_once()
                return
            result = await server.run(request, body)

        assert original.stage == origin_stage
        assert result.reward == verifier_reward
        verify.assert_awaited_once()
        assert verify.await_args.kwargs["force_zero_reward"] is False
        assert result.mask_sample is False
        assert result.failure_kind == PROVIDER_OOM_KILLED
        assert "OOM-killed" in (result.failure_reason or "")
        assert result.response.metadata[NG_AGENT_SANDBOX_OBSERVATION_KEY]
        assert result.opencode_failed is True
        assert result.response.output == []
        assert any(
            record.kind == "agent_invocation" and record.invocation_id == "oom-smoke"
            for record in result.ng_agent_observations.records
        )
        assert any(gap.code == "observation_capture_failed" for gap in result.ng_agent_observations.gaps)
        assert "opencode --version" in sandbox.exec.await_args_list[0].kwargs["command"]
        assert "opencode run" in sandbox.exec.await_args_list[1].kwargs["command"]
        ripgrep_upload = next(
            index
            for index, sandbox_call in enumerate(sandbox.mock_calls)
            if sandbox_call[0] == "upload" and sandbox_call.args[0] == ripgrep
        )
        first_exec = next(index for index, sandbox_call in enumerate(sandbox.mock_calls) if sandbox_call[0] == "exec")
        assert ripgrep_upload < first_exec
        staged_ripgrep = sandbox.mock_calls[ripgrep_upload].args[1]
        agent_home = tmp_path / "agent-home"
        bin_dir = agent_home / ".opencode/bin"
        bin_dir.mkdir(parents=True)
        opencode = bin_dir / "opencode"
        opencode.write_text(
            '#!/bin/sh\nif [ "$1" = --version ]; then echo test; else touch "$HOME/agent-started"; fi\n'
        )
        opencode.chmod(0o755)
        environment = {"HOME": str(agent_home), "PATH": f"{bin_dir}{os.pathsep}{os.defpath}"}
        setup_command = (
            sandbox.exec.await_args_list[0].kwargs["command"].replace(staged_ripgrep, shlex.quote(str(ripgrep)))
        )
        setup_result = subprocess.run(
            ["sh", "-c", setup_command], env=environment, capture_output=True, text=True, timeout=10
        )
        assert setup_result.returncode == 0, setup_result.stderr
        agent_result = subprocess.run(
            ["sh", "-c", sandbox.exec.await_args_list[1].kwargs["command"]],
            env=environment,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert agent_result.returncode == 0, agent_result.stderr
        assert (agent_home / "agent-started").is_file()
        assert client.post.await_count == 2
        sandbox.stop.assert_awaited_once()

    async def test_agent_sandbox_oom_reporting_is_opt_in(self):
        """By default an OOM kill of the sandbox while OpenCode runs is raised as the run's error."""
        config = self._create_config()
        config.preinstalled_opencode = True
        assert config.report_agent_sandbox_oom is False
        server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
        failure = sandbox_oom("OOM while OpenCode ran")
        # Without the setting, setup and OpenCode run as one command.
        sandbox = MagicMock(upload=AsyncMock(), exec=AsyncMock(side_effect=[failure]))
        server._sandbox_id_to_sandbox = {"trial": sandbox}
        server._create_opencode_config = AsyncMock(return_value={})
        request = SimpleNamespace(
            cookies={"sandbox_id": "trial"}, session={SESSION_ID_KEY: "trial"}, state=SimpleNamespace()
        )
        body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}])

        with raises(NgFailureEvent) as caught:
            await server.responses(request, body)

        assert caught.value is failure
        assert server._sandbox_id_to_run_result == {}

    @mark.parametrize("failure_phase", ["setup_oom", "agent_transport", "status_timeout", "io_timeout"])
    async def test_unconfirmed_agent_oom_does_not_produce_a_scored_response(
        self, monkeypatch, tmp_path, failure_phase
    ):
        config = self._create_config()
        config.preinstalled_opencode = True
        config.report_agent_sandbox_oom = True
        config.artifacts_dir = str(tmp_path)
        server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
        preflight = SimpleNamespace(stdout="Installed OpenCode", stderr="", return_code=0, error_type=None)
        failure = (
            sandbox_oom("OOM during setup")
            if failure_phase == "setup_oom"
            else (
                sandbox_unavailable("backend disappeared without OOM status")
                if failure_phase == "agent_transport"
                else (
                    sandbox_status_unavailable("status stayed unavailable after recovery window")
                    if failure_phase == "status_timeout"
                    else sandbox_io_timeout("SDK request timed out; command outcome unknown")
                )
            )
        )
        sandbox = MagicMock(
            upload=AsyncMock(),
            exec=AsyncMock(side_effect=[failure] if failure_phase == "setup_oom" else [preflight, failure]),
        )
        server._sandbox_id_to_sandbox = {"trial": sandbox}
        server._create_opencode_config = AsyncMock(return_value={})
        request = SimpleNamespace(
            cookies={"sandbox_id": "trial"}, session={SESSION_ID_KEY: "trial"}, state=SimpleNamespace()
        )
        body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}])

        if failure_phase == "setup_oom":
            with raises(NgFailureEvent) as caught:
                await server.responses(request, body)
            assert caught.value is failure
            assert caught.value.failure_kind == PROVIDER_OOM_KILLED
            assert server._sandbox_id_to_run_result == {}
        else:
            with raises(type(failure), match=str(failure)):
                await server.responses(request, body)
            assert sandbox.exec.await_count == 2
            assert server._sandbox_id_to_run_result == {}

    @mark.parametrize("error_type", [NgFailureEvent, OSError, RuntimeError])
    async def test_unknown_agent_exec_failure_fails_run_without_verification(
        self, monkeypatch: MonkeyPatch, error_type: type[Exception]
    ) -> None:
        config = self._create_config()
        config.preinstalled_opencode = True
        config.opencode_version = "test"
        config.report_agent_sandbox_oom = True
        config.execution_failure_reward_zero = True
        seed = SimpleNamespace(cookies={}, json=AsyncMock(return_value={}))
        client = MagicMock(spec=ServerClient)
        client.post = AsyncMock(return_value=seed)
        server = OpenCodeSandboxedAgent(config=config, server_client=client)
        failure = (
            sandbox_unavailable("agent command outcome unknown")
            if error_type is NgFailureEvent
            else error_type("agent command outcome unknown")
        )
        sandbox = MagicMock(
            upload=AsyncMock(),
            exec=AsyncMock(
                side_effect=[
                    SimpleNamespace(stdout="Installed OpenCode", stderr="", return_code=0, error_type=None),
                    failure,
                ]
            ),
            download=AsyncMock(),
            stop=AsyncMock(),
        )
        monkeypatch.setattr(server, "_start_sandbox", AsyncMock(return_value=sandbox))
        monkeypatch.setattr(server, "_create_opencode_config", AsyncMock(return_value={}))
        monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
        request = Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "unknown-outcome"}})
        body = OpenCodeSandboxedAgentRunRequest(
            responses_create_params={"input": [{"role": "user", "content": "Solve"}]}
        )

        with raises(NgFailureEvent) as caught:
            await server.run(request, body)

        if isinstance(failure, NgFailureEvent):
            assert caught.value is failure
        else:
            assert caught.value.__cause__ is failure
            assert caught.value.boundary == "harness"
            assert caught.value.failure_kind == "agent_route_failed"
            assert caught.value.operation == "opencode.execute"
        assert sandbox.exec.await_count == 2
        assert "opencode run" in sandbox.exec.await_args_list[1].kwargs["command"]
        sandbox.download.assert_not_awaited()
        sandbox.stop.assert_awaited_once()
        assert [entry.kwargs["url_path"] for entry in client.post.await_args_list] == ["/seed_session"]
        assert server._sandbox_id_to_run_result == {}

    @mark.parametrize(
        ("agent_result", "message"),
        [
            (
                SimpleNamespace(stdout=None, stderr="Command output was deleted", return_code=0, error_type=None),
                "missing its launch marker",
            ),
            (
                SimpleNamespace(stdout=None, stderr="Command output was deleted", return_code=3, error_type=None),
                "missing its launch marker",
            ),
            (
                SimpleNamespace(stdout="Shell: bash\npartial", stderr="", return_code=0, error_type=None),
                "without a trustworthy completion marker",
            ),
        ],
    )
    async def test_ambiguous_agent_exec_result_fails_run_without_verification(
        self, monkeypatch: MonkeyPatch, agent_result: Any, message: str
    ) -> None:
        config = self._create_config()
        config.preinstalled_opencode = True
        config.opencode_version = "test"
        config.report_agent_sandbox_oom = True
        config.execution_failure_reward_zero = True
        seed = SimpleNamespace(cookies={}, json=AsyncMock(return_value={}))
        client = MagicMock(spec=ServerClient)
        client.post = AsyncMock(return_value=seed)
        server = OpenCodeSandboxedAgent(config=config, server_client=client)
        sandbox = MagicMock(
            upload=AsyncMock(),
            exec=AsyncMock(
                side_effect=[
                    SimpleNamespace(stdout="Installed OpenCode", stderr="", return_code=0, error_type=None),
                    agent_result,
                ]
            ),
            download=AsyncMock(),
            stop=AsyncMock(),
        )
        monkeypatch.setattr(server, "_start_sandbox", AsyncMock(return_value=sandbox))
        monkeypatch.setattr(server, "_create_opencode_config", AsyncMock(return_value={}))
        monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
        request = Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "ambiguous-result"}})
        body = OpenCodeSandboxedAgentRunRequest(
            responses_create_params={"input": [{"role": "user", "content": "Solve"}]}
        )

        with raises(NgFailureEvent, match=message) as caught:
            await server.run(request, body)

        assert caught.value.boundary == "harness"
        assert caught.value.failure_kind == "agent_route_failed"
        assert caught.value.operation == "opencode.capture"
        assert sandbox.exec.await_count == 2
        sandbox.download.assert_not_awaited()
        sandbox.stop.assert_awaited_once()
        assert [entry.kwargs["url_path"] for entry in client.post.await_args_list] == ["/seed_session"]
        assert server._sandbox_id_to_run_result == {}

    async def test_explicit_nonzero_agent_result_with_intact_output_keeps_failure_status(self, tmp_path: Path) -> None:
        config = self._create_config()
        config.artifacts_dir = str(tmp_path)
        config.preinstalled_opencode = True
        config.opencode_version = "test"
        client = MagicMock(spec=ServerClient)
        client.global_config_dict = {"observability_enabled": False}
        server = OpenCodeSandboxedAgent(config=config, server_client=client)

        async def execute(command: str, **_kwargs: Any) -> Any:
            if "session list" in command:
                return SimpleNamespace(stdout='[{"id":"session"}]', stderr="", return_code=0, error_type=None)
            if "opencode export" in command:
                return SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None)
            if "nemo-gym-terminate-agent" in command:
                return SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None)
            if "opencode db" in command:
                return SimpleNamespace(stdout="", stderr="snapshot unavailable", return_code=1, error_type=None)
            return SimpleNamespace(
                stdout="Shell: bash\npartial", stderr="time limit reached", return_code=124, error_type="timeout"
            )

        async def download(_remote: str, local: Path) -> None:
            local.write_bytes((Path(__file__).parent / "opencode_export_test_data.json").read_bytes())

        sandbox = MagicMock(
            upload=AsyncMock(), exec=AsyncMock(side_effect=execute), download=AsyncMock(side_effect=download)
        )
        server._sandbox_id_to_sandbox = {"session": sandbox}
        server._create_opencode_config = AsyncMock(return_value={})
        request = SimpleNamespace(
            cookies={"sandbox_id": "session"}, session={SESSION_ID_KEY: "session"}, state=SimpleNamespace()
        )
        body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}])

        response = await server.responses(request, body)

        assert response.output
        run_result = server._sandbox_id_to_run_result["session"]
        assert run_result["opencode_failed"] is True
        assert run_result["opencode_exit_code"] == 124
        assert run_result["opencode_error_type"] == "timeout"
        assert run_result["opencode_export_found"] is True
        assert run_result["opencode_finished"] is False
        sandbox.download.assert_awaited_once()

    @mark.parametrize("session_list", ['[{"id":"session"}]', "[]"])
    async def test_agent_deadline_without_output_continues_from_the_export_or_fails_before_grading(
        self, tmp_path: Path, session_list: str
    ) -> None:
        config = self._create_config()
        config.artifacts_dir = str(tmp_path)
        config.preinstalled_opencode = True
        config.opencode_version = "test"
        client = MagicMock(spec=ServerClient)
        client.global_config_dict = {"observability_enabled": False}
        server = OpenCodeSandboxedAgent(config=config, server_client=client)

        async def execute(command: str, **_kwargs: Any) -> Any:
            if "session list" in command:
                return SimpleNamespace(stdout=session_list, stderr="", return_code=0, error_type=None)
            if "opencode export" in command:
                return SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None)
            if "opencode db" in command:
                return SimpleNamespace(stdout="", stderr="snapshot unavailable", return_code=1, error_type=None)
            if "nemo-gym-terminate-agent" in command:
                return SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None)
            # The provider reports the deadline but returns no output for the killed command.
            return SimpleNamespace(stdout=None, stderr="", return_code=124, error_type="timeout")

        async def download(_remote: str, local: Path) -> None:
            local.write_bytes((Path(__file__).parent / "opencode_export_test_data.json").read_bytes())

        sandbox = MagicMock(
            upload=AsyncMock(), exec=AsyncMock(side_effect=execute), download=AsyncMock(side_effect=download)
        )
        server._sandbox_id_to_sandbox = {"session": sandbox}
        server._create_opencode_config = AsyncMock(return_value={})
        request = SimpleNamespace(
            cookies={"sandbox_id": "session"}, session={SESSION_ID_KEY: "session"}, state=SimpleNamespace()
        )
        body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}])

        if session_list == "[]":
            with raises(NgFailureEvent, match="did not return any sessions") as caught:
                await server.responses(request, body)
            assert caught.value.operation == "opencode.session_list"
            assert "session" not in server._sandbox_id_to_run_result
            return

        response = await server.responses(request, body)

        assert response.output
        run_result = server._sandbox_id_to_run_result["session"]
        assert run_result["opencode_failed"] is True
        assert run_result["opencode_exit_code"] == 124
        assert run_result["opencode_error_type"] == "timeout"
        assert run_result["opencode_export_found"] is True
        assert run_result["opencode_finished"] is False
        assert run_result["opencode_run_stdout"] == ""

    @mark.parametrize("unconfirmed", ["exit", "timeout", "raises"])
    async def test_agent_deadline_without_confirmed_termination_fails_before_export_and_grading(
        self, tmp_path: Path, unconfirmed: str
    ) -> None:
        config = self._create_config()
        config.artifacts_dir = str(tmp_path)
        config.preinstalled_opencode = True
        config.opencode_version = "test"
        client = MagicMock(spec=ServerClient)
        client.global_config_dict = {"observability_enabled": False}
        server = OpenCodeSandboxedAgent(config=config, server_client=client)

        async def execute(command: str, **_kwargs: Any) -> Any:
            if "nemo-gym-terminate-agent" in command:
                if unconfirmed == "raises":
                    raise ConnectionError("sandbox unreachable")
                return SimpleNamespace(
                    stdout="",
                    stderr="",
                    return_code=1 if unconfirmed == "exit" else 124,
                    error_type="timeout" if unconfirmed == "timeout" else None,
                )
            # The provider reports the deadline; the agent may still be running.
            return SimpleNamespace(stdout="Shell: bash\npartial", stderr="", return_code=124, error_type="timeout")

        sandbox = MagicMock(upload=AsyncMock(), exec=AsyncMock(side_effect=execute), download=AsyncMock())
        server._sandbox_id_to_sandbox = {"session": sandbox}
        server._create_opencode_config = AsyncMock(return_value={})
        request = SimpleNamespace(
            cookies={"sandbox_id": "session"}, session={SESSION_ID_KEY: "session"}, state=SimpleNamespace()
        )
        body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}])

        with raises(NgFailureEvent, match="could not be confirmed stopped") as caught:
            await server.responses(request, body)

        assert caught.value.failure_kind == "agent_route_failed"
        assert caught.value.operation == "opencode.terminate"
        assert sandbox.exec.await_count == 2
        sandbox.download.assert_not_awaited()
        assert "session" not in server._sandbox_id_to_run_result

    @mark.skipif(not Path("/proc/self/stat").exists(), reason="the stop script reads /proc")
    def test_terminate_command_stops_this_runs_processes_and_nothing_else(self, tmp_path: Path) -> None:
        # The shipped script, run on this machine. It acts only on processes carrying this run's marker and their
        # descendants, so it cannot touch anything else here.
        marker = f"{app_module.OPENCODE_RUN_MARKER}={uuid4().hex}"
        pids, late = tmp_path / "pids", tmp_path / "late"
        # This run: a shell that ignores TERM (so only KILL stops it) with a child that inherits the marker and one
        # that dropped its environment, and a tool left in a session of its own after its OpenCode parent was killed.
        agent = _spawn_with_run_marker(
            [
                "sh",
                "-c",
                f"trap '' TERM; sleep 300 & echo $! >> {pids}; "
                f"env -i sleep 301 & echo $! >> {pids}; sleep 302; exit 0",
            ],
            marker,
        )
        orphaned_tool = _spawn_with_run_marker(["sleep", "303"], marker)
        # Another rollout's run on the same host (its command line names `opencode run`), and a bystander.
        other_rollout = _spawn_with_run_marker(
            ["sh", "-c", "sleep 304; exit 0 # opencode run"], f"{app_module.OPENCODE_RUN_MARKER}={uuid4().hex}"
        )
        bystander = _spawn_with_run_marker(["sleep", "305"], None)
        # One more process of this run starts after the first kill round, while the stop waits: only a later pass
        # can stop it.
        start_late_tool = (
            f"sleep() {{ [ -e {shlex.quote(str(late))} ] || "
            f'{{ env {marker} sleep 306 & echo $! > {shlex.quote(str(late))}; }}; command sleep "$@"; }}\n'
        )
        try:
            children = _wait_for_pids(pids, 2)
            done = subprocess.run(
                ["sh", "-c", start_late_tool + app_module.terminate_agent_command(marker)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert done.returncode == 0, done.stderr
            children += _wait_for_pids(late, 1)
            agent.wait(timeout=10)
            orphaned_tool.wait(timeout=10)
            deadline = time.monotonic() + 10
            while any(_process_alive(pid) for pid in children) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not any(_process_alive(pid) for pid in children)
            assert other_rollout.poll() is None
            assert bystander.poll() is None
        finally:
            _kill_process_groups(agent, orphaned_tool, other_rollout, bystander)
            if late.exists() and late.read_text().strip() and _process_alive(int(late.read_text())):
                os.kill(int(late.read_text()), signal.SIGKILL)

    @mark.skipif(not Path("/proc/self/stat").exists(), reason="the stop script reads /proc")
    def test_terminate_command_fails_while_a_process_of_the_run_survives(self, tmp_path: Path) -> None:
        # A child the stop cannot kill (another user's process after sudo, or one in uninterruptible sleep), played
        # by a `kill` wrapper that spares it. Its marked parent dies, so only the record of what was killed keeps the
        # child a target, and the stop must fail rather than confirm.
        marker = f"{app_module.OPENCODE_RUN_MARKER}={uuid4().hex}"
        pids = tmp_path / "pids"
        agent = _spawn_with_run_marker(["sh", "-c", f"env -i sleep 300 & echo $! > {pids}; sleep 301; exit 0"], marker)
        try:
            [child_pid] = _wait_for_pids(pids, 1)
            spare_child = f'kill() {{ [ "$2" = {child_pid} ] || command kill "$@"; }}\n'
            done = subprocess.run(
                ["sh", "-c", spare_child + app_module.terminate_agent_command(marker)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert done.returncode == 1, done.stderr
            agent.wait(timeout=10)  # the marked parent was stopped
            assert _process_alive(child_pid)
        finally:
            _kill_process_groups(agent)  # the spared child is in the agent's process group

    async def test_agent_deadline_stops_the_run_it_launched(self, tmp_path: Path) -> None:
        config = self._create_config()
        config.artifacts_dir = str(tmp_path)
        config.preinstalled_opencode = True
        config.opencode_version = "test"
        client = MagicMock(spec=ServerClient)
        client.global_config_dict = {"observability_enabled": False}
        server = OpenCodeSandboxedAgent(config=config, server_client=client)
        commands: list[str] = []
        envs: dict[str, dict[str, str] | None] = {}

        async def execute(command: str, **kwargs: Any) -> Any:
            commands.append(command)
            envs[command] = kwargs.get("env")
            if "session list" in command:
                return SimpleNamespace(stdout='[{"id":"session"}]', stderr="", return_code=0, error_type=None)
            if "opencode export" in command or "nemo-gym-terminate-agent" in command:
                return SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None)
            if "opencode db" in command:
                return SimpleNamespace(stdout="", stderr="snapshot unavailable", return_code=1, error_type=None)
            return SimpleNamespace(stdout="Shell: bash\npartial", stderr="", return_code=124, error_type="timeout")

        async def download(_remote: str, local: Path) -> None:
            local.write_bytes((Path(__file__).parent / "opencode_export_test_data.json").read_bytes())

        sandbox = MagicMock(
            upload=AsyncMock(), exec=AsyncMock(side_effect=execute), download=AsyncMock(side_effect=download)
        )
        server._sandbox_id_to_sandbox = {"session": sandbox}
        server._create_opencode_config = AsyncMock(return_value={})
        body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}])

        markers = []
        for _attempt in range(2):
            commands.clear()
            request = SimpleNamespace(
                cookies={"sandbox_id": "session"}, session={SESSION_ID_KEY: "session"}, state=SimpleNamespace()
            )
            await server.responses(request, body)
            [launch] = [c for c in commands if "opencode run" in c and "nemo-gym-terminate-agent" not in c]
            [stop] = [c for c in commands if "nemo-gym-terminate-agent" in c]
            [marker] = re.findall(rf"{app_module.OPENCODE_RUN_MARKER}=[0-9a-f]{{32}}", launch)
            assert launch.startswith(f"export {marker} && ")  # everything the command starts inherits it
            assert envs[launch] == dict([marker.split("=", 1)])  # and so does the shell that runs the command
            assert stop == app_module.terminate_agent_command(marker)
            markers.append(marker)
        assert markers[0] != markers[1]  # each attempt stops only its own run

    @mark.parametrize(
        ("return_code", "sandbox_error_type", "expected_error_type"),
        [
            # The sandbox killed the run at its deadline; the export error the killed session left must not hide it.
            (124, "timeout", "timeout"),
            # Without a sandbox-reported error, the export error still classifies the failure.
            (1, None, "APIError"),
        ],
    )
    async def test_sandbox_error_type_outranks_export_terminal_error(
        self, tmp_path: Path, return_code: int, sandbox_error_type: str | None, expected_error_type: str
    ) -> None:
        config = self._create_config()
        config.artifacts_dir = str(tmp_path)
        config.preinstalled_opencode = True
        config.opencode_version = "test"
        client = MagicMock(spec=ServerClient)
        client.global_config_dict = {"observability_enabled": False}
        server = OpenCodeSandboxedAgent(config=config, server_client=client)

        async def execute(command: str, **_kwargs: Any) -> Any:
            if "session list" in command:
                return SimpleNamespace(stdout='[{"id":"session"}]', stderr="", return_code=0, error_type=None)
            if "opencode export" in command:
                return SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None)
            if "nemo-gym-terminate-agent" in command:
                return SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None)
            if "opencode db" in command:
                return SimpleNamespace(stdout="", stderr="snapshot unavailable", return_code=1, error_type=None)
            return SimpleNamespace(
                stdout="Shell: bash\npartial", stderr="", return_code=return_code, error_type=sandbox_error_type
            )

        export = json.loads((Path(__file__).parent / "opencode_export_test_data.json").read_text())
        last_assistant = [m for m in export["messages"] if m["info"].get("role") == "assistant"][-1]
        last_assistant["info"]["error"] = {"name": "APIError", "data": {"message": "request aborted"}}

        async def download(_remote: str, local: Path) -> None:
            local.write_text(json.dumps(export))

        sandbox = MagicMock(
            upload=AsyncMock(), exec=AsyncMock(side_effect=execute), download=AsyncMock(side_effect=download)
        )
        server._sandbox_id_to_sandbox = {"session": sandbox}
        server._create_opencode_config = AsyncMock(return_value={})
        request = SimpleNamespace(
            cookies={"sandbox_id": "session"}, session={SESSION_ID_KEY: "session"}, state=SimpleNamespace()
        )
        body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}])

        await server.responses(request, body)

        run_result = server._sandbox_id_to_run_result["session"]
        assert run_result["opencode_failed"] is True
        assert run_result["opencode_exit_code"] == return_code
        assert run_result["opencode_error_type"] == expected_error_type
        assert run_result["opencode_export_found"] is True


@mark.parametrize(
    ("failure", "error"),
    [
        ("list_exception", "Failed to list OpenCode sessions"),
        ("list_command", "Failed to list OpenCode sessions"),
        ("list_status", "Failed to list OpenCode sessions"),
        ("list_empty", "OpenCode did not return any sessions"),
        ("exception", "Failed to export OpenCode session"),
        ("command", "Failed to export OpenCode session"),
        ("export_status", "Failed to export OpenCode session"),
        ("download", "Failed to download OpenCode export"),
        ("missing", "OpenCode export was not downloaded"),
        ("empty", "OpenCode export .* had no assistant messages or was invalid"),
        ("no_messages", "OpenCode export .* had no assistant messages or was invalid"),
        ("not_dict", "OpenCode export .* had no assistant messages or was invalid"),
        ("user_only", "OpenCode export .* had no assistant messages or was invalid"),
        ("invalid_json", "Failed to read OpenCode export"),
    ],
)
async def test_export_failure_raises_without_a_scored_response(tmp_path, failure, error):
    config = TestOpenCodeSandboxedAgent()._create_config()
    config.artifacts_dir = str(tmp_path)
    config.execution_failure_reward_zero = True
    server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
    sandbox = MagicMock()

    async def execute(command, **kwargs):
        if "session list" in command:
            if failure == "list_exception":
                raise OSError("session listing unavailable")
            return SimpleNamespace(
                stdout="[]" if failure == "list_empty" else '[{"id":"session"}]',
                stderr="list diagnostic",
                return_code=1 if failure == "list_command" else 0,
                error_type="timeout" if failure == "list_status" else None,
            )
        if "opencode export" in command:
            if failure == "exception":
                raise OSError("export unavailable")
            return SimpleNamespace(
                stdout="export output",
                stderr="export diagnostic",
                return_code=1 if failure == "command" else 0,
                error_type="timeout" if failure == "export_status" else None,
            )
        return SimpleNamespace(stdout="Shell: bash\nOpenCode run finished", stderr="", return_code=0, error_type=None)

    sandbox.exec = AsyncMock(side_effect=execute)

    async def download(remote, local):
        if failure == "download":
            local.write_text('{"messages":[')
            raise OSError("export unavailable")
        if failure == "missing":
            return
        local.write_text(
            {
                "empty": "{}",
                "no_messages": '{"info":{}}',
                "not_dict": "[]",
                "user_only": '{"messages":[{"info":{"role":"user"},"parts":[]}]}',
                "invalid_json": "{",
            }[failure]
        )

    sandbox.download = AsyncMock(side_effect=download)
    server._sandbox_id_to_sandbox = {"session": sandbox}
    server._create_opencode_config = AsyncMock(return_value={})
    request = SimpleNamespace(
        cookies={"sandbox_id": "session"}, session={SESSION_ID_KEY: "session"}, state=SimpleNamespace()
    )
    # A prior attempt's file must never be mistaken for the current export.
    (tmp_path / "session").mkdir()
    (tmp_path / "session" / "export.json").write_text('{"messages":[{"info":{"role":"assistant"}}]}')
    body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}])
    with raises(NgFailureEvent, match=error) as caught:
        await server.responses(request, body)
    assert caught.value.boundary == "harness"
    assert caught.value.failure_kind == "agent_route_failed"
    expected_operation = (
        "opencode.session_list"
        if failure.startswith("list_")
        else "opencode.export"
        if failure in {"exception", "command", "export_status"}
        else "opencode.download"
        if failure in {"download", "missing"}
        else "opencode.capture"
    )
    assert caught.value.operation == expected_operation
    if failure in {"list_command", "list_status", "command", "export_status"}:
        reason = caught.value.failure_reason
        assert f"return_code={1 if failure in {'list_command', 'command'} else 0}" in reason
        assert f"error_type={'timeout' if failure.endswith('status') else 'None'}" in reason
        assert ("list diagnostic" if failure.startswith("list_") else "export diagnostic") in reason
        if not failure.startswith("list_"):
            assert "export output" in reason
    if failure in {"list_exception", "exception", "download", "list_empty", "invalid_json"}:
        assert caught.value.__cause__ is not None
    assert server._sandbox_id_to_run_result == {}
    export_path = tmp_path / "session" / "export.json"
    if export_path.exists():
        assert export_path.read_text() in (
            "{}",
            "{",
            '{"info":{}}',
            "[]",
            '{"messages":[{"info":{"role":"user"},"parts":[]}]}',
        )
    if failure == "download":
        assert not export_path.exists()
    if failure.startswith("list_") or failure in ("exception", "command", "export_status"):
        sandbox.download.assert_not_awaited()


async def test_export_failure_prevents_verification_and_stops_sandbox(tmp_path):
    config = TestOpenCodeSandboxedAgent()._create_config()
    config.artifacts_dir = str(tmp_path)
    config.execution_failure_reward_zero = True
    client = MagicMock(spec=ServerClient)
    client.post = AsyncMock(
        return_value=SimpleNamespace(ok=True, cookies={}, json=AsyncMock(return_value={"sandbox_handle": "agent"}))
    )
    server = OpenCodeSandboxedAgent(config=config, server_client=client)
    server._create_opencode_config = AsyncMock(return_value={})

    async def execute(command, **kwargs):
        stdout = '[{"id":"session"}]' if "session list" in command else "Shell: bash\nOpenCode run finished"
        return SimpleNamespace(stdout=stdout, stderr="", return_code=0, error_type=None)

    async def download(remote, local):
        local.write_text("{}")

    sandbox = MagicMock(
        upload=AsyncMock(), exec=AsyncMock(side_effect=execute), download=AsyncMock(side_effect=download)
    )
    sandbox.stop = AsyncMock()
    server._start_sandbox = AsyncMock(return_value=sandbox)
    request = Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "trial"}})
    body = OpenCodeSandboxedAgentRunRequest(responses_create_params={"input": [{"role": "user", "content": "Solve"}]})

    with raises(NgFailureEvent, match="OpenCode export .* had no assistant messages or was invalid"):
        await server.run(request, body)

    assert [call.kwargs["url_path"] for call in client.post.await_args_list] == ["/seed_session"]
    sandbox.stop.assert_awaited_once()
    assert server._sandbox_id_to_run_result == {}
    assert server._sandbox_id_to_sandbox == {}


@mark.parametrize("listed_as", ["search", "company"])
async def test_required_mcp_failure_is_not_exported_or_scored(monkeypatch, listed_as):
    config = TestOpenCodeSandboxedAgent()._create_config()
    config.tool_servers = [ResourcesServerRef(type="resources_servers", name="search")]
    server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))

    async def download(remote: str, local: Path) -> None:
        # The sandbox path carries a prefix the repo file does not: /tmp/nemo-gym-<name> lives
        # beside app.py, /tmp/nemo-gym-plugin-<name> under plugins/. Strip before looking.
        name = Path(remote).name
        base = Path(app_module.__file__).parent
        for prefix, subdir in (("nemo-gym-plugin-", "plugins"), ("nemo-gym-", "")):
            if name.startswith(prefix):
                stem = name[len(prefix) :]
                local.write_bytes((base / subdir / stem if subdir else base / stem).read_bytes())
                return

    sandbox = MagicMock(
        upload=AsyncMock(),
        download=AsyncMock(side_effect=download),
        exec=AsyncMock(
            side_effect=[
                SimpleNamespace(stdout="Shell: /bin/bash", stderr="MCP unavailable", return_code=1, error_type=None),
                SimpleNamespace(stdout="", stderr="", return_code=1, error_type=None),
            ]
        ),
    )
    monkeypatch.setattr(server, "_sandbox_id_to_sandbox", {"": sandbox})
    monkeypatch.setattr(server, "_create_opencode_config", AsyncMock(return_value={}))
    with raises(NgFailureEvent, match="Required Gym MCP"):
        await server.responses(
            request=MagicMock(
                session={SESSION_ID_KEY: "trial"},
                cookies={"sandbox_id": ""},
                path_params={},
                # The tool server `search` lists its endpoint as `listed_as`, which keys its entry.
                state=SimpleNamespace(_ng_opencode_mcp={listed_as: {}}),
            ),
            body=NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}]),
        )
    sandbox.upload.assert_awaited_once_with(
        Path(app_module.__file__).with_name("required-mcp.js"), "/tmp/nemo-gym-required-mcp.js"
    )
    assert sandbox.exec.await_count == 2
    # The required-server check looks for the entry's key.
    required = f"NEMO_GYM_REQUIRED_MCP_SERVERS={shlex.quote(json.dumps([listed_as]))} "
    assert required in sandbox.exec.await_args_list[0].kwargs["command"]
    # The only download is the plugin read-back: no export was pulled for an unscored rollout.
    assert [awaited.args[0] for awaited in sandbox.download.await_args_list] == ["/tmp/nemo-gym-required-mcp.js"]
    assert not server._sandbox_id_to_run_result


async def test_plugin_registration_and_upload_come_from_one_list(monkeypatch):
    """Config-named and policy-driven plugins share one ordered list, one registration, one upload."""
    config = TestOpenCodeSandboxedAgent()._create_config()
    config.opencode_plugins = ["nemo_gym_sentinel.js", "nemo_gym_web_guard.js"]
    config.output_token_policy = "remaining_context"
    config.tool_servers = [ResourcesServerRef(type="resources_servers", name="search")]
    server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
    monkeypatch.setattr(app_module, "sandbox_server_url", lambda _, **kwargs: "http://model.example:8000")
    monkeypatch.setattr(
        OpenCodeSandboxedAgent, "base_url_for_run", MagicMock(return_value="http://model.example:8000")
    )
    request = MagicMock()
    request.json = AsyncMock(return_value={})

    # The sentinel loads ahead of the guards it vouches for, and both prefixes survive unification.
    assert (await server._create_opencode_config(request))["plugin"] == [
        "file:///tmp/nemo-gym-plugin-nemo_gym_sentinel.js",
        "file:///tmp/nemo-gym-plugin-nemo_gym_web_guard.js",
        "file:///tmp/nemo-gym-remaining-context.js",
        "file:///tmp/nemo-gym-required-mcp.js",
    ]
    # What gets registered is exactly what gets uploaded, in the same order.
    assert [f"file://{remote}" for _, remote in server._plugin_uploads()] == (
        await server._create_opencode_config(request)
    )["plugin"]
    assert all(local.is_file() for local, _ in server._plugin_uploads())

    config.opencode_plugins = ["nemo_gym_sentinel.js", "not_a_plugin.js"]
    with raises(FileNotFoundError, match="not_a_plugin.js"):
        server._plugin_uploads()


async def test_unpinned_date_fails_a_finished_capture_run(monkeypatch):
    server = OpenCodeSandboxedAgent(
        config=TestOpenCodeSandboxedAgent()._create_config(), server_client=MagicMock(spec=ServerClient)
    )
    monkeypatch.setattr(server, "_token_id_capture_enabled", lambda: True)
    monkeypatch.setattr(server, "_upload_plugin_verified", AsyncMock())
    sandbox = MagicMock(
        upload=AsyncMock(),
        download=AsyncMock(),
        exec=AsyncMock(
            side_effect=[
                SimpleNamespace(
                    stdout="Shell: /bin/sh\nOpenCode run finished", stderr="", return_code=0, error_type=None
                ),
                SimpleNamespace(stdout="", stderr="", return_code=1, error_type=None),
            ]
        ),
    )
    monkeypatch.setattr(server, "_sandbox_id_to_sandbox", {"": sandbox})
    monkeypatch.setattr(server, "_create_opencode_config", AsyncMock(return_value={}))
    with raises(NgFailureEvent, match="stable-date plugin"):
        await server.responses(
            request=MagicMock(session={SESSION_ID_KEY: "trial"}, cookies={"sandbox_id": ""}, path_params={}),
            body=NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}]),
        )
    assert app_module.STABLE_DATE_MARKER in sandbox.exec.await_args_list[0].kwargs["command"]
    assert sandbox.exec.await_args_list[1].kwargs["command"] == f"test -f {app_module.STABLE_DATE_MARKER}"
    sandbox.download.assert_not_awaited()
    assert not server._sandbox_id_to_run_result


@mark.skipif(shutil.which("node") is None, reason="Node is required for the OpenCode extension")
def test_stable_date_extension():
    result = subprocess.run(
        ["node", "--test", str(Path(__file__).with_name("test_stable_date.mjs"))],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@mark.skipif(shutil.which("node") is None, reason="Node is required for the OpenCode extension")
def test_required_mcp_extension():
    result = subprocess.run(
        ["node", "--test", str(Path(__file__).with_name("test_required_mcp.mjs"))],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@mark.parametrize("stop_reason", ["length", "stop"])
@mark.parametrize("collect_observations", [False, True])
@mark.parametrize("force_zero", [False, True])
async def test_terminal_length_stop_scores_zero_and_preserves_output(
    tmp_path, monkeypatch, stop_reason, collect_observations, force_zero
):
    from fastapi import Request

    from nemo_gym.trajectory import AgentObservationBundle

    config = TestOpenCodeSandboxedAgent()._create_config()
    config.artifacts_dir = str(tmp_path)
    config.preinstalled_opencode = True
    config.execution_failure_reward_zero = force_zero
    client = MagicMock(spec=ServerClient)

    async def post(**kwargs):
        payload = kwargs["json"]
        if kwargs["url_path"] == "/verify":
            score = float(bool(payload["response"]["output"]))
            payload = payload | {"reward": score, "library_reward": score}
        return SimpleNamespace(
            cookies={},
            json=AsyncMock(return_value={}),
            ok=True,
            read=AsyncMock(return_value=json.dumps(payload).encode()),
            raise_for_status=lambda: None,
        )

    client.post = AsyncMock(side_effect=post)
    server = OpenCodeSandboxedAgent(config=config, server_client=client)
    monkeypatch.setattr(server, "_capture_correlation_enabled", lambda: collect_observations)
    sandbox = MagicMock(stop=AsyncMock(), upload=AsyncMock())

    async def execute(command, **kwargs):
        stdout = '[{"id":"session"}]' if "session list" in command else "Shell: bash\nOpenCode run finished"
        return SimpleNamespace(return_code=0, error_type=None, stdout=stdout, stderr="")

    sandbox.exec = AsyncMock(side_effect=execute)
    export = json.loads(Path(__file__).with_name("opencode_export_test_data.json").read_text())
    export["messages"][1]["info"]["finish"] = "length"
    export["messages"][-1]["info"]["finish"] = stop_reason

    async def download(remote, local):
        local.write_text(json.dumps(export))

    sandbox.download = AsyncMock(side_effect=download)
    server._start_sandbox = AsyncMock(return_value=sandbox)
    server._create_opencode_config = AsyncMock(return_value={})
    monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
    monkeypatch.setattr(app_module, "_read_opencode_child_messages", lambda *args: [])
    monkeypatch.setattr(
        app_module,
        "parse_opencode_observations",
        lambda *args, **kwargs: AgentObservationBundle(
            source="opencode", records=[AgentInvocation(invocation_id="rollout", status="completed")]
        ),
    )
    body = OpenCodeSandboxedAgentRunRequest.model_validate(
        {
            "_ng_rollout_id": "rollout" if collect_observations else None,
            "responses_create_params": {"input": [{"role": "user", "content": "Solve"}]},
        }
    )
    request = Request(
        {"type": "http", "method": "POST", "path": "/run", "headers": [], "session": {SESSION_ID_KEY: "trial"}}
    )
    result = await server.run(request, body)
    limited = stop_reason == "length"
    assert result.opencode_failed is limited
    # Only the final assistant message decides it (an earlier length stop does not).
    assert result.opencode_context_limited is limited
    assert result.reward == (0 if limited and force_zero else 1)
    assert result.model_dump()["library_reward"] == result.reward
    assert result.response.output
    assert bool(client.post.await_args.kwargs["json"]["response"]["output"]) is not (limited and force_zero)
    assert (result.response.status == "incomplete") is limited
    if limited:
        assert result.response.incomplete_details.reason == "max_output_tokens"
    if collect_observations:
        invocation = next(r for r in result.ng_agent_observations.records if isinstance(r, AgentInvocation))
        assert invocation.status == ("incomplete" if limited else "completed")
        assert "observation_capture_failed" not in {gap.code for gap in result.ng_agent_observations.gaps}
    export_path = tmp_path / "trial" / "export.json"
    assert Path(result.opencode_results_fpath) == export_path
    assert json.loads(export_path.read_text()) == export
    sandbox.stop.assert_awaited_once()


@mark.skipif(shutil.which("node") is None, reason="Node.js is needed to exercise the OpenCode plugin hooks")
def test_assistant_message_plugin_hooks() -> None:
    subprocess.run(
        [shutil.which("node"), "--test", str(Path(__file__).with_name("assistant_message_header.test.mjs"))],
        check=True,
        timeout=30,
    )


def test_an_unreadable_part_leaves_tool_timing_unknown(tmp_path: Path) -> None:
    """The part may have been a tool call, so the tool history read is not complete."""
    from responses_api_agents.opencode_sandboxed_agent.app import parse_opencode_observations

    db_path = tmp_path / "opencode.db"
    connection = sqlite3.connect(db_path)
    connection.execute("create table session (id text, parent_id text, time_created integer)")
    connection.execute("create table message (id text, session_id text, data text, time_created integer)")
    connection.execute(
        "create table part (id text, message_id text, session_id text, data text, time_created integer)"
    )
    connection.execute("insert into session values ('root', null, 0)")
    connection.execute(
        "insert into message values (?, ?, ?, ?)",
        ("m1", "root", json.dumps({"role": "assistant", "time": {"created": 1, "completed": 3}}), 1),
    )
    connection.execute("insert into part values ('p1', 'm1', 'root', 'not json', 1)")
    connection.commit()
    connection.close()

    bundle = parse_opencode_observations(db_path, "fallback")

    gaps = [(gap.code, gap.detail) for gap in bundle.gaps]
    assert ("agent_artifact_record_unparseable", None) in gaps
    assert ("tool_timing_unavailable", "p1") in gaps


def test_observations_keep_a_reply_think_block_as_answer_text(tmp_path: Path) -> None:
    """This adapter keeps a reply's think block in its conversation, so its trajectory turns must keep it too."""
    from responses_api_agents.opencode_sandboxed_agent.app import parse_opencode_observations

    reply = "<think>try 2 + 2</think>\n\nthe answer is 4"
    db_path = tmp_path / "opencode.db"
    connection = sqlite3.connect(db_path)
    connection.execute("create table session (id text, parent_id text, time_created integer)")
    connection.execute("create table message (id text, session_id text, data text, time_created integer)")
    connection.execute(
        "create table part (id text, message_id text, session_id text, data text, time_created integer)"
    )
    connection.execute("insert into session values ('root', null, 0)")
    connection.execute(
        "insert into message values (?, ?, ?, ?)",
        ("m1", "root", json.dumps({"role": "assistant", "time": {"created": 1, "completed": 3}}), 1),
    )
    for index, part in enumerate([{"type": "step-start"}, {"type": "text", "text": reply}, {"type": "step-finish"}]):
        connection.execute("insert into part values (?, 'm1', 'root', ?, ?)", (f"p{index}", json.dumps(part), index))
    connection.commit()
    connection.close()

    trajectory = TrajectoryRecord(task_id="0", rollout_id="0-0")
    bundle = parse_opencode_observations(
        db_path, "fallback", trajectory, model_ref=ModelServerRef(type="responses_api_models", name="policy")
    )

    [invocation] = [record for record in bundle.records if isinstance(record, AgentInvocation)]
    assert [(item.type, item.content[0].text) for item in invocation.conversation] == [("message", reply)]
    [turn] = trajectory.turns
    assert turn.reasoning_content is None
    assert [part["text"] for item in turn.answer if item["type"] == "message" for part in item["content"]] == [reply]


@mark.parametrize("call_id", ["absent", None, ""], ids=["absent", "null", "empty"])
def test_a_tool_part_without_a_call_id_leaves_tool_timing_unknown(tmp_path: Path, call_id) -> None:
    """The tool ran but has no observation to time, so the tool history read is not complete."""
    from responses_api_agents.opencode_sandboxed_agent.app import parse_opencode_observations

    part = {"type": "tool", "tool": "bash", "state": {"status": "completed", "time": {"start": 1000, "end": 2000}}}
    if call_id != "absent":
        part["callID"] = call_id
    db_path = tmp_path / "opencode.db"
    connection = sqlite3.connect(db_path)
    connection.execute("create table session (id text, parent_id text, time_created integer)")
    connection.execute("create table message (id text, session_id text, data text, time_created integer)")
    connection.execute(
        "create table part (id text, message_id text, session_id text, data text, time_created integer)"
    )
    connection.execute("insert into session values ('root', null, 0)")
    connection.execute(
        "insert into message values (?, ?, ?, ?)",
        ("m1", "root", json.dumps({"role": "assistant", "time": {"created": 1, "completed": 3}}), 1),
    )
    connection.execute("insert into part values ('p1', 'm1', 'root', ?, 1)", (json.dumps(part),))
    connection.commit()
    connection.close()

    bundle = parse_opencode_observations(db_path, "fallback")

    gaps = [(gap.code, gap.detail) for gap in bundle.gaps]
    assert ("tool_call_identity_unavailable", "p1") in gaps
    assert ("tool_timing_unavailable", "p1") in gaps


@mark.parametrize(
    "message_data",
    ["not json", json.dumps({"time": {"created": 1, "completed": 3}})],
    ids=["unreadable-message", "message-without-role"],
)
def test_a_tool_part_left_out_for_its_message_leaves_tool_timing_unknown(tmp_path: Path, message_data: str) -> None:
    """Its tool is known but cannot be placed, so the tool history read is not complete."""
    from responses_api_agents.opencode_sandboxed_agent.app import parse_opencode_observations

    part = {
        "type": "tool",
        "callID": "c1",
        "tool": "bash",
        "state": {"status": "completed", "time": {"start": 1000, "end": 2000}},
    }
    db_path = tmp_path / "opencode.db"
    connection = sqlite3.connect(db_path)
    connection.execute("create table session (id text, parent_id text, time_created integer)")
    connection.execute("create table message (id text, session_id text, data text, time_created integer)")
    connection.execute(
        "create table part (id text, message_id text, session_id text, data text, time_created integer)"
    )
    connection.execute("insert into session values ('root', null, 0)")
    connection.execute("insert into message values ('m1', 'root', ?, 1)", (message_data,))
    connection.execute("insert into part values ('p1', 'm1', 'root', ?, 1)", (json.dumps(part),))
    connection.commit()
    connection.close()

    bundle = parse_opencode_observations(db_path, "fallback")

    assert ("tool_timing_unavailable", "p1") in [(gap.code, gap.detail) for gap in bundle.gaps]


@mark.parametrize("error", [TimeoutError("status read timed out"), OSError("provider unavailable")])
async def test_provider_exec_failure_is_not_substituted_with_a_scored_response(tmp_path, error):
    config = TestOpenCodeSandboxedAgent()._create_config()
    config.artifacts_dir = str(tmp_path)
    config.preinstalled_opencode = True
    server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
    sandbox = MagicMock(exec=AsyncMock(side_effect=error), download=AsyncMock())
    server._sandbox_id_to_sandbox = {"session": sandbox}
    server._create_opencode_config = AsyncMock(return_value={})
    request = SimpleNamespace(
        cookies={"sandbox_id": "session"}, session={SESSION_ID_KEY: "session"}, state=SimpleNamespace()
    )
    body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}])
    from nemo_gym.core import NgFailureEvent

    with raises(NgFailureEvent) as caught:
        await server.responses(request, body)
    # Report the harness operation and retain the provider error as its cause.
    assert caught.value.__cause__ is error
    assert caught.value.failure_kind == "agent_route_failed" and caught.value.operation == "opencode.execute"
    assert caught.value.failure_reason == (
        f"[sandbox phase=agent reason={type(error).__name__} command=opencode_run] "
        f"Harness operation opencode.execute failed: {type(error).__name__}"
    )
    sandbox.exec.assert_awaited_once()
    sandbox.download.assert_not_awaited()
    assert "session" not in server._sandbox_id_to_run_result
    server.server_client.post.assert_not_called()


@mark.parametrize(
    "return_code, error_type",
    [(-1, None), (-1, "UnknownError"), (125, "sandbox"), (125, "pty"), (125, "user_switch_unavailable")],
)
async def test_unconfirmed_exec_result_is_a_typed_provider_failure_and_does_not_grade_a_partial_workspace(
    tmp_path, return_code, error_type
):
    from nemo_gym.agents import AgentOutcomePolicyConfig
    from nemo_gym.core import (
        FailureClass,
        FailureHeader,
        NgFailureEvent,
        OutcomeAction,
        StageOutcomePolicyConfig,
        choose_stage_outcome,
        failure_report_for,
    )
    from nemo_gym.rollouts.rollout_collection import _reply_failure_kind
    from nemo_gym.sandbox import SandboxExecResult, SandboxHandle

    config = TestOpenCodeSandboxedAgent()._create_config()
    config.artifacts_dir = str(tmp_path)
    config.preinstalled_opencode = True
    server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
    sandbox = MagicMock(
        exec=AsyncMock(
            return_value=SandboxExecResult(
                stdout="", stderr="unknown completion", return_code=return_code, error_type=error_type
            )
        ),
        download=AsyncMock(),
    )
    sandbox._handle = SandboxHandle(sandbox_id="box-1", provider_name="opensandbox", raw=None)
    server._sandbox_id_to_sandbox = {"session": sandbox}
    server._create_opencode_config = AsyncMock(return_value={})
    request = SimpleNamespace(
        cookies={"sandbox_id": "session"}, session={SESSION_ID_KEY: "session"}, state=SimpleNamespace()
    )
    body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}])
    with raises(NgFailureEvent) as caught:
        await server.responses(request, body)

    # The route failure only routes: the reply names the sandbox event, which keeps the provider's evidence.
    raised = caught.value
    assert (raised.boundary, raised.failure_kind, raised.operation, raised.stage) == (
        "agent",
        "agent_route_failed",
        "opencode.execute",
        "agent",
    )
    cause = raised.__cause__
    assert isinstance(cause, NgFailureEvent)
    assert (cause.boundary, cause.failure_kind, cause.operation) == (
        "sandbox",
        "provider_command_outcome_unknown",
        "exec",
    )
    reason = f" reason={error_type}" if error_type else ""
    assert cause.failure_reason == (
        f"[sandbox phase=agent provider=opensandbox sandbox=box-1{reason} exit={return_code} command=opencode_run] "
        "Sandbox command outcome cannot be classified"
    )
    assert (cause.details.provider, cause.details.sandbox_id) == ("opensandbox", "box-1")
    assert cause.details.provider_status_reason == error_type
    assert cause.details.exit_code is None  # neither a sentinel nor an error type is an observed process exit

    # The collector types the failed /run row by that cause, not by the routing kind.
    report = failure_report_for(raised)
    assert report.failure_id == raised.event_id and report.events[raised.event_id].cause_id == cause.event_id
    assert _reply_failure_kind(FailureHeader.encode(report)) == "provider_command_outcome_unknown"

    # An environment fault on the agent stage is never the model's: it is evaluation-side and not counted as zero.
    decision = choose_stage_outcome(
        failure_kind=cause.failure_kind, http_status=None, stage="agent", config=StageOutcomePolicyConfig()
    )
    assert decision.attribution == FailureClass.EVALUATION
    assert decision.action != OutcomeAction.COUNT_AS_ZERO
    assert AgentOutcomePolicyConfig().by_failure_kind["provider_command_outcome_unknown"] == OutcomeAction.RETRY

    sandbox.exec.assert_awaited_once()
    sandbox.download.assert_not_awaited()
    server.server_client.post.assert_not_called()


async def test_a_provider_ending_the_agents_sandbox_records_its_code_status_and_sandbox(tmp_path):
    from nemo_gym.core import NgFailureEvent, failure_report_for
    from nemo_gym.sandbox import SandboxHandle

    class SandboxApiException(Exception):
        def __init__(self, message):
            super().__init__(message)
            self.message = message
            self.status_code = 410
            self.error = SimpleNamespace(code="SANDBOX::ENDED", message=message)

    error = SandboxApiException("Sandbox ended (OOMKilled)")
    config = TestOpenCodeSandboxedAgent()._create_config()
    config.artifacts_dir = str(tmp_path)
    config.preinstalled_opencode = True
    server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
    sandbox = MagicMock(exec=AsyncMock(side_effect=error), download=AsyncMock())
    sandbox._handle = SandboxHandle(sandbox_id="box-1", provider_name="opensandbox", raw=None)
    server._sandbox_id_to_sandbox = {"session": sandbox}
    server._create_opencode_config = AsyncMock(return_value={})
    request = SimpleNamespace(
        cookies={"sandbox_id": "session"}, session={SESSION_ID_KEY: "session"}, state=SimpleNamespace()
    )
    body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}])
    with raises(NgFailureEvent) as caught:
        await server.responses(request, body)
    assert caught.value.failure_reason.startswith(
        "[sandbox phase=agent provider=opensandbox sandbox=box-1 reason=SANDBOX::ENDED http=410 command=opencode_run] "
    )
    # The provider's own message still travels beside it, as the event's foreign error.
    own = failure_report_for(caught.value).events[caught.value.event_id]
    assert own.foreign_error.message == "Sandbox ended (OOMKilled)" and own.foreign_error.http_status == 410
    assert own.failure_kind == "agent_route_failed"
    assert own.http_status is None
    assert server._sandbox_id_to_run_result == {}


@mark.parametrize("failure", ["exit", "timeout", "foreign"])
async def test_agent_preflight_failure_is_typed_and_cannot_reach_agent_or_grading(tmp_path, failure):
    config = TestOpenCodeSandboxedAgent()._create_config()
    config.preinstalled_opencode = True
    config.report_agent_sandbox_oom = True
    config.artifacts_dir = str(tmp_path)
    server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
    foreign = OSError("setup connection lost")
    sandbox = MagicMock(upload=AsyncMock(), download=AsyncMock())
    sandbox.exec = AsyncMock(
        side_effect=foreign if failure == "foreign" else None,
        return_value=SimpleNamespace(
            return_code=1 if failure == "exit" else -1,
            error_type="timeout" if failure == "timeout" else None,
            stdout="setup output",
            stderr="setup diagnostic",
        ),
    )
    server._sandbox_id_to_sandbox = {"session": sandbox}
    server._create_opencode_config = AsyncMock(return_value={})
    request = SimpleNamespace(
        cookies={"sandbox_id": "session"}, session={SESSION_ID_KEY: "session"}, state=SimpleNamespace()
    )
    with raises(NgFailureEvent) as caught:
        await server.responses(
            request, NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "Solve"}])
        )
    assert caught.value.boundary == "harness"
    assert caught.value.failure_kind == "agent_route_failed"
    assert caught.value.operation == "opencode.setup"
    assert caught.value.__cause__ is (foreign if failure == "foreign" else None)
    if failure != "foreign":
        assert f"return_code={1 if failure == 'exit' else -1}" in caught.value.failure_reason
        assert f"error_type={'timeout' if failure == 'timeout' else 'None'}" in caught.value.failure_reason
        assert "setup output" in caught.value.failure_reason
        assert "setup diagnostic" in caught.value.failure_reason
    sandbox.exec.assert_awaited_once()
    assert "opencode run" not in sandbox.exec.await_args.kwargs["command"]
    sandbox.download.assert_not_awaited()
    server.server_client.post.assert_not_called()
    assert server._sandbox_id_to_run_result == {}


async def test_ripgrep_queue_shares_the_existing_setup_budget(tmp_path, monkeypatch):
    binary = tmp_path / "rg"
    binary.write_bytes(b"binary")
    config = TestOpenCodeSandboxedAgent()._create_config()
    config.sandbox_timeout = 60
    server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
    server._ripgrep_upload_sem = asyncio.Semaphore(0)
    sandbox = SimpleNamespace(sandbox_id="queued-sandbox", upload=AsyncMock())
    loop = asyncio.get_running_loop()
    real_time = loop.time
    elapsed = 0.0
    with monkeypatch.context() as patch:
        patch.setattr(loop, "time", lambda: real_time() + elapsed)
        task = asyncio.create_task(server._stage_ripgrep(sandbox, binary))
        await asyncio.sleep(0)
        elapsed = 61.0
        with raises(NgFailureEvent, match="setup budget") as caught:
            await asyncio.wait_for(task, timeout=90)
    assert caught.value.boundary == "harness"
    assert caught.value.operation == "opencode.setup"
    assert isinstance(caught.value.__cause__, TimeoutError)
    sandbox.upload.assert_not_awaited()


def _export(last_parts, error=None, finish=None) -> Dict[str, Any]:
    info = {"role": "assistant"}
    if error:
        info["error"] = error
    if finish:
        info["finish"] = finish
    return {
        "messages": [
            {"info": {"role": "user"}, "parts": [{"type": "text", "text": "build it"}]},
            {"info": {"role": "assistant"}, "parts": [{"type": "tool", "tool": "read"}]},
            {"info": info, "parts": last_parts},
        ]
    }


def test_idle_reason_follows_the_programbench_idle_nudge_rule() -> None:
    reason = app_module._idle_reason
    # any stop without a tool call is idle: reasoning only, empty, or text that just stops
    assert reason(_export([{"type": "reasoning", "text": "plan ... from .util"}])) == "idle"
    assert reason(_export([])) == "idle"
    assert reason(_export([{"type": "text", "text": "I'll implement the parser next."}], finish="stop")) == "idle"
    # unless the model says the agreed sentinel
    assert reason(_export([{"type": "text", "text": "All done. TASK_COMPLETE"}]), "TASK_COMPLETE") is None
    assert reason(_export([{"type": "text", "text": "All done. TASK_COMPLETE."}]), "TASK_COMPLETE") is None
    assert reason(_export([{"type": "text", "text": "**TASK_COMPLETE**\n"}]), "TASK_COMPLETE") is None
    # a mention in the middle of a reply is not "done"
    mention = "I will reply with exactly TASK_COMPLETE when I am done. First, the parser."
    assert reason(_export([{"type": "text", "text": mention}]), "TASK_COMPLETE") == "idle"
    # a turn cut off at the output token limit (the 2026-11-02 live case, partial text and all)
    cut = [{"type": "text", "text": "Let me set up a task plan"}, {"type": "step-finish", "reason": "length"}]
    assert reason(_export(cut, finish="length"), "TASK_COMPLETE") == "length"
    assert reason(_export(cut), "TASK_COMPLETE") == "length"
    # not continued: a tool call, an API error, no assistant turn
    assert reason(_export([{"type": "tool", "tool": "bash"}], finish="length")) is None
    assert reason(_export([{"type": "reasoning", "text": "x"}], error={"name": "APIError"})) is None
    assert reason({"messages": []}) is None


class TestIdleNudge:
    TEXT = "Continue working now. If nothing is left to do, reply with exactly TASK_COMPLETE."

    def _server(self, nudges: int) -> Any:
        config = (
            TestOpenCodeSandboxedAgent()
            ._create_config()
            .model_copy(
                update={
                    "idle_nudge": app_module.IdleNudgeConfig(
                        text=self.TEXT, max_nudges=nudges, stop_on_text="TASK_COMPLETE"
                    )
                }
            )
        )
        return OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))

    def _sandbox(self, exports: list, stuck_marker: str = "") -> MagicMock:
        """exec answers by command; each download writes the next session export."""

        async def exec_(command: str, **kwargs: Any) -> SimpleNamespace:
            if "nemo_gym_stuck" in command and "stuck.json" in command:
                return SimpleNamespace(stdout=stuck_marker, stderr="", return_code=0, error_type=None)
            if "session list" in command:
                return SimpleNamespace(stdout='[{"id": "ses_1"}]', stderr="", return_code=0, error_type=None)
            if "opencode export" in command:
                return SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None)
            if "opencode run --session" in command:
                # the plugin receipt a resume prints when its plugins loaded (needed when stuck_detector is on)
                return SimpleNamespace(
                    stdout="working\nOpenCode run finished",
                    stderr="[stuck_detector] loaded",
                    return_code=0,
                    error_type=None,
                )
            raise AssertionError(command)

        remaining = list(exports)

        async def download(remote: str, local: Path) -> None:
            Path(local).write_text(json.dumps(remaining.pop(0)))

        sandbox = MagicMock()
        sandbox.exec = AsyncMock(side_effect=exec_)
        sandbox.download = AsyncMock(side_effect=download)
        return sandbox

    async def _run(
        self, server: Any, sandbox: Any, first: Any, seconds_left: float = 3600, config: str = "{}"
    ) -> tuple:
        return await server._nudge_idle_turns(
            sandbox=sandbox,
            first_result=first,
            config_content=config,
            env_suffix="OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX=1",
            run_flags="--thinking",
            session_env={"XDG_DATA_HOME": "/tmp/x"},
            deadline=app_module.time() + seconds_left,
        )

    FIRST = SimpleNamespace(
        stdout="Shell: /bin/bash\nOpenCode run finished", stderr="", return_code=0, error_type=None
    )

    def _resumes(self, sandbox: Any) -> list:
        return [
            c.kwargs["command"]
            for c in sandbox.exec.await_args_list
            if "opencode run --session" in c.kwargs["command"]
        ]

    async def test_continues_until_the_model_says_task_complete(self) -> None:
        stopped = _export([{"type": "text", "text": "Next I will write the tests."}], finish="stop")
        done = _export([{"type": "text", "text": "TASK_COMPLETE"}], finish="stop")
        sandbox = self._sandbox([stopped, done])
        result, nudges = await self._run(self._server(3), sandbox, self.FIRST)
        assert nudges == 1
        [resume] = self._resumes(sandbox)
        assert "--session ses_1" in resume and shlex.quote(self.TEXT) in resume
        assert f"printf '%s' {shlex.quote(self.TEXT)} |" in resume and " -- " not in resume  # nudge on stdin too
        assert "OPENCODE_CONFIG_CONTENT='{}'" in resume and "--thinking" in resume
        assert "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX=1" in resume
        assert result.stdout.endswith("OpenCode run finished")  # opencode_finished still detected after the resume

    async def test_length_cutoff_gets_the_length_note_first(self) -> None:
        cut = _export([{"type": "text", "text": "Let me set up"}], finish="length")
        done = _export([{"type": "text", "text": "TASK_COMPLETE"}], finish="stop")
        sandbox = self._sandbox([cut, done])
        _, nudges = await self._run(self._server(3), sandbox, self.FIRST)
        assert nudges == 1
        [resume] = self._resumes(sandbox)
        assert shlex.quote(f"{app_module.LENGTH_NOTE}\n{self.TEXT}") in resume

    async def test_stops_at_the_limit_after_an_unclean_exit_and_when_time_is_short(self) -> None:
        idle = _export([{"type": "reasoning", "text": "cut"}])
        _, nudges = await self._run(self._server(2), self._sandbox([idle, idle, idle]), self.FIRST)
        assert nudges == 2
        crashed = SimpleNamespace(stdout="Shell: x\nError: boom", stderr="", return_code=1, error_type=None)
        _, nudges = await self._run(self._server(2), self._sandbox([idle]), crashed)
        assert nudges == 0
        _, nudges = await self._run(self._server(2), self._sandbox([idle]), self.FIRST, seconds_left=30)
        assert nudges == 0

    def _server_with(self, **nudge) -> Any:
        config = (
            TestOpenCodeSandboxedAgent()
            ._create_config()
            .model_copy(
                update={
                    "idle_nudge": app_module.IdleNudgeConfig(text=self.TEXT, stop_on_text="TASK_COMPLETE", **nudge)
                }
            )
        )
        return OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))

    @staticmethod
    def _with_steps(export: Dict[str, Any], steps: int) -> Dict[str, Any]:
        msgs = [{"info": {"role": "assistant"}, "parts": [{"type": "step-finish"}]} for _ in range(steps)]
        return {"messages": msgs + export["messages"]}

    async def test_step_cap_is_one_budget_across_resumes(self) -> None:
        # OpenHands' max_iterations: the session used 120 of 500 steps, so the resume may take 380 more
        idle = self._with_steps(_export([{"type": "reasoning", "text": "x"}]), 119)  # +1 step-finish-free last turn
        done = _export([{"type": "text", "text": "TASK_COMPLETE"}])
        sandbox = self._sandbox([idle, done])
        config = json.dumps({"agent": {"build": {"steps": 500}}, "permission": {"*": "allow"}})
        _, nudges = await self._run(self._server_with(max_nudges=100), sandbox, self.FIRST, config=config)
        assert nudges == 1
        [resume] = self._resumes(sandbox)
        sent = json.loads(shlex.split(resume.split("OPENCODE_CONFIG_CONTENT=", 1)[1])[0])
        assert sent["agent"]["build"]["steps"] == 500 - 119 and sent["permission"] == {"*": "allow"}

    async def test_no_resume_once_the_step_budget_is_spent(self) -> None:
        idle = self._with_steps(_export([{"type": "reasoning", "text": "x"}]), 500)
        sandbox = self._sandbox([idle])
        config = json.dumps({"agent": {"build": {"steps": 500}}})
        _, nudges = await self._run(self._server_with(max_nudges=100), sandbox, self.FIRST, config=config)
        assert nudges == 0 and self._resumes(sandbox) == []

    async def test_length_note_off_sends_the_text_alone(self) -> None:
        cut = _export([{"type": "text", "text": "Let me"}], finish="length")
        done = _export([{"type": "text", "text": "TASK_COMPLETE"}])
        sandbox = self._sandbox([cut, done])
        _, nudges = await self._run(self._server_with(length_note=False), sandbox, self.FIRST)
        [resume] = self._resumes(sandbox)
        assert nudges == 1 and app_module.LENGTH_NOTE not in resume and shlex.quote(self.TEXT) in resume

    # OpenHands' StuckDetector: the plugin's marker, and the monologue check made here
    def _stuck_server(self) -> Any:
        server = self._server_with(max_nudges=100)
        server.config = server.config.model_copy(update={"stuck_detector": True})
        return server

    async def test_no_nudge_after_the_plugin_ended_a_stuck_run(self) -> None:
        idle = _export([{"type": "text", "text": "hm"}])
        sandbox = self._sandbox([idle], stuck_marker='{"scenario": "repeating_action_observation"}\n')
        result, nudges = await self._run(self._stuck_server(), sandbox, self.FIRST)
        assert nudges == 0 and self._resumes(sandbox) == [] and result.stuck == "repeating_action_observation"

    async def test_monologue_ends_the_session(self) -> None:
        def said(*texts: str) -> Dict[str, Any]:
            msgs = [{"info": {"role": "user"}, "parts": [{"type": "text", "text": "build it"}]}]
            for t in texts:
                msgs.append(
                    {
                        "info": {"role": "assistant"},
                        "parts": [{"type": "step-start"}, {"type": "text", "text": t}, {"type": "step-finish"}],
                    }
                )
                msgs.append({"info": {"role": "user"}, "parts": [{"type": "text", "text": "continue"}]})
            return {"messages": msgs[:-1]}

        sandbox = self._sandbox([said("done"), said("done", "done"), said("done", "done", "done")])
        result, nudges = await self._run(self._stuck_server(), sandbox, self.FIRST)
        assert nudges == 2 and result.stuck == "monologue"


def _step(*parts: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"type": "step-start"}, *parts, {"type": "step-finish"}]


def test_monologue_stuck_follows_openhands() -> None:
    text = lambda t: {"type": "text", "text": t}  # noqa: E731
    tool = {"type": "tool", "tool": "bash"}
    user = {"info": {"role": "user"}, "parts": [text("continue")]}
    agent = lambda *steps: {"info": {"role": "assistant"}, "parts": [p for s in steps for p in s]}  # noqa: E731
    same = {"messages": [agent(_step(text("ok"))), user, agent(_step(text("ok"))), user, agent(_step(text("ok")))]}
    assert app_module._monologue_stuck(same)
    differ = {"messages": [agent(_step(text("ok"))), user, agent(_step(text("ok!"))), user, agent(_step(text("ok")))]}
    assert not app_module._monologue_stuck(differ)
    # a tool call between them is an observation: not a monologue
    worked = {
        "messages": [
            agent(_step(text("ok"))),
            user,
            agent(_step(text("x"), tool), _step(text("ok"))),
            user,
            agent(_step(text("ok"))),
        ]
    }
    assert not app_module._monologue_stuck(worked)
    assert not app_module._monologue_stuck({"messages": [agent(_step(text("ok"))), user, agent(_step(text("ok")))]})


def test_stuck_detector_plugin_scenarios() -> None:
    node = shutil.which("node")
    if node is None:
        skip("node not installed")
    here = Path(__file__).parent
    out = subprocess.run(
        [node, str(here / "stuck_detector_check.mjs")], capture_output=True, text=True, cwd=here, timeout=60
    )
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def _session(sid: str, tokens: List[int], children: List[str]) -> Dict[str, Any]:
    """An export whose assistant messages used `tokens` input tokens each and whose task calls started `children`."""
    msgs: List[Dict[str, Any]] = [{"info": {"role": "user"}, "parts": [{"type": "text", "text": "go"}]}]
    for n in tokens:
        msgs.append(
            {
                "info": {
                    "role": "assistant",
                    "tokens": {"input": n, "output": 1, "reasoning": 0, "cache": {"read": 2, "write": 0}},
                },
                "parts": [{"type": "text", "text": "ok"}],
            }
        )
    for child in children:
        msgs.append(
            {
                "info": {"role": "assistant"},
                "parts": [
                    {
                        "type": "tool",
                        "tool": "task",
                        "callID": f"call_{child}",
                        "state": {
                            "status": "completed",
                            "input": {"prompt": "x"},
                            "metadata": {"sessionId": child},
                            "output": f'<task id="{child}" state="completed">done</task>',
                        },
                    }
                ],
            }
        )
    return {"info": {"id": sid}, "messages": msgs}


def _run_world(tmp_path: Path, monkeypatch: MonkeyPatch, run_reply: Any, *, stuck_detector: bool = False):
    """A rollout whose `opencode run` is answered by `run_reply(command)` (an awaitable, a result or an exception);
    the session list, export and download steps work, so a run that is accepted completes."""
    commands: List[str] = []
    written: Dict[str, str] = {}

    async def exec_(command: str, **kwargs: Any) -> SimpleNamespace:
        commands.append(command)
        ok = lambda out="": SimpleNamespace(stdout=out, stderr="", return_code=0, error_type=None)  # noqa: E731
        if "opencode run" in command:
            reply = run_reply(command)
            if asyncio.iscoroutine(reply):
                reply = await reply
            if isinstance(reply, BaseException):
                raise reply
            return reply
        if "session list" in command:
            return ok('[{"id": "ses_main"}]')
        if "opencode export" in command:
            written[command.rsplit("> ", 1)[1].strip()] = json.dumps(_session("ses_main", [10], []))
        return ok()

    async def download(remote: str, local: Path) -> None:
        Path(local).write_text(written[remote])

    sandbox = MagicMock()
    sandbox.exec = AsyncMock(side_effect=exec_)
    sandbox.download = AsyncMock(side_effect=download)
    config = (
        TestOpenCodeSandboxedAgent()
        ._create_config()
        .model_copy(update={"artifacts_dir": str(tmp_path), "sandbox_timeout": 60, "stuck_detector": stuck_detector})
    )
    server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
    monkeypatch.setattr(server, "_sandbox_id_to_sandbox", {"": sandbox})
    monkeypatch.setattr(server, "_create_opencode_config", AsyncMock(return_value=dict()))
    request = MagicMock(session={SESSION_ID_KEY: "s1"}, cookies={"sandbox_id": ""}, path_params={"rollout_id": "r"})
    body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "hello"}])
    return server, request, body, commands


def _finished_run(extra_stderr: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        stdout="Shell: /bin/sh\nOpenCode run finished\n", stderr=extra_stderr, return_code=0, error_type=None
    )


@mark.parametrize("receipt", [True, False])
async def test_an_enabled_stuck_detector_must_show_its_receipt(
    tmp_path: Path, monkeypatch: MonkeyPatch, receipt: bool
) -> None:
    run = _finished_run("[stuck_detector] loaded\n" if receipt else "")
    server, request, body, _commands = _run_world(tmp_path, monkeypatch, lambda command: run, stuck_detector=True)

    if receipt:
        await asyncio.wait_for(server.responses(request=request, body=body), timeout=10)
        assert server._sandbox_id_to_run_result[""]["opencode_failed"] is False
    else:
        with raises(NgFailureEvent) as caught:
            await asyncio.wait_for(server.responses(request=request, body=body), timeout=10)
        assert caught.value.operation == "opencode.plugin"
        assert server._sandbox_id_to_run_result == {}


async def test_a_disabled_stuck_detector_needs_no_receipt(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    server, request, body, _commands = _run_world(tmp_path, monkeypatch, lambda command: _finished_run())

    await asyncio.wait_for(server.responses(request=request, body=body), timeout=10)

    assert server._sandbox_id_to_run_result[""]["opencode_failed"] is False


async def test_finish_instruction_is_appended_to_the_first_prompt(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """idle_nudge.finish_instruction reaches the first `opencode run` after the task prompt; without it, the prompt is
    sent as is."""
    for instruction in ("Reply with exactly TASK_COMPLETE when done.", None):
        commands: List[str] = []
        written: Dict[str, str] = {}

        async def exec_(command: str, **kwargs: Any) -> SimpleNamespace:
            commands.append(command)
            ok = lambda out="": SimpleNamespace(stdout=out, stderr="", return_code=0, error_type=None)  # noqa: E731
            if "session list" in command:
                return ok('[{"id": "ses_main"}]')
            if "opencode export" in command:
                written[command.rsplit("> ", 1)[1].strip()] = json.dumps(_session("ses_main", [10], []))
                return ok()
            return ok("Shell: /bin/bash\nOpenCode run finished")

        async def download(remote: str, local: Path) -> None:
            Path(local).write_text(written[remote])

        sandbox = MagicMock()
        sandbox.exec = AsyncMock(side_effect=exec_)
        sandbox.download = AsyncMock(side_effect=download)
        nudge = app_module.IdleNudgeConfig(text="go on", stop_on_text="TASK_COMPLETE", finish_instruction=instruction)
        config = (
            TestOpenCodeSandboxedAgent()
            ._create_config()
            .model_copy(update={"artifacts_dir": str(tmp_path), "idle_nudge": nudge, "opencode_query_via_stdin": True})
        )
        server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
        monkeypatch.setattr(server, "_sandbox_id_to_sandbox", {"": sandbox})
        monkeypatch.setattr(server, "_create_opencode_config", AsyncMock(return_value=dict()))
        await server.responses(
            request=MagicMock(
                session={SESSION_ID_KEY: "s1"}, cookies={"sandbox_id": ""}, path_params={"rollout_id": "r"}
            ),
            body=NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "build it"}]),
        )
        [first] = [c for c in commands if "opencode run --title" in c]
        expected = "build it\n\n" + instruction if instruction else "build it"
        assert shlex.quote(expected) in first
        # on stdin, not as an argument: OpenCode would wrap an argument containing a space in literal double quotes
        assert f"printf '%s' {shlex.quote(expected)} |" in first and " -- " not in first


def _resume_world(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    resume_error: BaseException | None = None,
    *,
    check_error: BaseException | None = None,
    check_result: SimpleNamespace | None = None,
    export_result: SimpleNamespace | None = None,
    resume_reply: SimpleNamespace | None = None,
    **config_update: Any,
):
    """A server with idle_nudge, opencode_env and a required tool server, and a sandbox that stops idle once.
    `check_error` fails the idle check's `session list` by raising, `check_result` and `export_result` by returning
    that result (as most providers report a failure); `resume_reply` is the resume exec's result."""
    commands: List[str] = []
    written: Dict[str, str] = {}
    checks = [
        _export([{"type": "text", "text": "Next I will write the tests."}], finish="stop"),
        _export([{"type": "text", "text": "TASK_COMPLETE"}], finish="stop"),
    ]

    async def exec_(command: str, **kwargs: Any) -> SimpleNamespace:
        commands.append(command)
        ok = lambda out="": SimpleNamespace(stdout=out, stderr="", return_code=0, error_type=None)  # noqa: E731
        if "session list" in command:
            first = not any("session list" in earlier for earlier in commands[:-1])
            if check_error is not None and first:
                raise check_error
            if check_result is not None and first:
                return check_result
            return ok('[{"id": "ses_main"}]')
        if "opencode export" in command:
            remote = command.rsplit("> ", 1)[1].strip()
            if export_result is not None and "idle_check" in remote:
                return export_result
            written[remote] = json.dumps(checks.pop(0) if "idle_check" in remote else _session("ses_main", [10], []))
            return ok()
        if "opencode run --session" in command and resume_error is not None:
            raise resume_error
        if "opencode run --session" in command and resume_reply is not None:
            return resume_reply
        receipt = "[stuck_detector] loaded" if config_update.get("stuck_detector") else ""
        return SimpleNamespace(
            stdout="Shell: /bin/bash\nOpenCode run finished", stderr=receipt, return_code=0, error_type=None
        )

    uploaded: Dict[str, bytes] = {}

    async def upload(local: Path, remote: str) -> None:
        uploaded[remote] = Path(local).read_bytes()  # the plugin uploads are read back and compared

    async def download(remote: str, local: Path) -> None:
        if remote in uploaded:
            Path(local).write_bytes(uploaded[remote])
        else:
            Path(local).write_text(written[remote])

    sandbox = MagicMock()
    sandbox.exec = AsyncMock(side_effect=exec_)
    sandbox.upload = AsyncMock(side_effect=upload)
    sandbox.download = AsyncMock(side_effect=download)
    config = (
        TestOpenCodeSandboxedAgent()
        ._create_config()
        .model_copy(
            update={
                "artifacts_dir": str(tmp_path),
                "sandbox_timeout": 3600,  # a nudge needs a minute of budget left
                "idle_nudge": app_module.IdleNudgeConfig(text="go on", stop_on_text="TASK_COMPLETE"),
                "opencode_env": {"SEARCH_KEY": "a b"},
                "tool_servers": [ResourcesServerRef(type="resources_servers", name="tools")],
                **config_update,
            }
        )
    )
    server = OpenCodeSandboxedAgent(config=config, server_client=MagicMock(spec=ServerClient))
    monkeypatch.setattr(server, "_sandbox_id_to_sandbox", {"": sandbox})
    monkeypatch.setattr(server, "_create_opencode_config", AsyncMock(return_value=dict()))
    request = MagicMock(session={SESSION_ID_KEY: "s1"}, cookies={"sandbox_id": ""}, path_params={"rollout_id": "r"})
    # The required-MCP list comes from the servers seeded for this episode (#6611).
    request.state = SimpleNamespace(_ng_opencode_mcp={"company": {}})  # advertised under another name
    body = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "build it"}])
    return server, request, body, commands


async def test_resume_runs_with_the_environment_of_the_first_launch(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    server, request, body, commands = _resume_world(tmp_path, monkeypatch)

    await server.responses(request=request, body=body)

    [first] = [c for c in commands if "opencode run --title" in c]
    [resume] = [c for c in commands if "opencode run --session" in c]
    shared = (
        "SEARCH_KEY='a b'",  # opencode_env
        "NEMO_GYM_REQUIRED_MCP_SERVERS='[\"company\"]'",  # the advertised name, not the config's
        "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX=1000000000",
    )
    for value in shared:
        assert value in first, value
        assert value in resume, value
    # the default command line is unchanged: no proxy unset, no new data dirs
    for command in (first, resume):
        assert "unset HTTP_PROXY" not in command and "XDG_" not in command and "setsid" not in command


async def test_the_data_home_reaches_both_launches_and_every_session_command(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    server, request, body, commands = _resume_world(tmp_path, monkeypatch, opencode_data_home_in_tmp=True)
    envs: list = []
    original = server._sandbox_id_to_sandbox[""].exec.side_effect

    async def recording_exec(command: str, **kwargs: Any) -> SimpleNamespace:
        if "session list" in command or "opencode export" in command:
            envs.append(kwargs.get("env"))
        return await original(command, **kwargs)

    server._sandbox_id_to_sandbox[""].exec.side_effect = recording_exec

    await server.responses(request=request, body=body)

    [first] = [c for c in commands if "opencode run --title" in c]
    [resume] = [c for c in commands if "opencode run --session" in c]
    data_home = re.search(r"XDG_DATA_HOME=(\S+)", first).group(1)
    assert f"XDG_DATA_HOME={data_home}" in resume
    assert envs and all(env and env["XDG_DATA_HOME"] == data_home for env in envs)  # every list and export


async def test_the_stuck_plugin_is_written_and_registered_for_the_first_launch(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    server, request, body, commands = _resume_world(tmp_path, monkeypatch, stuck_detector=True)
    original = server._sandbox_id_to_sandbox[""].exec.side_effect

    async def with_receipts(command: str, **kwargs: Any) -> SimpleNamespace:
        result = await original(command, **kwargs)
        if "opencode run" in command:
            result = SimpleNamespace(
                stdout=result.stdout, stderr="[stuck_detector] loaded\n", return_code=0, error_type=None
            )
        return result

    server._sandbox_id_to_sandbox[""].exec.side_effect = with_receipts

    await server.responses(request=request, body=body)

    [setup] = [c for c in commands if "stuck_detector.mjs" in c and "base64 -d" in c]
    [first] = [c for c in commands if "opencode run --title" in c]
    plugin_dir = re.search(r"base64 -d > (/tmp/nemo_gym_stuck/[0-9a-f]{32})/stuck_detector\.mjs", setup).group(1)
    assert f"file://{plugin_dir}/stuck_detector.mjs" in first  # in OPENCODE_CONFIG_CONTENT, per rollout


async def test_the_proxy_variables_are_dropped_only_when_asked(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    server, request, body, commands = _resume_world(tmp_path, monkeypatch, opencode_unset_proxy_env=True)

    await server.responses(request=request, body=body)

    [first] = [c for c in commands if "opencode run --title" in c]
    [resume] = [c for c in commands if "opencode run --session" in c]
    for command in (first, resume):
        assert "unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy" in command


@mark.parametrize(
    ("reply", "operation"),
    [
        (SimpleNamespace(stdout="", stderr="", return_code=0, error_type=None), "opencode.capture"),
        (
            SimpleNamespace(stdout="Shell: sh\nOpenCode run finished\n", stderr="", return_code=0, error_type=None),
            "opencode.plugin",
        ),
    ],
    ids=["silent_resume_is_not_a_finish", "resume_without_the_plugin_receipt"],
)
async def test_a_resume_is_accepted_on_its_own_output_not_the_first_launchs(
    tmp_path: Path, monkeypatch: MonkeyPatch, reply: SimpleNamespace, operation: str
) -> None:
    server, request, body, commands = _resume_world(tmp_path, monkeypatch, resume_reply=reply, stuck_detector=True)

    with raises(NgFailureEvent) as caught:
        await server.responses(request=request, body=body)

    assert caught.value.operation == operation
    assert server._sandbox_id_to_run_result == {}  # ungraded, not graded on the first run's markers


async def test_a_typed_provider_failure_in_the_idle_check_is_not_graded_as_a_clean_finish(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    failure = sandbox_unavailable("provider down")
    server, request, body, commands = _resume_world(tmp_path, monkeypatch, check_error=failure)

    with raises(NgFailureEvent) as caught:
        await server.responses(request=request, body=body)

    assert caught.value is failure
    assert server._sandbox_id_to_run_result == {}


@mark.parametrize("step", ["session_list", "export"])
async def test_a_provider_failure_returned_by_the_idle_check_is_not_graded_as_a_clean_finish(
    tmp_path: Path, monkeypatch: MonkeyPatch, step: str
) -> None:
    """Most providers return a failed exec as a result with error_type set, rather than raising it."""
    failed = SimpleNamespace(stdout="", stderr="provider gone", return_code=-1, error_type="sandbox")
    fields = {"check_result": failed} if step == "session_list" else {"export_result": failed}
    server, request, body, commands = _resume_world(tmp_path, monkeypatch, **fields)

    with raises(NgFailureEvent) as caught:
        await server.responses(request=request, body=body)

    assert caught.value.operation == f"opencode.{step}"
    assert not any("opencode run --session" in c for c in commands)
    assert server._sandbox_id_to_run_result == {}


@mark.parametrize(
    "reply",
    [
        SimpleNamespace(stdout="working", stderr="", return_code=1, error_type=None),
        SimpleNamespace(stdout="working", stderr="", return_code=124, error_type="timeout"),
    ],
    ids=["non_zero_exit", "deadline"],
)
async def test_every_resume_that_ran_must_show_the_plugin_receipt(
    tmp_path: Path, monkeypatch: MonkeyPatch, reply: SimpleNamespace
) -> None:
    """As on the first launch: a resume without the receipt is not graded on the first launch's."""
    server, request, body, commands = _resume_world(tmp_path, monkeypatch, resume_reply=reply, stuck_detector=True)

    with raises(NgFailureEvent) as caught:
        await server.responses(request=request, body=body)

    assert caught.value.operation == "opencode.plugin"


async def test_a_run_whose_last_resume_failed_is_not_reported_finished(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    reply = SimpleNamespace(stdout="working", stderr="", return_code=1, error_type=None)
    server, request, body, commands = _resume_world(tmp_path, monkeypatch, resume_reply=reply)

    await server.responses(request=request, body=body)

    row = server._sandbox_id_to_run_result[""]
    assert row["opencode_finished"] is False  # the first launch finished; the last exec did not


@mark.parametrize(
    "error",
    [sandbox_unavailable("provider down"), OSError("connection reset")],
    ids=["typed_provider_failure", "oserror"],
)
async def test_a_failed_resume_is_an_attributed_failure_not_a_short_attempt(
    tmp_path: Path, monkeypatch: MonkeyPatch, error: BaseException
) -> None:
    server, request, body, commands = _resume_world(tmp_path, monkeypatch, resume_error=error)

    with raises(NgFailureEvent) as caught:
        await server.responses(request=request, body=body)

    if isinstance(error, NgFailureEvent):
        assert caught.value is error
    else:
        assert caught.value.operation == "opencode.execute" and caught.value.__cause__ is error
    assert "opencode run --session" in commands[-1]  # nothing ran after the failed resume
    assert server._sandbox_id_to_run_result == {}  # no row was recorded, so there is nothing to send to /verify


async def test_concurrent_rollouts_do_not_share_the_stuck_marker_or_the_idle_check_file(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Sandboxes can share /tmp, so each rollout keeps its own marker directory and idle-check file."""
    paths = []
    for run in ("a", "b"):
        server, request, body, commands = _resume_world(tmp_path / run, monkeypatch, stuck_detector=True)
        await server.responses(request=request, body=body)
        [setup] = [c for c in commands if "base64 -d > " in c]
        stuck_dir = re.search(r"base64 -d > (\S+)/stuck_detector\.mjs", setup).group(1)
        idle_check = re.search(r"> '?(/tmp/opencode_idle_check-[0-9a-f]+\.json)", " ".join(commands)).group(1)
        assert any(f"cat {stuck_dir}/stuck.json" in c for c in commands)  # the marker is read where it was written
        paths.append((stuck_dir, idle_check))
    assert paths[0][0] != paths[1][0] and paths[0][1] != paths[1][1]


async def test_a_resume_is_not_started_when_the_idle_check_used_up_the_time(monkeypatch: MonkeyPatch) -> None:
    nudge = TestIdleNudge()
    sandbox = nudge._sandbox([_export([{"type": "reasoning", "text": "cut"}])])
    clock = {"now": 1000.0}
    monkeypatch.setattr(app_module, "time", lambda: clock["now"])
    inner = sandbox.exec.side_effect

    async def slow_check(command: str, **kwargs: Any) -> SimpleNamespace:
        if "session list" in command:
            clock["now"] += 50  # 100 s left before the check, 50 s after it
        return await inner(command, **kwargs)

    sandbox.exec = AsyncMock(side_effect=slow_check)

    result, nudges = await nudge._run(nudge._server(1), sandbox, nudge.FIRST, seconds_left=100)

    assert nudges == 0 and nudge._resumes(sandbox) == []


async def test_a_resume_that_times_out_keeps_its_partial_work_path() -> None:
    nudge = TestIdleNudge()
    sandbox = nudge._sandbox([_export([{"type": "reasoning", "text": "cut"}])])
    inner = sandbox.exec.side_effect

    async def exec_(command: str, **kwargs: Any) -> SimpleNamespace:
        if "opencode run --session" in command:
            return SimpleNamespace(stdout="", stderr="", return_code=124, error_type="timeout")
        return await inner(command, **kwargs)

    sandbox.exec = AsyncMock(side_effect=exec_)

    result, nudges = await nudge._run(nudge._server(1), sandbox, nudge.FIRST)

    assert nudges == 1 and result.error_type == "timeout"  # returned as a result, not raised


class TestOpenCodeRuntimeConfig:
    """The shipped nl2repobench preset carries no private runtime, and offline setups fail at startup without one."""

    def _config(self, **updates: Any) -> OpenCodeSandboxedAgentConfig:
        return TestOpenCodeSandboxedAgent()._create_config().model_copy(update=updates, deep=True)

    def _build(self, **fields: Any) -> OpenCodeSandboxedAgentConfig:
        base = TestOpenCodeSandboxedAgent()._create_config().model_dump()
        return OpenCodeSandboxedAgentConfig.model_validate(base | fields)

    def test_offline_setup_without_a_runtime_fails_at_startup(self) -> None:
        with raises(ValueError, match="no OpenCode runtime is configured"):
            self._build(require_opencode_runtime=True)
        with raises(ValueError, match="no OpenCode runtime is configured"):
            self._build(require_opencode_runtime=True, remote_opencode_binary_path="/opt/opencode")  # script missing

    @mark.parametrize(
        "fields",
        [
            {"preinstalled_opencode": True},
            {"remote_opencode_install_script_path": "/opt/install.sh", "remote_opencode_binary_path": "/opt/opencode"},
        ],
    )
    def test_a_configured_runtime_satisfies_the_requirement(self, fields: dict) -> None:
        assert self._build(require_opencode_runtime=True, **fields).require_opencode_runtime is True

    def test_the_default_still_allows_the_installer_download_and_cached_runtimes(self) -> None:
        assert self._build().require_opencode_runtime is False
        cached = self._build(
            remote_opencode_install_script_path="/mnt/cache/install.sh",
            remote_opencode_binary_path="/mnt/cache/opencode",
        )
        assert cached.remote_opencode_binary_path == "/mnt/cache/opencode"


@mark.parametrize("signal_death", [False, True])
@mark.parametrize("plugins", [False, True])
@mark.parametrize("force_zero", [False, True])
async def test_agent_deadline_without_output_is_graded_once_and_scores_zero_when_configured(
    tmp_path, monkeypatch, force_zero, plugins, signal_death
):
    from fastapi import Request

    config = TestOpenCodeSandboxedAgent()._create_config()
    config.artifacts_dir = str(tmp_path)
    config.preinstalled_opencode = True
    config.execution_failure_reward_zero = force_zero
    if plugins:
        config.opencode_plugins = ["nemo_gym_sentinel.js"]
    client = MagicMock(spec=ServerClient)

    async def post(**kwargs):
        payload = kwargs["json"]
        if kwargs["url_path"] == "/verify":
            score = float(bool(payload["response"]["output"]))
            payload = payload | {"reward": score, "library_reward": score}
        return SimpleNamespace(
            cookies={},
            json=AsyncMock(return_value={}),
            ok=True,
            read=AsyncMock(return_value=json.dumps(payload).encode()),
            raise_for_status=lambda: None,
        )

    client.post = AsyncMock(side_effect=post)
    server = OpenCodeSandboxedAgent(config=config, server_client=client)
    sandbox = MagicMock(stop=AsyncMock(), upload=AsyncMock())
    agent_runs = []
    order = []
    clock = [0.0]
    monkeypatch.setattr(app_module, "monotonic", lambda: clock[0])

    async def execute(command, **kwargs):
        if "nemo-gym-terminate-agent" in command:
            order.append("terminate")
        if "session list" in command:
            order.append("export")
            return SimpleNamespace(return_code=0, error_type=None, stdout='[{"id":"session"}]', stderr="")
        if "opencode run" in command:
            agent_runs.append(command)
            clock[0] += config.sandbox_timeout + 30
            if signal_death:
                # The provider's own backstop timer ended the command: a signal death with no error type, after
                # the whole time limit has passed.
                return SimpleNamespace(return_code=-1, error_type=None, stdout="Shell: bash\npartial", stderr="")
            # The provider reports the deadline but returns no output for the killed command.
            return SimpleNamespace(return_code=124, error_type="timeout", stdout=None, stderr="")
        return SimpleNamespace(return_code=0, error_type=None, stdout="", stderr="")

    sandbox.exec = AsyncMock(side_effect=execute)
    export = json.loads(Path(__file__).with_name("opencode_export_test_data.json").read_text())

    async def download(remote, local):
        local.write_text(json.dumps(export))

    sandbox.download = AsyncMock(side_effect=download)
    server._start_sandbox = AsyncMock(return_value=sandbox)
    server._create_opencode_config = AsyncMock(return_value={})
    server._upload_plugin_verified = AsyncMock()
    monkeypatch.setattr(app_module, "raise_for_status", AsyncMock())
    monkeypatch.setattr(app_module, "_read_opencode_child_messages", lambda *args: [])
    body = OpenCodeSandboxedAgentRunRequest.model_validate(
        {"responses_create_params": {"input": [{"role": "user", "content": "Solve"}]}}
    )
    request = Request(
        {"type": "http", "method": "POST", "path": "/run", "headers": [], "session": {SESSION_ID_KEY: "trial"}}
    )

    if plugins:
        # A session export proves assistant activity, not that the configured plugins loaded.
        with raises(RuntimeError, match="plugins did not load"):
            await server.run(request, body)
        assert "/verify" not in [call.kwargs["url_path"] for call in client.post.await_args_list]
        sandbox.stop.assert_awaited_once()
        return

    result = await server.run(request, body)

    assert order.index("terminate") < order.index("export")
    assert len(agent_runs) == 1
    assert result.opencode_failed is True
    assert result.opencode_error_type == "timeout"
    assert result.reward == (0 if force_zero else 1)
