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
import os
import re
import signal
import sys
import threading
from pathlib import Path
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import psutil
import pytest
import yaml
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    ModelCallSampling,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseOutputMessage,
    encode_model_sampling,
    model_sampling_context,
)
from nemo_gym.trajectory import AgentInvocation, ObservationGap
from responses_api_agents.openclaw_agent.app import (
    OpenClawAgent,
    OpenClawAgentConfig,
    OpenClawAgentRunRequest,
    ResourcesServerRef,
    _decode_last_json_dict_suffix,
    _extract_instruction,
    _text_from_openclaw_payloads,
    openclaw_session_conversation,
    parse_openclaw_output,
    parse_openclaw_session,
    parse_openclaw_session_events,
    parse_openclaw_session_items,
)


@pytest.fixture(autouse=True)
def no_host_install():
    with patch("responses_api_agents.openclaw_agent.app.ensure_openclaw"):
        yield


class _FakeResponse:
    ok = True

    def __init__(self, payload: dict, cookies: dict | None = None) -> None:
        self.payload = payload
        self.cookies = cookies or {}

    async def read(self) -> bytes:
        return json.dumps(self.payload).encode()


def _invocations(bundle):
    return [record for record in bundle.records if isinstance(record, AgentInvocation)]


def test_normalized_harness_options() -> None:
    config = _config(
        context_window=96000,
        max_output_tokens=4096,
        execution_timeout_seconds=120,
        model_call_timeout_seconds=10,
        image_input=True,
    )
    assert config.timeout == 120
    assert config.model_timeout_seconds == 10
    assert _config(timeout=25).timeout == 25
    with pytest.raises(ValueError, match="max_output_tokens"):
        _config(
            sandbox_provider="sandbox",
            model_server={"type": "responses_api_models", "name": "policy_model"},
            max_output_tokens=8192,
            context_window=4096,
        )


def test_sandbox_checks_the_runtime_version_after_resolving_a_commit() -> None:
    repo = "https://github.com/example/openclaw"
    build = {"repo": repo, "commit": "a" * 40, "version": "2026.6.11", "path": "/tmp/cli", "sha256": "b" * 64}
    options = {
        "sandbox_provider": "sandbox",
        "model_server": {"type": "responses_api_models", "name": "policy_model"},
        "openclaw_repo": repo,
        "openclaw_version": build["commit"],
    }
    pending = _config(**options, compaction_enabled=True)
    with pytest.raises(ValueError, match="exact openclaw_version"):
        pending.validate_sandbox(require_resolved=True)
    with pytest.raises(ValueError, match="compaction_enabled"):
        _config(**options, compaction_enabled=True, harness_build=build)
    resolved = _config(**options, harness_build=build)
    assert resolved.openclaw_version == build["version"]
    resolved.validate_sandbox(require_resolved=True)


def _config(**kwargs) -> OpenClawAgentConfig:
    kwargs.setdefault("openclaw_version", "2026.6.11")
    return OpenClawAgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        resources_server=ResourcesServerRef(type="resources_servers", name=""),
        **kwargs,
    )


def _make_agent(**kwargs) -> OpenClawAgent:
    agent = OpenClawAgent(config=_config(**kwargs), server_client=MagicMock(spec=ServerClient))
    return agent


def _envelope(payloads, usage=None, final_text=None) -> str:
    meta = {}
    if usage is not None:
        meta["agentMeta"] = {"usage": usage}
    if final_text is not None:
        meta["finalAssistantVisibleText"] = final_text
    return json.dumps({"payloads": payloads, "meta": meta})


class TestSanity:
    def test_config_defaults(self) -> None:
        cfg = _config()
        assert cfg.concurrency == 32
        assert cfg.command == "openclaw"
        assert cfg.thinking == "off"
        assert cfg.command_parts == ["openclaw"]

    def test_semaphore_initialized(self) -> None:
        agent = _make_agent(concurrency=4)
        assert agent.sem._value == 4


def test_source_build_requires_its_own_sandbox_runtime() -> None:
    repo = "https://github.com/example/openclaw"
    build = {"repo": repo, "commit": "a" * 40, "version": "2026.6.11", "path": "/tmp/openclaw.tgz", "sha256": "b" * 64}
    agent = _make_agent(openclaw_repo=repo, openclaw_version=build["commit"], harness_build=build)
    assert agent.config.openclaw_version == build["version"]
    assert agent.config.sandbox_runtime_upload
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/run", json={"responses_create_params": {"input": "task"}})
    assert response.status_code == 422 and "sandbox" in response.json()["detail"]
    agent.server_client.post.assert_not_called()


@pytest.mark.parametrize("version", ["2026.7.1", "latest"])
def test_local_run_rejects_unsupported_compaction_before_seed(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    agent = _make_agent(openclaw_version="2026.11.5", compaction_enabled=False)
    monkeypatch.setenv("OPENCLAW_VERSION", version)
    with TestClient(agent.setup_webserver()) as client:
        response = client.post(
            "/run", json={"responses_create_params": {"input": "task"}, "_ng_task_index": 1, "_ng_rollout_index": 2}
        )
    assert response.status_code == 422
    assert "OpenClaw" in response.json()["detail"]
    agent.server_client.post.assert_not_called()


@pytest.mark.asyncio
async def test_local_compaction_checks_installer_version(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = _make_agent(openclaw_version="2026.11.5", compaction_enabled=True)
    monkeypatch.setenv("OPENCLAW_VERSION", "2026.6.11")
    with pytest.raises(HTTPException, match="2026.8.1") as error:
        await agent._run_openclaw("task", None)
    assert error.value.status_code == 422


@pytest.mark.asyncio
async def test_lazy_local_install_uses_configured_node_runtime(tmp_path: Path) -> None:
    with patch("responses_api_agents.openclaw_agent.app.ensure_openclaw") as install:
        agent = _make_agent(node_bin_dir="/opt/task-node/bin")
        install.assert_not_called()
        with (
            patch.object(agent, "_workspace_root", return_value=tmp_path),
            patch.object(agent, "_run_exec", AsyncMock(side_effect=RuntimeError("stop before onboard"))),
        ):
            for _ in range(2):
                with pytest.raises(RuntimeError, match="stop before onboard"):
                    await agent._run_openclaw("task", None)
        install.assert_called_once_with("2026.6.11", node_bin_dir="/opt/task-node/bin")


async def test_failed_install_retries_after_all_waiters_cancel() -> None:
    started, release = threading.Event(), threading.Event()

    def fail_install(*args, **kwargs) -> None:
        started.set()
        assert release.wait(3)
        raise RuntimeError("install failed after cancellation")

    agent = _make_agent()
    with (
        patch("responses_api_agents.openclaw_agent.app.ensure_openclaw", side_effect=fail_install) as install,
        patch.object(agent, "_workspace_root", side_effect=RuntimeError("install completed")),
    ):
        waiter = asyncio.create_task(agent._run_openclaw("task", None))
        try:
            async with asyncio.timeout(2):
                while not started.is_set():
                    await asyncio.sleep(0.01)
            setup = agent._local_setup_task
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="after cancellation"):
            await setup
        install.side_effect = None
        with pytest.raises(RuntimeError, match="install completed"):
            await agent._run_openclaw("task", None)
        assert install.call_count == 2


class TestExtractInstruction:
    def test_user_only(self) -> None:
        user, system = _extract_instruction([NeMoGymEasyInputMessage(role="user", content="hello")])
        assert user == "hello"
        assert system is None

    def test_system_plus_user(self) -> None:
        items = [
            NeMoGymEasyInputMessage(role="system", content="be concise"),
            NeMoGymEasyInputMessage(role="user", content="hi"),
        ]
        user, system = _extract_instruction(items)
        assert user == "hi"
        assert system == "be concise"

    def test_empty(self) -> None:
        user, system = _extract_instruction([])
        assert user == ""
        assert system is None


class TestDecodeJsonSuffix:
    def test_plain_json(self) -> None:
        assert _decode_last_json_dict_suffix('{"a": 1}') == {"a": 1}

    def test_log_lines_before_json(self) -> None:
        raw = 'INFO booting\nWARN slow\n{"a": 1, "b": {"c": 2}}'
        assert _decode_last_json_dict_suffix(raw) == {"a": 1, "b": {"c": 2}}

    def test_empty_returns_none(self) -> None:
        assert _decode_last_json_dict_suffix("   ") is None

    def test_no_json_returns_none(self) -> None:
        assert _decode_last_json_dict_suffix("just logs, no json") is None


class TestTextFromPayloads:
    def test_plain_text(self) -> None:
        env = {"payloads": [{"text": "hello"}, {"text": "world"}]}
        assert _text_from_openclaw_payloads(env) == "hello\n\nworld"

    def test_falls_back_to_final_visible_text(self) -> None:
        env = {"payloads": [], "meta": {"finalAssistantVisibleText": "final"}}
        assert _text_from_openclaw_payloads(env) == "final"

    def test_no_payloads(self) -> None:
        assert _text_from_openclaw_payloads({}) == ""


class TestParseOpenclawOutput:
    def test_empty(self) -> None:
        items, usage = parse_openclaw_output("")
        assert items == []
        assert usage == {"input_tokens": 0, "output_tokens": 0, "cached_tokens": None, "reasoning_tokens": None}

    def test_text_message_and_usage(self) -> None:
        raw = _envelope(
            [{"text": "the answer is 4"}],
            usage={"input": 100, "output": 20, "cacheRead": 5},
        )
        items, usage = parse_openclaw_output(raw)
        assert len(items) == 1
        assert isinstance(items[0], NeMoGymResponseOutputMessage)
        assert items[0].content[0].text == "the answer is 4"
        assert usage["input_tokens"] == 105
        assert usage["output_tokens"] == 20
        assert usage["cached_tokens"] == 5

    @pytest.mark.parametrize("usage", [{"input": 100, "output": 20, "cacheRead": 0}, {"input": 100, "output": 20}])
    def test_unmeasured_cache_reads_are_unknown(self, usage) -> None:
        # The pinned provider writes cacheRead=0 when the backend reported no cache details.
        _, parsed = parse_openclaw_output(_envelope([{"text": "ok"}], usage=usage))
        assert parsed["cached_tokens"] is None

    def test_no_text_no_items(self) -> None:
        raw = _envelope([], usage={"input": 1, "output": 0})
        items, usage = parse_openclaw_output(raw)
        assert items == []
        assert usage["input_tokens"] == 1

    def test_log_prefix_tolerated(self) -> None:
        raw = "INFO starting agent\n" + _envelope([{"text": "ok"}])
        items, _ = parse_openclaw_output(raw)
        assert len(items) == 1
        assert items[0].content[0].text == "ok"


class TestParseOpenclawSession:
    def _msg(self, role, content, **extra) -> str:
        return json.dumps({"type": "message", "message": {"role": role, "content": content, **extra}})

    def test_tool_call_and_result_and_final_text(self) -> None:
        lines = "\n".join(
            [
                json.dumps({"type": "session", "id": "s1"}),  # non-message, ignored
                self._msg("user", [{"type": "text", "text": "compute 2*3"}]),
                self._msg(
                    "assistant",
                    [
                        {
                            "type": "toolCall",
                            "id": "c1",
                            "name": "exec",
                            "arguments": {"command": "python3 -c 'print(6)'"},
                        }
                    ],
                ),
                self._msg("toolResult", [{"type": "text", "text": "6\n"}], toolCallId="c1", toolName="exec"),
                self._msg("assistant", [{"type": "text", "text": "The answer is 6."}]),
            ]
        )
        items = parse_openclaw_session(lines)
        assert len(items) == 3
        assert isinstance(items[0], NeMoGymResponseFunctionToolCall)
        assert items[0].name == "exec"
        assert json.loads(items[0].arguments)["command"] == "python3 -c 'print(6)'"
        assert isinstance(items[1], NeMoGymFunctionCallOutput)
        assert items[1].call_id == "c1"
        assert "6" in items[1].output
        assert isinstance(items[2], NeMoGymResponseOutputMessage)
        assert items[2].content[0].text == "The answer is 6."

    @pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
    def test_unicode_separators_survive_in_tool_results_and_final_answers(self, separator: str) -> None:
        text = f"first{separator}second"
        messages = [
            {
                "role": "toolResult",
                "toolCallId": "c1",
                "toolName": "read",
                "content": [{"type": "text", "text": text}],
            },
            {"role": "assistant", "content": [{"type": "text", "text": text}]},
        ]
        events = [{"type": "message", "message": message} for message in messages]
        transcript = "".join(json.dumps(event, ensure_ascii=False) + "\r\n" for event in events)

        assert parse_openclaw_session_events(transcript) == events
        result, answer = parse_openclaw_session(transcript)
        assert result.output == text
        assert answer.content[0].text == text

    def test_user_messages_ignored(self) -> None:
        line = self._msg("user", [{"type": "text", "text": "hi"}])
        assert parse_openclaw_session(line) == []

    def test_malformed_lines_skipped(self) -> None:
        line = "not-json\nnull\n[]\n" + self._msg("assistant", [{"type": "text", "text": "ok"}])
        items = parse_openclaw_session(line)
        assert len(items) == 1

    def test_preserves_string_input_and_reasoning(self) -> None:
        events = [
            {"type": "message", "message": {"role": "user", "content": "solve this"}},
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "reasoning", "text": "need a tool"},
                        {"type": "toolCall", "id": "c1", "name": "search", "arguments": {}},
                    ],
                },
            },
        ]

        items = parse_openclaw_session_items(events, include_input=True)

        assert [item.type for item in items] == ["message", "reasoning", "function_call"]
        assert items[0].content == "solve this"
        assert items[1].summary[0].text == "need a tool"

    def test_input_only_transcript_uses_fallback_output(self) -> None:
        fallback = NeMoGymResponseOutputMessage(
            id="fallback",
            content=[{"type": "output_text", "text": "done", "annotations": []}],
        )

        conversation = openclaw_session_conversation(
            [{"type": "message", "message": {"role": "user", "content": "retained input"}}],
            input_items=[NeMoGymEasyInputMessage(role="user", content="request input")],
            fallback_output=[fallback],
        )

        assert conversation == [NeMoGymEasyInputMessage(role="user", content="retained input"), fallback]

    def test_preserves_conflicting_duplicate_event_ids(self) -> None:
        events = [
            {"id": "same", "type": "message", "message": {"role": "assistant", "content": "one"}},
            {"id": "same", "type": "message", "message": {"role": "assistant", "content": "two"}},
        ]

        items = parse_openclaw_session_items(events, include_input=True)

        assert [item.content[0].text for item in items] == ["one", "two"]

    def test_restores_missing_known_system_input(self) -> None:
        system = NeMoGymEasyInputMessage(role="system", content="system rules")
        user = NeMoGymEasyInputMessage(role="user", content="solve this")

        conversation = openclaw_session_conversation(
            [{"type": "message", "message": {"role": "user", "content": "solve this"}}],
            input_items=[system, user],
        )

        assert conversation == [system, user]


class TestBuildOpenclawConfig:
    @pytest.mark.parametrize(("enabled", "expected"), [(None, False), (True, True)])
    def test_local_compaction_enabled_precedence(self, enabled, expected) -> None:
        local = {"agents": {"defaults": {"compaction": {"enabled": False, "mode": "default"}}}}
        agent = _make_agent(openclaw_version="2026.11.5", openclaw_config=local, compaction_enabled=enabled)
        cfg = agent._build_openclaw_config({})
        assert cfg["agents"]["defaults"]["compaction"] == {"enabled": expected, "mode": "default"}

    def test_compaction_mode_still_works_on_2026_6_11(self) -> None:
        cfg = _make_agent(openclaw_version="2026.6.11", compaction_mode="safeguard")._build_openclaw_config({})
        assert cfg["agents"]["defaults"]["compaction"] == {"mode": "safeguard"}

    def test_invalid_compaction_enabled_rejected(self) -> None:
        with pytest.raises(ValidationError, match="compaction_enabled"):
            _config(openclaw_version="2026.11.5", compaction_enabled="no")

    def test_headless_message_tool_denied(self) -> None:
        agent = _make_agent()
        cfg = agent._build_openclaw_config({})
        assert "message" in cfg["tools"]["deny"]

    def test_a_forced_solver_max_preserves_the_native_summary_effort(self):
        agent = _make_agent(
            model_server=ModelServerRef(type="responses_api_models", name="policy"),
            openclaw_config={"agents": {"defaults": {"compaction": {"thinkingLevel": "medium"}}}},
        )
        sampling = encode_model_sampling(ModelCallSampling(reasoning_effort="max"))
        with (
            model_sampling_context(sampling),
            patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"),
        ):
            config = agent._build_openclaw_config({})
        model = config["models"]["providers"]["nemo"]["models"][0]
        assert model["thinkingLevelMap"]["max"] == "max"
        assert config["agents"]["defaults"]["compaction"]["thinkingLevel"] == "medium"

    def test_preserves_setup_config(self) -> None:
        agent = _make_agent()
        base = {"gateway": {"mode": "local", "auth": {"token": "abc"}}, "agents": {"defaults": {"workspace": "/w"}}}
        cfg = agent._build_openclaw_config(base)
        assert cfg["gateway"]["auth"]["token"] == "abc"
        assert cfg["agents"]["defaults"]["workspace"] == "/w"

    def test_existing_denies_preserved_and_deduped(self) -> None:
        agent = _make_agent()
        cfg = agent._build_openclaw_config({"tools": {"deny": ["message", "gateway"]}})
        assert cfg["tools"]["deny"] == ["message", "gateway"]

    def test_user_openclaw_config_merged(self) -> None:
        agent = _make_agent(
            openclaw_config={"models": {"providers": {"nvinf": {"baseUrl": "https://x/v1"}}}, "extra": {"k": "v"}}
        )
        cfg = agent._build_openclaw_config({"gateway": {"mode": "local"}})
        assert cfg["models"]["providers"]["nvinf"]["baseUrl"] == "https://x/v1"
        assert cfg["extra"] == {"k": "v"}
        assert cfg["gateway"]["mode"] == "local"

    async def test_local_model_url_matches_each_invocation_on_the_same_rollout(self, tmp_path: Path) -> None:
        agent = _make_agent(
            model_server=ModelServerRef(type="responses_api_models", name="policy"), workspace_root=str(tmp_path)
        )
        agent.server_client.global_config_dict = {"policy": {"responses_api_models": {"openai_model": {}}}}
        agent.server_client._build_server_base_url.return_value = "http://policy"
        urls = []

        async def run_exec(cmd, *, cwd, env, timeout):
            config = Path(env["HOME"]) / ".openclaw" / "openclaw.json"
            if "onboard" in cmd:
                config.parent.mkdir()
                config.write_text("{}")
            else:
                urls.append(json.loads(config.read_text())["models"]["providers"]["nemo"]["baseUrl"])
            return 0, "", ""

        request = MagicMock(path_params={"rollout_id": "7-2"})
        with patch.object(agent, "_run_exec", run_exec):
            for _ in range(2):
                response = await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="solve"))
                instance = response.model_dump()["_ng_agent_observations"]["records"][0]["agent_instance"]
                assert urls[-1] == f"http://policy/ng-rollout/7-2/ng-agent-instance/{instance}/v1"
        assert len(set(urls)) == 2

        # No cache reads were reported, so the response does not claim zero.
        assert response.usage.input_tokens_details.cached_tokens is None

    def test_user_deny_cannot_drop_headless_deny(self) -> None:
        agent = _make_agent(openclaw_config={"tools": {"deny": ["custom"]}})
        cfg = agent._build_openclaw_config({})
        assert "message" in cfg["tools"]["deny"]
        assert "custom" in cfg["tools"]["deny"]

    def test_model_server_builds_local_provider(self) -> None:
        agent = _make_agent(
            model="Qwen3.6-35B-A3B",
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        )
        with patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"):
            cfg = agent._build_openclaw_config({})

        provider = cfg["models"]["providers"]["nemo"]
        assert agent._effective_model() == "nemo/Qwen3.6-35B-A3B"
        assert provider["baseUrl"] == "http://model/v1"
        assert provider["models"][0]["id"] == "Qwen3.6-35B-A3B"
        assert provider["timeoutSeconds"] == 600

    def test_explicit_local_provider_timeout_is_preserved(self) -> None:
        agent = _make_agent(
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
            openclaw_config={"models": {"providers": {"nemo": {"timeoutSeconds": 1800}}}},
        )
        with patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"):
            cfg = agent._build_openclaw_config({})

        assert cfg["models"]["providers"]["nemo"]["timeoutSeconds"] == 1800

    def test_context_window_and_max_tokens_omitted_by_default(self) -> None:
        # Regression: a static default here previously caused every request to fail unconditionally
        # once it didn't match the deployed model's real context window. None (the default) must omit
        # both keys so openclaw falls back to its own auto-discovery / sane self-hosted defaults.
        agent = _make_agent(model_server=ModelServerRef(type="responses_api_models", name="policy_model"))
        with patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"):
            cfg = agent._build_openclaw_config({})

        model_entry = cfg["models"]["providers"]["nemo"]["models"][0]
        assert "contextWindow" not in model_entry
        assert "maxTokens" not in model_entry

    def test_context_window_and_max_tokens_included_when_set(self) -> None:
        agent = _make_agent(
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
            context_window=131072,
            max_output_tokens=8192,
        )
        with patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"):
            cfg = agent._build_openclaw_config({})

        model_entry = cfg["models"]["providers"]["nemo"]["models"][0]
        assert model_entry["contextWindow"] == 131072
        assert model_entry["maxTokens"] == 8192

    def test_timeout_pads_empty_output(self) -> None:
        agent = _make_agent()

        async def _boom(*args, **kwargs):
            raise TimeoutError("openclaw timed out")

        body = NeMoGymResponseCreateParamsNonStreaming(input="solve it")
        with patch.object(agent, "_run_openclaw", _boom):
            resp = asyncio.run(agent.responses(MagicMock(), body))
        assert len(resp.output) == 1
        assert resp.output[0].content[0].text == ""
        assert resp.usage.total_tokens == 0

    def test_env_passthrough(self) -> None:
        agent = _make_agent(env={"NVIDIA_API_KEY": "k", "EMPTY": ""})
        env = agent._env(Path("/tmp/h"))
        assert env["NVIDIA_API_KEY"] == "k"
        assert env["HOME"] == "/tmp/h"
        assert "EMPTY" not in env


class TestObservability:
    def test_collects_session_artifact_before_workspace_cleanup(self, tmp_path: Path) -> None:
        agent = _make_agent(workspace_root=str(tmp_path))
        work_dir = tmp_path / "run"
        config_path = work_dir / ".openclaw-home" / ".openclaw" / "openclaw.json"
        config_path.parent.mkdir(parents=True)
        config_path.write_text("{}")
        sessions_dir = config_path.parent / "agents" / "main" / "sessions"
        sessions_dir.mkdir(parents=True)
        session_path = sessions_dir / "session-1.jsonl"
        session_path.write_text(
            "\n".join(
                [
                    json.dumps({"type": "session", "id": "session-1"}),
                    json.dumps(
                        {
                            "type": "message",
                            "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
                        }
                    ),
                ]
            )
        )
        child_path = sessions_dir / "child-transcript.jsonl"
        child_path.write_text(
            "\n".join(
                [
                    json.dumps({"type": "session", "id": "child-transcript"}),
                    json.dumps(
                        {
                            "type": "message",
                            "message": {
                                "role": "assistant",
                                "content": [{"type": "text", "text": "child done"}],
                            },
                        }
                    ),
                ]
            )
        )
        (sessions_dir / "sessions.json").write_text(
            json.dumps(
                {
                    "agent:main:main": {"sessionId": "session-1", "sessionFile": str(session_path)},
                    "agent:main:subagent:child": {
                        "sessionId": "child-transcript",
                        "spawnedBy": "agent:main:main",
                    },
                }
            )
        )
        stdout = json.dumps({"payloads": [], "meta": {"agentMeta": {"sessionFile": str(session_path)}}})
        collector = MagicMock()

        with (
            patch.object(agent, "_workspace_root", return_value=work_dir),
            patch.object(agent, "_run_exec", AsyncMock(side_effect=[(0, "", ""), (0, stdout, "")])),
        ):
            output, _, _ = asyncio.run(agent._run_openclaw("solve", None, observation_collector=collector))

        assert output[0].content[0].text == "done"
        assert collector.call_args.args[0] == "session-1"
        assert collector.call_args.args[1][1]["type"] == "message"
        assert [(item[0], item[1]) for item in collector.call_args.args[2]] == [
            ("agent:main:main", None),
            ("agent:main:subagent:child", "agent:main:main"),
        ]
        assert not work_dir.exists()

    def test_scoring_padding_is_not_reported_as_agent_output(self) -> None:
        agent = _make_agent()

        async def run_openclaw(*args, observation_collector=None, **kwargs):
            observation_collector(
                "session-without-output",
                [{"type": "session", "id": "session-without-output"}],
                [],
                [],
            )
            return [], {"input_tokens": 0, "output_tokens": 0}, "model"

        body = NeMoGymResponseCreateParamsNonStreaming(input="solve")
        with patch.object(agent, "_run_openclaw", run_openclaw):
            episode = asyncio.run(agent._create_episode(body, rollout_id="1-2"))

        assert episode.response.output[0].content[0].text == ""
        [invocation] = _invocations(episode.observations)
        assert invocation.invocation_id == "session-without-output"
        assert invocation.conversation == [NeMoGymEasyInputMessage(role="user", content="solve")]
        assert "agent_transcript_unavailable" in {gap.code for gap in episode.observations.gaps}

    def test_fallback_output_is_preserved_without_a_session_transcript(self) -> None:
        agent = _make_agent()
        output = NeMoGymResponseOutputMessage(
            id="fallback",
            content=[{"type": "output_text", "text": "done", "annotations": []}],
        )

        async def run_openclaw(*args, **kwargs):
            return [output], {"input_tokens": 1, "output_tokens": 1}, "model"

        body = NeMoGymResponseCreateParamsNonStreaming(input="solve")
        with patch.object(agent, "_run_openclaw", run_openclaw):
            episode = asyncio.run(agent._create_episode(body, rollout_id="1-2"))

        [invocation] = _invocations(episode.observations)
        assert invocation.conversation == [
            NeMoGymEasyInputMessage(role="user", content="solve"),
            output,
        ]
        assert "agent_transcript_unavailable" in {gap.code for gap in episode.observations.gaps}

    def test_hierarchy_discovery_gap_replaces_generic_fallback(self) -> None:
        agent = _make_agent()

        async def run_openclaw(*args, observation_collector=None, **kwargs):
            observation_collector(
                "session-1",
                [],
                [],
                [ObservationGap(code="subagent_hierarchy_unavailable", detail="root_session_not_found")],
            )
            return [], {"input_tokens": 0, "output_tokens": 0}, "model"

        with patch.object(agent, "_run_openclaw", run_openclaw):
            episode = asyncio.run(
                agent._create_episode(
                    NeMoGymResponseCreateParamsNonStreaming(input="solve"),
                    rollout_id="1-2",
                )
            )

        hierarchy_gaps = [gap for gap in episode.observations.gaps if gap.code == "subagent_hierarchy_unavailable"]
        assert [(gap.code, gap.detail) for gap in hierarchy_gaps] == [
            ("subagent_hierarchy_unavailable", "root_session_not_found")
        ]

    def test_root_observation_uses_retained_transcript(self) -> None:
        agent = _make_agent()
        scored_output = NeMoGymResponseOutputMessage(
            id="scored",
            content=[{"type": "output_text", "text": "scoring view", "annotations": []}],
        )
        events = [
            {"type": "session", "id": "session-1"},
            {
                "type": "message",
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "retained input"}],
                },
            },
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "from transcript"}],
                },
            },
        ]

        async def run_openclaw(*args, observation_collector=None, **kwargs):
            observation_collector("session-1", events, [("root", None, events)], [])
            return [scored_output], {"input_tokens": 1, "output_tokens": 1}, "model"

        with patch.object(agent, "_run_openclaw", run_openclaw):
            episode = asyncio.run(
                agent._create_episode(
                    NeMoGymResponseCreateParamsNonStreaming(input="solve"),
                    rollout_id="1-2",
                )
            )

        [invocation] = _invocations(episode.observations)
        conversation = invocation.conversation
        assert conversation[0] == NeMoGymEasyInputMessage(role="user", content="retained input")
        assert conversation[1].content[0].text == "from transcript"
        assert "scoring view" not in str(conversation)

    def test_run_returns_observations_when_enabled(self) -> None:
        agent = _make_agent()
        agent.server_client.global_config_dict = {"observability_enabled": True}
        session = "\n".join(
            [
                json.dumps({"type": "session", "id": "session-1"}),
                json.dumps(
                    {
                        "type": "message",
                        "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
                    }
                ),
            ]
        )

        async def run_openclaw(*args, observation_collector=None, **kwargs):
            observation_collector("session-1", parse_openclaw_session_events(session), [], [])
            return parse_openclaw_session(session), {"input_tokens": 1, "output_tokens": 1}, "model"

        async def post(server_name, url_path, json=None, cookies=None, **kwargs):
            if url_path == "/seed_session":
                return _FakeResponse({}, {"session": "1"})
            if url_path.endswith("/v1/responses"):
                response = await agent.responses(MagicMock(path_params={"rollout_id": "1-2"}), json)
                return _FakeResponse(response.model_dump(mode="json"), cookies)
            return _FakeResponse(json | {"reward": 1.0})

        agent.server_client.post = AsyncMock(side_effect=post)
        request = MagicMock()
        request.cookies = {}
        body = OpenClawAgentRunRequest.model_validate(
            {
                "responses_create_params": {"input": "solve"},
                "_ng_task_index": 1,
                "_ng_rollout_index": 2,
            }
        )
        with patch.object(agent, "_run_openclaw", run_openclaw):
            result = asyncio.run(agent.run(request, body))

        observations = result.ng_agent_observations
        assert observations is not None
        [invocation] = _invocations(observations)
        assert invocation.invocation_id == "session-1"
        assert invocation.conversation
        verify_json = agent.server_client.post.await_args_list[-1].kwargs["json"]
        assert "_ng_agent_observations" not in verify_json["response"]

    def test_observation_failure_does_not_change_response(self) -> None:
        agent = _make_agent()

        async def run_openclaw(*args, observation_collector=None, **kwargs):
            if observation_collector is not None:
                observation_collector("session-1", [], [], [])
            return (
                [
                    NeMoGymResponseOutputMessage(
                        id="msg-1",
                        content=[{"type": "output_text", "text": "done", "annotations": []}],
                    )
                ],
                {"input_tokens": 1, "output_tokens": 1},
                "model",
            )

        body = NeMoGymResponseCreateParamsNonStreaming(input="solve")
        with patch.object(agent, "_run_openclaw", run_openclaw):
            baseline = asyncio.run(agent.responses(MagicMock(), body))
        with (
            patch.object(agent, "_run_openclaw", run_openclaw),
            patch(
                "responses_api_agents.openclaw_agent.app.build_openclaw_observations",
                side_effect=RuntimeError("observer failed"),
            ),
        ):
            episode = asyncio.run(agent._create_episode(body, rollout_id="1-2"))

        assert episode.response.output == baseline.output
        assert episode.response.usage == baseline.usage
        assert [gap.code for gap in episode.observations.gaps] == ["observation_capture_failed"]


def _seed_session(home: Path, session_id: str, text: str, mtime: Optional[float] = None) -> Path:
    session_path = home / ".openclaw" / "agents" / "main" / "sessions" / f"{session_id}.jsonl"
    session_path.parent.mkdir(parents=True, exist_ok=True)
    session_path.write_text(
        "\n".join(
            [
                json.dumps({"type": "session", "id": session_id}),
                json.dumps(
                    {
                        "type": "message",
                        "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
                    }
                ),
            ]
        )
    )
    if mtime is not None:
        os.utime(session_path, (mtime, mtime))
    return session_path


class TestFindPartialSession:
    def test_returns_most_recently_written_parseable_session(self, tmp_path: Path) -> None:
        home = tmp_path / "home"
        older = _seed_session(home, "older", "old", mtime=1)
        newer = _seed_session(home, "newer", "new", mtime=2)

        assert OpenClawAgent._find_partial_session(home) == newer
        assert older != newer

    def test_skips_unparseable_files_and_returns_none_when_none_parse(self, tmp_path: Path) -> None:
        home = tmp_path / "home"
        home.mkdir()
        (home / "empty.jsonl").write_text("")
        (home / "garbage.jsonl").write_text("not json\n")

        assert OpenClawAgent._find_partial_session(home) is None

    def test_returns_none_when_home_missing(self, tmp_path: Path) -> None:
        assert OpenClawAgent._find_partial_session(tmp_path / "missing") is None


class TestTimeoutSalvage:
    def test_config_timeout_returns_partial_session_from_disk(self, tmp_path: Path) -> None:
        agent = _make_agent()
        work_dir = tmp_path / "run"
        home = work_dir / ".openclaw-home"
        config_path = home / ".openclaw" / "openclaw.json"
        config_path.parent.mkdir(parents=True)
        config_path.write_text("{}")
        _seed_session(home, "session-1", "partial")

        async def _run_exec_stub(cmd, *, cwd, env, timeout):
            if "onboard" in cmd:
                return 0, "", ""
            raise TimeoutError("openclaw timed out")

        with (
            patch.object(agent, "_workspace_root", return_value=work_dir),
            patch.object(agent, "_run_exec", _run_exec_stub),
        ):
            output, usage, _ = asyncio.run(agent._run_openclaw("solve", None))

        assert output
        assert output[0].content[0].text == "partial"
        assert not work_dir.exists()  # workdir cleanup still runs after salvage


class TestRunExecCancellation:
    def test_cancellation_kills_child_process(self) -> None:
        agent = _make_agent()
        captured: dict = {}
        orig_create = asyncio.create_subprocess_exec

        async def _capturing_create(*args, **kwargs):
            proc = await orig_create(*args, **kwargs)
            captured["proc"] = proc
            return proc

        async def _main():
            with patch("asyncio.create_subprocess_exec", _capturing_create):
                task = asyncio.ensure_future(
                    agent._run_exec(["sleep", "30"], cwd=None, env=os.environ.copy(), timeout=100)
                )
                for _ in range(200):
                    if "proc" in captured:
                        break
                    await asyncio.sleep(0.01)
                assert "proc" in captured, "subprocess never started"
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                await captured["proc"].wait()

        asyncio.run(_main())

        assert captured["proc"].returncode is not None  # cancellation killed it, not left running

    def test_cancellation_kills_descendant_processes(self) -> None:
        agent = _make_agent()
        captured: dict = {}
        orig_create = asyncio.create_subprocess_exec

        async def _capturing_create(*args, **kwargs):
            proc = await orig_create(*args, **kwargs)
            captured["proc"] = proc
            return proc

        async def _main():
            with patch("asyncio.create_subprocess_exec", _capturing_create):
                task = asyncio.ensure_future(
                    agent._run_exec(
                        [
                            sys.executable,
                            "-c",
                            "import subprocess, sys, time; "
                            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                            "time.sleep(30)",
                        ],
                        cwd=None,
                        env=os.environ.copy(),
                        timeout=100,
                    )
                )
                for _ in range(200):
                    proc = captured.get("proc")
                    children = psutil.Process(proc.pid).children(recursive=True) if proc else []
                    if children:
                        break
                    await asyncio.sleep(0.01)
                assert children, "descendant process never started"
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)
                return children

        children = asyncio.run(_main())

        assert captured["proc"].returncode is not None
        # Orphaned descendants are reaped asynchronously by init after SIGKILL.
        # Require disappearance within a bound, without racing that OS cleanup.
        _, alive = psutil.wait_procs(children, timeout=3)
        assert not alive, f"Descendants remain after cancellation: {alive}"
        assert all(not psutil.pid_exists(child.pid) for child in children)


class TestSigtermSalvage:
    def test_sigterm_returns_partial_session_from_disk(self, tmp_path: Path) -> None:
        agent = _make_agent()
        work_dir = tmp_path / "run"
        home = work_dir / ".openclaw-home"
        config_path = home / ".openclaw" / "openclaw.json"
        config_path.parent.mkdir(parents=True)
        config_path.write_text("{}")
        _seed_session(home, "session-1", "partial")

        registered: dict = {}

        async def _run_exec_stub(cmd, *, cwd, env, timeout):
            if "onboard" in cmd:
                return 0, "", ""
            await asyncio.Event().wait()  # hangs until the SIGTERM path cancels it

        async def _main():
            task = asyncio.ensure_future(agent._run_openclaw("solve", None))
            for _ in range(100):
                if signal.SIGTERM in registered:
                    break
                await asyncio.sleep(0.01)
            assert signal.SIGTERM in registered, "SIGTERM handler was never installed"
            registered[signal.SIGTERM](signal.SIGTERM, None)
            return await task

        with (
            patch.object(agent, "_workspace_root", return_value=work_dir),
            patch.object(agent, "_run_exec", _run_exec_stub),
            patch("signal.getsignal", return_value=signal.SIG_DFL),
            patch("signal.signal", side_effect=lambda sig, cb: registered.__setitem__(sig, cb)),
        ):
            output, usage, _ = asyncio.run(_main())

        assert output
        assert output[0].content[0].text == "partial"
        assert not work_dir.exists()

    def test_handler_installed_once_and_chains_to_previous_across_concurrent_runs(self, tmp_path: Path) -> None:
        agent = _make_agent()
        work_dir_a, work_dir_b = tmp_path / "run_a", tmp_path / "run_b"
        for work_dir in (work_dir_a, work_dir_b):
            home = work_dir / ".openclaw-home"
            config_path = home / ".openclaw" / "openclaw.json"
            config_path.parent.mkdir(parents=True)
            config_path.write_text("{}")
            _seed_session(home, "session-1", "partial")

        async def _run_exec_stub(cmd, *, cwd, env, timeout):
            if "onboard" in cmd:
                return 0, "", ""
            await asyncio.Event().wait()  # hangs until the SIGTERM path cancels it

        install_calls = 0
        previous_calls = 0

        def _fake_previous() -> None:
            nonlocal previous_calls
            previous_calls += 1

        async def _main():
            loop = asyncio.get_running_loop()
            loop.add_signal_handler(signal.SIGTERM, _fake_previous)
            process_handler = signal.getsignal(signal.SIGTERM)
            real_signal = signal.signal

            def _install_signal(sig, handler):
                nonlocal install_calls
                install_calls += 1
                return real_signal(sig, handler)

            try:
                work_dirs = iter([work_dir_a, work_dir_b])
                with (
                    patch.object(agent, "_workspace_root", side_effect=lambda: next(work_dirs)),
                    patch.object(agent, "_run_exec", _run_exec_stub),
                    patch("signal.signal", side_effect=_install_signal),
                ):
                    task_a = asyncio.ensure_future(agent._run_openclaw("solve", None))
                    task_b = asyncio.ensure_future(agent._run_openclaw("solve", None))
                    for _ in range(100):
                        if len(agent.sigterm_events) == 2:
                            break
                        await asyncio.sleep(0.01)
                    assert len(agent.sigterm_events) == 2
                    os.kill(os.getpid(), signal.SIGTERM)
                    return await asyncio.gather(task_a, task_b)
            finally:
                real_signal(signal.SIGTERM, process_handler)
                loop.remove_signal_handler(signal.SIGTERM)

        results = asyncio.run(_main())

        assert install_calls == 1  # installed once, not once per run
        assert previous_calls == 1  # the previously-installed handler (uvicorn's) still fires
        for output, _usage, _model in results:
            assert output[0].content[0].text == "partial"


class TestDeepMerge:
    def test_nested_merge(self) -> None:
        base = {"a": {"b": 1, "c": 2}}
        OpenClawAgent._deep_merge(base, {"a": {"c": 3, "d": 4}})
        assert base == {"a": {"b": 1, "c": 3, "d": 4}}


class TestConfigYaml:
    def test_module_parses(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        compile(app_path.read_text(), str(app_path), "exec")

    def test_default_config_selects_environment_sessions(self) -> None:
        cfg_path = Path(__file__).resolve().parent.parent / "configs" / "openclaw_agent.yaml"
        data = yaml.safe_load(cfg_path.read_text())
        assert set(data) == {"openclaw_agent"}
        inner = data["openclaw_agent"]["responses_api_agents"]["openclaw_agent"]
        assert inner["entrypoint"] == "app.py"
        assert inner["resources_server"] is None
        assert inner["model_server"] == {"type": "responses_api_models", "name": "policy_model"}
        assert inner["model"] == "${policy_model_name}"
        assert inner["sandbox_install_timeout_seconds"] == 600
        assert inner["session_close_timeout_seconds"] == 60


@pytest.mark.parametrize("budget,expected", [(None, 1800), ("12.5", 12.5), ("3600", 1800), ("invalid", 1800)])
async def test_task_timeout_reaches_local_subprocess_wait(tmp_path: Path, budget: str | None, expected: float) -> None:
    agent = _make_agent(timeout=1800, workspace_root=str(tmp_path))
    body = NeMoGymResponseCreateParamsNonStreaming(
        input="task", metadata=None if budget is None else {"agent_timeout_sec": budget}
    )
    process = MagicMock(returncode=0)
    process.communicate = AsyncMock(return_value=(b"", b""))
    work_dir = tmp_path / "run"
    config_path = work_dir / ".openclaw-home" / ".openclaw" / "openclaw.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("{}")
    module = "responses_api_agents.openclaw_agent.app"
    with (
        patch(f"{module}.asyncio.create_subprocess_exec", AsyncMock(return_value=process)),
        patch(f"{module}.asyncio.wait_for", wraps=asyncio.wait_for) as wait,
        patch.object(agent, "_workspace_root", return_value=work_dir),
    ):
        response = await agent._create_response(body)
    assert [call.kwargs["timeout"] for call in wait.await_args_list] == [agent.config.setup_timeout, expected]
    assert response.metadata == {"agent_timeout_sec": str(float(expected))}
    assert agent.config.timeout == 1800


def _sqlite_era_transcript(
    session_id: str, reasoning: tuple[int | None, int | None] = (None, None), answer: str = "42"
) -> str:
    def usage(count: int | None) -> dict:
        return {"input": 3, "output": 2, **({} if count is None else {"reasoningTokens": count})}

    events = [
        {"type": "session", "id": session_id},
        {"type": "message", "message": {"role": "user", "content": [{"type": "text", "text": "solve"}]}},
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "responseId": "resp-1",
                "usage": usage(reasoning[0]),
                "content": [{"type": "toolCall", "id": "call-1", "name": "read", "arguments": {"path": "in"}}],
            },
        },
        {
            "type": "message",
            "message": {
                "role": "toolResult",
                "toolCallId": "call-1",
                "toolName": "read",
                "content": [{"type": "text", "text": "42"}],
            },
        },
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "responseId": "resp-2",
                "api": "openai-completions",
                "stopReason": "stop",
                "usage": usage(reasoning[1]),
                "content": [{"type": "text", "text": answer}],
            },
        },
    ]
    return "\n".join(json.dumps(event) for event in events)


class _SQLiteHostRun:
    """A host workspace whose OpenClaw state holds a per-agent SQLite store, as 2026.11.5 writes it."""

    def __init__(self, tmp_path: Path, **config) -> None:
        self.bin_dir = tmp_path / "bin"
        self.bin_dir.mkdir()
        for name in ("node", "openclaw"):
            (self.bin_dir / name).write_text("#!/bin/sh\nexit 0\n")
            (self.bin_dir / name).chmod(0o755)
        self.agent = _make_agent(workspace_root=str(tmp_path), node_bin_dir=str(self.bin_dir), **config)
        self.work_dir = tmp_path / "run"
        self.home = self.work_dir / ".openclaw-home"
        config_path = self.home / ".openclaw" / "openclaw.json"
        config_path.parent.mkdir(parents=True)
        config_path.write_text("{}")
        database = self.home / ".openclaw/agents/main/agent/openclaw-agent.sqlite"
        database.parent.mkdir(parents=True)
        database.write_bytes(b"")
        self.agent_cmd: list[str] | None = None
        self.export_call: tuple[list[str], dict] | None = None

    def stub(
        self,
        *,
        agent_result,
        export_result=(0, "", ""),
        exported_id=None,
        reasoning=(None, None),
        also_exported=(),
        transcript: str | None = None,
    ):
        """Fake the CLI and the exporter. A failing export first writes a tool-call prefix of the transcript; each
        session in ``also_exported`` is written later, with a newer mtime, and answers with its own id."""

        async def run_exec(cmd, *, cwd, env, timeout):
            if "onboard" in cmd:
                return 0, "", ""
            if cmd[1].endswith("export_sessions.mjs"):
                self.export_call = (cmd, {"cwd": cwd, "env": env, "timeout": timeout})
                failed = isinstance(export_result, BaseException) or export_result[0] != 0
                session_id = exported_id or self.agent_cmd[self.agent_cmd.index("--session-id") + 1]
                sessions = Path(cmd[4]) / "main" / "sessions"
                sessions.mkdir(parents=True)
                session_text = transcript if transcript is not None else _sqlite_era_transcript(session_id, reasoning)
                root = sessions / f"{session_id}.jsonl"
                root.write_text("\n".join(session_text.splitlines()[:3]) if failed else session_text)
                index = {"agent:main:main": {"sessionId": session_id, "sessionFile": root.name}}
                for offset, other_id in enumerate(also_exported, 1):
                    other = sessions / f"{other_id}.jsonl"
                    other.write_text(_sqlite_era_transcript(other_id, answer=other_id))
                    mtime = root.stat().st_mtime + 10 * offset
                    os.utime(other, (mtime, mtime))
                    index[f"agent:main:{other_id}"] = {"sessionId": other_id, "sessionFile": other.name}
                (sessions / "sessions.json").write_text(json.dumps(index))
                if isinstance(export_result, BaseException):
                    raise export_result
                return export_result
            self.agent_cmd = cmd
            if isinstance(agent_result, BaseException):
                raise agent_result
            return agent_result

        return patch.object(self.agent, "_run_exec", run_exec)

    def run(self, **kwargs):
        with patch.object(self.agent, "_workspace_root", return_value=self.work_dir):
            return asyncio.run(self.agent._run_openclaw("solve", None, **kwargs))


@pytest.mark.parametrize("reported", [None, "reported-session", "../escape"])
def test_sqlite_history_is_exported_and_read_by_session_id(tmp_path: Path, reported) -> None:
    run = _SQLiteHostRun(tmp_path)
    meta = {"agentMeta": {"sessionId": reported}} if reported else {}
    stdout = json.dumps({"payloads": [{"text": "fallback"}], "meta": meta})
    collector = MagicMock()
    exported = reported if reported == "reported-session" else None
    with run.stub(agent_result=(0, stdout, ""), exported_id=exported):
        output, _, _ = run.run(observation_collector=collector)

    forced = run.agent_cmd[run.agent_cmd.index("--session-id") + 1]
    assert re.fullmatch(r"[0-9a-f]{32}", forced)
    argv, kwargs = run.export_call
    destination = Path(argv[4])
    assert argv == [
        str(run.bin_dir / "node"),
        str(Path(__file__).resolve().parents[1] / "export_sessions.mjs"),
        str(run.bin_dir / "openclaw"),
        str(run.home / ".openclaw"),
        str(destination),
    ]
    assert destination.parent == run.work_dir and destination.name.startswith("transcripts-")
    assert kwargs["env"]["HOME"] == str(run.home) and kwargs["timeout"] == 30
    assert [item.type for item in output] == ["function_call", "function_call_output", "message"]
    assert output[0].call_id == output[1].call_id == "call-1"
    assert output[2].content[0].text == "42"
    # A reported id that could escape the export directory is ignored in favor of the forced one.
    assert collector.call_args.args[0] == (exported or forced)
    assert [(key, parent) for key, parent, *_ in collector.call_args.args[2]] == [("agent:main:main", None)]
    assert collector.call_args.args[3] == []
    assert not run.work_dir.exists()


def test_local_output_preserves_structured_reasoning_from_exported_session(tmp_path: Path) -> None:
    messages = [
        {"role": "system", "content": "instructions"},
        {"role": "developer", "content": "use the available tools"},
        {"role": "user", "content": "solve"},
        {"role": "assistant", "reasoning_content": "check first", "content": None},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "read the file"},
                {"type": "toolCall", "id": "call-1", "name": "read", "arguments": {}},
            ],
        },
        {"role": "toolResult", "toolCallId": "call-1", "content": [{"type": "text", "text": "42"}]},
        {
            "role": "assistant",
            "content": [{"type": "reasoning", "text": "use the result"}, {"type": "text", "text": "42"}],
        },
    ]
    transcript = "\n".join(json.dumps({"type": "message", "message": message}) for message in messages)
    run = _SQLiteHostRun(tmp_path)
    with run.stub(agent_result=(0, _envelope([{"text": "fallback"}]), ""), transcript=transcript):
        output, _, _ = run.run()

    assert [item.type for item in output] == [
        "reasoning",
        "reasoning",
        "function_call",
        "function_call_output",
        "reasoning",
        "message",
    ]
    assert [item.summary[0].text for item in output if item.type == "reasoning"] == [
        "check first",
        "read the file",
        "use the result",
    ]
    assert output[2].call_id == output[3].call_id == "call-1"
    assert output[3].output == output[5].content[0].text == "42"


@pytest.mark.parametrize("user_content", ["question", [{"type": "image", "mimeType": "image/png"}]])
def test_local_output_ignores_input_before_assigning_message_ids(tmp_path: Path, user_content) -> None:
    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": [{"type": "text", "text": "answer"}]},
    ]
    transcript = "\n".join(json.dumps({"type": "message", "message": message}) for message in messages)
    run = _SQLiteHostRun(tmp_path)
    with run.stub(agent_result=(0, _envelope([]), ""), transcript=transcript):
        output, _, _ = run.run()

    [answer] = output
    assert answer.id == "msg-0"
    assert answer.content[0].text == "answer"


@pytest.mark.parametrize("envelope_answer", ["answer from the envelope", None])
def test_local_reasoning_only_transcript_keeps_any_envelope_answer(tmp_path: Path, envelope_answer) -> None:
    transcript = json.dumps(
        {"type": "message", "message": {"role": "assistant", "content": [{"type": "thinking", "thinking": "work"}]}}
    )
    run = _SQLiteHostRun(tmp_path)
    with run.stub(agent_result=(0, _envelope([], final_text=envelope_answer), ""), transcript=transcript):
        output, _, _ = run.run()

    assert [item.type for item in output] == (["reasoning", "message"] if envelope_answer else ["reasoning"])
    assert output[0].summary[0].text == "work"
    if envelope_answer:
        assert output[1].content[0].text == envelope_answer


@pytest.mark.parametrize("exit_code", [0, 1, None])
def test_local_sqlite_terminal_id_requires_successful_run(tmp_path: Path, exit_code):
    run = _SQLiteHostRun(tmp_path)
    terminal_ids = []
    cli_result = (exit_code, "", "") if exit_code is not None else TimeoutError("openclaw timed out")
    with run.stub(agent_result=cli_result):
        output, _, _ = run.run(terminal_id_collector=terminal_ids.append)
    assert output[-1].content[0].text == "42"
    assert terminal_ids == (["resp-2"] if exit_code == 0 else [])


def test_local_session_discovered_by_mtime_cannot_supply_terminal_id(tmp_path: Path):
    run = _SQLiteHostRun(tmp_path, extra_args=["--session-key", "agent:main:main"])
    terminal_ids = []
    with run.stub(agent_result=(0, "", ""), exported_id="root", also_exported=["child"]):
        output, _, _ = run.run(terminal_id_collector=terminal_ids.append)
    assert output[-1].content[0].text == "child"
    assert not terminal_ids


def test_timed_out_run_reads_partial_sqlite_history_by_forced_session_id(tmp_path: Path) -> None:
    run = _SQLiteHostRun(tmp_path)
    with run.stub(agent_result=TimeoutError("openclaw timed out")):
        output, usage, _ = run.run()

    # No envelope names the session, so the forced id is the only link to the stopped run's history.
    assert [item.type for item in output] == ["function_call", "function_call_output", "message"]
    assert usage["input_tokens"] == 0 and usage["reasoning_tokens"] is None
    assert not run.work_dir.exists()


@pytest.mark.parametrize(
    "export_result",
    [(1, "", "sdk import failed"), TimeoutError("Timed out after 30s: node export_sessions.mjs")],
    ids=["exit_1", "timeout"],
)
def test_failed_sqlite_export_keeps_the_envelope_answer(tmp_path: Path, export_result, caplog) -> None:
    """An export failure after a finished run loses the tool calls, never the answer, even when the failed export
    left a transcript prefix behind: the response must keep the envelope's final answer."""
    run = _SQLiteHostRun(tmp_path)
    stdout = _envelope([{"text": "fallback"}], usage={"input": 3, "output": 2})
    with (
        caplog.at_level(logging.WARNING),
        patch.object(run.agent, "_workspace_root", return_value=run.work_dir),
        run.stub(agent_result=(0, stdout, ""), export_result=export_result),
    ):
        response = asyncio.run(run.agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="solve")))

    assert [item.content[0].text for item in response.output] == ["fallback"]
    assert response.usage.input_tokens == 3 and response.usage.output_tokens == 2
    assert "OpenClaw transcript export failed" in caplog.text
    assert not run.work_dir.exists()


@pytest.mark.parametrize("version", ["2026.6.11", "2026.9.5-beta.1", "latest"])
def test_local_max_checks_the_installer_override_before_seeding(monkeypatch, version):
    agent = _make_agent(openclaw_version="2026.11.5")
    monkeypatch.setenv("OPENCLAW_VERSION", version)
    with TestClient(agent.setup_webserver()) as client:
        response = client.post(
            "/run",
            json={
                "responses_create_params": {"input": "task"},
                "_ng_task_index": 1,
                "_ng_rollout_index": 2,
                "_ng_model_sampling": {"reasoning_effort": "max"},
            },
        )
    assert response.status_code == 422
    assert "max" in response.json()["detail"]
    agent.server_client.post.assert_not_called()


@pytest.mark.parametrize("override", [{"command": "/other/openclaw"}, {"env": {"PATH": "/other"}}])
def test_max_checks_the_actual_launcher_before_onboarding(tmp_path, override, monkeypatch):
    monkeypatch.delenv("OPENCLAW_VERSION", raising=False)
    run = _SQLiteHostRun(tmp_path, openclaw_version="2026.11.5", **override)
    execute = AsyncMock(return_value=(0, "OpenClaw 2026.9.4 (3a9d69d)", ""))
    with (
        model_sampling_context(encode_model_sampling(ModelCallSampling(reasoning_effort="max"))),
        patch.object(run.agent, "_run_exec", execute),
        pytest.raises(HTTPException, match="2026.9.4") as error,
    ):
        run.run()
    assert error.value.status_code == 422
    execute.assert_awaited_once()
    assert execute.await_args.args[0] == [*run.agent.config.command_parts, "--version"]


@pytest.mark.parametrize("effort", ["low", "none", "max", None])
@pytest.mark.parametrize("flag", [["--thinking", "medium"], ["--thinking=medium"]])
def test_host_solver_effort_respects_positional_separator(tmp_path, effort, flag):
    extra_args = [*flag, "--", "--thinking", "low"]
    run = _SQLiteHostRun(tmp_path, openclaw_version="2026.11.5", thinking="high", extra_args=extra_args)
    sampling = encode_model_sampling(ModelCallSampling(reasoning_effort=effort)) if effort else None
    with model_sampling_context(sampling), run.stub(agent_result=(0, '{"payloads":[{"text":"42"}]}', "")):
        run.run()
    options = run.agent_cmd[: run.agent_cmd.index("--")]
    expected = ["--thinking", "off" if effort == "none" else effort] if effort else flag
    assert options[-len(expected) :] == expected
    assert run.agent_cmd[run.agent_cmd.index("--") :] == ["--", "--thinking", "low"]
    assert run.agent.config.extra_args == extra_args


@pytest.mark.parametrize(
    ("extra_args", "forced"),
    [(["--verbose", "on"], True), (["--session-key", "agent:main:custom"], False), (["--to=+15555550123"], False)],
    ids=["unrelated_flags", "session_key", "recipient"],
)
def test_session_id_is_forced_unless_extra_args_choose_the_session(tmp_path: Path, extra_args, forced) -> None:
    run = _SQLiteHostRun(tmp_path, extra_args=extra_args)
    with run.stub(agent_result=TimeoutError("openclaw timed out"), exported_id=None if forced else "cli-chosen"):
        output, _, _ = run.run()

    assert ("--session-id" in run.agent_cmd) is forced
    assert run.agent_cmd[-len(extra_args) :] == extra_args
    # Without a forced id, the newest exported transcript is the stopped run's history.
    assert [item.type for item in output] == ["function_call", "function_call_output", "message"]


def test_export_uses_the_configured_command_as_its_launcher(tmp_path: Path) -> None:
    run = _SQLiteHostRun(tmp_path)
    (run.bin_dir / "openclaw").rename(run.bin_dir / "openclaw-pinned")
    run.agent.config.command = str(run.bin_dir / "openclaw-pinned")
    stdout = _envelope([{"text": "fallback"}], usage={"input": 3, "output": 2})
    with run.stub(agent_result=(0, stdout, "")):
        output, _, _ = run.run()

    assert run.export_call[0][2] == str(run.bin_dir / "openclaw-pinned")
    assert [item.type for item in output] == ["function_call", "function_call_output", "message"]


def test_export_runs_an_interpreter_command_with_its_entrypoint(tmp_path: Path) -> None:
    """`<node> <openclaw.mjs>` resolves the SDK from the entrypoint under that node, not from the interpreter."""
    run = _SQLiteHostRun(tmp_path)
    interpreter = tmp_path / "runtime/node/bin/node"
    entrypoint = tmp_path / "runtime/openclaw/node_modules/openclaw/openclaw.mjs"
    for path in (interpreter, entrypoint):
        path.parent.mkdir(parents=True)
        path.write_text("#!/bin/sh\nexit 0\n")
    interpreter.chmod(0o755)
    run.agent.config.command = f"{interpreter} {entrypoint}"
    stdout = _envelope([{"text": "fallback"}], usage={"input": 3, "output": 2})
    with run.stub(agent_result=(0, stdout, "")):
        output, _, _ = run.run()

    argv = run.export_call[0]
    assert (argv[0], argv[2]) == (str(interpreter), str(entrypoint))
    assert [item.type for item in output] == ["function_call", "function_call_output", "message"]


def test_package_runner_command_skips_the_export_and_keeps_the_envelope_answer(tmp_path: Path, caplog) -> None:
    """`npx openclaw` picks the package by npm's rules, so no entrypoint is known and the export is skipped."""
    run = _SQLiteHostRun(tmp_path)
    (run.bin_dir / "npx").write_text("#!/bin/sh\nexit 0\n")
    (run.bin_dir / "npx").chmod(0o755)
    run.agent.config.command = "npx openclaw"
    stdout = _envelope([{"text": "fallback"}], usage={"input": 3, "output": 2})
    with caplog.at_level(logging.WARNING), run.stub(agent_result=(0, stdout, "")):
        output, _, _ = run.run()

    assert run.export_call is None
    assert [item.content[0].text for item in output] == ["fallback"]
    assert "OpenClaw transcript export skipped" in caplog.text


@pytest.mark.parametrize("extra_args", [["--session-id", "root"], ["--session-id=root"]], ids=["separate", "inline"])
def test_stopped_run_reads_the_session_id_given_in_extra_args(tmp_path: Path, extra_args) -> None:
    """A stopped run has no envelope: the id from extra_args, not the newest exported file, names its history."""
    run = _SQLiteHostRun(tmp_path, extra_args=extra_args)
    collector = MagicMock()
    with run.stub(agent_result=TimeoutError("openclaw timed out"), exported_id="root", also_exported=("child",)):
        output, _, _ = run.run(observation_collector=collector)

    assert run.agent_cmd[-len(extra_args) :] == extra_args
    assert run.agent_cmd.count("--session-id") == extra_args.count("--session-id")
    assert output[-1].content[0].text == "42"
    assert collector.call_args.args[0] == "root"


def test_missing_node_skips_the_export_and_keeps_the_envelope_answer(tmp_path: Path, caplog) -> None:
    run = _SQLiteHostRun(tmp_path)
    (run.bin_dir / "node").unlink()
    stdout = _envelope([{"text": "fallback"}], usage={"input": 3, "output": 2})
    with (
        caplog.at_level(logging.WARNING),
        patch.dict(os.environ, {"PATH": str(tmp_path / "empty")}),
        run.stub(agent_result=(0, stdout, "")),
    ):
        output, _, _ = run.run()

    assert run.export_call is None
    assert [item.content[0].text for item in output] == ["fallback"]
    assert "OpenClaw transcript export skipped" in caplog.text


@pytest.mark.parametrize(
    ("reasoning", "expected"),
    [((7, 5), 12), ((0, 0), 0), ((7, None), None), ((None, None), None)],
)
def test_host_reasoning_tokens_come_from_per_call_transcript_counts(tmp_path: Path, reasoning, expected) -> None:
    run = _SQLiteHostRun(tmp_path)
    # The envelope total counts a call without a count as zero, so it is ignored.
    stdout = _envelope([{"text": "42"}], usage={"input": 6, "output": 4, "reasoningTokens": 99})
    with (
        patch.object(run.agent, "_workspace_root", return_value=run.work_dir),
        run.stub(agent_result=(0, stdout, ""), reasoning=reasoning),
    ):
        response = asyncio.run(run.agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="solve")))

    assert response.usage.output_tokens_details.reasoning_tokens == expected


def test_envelope_reasoning_total_is_not_reported() -> None:
    _, usage = parse_openclaw_output(
        _envelope([{"text": "ok"}], usage={"input": 5, "output": 9, "reasoningTokens": 7})
    )
    assert usage["reasoning_tokens"] is None


def test_generated_config_requests_streaming_usage_and_keeps_tools_direct() -> None:
    agent = _make_agent(model_server=ModelServerRef(type="responses_api_models", name="policy_model"))
    with patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"):
        cfg = agent._build_openclaw_config({})
    assert cfg["models"]["providers"]["nemo"]["models"][0]["compat"] == {"supportsUsageInStreaming": True}
    # 2026.11.5 would otherwise hide MCP and other non-coding tools behind tool_search.
    assert cfg["tools"]["toolSearch"] is False
    agent.config.openclaw_config = {"tools": {"toolSearch": True}}
    with patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"):
        assert agent._build_openclaw_config({})["tools"]["toolSearch"] is True


def test_replay_profile_sets_up_both_sides_of_the_tool_followup() -> None:
    profile = yaml.safe_load((Path(__file__).parents[1] / "configs/profiles/replay_reasoning.yaml").read_text())
    model_settings = profile["policy_model"]["responses_api_models"]["vllm_model"]
    assert model_settings["uses_reasoning_parser"] and model_settings["separate_reasoning_in_chat_replies"]
    assert model_settings["use_completions_api"] is False
    agent = _make_agent(
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        **profile["openclaw_agent"]["responses_api_agents"]["openclaw_agent"],
    )
    assert agent.config.thinking == "off"
    with patch.object(agent, "_resolve_model_base_url", return_value="http://model/v1"):
        cfg = agent._build_openclaw_config({})
    assert cfg["models"]["providers"]["nemo"]["models"][0]["compat"] == {
        "supportsUsageInStreaming": True,
        "requiresReasoningContentOnAssistantMessages": True,
    }
