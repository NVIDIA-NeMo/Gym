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
import io
import json
import tarfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import orjson
import pytest
import yaml
from fastapi import Request
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from nemo_gym.agents import AgentSeedSessionRequest
from nemo_gym.client import ServerClient
from nemo_gym.config import SKILLS_REF_KEY_NAME
from nemo_gym.core import (
    ModelCallSampling,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseOutputMessage,
    encode_model_sampling,
    model_sampling_context,
    skip_token_capture_context,
)
from nemo_gym.models import AnthropicConverter
from nemo_gym.models.token_capture import TokenEntry, resolve_terminal, stamp_continuation
from nemo_gym.trajectory import AgentInvocation, ContextCompactionObservation, transcript_to_atif
from responses_api_agents.claude_code_agent import sandbox as adapter
from responses_api_agents.claude_code_agent.app import (
    ClaudeCodeAgent,
    ClaudeCodeAgentConfig,
    ClaudeCodeAgentRunRequest,
    ModelServerRef,
    ResourcesServerRef,
    _extract_instruction,
    _invocation_outcome,
    parse_stream_json,
)
from responses_api_agents.claude_code_agent.observability import (
    TESTED_CLAUDE_CODE_VERSION,
    extract_claude_code_observations,
    read_transcripts,
)
from responses_api_agents.claude_code_agent.parsing import ToolResultAdditions, tool_result_additions


def _write_skill_dir(root: Path, name: str = "cot_enhanced") -> Path:
    skills_dir = root / "variant_a"
    skill = skills_dir / name
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(f"---\nname: {name}\ndescription: A skill.\n---\n# Body\n")
    return skills_dir


def _config(**kwargs) -> ClaudeCodeAgentConfig:
    kwargs.setdefault("resources_server", ResourcesServerRef(type="resources_servers", name=""))
    # Direct-path agents refuse to run without a key; model_server/anthropic_base_url tests ignore it.
    kwargs.setdefault("anthropic_api_key", "test-key")  # pragma: allowlist secret
    return ClaudeCodeAgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        **kwargs,
    )


@pytest.fixture(autouse=True)
def no_host_install(monkeypatch):
    # These tests exercise invocation behavior without installing the external CLI.
    monkeypatch.setattr("responses_api_agents.claude_code_agent.app.ensure_claude_code", lambda version: None)


def _make_agent(**kwargs) -> ClaudeCodeAgent:
    return ClaudeCodeAgent(config=_config(**kwargs), server_client=MagicMock(spec=ServerClient))


def _event(type_: str, **kwargs) -> str:
    return json.dumps({"type": type_, **kwargs})


def _output(*events: str) -> list:
    return parse_stream_json("\n".join(events))[0]


class FakeAioHTTPResponse:
    ok = True

    def __init__(self, payload: dict, cookies: dict | None = None):
        self.payload = payload
        self.cookies = cookies or {}

    async def read(self) -> bytes:
        return json.dumps(self.payload).encode()


class TestSanity:
    def test_config_defaults(self) -> None:
        cfg = _config()
        assert cfg.concurrency == 32
        assert cfg.max_turns == 30
        assert cfg.timeout == 300
        assert cfg.model == "claude-sonnet-4-6"

    def test_runtime_capability_defaults(self) -> None:
        cfg = _config()
        assert cfg.bare is True
        assert cfg.mcp_config is None
        assert cfg.settings is None

    def test_semaphore_initialized(self) -> None:
        agent = _make_agent(concurrency=4)
        assert agent.sem._value == 4


class TestBuildCommand:
    def test_default_passes_bare(self) -> None:
        agent = _make_agent()
        cmd = agent._build_command("claude-sonnet-4-6", "do the thing")
        assert "--bare" in cmd
        assert "--mcp-config" not in cmd
        # instruction is the final positional after the `--` separator
        assert cmd[-2:] == ["--", "do the thing"]
        assert cmd[:6] == [
            "claude",
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--dangerously-skip-permissions",
        ]

    def test_bare_false_omits_flag(self) -> None:
        agent = _make_agent(bare=False)
        cmd = agent._build_command("m", "x")
        assert "--bare" not in cmd

    def test_mcp_config_passed_independently_of_bare(self) -> None:
        agent = _make_agent(mcp_config="/path/to/mcp.json")
        cmd = agent._build_command("m", "x")
        # --mcp-config is explicit, so it coexists with the default --bare
        assert "--bare" in cmd
        assert cmd[cmd.index("--mcp-config") + 1] == "/path/to/mcp.json"

    def test_dynamic_mcp_config_overrides_static_for_command(self) -> None:
        agent = _make_agent(mcp_config="/path/to/static.json")
        cmd = agent._build_command("m", "x", mcp_config="/tmp/dynamic.json")
        assert cmd[cmd.index("--mcp-config") + 1] == "/tmp/dynamic.json"

    def test_skills_active_forces_bare_off(self) -> None:
        # Default config has bare=True, but staged skills must be discoverable, so --bare is dropped.
        agent = _make_agent()
        cmd = agent._build_command("m", "x", skills_active=True)
        assert "--bare" not in cmd

    def test_skills_inactive_keeps_bare(self) -> None:
        agent = _make_agent()
        cmd = agent._build_command("m", "x", skills_active=False)
        assert "--bare" in cmd

    def test_optional_flags_threaded_through(self) -> None:
        agent = _make_agent(
            allowed_tools="Bash,Read",
            disallowed_tools="Write",
            tools="Bash,Read",
            session_name="Conformance check",
            thinking="enabled",
            max_thinking_tokens=1024,
            max_turns=7,
        )
        cmd = agent._build_command("m", "x", system_prompt="be terse")
        assert cmd[cmd.index("--allowedTools") + 1] == "Bash,Read"
        assert cmd[cmd.index("--disallowedTools") + 1] == "Write"
        assert cmd[cmd.index("--tools") + 1] == "Bash,Read"
        assert cmd[cmd.index("--name") + 1] == "Conformance check"
        assert cmd[cmd.index("--thinking") + 1] == "enabled"
        assert cmd[cmd.index("--max-thinking-tokens") + 1] == "1024"
        assert cmd[cmd.index("--max-turns") + 1] == "7"
        assert cmd[cmd.index("--append-system-prompt") + 1] == "be terse"


class TestBuildSettings:
    def test_default_disables_telemetry(self) -> None:
        agent = _make_agent()
        settings = agent._build_settings()
        assert settings["env"]["CLAUDE_CODE_ENABLE_TELEMETRY"] == "0"
        assert settings["env"]["CLAUDE_CODE_ATTRIBUTION_HEADER"] == "0"
        assert set(settings.keys()) == {"env"}

    @pytest.mark.parametrize("inline", [False, True])
    def test_user_settings_merged_preserving_telemetry(self, tmp_path: Path, inline: bool) -> None:
        settings_file = tmp_path / "settings.json"
        settings_file.write_text(json.dumps({"env": {"FOO": "bar"}, "permissions": {"allow": ["Bash"]}}))
        agent = _make_agent(settings=json.loads(settings_file.read_text()) if inline else str(settings_file))
        settings = agent._build_settings()
        # user env layered on top of telemetry defaults
        assert settings["env"]["FOO"] == "bar"
        assert settings["env"]["CLAUDE_CODE_ENABLE_TELEMETRY"] == "0"
        # non-env top-level keys passed through
        assert settings["permissions"] == {"allow": ["Bash"]}

    def test_user_settings_can_override_telemetry(self, tmp_path: Path) -> None:
        settings_file = tmp_path / "settings.json"
        settings_file.write_text(json.dumps({"env": {"CLAUDE_CODE_ENABLE_TELEMETRY": "1"}}))
        agent = _make_agent(settings=str(settings_file))
        settings = agent._build_settings()
        assert settings["env"]["CLAUDE_CODE_ENABLE_TELEMETRY"] == "1"


class TestSetupConfigDir:
    def test_creates_dir_with_settings(self, tmp_path: Path) -> None:
        agent = _make_agent()
        with patch("responses_api_agents.claude_code_agent.app.Path.home", return_value=tmp_path):
            config_dir = agent._setup_config_dir()
        try:
            settings_path = config_dir / "settings.json"
            assert settings_path.is_file()
            written = json.loads(settings_path.read_text())
            assert written["env"]["CLAUDE_CODE_ENABLE_TELEMETRY"] == "0"
        finally:
            import shutil as _shutil

            _shutil.rmtree(config_dir, ignore_errors=True)

    def test_stages_skills_into_config_dir(self, tmp_path: Path) -> None:
        skills_dir = _write_skill_dir(tmp_path)
        home = tmp_path / "home"
        home.mkdir()
        agent = _make_agent()
        with patch("responses_api_agents.claude_code_agent.app.Path.home", return_value=home):
            config_dir = agent._setup_config_dir(skills_path=str(skills_dir))
        try:
            assert (config_dir / "skills" / "cot_enhanced" / "SKILL.md").is_file()
        finally:
            import shutil as _shutil

            _shutil.rmtree(config_dir, ignore_errors=True)


class _FakeHttpResp:
    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.cookies: dict = {}
        self.ok = True

    async def read(self) -> bytes:
        return orjson.dumps(self._payload)


def _gym_response(text: str = "done") -> dict:
    return {
        "id": "resp_x",
        "created_at": 0.0,
        "model": "claude-sonnet-4-6",
        "object": "response",
        "output": [
            {
                "id": "msg_x",
                "content": [{"annotations": [], "text": text, "type": "output_text"}],
                "role": "assistant",
                "status": "completed",
                "type": "message",
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 1,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 1,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 2,
        },
    }


def _seed_and_verify_post():
    async def _post(server_name, url_path, json=None, cookies=None, **kw):
        if url_path == "/verify":
            return _FakeHttpResp(
                {"responses_create_params": {"input": []}, "response": _gym_response(), "reward": 1.0}
            )
        return _FakeHttpResp({})

    return AsyncMock(side_effect=_post)


class TestRunForwardsSkillsPath:
    def _run(self, agent: ClaudeCodeAgent, body: ClaudeCodeAgentRunRequest, run_claude_code: AsyncMock):
        agent.server_client.post = _seed_and_verify_post()
        req = MagicMock()
        req.cookies = {}
        with patch.object(
            ClaudeCodeAgent,
            "_run_claude_code",
            run_claude_code,
        ):
            return asyncio.run(agent.run(req, body))

    def test_skills_ref_path_forwarded(self) -> None:
        agent = _make_agent()
        run_claude_code = AsyncMock(
            return_value=([], "claude-sonnet-4-6", {"status": "incomplete", "error_type": "result_missing"})
        )
        body = ClaudeCodeAgentRunRequest.model_validate(
            {
                "responses_create_params": {"input": []},
                SKILLS_REF_KEY_NAME: {"path": "skills/variant_a/", "hash": "abc123", "skills": []},
            }
        )

        self._run(agent, body, run_claude_code)

        assert run_claude_code.call_args.kwargs["skills_path"] == "skills/variant_a/"

    def test_no_skills_ref_forwards_none(self) -> None:
        agent = _make_agent()
        agent.server_client.global_config_dict = {"skills": {"path": "must-not-be-staged"}}
        run_claude_code = AsyncMock(
            return_value=([], "claude-sonnet-4-6", {"status": "incomplete", "error_type": "result_missing"})
        )
        body = ClaudeCodeAgentRunRequest.model_validate({"responses_create_params": {"input": []}})

        result = self._run(agent, body, run_claude_code)

        assert run_claude_code.call_args.kwargs["skills_path"] is None
        assert "ng_agent_observations" not in result.model_dump(mode="json")
        assert result.turns_used == 1
        assert result.finished_naturally is True


class TestObservability:
    def test_run_returns_observations_when_enabled(self, tmp_path: Path) -> None:
        agent = _make_agent(model_server=ModelServerRef(type="responses_api_models", name="policy"))
        agent.server_client.global_config_dict = {"observability_enabled": True}
        agent.server_client.post = _seed_and_verify_post()

        async def run_claude_code(*args, observation_collector=None, **kwargs):
            transcript = tmp_path / "projects" / "session.jsonl"
            transcript.parent.mkdir(parents=True)
            transcript.write_text(
                json.dumps(
                    {
                        "type": "assistant",
                        "sessionId": "session-1",
                        "timestamp": "2026-07-22T10:00:00Z",
                        "uuid": "event-1",
                        "message": {
                            "role": "assistant",
                            "id": "msg-1",
                            "content": [{"type": "text", "text": "done"}],
                        },
                    }
                )
            )
            run_metadata = {
                "status": "completed",
                "duration_ms": 123.0,
                "num_turns": 7,
                "subtype": "success",
                "is_error": False,
                "compaction_attempts": [{"invocation_id": "session-1", "outcome": "failed"}],
            }
            observation_collector(read_transcripts(tmp_path), run_metadata)
            return (
                _output(_event("assistant", message={"content": [{"type": "text", "text": "done"}]})),
                "model",
                run_metadata,
            )

        request = MagicMock()
        request.cookies = {}
        body = ClaudeCodeAgentRunRequest.model_validate(
            {
                "responses_create_params": {"input": "solve"},
                "_ng_task_index": 1,
                "_ng_rollout_index": 2,
            }
        )
        with patch.object(ClaudeCodeAgent, "_run_claude_code", run_claude_code):
            result = asyncio.run(agent.run(request, body))

        observations = result.ng_agent_observations
        assert observations is not None
        invocation = next(record for record in observations.records if isinstance(record, AgentInvocation))
        assert invocation.invocation_id == "session-1"
        assert invocation.status == "completed"
        assert invocation.duration_ms == 123
        assert invocation.model_calls[0].response_id == "msg-1"
        compaction = next(
            record for record in observations.records if isinstance(record, ContextCompactionObservation)
        )
        assert compaction.invocation_id == "session-1"
        assert compaction.outcome == "failed"
        assert result.turns_used == 1
        assert result.finished_naturally is True
        assert {
            "compaction_before_model_call_unavailable",
            "compaction_after_model_call_unavailable",
            "compaction_model_call_reference_unavailable",
            "no_sandbox_runtime",
        } <= {gap.code for gap in observations.gaps}


class TestRunClaudeCode:
    def test_wires_command_env_and_cleans_up(self, tmp_path: Path) -> None:
        agent = _make_agent(mcp_config="/path/to/mcp.json")
        captured: dict = {}

        class FakeProc:
            returncode = 0

            async def communicate(self):
                return (
                    b'{"type":"result","subtype":"success","is_error":false,'
                    b'"usage":{"input_tokens":3,"output_tokens":4}}\n',
                    b"",
                )

        async def fake_exec(*cmd, **kwargs):
            env = kwargs["env"]
            config_dir = env["CLAUDE_CONFIG_DIR"]
            captured["cmd"] = list(cmd)
            captured["config_dir"] = config_dir
            # the staged dir + settings must exist while the subprocess runs
            captured["dir_exists_during_run"] = (Path(config_dir) / "settings.json").is_file()
            captured["sandbox"] = env.get("IS_SANDBOX")
            captured["background_tasks_disabled"] = env.get("CLAUDE_CODE_DISABLE_BACKGROUND_TASKS")
            return FakeProc()

        with (
            patch("responses_api_agents.claude_code_agent.app.Path.home", return_value=tmp_path),
            patch("responses_api_agents.claude_code_agent.app.asyncio.create_subprocess_exec", fake_exec),
        ):
            output_items, model, metadata = asyncio.run(agent._run_claude_code("hello", system_prompt="be terse"))

        assert "claude" in captured["cmd"][0]
        assert "--mcp-config" in captured["cmd"]
        assert "be terse" in captured["cmd"]
        assert captured["sandbox"] == "1"
        assert captured["background_tasks_disabled"] == "1"
        assert captured["dir_exists_during_run"] is True
        # config dir is removed after the run (no leakage between rollouts)
        assert not Path(captured["config_dir"]).exists()
        assert output_items == []
        assert model == "claude-sonnet-4-6"
        assert metadata["status"] == "completed"

    def test_skills_staged_and_bare_dropped(self, tmp_path: Path) -> None:
        skills_dir = _write_skill_dir(tmp_path)
        home = tmp_path / "home"
        home.mkdir()
        agent = _make_agent()  # bare defaults to True
        captured: dict = {}

        class FakeProc:
            returncode = 0

            async def communicate(self):
                return b'{"type":"result","usage":{"input_tokens":1,"output_tokens":1}}\n', b""

        async def fake_exec(*cmd, **kwargs):
            config_dir = Path(kwargs["env"]["CLAUDE_CONFIG_DIR"])
            captured["cmd"] = list(cmd)
            captured["skill_staged"] = (config_dir / "skills" / "cot_enhanced" / "SKILL.md").is_file()
            return FakeProc()

        with (
            patch("responses_api_agents.claude_code_agent.app.Path.home", return_value=home),
            patch("responses_api_agents.claude_code_agent.app.asyncio.create_subprocess_exec", fake_exec),
        ):
            asyncio.run(agent._run_claude_code("hello", skills_path=str(skills_dir)))

        assert captured["skill_staged"] is True
        # skills present => --bare must be dropped even though config.bare is True
        assert "--bare" not in captured["cmd"]

    def test_bad_skills_path_does_not_leak_config_dir(self, tmp_path: Path) -> None:
        # stage_skills raises for a missing skills dir; the partially-created config dir must
        # still be cleaned up (setup happens inside the try whose finally rmtree's it).
        home = tmp_path / "home"
        home.mkdir()
        agent = _make_agent()

        with patch("responses_api_agents.claude_code_agent.app.Path.home", return_value=home):
            with pytest.raises(ValueError):
                asyncio.run(agent._run_claude_code("hello", skills_path=str(tmp_path / "does_not_exist")))

        leaked = home / ".claude_code_agent"
        assert not leaked.exists() or not any(leaked.iterdir())

    def test_timeout_keeps_the_partial_transcript(self, tmp_path: Path) -> None:
        agent = _make_agent(timeout=1)
        state = {"killed": False, "communicate_calls": 0}

        class SlowProc:
            returncode = None

            def kill(self):
                state["killed"] = True

            async def communicate(self):
                state["communicate_calls"] += 1
                return (
                    "\n".join(
                        [
                            _event("system", subtype="status", status="compacting", session_id="session-1"),
                            _event("assistant", message={"content": [{"type": "text", "text": "partial"}]}),
                        ]
                    ).encode(),
                    b"",
                )

        async def fake_exec(*cmd, **kwargs):
            return SlowProc()

        async def fake_wait_for(coro, timeout):
            raise asyncio.TimeoutError

        with (
            patch("responses_api_agents.claude_code_agent.app.Path.home", return_value=tmp_path),
            patch("responses_api_agents.claude_code_agent.app.asyncio.create_subprocess_exec", fake_exec),
            patch("responses_api_agents.claude_code_agent.app.asyncio.wait_for", fake_wait_for),
        ):
            output_items, model, metadata = asyncio.run(agent._run_claude_code("hello"))

        assert output_items == _output(_event("assistant", message={"content": [{"type": "text", "text": "partial"}]}))
        assert state == {"killed": True, "communicate_calls": 1}
        assert model == "claude-sonnet-4-6"
        assert metadata["status"] == "incomplete"
        assert metadata["error_type"] == "timeout"
        assert metadata["duration_ms"] >= 0
        assert metadata["compaction_attempts"] == [{"invocation_id": "session-1", "outcome": "unknown"}]

    def test_cancellation_stops_process_before_observation_cleanup(self, tmp_path: Path) -> None:
        agent = _make_agent()
        state: list[str] = []

        async def run() -> None:
            communicating = asyncio.Event()
            stopped = asyncio.Event()

            class SlowProc:
                returncode = None

                def kill(self):
                    state.append("kill")
                    self.returncode = -9
                    stopped.set()

                async def communicate(self):
                    state.append("communicate")
                    communicating.set()
                    await stopped.wait()
                    state.append("stopped")
                    return b"", b""

            async def fake_exec(*cmd, **kwargs):
                return SlowProc()

            def read(config_dir: Path):
                # The transcripts are read once the CLI has stopped and before its config dir is removed.
                assert config_dir.exists()
                state.append("read")
                return read_transcripts(config_dir)

            def collect(transcripts, metadata: dict) -> None:
                state.append("collect")

            with (
                patch("responses_api_agents.claude_code_agent.app.Path.home", return_value=tmp_path),
                patch("responses_api_agents.claude_code_agent.app.asyncio.create_subprocess_exec", fake_exec),
                patch("responses_api_agents.claude_code_agent.app.read_transcripts", side_effect=read),
            ):
                task = asyncio.create_task(agent._run_claude_code("hello", observation_collector=collect))
                await communicating.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

        asyncio.run(run())

        assert state == ["communicate", "kill", "stopped", "read", "collect"]

    def test_collects_observations_before_cleanup(self, tmp_path: Path) -> None:
        agent = _make_agent()
        captured: dict = {}
        event_loop_thread = threading.get_ident()

        class FakeProc:
            returncode = 0

            async def communicate(self):
                return b'{"type":"result","subtype":"success","is_error":false,"usage":{}}\n', b""

        async def fake_exec(*cmd, **kwargs):
            config_dir = Path(kwargs["env"]["CLAUDE_CONFIG_DIR"])
            transcript = config_dir / "projects" / "run.jsonl"
            transcript.parent.mkdir(parents=True)
            transcript.write_text(
                json.dumps(
                    {
                        "type": "assistant",
                        "sessionId": "session-1",
                        "timestamp": "2026-07-22T10:00:00Z",
                        "uuid": "event-1",
                        "message": {
                            "role": "assistant",
                            "id": "msg-1",
                            "content": [{"type": "text", "text": "done"}],
                        },
                    }
                )
            )
            captured["config_dir"] = config_dir
            return FakeProc()

        def collect(transcripts, run_metadata: dict) -> None:
            captured["collector_thread"] = threading.get_ident()
            captured["observations"] = extract_claude_code_observations(
                transcripts=transcripts,
                root_status=run_metadata["status"],
            )

        with (
            patch("responses_api_agents.claude_code_agent.app.Path.home", return_value=tmp_path),
            patch("responses_api_agents.claude_code_agent.app.asyncio.create_subprocess_exec", fake_exec),
        ):
            asyncio.run(agent._run_claude_code("hello", observation_collector=collect))

        invocation = next(record for record in captured["observations"].records if isinstance(record, AgentInvocation))
        assert invocation.invocation_id == "session-1"
        assert invocation.status == "completed"
        assert captured["collector_thread"] != event_loop_thread
        assert not captured["config_dir"].exists()


class TestRolloutMCPConfig:
    def test_no_metadata_preserves_static_config(self, tmp_path: Path) -> None:
        agent = _make_agent(mcp_config="/path/to/static.json")
        assert agent._write_rollout_mcp_config({}, tmp_path) is None

    def test_writes_rollout_mcp_config_with_session_header(self, tmp_path: Path) -> None:
        agent = _make_agent(resources_server=ResourcesServerRef(type="resources_servers", name="example_mcp_weather"))
        agent.server_client.global_config_dict = {
            "example_mcp_weather": {
                "resources_servers": {
                    "example_mcp_weather": {
                        "host": "127.0.0.1",
                        "port": 8123,
                    }
                }
            }
        }
        agent.server_client._build_server_base_url.side_effect = lambda cfg: f"http://{cfg['host']}:{cfg['port']}"

        config_path = agent._write_rollout_mcp_config(
            {
                "mcp": {
                    "server_name": "example_mcp_weather",
                    "url_path": "/mcp",
                    "headers": {"X-NeMo-Gym-Session-Token": "secret-token"},
                }
            },
            tmp_path,
        )

        assert config_path is not None
        config = json.loads(Path(config_path).read_text())
        server = config["mcpServers"]["example_mcp_weather"]
        assert server["type"] == "http"
        assert server["url"] == "http://127.0.0.1:8123/mcp"
        assert server["headers"]["X-NeMo-Gym-Session-Token"] == "secret-token"

    def test_merges_static_mcp_config_when_metadata_present(self, tmp_path: Path) -> None:
        static_config = tmp_path / "static_mcp.json"
        static_config.write_text(json.dumps({"mcpServers": {"static": {"type": "stdio", "command": "server"}}}))
        agent = _make_agent(
            mcp_config=str(static_config),
            resources_server=ResourcesServerRef(type="resources_servers", name="example_mcp_weather"),
        )
        agent.server_client.global_config_dict = {
            "example_mcp_weather": {
                "resources_servers": {
                    "example_mcp_weather": {
                        "host": "127.0.0.1",
                        "port": 8123,
                    }
                }
            }
        }
        agent.server_client._build_server_base_url.side_effect = lambda cfg: f"http://{cfg['host']}:{cfg['port']}"

        config_path = agent._write_rollout_mcp_config(
            {
                "mcp": {
                    "server_name": "dynamic",
                    "url_path": "/mcp",
                    "headers": {"X-NeMo-Gym-Session-Token": "tok"},
                }
            },
            tmp_path / "run",
        )

        config = json.loads(Path(config_path).read_text())
        assert "static" in config["mcpServers"]
        assert config["mcpServers"]["dynamic"]["headers"]["X-NeMo-Gym-Session-Token"] == "tok"

    def test_run_passes_generated_mcp_config(self, tmp_path: Path) -> None:
        agent = _make_agent(resources_server=ResourcesServerRef(type="resources_servers", name="example_mcp_weather"))
        agent.server_client.global_config_dict = {
            "example_mcp_weather": {
                "resources_servers": {
                    "example_mcp_weather": {
                        "host": "127.0.0.1",
                        "port": 8123,
                    }
                }
            }
        }
        agent.server_client._build_server_base_url.side_effect = lambda cfg: f"http://{cfg['host']}:{cfg['port']}"

        async def fake_post(server_name, url_path, json=None, cookies=None):
            if url_path == "/seed_session":
                return FakeAioHTTPResponse(
                    {
                        "mcp": {
                            "server_name": "example_mcp_weather",
                            "url_path": "/mcp",
                            "headers": {"X-NeMo-Gym-Session-Token": "tok"},
                        }
                    },
                    cookies={"session": "abc"},
                )
            if url_path == "/verify":
                return FakeAioHTTPResponse(json | {"reward": 1.0})
            raise AssertionError(f"unexpected post: {server_name} {url_path}")

        captured: dict = {}

        async def fake_run_claude_code(instruction, system_prompt=None, mcp_config=None, **kwargs):
            captured["instruction"] = instruction
            captured["mcp_config"] = mcp_config
            captured["config_exists_during_run"] = Path(mcp_config).is_file()
            captured["config"] = json.loads(Path(mcp_config).read_text())
            return (
                _output(
                    _event(
                        "assistant",
                        message={"content": [{"type": "text", "text": "The weather in Paris is sunny and 72 F."}]},
                    )
                ),
                "claude-sonnet-4-6",
                {"status": "completed"},
            )

        agent.server_client.post.side_effect = fake_post
        object.__setattr__(agent, "_run_claude_code", fake_run_claude_code)
        request = MagicMock(spec=Request)
        request.cookies = {}
        body = ClaudeCodeAgentRunRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="use the weather tool"),
            expected_city="Paris",
        )

        result = asyncio.run(agent.run(request, body))

        assert result.reward == 1.0
        assert captured["instruction"] == "use the weather tool"
        assert captured["config_exists_during_run"] is True
        server = captured["config"]["mcpServers"]["example_mcp_weather"]
        assert server["url"] == "http://127.0.0.1:8123/mcp"
        assert server["headers"]["X-NeMo-Gym-Session-Token"] == "tok"
        assert not Path(captured["mcp_config"]).exists()

    def test_run_threads_session_cookie_seed_to_verify(self, tmp_path: Path) -> None:
        agent = _make_agent(resources_server=ResourcesServerRef(type="resources_servers", name="example_mcp_weather"))
        agent.server_client.global_config_dict = {
            "example_mcp_weather": {"resources_servers": {"example_mcp_weather": {"host": "127.0.0.1", "port": 8123}}}
        }
        agent.server_client._build_server_base_url.side_effect = lambda cfg: f"http://{cfg['host']}:{cfg['port']}"

        captured: dict = {}

        async def fake_post(server_name, url_path, json=None, cookies=None):
            if url_path == "/seed_session":
                # the resources server sets a session cookie on the seed response
                return FakeAioHTTPResponse(
                    {
                        "mcp": {
                            "server_name": "example_mcp_weather",
                            "url_path": "/mcp",
                            "headers": {"X-NeMo-Gym-Session-Token": "tok"},
                        }
                    },
                    cookies={"session": "sess-cookie"},
                )
            if url_path == "/verify":
                captured["verify_cookies"] = cookies
                return FakeAioHTTPResponse(json | {"reward": 1.0})
            raise AssertionError(f"unexpected post: {server_name} {url_path}")

        async def fake_run_claude_code(instruction, system_prompt=None, mcp_config=None, **kwargs):
            captured["config_token"] = json.loads(Path(mcp_config).read_text())["mcpServers"]["example_mcp_weather"][
                "headers"
            ]["X-NeMo-Gym-Session-Token"]
            return (
                _output(_event("assistant", message={"content": [{"type": "text", "text": "ok"}]})),
                "claude-sonnet-4-6",
                {"status": "completed"},
            )

        agent.server_client.post.side_effect = fake_post
        object.__setattr__(agent, "_run_claude_code", fake_run_claude_code)
        request = MagicMock(spec=Request)
        request.cookies = {}
        body = ClaudeCodeAgentRunRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="use the weather tool"),
            verifier_metadata={"expected_city": "Paris"},
        )

        asyncio.run(agent.run(request, body))

        # the cookie set on /seed_session is threaded into the /verify call (same rollout session),
        # and the per-rollout token from seed metadata reaches the generated MCP config.
        assert captured["verify_cookies"] == {"session": "sess-cookie"}
        assert captured["config_token"] == "tok"


class TestRolloutCorrelation:
    """The CLI streams /v1/messages, so correlation rides on the ANTHROPIC_BASE_URL path prefix."""

    def _fake_proc(self):
        class FakeProc:
            returncode = 0

            async def communicate(self):
                return b'{"type":"result","usage":{"input_tokens":1,"output_tokens":1}}\n', b""

        return FakeProc()

    def _run_and_capture_base_url(self, agent, tmp_path: Path, **run_kwargs) -> str | None:
        captured: dict = {}

        async def fake_exec(*cmd, **kwargs):
            captured["base_url"] = kwargs["env"].get("ANTHROPIC_BASE_URL")
            return self._fake_proc()

        with (
            patch("responses_api_agents.claude_code_agent.app.Path.home", return_value=tmp_path),
            patch.object(agent, "_resolve_base_url", return_value="http://model-server:9000"),
            patch("responses_api_agents.claude_code_agent.app.asyncio.create_subprocess_exec", fake_exec),
        ):
            asyncio.run(agent._run_claude_code("hi", **run_kwargs))
        return captured["base_url"]

    def test_base_url_correlation(self, tmp_path: Path) -> None:
        agent = _make_agent(model_server=ModelServerRef(type="responses_api_models", name="policy_model"))
        base_url = self._run_and_capture_base_url(agent, tmp_path, rollout_id="task3-roll1")
        # The CLI appends ``/v1/messages``.
        # The server strips the rollout prefix and uses its id for correlation.
        assert base_url == "http://model-server:9000/ng-rollout/task3-roll1"

        with patch.object(agent, "_resolve_base_url", return_value="http://model-server:9000"):
            assert agent._resolve_call_base_url(None) == "http://model-server:9000"

        # A real Anthropic endpoint has no prefix-stripping middleware.
        anthropic = _make_agent(anthropic_base_url="https://api.anthropic.com")
        assert anthropic._resolve_call_base_url("t3-r1") == "https://api.anthropic.com"

    def test_training_capture_intent_reaches_the_cli_base_url(self, tmp_path: Path) -> None:
        agent = _make_agent(
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
            token_id_capture=True,
        )
        agent.server_client.global_config_dict = {"token_id_capture": {"enabled": True}}

        base_url = self._run_and_capture_base_url(agent, tmp_path, rollout_id="task3-roll1")

        assert base_url == "http://model-server:9000/ng-rollout/task3-roll1/training-token-capture"

    @pytest.mark.parametrize(
        ("skip_token_capture", "base_url"),
        [
            (False, "http://model-server:9000/ng-rollout/val-0/training-token-capture"),
            # The rollout keeps its prefix and drops only the training tag.
            (True, "http://model-server:9000/ng-rollout/val-0"),
        ],
    )
    def test_a_run_follows_its_rollout_setting(self, tmp_path: Path, skip_token_capture: bool, base_url: str) -> None:
        # Through the /run route, which reads the row's setting; the agent builds the URL from its own config.
        agent = _make_agent(
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
            token_id_capture=True,
        )
        agent.server_client.global_config_dict = {"token_id_capture": {"enabled": True}}
        agent.server_client.post = AsyncMock(return_value=FakeAioHTTPResponse({}))
        captured: dict = {}

        async def fake_exec(*cmd, **kwargs):
            captured["base_url"] = kwargs["env"].get("ANTHROPIC_BASE_URL")
            raise RuntimeError("stop before the CLI runs")

        with (
            patch("responses_api_agents.claude_code_agent.app.Path.home", return_value=tmp_path),
            patch.object(agent, "_resolve_base_url", return_value="http://model-server:9000"),
            patch("responses_api_agents.claude_code_agent.app.asyncio.create_subprocess_exec", fake_exec),
        ):
            TestClient(agent.setup_webserver(), raise_server_exceptions=False).post(
                "/run",
                json={
                    "responses_create_params": {"input": "hi"},
                    "_ng_rollout_id": "val-0",
                    "_ng_skip_token_capture": skip_token_capture,
                },
            )

        assert captured["base_url"] == base_url

    def test_run_refuses_a_direct_api_call_without_a_key(self) -> None:
        agent = _make_agent(anthropic_api_key="")
        agent.server_client.post = AsyncMock(side_effect=AssertionError("must refuse before seeding"))
        response = TestClient(agent.setup_webserver(), raise_server_exceptions=False).post(
            "/run", json={"responses_create_params": {"input": "hi"}}
        )
        assert response.status_code == 422, response.text
        assert "anthropic_api_key" in response.json()["detail"]

    @pytest.mark.parametrize(
        "routing",
        [
            {"model_server": ModelServerRef(type="responses_api_models", name="policy_model")},
            {"anthropic_base_url": "http://localhost:8000"},
        ],
    )
    def test_a_routed_agent_needs_no_key(self, routing: dict) -> None:
        assert _make_agent(anthropic_api_key="", **routing)._missing_direct_api_key() is None


class TestExtractInstruction:
    def test_user_only(self) -> None:
        items = [NeMoGymEasyInputMessage(role="user", content="hello")]
        user, system = _extract_instruction(items)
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


class TestParseStreamJson:
    @pytest.mark.parametrize(
        ("metadata", "returncode", "expected"),
        [
            ({"subtype": "success"}, 0, ("completed", None)),
            ({"subtype": "success"}, 7, ("failed", "process_exit_7")),
            ({"subtype": "error_max_turns", "is_error": True}, 0, ("incomplete", "error_max_turns")),
            ({"subtype": "error_during_execution", "is_error": True}, 0, ("failed", "error_during_execution")),
            ({"subtype": "success", "is_error": True}, 0, ("failed", "agent_error")),
            (
                {"subtype": "success", "is_error": True, "api_error": "max_output_tokens"},
                1,
                ("incomplete", "max_output_tokens"),
            ),
            ({"is_error": True}, 0, ("failed", "agent_error")),
            ({"subtype": "error_max_turns", "is_error": True}, 7, ("incomplete", "error_max_turns")),
            ({}, 7, ("failed", "process_exit_7")),
            ({}, 0, ("incomplete", "result_missing")),
        ],
    )
    def test_invocation_outcome(self, metadata: dict, returncode: int, expected: tuple[str, str | None]) -> None:
        assert _invocation_outcome(metadata, returncode) == expected

    def _assistant(self, content: list) -> str:
        return _event("assistant", message={"content": content, "usage": {"input_tokens": 10, "output_tokens": 5}})

    def _user_tool_result(self, tool_use_id: str, result: str) -> str:
        return _event(
            "user", message={"content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": result}]}
        )

    def test_empty(self) -> None:
        items, usage = parse_stream_json("")
        assert items == []
        assert usage == {"input_tokens": 0, "cached_tokens": None, "output_tokens": 0}

    def test_text_message(self) -> None:
        line = self._assistant([{"type": "text", "text": "hello"}])
        items, usage = parse_stream_json(line)
        assert len(items) == 1
        assert isinstance(items[0], NeMoGymResponseOutputMessage)
        assert items[0].content[0].text == "hello"
        assert usage["input_tokens"] == 10
        assert usage["output_tokens"] == 5

    def test_thinking_prepended(self) -> None:
        line = self._assistant(
            [
                {"type": "thinking", "thinking": "let me reason"},
                {"type": "text", "text": "answer"},
            ]
        )
        items, _ = parse_stream_json(line)
        assert len(items) == 1
        text = items[0].content[0].text
        assert "<think>\nlet me reason\n</think>" in text
        assert "answer" in text

    def test_thinking_without_text_not_emitted(self) -> None:
        line = self._assistant([{"type": "thinking", "thinking": "just thinking"}])
        items, _ = parse_stream_json(line)
        assert items == []

    def test_thinking_cleared_after_message(self) -> None:
        l1 = self._assistant([{"type": "thinking", "thinking": "think"}, {"type": "text", "text": "msg1"}])
        l2 = self._assistant([{"type": "text", "text": "msg2"}])
        items, _ = parse_stream_json(f"{l1}\n{l2}")
        assert len(items) == 2
        assert "<think>" in items[0].content[0].text
        assert "<think>" not in items[1].content[0].text

    def test_tool_call_and_result(self) -> None:
        assistant_line = self._assistant(
            [
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}},
            ]
        )
        user_line = self._user_tool_result("t1", "file.txt\n")
        items, _ = parse_stream_json(f"{assistant_line}\n{user_line}")
        assert len(items) == 2
        assert isinstance(items[0], NeMoGymResponseFunctionToolCall)
        assert items[0].name == "Bash"
        assert isinstance(items[1], NeMoGymFunctionCallOutput)
        assert "file.txt" in items[1].output

    def test_text_then_tool_call(self) -> None:
        assistant_line = self._assistant(
            [
                {"type": "text", "text": "running bash"},
                {"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": "pwd"}},
            ]
        )
        user_line = self._user_tool_result("t2", "/home/user\n")
        items, _ = parse_stream_json(f"{assistant_line}\n{user_line}")
        assert len(items) == 3
        assert isinstance(items[0], NeMoGymResponseOutputMessage)
        assert isinstance(items[1], NeMoGymResponseFunctionToolCall)
        assert isinstance(items[2], NeMoGymFunctionCallOutput)

    def test_malformed_lines_skipped(self) -> None:
        good = self._assistant([{"type": "text", "text": "ok"}])
        items, _ = parse_stream_json(f"not-json\n{good}\n{{bad")
        assert len(items) == 1

    def test_result_event_accumulates_usage(self) -> None:
        result = _event("result", usage={"input_tokens": 100, "output_tokens": 50})
        _, usage = parse_stream_json(result)
        assert usage["input_tokens"] == 100
        assert usage["output_tokens"] == 50

    def test_result_usage_is_the_total(self) -> None:
        # The result event's usage is cumulative: the assistant messages are not added to it.
        assistant = _event("assistant", message={"id": "m1", "content": [], "usage": {"input_tokens": 60}})
        result = _event("result", usage={"input_tokens": 60, "output_tokens": 9})
        _, usage = parse_stream_json(f"{assistant}\n{result}")
        assert (usage["input_tokens"], usage["output_tokens"]) == (60, 9)

    def test_message_usage_counted_once_per_message(self) -> None:
        # Without a result event (the CLI was killed), stream-json's one event per content block
        # repeats the message's usage; count each message once, with its latest usage.
        thinking = _event(
            "assistant",
            message={"id": "m1", "content": [{"type": "thinking", "thinking": "hmm"}], "usage": {"input_tokens": 40}},
        )
        text = _event(
            "assistant",
            message={
                "id": "m1",
                "content": [{"type": "text", "text": "done"}],
                "usage": {"input_tokens": 40, "output_tokens": 3},
            },
        )
        second = _event("assistant", message={"id": "m2", "content": [], "usage": {"input_tokens": 50}})
        _, usage = parse_stream_json(f"{thinking}\n{text}\n{second}")
        assert (usage["input_tokens"], usage["output_tokens"]) == (90, 3)

    def test_result_event_exposes_num_turns(self) -> None:
        result = _event(
            "result",
            num_turns=9,
            subtype="success",
            is_error=False,
            duration_ms=1234,
            usage={"input_tokens": 1, "output_tokens": 1},
        )
        _, usage = parse_stream_json(result)
        assert usage == {
            "input_tokens": 1,
            "cached_tokens": None,
            "output_tokens": 1,
            "num_turns": 9,
            "subtype": "success",
            "is_error": False,
            "duration_ms": 1234,
        }

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            (
                "API Error: Claude Code is unable to respond to this request, which appears to violate our Usage "
                "Policy (https://www.anthropic.com/legal/aup). Try rephrasing the request.",
                ("failed", "refusal"),
            ),
            ("API Error: 500 upstream unavailable", ("failed", "agent_error")),
        ],
    )
    def test_error_result_with_success_subtype_is_classified(self, text: str, expected: tuple[str, str]) -> None:
        # Claude Code 2.1.108 reports a model refusal or API error with subtype "success" and is_error true.
        result = _event("result", subtype="success", is_error=True, result=text, stop_reason="stop_sequence")
        _, metadata = parse_stream_json(result)
        assert metadata["error_message"] == text
        assert _invocation_outcome(metadata, 0) == expected

    def test_num_turns_absent_when_no_result_event(self) -> None:
        assistant = self._assistant([{"type": "text", "text": "hi"}])
        _, usage = parse_stream_json(assistant)
        assert "num_turns" not in usage

    def test_compaction_status_events_report_failed_and_unknown_attempts(self) -> None:
        events = [
            _event("system", subtype="status", status="compacting", session_id="failed"),
            _event("system", subtype="status", status="requesting", session_id="failed"),
            _event("system", subtype="status", compact_result="failed", session_id="failed"),
            _event("system", subtype="status", compact_result="failed", session_id="failed-without-opener"),
            _event("system", subtype="status", status="compacting", session_id="success"),
            _event("system", subtype="status", status="requesting", session_id="success"),
            _event("system", subtype="status", compact_result="success", session_id="success"),
            _event("system", subtype="status", status="compacting", session_id="open"),
        ]

        _, metadata = parse_stream_json("\n".join(events))

        assert metadata["compaction_attempts"] == [
            {"invocation_id": "failed", "outcome": "failed"},
            {"invocation_id": "failed-without-opener", "outcome": "failed"},
            {"invocation_id": "open", "outcome": "unknown"},
        ]


# Real Claude Code sessions with model text removed, and what the server sent for each call (see "about").
USAGE_CAPTURES = json.loads((Path(__file__).parent / "claude_code_usage_test_data.json").read_text())
COMPLETED = ["complete1", "complete2", "parallel", "subagent"]
KILLED = ["killed-mid", "killed-tool", "killed-sub"]


def _capture_stream(capture: dict, *, drop_result: bool = False) -> str:
    return "\n".join(
        json.dumps(event) for event in capture["stream"] if not (drop_result and event["type"] == "result")
    )


def _write_transcripts(capture: dict, config_dir: Path) -> None:
    for name, entries in capture["transcripts"].items():
        path = config_dir / "projects" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))


def _server_count(capture: dict, *, as_claude_code_merges: bool = True) -> tuple[int, int, int]:
    """(input, cached, output) over the calls that finished, from what the server sent.

    vLLM sends the whole prompt as message_start's input_tokens and splits it (uncached, cache writes, cache reads)
    in the final message_delta, with the output. Claude Code keeps message_start's input_tokens when the final one
    is 0, so it counts that call's prompt twice; ``as_claude_code_merges`` follows it.
    """
    totals = (0, 0, 0)
    for call in capture["proxy_calls"]:
        if not call["message_stop"]:
            continue
        final = call["last_message_delta_usage"]
        uncached = final["input_tokens"] or (
            call["message_start_usage"]["input_tokens"] if as_claude_code_merges else 0
        )
        cached = final["cache_read_input_tokens"]
        totals = (
            totals[0] + uncached + final["cache_creation_input_tokens"] + cached,
            totals[1] + cached,
            totals[2] + final["output_tokens"],
        )
    return totals


def _started_input(call: dict) -> int:
    start = call["message_start_usage"]
    return sum(
        start.get(key) or 0 for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )


def _named_calls(capture: dict, transcripts: dict | None = None) -> set[str]:
    """The message ids the stream or a transcript names; a call cut off before Claude Code wrote either is unseen."""
    transcripts = capture["transcripts"] if transcripts is None else transcripts
    return {event["message"]["id"] for event in capture["stream"] if event["type"] == "assistant"} | {
        entry["message"]["id"]
        for entries in transcripts.values()
        for entry in entries
        if entry.get("type") == "assistant"
    }


def _killed_count(capture: dict) -> tuple[int, int, int]:
    """The finished calls as the server sent them, plus the input of each call cut off in flight that is named."""
    finished = _server_count(capture)
    named = _named_calls(capture)
    in_flight = sum(
        _started_input(call)
        for call in capture["proxy_calls"]
        if not call["message_stop"] and call["message_id"] in named
    )
    return finished[0] + in_flight, finished[1], finished[2]


def _records(config_dir: Path):
    return read_transcripts(config_dir).usage_records


def _counts(usage: dict) -> tuple[int, int | None, int]:
    return usage["input_tokens"], usage["cached_tokens"], usage["output_tokens"]


def _response_counts(response) -> tuple[int, int | None, int]:
    usage = response.usage
    assert usage.total_tokens == usage.input_tokens + usage.output_tokens
    assert usage.output_tokens_details.reasoning_tokens is None
    return usage.input_tokens, usage.input_tokens_details.cached_tokens, usage.output_tokens


def _archive(config_dir: Path) -> bytes:
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w:gz") as archive:
        archive.add(config_dir / "projects", arcname="projects")
    return archive_bytes.getvalue()


class TestCapturedUsage:
    @pytest.mark.parametrize("name", COMPLETED)
    def test_completed_session_counts_every_call_with_its_cache(self, name: str) -> None:
        capture = USAGE_CAPTURES[name]
        _, usage = parse_stream_json(_capture_stream(capture))
        assert _counts(usage) == _server_count(capture)

    def test_subagent_calls_count(self) -> None:
        # The result event's usage covers the main conversation only; its modelUsage covers every call.
        capture = USAGE_CAPTURES["subagent"]
        result = next(event for event in capture["stream"] if event["type"] == "result")
        main_input = sum(
            result["usage"][key] for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        _, usage = parse_stream_json(_capture_stream(capture))
        assert main_input < usage["input_tokens"] == _server_count(capture)[0]

    @pytest.mark.parametrize("name", ["complete1", "killed-tool"])
    def test_a_call_with_no_uncached_input_counts_as_claude_code_counts_it(self, tmp_path: Path, name: str) -> None:
        capture = USAGE_CAPTURES[name]
        [call] = [call for call in capture["proxy_calls"] if call["last_message_delta_usage"]["input_tokens"] == 0]
        served, merged = _server_count(capture, as_claude_code_merges=False), _server_count(capture)
        assert merged[0] - served[0] == call["message_start_usage"]["input_tokens"]
        _write_transcripts(capture, tmp_path)
        _, usage = parse_stream_json(_capture_stream(capture), transcript_records=_records(tmp_path))
        assert _counts(usage) == merged

    @pytest.mark.parametrize("name", KILLED)
    def test_killed_session_counts_finished_calls_and_the_input_of_calls_in_flight(
        self, tmp_path: Path, name: str
    ) -> None:
        capture = USAGE_CAPTURES[name]
        assert not any(event["type"] == "result" for event in capture["stream"])
        _write_transcripts(capture, tmp_path)
        _, usage = parse_stream_json(_capture_stream(capture), transcript_records=_records(tmp_path))
        assert _counts(usage) == _killed_count(capture)

    def test_a_call_in_flight_named_only_by_its_transcript_counts_its_input(self, tmp_path: Path) -> None:
        # killed-sub was cut off during a subagent call that its transcript names but the stream does not.
        capture = USAGE_CAPTURES["killed-sub"]
        streamed = {event["message"]["id"] for event in capture["stream"] if event["type"] == "assistant"}
        [call] = [call for call in capture["proxy_calls"] if not call["message_stop"]]
        assert call["message_id"] in _named_calls(capture) - streamed
        assert (
            _killed_count(capture)[0] == _server_count(capture)[0] + _started_input(call) > _server_count(capture)[0]
        )

    def test_killed_session_without_transcripts_counts_the_streamed_input(self) -> None:
        capture = USAGE_CAPTURES["killed-mid"]
        streamed = {event["message"]["id"] for event in capture["stream"] if event["type"] == "assistant"}
        started = sum(_started_input(call) for call in capture["proxy_calls"] if call["message_id"] in streamed)
        _, usage = parse_stream_json(_capture_stream(capture))
        # vLLM's message_start reports no cache counts.
        assert _counts(usage) == (started, None, 0)

    @pytest.mark.parametrize("name", KILLED)
    def test_transcripts_read_the_same_from_the_sandbox_archive(self, tmp_path: Path, name: str) -> None:
        _write_transcripts(USAGE_CAPTURES[name], tmp_path)
        from_archive = adapter.read_artifact_transcripts(adapter.ClaudeCodeArtifacts("", _archive(tmp_path)))
        from_dir = read_transcripts(tmp_path)
        assert (from_archive.records, from_archive.files_read) == (from_dir.records, from_dir.files_read)

    def test_missing_or_unreadable_transcripts_are_unavailable(self, tmp_path: Path) -> None:
        assert read_transcripts(tmp_path).files_read == 0
        assert adapter.read_artifact_transcripts(adapter.ClaudeCodeArtifacts("")) is None
        assert adapter.read_artifact_transcripts(adapter.ClaudeCodeArtifacts("", b"not a tar")) is None
        (tmp_path / "projects" / "session.jsonl").mkdir(parents=True)  # open() raises IsADirectoryError
        unreadable = read_transcripts(tmp_path)
        assert unreadable.files_read == 0
        assert [gap.code for gap in unreadable.gaps] == ["transcript_unreadable"]

    def test_unreadable_transcripts_fall_back_to_the_streamed_input(self, tmp_path: Path) -> None:
        capture = USAGE_CAPTURES["killed-mid"]
        _, without = parse_stream_json(_capture_stream(capture))
        (tmp_path / "projects" / "session.jsonl").mkdir(parents=True)
        _, usage = parse_stream_json(_capture_stream(capture), transcript_records=_records(tmp_path))
        assert _counts(usage) == _counts(without) != (0, None, 0)

    def test_a_read_transcript_with_no_finished_call_counts_the_input_of_its_calls(self, tmp_path: Path) -> None:
        capture = USAGE_CAPTURES["killed-sub"]
        unfinished = {
            name: [entry for entry in entries if not (entry.get("message") or {}).get("stop_reason")]
            for name, entries in capture["transcripts"].items()
        }
        assert any(entry.get("type") == "assistant" for entries in unfinished.values() for entry in entries)
        named = _named_calls(capture, unfinished)
        started = sum(_started_input(call) for call in capture["proxy_calls"] if call["message_id"] in named)
        _write_transcripts({"transcripts": unfinished}, tmp_path)
        _, usage = parse_stream_json(_capture_stream(capture), transcript_records=_records(tmp_path))
        assert _counts(usage) == (started, None, 0)
        assert started > 0

    @pytest.mark.parametrize("name", KILLED)
    def test_an_unreadable_transcript_beside_readable_ones_is_skipped(self, tmp_path: Path, name: str) -> None:
        capture = USAGE_CAPTURES[name]
        _write_transcripts(capture, tmp_path)
        (tmp_path / "projects" / "unreadable.jsonl").mkdir()
        _, usage = parse_stream_json(_capture_stream(capture), transcript_records=_records(tmp_path))
        assert _counts(usage) == _killed_count(capture)

    def test_endpoint_without_cache_fields(self, tmp_path: Path) -> None:
        # No proxy recorded this session; the server's per-call usage is the stream's (one value per message).
        capture = USAGE_CAPTURES["nocache-glm53"]
        started = {e["message"]["id"]: e["message"]["usage"] for e in capture["stream"] if e["type"] == "assistant"}
        assert all(set(usage) == {"input_tokens", "output_tokens"} for usage in started.values())
        _, usage = parse_stream_json(_capture_stream(capture))
        # The server sends no cache counts; Claude Code's result and transcripts report them as 0.
        assert (usage["input_tokens"], usage["cached_tokens"]) == (sum(u["input_tokens"] for u in started.values()), 0)
        _write_transcripts(capture, tmp_path)
        _, killed = parse_stream_json(
            _capture_stream(capture, drop_result=True), transcript_records=_records(tmp_path)
        )
        assert _counts(killed) == _counts(usage)

    @pytest.mark.parametrize("name", ["subagent", "killed-sub"])
    def test_host_run_reports_server_usage(self, tmp_path: Path, name: str) -> None:
        capture = USAGE_CAPTURES[name]
        killed = name.startswith("killed")
        agent = _make_agent(timeout=0 if killed else 1)
        agent.server_client.global_config_dict = {}
        proc = MagicMock()
        proc.returncode = None if killed else 0
        proc.communicate = AsyncMock(return_value=(_capture_stream(capture).encode(), b""))

        async def run_claude(*command, env, **kwargs):
            _write_transcripts(capture, Path(env["CLAUDE_CONFIG_DIR"]))
            return proc

        with (
            patch("responses_api_agents.claude_code_agent.app.Path.home", return_value=tmp_path),
            patch("responses_api_agents.claude_code_agent.app.asyncio.create_subprocess_exec", new=run_claude),
        ):
            response = asyncio.run(agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="fix it")))
        assert _response_counts(response) == (_killed_count(capture) if killed else _server_count(capture))

    @pytest.mark.parametrize("name", ["subagent", "killed-sub"])
    def test_sandbox_run_reports_server_usage(self, tmp_path: Path, monkeypatch, name: str) -> None:
        capture = USAGE_CAPTURES[name]
        killed = name.startswith("killed")
        _write_transcripts(capture, tmp_path)
        artifacts = adapter.ClaudeCodeArtifacts(_capture_stream(capture), _archive(tmp_path))
        state = adapter.ClaudeCodeSandboxSession(
            request=AgentSeedSessionRequest(
                agent_session_id="session",
                episode_id={"rollout_id": "rollout"},
                task_id={"taskset": "fixture", "task_id": "task"},
            ),
            runtime="/runtime",
            session=SimpleNamespace(
                session_dir="/tmp/session",
                workdir="/app",
                artifacts=artifacts,
                cleanup={"timed_out": killed, "return_code": 137 if killed else 0, "cleanup_confirmed": True},
                expired=False,
            ),
        )
        monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", AsyncMock(return_value=artifacts))
        read = MagicMock(side_effect=adapter.read_artifact_transcripts)
        monkeypatch.setattr("responses_api_agents.claude_code_agent.app.read_artifact_transcripts", read)
        agent = _make_agent()
        response = asyncio.run(
            agent._sandbox_response(
                state, NeMoGymResponseCreateParamsNonStreaming(input="fix it"), prompt="fix it", system=None
            )
        )
        assert _response_counts(response) == (_killed_count(capture) if killed else _server_count(capture))
        # One read of the archive serves the usage and the observations.
        read.assert_called_once_with(artifacts)

    def test_sandbox_run_without_transcripts_reports_the_streamed_usage(self, monkeypatch) -> None:
        capture = USAGE_CAPTURES["killed-mid"]
        artifacts = adapter.ClaudeCodeArtifacts(_capture_stream(capture))
        state = adapter.ClaudeCodeSandboxSession(
            request=AgentSeedSessionRequest(
                agent_session_id="session",
                episode_id={"rollout_id": "rollout"},
                task_id={"taskset": "fixture", "task_id": "task"},
            ),
            runtime="/runtime",
            session=SimpleNamespace(
                session_dir="/tmp/session",
                workdir="/app",
                artifacts=artifacts,
                cleanup={"timed_out": True, "return_code": 137, "cleanup_confirmed": True},
                expired=False,
            ),
        )
        monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", AsyncMock(return_value=artifacts))
        response = asyncio.run(
            _make_agent()._sandbox_response(
                state, NeMoGymResponseCreateParamsNonStreaming(input="fix it"), prompt="fix it", system=None
            )
        )
        streamed = {event["message"]["id"] for event in capture["stream"] if event["type"] == "assistant"}
        started = sum(_started_input(call) for call in capture["proxy_calls"] if call["message_id"] in streamed)
        assert _response_counts(response) == (started, None, 0)
        assert [gap.code for gap in state.observations.gaps][:1] == ["agent_transcript_unavailable"]

    def test_cache_counts_served_through_a_gym_model_server_reach_the_usage(self) -> None:
        # Gym's model server answers Claude Code with Responses usage turned into Anthropic Messages SSE. The served
        # response is built from an Anthropic usage with a cache split, so both directions of the converter run.
        converter = AnthropicConverter()
        served = converter.anthropic_to_responses(
            {
                "content": [{"type": "text", "text": "done"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 200, "cache_read_input_tokens": 800, "output_tokens": 50},
            },
            NeMoGymResponseCreateParamsNonStreaming(input="fix it"),
            "model",
        )
        assert (served.usage.input_tokens, served.usage.input_tokens_details.cached_tokens) == (1000, 800)
        events = [
            json.loads(line.split("data: ", 1)[1])
            for line in "".join(
                converter.anthropic_response_to_sse(converter.responses_to_anthropic_response(served, "model"))
            ).splitlines()
            if line.startswith("data: ")
        ]
        started = next(event["message"]["usage"] for event in events if event["type"] == "message_start")
        delta = next(event["usage"] for event in events if event["type"] == "message_delta")
        # Claude Code keeps message_start's usage and updates it with message_delta's.
        final = {**started, **delta}
        result = _event("result", subtype="success", is_error=False, usage=final)
        _, usage = parse_stream_json(result)
        assert _counts(usage) == (1000, 800, 50)
        entry = {"type": "assistant", "message": {"id": "m1", "stop_reason": "end_turn", "usage": final}}
        _, killed = parse_stream_json("", transcript_records=[entry])
        assert _counts(killed) == (1000, 800, 50)


class TestUsageRecordValidation:
    @pytest.mark.parametrize(
        "model_usage",
        [
            {"model": {}},
            {"model": {"cacheReadInputTokens": 5}},
            {"model": {"inputTokens": True, "outputTokens": 1}},
            {"model": {"inputTokens": 1.5, "outputTokens": 1}},
            {"model": {"inputTokens": -1, "outputTokens": 1}},
            {"model": {"inputTokens": "3", "outputTokens": 1}},
            {"good": {"inputTokens": 3, "outputTokens": 1}, "bad": {"inputTokens": 3, "outputTokens": -1}},
        ],
    )
    def test_an_invalid_model_usage_record_falls_back_to_usage(self, model_usage: dict) -> None:
        result = _event("result", modelUsage=model_usage, usage={"input_tokens": 10, "output_tokens": 2})
        _, usage = parse_stream_json(result)
        assert _counts(usage) == (10, None, 2)

    @pytest.mark.parametrize(
        "record",
        [{}, {"cache_read_input_tokens": 5}, {"input_tokens": False}, {"input_tokens": 2.0}, {"output_tokens": -3}],
    )
    def test_an_invalid_usage_record_is_not_counted(self, record: dict) -> None:
        _, usage = parse_stream_json(_event("result", usage=record))
        assert _counts(usage) == (0, None, 0)

    def test_missing_and_null_optional_counts_are_unreported(self) -> None:
        result = _event("result", usage={"input_tokens": 7, "output_tokens": None, "cache_read_input_tokens": None})
        _, usage = parse_stream_json(result)
        assert _counts(usage) == (7, None, 0)

    def test_a_reported_zero_cache_count_is_kept(self) -> None:
        result = _event(
            "result",
            usage={
                "input_tokens": 7,
                "output_tokens": 1,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
        )
        _, usage = parse_stream_json(result)
        assert _counts(usage) == (7, 0, 1)


class TestConfigYaml:
    def test_module_parses(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        compile(app_path.read_text(), str(app_path), "exec")

    def test_config_yaml_parses(self) -> None:
        cfg_path = Path(__file__).resolve().parent.parent / "configs" / "claude_code_agent.yaml"
        data = yaml.safe_load(cfg_path.read_text())
        assert "claude_code_agent" in data
        inner = data["claude_code_agent"]["responses_api_agents"]["claude_code_agent"]
        assert inner["entrypoint"] == "app.py"
        assert inner.get("token_id_capture", False) is False
        assert inner["concurrency"] == 32
        assert inner["max_turns"] == 30
        # Restricting egress is opt-in: the shipped default leaves the provider's network alone.
        assert inner["network_access"] == "inherit"

    def test_shipped_configs_pin_the_tested_claude_code_version(self) -> None:
        # Sandbox sessions refuse to seed without an exact version, so the shipped config must carry one.
        configs = Path(__file__).resolve().parent.parent / "configs"
        for cfg_path in (configs / "claude_code_agent.yaml", configs / "profiles" / "benchmark.yaml"):
            data = yaml.safe_load(cfg_path.read_text())
            inner = data["claude_code_agent"]["responses_api_agents"]["claude_code_agent"]
            assert inner["claude_code_version"] == TESTED_CLAUDE_CODE_VERSION, cfg_path.name

    def test_config_resolves_without_an_anthropic_api_key(self) -> None:
        cfg_path = Path(__file__).resolve().parent.parent / "configs" / "claude_code_agent.yaml"
        config = OmegaConf.load(cfg_path)

        def resolved_key(cfg) -> str:
            resolved = OmegaConf.to_container(cfg, resolve=True)
            return resolved["claude_code_agent"]["responses_api_agents"]["claude_code_agent"]["anthropic_api_key"]

        # A run through a Gym model server or a local endpoint needs no key at all.
        assert resolved_key(config) == ""
        # A key set at the top level (env.yaml or the command line) still reaches the agent.
        key = "sk-test"  # pragma: allowlist secret
        assert resolved_key(OmegaConf.merge(config, {"anthropic_api_key": key})) == key


class TestCaptureFriendlyTranscript:
    """Under training-token capture the transcript must hash like the captured call and name the served id."""

    def _events(self) -> str:
        return "\n".join(
            json.dumps(e)
            for e in [
                {
                    "type": "assistant",
                    "message": {
                        "id": "resp_served123",
                        "content": [
                            {"type": "thinking", "thinking": "let me look"},
                            {"type": "text", "text": "Reading the file."},
                        ],
                        "usage": {"input_tokens": 5, "output_tokens": 7},
                    },
                },
                {"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "usage": {}},
            ]
        )

    def test_fold_thinking_default_prefixes_text(self) -> None:
        items, meta = parse_stream_json(self._events())
        messages = [i for i in items if getattr(i, "type", None) == "message"]
        assert messages and messages[0].content[0].text.startswith("<think>")
        assert not any(getattr(i, "type", None) == "reasoning" for i in items)
        assert meta["terminal_response_id"] == "resp_served123"

    def test_no_fold_emits_reasoning_item_and_bare_text(self) -> None:
        items, meta = parse_stream_json(self._events(), fold_thinking=False)
        types = [getattr(i, "type", None) for i in items]
        assert types == ["reasoning", "message"]
        assert items[0].summary[0].text == "let me look"
        assert items[1].content[0].text == "Reading the file."
        assert meta["terminal_response_id"] == "resp_served123"

    @pytest.mark.parametrize(
        ("fold_thinking", "capture", "expected"),
        [(None, False, True), (None, True, False), (False, False, False), (False, True, False), (True, False, True)],
    )
    def test_fold_thinking_config(self, fold_thinking, capture, expected) -> None:
        agent = _make_agent(fold_thinking=fold_thinking)
        with patch.object(agent, "_token_id_capture_enabled", return_value=capture):
            assert agent._fold_thinking() is expected

    def test_fold_thinking_true_rejected_under_capture(self) -> None:
        agent = _make_agent(fold_thinking=True)
        with patch.object(agent, "_token_id_capture_enabled", return_value=True):
            with pytest.raises(ValueError, match="incompatible"):
                agent._fold_thinking()

    @pytest.mark.parametrize("capture", [False, True])
    def test_response_id_is_the_served_id_only_under_capture(self, capture: bool) -> None:
        agent = _make_agent(
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
            token_id_capture=capture,
        )
        agent.server_client.global_config_dict = {"token_id_capture": {"enabled": capture}}
        items, meta = parse_stream_json(self._events(), fold_thinking=not capture)
        body = NeMoGymResponseCreateParamsNonStreaming(input="fix it")
        with patch.object(agent, "_run_claude_code", AsyncMock(return_value=(items, "m", meta))):
            response = asyncio.run(agent._create_response(body))
        if capture:
            assert response.id == "resp_served123"
        else:
            assert response.id != "resp_served123" and response.id.startswith("resp_")

    def _run_stream(self, stdout: str, tmp_path: Path, *, capture: bool, timeout: bool):
        agent = _make_agent(token_id_capture=capture, timeout=0 if timeout else 1)
        agent.server_client.global_config_dict = {"token_id_capture": {"enabled": capture}}
        proc = MagicMock()
        proc.returncode = None if timeout else 0
        proc.communicate = AsyncMock(return_value=(stdout.encode(), b""))
        metadata = {}
        with (
            patch("responses_api_agents.claude_code_agent.app.Path.home", return_value=tmp_path),
            patch("responses_api_agents.claude_code_agent.app.asyncio.create_subprocess_exec", return_value=proc),
        ):
            response = asyncio.run(
                agent._create_response(
                    NeMoGymResponseCreateParamsNonStreaming(input="fix it"),
                    observation_collector=lambda transcripts, run_metadata: metadata.update(run_metadata),
                )
            )
        assert proc.kill.call_count == int(timeout)
        proc.communicate.assert_awaited_once()
        return response, metadata

    @pytest.mark.parametrize("capture", [False, True])
    @pytest.mark.parametrize("timeout", [False, True])
    def test_real_run_wires_capture_on_success_and_timeout(self, tmp_path: Path, capture: bool, timeout: bool) -> None:
        response, metadata = self._run_stream(self._events(), tmp_path, capture=capture, timeout=timeout)
        assert response.output[-1].content[0].text == (
            "Reading the file." if capture else "<think>\nlet me look\n</think>\n\nReading the file."
        )
        assert [item.type for item in response.output] == (["reasoning", "message"] if capture else ["message"])
        assert (response.id == "resp_served123") is capture
        assert metadata["status"] == ("incomplete" if timeout else "completed")
        if timeout:
            assert metadata["error_type"] == "timeout"

    def test_a_rollout_that_skips_capture_returns_the_evaluation_output(self, tmp_path: Path) -> None:
        # The run captures, but this rollout skips capture: the output is the uncaptured, evaluation one.
        with skip_token_capture_context(True):
            response, _ = self._run_stream(self._events(), tmp_path, capture=True, timeout=False)

        assert [item.type for item in response.output] == ["message"]
        assert response.output[-1].content[0].text == "<think>\nlet me look\n</think>\n\nReading the file."
        assert response.id != "resp_served123"

    def test_thinking_only_event_is_preserved(self) -> None:
        items, metadata = parse_stream_json(
            _event(
                "assistant", message={"id": "resp_thinking", "content": [{"type": "thinking", "thinking": "plan"}]}
            ),
            fold_thinking=False,
        )
        assert len(items) == 1
        assert items[0].type == "reasoning" and items[0].summary[0].text == "plan"
        assert metadata["terminal_response_id"] == "resp_thinking"

    @pytest.mark.parametrize("fold_thinking", [False, True])
    def test_terminal_id_is_last_nonempty_main_thread_id(self, fold_thinking: bool) -> None:
        events = [
            _event("assistant", message={"id": "resp_first"}),
            _event("assistant", message={"id": "resp_last"}),
            _event("assistant", message={"id": ""}),
            _event("assistant", message={}),
            _event("assistant", message={"id": None}),
            _event("assistant", parent_tool_use_id="task", message={"id": "resp_child"}),
        ]
        _, metadata = parse_stream_json("\n".join(events), fold_thinking=fold_thinking)
        assert metadata["terminal_response_id"] == "resp_last"

    @pytest.mark.parametrize("served_id", [None, ""])
    def test_capture_without_served_id_uses_generated_id(self, tmp_path: Path, served_id: str | None) -> None:
        response, _ = self._run_stream(
            _event("assistant", message={"id": served_id, "content": [{"type": "text", "text": "done"}]}),
            tmp_path,
            capture=True,
            timeout=False,
        )
        assert response.id.startswith("resp_")
        assert len(response.id.removeprefix("resp_")) == 32
        int(response.id.removeprefix("resp_"), 16)

    @pytest.mark.parametrize("capture", [False, True])
    def test_pending_parallel_calls_preserve_model_order(self, capture: bool) -> None:
        items, _ = parse_stream_json(
            "\n".join(
                [
                    _event(
                        "assistant",
                        message={
                            "content": [
                                {"type": "tool_use", "id": name, "name": "Bash", "input": {"command": name}}
                                for name in ["slow", "fast"]
                            ]
                        },
                    ),
                    _event(
                        "user", message={"content": [{"type": "tool_result", "tool_use_id": "fast", "content": "ok"}]}
                    ),
                ]
            ),
            fold_thinking=not capture,
        )
        calls = [item for item in items if item.type == "function_call"]
        assert [(item.call_id, item.status) for item in calls] == (
            [("slow", "incomplete"), ("fast", "completed")] if capture else [("fast", "completed")]
        )
        assert sum(item.type == "function_call_output" for item in items) == 1

    @pytest.mark.parametrize("subagent", [False, True])
    @pytest.mark.parametrize("thinking", [False, True])
    def test_timeout_attributes_pending_parent_call(self, tmp_path: Path, subagent: bool, thinking: bool) -> None:
        converter = AnthropicConverter()
        entries = []
        events = []
        request_items = []

        def serve(call_id: str, content: list[dict], *, child: bool = False) -> None:
            served = converter.anthropic_to_responses(
                {"content": content}, NeMoGymResponseCreateParamsNonStreaming(input="fix it"), "model"
            )
            served.id = f"resp_{call_id}"
            entry = TokenEntry(
                capture_key="rollout",
                model_call_id=call_id,
                response_id=served.id,
                prompt_token_ids=[1],
                generation_token_ids=[len(entries) + 2],
                generation_log_probs=[-0.1],
                output_items=[item.model_dump() for item in served.output],
            )
            stamp_continuation(entry, request_items)
            entries.append(entry)
            events.append(
                _event(
                    "assistant",
                    parent_tool_use_id="task" if child else None,
                    message=converter.responses_to_anthropic_response(served, "model"),
                )
            )
            if not child:
                request_items.extend(entry.output_items)

        serve("previous", [{"type": "text", "text": "Working on it."}])
        content = [{"type": "tool_use", "id": "task", "name": "Task", "input": {"prompt": "check it"}}]
        if thinking:
            content.insert(0, {"type": "thinking", "thinking": "delegate the check"})
        serve("parent", content)
        if subagent:
            serve("child", [{"type": "text", "text": "Subagent work."}], child=True)
            events.append(
                _event(
                    "user",
                    parent_tool_use_id="task",
                    message={
                        "content": [{"type": "tool_result", "tool_use_id": "child_tool", "content": "child result"}]
                    },
                )
            )
        response, metadata = self._run_stream("\n".join(events), tmp_path, capture=True, timeout=True)
        assert metadata["error_type"] == "timeout"
        assert response.id == "resp_parent"
        assert response.output[-1].type == "function_call"
        assert response.output[-1].call_id == "task" and response.output[-1].status == "incomplete"
        assert "Subagent work." not in response.model_dump_json()
        assert "child result" not in response.model_dump_json()
        attribution = resolve_terminal(entries, response.model_dump())
        assert attribution.model_call_id == "parent", attribution.reason
        assert attribution.method == "response_id"
        assert "corroborated_by=item_id+content_cumulative" in attribution.reason


# A real Claude Code 2.1.292 run that loads the calculator skill (tests/fixtures/claude_code_skill_call.json says what
# was shortened). The Skill tool answers "Launching skill: calculator"; the skill's text follows as a message that the
# stream marks only isSynthetic and the transcript links to the call with sourceToolUseID. Each stream event has the
# uuid of its transcript entry.
SKILL_RUN = json.loads((Path(__file__).parent / "fixtures" / "claude_code_skill_call.json").read_text())
SKILL_ENTRY = next(entry for entry in SKILL_RUN["transcript"] if entry.get("sourceToolUseID"))
SKILL_TEXT = SKILL_ENTRY["message"]["content"][0]["text"]
SKILL_CALL_ID = SKILL_ENTRY["sourceToolUseID"]
SKILL_RESULT = "Launching skill: calculator\n\n" + SKILL_TEXT
SKILL_TASK = "What is 2 + 3 * 4? Please use the calculator skill to compute this.\n"


def _write_skill_transcript(config_dir: Path) -> None:
    path = config_dir / "projects" / "-workspace" / "session.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(entry) + "\n" for entry in SKILL_RUN["transcript"]))


def _item_shapes(items: list) -> list[tuple[str, str | None]]:
    return [(item.type, getattr(item, "role", None) or getattr(item, "name", None)) for item in items]


def _results(items: list) -> dict[str, list[str]]:
    results: dict[str, list[str]] = {}
    for item in items:
        if item.type == "function_call_output":
            results.setdefault(item.call_id, []).append(item.output)
    return results


def _skill_trajectory(items: list):
    return transcript_to_atif(
        SKILL_TASK,
        [item.model_dump(mode="json") for item in items],
        session_id="rollout",
        agent_name="claude_code_agent",
        agent_version="test",
    )


SKILL_RUN_SHAPES = [
    ("function_call", "Skill"),
    ("function_call_output", None),
    ("function_call", "Bash"),
    ("function_call_output", None),
    ("message", "assistant"),
]


class TestLoadedSkillText:
    """The text the Skill tool loads is part of the Skill call's result in the output and the trajectory."""

    @pytest.mark.parametrize("fold_thinking", [True, False])
    def test_skill_text_is_in_the_skill_calls_result(self, fold_thinking: bool) -> None:
        stream = _capture_stream(SKILL_RUN)
        items, metadata = parse_stream_json(
            stream, fold_thinking=fold_thinking, transcript_records=SKILL_RUN["transcript"]
        )
        assert _item_shapes(items) == SKILL_RUN_SHAPES
        skill_call, launched = items[:2]
        assert skill_call.call_id == launched.call_id == SKILL_CALL_ID
        assert SKILL_TEXT.startswith("Base directory for this skill: ")
        assert launched.output == SKILL_RESULT
        assert _results(items) == {SKILL_CALL_ID: [SKILL_RESULT], "call_ns5MdHHKci6nSW1KCjoSrc6O": ["Result: 14"]}

        # Without the transcript nothing links the stream's message to its call, so the result is the tool's own, as
        # before. Every other item, the ids included, and the usage are the same either way.
        without, without_metadata = parse_stream_json(stream, fold_thinking=fold_thinking)
        assert without[1].output == "Launching skill: calculator"
        assert [item.model_dump() for item in items if item is not launched] == [
            item.model_dump() for item in without if item is not without[1]
        ]
        assert metadata == without_metadata
        assert (metadata["input_tokens"], metadata["cached_tokens"], metadata["output_tokens"]) == (
            1981 + 13203 + 23881,
            23881,
            80,
        )

    @pytest.mark.parametrize("fold_thinking", [True, False])
    def test_transcript_records_may_be_a_generator(self, fold_thinking: bool) -> None:
        # The transcript is read for the skill text and, when the CLI was cut off before its result event, again for
        # usage. A generator of records, which can be read only once, gives the same output and usage as a list.
        stream = _capture_stream(SKILL_RUN, drop_result=True)
        from_list = parse_stream_json(stream, fold_thinking=fold_thinking, transcript_records=SKILL_RUN["transcript"])
        items, metadata = parse_stream_json(
            stream, fold_thinking=fold_thinking, transcript_records=(entry for entry in SKILL_RUN["transcript"])
        )
        assert items[1].output == SKILL_RESULT
        assert [item.model_dump() for item in items] == [item.model_dump() for item in from_list[0]]
        assert metadata == from_list[1]
        # The usage comes from the transcript: without it the stream's per-message usage is all there is.
        assert metadata != parse_stream_json(stream, fold_thinking=fold_thinking)[1]

    @pytest.mark.parametrize("capture", [False, True], ids=["evaluation", "capture"])
    def test_readers_of_the_answer_and_the_trajectory(self, capture: bool) -> None:
        # The response a verifier reads, after its JSON round trip: the answer is the model's, SWE Together's view
        # of the turn holds no skill text, and trajectory.json ties the skill text to the Skill call.
        from environment_servers.swe_together.context import project_turn

        agent = _make_agent(token_id_capture=True) if capture else _make_agent()
        agent.server_client.global_config_dict = {"token_id_capture": {"enabled": True}} if capture else {}
        items, metadata = parse_stream_json(
            _capture_stream(SKILL_RUN), fold_thinking=not capture, transcript_records=SKILL_RUN["transcript"]
        )
        sent = agent._response_from_output(
            NeMoGymResponseCreateParamsNonStreaming(input="2 + 3 * 4"), items, "model", metadata
        )
        response = NeMoGymResponse.model_validate_json(sent.model_dump_json())
        assert response.output_text == "14"
        assert project_turn(response) == ("[1] tool_call(Skill)\n[2] tool_call(Bash)", "[3] agent: 14")
        assert _item_shapes(response.output) == SKILL_RUN_SHAPES
        assert response.output[1].output == SKILL_RESULT

        trajectory = _skill_trajectory(response.output)
        assert [step.source for step in trajectory.steps] == ["user", "agent", "agent", "agent"]
        skill_step, bash_step = trajectory.steps[1:3]
        assert [call.function_name for call in skill_step.tool_calls] == ["Skill"]
        assert [(result.source_call_id, result.content) for result in skill_step.observation.results] == [
            (SKILL_CALL_ID, SKILL_RESULT)
        ]
        assert [result.content for result in bash_step.observation.results] == ["Result: 14"]
        assert trajectory.extra["nemo_gym"]["conversion"]["status"] == "complete"

    def test_host_run_returns_the_skill_text(self, tmp_path: Path) -> None:
        agent = _make_agent()
        agent.server_client.global_config_dict = {}
        proc = MagicMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(_capture_stream(SKILL_RUN).encode(), b""))

        async def run_claude(*command, env, **kwargs):
            _write_skill_transcript(Path(env["CLAUDE_CONFIG_DIR"]))
            return proc

        with (
            patch("responses_api_agents.claude_code_agent.app.Path.home", return_value=tmp_path),
            patch("responses_api_agents.claude_code_agent.app.asyncio.create_subprocess_exec", new=run_claude),
        ):
            response = asyncio.run(agent._create_response(NeMoGymResponseCreateParamsNonStreaming(input="2 + 3 * 4")))
        assert _item_shapes(response.output) == SKILL_RUN_SHAPES
        assert response.output[1].output == SKILL_RESULT

    def test_sandbox_run_returns_the_skill_text(self, tmp_path: Path, monkeypatch) -> None:
        _write_skill_transcript(tmp_path)
        artifacts = adapter.ClaudeCodeArtifacts(_capture_stream(SKILL_RUN), _archive(tmp_path))
        state = adapter.ClaudeCodeSandboxSession(
            request=AgentSeedSessionRequest(
                agent_session_id="session",
                episode_id={"rollout_id": "rollout"},
                task_id={"taskset": "fixture", "task_id": "task"},
            ),
            runtime="/runtime",
            session=SimpleNamespace(
                session_dir="/tmp/session",
                workdir="/workspace",
                artifacts=artifacts,
                cleanup={"timed_out": False, "return_code": 0, "cleanup_confirmed": True},
            ),
        )
        monkeypatch.setattr(adapter.ClaudeCodeSandboxSession, "execute", AsyncMock(return_value=artifacts))
        response = asyncio.run(
            _make_agent()._sandbox_response(
                state, NeMoGymResponseCreateParamsNonStreaming(input="2 + 3 * 4"), prompt="2 + 3 * 4", system=None
            )
        )
        assert _item_shapes(response.output) == SKILL_RUN_SHAPES
        assert response.output[1].output == SKILL_RESULT
        # The observations read the same transcript and keep the text as the message Claude Code sent.
        (root,) = [record for record in state.observations.records if isinstance(record, AgentInvocation)]
        assert [getattr(item, "content", None) for item in root.conversation].count(SKILL_TEXT) == 1

    @pytest.mark.parametrize("fold_thinking", [True, False])
    def test_a_subagents_skill_text_stays_with_its_frames(self, fold_thinking: bool) -> None:
        # The same run inside a subagent: evaluation output keeps subagent frames, capture output leaves them out.
        # The subagent's transcript entries name it (agentId), and its stream events the call that started it.
        spawn = _tool_call("spawn-call", "task", message_id="resp_parent", name="Task")
        spawned = _result("spawn-result", "task", "14", toolUseResult={"agentId": "child"})
        child = [{**entry, "isSidechain": True, "agentId": "child"} for entry in SKILL_RUN["transcript"]]
        events = [_streamed(spawn)]
        for event in SKILL_RUN["stream"]:
            if event["type"] in ("assistant", "user"):
                events.append(json.dumps({**event, "parent_tool_use_id": "task"}))
        events.append(_streamed(spawned))
        items, _ = parse_stream_json(
            "\n".join(events), fold_thinking=fold_thinking, transcript_records=[spawn, spawned, *child]
        )
        if fold_thinking:
            assert _results(items) == {
                SKILL_CALL_ID: [SKILL_RESULT],
                "call_ns5MdHHKci6nSW1KCjoSrc6O": ["Result: 14"],
                "task": ["14"],
            }
        else:
            assert [item.call_id for item in items] == ["task", "task"]
            assert _results(items) == {"task": ["14"]}

    def test_capture_attributes_the_same_terminal_call(self) -> None:
        # Under training-token capture the loaded text is not model-authored, so attribution is unchanged.
        converter = AnthropicConverter()
        entries: list[TokenEntry] = []
        request_items: list[dict] = []
        for index, event in enumerate(event for event in SKILL_RUN["stream"] if event["type"] == "assistant"):
            served = converter.anthropic_to_responses(
                {"content": event["message"]["content"]}, NeMoGymResponseCreateParamsNonStreaming(input="q"), "model"
            )
            served.id = event["message"]["id"]
            entry = TokenEntry(
                capture_key="rollout",
                model_call_id=f"call-{index}",
                response_id=served.id,
                prompt_token_ids=[1],
                generation_token_ids=[index + 2],
                generation_log_probs=[-0.1],
                output_items=[item.model_dump() for item in served.output],
            )
            stamp_continuation(entry, request_items)
            entries.append(entry)
            request_items.extend(entry.output_items)
        agent = _make_agent(token_id_capture=True)
        agent.server_client.global_config_dict = {"token_id_capture": {"enabled": True}}
        body = NeMoGymResponseCreateParamsNonStreaming(input="2 + 3 * 4")

        def attribution(transcript_records):
            items, metadata = parse_stream_json(
                _capture_stream(SKILL_RUN), fold_thinking=False, transcript_records=transcript_records
            )
            response = agent._response_from_output(body, items, "model", metadata)
            return response, resolve_terminal(entries, response.model_dump())

        response, with_text = attribution(SKILL_RUN["transcript"])
        _, without_text = attribution(None)
        assert response.id == "resp_3" and response.output[1].output == SKILL_RESULT
        assert with_text.model_call_id == "call-2", with_text.reason
        # The content witness hashes the transcript's model-authored items and agrees with the served id.
        assert "corroborated_by=content_cumulative" in with_text.reason
        assert (with_text.model_call_id, with_text.method, with_text.reason) == (
            without_text.model_call_id,
            without_text.method,
            without_text.reason,
        )


def _entry(kind: str, uuid: str, content, *, agent: str | None = None, message_id: str | None = None, **extra) -> dict:
    """A transcript entry of the session's main agent, or of subagent ``agent``."""
    message = {"role": kind, "content": content, **({"id": message_id} if message_id else {})}
    entry = {"type": kind, "uuid": uuid, "sessionId": "session", "isSidechain": agent is not None, "message": message}
    return {**entry, **({"agentId": agent} if agent else {}), **extra}


def _streamed(entry: dict, *, parent: str | None = None) -> str:
    """The stream-json event of a transcript entry: the same message and uuid, and for a subagent's entry the call
    that started the subagent. The stream does not carry sourceToolUseID."""
    return _event(
        entry["type"],
        message=entry["message"],
        uuid=entry["uuid"],
        session_id=entry["sessionId"],
        parent_tool_use_id=parent,
    )


def _tool_call(uuid: str, call_id: str, *, message_id: str, name: str = "Skill", agent: str | None = None) -> dict:
    block = {"type": "tool_use", "id": call_id, "name": name, "input": {"skill": call_id}}
    return _entry("assistant", uuid, [block], agent=agent, message_id=message_id)


def _result(uuid: str, call_id: str, text: str | None = None, *, agent: str | None = None, **extra) -> dict:
    block = {"type": "tool_result", "tool_use_id": call_id, "content": text or f"Launching skill: {call_id}"}
    return _entry("user", uuid, [block], agent=agent, **extra)


def _loaded(uuid: str, call_id: str, text: str, *, agent: str | None = None, **extra) -> dict:
    """The entry of the message that holds a loaded skill's text, linked to its call by sourceToolUseID."""
    return _entry("user", uuid, text, agent=agent, isMeta=True, sourceToolUseID=call_id, **extra)


def _stream_of(*entries: dict, parent: str | None = None) -> list[str]:
    return [_streamed(entry, parent=parent) for entry in entries]


class TestSkillTextInEdgeCases:
    """Several skills, a result that never arrived or arrived twice, and the 2.1.330 ``appendToToolResult`` shape."""

    @pytest.mark.parametrize("fold_thinking", [True, False])
    def test_each_skill_text_stays_with_its_own_call(self, fold_thinking: bool) -> None:
        # Two Skill calls in one message, whose results come back in reverse order, then one whose result the stream
        # repeats, one whose text was never written (the run was cut off after its result) and one that never got
        # its result, so its text, though in the transcript, has no result to join.
        transcript = [
            _tool_call("u1", "a", message_id="m1"),
            _tool_call("u2", "b", message_id="m1"),
            _result("u3", "b"),
            _loaded("u4", "b", "text of b"),
            _result("u5", "a"),
            _loaded("u6", "a", "text of a"),
            _tool_call("u7", "c", message_id="m2"),
            _result("u8", "c"),
            _loaded("u9", "c", "text of c"),
            _tool_call("u10", "d", message_id="m3"),
            _result("u11", "d"),
            _tool_call("u12", "e", message_id="m4"),
            _loaded("u13", "e", "text of e"),
        ]
        # The stream repeats c's result; e's call never got its result, so e's text was not streamed either.
        stream = _stream_of(*transcript[:9], transcript[7], *transcript[9:12])
        items, _ = parse_stream_json("\n".join(stream), fold_thinking=fold_thinking, transcript_records=transcript)
        assert _results(items) == {
            "b": ["Launching skill: b\n\ntext of b"],
            "a": ["Launching skill: a\n\ntext of a"],
            # The model read the result twice but the skill's text once.
            "c": ["Launching skill: c\n\ntext of c", "Launching skill: c"],
            "d": ["Launching skill: d"],
        }
        assert not any("text of e" in json.dumps(item.model_dump()) for item in items)
        assert all(item.type in ("function_call", "function_call_output") for item in items)
        if not fold_thinking:
            # Capture output keeps the call that never got its result, as incomplete.
            assert [(item.call_id, item.status) for item in items if item.type == "function_call"] == [
                ("a", "completed"),
                ("b", "completed"),
                ("c", "completed"),
                ("d", "completed"),
                ("e", "incomplete"),
            ]

    def test_a_compatibility_line_goes_into_the_result_and_its_instruction_after_the_skill_text(self) -> None:
        # Claude Code 2.1.330 can send a second message for a skill with a ``compatibility`` frontmatter line (only in
        # some session modes, not by default for ``claude -p``). It puts the message's appendToToolResult line into
        # the tool result itself and its text after the skill's text.
        transcript = [
            _tool_call("u1", "a", message_id="m1"),
            _result("u2", "a"),
            _loaded("u3", "a", "Base directory for this skill: /skills/a\n\n# A"),
            _loaded(
                "u4",
                "a",
                "An instruction about the compatibility line.",
                appendToToolResult="compatibility: needs a VPN",
            ),
        ]
        items, _ = parse_stream_json("\n".join(_stream_of(*transcript)), transcript_records=transcript)
        assert _results(items) == {
            "a": [
                "Launching skill: a\n\ncompatibility: needs a VPN\n\nBase directory for this skill: /skills/a\n\n# A"
                "\n\nAn instruction about the compatibility line."
            ]
        }


def _skill_load(prefix: str, call_id: str, skill: str, *, agent: str | None = None) -> list[dict]:
    """A Skill call, its result and the entry that holds the loaded text, ``text of <skill>``."""
    return [
        _tool_call(f"{prefix}-call", call_id, message_id=f"resp-{prefix}", agent=agent),
        _result(f"{prefix}-result", call_id, f"Launching skill: {skill}", agent=agent),
        _loaded(f"{prefix}-text", call_id, f"text of {skill}", agent=agent),
    ]


def _with_subagent(main: list[dict], child: list[dict]) -> tuple[str, list[dict]]:
    """A run whose main agent writes ``main``, starts a subagent that writes ``child``, and answers."""
    spawn = _tool_call("spawn-call", "spawn", message_id="resp-spawn", name="Agent")
    spawned = _result("spawn-result", "spawn", "done", toolUseResult={"agentId": "child"})
    answer = _entry("assistant", "main-answer", [{"type": "text", "text": "14"}], message_id="resp-answer")
    stream = _stream_of(*main, spawn) + _stream_of(*child, parent="spawn") + _stream_of(spawned, answer)
    # Claude Code writes the main agent's entries to the session's transcript and the subagent's to a file of its own.
    return "\n".join(stream), [*main, spawn, spawned, answer, *child]


class TestSkillTextBelongsToOneAgentsSkillCall:
    """The text a transcript entry links to a call id joins only a Skill call of the same agent, once.

    Through a model server the model makes the call ids, so they need not be unique: Kimi K2 (the kimi_k2 tool parser)
    numbers them per conversation, and the main agent and a subagent can each load a skill as ``functions.Skill:0``.
    """

    @pytest.mark.parametrize("fold_thinking", [True, False], ids=["evaluation", "capture"])
    def test_the_main_agent_and_a_subagent_each_get_their_own_skill_text(self, fold_thinking: bool) -> None:
        call = "functions.Skill:0"
        stream, transcript = _with_subagent(
            _skill_load("main", call, "a"), _skill_load("child", call, "b", agent="child")
        )
        items, _ = parse_stream_json(stream, fold_thinking=fold_thinking, transcript_records=transcript)
        if fold_thinking:
            assert _results(items) == {
                call: ["Launching skill: a\n\ntext of a", "Launching skill: b\n\ntext of b"],
                "spawn": ["done"],
            }
        else:
            # Capture output leaves the subagent's frames out, and its skill text with them.
            assert _results(items) == {call: ["Launching skill: a\n\ntext of a"], "spawn": ["done"]}
            assert "text of b" not in json.dumps([item.model_dump() for item in items])

    @pytest.mark.parametrize("fold_thinking", [True, False], ids=["evaluation", "capture"])
    def test_a_subagents_skill_text_does_not_join_the_main_agents_bash_call(self, fold_thinking: bool) -> None:
        # An id two agents share need not name the same tool: here the main agent's Bash call and the subagent's
        # Skill call are both call_0.
        bash = [
            _tool_call("main-call", "call_0", message_id="resp-main", name="Bash"),
            _result("main-result", "call_0", "Result: 14"),
        ]
        stream, transcript = _with_subagent(bash, _skill_load("child", "call_0", "b", agent="child"))
        items, _ = parse_stream_json(stream, fold_thinking=fold_thinking, transcript_records=transcript)
        child = ["Launching skill: b\n\ntext of b"] if fold_thinking else []
        assert _results(items) == {"call_0": ["Result: 14", *child], "spawn": ["done"]}

    def test_text_linked_to_a_bash_call_is_left_out(self) -> None:
        transcript = [
            _tool_call("u1", "call_0", message_id="m1", name="Bash"),
            _result("u2", "call_0", "Result: 14"),
            _loaded("u3", "call_0", "Base directory for this skill: /skills/a"),
        ]
        items, _ = parse_stream_json("\n".join(_stream_of(*transcript)), transcript_records=transcript)
        assert _results(items) == {"call_0": ["Result: 14"]}

    def test_an_id_that_names_two_calls_of_one_agent_is_left_out(self) -> None:
        # The main agent made two Skill calls with one id (a model that numbers its calls anew after a context
        # compaction could). Which text follows which call is not certain, so neither result gets one.
        call = "functions.Skill:0"
        transcript = [*_skill_load("first", call, "a"), *_skill_load("second", call, "b")]
        items, _ = parse_stream_json("\n".join(_stream_of(*transcript)), transcript_records=transcript)
        assert _results(items) == {call: ["Launching skill: a", "Launching skill: b"]}

    @pytest.mark.parametrize("fold_thinking", [True, False], ids=["evaluation", "capture"])
    def test_an_entry_read_twice_adds_its_text_once(self, fold_thinking: bool) -> None:
        # The same entries (same uuid) twice: the text entry repeated, and the whole transcript read again.
        transcript = list(SKILL_RUN["transcript"])
        transcript.insert(transcript.index(SKILL_ENTRY) + 1, dict(SKILL_ENTRY))
        items, _ = parse_stream_json(
            _capture_stream(SKILL_RUN), fold_thinking=fold_thinking, transcript_records=transcript + transcript
        )
        assert _results(items) == {SKILL_CALL_ID: [SKILL_RESULT], "call_ns5MdHHKci6nSW1KCjoSrc6O": ["Result: 14"]}


@pytest.mark.parametrize(
    "content, expected",
    [
        ("loaded text", ["loaded text"]),
        ([{"type": "text", "text": "loaded text"}], ["loaded text"]),
        ([{"type": "text", "text": "first"}, {"type": "text", "text": "second"}], ["first\n\nsecond"]),
        ([{"type": "text", "text": " "}], None),
        ([{"type": "image", "source": {}}], None),
        (None, None),
    ],
)
def test_tool_result_additions_read_the_text_linked_to_a_call(content, expected) -> None:
    records = [
        _tool_call("call-entry", "call", message_id="m1"),
        _result("result-entry", "call"),
        {**_loaded("text-entry", "call", "unused"), "message": {"role": "user", "content": content}},
        # An attachment is no message, including the skills Claude Code sends again after compacting the context; a
        # compaction summary names no call; an entry without a uuid, or a subagent's entry that does not name its
        # subagent, is not read.
        {"type": "attachment", "uuid": "x1", "sessionId": "session", "sourceToolUseID": "call", "attachment": {}},
        {
            "type": "attachment",
            "uuid": "x2",
            "sessionId": "session",
            "sourceToolUseID": "call",
            "attachment": {"type": "invoked_skills", "skills": [{"name": "x", "content": "loaded text"}]},
        },
        _entry("user", "x3", "Summary: loaded text", isCompactSummary=True),
        {key: value for key, value in _loaded("x4", "call", "no uuid").items() if key != "uuid"},
        {key: value for key, value in _loaded("x5", "call", "no agentId", agent="child").items() if key != "agentId"},
    ]
    additions = tool_result_additions(records)
    if expected is None:
        assert additions == {}
    else:
        assert additions == {("result-entry", "call"): ToolResultAdditions(result_lines=[], messages=expected)}


@pytest.mark.asyncio
async def test_unseeded_responses_do_not_pick_up_configured_skills(monkeypatch):
    agent = _make_agent()
    agent.server_client.global_config_dict = {"skills": {"path": "must-not-be-staged"}}
    run = AsyncMock(return_value=([], "model", {}))
    monkeypatch.setattr(ClaudeCodeAgent, "_run_claude_code", run)
    request = Request({"type": "http", "path_params": {}})
    await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="Question"))
    assert run.await_args.kwargs["skills_path"] is None
    assert "--bare" in agent._build_command(
        "model", "Question", skills_active=bool(run.await_args.kwargs["skills_path"])
    )


@pytest.mark.parametrize("effort", ["low", "max", "none"])
@pytest.mark.parametrize("thinking", ["enabled", "disabled"])
def test_row_effort_overrides_the_configured_solver_effort(effort, thinking):
    agent = _make_agent(reasoning_effort="high", thinking=thinking, max_thinking_tokens=4096)
    sampling = encode_model_sampling(ModelCallSampling(reasoning_effort=effort))
    with model_sampling_context(sampling):
        command = agent._build_command("model", "solve the problem")
    if effort == "none":
        assert "--effort" not in command and "--max-thinking-tokens" not in command
        assert command[command.index("--thinking") + 1] == "disabled"
    else:
        assert command[command.index("--effort") + 1] == effort
        assert "disabled" not in command
    command = agent._build_command("model", "solve the problem")
    assert command[command.index("--effort") + 1] == "high"
