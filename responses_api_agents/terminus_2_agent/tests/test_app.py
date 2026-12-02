# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import tomllib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import yaml
from harbor.agents.terminus_2.terminus_2 import Command, Terminus2
from harbor.environments.base import ExecResult
from harbor.llms.chat import Chat
from harbor.models.agent.context import AgentContext
from pydantic import ValidationError

from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef, ResourcesServerRef
from nemo_gym.core import NeMoGymEasyInputMessage, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.trajectory import transcript_to_atif
from responses_api_agents.terminus_2_agent.app import (
    Terminus2Agent,
    Terminus2AgentConfig,
    _extract_instruction,
)
from responses_api_agents.terminus_2_agent.llm import NemoGymLLM
from responses_api_agents.terminus_2_agent.output import trajectory_to_responses
from responses_api_agents.terminus_2_agent.terminus import LocalEnvironment, LocalTmuxSession, StandaloneTerminus2


def _config(**kwargs) -> Terminus2AgentConfig:
    return Terminus2AgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="app.py",
        name="terminus_2_agent",
        resources_server=ResourcesServerRef(type="resources_servers", name="resources"),
        model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        **kwargs,
    )


def _make_agent(**kwargs) -> Terminus2Agent:
    with patch("responses_api_agents.terminus_2_agent.app.Terminus2Agent.model_post_init"):
        agent = Terminus2Agent(config=_config(**kwargs), server_client=MagicMock(spec=ServerClient))
    agent.sem = asyncio.Semaphore(agent.config.concurrency)
    return agent


# The model-usage accounting of a host run in which every model response reported its usage.
_ACCOUNTED = {"calls_without_usage": 0, "cached_usage_known": True}


class TestInstructionExtraction:
    def test_string_input(self) -> None:
        assert _extract_instruction("do the task") == ("do the task", None)

    def test_single_user_keeps_existing_format(self) -> None:
        items = [
            NeMoGymEasyInputMessage(role="system", content="be careful"),
            NeMoGymEasyInputMessage(role="user", content="solve it"),
        ]
        assert _extract_instruction(items) == ("solve it", "be careful")

    def test_multiturn_history_is_preserved_with_roles(self) -> None:
        items = [
            NeMoGymEasyInputMessage(role="system", content="be careful"),
            NeMoGymEasyInputMessage(role="user", content="first"),
            NeMoGymEasyInputMessage(role="assistant", content="previous answer"),
            NeMoGymEasyInputMessage(role="user", content="second"),
        ]
        assert _extract_instruction(items) == (
            "System: be careful\n\nUser: first\n\nAssistant: previous answer\n\nUser: second",
            None,
        )


class TestLocalEnvironment:
    @pytest.mark.asyncio
    async def test_exec_uses_workspace_and_env(self, tmp_path: Path) -> None:
        environment = LocalEnvironment(tmp_path, command_timeout_sec=5)
        result = await environment.exec('printf \'%s:%s\' "$PWD" "$VALUE"', env={"VALUE": "ok"})
        assert result.return_code == 0
        assert result.stdout == f"{tmp_path}:ok"

    @pytest.mark.asyncio
    async def test_exec_timeout_is_reported(self, tmp_path: Path) -> None:
        environment = LocalEnvironment(tmp_path, command_timeout_sec=0.01)
        result = await environment.exec("sleep 1")
        assert result.return_code == 124
        assert "timed out" in (result.stderr or "")

    @pytest.mark.asyncio
    async def test_a_removed_workspace_moves_default_commands_to_the_root(self, tmp_path: Path) -> None:
        workspace = tmp_path / "task"
        workspace.mkdir()
        environment = LocalEnvironment(workspace, command_timeout_sec=5)
        # A command typed in the terminal can move the workspace away; Terminus's own tmux commands must still run.
        workspace.rename(tmp_path / "task.bak")

        result = await environment.exec("pwd")

        assert (result.return_code, result.stdout.strip()) == (0, "/")
        with pytest.raises(FileNotFoundError, match="does not exist"):
            await environment.exec("pwd", cwd=str(workspace))


class TestLocalTmuxSession:
    def test_macos_launcher_does_not_use_linux_script_flags(self, tmp_path: Path) -> None:
        session = LocalTmuxSession(
            session_name="terminus-test",
            environment=MagicMock(),
            logging_path=tmp_path / "pane.log",
            local_asciinema_recording_path=None,
            remote_asciinema_recording_path=None,
        )
        with patch("responses_api_agents.terminus_2_agent.terminus.sys.platform", "darwin"):
            command = session._tmux_start_session
        assert "script -qc" not in command
        assert "tmux new-session" in command

    def test_linux_launcher_stays_upstream(self, tmp_path: Path) -> None:
        session = LocalTmuxSession(
            session_name="terminus-test",
            environment=MagicMock(),
            logging_path=tmp_path / "pane.log",
            local_asciinema_recording_path=None,
            remote_asciinema_recording_path=None,
        )
        with patch("responses_api_agents.terminus_2_agent.terminus.sys.platform", "linux"):
            command = session._tmux_start_session
        assert "script -qc" in command


class TestStandaloneTerminus2:
    @pytest.mark.parametrize("capture_fails", [False, True])
    async def test_intermediate_reads_leave_interactive_keys_and_policy_cursor_intact(
        self, tmp_path: Path, capture_fails: bool
    ) -> None:
        agent = object.__new__(StandaloneTerminus2)
        agent._trajectory_steps = []
        agent.logger = MagicMock()
        env = AsyncMock()
        session = LocalTmuxSession("term", env, tmp_path / "pane", None, None)
        session._previous_buffer = "$ "
        commands = [Command("echo hel", 0), Command("lo\n", 0)]
        final_screen = "$ echo hello\nhello\n$ "
        middle = ExecResult(stdout="$ echo hel", stderr="", return_code=int(capture_fails))
        sent = ExecResult(stdout="", stderr="", return_code=0)
        env.exec.side_effect = [sent, middle, sent, ExecResult(stdout=final_screen, stderr="", return_code=0)]

        timeout, policy = await agent._execute_commands(commands, session)

        assert not timeout
        assert policy == "New Terminal Output:\n" + final_screen
        assert session._previous_buffer == final_screen
        operations = [str(call) for call in env.exec.await_args_list]
        assert "send-keys" in operations[0] and "echo hel" in operations[0]
        assert "capture-pane" in operations[1]
        assert "send-keys" in operations[2] and "lo" in operations[2]
        assert "capture-pane" in operations[3]
        if capture_fails:
            assert agent._pending_screens is None
        else:
            assert agent._pending_screens[2] == [
                "Terminal change after keystrokes:\necho hel",
                "Terminal change after keystrokes:\nlo\nhello\n$ ",
            ]

    @pytest.mark.asyncio
    async def test_tracks_two_consecutive_completion_claims(self) -> None:
        agent = object.__new__(StandaloneTerminus2)
        agent._consecutive_completion_claims = 0
        non_completion = ([], False, "", "analysis", "plan", MagicMock())
        completion = ([], True, "", "analysis", "plan", MagicMock())

        with patch.object(Terminus2, "_handle_llm_interaction", new=AsyncMock(side_effect=[completion, completion])):
            await agent._handle_llm_interaction()
            assert agent.finished_naturally is False
            await agent._handle_llm_interaction()
            assert agent.finished_naturally is True

        with patch.object(Terminus2, "_handle_llm_interaction", new=AsyncMock(return_value=non_completion)):
            await agent._handle_llm_interaction()
        assert agent.finished_naturally is False

    @pytest.mark.asyncio
    async def test_an_unparseable_reply_keeps_a_pending_completion_claim(self) -> None:
        # Harbor skips a reply it cannot parse without clearing its pending claim, so the next claim completes.
        agent = object.__new__(StandaloneTerminus2)
        completion = ([], True, "", "analysis", "plan", MagicMock())
        unparseable = ([], False, "ERROR: No valid JSON found in response", "", "", MagicMock())

        with patch.object(
            Terminus2, "_handle_llm_interaction", new=AsyncMock(side_effect=[completion, unparseable, completion])
        ):
            for _ in range(3):
                await agent._handle_llm_interaction()
        assert agent.finished_naturally is True

    @pytest.mark.parametrize(("status_code", "requests"), [(401, 1), (503, 3)])
    async def test_a_turn_sends_the_model_call_through_one_retry_layer(
        self, tmp_path: Path, status_code: int, requests: int
    ) -> None:
        llm = NemoGymLLM(model_name="m", api_base="http://model/v1")
        agent = StandaloneTerminus2(logs_dir=tmp_path, model_name="m", llm=llm)
        client = AsyncMock()
        client.post = AsyncMock(
            return_value=httpx.Response(
                status_code=status_code, request=httpx.Request("POST", "http://model/v1/chat/completions")
            )
        )

        with (
            patch("httpx.AsyncClient", return_value=client),
            patch.object(NemoGymLLM.call.retry, "sleep", AsyncMock()),
        ):
            with pytest.raises(httpx.HTTPStatusError):
                await agent._query_llm(Chat(llm), "prompt", (None, None, None))

        assert client.post.await_count == requests


class TestTrajectoryOutput:
    def test_explicit_results_follow_ids_and_a_shared_screen_follows_the_batch(self) -> None:
        step = {
            "source": "agent",
            "tool_calls": [
                {"tool_call_id": "write", "function_name": "bash_command"},
                {"tool_call_id": "read", "function_name": "bash_command"},
            ],
            "observation": {
                "results": [
                    {"source_call_id": "read", "content": "checksum"},
                    {"source_call_id": "write", "content": "write echo"},
                ]
            },
        }
        items = trajectory_to_responses({"steps": [step]})
        assert [(i["call_id"], i["output"]) for i in items if i["type"] == "function_call_output"] == [
            ("read", "checksum"),
            ("write", "write echo"),
        ]
        step["observation"]["results"] = [{"content": "one screen"}]
        items = trajectory_to_responses({"steps": [step]})
        assert [i["type"] for i in items] == ["message", "function_call", "function_call", "message"]
        assert (items[-1]["role"], items[-1]["content"]) == ("user", "one screen")

    def test_raw_content_preserves_training_fields_and_commands(self) -> None:
        trajectory = {
            "steps": [
                {
                    "source": "agent",
                    "message": 'prefix {"commands":[{"keystrokes":"ls\\n","duration":0.1}]} suffix',
                    "reasoning_content": "inspect",
                    "metrics": {
                        "prompt_token_ids": [1],
                        "completion_token_ids": [2],
                        "logprobs": [-0.1],
                        "extra": {"routed_experts": [[[3]]]},
                    },
                    "observation": {"results": [{"content": "file.txt"}]},
                }
            ]
        }

        output = trajectory_to_responses(trajectory)

        assert [item["type"] for item in output] == ["message", "function_call", "function_call_output"]
        assert output[0]["content"][0]["text"].startswith("<think>inspect</think>")
        assert output[0]["generation_token_ids"] == [2]
        assert output[0]["routed_experts"] == [[[3]]]
        assert output[1]["call_id"] == output[2]["call_id"] == "call_0_1"

    @pytest.mark.parametrize(
        "reply",
        [
            '{"commands": [{"keystrokes": "ls\\n", "duration": 0.1}',
            '{"commands":[{"keystrokes":"ls\\n"},{"keystrokes":"pwd\\n"}]}',
        ],
    )
    def test_feedback_on_an_unparsed_reply_is_a_user_turn_the_atif_export_accepts(self, reply: str) -> None:
        trajectory = {
            "steps": [
                {
                    "source": "agent",
                    "message": reply,
                    "observation": {
                        "results": [{"content": "Previous response had parsing errors:\nERROR: reply rejected"}]
                    },
                },
                {
                    "source": "agent",
                    "message": '{"commands":[{"keystrokes":"ls\\n","duration":0.1}]}',
                    "observation": {"results": [{"content": "file.txt"}]},
                },
            ]
        }

        output = trajectory_to_responses(trajectory)

        assert [item["type"] for item in output] == [
            "message",
            "message",
            "message",
            "function_call",
            "function_call_output",
        ]
        assert output[1]["role"] == "user" and output[1]["content"].startswith("Previous response had parsing errors")
        assert output[3]["call_id"] == output[4]["call_id"] == "call_1_1"
        trajectory = transcript_to_atif("task", output, session_id="s", agent_name="terminus-2", agent_version="1")
        # The feedback is the observation of the step whose reply ran nothing.
        assert "parsing errors" in trajectory.steps[1].observation.results[0].content


class TestResponses:
    @pytest.mark.asyncio
    async def test_default_workspace_is_temporary_and_removed(self) -> None:
        agent = _make_agent()
        seen_workspace: Path | None = None
        terminus = MagicMock(finished_naturally=True)
        terminus.setup = AsyncMock()
        terminus.close = AsyncMock()

        async def capture_workspace(_instruction, environment, _context) -> None:
            nonlocal seen_workspace
            seen_workspace = environment.cwd
            assert seen_workspace.is_dir()

        terminus.run = AsyncMock(side_effect=capture_workspace)
        agent._build_agent = MagicMock(return_value=terminus)
        body = NeMoGymResponseCreateParamsNonStreaming(model="model", input="task")

        await agent._run_terminus(body, "task", "http://model/v1")

        assert seen_workspace is not None
        assert not seen_workspace.exists()

    @pytest.mark.asyncio
    async def test_converts_terminus_trajectory(self) -> None:
        agent = _make_agent(system_prompt="system config", model="test-model")
        trajectory = {
            "steps": [
                {"step_id": 1, "source": "user", "message": "task"},
                {
                    "step_id": 2,
                    "source": "agent",
                    "message": "Analysis: inspect\nPlan: list files",
                    "tool_calls": [
                        {
                            "tool_call_id": "call_0_1",
                            "function_name": "bash_command",
                            "arguments": {"keystrokes": "ls\n", "duration": 0.1},
                        }
                    ],
                    "observation": {"results": [{"content": "file.txt"}]},
                    "metrics": {"prompt_tokens": 10, "completion_tokens": 4},
                },
            ],
            "final_metrics": {"total_prompt_tokens": 10, "total_completion_tokens": 4},
        }
        context = AgentContext(n_input_tokens=10, n_output_tokens=4, n_cache_tokens=0)
        agent._run_terminus = AsyncMock(
            return_value=(trajectory, context, {}, False, True, "chatcmpl-terminal", _ACCOUNTED)
        )

        body = NeMoGymResponseCreateParamsNonStreaming(
            model="ignored-request-model",
            input=[
                NeMoGymEasyInputMessage(role="system", content="input system"),
                NeMoGymEasyInputMessage(role="user", content="solve it"),
            ],
        )
        with patch.object(Terminus2Agent, "resolve_model_base_url", return_value="http://model/v1"):
            # On the host, max_output_tokens stays each model call's cap, as Terminal-Bench rows set it.
            response = await agent.responses(request=None, body=body.model_copy(update={"max_output_tokens": 32}))

        assert response.model == "test-model"
        assert response.id == "chatcmpl-terminal"
        assert response.temperature == 0.7
        assert [item.type for item in response.output] == ["message", "function_call", "function_call_output"]
        assert response.usage.total_tokens == 14
        # final_metrics reported no cache reads, so they stay unknown rather than zero.
        assert response.usage.input_tokens_details.cached_tokens is None
        assert response.usage.output_tokens_details.reasoning_tokens is None
        assert '"finished_naturally": true' in response.metadata["terminus_2"]
        called_instruction = agent._run_terminus.await_args.args[1]
        assert called_instruction == "system config\n\ninput system\n\nsolve it"
        assert agent._run_terminus.await_args.args[0].max_output_tokens == 32

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("accounting", "usage", "cached"),
        [
            (_ACCOUNTED, 14, 0),
            ({"calls_without_usage": 0, "cached_usage_known": False}, 14, None),
            # A response without usage, or a call the timeout cancelled, leaves the total unknown.
            ({"calls_without_usage": 1, "cached_usage_known": True}, None, None),
        ],
    )
    async def test_host_usage_is_reported_only_when_every_call_had_it(
        self, accounting: dict, usage: int | None, cached: int | None
    ) -> None:
        agent = _make_agent()
        trajectory = {
            "steps": [],
            "final_metrics": {"total_prompt_tokens": 10, "total_completion_tokens": 4, "total_cached_tokens": 0},
        }
        agent._run_terminus = AsyncMock(return_value=(trajectory, AgentContext(), {}, False, True, None, accounting))
        body = NeMoGymResponseCreateParamsNonStreaming(model="model", input="task")

        with patch.object(Terminus2Agent, "resolve_model_base_url", return_value="http://model/v1"):
            response = await agent.responses(request=None, body=body)

        assert (response.usage.total_tokens if response.usage else None) == usage
        assert (response.usage.input_tokens_details.cached_tokens if response.usage else None) == cached

    @pytest.mark.asyncio
    async def test_host_run_reports_the_model_usage_accounting(self) -> None:
        agent = _make_agent()
        llm = object.__new__(NemoGymLLM)
        llm.calls_without_usage, llm.cached_usage_known, llm.last_response_id = 1, True, None
        terminus = MagicMock(finished_naturally=False, context_length_exceeded=False, _llm=llm)
        terminus.setup = AsyncMock()
        terminus.close = AsyncMock()
        terminus.run = AsyncMock()
        agent._build_agent = MagicMock(return_value=terminus)
        body = NeMoGymResponseCreateParamsNonStreaming(model="model", input="task")

        *_, accounting = await agent._run_terminus(body, "task", "http://model/v1")

        assert accounting == {"calls_without_usage": 1, "cached_usage_known": True}

    @pytest.mark.asyncio
    async def test_empty_trajectory_gets_assistant_message(self) -> None:
        agent = _make_agent()
        agent._run_terminus = AsyncMock(
            return_value=({"steps": []}, AgentContext(), {}, False, False, None, _ACCOUNTED)
        )
        body = NeMoGymResponseCreateParamsNonStreaming(model="model", input="task")

        with patch.object(Terminus2Agent, "resolve_model_base_url", return_value="http://model/v1"):
            response = await agent.responses(request=None, body=body)

        assert len(response.output) == 1
        assert response.output[0].type == "message"

    @pytest.mark.asyncio
    async def test_direct_response_waits_for_concurrency_slot(self) -> None:
        agent = _make_agent()
        agent.sem = asyncio.Semaphore(0)
        agent._run_terminus = AsyncMock(
            return_value=({"steps": []}, AgentContext(), {}, False, False, None, _ACCOUNTED)
        )
        body = NeMoGymResponseCreateParamsNonStreaming(model="model", input="task")

        with patch.object(Terminus2Agent, "resolve_model_base_url", return_value="http://model/v1"):
            task = asyncio.create_task(agent.responses(request=None, body=body))
            await asyncio.sleep(0)
            agent._run_terminus.assert_not_awaited()
            agent.sem.release()
            await task

        agent._run_terminus.assert_awaited_once()


class TestConfig:
    def test_webserver_routes_build(self) -> None:
        _make_agent().setup_webserver()

    def test_defaults(self) -> None:
        config = _config()
        assert config.parser_name == "json"
        assert config.concurrency == 1
        assert config.record_terminal_session is False
        assert config.trajectory_config == {"raw_content": False}

    @pytest.mark.parametrize(("field", "value"), [("reasoning_effort", "high"), ("max_thinking_tokens", 1024)])
    def test_settings_harbor_applies_only_to_its_own_client_are_refused(self, field: str, value: object) -> None:
        # Harbor passes these to the LiteLLM client it builds itself; Gym's Model Server client never sees them.
        with pytest.raises(ValidationError, match=f"cannot apply {field}"):
            _config(**{field: value})
        assert getattr(_config(**{field: None}), field) is None

    @pytest.mark.parametrize("field", ["timeout", "model_timeout_sec", "command_timeout_sec"])
    @pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
    def test_timeouts_must_be_positive_and_finite(self, field: str, value: float) -> None:
        # The run timeout sets the supervisor's deadline and an owned sandbox's TTL.
        with pytest.raises(ValidationError, match=field):
            _config(**{field: value})

    @pytest.mark.parametrize(
        "relative_path,config_name",
        [
            ("configs/terminus_2_agent.yaml", "terminus_2_agent"),
            ("../anyterminal_agent/configs/anyterminal_terminus_2.yaml", "anyterminal_terminus_2"),
        ],
    )
    def test_yaml_parses(self, relative_path: str, config_name: str) -> None:
        path = Path(__file__).resolve().parent.parent / relative_path
        data = yaml.safe_load(path.read_text())
        assert config_name in data

    def test_requirements_share_harbor_pin(self) -> None:
        agent_dir = Path(__file__).resolve().parent.parent
        terminus_requirement = next(
            line
            for line in tomllib.loads((agent_dir / "pyproject.toml").read_text())["project"]["dependencies"]
            if line.startswith("harbor @")
        )
        harbor_requirement = next(
            line
            for line in tomllib.loads((agent_dir.parent / "harbor_agent" / "pyproject.toml").read_text())["project"][
                "dependencies"
            ]
            if line.startswith("harbor @")
        )
        assert terminus_requirement == harbor_requirement
