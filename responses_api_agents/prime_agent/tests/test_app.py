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
import http.client
import io
import json
import logging
import signal
import socket
import urllib.error
import urllib.request
import urllib.response
from contextlib import ExitStack, contextmanager
from pathlib import Path
from subprocess import CalledProcessError, CompletedProcess
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
import yaml

from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseReasoningItem,
)
from responses_api_agents.prime_agent.app import (
    PrimeAgent,
    PrimeAgentConfig,
    ResourcesServerRef,
    _extract_instruction,
    _kill_prime_processes,
    _process_groups_with_env,
    parse_prime_agent_events,
)
from responses_api_agents.prime_agent.setup_prime_agent import (
    PrimeAgentInstallerBlockedError,
    ensure_prime_agent,
)


def _config(**kwargs) -> PrimeAgentConfig:
    return PrimeAgentConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="",
        resources_server=ResourcesServerRef(type="resources_servers", name=""),
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _no_host_install():
    # Host-path tests never install the real CLI; the lazy-install test patches it itself.
    with patch("responses_api_agents.prime_agent.app.ensure_prime_agent"):
        yield


def _make_agent(**kwargs) -> PrimeAgent:
    # Startup installs nothing on the host, so the agent is built as served.
    return PrimeAgent(config=_config(**kwargs), server_client=MagicMock(spec=ServerClient))


def _message_end(role, content, **extra) -> str:
    return json.dumps({"type": "message_end", "message": {"role": role, "content": content, **extra}})


class TestSanity:
    def test_config_defaults(self) -> None:
        config = _config()
        assert config.concurrency == 8
        assert config.command == "prime-agent"
        assert config.command_parts == ["prime-agent"]
        assert config.kernel_venv == "outputs/prime_agent/kernel-venv"

    def test_semaphore_initialized(self) -> None:
        agent = _make_agent(concurrency=4)
        assert agent.sem._value == 4

    def test_host_runtime_installs_on_first_host_call_only(self) -> None:
        agent = _make_agent(prime_agent_version="0.7.0")
        with patch("responses_api_agents.prime_agent.app.ensure_prime_agent") as ensure:
            # Startup installs nothing on the host: agent sessions install inside the task sandbox.
            agent.model_post_init(None)
            ensure.assert_not_called()

            async def twice() -> None:
                await agent._ensure_local_runtime()
                await agent._ensure_local_runtime()

            asyncio.run(twice())
        ensure.assert_called_once_with("0.7.0")


class TestExtractInstruction:
    def test_user_only(self) -> None:
        user, system = _extract_instruction([NeMoGymEasyInputMessage(role="user", content="hello")])
        assert user == "hello"
        assert system is None

    def test_system_developer_and_user(self) -> None:
        items = [
            NeMoGymEasyInputMessage(role="system", content="be concise"),
            NeMoGymEasyInputMessage(role="developer", content="use tools"),
            NeMoGymEasyInputMessage(role="user", content="hi"),
        ]
        user, system = _extract_instruction(items)
        assert user == "hi"
        assert system == "be concise\n\nuse tools"

    def test_empty(self) -> None:
        user, system = _extract_instruction([])
        assert user == ""
        assert system is None


class TestParsePrimeAgentEvents:
    def test_empty(self) -> None:
        items, usage = parse_prime_agent_events("")
        assert items == []
        assert usage == {"input_tokens": 0, "output_tokens": 0, "cached_tokens": None}

    def test_assistant_text_and_usage(self) -> None:
        line = _message_end(
            "assistant",
            [{"type": "text", "text": "the answer is 4"}],
            usage={"input": 100, "output": 20, "cacheRead": 5},
        )
        items, usage = parse_prime_agent_events(line)
        assert len(items) == 1
        assert isinstance(items[0], NeMoGymResponseOutputMessage)
        assert items[0].content[0].text == "the answer is 4"
        assert usage == {"input_tokens": 105, "output_tokens": 20, "cached_tokens": 5}

    @pytest.mark.parametrize(
        ("cache_reads", "expected"),
        [([5, 7], 12), ([5, 0], None), ([0, 5], None), ([5, None], None)],
    )
    def test_cached_tokens_sum_only_measured_cache_reads(self, cache_reads, expected) -> None:
        lines = "\n".join(
            _message_end(
                "assistant",
                [{"type": "text", "text": "ok"}],
                usage={"input": 10, "output": 1, **({} if cache_read is None else {"cacheRead": cache_read})},
            )
            for cache_read in cache_reads
        )
        # Pi writes cacheRead=0 when the backend reported no cache details, so zero is not a measurement.
        assert parse_prime_agent_events(lines)[1]["cached_tokens"] == expected

    def test_user_and_non_terminal_events_ignored(self) -> None:
        user = _message_end("user", [{"type": "text", "text": "hi"}])
        update = json.dumps({"type": "message_update", "message": {"role": "assistant", "content": []}})
        assert parse_prime_agent_events(f"{user}\n{update}")[0] == []

    def test_ipython_call_and_result(self) -> None:
        lines = "\n".join(
            [
                _message_end(
                    "assistant",
                    [{"type": "toolCall", "id": "c1", "name": "ipython", "arguments": {"code": "6 * 7"}}],
                ),
                _message_end("toolResult", [{"type": "text", "text": "42"}], toolCallId="c1", isError=True),
                _message_end("assistant", [{"type": "text", "text": "\\boxed{42}"}]),
            ]
        )
        items, _ = parse_prime_agent_events(lines)
        assert isinstance(items[0], NeMoGymResponseFunctionToolCall)
        assert items[0].name == "ipython"
        assert json.loads(items[0].arguments) == {"code": "6 * 7"}
        assert isinstance(items[1], NeMoGymFunctionCallOutput)
        assert items[1].call_id == "c1"
        assert items[1].output == "42"
        assert items[1].status == "incomplete"
        assert isinstance(items[2], NeMoGymResponseOutputMessage)

    def test_malformed_lines_skipped(self) -> None:
        line = "not-json\n" + _message_end("assistant", [{"type": "text", "text": "ok"}])
        items, _ = parse_prime_agent_events(line)
        assert len(items) == 1

    def test_agent_error_is_masked(self) -> None:
        line = _message_end("assistant", [], stopReason="error", errorMessage="model failed")
        items, usage = parse_prime_agent_events(line)
        assert items == []
        assert usage == {"input_tokens": 0, "output_tokens": 0, "cached_tokens": None}

    def test_retried_model_error_keeps_the_run(self) -> None:
        error = _message_end("assistant", [], stopReason="error", errorMessage="503")
        done = _message_end("assistant", [{"type": "text", "text": "ok"}], usage={"output": 3})
        items, usage = parse_prime_agent_events(f"{error}\n{done}")
        assert [item.content[0].text for item in items] == ["ok"]
        assert usage["output_tokens"] == 3

    def test_reasoning_is_preserved_separately(self) -> None:
        line = _message_end(
            "assistant",
            [
                {"type": "thinking", "thinking": "check the arithmetic"},
                {"type": "text", "text": "the answer is 4"},
            ],
            usage={"input": 100, "output": 20},
        )
        items, _ = parse_prime_agent_events(line)
        assert len(items) == 2
        assert isinstance(items[0], NeMoGymResponseReasoningItem)
        assert items[0].summary[0].text == "check the arithmetic"
        assert isinstance(items[1], NeMoGymResponseOutputMessage)
        assert items[1].content[0].text == "the answer is 4"


class TestResponses:
    async def test_agent_failure_returns_empty_assistant(self) -> None:
        agent = _make_agent()
        request = MagicMock()
        request.path_params = {}
        result = ([], {"input_tokens": 0, "output_tokens": 0, "cached_tokens": None}, "test-model", False)
        with patch.object(PrimeAgent, "_run_prime_agent", new=AsyncMock(return_value=result)):
            response = await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="hello"))

        assert len(response.output) == 1
        assert response.output[0].content[0].text == ""
        assert response.usage.input_tokens_details.cached_tokens is None

    async def test_timeout_preserves_partial_output_and_sets_metadata(self) -> None:
        agent = _make_agent()
        request = MagicMock()
        request.path_params = {}
        output = [
            NeMoGymResponseOutputMessage(
                id="partial",
                content=[],
                role="assistant",
                status="completed",
                type="message",
            )
        ]
        usage = {"input_tokens": 7, "output_tokens": 3, "cached_tokens": 2}
        result = (output, usage, "test-model", True)
        with patch.object(PrimeAgent, "_run_prime_agent", new=AsyncMock(return_value=result)):
            response = await agent.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="hello"))

        assert response.output == output
        assert response.metadata["prime_agent_timed_out"] == "true"
        assert response.usage.input_tokens == 7
        assert response.usage.input_tokens_details.cached_tokens == 2
        assert response.usage.output_tokens == 3


class TestRunPrimeAgent:
    def test_process_groups_with_env_finds_matching_processes(self, tmp_path: Path) -> None:
        for pid, environ in {
            "117": b"HOME=/tmp\0PRIME_AGENT_CODING_AGENT_DIR=/tmp/agent\0",  # pragma: allowlist secret
            "298": b"PRIME_AGENT_CODING_AGENT_DIR=/tmp/other\0",
        }.items():
            process_dir = tmp_path / pid
            process_dir.mkdir()
            (process_dir / "environ").write_bytes(environ)

        with patch("responses_api_agents.prime_agent.app.os.getpgid", return_value=117):
            groups = _process_groups_with_env("PRIME_AGENT_CODING_AGENT_DIR", "/tmp/agent", tmp_path)

        assert groups == [117]

    def test_kill_prime_processes_includes_daemonized_processes(self) -> None:
        with (
            patch("responses_api_agents.prime_agent.app._descendant_pids", return_value=[298, 117]),
            patch("responses_api_agents.prime_agent.app.os.getpgid", side_effect={298: 117, 117: 117}.get),
            patch("responses_api_agents.prime_agent.app._process_groups_with_env", return_value=[117, 412]),
            patch("responses_api_agents.prime_agent.app.os.killpg") as killpg,
        ):
            _kill_prime_processes(99, Path("/tmp/agent"))

        assert killpg.call_args_list == [
            call(117, signal.SIGKILL),
            call(412, signal.SIGKILL),
            call(99, signal.SIGKILL),
        ]

    async def test_timeout_does_not_cancel_stdout_collection(self, tmp_path: Path) -> None:
        agent = _make_agent(timeout=0)
        release = asyncio.Event()
        state = {"cancelled": False}
        stdout = _message_end(
            "assistant",
            [{"type": "text", "text": "partial answer"}],
            usage={"input": 7, "output": 3},
        ).encode()

        async def communicate() -> tuple[bytes, bytes]:
            try:
                await release.wait()
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise
            return stdout, b""

        async def wait() -> int:
            await release.wait()
            return -signal.SIGKILL

        proc = MagicMock()
        proc.pid = 123
        proc.returncode = None
        proc.communicate = AsyncMock(side_effect=communicate)
        proc.wait = AsyncMock(side_effect=wait)

        with (
            patch.object(agent, "_workspace_root", return_value=tmp_path / "work"),
            patch(
                "responses_api_agents.prime_agent.app._kill_prime_processes",
                side_effect=lambda *_: release.set(),
            ) as kill_processes,
            patch(
                "responses_api_agents.prime_agent.app.asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)
            ) as create_subprocess,
        ):
            output, usage, model, timed_out = await agent._run_prime_agent("solve it", None, None)

        assert state["cancelled"] is False
        assert proc.communicate.await_count == 1
        kill_processes.assert_called_once_with(proc.pid, tmp_path / "work/.prime-home/.prime/agent")
        assert create_subprocess.await_args.kwargs["start_new_session"] is True
        command = list(create_subprocess.await_args.args)
        socket = Path(command[command.index("--daemon-socket") + 1])
        assert socket.parent.parent == Path("/tmp")
        assert not socket.parent.exists()
        assert output[0].content[0].text == "partial answer"
        assert usage == {"input_tokens": 7, "output_tokens": 3, "cached_tokens": None}
        assert model == agent.config.model
        assert timed_out is True

    async def test_client_exit_reaps_daemon_without_marking_timeout(self, tmp_path: Path) -> None:
        agent = _make_agent(timeout=60)
        release = asyncio.Event()
        stdout = _message_end("assistant", [{"type": "text", "text": "complete answer"}]).encode()

        async def communicate() -> tuple[bytes, bytes]:
            await release.wait()
            return stdout, b""

        async def wait() -> int:
            proc.returncode = 0
            return 0

        proc = MagicMock()
        proc.pid = 123
        proc.returncode = None
        proc.communicate = AsyncMock(side_effect=communicate)
        proc.wait = AsyncMock(side_effect=wait)

        with (
            patch.object(agent, "_workspace_root", return_value=tmp_path / "work"),
            patch(
                "responses_api_agents.prime_agent.app._kill_prime_processes",
                side_effect=lambda *_: release.set(),
            ) as kill_processes,
            patch(
                "responses_api_agents.prime_agent.app.asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)
            ),
        ):
            output, _, _, timed_out = await agent._run_prime_agent("solve it", None, None)

        kill_processes.assert_called_once_with(proc.pid, tmp_path / "work/.prime-home/.prime/agent")
        assert output[0].content[0].text == "complete answer"
        assert timed_out is False

    async def test_external_cancellation_kills_process_and_drains_output(self, tmp_path: Path) -> None:
        agent = _make_agent(timeout=60)
        started = asyncio.Event()
        release = asyncio.Event()
        state = {"cancelled": False}

        async def communicate() -> tuple[bytes, bytes]:
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise
            return b"", b""

        async def wait() -> int:
            await release.wait()
            return -signal.SIGKILL

        proc = MagicMock()
        proc.pid = 123
        proc.returncode = None
        proc.communicate = AsyncMock(side_effect=communicate)
        proc.wait = AsyncMock(side_effect=wait)

        with (
            patch.object(agent, "_workspace_root", return_value=tmp_path / "work"),
            patch(
                "responses_api_agents.prime_agent.app._kill_prime_processes",
                side_effect=lambda *_: release.set(),
            ) as kill_processes,
            patch(
                "responses_api_agents.prime_agent.app.asyncio.create_subprocess_exec", new=AsyncMock(return_value=proc)
            ) as create_subprocess,
        ):
            task = asyncio.create_task(agent._run_prime_agent("solve it", None, None))
            await started.wait()
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            else:
                raise AssertionError("expected Prime Agent run to be cancelled")

        assert state["cancelled"] is False
        assert proc.communicate.await_count == 1
        kill_processes.assert_called_once_with(proc.pid, tmp_path / "work/.prime-home/.prime/agent")
        assert create_subprocess.await_args.kwargs["start_new_session"] is True


class TestEnvironmentAndCommand:
    def test_env_isolates_config_and_shares_kernel(self, tmp_path: Path) -> None:
        kernel_venv = tmp_path / "kernel"
        agent = _make_agent(kernel_venv=str(kernel_venv), env={"NVIDIA_API_KEY": "k", "EMPTY": ""})
        home = tmp_path / "home"
        env = agent._env(home)
        assert env["HOME"] == str(home)
        assert env["PRIME_AGENT_CODING_AGENT_DIR"] == str(home / ".prime" / "agent")
        assert env["PRIME_AGENT_KERNEL_VENV"] == str(kernel_venv)
        assert "PRIME_AGENT_INTERNAL_LEGACY_OWNED_WORKER_FRONTEND" not in env
        assert env["PI_SKIP_VERSION_CHECK"] == "1"
        assert env["NVIDIA_API_KEY"] == "k"
        assert "EMPTY" not in env

    def test_command_uses_provider_model_system_prompt_and_private_daemon(self, tmp_path: Path) -> None:
        agent = _make_agent(
            model="policy/test-model",
            thinking="high",
            extra_args=["--no-skills"],
        )
        socket = tmp_path / "daemon.sock"
        command = agent._build_command("solve it", "be exact", socket)
        assert command[:6] == ["prime-agent", "--print", "--mode", "json", "--no-session", "--daemon-socket"]
        assert command[-4:] == ["be exact", "--no-skills", "--", "solve it"]
        assert command[command.index("--daemon-socket") + 1] == str(socket)
        assert command[command.index("--model") + 1] == "test-model"
        assert command[command.index("--thinking") + 1] == "high"

    def test_command_accepts_unqualified_model(self) -> None:
        agent = _make_agent(model="test-model")
        command = agent._build_command("solve it", None)
        assert "--provider" not in command
        assert command[command.index("--model") + 1] == "test-model"


class TestModelServer:
    def test_builds_prime_agent_provider_config(self) -> None:
        agent = _make_agent(
            model="Qwen3.6-35B-A3B",
            model_server=ModelServerRef(type="responses_api_models", name="policy_model"),
        )
        with patch.object(PrimeAgent, "resolve_model_base_url", return_value="http://model/v1"):
            config = agent._build_models_config()

        provider = config["providers"]["nemo"]
        assert agent._effective_model() == "nemo/Qwen3.6-35B-A3B"
        assert provider["baseUrl"] == "http://model/v1"
        assert provider["compat"]["supportsReasoningEffort"] is True
        assert provider["models"][0]["id"] == "Qwen3.6-35B-A3B"
        assert provider["models"][0]["maxTokens"] == 131072

    def test_preserves_explicit_provider_without_model_server(self) -> None:
        config = {"providers": {"custom": {"baseUrl": "https://example.test"}}}
        agent = _make_agent(models_config=config)
        assert agent._effective_model() == agent.config.model
        assert agent._build_models_config() == config


@contextmanager
def _patch_setup_env(tmp_path: Path, fake_run, *, which=None, https_open=None):
    which_fn = which or (lambda name: "/bin/npm" if name == "npm" else None)
    with ExitStack() as stack:
        stack.enter_context(
            patch("responses_api_agents.prime_agent.setup_prime_agent.shutil.which", side_effect=which_fn)
        )
        stack.enter_context(
            patch("responses_api_agents.prime_agent.setup_prime_agent.Path.home", return_value=tmp_path)
        )
        run_mock = stack.enter_context(
            patch("responses_api_agents.prime_agent.setup_prime_agent.subprocess.run", side_effect=fake_run)
        )
        sleep_mock = stack.enter_context(patch("responses_api_agents.prime_agent.setup_prime_agent.time.sleep"))
        open_mock = stack.enter_context(
            patch.object(
                urllib.request.HTTPSHandler,
                "https_open",
                side_effect=https_open if https_open is not None else AssertionError("unexpected HTTPS probe"),
            )
        )
        stack.enter_context(
            patch.object(
                urllib.request.HTTPHandler,
                "http_open",
                side_effect=AssertionError("unexpected HTTP probe"),
            )
        )
        yield run_mock, sleep_mock, open_mock


def _make_script_and_checksum_run(
    script_body: str,
    *,
    curl_stdout: str = "text/plain; charset=utf-8",
    sh_exc: CalledProcessError | None = None,
    sh_stdout: str = "",
    sh_stderr: str = "error: expected one valid checksum for prime-agent-0.7.0-linux-x64.tar.gz",
):
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[0] == "curl":
            Path(cmd[cmd.index("-o") + 1]).write_text(script_body, encoding="utf-8")
            return CompletedProcess(cmd, 0, stdout=curl_stdout, stderr="")
        if sh_exc is not None:
            raise sh_exc
        raise CalledProcessError(1, cmd, output=sh_stdout, stderr=sh_stderr)

    return calls, fake_run


def _http_message(headers: dict[str, str]) -> http.client.HTTPMessage:
    msg = http.client.HTTPMessage()
    for key, value in headers.items():
        msg[key] = value
    return msg


def _http_response(url: str, code: int, headers: dict[str, str], body: bytes) -> urllib.response.addinfourl:
    resp = urllib.response.addinfourl(io.BytesIO(body), _http_message(headers), url, code=code)
    resp.msg = "Found" if code == 302 else "OK"
    return resp


def _http_error(url: str, code: int, msg: str, headers: dict[str, str], body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, msg, _http_message(headers), io.BytesIO(body))


class TestSetup:
    RELEASE_HOST = "pub-728493de92a943e2a9b2d17b4719f318.r2.dev"
    CHECKSUM_MANIFEST_URL = f"https://{RELEASE_HOST}/releases/v0.7.0/SHA256SUMS"

    def test_existing_version_matches_pin(self) -> None:
        result = CompletedProcess(["prime-agent", "--version"], 0, stdout="0.7.0\n", stderr="")
        with (
            patch("responses_api_agents.prime_agent.setup_prime_agent.shutil.which", return_value="/bin/prime-agent"),
            patch("responses_api_agents.prime_agent.setup_prime_agent.subprocess.run", return_value=result) as run,
        ):
            ensure_prime_agent("0.7.0")

        run.assert_called_once_with(["/bin/prime-agent", "--version"], check=True, capture_output=True, text=True)

    def test_existing_version_must_match_pin(self) -> None:
        result = CompletedProcess(["prime-agent", "--version"], 0, stdout="0.8.0\n", stderr="")
        with (
            patch("responses_api_agents.prime_agent.setup_prime_agent.shutil.which", return_value="/bin/prime-agent"),
            patch("responses_api_agents.prime_agent.setup_prime_agent.subprocess.run", return_value=result),
            pytest.raises(RuntimeError, match="does not match configured version"),
        ):
            ensure_prime_agent("0.7.0")

    def test_installer_vendor_marker_only_blames_release_host_and_skips_retries(self, tmp_path: Path) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        original_exc = CalledProcessError(
            1,
            ["sh", "install.sh"],
            output="",
            stderr="Redirected to https://blocked.dnsfilter.com/block — Website Filtered\n",
        )
        calls, fake_run = _make_script_and_checksum_run(script_body, sh_exc=original_exc)

        with _patch_setup_env(tmp_path, fake_run) as (run_mock, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError) as exc_info:
                ensure_prime_agent("0.7.0")

        assert exc_info.value.__cause__ is original_exc
        msg = str(exc_info.value)
        assert self.RELEASE_HOST in msg
        assert f"for {self.RELEASE_HOST}:" in msg
        assert "blocked.dnsfilter.com" not in msg.split(":")[0]
        assert "DNS/web filtering" in msg
        assert "preinstall" in msg
        assert [cmd[0] for cmd in calls] == ["curl", "sh"]
        for call_args in run_mock.call_args_list:
            assert call_args.kwargs["encoding"] == "utf-8"
            assert call_args.kwargs["errors"] == "replace"
        sleep_mock.assert_not_called()

    def test_installer_stdout_html_content_type_only_skips_retries(self, tmp_path: Path) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        calls, fake_run = _make_script_and_checksum_run(
            script_body,
            sh_stdout="Content-Type: text/html; charset=utf-8\n",
            sh_stderr="",
        )

        with _patch_setup_env(tmp_path, fake_run) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError, match="unexpected HTML Content-Type"):
                ensure_prime_agent("0.7.0")

        assert [cmd[0] for cmd in calls] == ["curl", "sh"]
        sleep_mock.assert_not_called()

    def test_curl_block_page_stderr_skips_retries(self, tmp_path: Path) -> None:
        original_exc = CalledProcessError(
            22,
            ["curl"],
            output="",
            stderr="Website Filtered by blocked.dnsfilter.com",
        )
        calls = 0

        def fake_run(cmd, **kwargs):
            nonlocal calls
            calls += 1
            raise original_exc

        with _patch_setup_env(tmp_path, fake_run) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError, match="app.primeintellect.ai") as exc_info:
                ensure_prime_agent("0.7.0")

        assert exc_info.value.__cause__ is original_exc
        assert calls == 1
        sleep_mock.assert_not_called()

    def test_curl_html_content_type_prevents_executing_install_script(self, tmp_path: Path) -> None:
        calls, fake_run = _make_script_and_checksum_run(
            "#!/bin/sh\necho ok\n",
            curl_stdout="text/html; charset=utf-8",
        )

        with _patch_setup_env(tmp_path, fake_run) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError, match="Content-Type: text/html"):
                ensure_prime_agent("0.7.0")

        assert [cmd[0] for cmd in calls] == ["curl"]
        sleep_mock.assert_not_called()

    def test_downloaded_html_with_leading_comment_and_bom_is_not_executed(self, tmp_path: Path) -> None:
        calls, fake_run = _make_script_and_checksum_run(
            "<!-- filter -->\n\ufeff<!DOCTYPE   HTML><body>blocked</body>",
            curl_stdout="",
        )

        with _patch_setup_env(tmp_path, fake_run) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError, match="app.primeintellect.ai"):
                ensure_prime_agent("0.7.0")

        assert [cmd[0] for cmd in calls] == ["curl"]
        sleep_mock.assert_not_called()

    def test_valid_shebang_script_mentioning_filtering_and_html_executes(self, tmp_path: Path) -> None:
        calls: list[list[str]] = []
        installed = False

        def fake_which(name: str) -> str | None:
            if name == "npm":
                return "/bin/npm"
            if name == "prime-agent" and installed:
                return "/bin/prime-agent"
            return None

        def fake_run(cmd, **kwargs):
            nonlocal installed
            calls.append(cmd)
            if cmd[0] == "curl":
                Path(cmd[cmd.index("-o") + 1]).write_text(
                    "#!/bin/sh\n"
                    "# Check for web filtering / content filtering / Website Filtered\n"
                    "# Content-Type: text/html\n"
                    'echo "<html>ok</html>"\n',
                    encoding="utf-8",
                )
                return CompletedProcess(cmd, 0, stdout="text/plain", stderr="")
            if cmd[0] == "sh":
                installed = True
                return CompletedProcess(cmd, 0, stdout="", stderr="")
            return CompletedProcess(cmd, 0, stdout="0.7.0\n", stderr="")

        with _patch_setup_env(tmp_path, fake_run, which=fake_which):
            ensure_prime_agent("0.7.0")

        assert [cmd[0] for cmd in calls] == ["curl", "sh", "/bin/prime-agent"]

    def test_checksum_error_with_html_on_github_and_404_xml_on_r2_preserves_retries(self, tmp_path: Path) -> None:
        script_body = (
            "#!/bin/sh\n"
            "# See https://github.com/PrimeIntellect-ai/prime-agent\n"
            "# Installer: https://app.primeintellect.ai/prime-agent/install.sh\n"
            f'BASE="https://{self.RELEASE_HOST}"\n'
        )
        _, fake_run = _make_script_and_checksum_run(script_body)
        probed_urls: list[str] = []

        def fake_https_open(req):
            probed_urls.append(req.full_url)
            assert req.host == self.RELEASE_HOST
            raise _http_error(
                req.full_url,
                404,
                "Not Found",
                {"Content-Type": "application/xml"},
                b"<Error><Code>NoSuchKey</Code></Error>",
            )

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        assert probed_urls == [self.CHECKSUM_MANIFEST_URL] * 3
        assert sleep_mock.call_args_list == [call(2), call(4)]

    def test_checksum_error_with_r2_html_only_probe_skips_retries(self, tmp_path: Path) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        original_exc = CalledProcessError(
            1,
            ["sh", "install.sh"],
            output="",
            stderr="error: expected one valid checksum for prime-agent-0.7.0-linux-x64.tar.gz",
        )
        calls, fake_run = _make_script_and_checksum_run(script_body, sh_exc=original_exc)
        probed_urls: list[str] = []

        def fake_https_open(req):
            probed_urls.append(req.full_url)
            return _http_response(
                req.full_url,
                200,
                {"Content-Type": "text/html; charset=utf-8"},
                b"<!DOCTYPE html><html><body>Blocked</body></html>",
            )

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError) as exc_info:
                ensure_prime_agent("0.7.0")

        assert exc_info.value.__cause__ is original_exc
        assert probed_urls == [self.CHECKSUM_MANIFEST_URL]
        assert self.RELEASE_HOST in str(exc_info.value)
        assert "after checksum error" in str(exc_info.value)
        assert [cmd[0] for cmd in calls] == ["curl", "sh"]
        sleep_mock.assert_not_called()

    @pytest.mark.parametrize(
        "location",
        [
            "https://blocked.dnsfilter.com/block",
            "https://blocked.dnsfilter.com./block",
        ],
    )
    def test_checksum_error_with_redirect_to_filter_host_does_not_follow(self, tmp_path: Path, location: str) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        calls, fake_run = _make_script_and_checksum_run(script_body)
        probed_urls: list[str] = []
        responses: list[urllib.response.addinfourl] = []

        def fake_https_open(req):
            probed_urls.append(req.full_url)
            resp = _http_response(req.full_url, 302, {"Location": location}, b"")
            responses.append(resp)
            return resp

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError, match="HTTP 302 redirect to DNS/web filter"):
                ensure_prime_agent("0.7.0")

        assert probed_urls == [self.CHECKSUM_MANIFEST_URL]
        assert len(responses) == 1
        assert responses[0].fp.closed
        assert [cmd[0] for cmd in calls] == ["curl", "sh"]
        sleep_mock.assert_not_called()

    @pytest.mark.parametrize(
        ("code", "headers", "body", "match"),
        [
            (451, {"Content-Type": "text/plain"}, b"Unavailable", "HTTP 451 blocked response"),
            (403, {"Content-Type": "text/plain"}, b"Website Filtered", "HTTP 403 DNS/web filter block page"),
        ],
    )
    def test_checksum_error_with_blocked_http_status_skips_retries(
        self, tmp_path: Path, code: int, headers: dict[str, str], body: bytes, match: str
    ) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        calls, fake_run = _make_script_and_checksum_run(script_body)

        def fake_https_open(req):
            raise _http_error(req.full_url, code, "Blocked", headers, body)

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError, match=match):
                ensure_prime_agent("0.7.0")

        assert [cmd[0] for cmd in calls] == ["curl", "sh"]
        sleep_mock.assert_not_called()

    def test_checksum_error_with_generic_403_html_waf_preserves_retries(self, tmp_path: Path) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        _, fake_run = _make_script_and_checksum_run(script_body)

        def fake_https_open(req):
            raise _http_error(
                req.full_url,
                403,
                "Forbidden",
                {"Content-Type": "text/html"},
                b"<html><body>Access Denied</body></html>",
            )

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        assert sleep_mock.call_args_list == [call(2), call(4)]

    @pytest.mark.parametrize(
        "errno",
        [e for e in (socket.EAI_NONAME, getattr(socket, "EAI_NODATA", None)) if e is not None],
    )
    def test_checksum_error_with_nxdomain_probe_skips_retries(self, tmp_path: Path, errno: int) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        calls, fake_run = _make_script_and_checksum_run(script_body)

        def fake_https_open(req):
            raise urllib.error.URLError(socket.gaierror(errno, "DNS resolution failed"))

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError, match="DNS lookup failed"):
                ensure_prime_agent("0.7.0")

        assert [cmd[0] for cmd in calls] == ["curl", "sh"]
        sleep_mock.assert_not_called()

    @pytest.mark.parametrize(
        "probe_exc",
        [
            urllib.error.URLError(TimeoutError("timed out")),
            urllib.error.URLError(socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")),
            http.client.IncompleteRead(b""),
            UnicodeEncodeError("idna", ".", 0, 1, "label empty"),
        ],
    )
    def test_checksum_error_with_transient_probe_error_preserves_retries(
        self, tmp_path: Path, probe_exc: Exception
    ) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        _, fake_run = _make_script_and_checksum_run(script_body)

        with _patch_setup_env(tmp_path, fake_run, https_open=probe_exc) as (_, sleep_mock, _):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        assert sleep_mock.call_args_list == [call(2), call(4)]

    @pytest.mark.parametrize("close_exc", [OSError("close failed"), http.client.HTTPException("bad close")])
    def test_checksum_error_with_http_error_close_failure_preserves_retries(
        self, tmp_path: Path, close_exc: Exception
    ) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        _, fake_run = _make_script_and_checksum_run(script_body)

        def fake_https_open(req):
            err = _http_error(req.full_url, 404, "Not Found", {"Content-Type": "application/xml"}, b"<Error/>")
            err.close = MagicMock(side_effect=close_exc)
            raise err

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        assert sleep_mock.call_args_list == [call(2), call(4)]

    def test_checksum_error_with_malformed_redirect_location_preserves_retries(self, tmp_path: Path) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        _, fake_run = _make_script_and_checksum_run(script_body)
        responses: list[urllib.response.addinfourl] = []

        def fake_https_open(req):
            resp = _http_response(req.full_url, 302, {"Location": "http://[invalid"}, b"")
            responses.append(resp)
            return resp

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        assert len(responses) == 3
        assert all(resp.fp.closed for resp in responses)
        assert sleep_mock.call_args_list == [call(2), call(4)]

    def test_checksum_error_ignores_malformed_and_unsafe_probe_urls(self, tmp_path: Path) -> None:
        overlong_host = f"{'a' * 63}.{'b' * 63}.{'c' * 63}.{'d' * 63}.r2.dev"
        script_body = (
            "#!/bin/sh\n"
            "# https://... https://./ https://user:pass@example.com/a\n"
            "# https://example.com:99999/b https://169.254.169.254/latest/meta-data/\n"
            "# https://127.1/a https://0177.0.0.1/a https://0xa9.0xfe.0xa9.0xfe/a\n"
            "# https://[::1]/a https://[::ffff:127.0.0.1]/a https://metadata.google.internal/\n"
            f"# https://{self.RELEASE_HOST}:8443/x https://evil.example.com/a.txt\n"
            f"# http://{self.RELEASE_HOST}/a\n"
            f"# https://{overlong_host}/a\n"
            "# http://127.0.0.2/a http://localhost:8000/health\n"
        )
        _, fake_run = _make_script_and_checksum_run(script_body)

        with _patch_setup_env(tmp_path, fake_run) as (_, sleep_mock, open_mock):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        open_mock.assert_not_called()
        assert sleep_mock.call_args_list == [call(2), call(4)]

    @pytest.mark.parametrize(
        "sh_stderr",
        [
            "HTTP/1.1 403 Forbidden\nContent-Type: text/html\n<html>denied</html>\n",
            "HTTP/1.1 404 Not Found\nContent-Type: text/html\n<html>missing</html>\n",
            "HTTP/1.1 429 Too Many Requests\nContent-Type: text/html\n<html>slow down</html>\n",
            "HTTP/1.1 500 Internal Server Error\nContent-Type: text/html\n<html>err</html>\n",
            "HTTP/1.1 503 Service Unavailable\nContent-Type: text/html\n<html>busy</html>\n",
            "HTTP/1.1 522 Connection Timed Out\nContent-Type: text/html\n<html>timeout</html>\n",
            "error: expected one valid checksum for foo\n<html><body>403 Access Denied</body></html>\n",
            "error: expected one valid checksum for foo\n<html><body>500 Internal Server Error</body></html>\n",
        ],
    )
    def test_output_non_2xx_http_html_errors_preserve_retries(self, tmp_path: Path, sh_stderr: str) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        _, fake_run = _make_script_and_checksum_run(script_body, sh_stderr=sh_stderr)

        def fake_https_open(req):
            raise _http_error(req.full_url, 404, "Not Found", {"Content-Type": "application/xml"}, b"<Error/>")

        https_open = fake_https_open if "expected one valid checksum" in sh_stderr else None
        with _patch_setup_env(tmp_path, fake_run, https_open=https_open) as (_, sleep_mock, _):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        assert sleep_mock.call_args_list == [call(2), call(4)]

    def test_output_http_451_skips_retries(self, tmp_path: Path) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        calls, fake_run = _make_script_and_checksum_run(
            script_body,
            sh_stderr="HTTP/1.1 451 Unavailable For Legal Reasons\n",
        )

        with _patch_setup_env(tmp_path, fake_run) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError, match="HTTP 451 blocked response"):
                ensure_prime_agent("0.7.0")

        assert [cmd[0] for cmd in calls] == ["curl", "sh"]
        sleep_mock.assert_not_called()

    def test_output_html_block_page_with_standalone_504_still_skips_retries(self, tmp_path: Path) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        calls, fake_run = _make_script_and_checksum_run(
            script_body,
            sh_stderr='<!DOCTYPE html><html><body><svg viewBox="0 0 504 504"></svg></body></html>',
        )

        with _patch_setup_env(tmp_path, fake_run) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError, match="unexpected HTML document"):
                ensure_prime_agent("0.7.0")

        assert [cmd[0] for cmd in calls] == ["curl", "sh"]
        sleep_mock.assert_not_called()

    @pytest.mark.parametrize(
        ("sh_stderr", "match"),
        [
            ("<!DOCTYPE html><html><title>Forbidden</title><body>Blocked</body></html>", "unexpected HTML document"),
            (
                "<!DOCTYPE html><html><title>Unauthorized</title><body>Blocked</body></html>",
                "unexpected HTML document",
            ),
            ("Content-Type: text/html\nsh: jq: not found\n", "unexpected HTML Content-Type"),
            ("HTTP 451 Unavailable For Legal Reasons\n", "HTTP 451 blocked response"),
        ],
    )
    def test_output_block_page_with_bare_http_words_or_plain_451_skips_retries(
        self, tmp_path: Path, sh_stderr: str, match: str
    ) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        calls, fake_run = _make_script_and_checksum_run(script_body, sh_stderr=sh_stderr)

        with _patch_setup_env(tmp_path, fake_run) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError, match=match):
                ensure_prime_agent("0.7.0")

        assert [cmd[0] for cmd in calls] == ["curl", "sh"]
        sleep_mock.assert_not_called()

    def test_curl_returned_error_451_skips_retries(self, tmp_path: Path) -> None:
        calls = 0

        def fake_run(cmd, **kwargs):
            nonlocal calls
            calls += 1
            raise CalledProcessError(22, cmd, output="", stderr="curl: (22) The requested URL returned error: 451")

        with _patch_setup_env(tmp_path, fake_run) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError, match="HTTP 451 blocked response"):
                ensure_prime_agent("0.7.0")

        assert calls == 1
        sleep_mock.assert_not_called()

    def test_curl_500_with_html_stdout_preserves_retries(self, tmp_path: Path) -> None:
        calls = 0

        def fake_run(cmd, **kwargs):
            nonlocal calls
            calls += 1
            raise CalledProcessError(
                22,
                cmd,
                output="Content-Type: text/html\n<html>error</html>\n",
                stderr="HTTP/1.1 500 Internal Server Error\n",
            )

        with _patch_setup_env(tmp_path, fake_run) as (_, sleep_mock, _):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        assert calls == 3
        assert sleep_mock.call_args_list == [call(2), call(4)]

    def test_checksum_error_probes_only_known_release_host_when_present(self, tmp_path: Path) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n# https://docs.s3.amazonaws.com/index.html\n'
        _, fake_run = _make_script_and_checksum_run(script_body)
        probed_urls: list[str] = []

        def fake_https_open(req):
            probed_urls.append(req.full_url)
            if req.host == "docs.s3.amazonaws.com":
                return _http_response(
                    req.full_url,
                    200,
                    {"Content-Type": "text/html"},
                    b"<!DOCTYPE html><html><body>Docs</body></html>",
                )
            raise _http_error(
                req.full_url,
                404,
                "Not Found",
                {"Content-Type": "application/xml"},
                b"<Error><Code>NoSuchKey</Code></Error>",
            )

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        assert probed_urls == [self.CHECKSUM_MANIFEST_URL] * 3
        assert sleep_mock.call_args_list == [call(2), call(4)]

    def test_checksum_error_fallback_host_generic_html_preserves_retries(self, tmp_path: Path) -> None:
        script_body = "#!/bin/sh\n# https://docs.s3.amazonaws.com/index.html\n"
        _, fake_run = _make_script_and_checksum_run(script_body)
        probed_urls: list[str] = []

        def fake_https_open(req):
            probed_urls.append(req.full_url)
            return _http_response(
                req.full_url,
                200,
                {"Content-Type": "text/html; charset=utf-8"},
                b"<!DOCTYPE html><html><body>Docs</body></html>",
            )

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        assert probed_urls == ["https://docs.s3.amazonaws.com/index.html"] * 3
        assert sleep_mock.call_args_list == [call(2), call(4)]

    def test_checksum_error_fallback_host_vendor_marker_skips_retries(self, tmp_path: Path) -> None:
        script_body = "#!/bin/sh\n# https://rotated-release.r2.dev/releases/v0.7.0/SHA256SUMS\n"
        calls, fake_run = _make_script_and_checksum_run(script_body)

        def fake_https_open(req):
            return _http_response(
                req.full_url,
                200,
                {"Content-Type": "text/html"},
                b"<!DOCTYPE html><html><body>Website Filtered</body></html>",
            )

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError, match="rotated-release.r2.dev"):
                ensure_prime_agent("0.7.0")

        assert [cmd[0] for cmd in calls] == ["curl", "sh"]
        sleep_mock.assert_not_called()

    def test_checksum_error_with_text_plain_vendor_marker_probe_skips_retries(self, tmp_path: Path) -> None:
        script_body = f'#!/bin/sh\nBASE="https://{self.RELEASE_HOST}"\n'
        calls, fake_run = _make_script_and_checksum_run(script_body)

        def fake_https_open(req):
            return _http_response(req.full_url, 200, {"Content-Type": "text/plain"}, b"Website Filtered")

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError, match="DNS/web filter block page"):
                ensure_prime_agent("0.7.0")

        assert [cmd[0] for cmd in calls] == ["curl", "sh"]
        sleep_mock.assert_not_called()

    @pytest.mark.parametrize(
        "script_body",
        [
            "#!/bin/sh\n# https://github.com/PrimeIntellect-ai/prime-agent\n",
            "#!/bin/sh\n# https://other-bucket.r2.dev/old\n",
        ],
    )
    def test_vendor_marker_blames_release_host_in_output_over_script_comment(
        self, tmp_path: Path, script_body: str
    ) -> None:
        _, fake_run = _make_script_and_checksum_run(
            script_body,
            sh_stderr=f"GET https://{self.RELEASE_HOST}/manifest.json -> Website Filtered",
        )

        with _patch_setup_env(tmp_path, fake_run) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError) as exc_info:
                ensure_prime_agent("0.7.0")

        assert f"for {self.RELEASE_HOST}:" in str(exc_info.value)
        sleep_mock.assert_not_called()

    def test_shell_parameter_expansion_release_url_is_probed(self, tmp_path: Path) -> None:
        script_body = f'#!/bin/sh\nBASE="${{PRIME_BASE_URL:-https://{self.RELEASE_HOST}}}"\n'
        _, fake_run = _make_script_and_checksum_run(script_body)
        probed_urls: list[str] = []

        def fake_https_open(req):
            probed_urls.append(req.full_url)
            return _http_response(
                req.full_url,
                200,
                {"Content-Type": "text/html"},
                b"<html>blocked</html>",
            )

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(PrimeAgentInstallerBlockedError):
                ensure_prime_agent("0.7.0")

        assert probed_urls == [self.CHECKSUM_MANIFEST_URL]
        sleep_mock.assert_not_called()

    def test_checksum_error_caps_probe_targets_per_attempt(self, tmp_path: Path) -> None:
        hosts = [f"bucket-{i}.r2.dev" for i in range(4)]
        script_body = "#!/bin/sh\n" + "\n".join(f'URL{i}="https://{h}/SHA256SUMS"' for i, h in enumerate(hosts)) + "\n"
        _, fake_run = _make_script_and_checksum_run(script_body)
        probed_urls: list[str] = []

        def fake_https_open(req):
            probed_urls.append(req.full_url)
            raise _http_error(
                req.full_url,
                404,
                "Not Found",
                {"Content-Type": "application/xml"},
                b"<Error><Code>NoSuchKey</Code></Error>",
            )

        with _patch_setup_env(tmp_path, fake_run, https_open=fake_https_open) as (_, sleep_mock, _):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        assert len(set(probed_urls)) == 3
        assert len(probed_urls) == 9
        assert sleep_mock.call_args_list == [call(2), call(4)]

    def test_transient_curl_error_retries_and_truncates_warning_tail(self, tmp_path: Path, caplog) -> None:
        calls = 0
        long_stderr = "x" * 2500 + "TAIL_MARKER"

        def fake_run(cmd, **kwargs):
            nonlocal calls
            calls += 1
            raise CalledProcessError(28, cmd, output="", stderr=long_stderr)

        with caplog.at_level(logging.WARNING), _patch_setup_env(tmp_path, fake_run) as (_, sleep_mock, _):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        assert calls == 3
        assert sleep_mock.call_args_list == [call(2), call(4)]
        download_logs = [r.message for r in caplog.records if "download failed:" in r.message]
        assert len(download_logs) == 3
        assert all("TAIL_MARKER" in msg and len(msg) < 2100 for msg in download_logs)

    def test_transient_sh_error_truncates_warning_tail(self, tmp_path: Path, caplog) -> None:
        long_stderr = "y" * 2500 + "SH_TAIL_MARKER"
        _, fake_run = _make_script_and_checksum_run("#!/bin/sh\necho hi\n", sh_stderr=long_stderr)

        with caplog.at_level(logging.WARNING), _patch_setup_env(tmp_path, fake_run) as (_, sleep_mock, _):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        assert sleep_mock.call_args_list == [call(2), call(4)]
        sh_logs = [r.message for r in caplog.records if "Prime Agent installer failed:" in r.message]
        assert len(sh_logs) == 3
        assert all("SH_TAIL_MARKER" in msg and len(msg) < 2100 for msg in sh_logs)

    def test_whitespace_only_stderr_does_not_log_empty_warning(self, tmp_path: Path, caplog) -> None:
        def fake_run(cmd, **kwargs):
            raise CalledProcessError(28, cmd, output="", stderr="   \n\t  ")

        with caplog.at_level(logging.WARNING), _patch_setup_env(tmp_path, fake_run):
            with pytest.raises(CalledProcessError):
                ensure_prime_agent("0.7.0")

        assert not [r for r in caplog.records if "download failed:" in r.message]


class TestConfigYaml:
    def test_module_parses(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        compile(app_path.read_text(), str(app_path), "exec")

    def test_config_yaml_parses(self) -> None:
        config_path = Path(__file__).resolve().parent.parent / "configs" / "prime_agent.yaml"
        data = yaml.safe_load(config_path.read_text())
        inner = data["prime_agent"]["responses_api_agents"]["prime_agent"]
        assert inner["entrypoint"] == "app.py"
        assert inner["concurrency"] == 8
        assert inner["command"] == "prime-agent"
        assert inner["prime_agent_version"] == "0.7.0"
        assert inner["models_config"]["providers"]["policy"]["compat"]["supportsReasoningEffort"] is True

    def test_environment_bundles(self) -> None:
        root = Path(__file__).resolve().parents[3]
        expected = {
            "prime_agent_math": "prime_agent_math_agent",
            "prime_agent_reasoning_gym": "prime_agent_reasoning_gym_agent",
        }
        for environment, agent_name in expected.items():
            data = yaml.safe_load((root / "environments" / environment / "config.yaml").read_text())
            assert agent_name in data
            config = data[agent_name]["responses_api_agents"]["prime_agent"]
            assert config["model_server"]["name"] == "policy_model"

    def test_environment_rollouts(self) -> None:
        root = Path(__file__).resolve().parents[3]
        for environment in ["prime_agent_math", "prime_agent_reasoning_gym"]:
            path = root / "environments" / environment / "data" / "example_rollouts.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            assert len(rows) == 5
            assert all(row["reward"] == 1.0 for row in rows)
