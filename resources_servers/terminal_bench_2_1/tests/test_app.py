# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
from io import StringIO
from pathlib import Path
from shlex import quote
from shutil import copyfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from fastapi import Request

import resources_servers.terminal_bench_2_1.app as terminal_bench_app
from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.core import FailureHeader, NeMoGymResponse, NgFailureEvent, RequestFailureLog, SandboxFailureDetails
from resources_servers.terminal_bench_2_1.app import (
    _BULLSEYE_SECURITY_SNAPSHOT_SETUP,
    GOLDEN_PATCH_SOLVE_SH_PATCHES,
    TEST_SH_PATCHES,
    TerminalBench21OutcomePolicyConfig,
    TerminalBench21ResourcesServer,
    TerminalBench21ResourcesServerConfig,
    TerminalBench21SeedSessionRequest,
    TerminalBench21VerifyRequest,
)


def _verify_request(task_folder: Path) -> TerminalBench21VerifyRequest:
    return TerminalBench21VerifyRequest.model_validate(
        {
            "responses_create_params": {"input": []},
            "response": {
                "output": [],
                "id": "",
                "created_at": 0,
                "model": "",
                "object": "response",
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [],
            },
            "task_name": "terminal-bench/background-server",
            "docker_image": "unused-test-image",
            "task_folder": str(task_folder),
        }
    )


class TestApp:
    @pytest.fixture
    def server(self) -> TerminalBench21ResourcesServer:
        config = TerminalBench21ResourcesServerConfig(
            sandbox_provider="",
            sandbox_config=dict(),
            host="",
            port=0,
            entrypoint="",
            name="",
        )
        return TerminalBench21ResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))

    @pytest.mark.parametrize("replace_destination", [False, True], ids=["in-place", "replace-file"])
    @pytest.mark.parametrize(
        "reward_text,expected_reward,evaluation_completed",
        [("1\n", 1.0, True), ("0\n", 0.0, True), ("", 0.0, False), ("invalid", 0.0, False), (None, 0.0, False)],
        ids=["pass", "fail", "empty", "invalid", "missing"],
    )
    async def test_verify_reads_downloaded_reward(
        self,
        server: TerminalBench21ResourcesServer,
        tmp_path: Path,
        replace_destination: bool,
        reward_text: str | None,
        expected_reward: float,
        evaluation_completed: bool,
    ) -> None:
        def download_reward(remote_path: str, local_path: str) -> None:
            assert remote_path == "/logs/verifier/reward.txt"
            if reward_text is None:
                raise FileNotFoundError(remote_path)
            destination = Path(local_path)
            if replace_destination:
                # Docker cp replaces the file rather than writing to its existing inode.
                downloaded = tmp_path / "downloaded-reward.txt"
                downloaded.write_text(reward_text)
                downloaded.replace(destination)
            else:
                destination.write_text(reward_text)

        sandbox = MagicMock()

        async def execute(command, **kwargs):
            return SimpleNamespace(
                stdout="verifier output", stderr="", return_code=1 if command.startswith("test -f") else 0
            )

        sandbox.exec = AsyncMock(side_effect=execute)
        sandbox.download = AsyncMock(side_effect=download_reward)
        sandbox.stop = AsyncMock()
        server._upload_folder = AsyncMock()
        server._session_id_to_sandbox["test-session"] = sandbox
        request = MagicMock()
        request.session = {SESSION_ID_KEY: "test-session"}

        result = await server.verify(request, _verify_request(tmp_path))

        assert result.reward == expected_reward
        assert result.evaluation_completed is evaluation_completed
        assert result.test_output == "verifier output"
        sandbox.download.assert_awaited_once()
        sandbox.stop.assert_awaited_once()
        assert "test-session" not in server._session_id_to_sandbox

    @pytest.mark.parametrize("timeout", [1800, None])
    async def test_golden_patch_preserves_services_and_runs_verifier_separately(
        self, server: TerminalBench21ResourcesServer, tmp_path: Path, timeout: int | None
    ) -> None:
        server.config.is_verifying_golden_patch = True
        server.config.evaluation_timeout = timeout
        sandbox = MagicMock()
        sandbox.exec = AsyncMock(return_value=SimpleNamespace(stdout="/app\n", stderr=None, return_code=0))
        sandbox.download = AsyncMock(side_effect=lambda remote_path, local_path: Path(local_path).write_text("1"))
        sandbox.stop = AsyncMock()
        server._create_sandbox = AsyncMock(return_value=sandbox)
        server._upload_folder = AsyncMock()

        await server.verify(MagicMock(), _verify_request(tmp_path))

        assert sandbox.exec.await_args_list == [
            call("pwd"),
            call("bash /app/solve.sh", timeout_s=timeout, preserve_background_services=True),
            call("mkdir -p /logs/verifier", timeout_s=timeout),
            call("bash /tests/test.sh", timeout_s=timeout),
        ]

    async def test_create_sandbox_uses_start_with_setup(self, monkeypatch, tmp_path: Path) -> None:
        sandbox = AsyncMock()
        sandbox.start_with_setup = AsyncMock(return_value=sandbox)
        monkeypatch.setattr(terminal_bench_app, "AsyncSandbox", lambda _provider: sandbox)
        monkeypatch.setattr(terminal_bench_app, "get_global_config_dict", lambda: {})
        monkeypatch.setattr(terminal_bench_app, "resolve_provider_config", lambda *_: MagicMock())
        monkeypatch.setattr(terminal_bench_app, "resolve_provider_metadata", lambda *_: {})
        server = TerminalBench21ResourcesServer(
            config=TerminalBench21ResourcesServerConfig(
                sandbox_provider="test",
                sandbox_config={},
                evaluation_timeout=30,
                host="",
                port=0,
                entrypoint="",
                name="terminal_bench_2_1_resources_server",
            ),
            server_client=MagicMock(spec=ServerClient),
        )

        result = await server._create_sandbox(
            TerminalBench21SeedSessionRequest(
                task_name="terminal-bench/test-task",
                docker_image="terminal-bench/test-task:latest",
                task_folder=str(tmp_path),
            )
        )

        assert result is sandbox
        sandbox.start_with_setup.assert_awaited_once()
        spec, setup = sandbox.start_with_setup.call_args.args
        assert spec is not None
        sandbox.exec.return_value = MagicMock(return_code=0)
        await setup(sandbox)
        assert sandbox.exec.await_count == 2
        assert "/etc/apt/sources.list" in sandbox.exec.await_args_list[0].args[0]
        assert sandbox.exec.await_args_list[1].args[0] == "apt-get update"
        sandbox.exec.reset_mock()
        sandbox.exec.return_value = MagicMock(return_code=1)
        with pytest.raises(RuntimeError, match="Failed to prepare TerminalBench package sources"):
            await setup(sandbox)
        sandbox.exec.assert_awaited_once()

    async def test_create_sandbox_setup_failure_propagates(self, monkeypatch, tmp_path: Path) -> None:
        sandbox = AsyncMock()
        sandbox.start_with_setup = AsyncMock(side_effect=RuntimeError("setup command failed"))
        monkeypatch.setattr(terminal_bench_app, "AsyncSandbox", lambda _provider: sandbox)
        monkeypatch.setattr(terminal_bench_app, "get_global_config_dict", lambda: {})
        monkeypatch.setattr(terminal_bench_app, "resolve_provider_config", lambda *_: MagicMock())
        monkeypatch.setattr(terminal_bench_app, "resolve_provider_metadata", lambda *_: {})
        server = TerminalBench21ResourcesServer(
            config=TerminalBench21ResourcesServerConfig(
                sandbox_provider="test",
                sandbox_config={},
                evaluation_timeout=30,
                host="",
                port=0,
                entrypoint="",
                name="terminal_bench_2_1_resources_server",
            ),
            server_client=MagicMock(spec=ServerClient),
        )

        with pytest.raises(RuntimeError, match="setup command failed"):
            await server._create_sandbox(
                TerminalBench21SeedSessionRequest(
                    task_name="terminal-bench/test-task",
                    docker_image="terminal-bench/test-task:latest",
                    task_folder=str(tmp_path),
                )
            )

    @pytest.mark.parametrize("test_exit_code", [0, 1, 127])
    @pytest.mark.parametrize("logs_state", ["missing", "directory", "file"])
    async def test_verify_prepares_reward_directory(
        self, monkeypatch, tmp_path: Path, test_exit_code: int, logs_state: str
    ) -> None:
        verifier_dir = tmp_path / "logs" / "verifier"
        if logs_state == "directory":
            verifier_dir.mkdir(parents=True)
        elif logs_state == "file":
            verifier_dir.parent.mkdir()
            verifier_dir.write_text("not a directory")
        script = tmp_path / "test.sh"
        # Like the benchmark scripts, report the test command's outcome without
        # relying on a test runner to create the output directory as a side effect.
        script.write_text(
            f"bash -c 'exit {test_exit_code}'\n"
            f"if [ $? -eq 0 ]; then echo 1; else echo 0; fi > {quote(str(verifier_dir))}/reward.txt\n"
        )

        async def execute(command, **kwargs):
            command = command.replace("/logs/verifier", quote(str(verifier_dir)))
            command = command.replace("/tests/test.sh", quote(str(script)))
            result = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=10)
            return MagicMock(
                return_code=result.returncode, stdout=result.stdout, stderr=result.stderr, error_type=None
            )

        async def download(remote_path, local_path):
            assert remote_path == "/logs/verifier/reward.txt"
            copyfile(verifier_dir / "reward.txt", local_path)

        sandbox = AsyncMock()
        sandbox.exec.side_effect = execute
        sandbox.download.side_effect = download
        server = TerminalBench21ResourcesServer(
            config=TerminalBench21ResourcesServerConfig(
                sandbox_provider="test",
                sandbox_config={},
                evaluation_timeout=30,
                host="",
                port=0,
                entrypoint="",
                name="",
            ),
            server_client=MagicMock(spec=ServerClient),
        )
        server._session_id_to_sandbox["test-session"] = sandbox
        monkeypatch.setattr(TerminalBench21ResourcesServer, "_upload_folder", AsyncMock())
        body = TerminalBench21VerifyRequest(
            task_name="terminal-bench/test-task",
            docker_image="test-task:latest",
            task_folder=str(tmp_path),
            responses_create_params={"input": []},
            response=NeMoGymResponse(
                id="response",
                created_at=0,
                model="test",
                object="response",
                output=[],
                parallel_tool_calls=False,
                tool_choice="none",
                tools=[],
            ),
        )

        result = await server.verify(Request({"type": "http", "session": {SESSION_ID_KEY: "test-session"}}), body)

        assert result.evaluation_completed == (logs_state != "file")
        assert result.reward == (1.0 if test_exit_code == 0 and logs_state != "file" else 0.0)
        if logs_state == "file":
            sandbox.download.assert_not_awaited()
            assert not any("test.sh" in call.args[0] for call in sandbox.exec.await_args_list)
        assert result.test_output == ""
        sandbox.stop.assert_awaited_once()
        assert "test-session" not in server._session_id_to_sandbox


@pytest.mark.parametrize("distro", ["debian:bullseye", "debian:bookworm", "ubuntu:noble"])
def test_security_snapshot_preserves_other_repositories(tmp_path: Path, distro: str) -> None:
    distro_id, codename = distro.split(":")
    os_release = tmp_path / "os-release"
    os_release.write_text(f"ID={distro_id}\nVERSION_CODENAME={codename}\n")
    sources = tmp_path / "sources.list"
    live = "deb http://deb.debian.org/debian-security bullseye-security main"
    unrelated = "# " + live + "\ndeb http://deb.debian.org/debian bullseye main\n"
    sources.write_text(unrelated + live + "\n")
    command = ["bash", "-c", _BULLSEYE_SECURITY_SNAPSHOT_SETUP, "--", str(os_release), str(sources)]
    subprocess.run(command, check=True)
    expected = live
    if distro == "debian:bullseye":
        expected = (
            "deb [check-valid-until=no] "
            "https://snapshot.debian.org/archive/debian-security/20260831T235959Z/ bullseye-security main"
        )
    assert sources.read_text() == unrelated + expected + "\n"
    subprocess.run(command, check=True)
    assert sources.read_text() == unrelated + expected + "\n"


PINNED_TASKS = terminal_bench_app.PARENT_DIR / "benchmarks/terminal_bench_2_1/data/inkling-small-tasks/tasks"
TASK = "terminal-bench/example"
PATCHES = {TASK: [("apt-get update", "apt-get update && echo patched")]}


def _server() -> TerminalBench21ResourcesServer:
    return TerminalBench21ResourcesServer(
        config=TerminalBench21ResourcesServerConfig(
            sandbox_provider="test",
            sandbox_config={},
            host="",
            port=0,
            entrypoint="",
            name="terminal_bench_2_1_resources_server",
        ),
        server_client=MagicMock(spec=ServerClient),
    )


def _recording_sandbox(uploads: dict[str, str]) -> AsyncMock:
    sandbox = AsyncMock()
    sandbox.exec.return_value = MagicMock(return_code=0, error_type=None)

    async def upload(*, local_path: str, remote_path: str) -> None:
        uploads[remote_path] = Path(local_path).read_text()

    sandbox.upload.side_effect = upload
    return sandbox


class TestPatchedUpload:
    async def test_matching_patch_changes_only_the_uploaded_script(self, tmp_path: Path) -> None:
        (tmp_path / "test.sh").write_text("apt-get update\npytest\n")
        (tmp_path / "test_outputs.py").write_text("apt-get update  # not a script\n")
        uploads: dict[str, str] = {}

        await _server()._upload_folder(_recording_sandbox(uploads), tmp_path, "/tests", PATCHES, TASK)

        assert uploads["/tests/test.sh"] == "apt-get update && echo patched\npytest\n"
        assert uploads["/tests/test_outputs.py"] == "apt-get update  # not a script\n"

    async def test_patch_may_match_any_one_script_in_the_folder(self, tmp_path: Path) -> None:
        (tmp_path / "helper.sh").write_text("echo helper\n")
        (tmp_path / "test.sh").write_text("apt-get update\n")
        uploads: dict[str, str] = {}

        await _server()._upload_folder(_recording_sandbox(uploads), tmp_path, "/tests", PATCHES, TASK)

        assert uploads["/tests/helper.sh"] == "echo helper\n"
        assert uploads["/tests/test.sh"] == "apt-get update && echo patched\n"

    @pytest.mark.parametrize("scripts", [{"test.sh": "echo no installs here\n"}, {"notes.txt": "apt-get update\n"}])
    async def test_patch_matching_no_script_warns_naming_task_and_pattern_and_uploads_unchanged(
        self, tmp_path: Path, scripts: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name, content in scripts.items():
            (tmp_path / name).write_text(content)
        uploads: dict[str, str] = {}
        warnings = StringIO()
        monkeypatch.setattr(terminal_bench_app, "stderr", warnings)

        await _server()._upload_folder(_recording_sandbox(uploads), tmp_path, "/tests", PATCHES, TASK)

        assert uploads == {f"/tests/{name}": content for name, content in scripts.items()}
        warning = warnings.getvalue()
        assert "WARNING: terminal-bench/example: patches matched no .sh file" in warning
        assert "apt-get update" in warning

    async def test_task_without_patches_uploads_unchanged(self, tmp_path: Path) -> None:
        (tmp_path / "test.sh").write_text("apt-get update\n")
        uploads: dict[str, str] = {}

        await _server()._upload_folder(
            _recording_sandbox(uploads), tmp_path, "/tests", PATCHES, "terminal-bench/other"
        )

        assert uploads == {"/tests/test.sh": "apt-get update\n"}


def _configured_patches() -> list[tuple[str, str, str]]:
    return [
        (subfolder, task, old)
        for subfolder, table in (("tests", TEST_SH_PATCHES), ("solution", GOLDEN_PATCH_SOLVE_SH_PATCHES))
        for task, patches in table.items()
        for old, _ in patches
    ]


@pytest.mark.skipif(not PINNED_TASKS.exists(), reason="run benchmarks.terminal_bench_2_1.prepare_inkling_small first")
@pytest.mark.parametrize(
    ("subfolder", "task", "old"), _configured_patches(), ids=lambda value: str(value).replace("\n", " ")[:40]
)
def test_configured_patches_match_the_pinned_task_scripts(subfolder: str, task: str, old: str) -> None:
    scripts = (PINNED_TASKS / task.split("/", 1)[1] / subfolder).rglob("*.sh")
    assert any(old in script.read_text() for script in scripts)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing_step,score_switch,graded",
    [
        ("echo '========== 2 failed, 1 passed in 0.10s =========='; exit 1", True, True),
        ("echo '========== 2 failed, 1 passed in 0.10s =========='; exit 1", False, False),
        ("echo 'curl: (6) Could not resolve host: astral.sh' >&2; exit 6", True, False),
        # A failing summary with a zero exit: the script below then exits before writing reward.txt.
        ("echo '========== 2 failed, 1 passed in 0.10s =========='; exit 0", True, False),
    ],
    ids=["pytest-failed", "switch-off", "no-pytest-summary", "zero-exit"],
)
async def test_set_e_exit_after_failing_pytest_is_graded_zero(
    monkeypatch, tmp_path: Path, failing_step: str, score_switch: bool, graded: bool
) -> None:
    """Task scripts run pytest under set -e, so failing tests end them before `echo 0 > reward.txt`."""
    verifier_dir = tmp_path / "logs" / "verifier"
    script = tmp_path / "test.sh"
    script.write_text(
        "set -euo pipefail\n"
        f"bash -c {quote(failing_step)}\n"
        "_EXIT_CODE=$?\n"
        '[ "$_EXIT_CODE" -ne 0 ] || exit 0\n'
        f"echo $(( _EXIT_CODE == 0 )) > {quote(str(verifier_dir))}/reward.txt\n"
    )

    async def execute(command, **kwargs):
        command = command.replace("/logs/verifier", quote(str(verifier_dir)))
        command = command.replace("/tests/test.sh", quote(str(script)))
        result = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=10)
        return MagicMock(return_code=result.returncode, stdout=result.stdout, stderr=result.stderr, error_type=None)

    async def download(remote_path, local_path):
        copyfile(verifier_dir / "reward.txt", local_path)

    sandbox = AsyncMock()
    sandbox.exec.side_effect = execute
    sandbox.download.side_effect = download
    server = TerminalBench21ResourcesServer(
        config=TerminalBench21ResourcesServerConfig(
            sandbox_provider="test",
            sandbox_config={},
            evaluation_timeout=30,
            score_pytest_failures_without_reward=score_switch,
            host="",
            port=0,
            entrypoint="",
            name="",
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    server._session_id_to_sandbox["test-session"] = sandbox
    monkeypatch.setattr(TerminalBench21ResourcesServer, "_upload_folder", AsyncMock())

    result = await server.verify(
        Request({"type": "http", "session": {SESSION_ID_KEY: "test-session"}}), _verify_request(tmp_path)
    )

    assert not (verifier_dir / "reward.txt").exists()
    assert result.reward == 0.0
    assert result.evaluation_completed is graded
    assert result.reward_from_pytest_summary is graded
    # Either way it is the task's own verdict, not an infrastructure failure: nothing is masked.
    assert result.mask_sample is False and result.failure_kind is None


@pytest.mark.parametrize(
    "output,expected",
    [
        ("==== 17 failed, 3 passed in 12.34s ====", True),
        ("== 1 error in 0.50s (0:00:00) ==", True),
        ("FAILED t.py::x\n===== 2 failed, 1 passed, 1 warning in 401.22s (0:06:41) =====\n", True),
        ("=== 5 passed in 1.00s ===", False),
        ("=== no tests ran in 0.01s ===", False),
        ("=== 1 failed in 0.1s ===\n=== 4 passed in 1.0s ===", False),
        ("curl: (6) Could not resolve host: astral.sh", False),
        # pytest -q prints the summary without borders.
        ("F\n1 failed, 2 passed in 0.10s", True),
        ("E\n1 error in 0.06s", True),
        ("3 passed in 0.10s", False),
        ("Prepared 2 packages in 1.20s\n", False),
        # --color=yes and CRLF line endings.
        (
            "\x1b[31m===== \x1b[31m\x1b[1m2 failed\x1b[0m, \x1b[32m1 passed\x1b[0m\x1b[31m in 0.10s\x1b[0m\x1b[31m =====\x1b[0m",
            True,
        ),
        ("===== 1 failed in 0.10s =====\r\n", True),
    ],
)
def test_pytest_reported_failure(output: str, expected: bool) -> None:
    assert terminal_bench_app.pytest_reported_failure(output) is expected


def _infra_server(tmp_path: Path, exec_side_effect, download_side_effect=None):
    server = TerminalBench21ResourcesServer(
        config=TerminalBench21ResourcesServerConfig(
            sandbox_provider="test", sandbox_config={}, evaluation_timeout=30, host="", port=0, entrypoint="", name=""
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    sandbox = MagicMock()
    sandbox.exec = AsyncMock(side_effect=exec_side_effect)
    sandbox.download = AsyncMock(side_effect=download_side_effect)
    sandbox.stop = AsyncMock()
    server._upload_folder = AsyncMock()
    server._session_id_to_sandbox["s"] = sandbox
    request = MagicMock()
    request.session = {SESSION_ID_KEY: "s"}
    return server, request


def _ok(stdout="", return_code=0, error_type=None):
    return SimpleNamespace(stdout=stdout, stderr="", return_code=return_code, error_type=error_type)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing", ["upload", "mkdir_raises", "mkdir_sandbox_error", "test_raises", "test_sandbox_error"]
)
async def test_verifier_infrastructure_failure_is_masked(tmp_path: Path, failing: str) -> None:
    async def execute(command, **kwargs):
        if failing == "mkdir_raises" and command.startswith("mkdir"):
            raise ConnectionError("sandbox gone")
        if failing == "mkdir_sandbox_error" and command.startswith("mkdir"):
            return _ok(return_code=125, error_type="sandbox")
        if failing == "test_raises" and "test.sh" in command:
            raise ConnectionError("sandbox gone")
        if failing == "test_sandbox_error" and "test.sh" in command:
            return _ok(return_code=125, error_type="sandbox")
        return _ok()

    server, request = _infra_server(tmp_path, execute)
    if failing == "upload":
        server._upload_folder.side_effect = ConnectionError("upload failed")

    result = await server.verify(request, _verify_request(tmp_path))

    assert result.mask_sample is True
    assert result.failure_kind == "verifier_error"
    assert result.failure_reason
    assert result.reward == 0.0 and result.evaluation_completed is False


@pytest.mark.asyncio
async def test_timed_out_test_run_with_a_failing_pytest_summary_stays_ungraded(tmp_path: Path) -> None:
    async def execute(command, **kwargs):
        if "test.sh" in command:
            return _ok(stdout="===== 1 failed in 0.10s =====", return_code=124, error_type="timeout")
        return _ok(return_code=1) if command.startswith("test -f") else _ok()

    server, request = _infra_server(tmp_path, execute, FileNotFoundError("reward.txt"))
    result = await server.verify(request, _verify_request(tmp_path))
    assert result.mask_sample is False and result.failure_kind is None
    assert result.evaluation_completed is False and result.reward_from_pytest_summary is False


@pytest.mark.asyncio
async def test_failed_download_of_a_present_reward_stays_masked_despite_a_pytest_failure(tmp_path: Path) -> None:
    async def execute(command, **kwargs):
        if "test.sh" in command:
            return _ok(stdout="===== 1 failed in 0.10s =====", return_code=1)
        return _ok()  # the probe finds reward.txt present

    server, request = _infra_server(tmp_path, execute, ConnectionError("lost"))
    result = await server.verify(request, _verify_request(tmp_path))
    assert result.mask_sample is True and result.failure_kind == "verifier_error"
    assert result.evaluation_completed is False and result.reward_from_pytest_summary is False


@pytest.mark.asyncio
async def test_reward_download_connection_failure_is_masked(tmp_path: Path) -> None:
    async def execute(command, **kwargs):
        return _ok()  # the probe finds reward.txt present

    server, request = _infra_server(tmp_path, execute, ConnectionError("lost"))
    result = await server.verify(request, _verify_request(tmp_path))
    assert result.mask_sample is True and result.failure_kind == "verifier_error"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "download_error", [FileNotFoundError("reward.txt"), RuntimeError("provider says no such file")]
)
async def test_absent_reward_file_is_still_scored_zero(tmp_path: Path, download_error: Exception) -> None:
    async def execute(command, **kwargs):
        return _ok(return_code=1) if command.startswith("test -f") else _ok()

    server, request = _infra_server(tmp_path, execute, download_error)
    result = await server.verify(request, _verify_request(tmp_path))
    assert result.mask_sample is False and result.failure_kind is None
    assert result.reward == 0.0 and result.evaluation_completed is False


@pytest.mark.asyncio
async def test_test_script_timeout_result_is_still_scored_zero(tmp_path: Path) -> None:
    async def execute(command, **kwargs):
        if "test.sh" in command:
            return _ok(return_code=125, error_type="timeout")
        return _ok(return_code=1) if command.startswith("test -f") else _ok()

    server, request = _infra_server(tmp_path, execute, FileNotFoundError("reward.txt"))
    result = await server.verify(request, _verify_request(tmp_path))
    assert result.mask_sample is False and result.failure_kind is None
    assert result.reward == 0.0 and result.evaluation_completed is False


@pytest.mark.asyncio
async def test_raised_timeout_from_the_test_run_is_not_a_deadline(tmp_path: Path) -> None:
    async def execute(command, **kwargs):
        if "test.sh" in command:
            raise TimeoutError("Timed out during OpenSandbox command status after 10s")
        return _ok()

    server, request = _infra_server(tmp_path, execute)
    result = await server.verify(request, _verify_request(tmp_path))
    assert result.mask_sample is True and result.failure_kind == "verifier_error"
    assert result.reward == 0.0 and result.evaluation_completed is False


@pytest.mark.asyncio
@pytest.mark.parametrize("download_error", [FileNotFoundError("reward.txt"), ConnectionError("lost")])
@pytest.mark.parametrize("probe", ["raises", 0, 2, 137, -9])
async def test_inconclusive_reward_probe_masks_the_failed_download(
    tmp_path: Path, download_error: Exception, probe: str | int
) -> None:
    async def execute(command, **kwargs):
        if command.startswith("test -f"):
            if probe == "raises":
                raise ConnectionError("probe lost")
            return _ok(return_code=probe)
        return _ok()

    server, request = _infra_server(tmp_path, execute, download_error)
    result = await server.verify(request, _verify_request(tmp_path))
    assert result.mask_sample is True and result.failure_kind == "verifier_error"
    assert result.reward == 0.0 and result.evaluation_completed is False


@pytest.mark.asyncio
@pytest.mark.parametrize("mkdir_result", ["task_failure", "sandbox_error", "raises"])
async def test_upload_directory_failure_is_scored_only_when_the_task_caused_it(
    tmp_path: Path, mkdir_result: str
) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test.sh").write_text("exit 0\n")

    async def execute(command, **kwargs):
        if command.startswith("mkdir -p /tests"):
            if mkdir_result == "raises":
                raise ConnectionError("sandbox gone")
            return _ok(return_code=1) if mkdir_result == "task_failure" else _ok(return_code=125, error_type="sandbox")
        return _ok()

    server, request = _infra_server(tmp_path, execute, FileNotFoundError("reward.txt"))
    del server._upload_folder  # use the real helper
    server._session_id_to_sandbox["s"].upload = AsyncMock()
    result = await server.verify(request, _verify_request(tmp_path))
    masked = mkdir_result != "task_failure"
    assert result.mask_sample is masked
    assert result.failure_kind == ("verifier_error" if masked else None)
    assert result.reward == 0.0 and result.evaluation_completed is False


def _provider_event() -> NgFailureEvent:
    return NgFailureEvent(
        boundary="sandbox",
        failure_kind="provider_unavailable",
        failure_reason="Sandbox command did not run to completion",
        http_status=503,
        details=SandboxFailureDetails(provider="p", sandbox_id="s-1", provider_status_reason="sandbox"),
        operation="sandbox.exec",
        stage="verification",
    )


async def _verify_with_failure_log(server, request, tmp_path: Path):
    with RequestFailureLog.capture() as log:
        result = await server.verify(request, _verify_request(tmp_path))
    return result, log.reply_report(None)


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["upload", "mkdir", "test_run", "download"])
async def test_provider_event_at_verify_is_retained_as_the_cause_of_the_verifier_event(
    tmp_path: Path, failing: str
) -> None:
    provider_event = _provider_event()

    async def execute(command, **kwargs):
        if failing == "mkdir" and command.startswith("mkdir"):
            raise provider_event
        if failing == "test_run" and "test.sh" in command:
            raise provider_event
        return _ok()

    server, request = _infra_server(tmp_path, execute, provider_event if failing == "download" else None)
    if failing == "upload":
        server._upload_folder.side_effect = provider_event

    sandbox = server._session_id_to_sandbox["s"]
    result, report = await _verify_with_failure_log(server, request, tmp_path)

    assert result.mask_sample is True and result.failure_kind == "provider_unavailable"
    assert "Sandbox command did not run to completion" in result.failure_reason
    assert result.reward == 0.0 and result.evaluation_completed is False
    # The report survives the reply header with the provider event's own identity and the cause link.
    sent = FailureHeader.decode(FailureHeader.encode(report))
    [verifier] = [event for event in sent.events.values() if event.event_id != provider_event.event_id]
    assert (verifier.boundary, verifier.operation, verifier.stage) == ("resources_server", "verify", "verification")
    assert (verifier.failure_kind, verifier.http_status) == ("provider_unavailable", 503)
    assert verifier.cause_id == provider_event.event_id
    provider = sent.events[provider_event.event_id]
    assert (provider.failure_kind, provider.http_status) == ("provider_unavailable", 503)
    assert provider.details == provider_event.details
    assert provider.boundary == "sandbox"
    # A typed failure on the verifier's own operations needs no probe; a typed download failure does, because
    # it does not say whether reward.txt is absent.
    probes = [c for c in sandbox.exec.await_args_list if c.args[0].startswith("test -f")]
    assert bool(probes) == (failing == "download")


@pytest.mark.asyncio
async def test_verifier_side_exception_is_a_verifier_error_with_its_cause_and_a_concise_reason(tmp_path: Path) -> None:
    server, request = _infra_server(tmp_path, lambda command, **kwargs: _ok())
    server._upload_folder.side_effect = ValueError("tests/ is unreadable: token=abc123")

    result, report = await _verify_with_failure_log(server, request, tmp_path)

    assert result.mask_sample is True and result.failure_kind == "verifier_error"
    assert "abc123" not in result.failure_reason
    [verifier] = report.events.values()
    assert verifier.failure_kind == "verifier_error" and verifier.exception_type == "ValueError"
    assert verifier.foreign_error.exception_type == "ValueError"
    assert "abc123" not in verifier.failure_reason


@pytest.mark.asyncio
async def test_structured_sandbox_error_reason_carries_the_error_type_only(tmp_path: Path) -> None:
    async def execute(command, **kwargs):
        if "test.sh" in command:
            return SimpleNamespace(stdout="secret", stderr="secret", return_code=125, error_type="sandbox")
        return _ok()

    server, request = _infra_server(tmp_path, execute)
    result, report = await _verify_with_failure_log(server, request, tmp_path)
    assert result.mask_sample is True and "sandbox" in result.failure_reason and "secret" not in result.failure_reason
    [verifier] = report.events.values()
    assert verifier.cause_id is None and verifier.exception_type == "_VerifierInfraError"


def _typed_not_found() -> NgFailureEvent:
    return NgFailureEvent(
        boundary="sandbox",
        failure_kind="provider_unavailable",
        failure_reason="Sandbox provider request failed",
        http_status=404,
        details=SandboxFailureDetails(provider="p", sandbox_id="s-1"),
        operation="sandbox.download",
        stage="verification",
    )


@pytest.mark.asyncio
async def test_typed_404_download_of_an_absent_reward_is_still_scored_zero(tmp_path: Path) -> None:
    async def execute(command, **kwargs):
        return _ok(return_code=1) if command.startswith("test -f") else _ok()

    server, request = _infra_server(tmp_path, execute, _typed_not_found())
    result = await server.verify(request, _verify_request(tmp_path))
    assert result.mask_sample is False and result.failure_kind is None
    assert result.reward == 0.0 and result.evaluation_completed is False


@pytest.mark.asyncio
@pytest.mark.parametrize("probe", ["raises", 0])
async def test_typed_404_download_with_an_inconclusive_probe_is_masked(tmp_path: Path, probe: str | int) -> None:
    async def execute(command, **kwargs):
        if command.startswith("test -f"):
            if probe == "raises":
                raise ConnectionError("probe lost")
            return _ok(return_code=probe)
        return _ok()

    server, request = _infra_server(tmp_path, execute, _typed_not_found())
    result = await server.verify(request, _verify_request(tmp_path))
    assert result.mask_sample is True and result.failure_kind == "provider_unavailable"
    assert result.reward == 0.0 and result.evaluation_completed is False


@pytest.mark.asyncio
async def test_configured_outcome_policy_selects_the_outcome_and_keeps_the_provider_event(tmp_path: Path) -> None:
    provider_event = _provider_event()

    async def execute(command, **kwargs):
        if "test.sh" in command:
            raise provider_event
        return _ok()

    outcomes = {}
    for name, policy in {
        "default": {},
        "zero": {"by_failure_kind": {"provider_unavailable": "count_as_zero"}},
    }.items():
        server, request = _infra_server(tmp_path, execute)
        server.config = server.config.model_copy(
            update={"outcome_policy": TerminalBench21OutcomePolicyConfig.model_validate(policy)}
        )
        result, report = await _verify_with_failure_log(server, request, tmp_path)
        outcomes[name] = result
        assert result.failure_kind == "provider_unavailable" and result.reward == 0.0
        assert provider_event.event_id in report.events

    assert outcomes["default"].mask_sample is True
    assert outcomes["zero"].mask_sample is False


@pytest.mark.asyncio
@pytest.mark.parametrize("policy_action", ["retry", "count_as_zero"])
async def test_applied_outcome_decision_is_part_of_the_result_and_survives_a_saved_row(
    tmp_path: Path, policy_action: str
) -> None:
    """A configured verifier zero is a saved decision, so recovery counts it without a successful verification."""
    from nemo_gym.core.outcome_policy import is_policy_counted_zero
    from tests.helpers.recovery_health import _gate
    from tests.unit_tests.eval.recovery.test_shared_fault_classes import _policy_zero

    async def execute(command, **kwargs):
        if "test.sh" in command:
            raise ConnectionError("sandbox connection dropped")
        return _ok()

    server, request = _infra_server(tmp_path, execute)
    server.config = server.config.model_copy(
        update={"outcome_policy": TerminalBench21OutcomePolicyConfig(default_action=policy_action)}
    )
    result = await server.verify(request, _verify_request(tmp_path))

    counted = policy_action == "count_as_zero"
    assert result.failure_kind == "verifier_error" and result.evaluation_completed is False and result.reward == 0.0
    assert result.mask_sample is (not counted)
    assert (result.failure_outcome_action, result.failure_outcome_attribution) == (policy_action, "evaluation")

    # The saved row, as the Environment Server returns it, carries the decision to recovery.
    collected = _policy_zero(kind=result.failure_kind)
    row = collected.results[0]
    row.pop("failure_outcome_action", None)  # only what the verifier returned may decide the row
    row.update(
        result.model_dump(
            include={
                "reward",
                "mask_sample",
                "evaluation_completed",
                "failure_kind",
                "failure_reason",
                "failure_outcome_action",
                "failure_outcome_attribution",
            },
            exclude_none=True,
        )
    )
    assert is_policy_counted_zero(row) is counted
    decision, _, _ = _gate(collected)
    assert decision.counts == ({"scored": 1} if counted else {"masked": 1})


@pytest.mark.asyncio
async def test_scored_task_failure_carries_no_failure_outcome_decision(tmp_path: Path) -> None:
    async def execute(command, **kwargs):
        return _ok(return_code=1) if command.startswith("test -f") else _ok()

    server, request = _infra_server(tmp_path, execute, FileNotFoundError("reward.txt"))
    result = await server.verify(request, _verify_request(tmp_path))
    assert result.mask_sample is False and result.reward == 0.0
    assert result.failure_outcome_action is None and result.failure_outcome_attribution is None


@pytest.mark.parametrize("action", ["fail", "verify"])
def test_verifier_outcome_policy_rejects_actions_it_cannot_execute(action: str) -> None:
    with pytest.raises(ValueError, match="only retry and count_as_zero"):
        TerminalBench21OutcomePolicyConfig(default_action=action)


async def test_create_sandbox_applies_the_tasks_egress_allow_list(monkeypatch, tmp_path: Path) -> None:
    allow_list = tmp_path / "allow.yaml"
    allow_list.write_text("version: 1\nall_tasks: [.github.com]\ntasks:\n  test-task: [.pypi.org]\n")
    sandbox = AsyncMock()
    sandbox.start_with_setup = AsyncMock(return_value=sandbox)
    monkeypatch.setattr(terminal_bench_app, "AsyncSandbox", lambda _provider: sandbox)
    monkeypatch.setattr(terminal_bench_app, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(terminal_bench_app, "resolve_provider_config", lambda *_: MagicMock())
    monkeypatch.setattr(terminal_bench_app, "resolve_provider_metadata", lambda *_: {})
    server = TerminalBench21ResourcesServer(
        config=TerminalBench21ResourcesServerConfig(
            sandbox_provider="test",
            sandbox_config={},
            egress_allow_list=str(allow_list),
            egress_extra_hosts=["model.internal"],
            host="",
            port=0,
            entrypoint="",
            name="terminal_bench_2_1_resources_server",
        ),
        server_client=MagicMock(spec=ServerClient),
    )

    async def spec_for(task_name: str):
        sandbox.start_with_setup.reset_mock()
        await server._create_sandbox(
            TerminalBench21SeedSessionRequest(
                task_name=task_name, docker_image="image:latest", task_folder=str(tmp_path)
            )
        )
        return sandbox.start_with_setup.call_args.args[0]

    policy = (await spec_for("terminal-bench/test-task")).provider_options["network_policy"]
    assert policy["defaultAction"] == "deny"
    assert {rule["target"] for rule in policy["egress"]} == {
        "github.com",
        "*.github.com",
        "pypi.org",
        "*.pypi.org",
        "model.internal",
    }
    unlisted = (await spec_for("terminal-bench/other")).provider_options["network_policy"]
    assert {rule["target"] for rule in unlisted["egress"]} == {"github.com", "*.github.com", "model.internal"}


async def test_create_sandbox_allows_the_sandbox_model_servers_host(monkeypatch, tmp_path: Path) -> None:
    sandbox = AsyncMock()
    sandbox.start_with_setup = AsyncMock(return_value=sandbox)
    monkeypatch.setattr(terminal_bench_app, "AsyncSandbox", lambda _provider: sandbox)
    monkeypatch.setattr(terminal_bench_app, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(terminal_bench_app, "resolve_provider_config", lambda *_: MagicMock())
    monkeypatch.setattr(terminal_bench_app, "resolve_provider_metadata", lambda *_: {})
    urls = {"policy_model": "http://10.0.0.7:8000"}
    monkeypatch.setattr(terminal_bench_app, "get_server_url", urls.__getitem__)

    async def policy_for(**config):
        server = TerminalBench21ResourcesServer(
            config=TerminalBench21ResourcesServerConfig(
                sandbox_provider="test",
                sandbox_model_server={"type": "responses_api_models", "name": "policy_model"},
                host="",
                port=0,
                entrypoint="",
                name="terminal_bench_2_1_resources_server",
                **config,
            ),
            server_client=MagicMock(spec=ServerClient),
        )
        await server._create_sandbox(
            TerminalBench21SeedSessionRequest(
                task_name="terminal-bench/test-task", docker_image="image:latest", task_folder=str(tmp_path)
            )
        )
        return sandbox.start_with_setup.call_args.args[0].provider_options["network_policy"]

    # Without an allow-list the sandbox reaches the model server and nothing else.
    policy = await policy_for(sandbox_config={})
    assert policy == {"defaultAction": "deny", "egress": [{"action": "allow", "target": "10.0.0.7"}]}

    allow_list = tmp_path / "allow.yaml"
    allow_list.write_text("version: 1\nall_tasks: [files.example.org]\n")
    policy = await policy_for(sandbox_config={}, egress_allow_list=str(allow_list))
    assert [rule["target"] for rule in policy["egress"]] == ["10.0.0.7", "files.example.org"]

    explicit = {"defaultAction": "allow"}
    policy = await policy_for(sandbox_config={"provider_options": {"network_policy": explicit}})
    assert policy == explicit

    urls["policy_model"] = "http://127.0.0.1:8000"
    with pytest.raises(ValueError, match="sandbox-reachable host"):
        await policy_for(sandbox_config={})
