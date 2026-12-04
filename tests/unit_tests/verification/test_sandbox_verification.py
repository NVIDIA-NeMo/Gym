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
import sys
from pathlib import Path

import pytest

from nemo_gym.core.failure_kinds import PROVIDER_UNAVAILABLE, VERIFIER_ERROR
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.providers.base import SandboxCreateError, SandboxExecResult, SandboxHandle, SandboxSpec
from nemo_gym.verification.sandbox_verification import (
    SandboxVerificationConfig,
    SandboxVerificationError,
    run_verification_in_sandbox,
    run_verification_sandbox,
)
from tests.unit_tests.sandbox.test_sandbox import FakeSandboxProvider


pytestmark = pytest.mark.sandbox

_RUNNER = "import json, sys\njson.dump({'ok': json.load(open(sys.argv[1]))['x'] * 2}, open(sys.argv[2], 'w'))\n"


class _VerificationProvider(FakeSandboxProvider):
    """Keeps uploaded text, replays a canned runner outcome and serves a canned result file."""

    def __init__(
        self,
        *,
        create_error: Exception | None = None,
        runner_result: SandboxExecResult | None = None,
        result_json: str = '{"ok": 42}',
        mkdir_result: SandboxExecResult | None = None,
        upload_error: Exception | None = None,
    ) -> None:
        super().__init__()
        self._create_error = create_error
        self._mkdir_result = mkdir_result or SandboxExecResult(stdout="", stderr="", return_code=0)
        self._upload_error = upload_error
        self._runner_result = runner_result or SandboxExecResult(stdout="", stderr="", return_code=0)
        self._result_json = result_json
        self.uploaded: dict[str, str] = {}

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        if self._create_error is not None:
            raise self._create_error
        return await super().create(spec)

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        if self._upload_error is not None:
            raise self._upload_error
        await super().upload_file(handle, source_path, target_path)
        self.uploaded[target_path] = Path(source_path).read_text()

    async def exec(self, handle: SandboxHandle, command: str, **kwargs: object) -> SandboxExecResult:
        await super().exec(handle, command, **kwargs)
        if command.startswith("tail "):
            return SandboxExecResult(stdout="Traceback: boom\n", stderr="", return_code=0)
        if command.startswith("mkdir "):
            return self._mkdir_result
        return self._runner_result

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        self.download_calls.append((handle, source_path, target_path))
        target_path.write_text(self._result_json)


class _SdkMissingAtRunnerProvider(_VerificationProvider):
    """The runner's exec raises the ImportError a provider raises when its SDK is not installed."""

    def __init__(self, error: ImportError) -> None:
        super().__init__()
        self._error = error

    async def exec(self, handle: SandboxHandle, command: str, **kwargs: object) -> SandboxExecResult:
        if "sandbox_runner.py" in command:
            raise self._error
        return await super().exec(handle, command, **kwargs)


class _HangingRunnerProvider(_VerificationProvider):
    """A runner that never returns, like one stuck behind a slow query."""

    def __init__(self) -> None:
        super().__init__()
        self.runner_started = asyncio.Event()

    async def exec(self, handle: SandboxHandle, command: str, **kwargs: object) -> SandboxExecResult:
        if "sandbox_runner.py" in command:
            self.runner_started.set()
            await asyncio.Event().wait()
        return await super().exec(handle, command, **kwargs)


def _parse(raw: str) -> int:
    return json.loads(raw)["ok"]


async def _run(provider, *, config=None, files=None, metadata=None, work_dir="/tmp/verify", setup=None):
    return await run_verification_sandbox(
        provider=provider,
        config=config or SandboxVerificationConfig(image="verifier:test", resources={"cpu": 4}),
        files=files or {"sandbox_runner.py": _RUNNER, "lib/helper.py": "X = 1\n"},
        request={"x": 21},
        exec_timeout_s=120,
        parse_result=_parse,
        metadata=metadata or {"benchmark": "toy"},
        work_dir=work_dir,
        setup=setup,
    )


def _call_dir(provider: _VerificationProvider) -> str:
    (call_dir,) = {path.rsplit("/", 1)[0] for path in provider.uploaded if path.endswith("/request.json")}
    assert call_dir.startswith("/tmp/verify/") and "/" not in call_dir.removeprefix("/tmp/verify/")
    return call_dir


async def test_builds_spec_runs_runner_and_parses_result() -> None:
    provider = _VerificationProvider()
    config = SandboxVerificationConfig(
        image="verifier:test", resources={"cpu": 4}, env={"EXTRA": "1"}, metadata={"benchmark": "override"}
    )

    assert await _run(provider, config=config, metadata={"benchmark": "toy", "run": "r1"}) == 42

    (spec,) = provider.created_specs
    assert spec.image == "verifier:test"
    assert spec.env["OMP_NUM_THREADS"] == "4" and spec.env["EXTRA"] == "1"
    assert spec.metadata == {"benchmark": "override", "run": "r1"}
    assert spec.ttl_s > spec.ready_timeout_s + 120
    call_dir = _call_dir(provider)
    assert provider.uploaded[f"{call_dir}/lib/helper.py"] == "X = 1\n"
    assert json.loads(provider.uploaded[f"{call_dir}/request.json"]) == {"x": 21}
    (runner_call,) = provider.exec_calls
    assert runner_call["command"] == (
        f"cd {call_dir} && python3 sandbox_runner.py request.json result.json > runner.log 2>&1"
    )
    assert runner_call["timeout_s"] == 120
    assert provider.download_calls[0][1] == f"{call_dir}/result.json"
    assert len(provider.closed) == 1


async def test_each_call_gets_its_own_work_dir() -> None:
    # Providers that share /tmp between sandboxes (local, Apptainer) would otherwise mix up concurrent calls.
    first, second = _VerificationProvider(), _VerificationProvider()
    await _run(first, work_dir="/tmp/verify/")
    await _run(second)
    assert _call_dir(first) != _call_dir(second)


async def test_setup_runs_with_the_call_dir_after_the_files_and_before_the_runner() -> None:
    provider = _VerificationProvider()
    seen = []

    async def setup(sandbox, call_dir: str) -> None:
        seen.append((call_dir, sorted(provider.uploaded), list(provider.exec_calls)))
        await sandbox.upload(Path(__file__), f"{call_dir}/payload.bin")

    assert await _run(provider, setup=setup) == 42

    call_dir = _call_dir(provider)
    [(setup_dir, uploaded_before, execs_before)] = seen
    assert setup_dir == call_dir
    assert f"{call_dir}/request.json" in uploaded_before and execs_before == []
    assert f"{call_dir}/payload.bin" in provider.uploaded
    assert len(provider.exec_calls) == 1


async def test_setup_failure_is_provider_unavailable_and_stops_the_sandbox() -> None:
    provider = _VerificationProvider()

    async def setup(sandbox, call_dir: str) -> None:
        raise OSError("disk full")

    with pytest.raises(SandboxVerificationError) as info:
        await _run(provider, setup=setup)
    assert info.value.failure_kind == PROVIDER_UNAVAILABLE
    assert "disk full" in str(info.value)
    assert provider.exec_calls == []
    assert len(provider.closed) == 1


async def test_create_failure_is_provider_unavailable() -> None:
    provider = _VerificationProvider(create_error=SandboxCreateError("no capacity"))
    with pytest.raises(SandboxVerificationError) as info:
        await _run(provider)
    assert info.value.failure_kind == PROVIDER_UNAVAILABLE
    assert "no capacity" in str(info.value)


async def test_missing_provider_sdk_fails_loudly() -> None:
    # A venv without nemo-gym[sandbox] must not turn every sample into a masked provider_unavailable.
    provider = _VerificationProvider(create_error=ModuleNotFoundError("OpenSandbox SDK is required"))
    with pytest.raises(ModuleNotFoundError, match="OpenSandbox SDK is required"):
        await _run(provider)


@pytest.mark.parametrize(
    "runner_result",
    [
        # ECS-style: a timeout reported only as exit code 124.
        SandboxExecResult(stdout="", stderr="timed out after 120s", return_code=124),
        SandboxExecResult(stdout="", stderr="", return_code=None, error_type="timeout"),
    ],
)
async def test_runner_failure_is_verifier_error_with_log_tail(runner_result: SandboxExecResult) -> None:
    provider = _VerificationProvider(runner_result=runner_result)
    with pytest.raises(SandboxVerificationError) as info:
        await _run(provider)
    assert info.value.failure_kind == VERIFIER_ERROR
    assert "runner failed" in str(info.value) and "Traceback: boom" in str(info.value)
    assert len(provider.closed) == 1


async def test_result_the_parser_rejects_is_verifier_error() -> None:
    provider = _VerificationProvider(result_json='{"not_ok": 1}')
    with pytest.raises(SandboxVerificationError) as info:
        await _run(provider)
    assert info.value.failure_kind == VERIFIER_ERROR
    assert "KeyError" in str(info.value)
    assert len(provider.closed) == 1


async def test_stop_failure_does_not_mask_a_valid_result(caplog: pytest.LogCaptureFixture) -> None:
    provider = _VerificationProvider()

    async def failing_close(handle: SandboxHandle) -> None:
        raise RuntimeError("provider gone")

    provider.close = failing_close
    assert await _run(provider) == 42
    assert "Failed to stop verification sandbox" in caplog.text


async def test_files_without_runner_are_rejected() -> None:
    with pytest.raises(ValueError, match="sandbox_runner.py"):
        await _run(_VerificationProvider(), files={"lib/helper.py": ""})


def test_unknown_resource_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown sandbox resource keys: memory"):
        SandboxVerificationConfig(image="x", resources={"memory": 4096})


async def test_runs_the_runner_through_the_local_provider(tmp_path: Path) -> None:
    result = await _run(
        {"local": {}},
        config=SandboxVerificationConfig(python=sys.executable),
        work_dir=str(tmp_path / "work"),
    )
    assert result == 42


async def _held(provider: _VerificationProvider) -> AsyncSandbox:
    sandbox = AsyncSandbox(provider)
    await sandbox.start(SandboxSpec(image="attempt:test"))
    provider.exec_calls.clear()
    return sandbox


async def _run_in(sandbox: AsyncSandbox, *, files=None, env=None, setup=None):
    return await run_verification_in_sandbox(
        sandbox,
        files=files or {"sandbox_runner.py": _RUNNER, "lib/helper.py": "X = 1\n"},
        request={"x": 21},
        exec_timeout_s=120,
        parse_result=_parse,
        work_dir="/tmp/verify",
        python="/opt/venv/bin/python",
        env=env,
        setup=setup,
    )


class TestHeldSandbox:
    """run_verification_in_sandbox: the same runner contract in a sandbox the caller holds, left running."""

    async def test_uploads_into_a_fresh_call_dir_runs_the_runner_and_leaves_the_sandbox(self) -> None:
        provider = _VerificationProvider()
        sandbox = await _held(provider)

        assert await _run_in(sandbox, env={"OMP_NUM_THREADS": "1"}) == 42

        call_dir = _call_dir(provider)
        assert provider.uploaded[f"{call_dir}/lib/helper.py"] == "X = 1\n"
        assert json.loads(provider.uploaded[f"{call_dir}/request.json"]) == {"x": 21}
        mkdir_call, runner_call = provider.exec_calls
        assert mkdir_call["command"] == f"mkdir -p {call_dir}"
        assert runner_call["command"] == (
            f"cd {call_dir} && /opt/venv/bin/python sandbox_runner.py request.json result.json > runner.log 2>&1"
        )
        assert runner_call["env"] == {"OMP_NUM_THREADS": "1"} and runner_call["timeout_s"] == 120
        assert provider.download_calls[0][1] == f"{call_dir}/result.json"
        # Its owner stops it: one sandbox, never created or closed by the grade.
        assert len(provider.created_specs) == 1 and provider.closed == []

    async def test_cancelling_the_runner_leaves_the_borrowed_sandbox_running(self) -> None:
        running = asyncio.Event()

        class BlockingRunner(_VerificationProvider):
            async def exec(self, handle: SandboxHandle, command: str, **kwargs: object) -> SandboxExecResult:
                if "sandbox_runner.py request.json" in command:
                    running.set()
                    await asyncio.Future()
                return await super().exec(handle, command, **kwargs)

        provider = BlockingRunner()
        sandbox = await _held(provider)
        try:
            grade = asyncio.create_task(_run_in(sandbox))
            await asyncio.wait_for(running.wait(), timeout=5)
            grade.cancel()
            with pytest.raises(asyncio.CancelledError):
                await grade
            assert provider.closed == []
        finally:
            await sandbox.stop()

    async def test_each_call_gets_its_own_work_dir(self) -> None:
        provider = _VerificationProvider()
        sandbox = await _held(provider)
        await _run_in(sandbox)
        await _run_in(sandbox)
        call_dirs = {path.rsplit("/", 1)[0] for path in provider.uploaded if path.endswith("/request.json")}
        assert len(call_dirs) == 2

    @pytest.mark.parametrize(
        "provider",
        [
            _VerificationProvider(mkdir_result=SandboxExecResult(stdout="", stderr="read-only", return_code=1)),
            _VerificationProvider(upload_error=OSError("connection reset")),
        ],
        ids=["mkdir", "upload"],
    )
    async def test_a_sandbox_that_takes_no_files_is_provider_unavailable(self, provider) -> None:
        sandbox = await _held(provider)
        with pytest.raises(SandboxVerificationError) as info:
            await _run_in(sandbox)
        assert info.value.failure_kind == PROVIDER_UNAVAILABLE
        assert not any("sandbox_runner.py" in call["command"] for call in provider.exec_calls)
        assert provider.closed == []

    async def test_setup_runs_in_the_call_dir_after_the_files_and_before_the_runner(self) -> None:
        provider = _VerificationProvider()
        sandbox = await _held(provider)
        seen = []

        async def setup(held: AsyncSandbox, call_dir: str) -> None:
            seen.append((held, call_dir, sorted(provider.uploaded), [call["command"] for call in provider.exec_calls]))
            await held.upload(Path(__file__), f"{call_dir}/payload.bin")

        assert await _run_in(sandbox, setup=setup) == 42

        call_dir = _call_dir(provider)
        [(held, setup_dir, uploaded_before, commands_before)] = seen
        assert held is sandbox and setup_dir == call_dir
        assert f"{call_dir}/request.json" in uploaded_before and commands_before == [f"mkdir -p {call_dir}"]
        assert f"{call_dir}/payload.bin" in provider.uploaded
        assert provider.exec_calls[-1]["command"].startswith(f"cd {call_dir} && ")
        assert provider.closed == []

    async def test_a_failed_setup_is_provider_unavailable_and_runs_no_runner(self) -> None:
        provider = _VerificationProvider()
        sandbox = await _held(provider)

        async def setup(_held: AsyncSandbox, _call_dir: str) -> None:
            raise OSError("disk full")

        with pytest.raises(SandboxVerificationError) as info:
            await _run_in(sandbox, setup=setup)
        assert info.value.failure_kind == PROVIDER_UNAVAILABLE and "disk full" in str(info.value)
        assert not any("sandbox_runner.py" in call["command"] for call in provider.exec_calls)
        assert provider.closed == []

    @pytest.mark.parametrize("during", ["setup", "runner"])
    async def test_a_cancelled_grade_raises_cancelled_and_leaves_the_sandbox_to_its_owner(self, during) -> None:
        """Cancelling a grade, for example a /verify whose client went away, is neither a failed grade nor a stop."""
        provider = _HangingRunnerProvider() if during == "runner" else _VerificationProvider()
        sandbox = await _held(provider)
        entered = asyncio.Event()

        async def setup(_held: AsyncSandbox, _call_dir: str) -> None:
            if during == "setup":
                entered.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(_run_in(sandbox, setup=setup))
        async with asyncio.timeout(10):
            await (entered.wait() if during == "setup" else provider.runner_started.wait())
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            async with asyncio.timeout(10):
                await task
        assert provider.closed == []

    @pytest.mark.parametrize("during", ["upload", "setup", "runner"])
    async def test_a_missing_provider_sdk_fails_loudly(self, during) -> None:
        """As in a fresh sandbox: a venv without the provider's SDK must not turn every row into a masked failure."""
        error = ModuleNotFoundError("E2B SDK is required")
        if during == "upload":
            provider = _VerificationProvider(upload_error=error)
        elif during == "runner":
            provider = _SdkMissingAtRunnerProvider(error)
        else:
            provider = _VerificationProvider()
        sandbox = await _held(provider)

        async def setup(_held: AsyncSandbox, _call_dir: str) -> None:
            raise error

        with pytest.raises(ModuleNotFoundError, match="E2B SDK is required"):
            await _run_in(sandbox, setup=setup if during == "setup" else None)
        assert provider.closed == []

    async def test_runner_failure_is_verifier_error_with_log_tail(self) -> None:
        provider = _VerificationProvider(runner_result=SandboxExecResult(stdout="", stderr="", return_code=1))
        sandbox = await _held(provider)
        with pytest.raises(SandboxVerificationError) as info:
            await _run_in(sandbox)
        assert info.value.failure_kind == VERIFIER_ERROR
        assert "Traceback: boom" in str(info.value)
        assert provider.closed == []

    async def test_files_without_runner_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="sandbox_runner.py"):
            await _run_in(await _held(_VerificationProvider()), files={"lib/helper.py": ""})

    async def test_runs_the_runner_in_a_held_local_sandbox(self, tmp_path: Path) -> None:
        sandbox = AsyncSandbox({"local": {}})
        await sandbox.start(SandboxSpec())
        try:
            result = await run_verification_in_sandbox(
                sandbox,
                files={"sandbox_runner.py": _RUNNER},
                request={"x": 21},
                exec_timeout_s=120,
                parse_result=_parse,
                work_dir=str(tmp_path / "work"),
                python=sys.executable,
            )
            assert result == 42
        finally:
            await sandbox.stop()


def test_verifier_network_uses_the_provider_rule_without_changing_the_shared_config(monkeypatch):
    monkeypatch.setattr("nemo_gym.sandbox.providers.docker.provider._require_docker", lambda: "docker")
    original = {"network_policy": {"defaultAction": "allow", "egress": []}}
    config = SandboxVerificationConfig(provider_options=original)
    deny_all = {"defaultAction": "deny", "egress": []}

    assert config.with_no_network({"docker": {}}).provider_options["run_args"] == ["--network", "none"]
    assert config.with_no_network({"e2b": {}}).provider_options["network_policy"] == deny_all
    enforcing = {"opensandbox": {"networking": {"enforces_network_policy": True}}}
    assert config.with_no_network(enforcing).provider_options["network_policy"] == deny_all
    assert config.provider_options == original
    with pytest.raises(ValueError, match="cannot apply network 'no_network'"):
        config.with_no_network({"opensandbox": {}})
    with pytest.raises(ValueError, match="cannot apply network 'no_network'"):
        config.with_no_network({"enroot": {}})
    with pytest.raises(ValueError, match="cannot also start one with no network"):
        config.with_no_network({"docker": {"create": {"network": "bridge"}}})
