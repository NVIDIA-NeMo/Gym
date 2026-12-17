# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import io
import tarfile
from pathlib import Path
from typing import Optional

import pytest
from harbor.models.task.config import EnvironmentConfig as TaskEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from nemo_gym.sandbox import SandboxExecResult, SandboxHandle, SandboxSpec, SandboxStatus, register_provider
from responses_api_agents.harbor_agent.custom_envs.nemo_gym_sandbox.environment import NemoGymSandboxEnvironment


PROVIDER_NAME = "nemo_gym_sandbox_test_provider"


class FakeProvider:
    """In-memory SandboxProvider that records every call."""

    name = PROVIDER_NAME
    instances: list["FakeProvider"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.created_specs: list[SandboxSpec] = []
        self.exec_calls: list[dict] = []
        self.uploads: dict[str, bytes] = {}
        self.downloads: dict[str, bytes] = {}
        self.closed_handles: list[str] = []
        self.provider_closed = False
        self.exec_results: list[SandboxExecResult] = []
        FakeProvider.instances.append(self)

    def queue_exec_result(self, result: SandboxExecResult) -> None:
        self.exec_results.append(result)

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        self.created_specs.append(spec)
        return SandboxHandle(sandbox_id="sbx-123", provider_name=self.name, raw=None)

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        cwd: Optional[str] = None,
        env: Optional[dict] = None,
        timeout_s=None,
        user=None,
    ) -> SandboxExecResult:
        self.exec_calls.append({"command": command, "cwd": cwd, "env": env, "timeout_s": timeout_s, "user": user})
        if self.exec_results:
            return self.exec_results.pop(0)
        return SandboxExecResult(stdout="", stderr=None, return_code=0)

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        self.uploads[target_path] = source_path.read_bytes()

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(self.downloads[source_path])

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        return SandboxStatus.RUNNING

    async def close(self, handle: SandboxHandle) -> None:
        self.closed_handles.append(handle.sandbox_id)

    async def aclose(self) -> None:
        self.provider_closed = True


register_provider(PROVIDER_NAME, FakeProvider, override=True)


@pytest.fixture(autouse=True)
def _reset_fake_provider():
    register_provider(PROVIDER_NAME, FakeProvider, override=True)
    FakeProvider.instances.clear()
    yield
    FakeProvider.instances.clear()


def _make_environment(
    tmp_path: Path,
    *,
    task_env_config: Optional[TaskEnvironmentConfig] = None,
    environment_class=NemoGymSandboxEnvironment,
    **kwargs,
):
    trial_dir = tmp_path / "trial"
    trial_dir.mkdir(parents=True, exist_ok=True)
    defaults = dict(
        sandbox_provider={PROVIDER_NAME: {}},
        sandbox_ttl_s=1234,
        sandbox_ready_timeout_s=56,
        exec_shell=None,
    )
    defaults.update(kwargs)
    return environment_class(
        environment_dir=tmp_path / "task" / "environment",
        environment_name="example-task",
        session_id="example-task__trial-1",
        trial_paths=TrialPaths(trial_dir=trial_dir),
        task_env_config=task_env_config
        or TaskEnvironmentConfig(docker_image="docker.io/example/task:1.0", cpus=4, memory_mb=8192),
        **defaults,
    )


def _provider() -> FakeProvider:
    assert len(FakeProvider.instances) == 1
    return FakeProvider.instances[0]


class TestValidation:
    def test_named_provider_resolves_credentials_only_inside_environment(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "responses_api_agents.harbor_agent.custom_envs.nemo_gym_sandbox.environment.get_global_config_dict",
            lambda: {"sandbox": {PROVIDER_NAME: {"api_key": "test-secret"}}},
        )
        env = _make_environment(tmp_path, sandbox_provider="sandbox")
        assert env._sandbox_provider == "sandbox"
        assert env._provider_config() == {PROVIDER_NAME: {"api_key": "test-secret"}}

    def test_requires_sandbox_provider(self, tmp_path):
        with pytest.raises(ValueError, match="sandbox_provider"):
            _make_environment(tmp_path, sandbox_provider=None)

    def test_requires_docker_image(self, tmp_path):
        with pytest.raises(ValueError, match="docker_image"):
            _make_environment(tmp_path, task_env_config=TaskEnvironmentConfig(docker_image=None))

    def test_rejects_internet_isolation_by_default(self, tmp_path):
        config = TaskEnvironmentConfig(docker_image="example/task:1.0", allow_internet=False)
        with pytest.raises(ValueError, match="allow_internet"):
            _make_environment(tmp_path, task_env_config=config)

    def test_internet_isolation_opt_in(self, tmp_path):
        config = TaskEnvironmentConfig(docker_image="example/task:1.0", allow_internet=False)
        env = _make_environment(tmp_path, task_env_config=config, allow_unenforced_internet_isolation=True)
        assert env.can_disable_internet is True


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type,exception", [("timeout", TimeoutError), ("transport", RuntimeError)])
async def test_exec_runtime_failure_is_not_a_process_exit(tmp_path, error_type, exception):
    env = _make_environment(tmp_path)
    await env.start(force_build=False)
    try:
        _provider().queue_exec_result(
            SandboxExecResult(return_code=125, error_type=error_type, stdout=None, stderr="deadline")
        )
        with pytest.raises(exception, match="deadline"):
            await env.exec("sleep 2; touch /tmp/answer", timeout_sec=1)
    finally:
        await env.stop(delete=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("return_code", [124, 125])
async def test_exec_preserves_actual_process_exit_codes(tmp_path, return_code):
    env = _make_environment(tmp_path)
    await env.start(force_build=False)
    try:
        _provider().queue_exec_result(
            SandboxExecResult(return_code=return_code, error_type=None, stdout=None, stderr=None)
        )
        result = await env.exec(f"exit {return_code}")
        assert result.return_code == return_code
        assert _provider().closed_handles == []
    finally:
        await env.stop(delete=True)


class TestStartStop:
    @pytest.mark.asyncio
    async def test_start_builds_spec_and_creates_log_dirs(self, tmp_path):
        env = _make_environment(tmp_path, sandbox_metadata={"harbor-benchmark": "tb-2-1"})
        await env.start(force_build=False)

        provider = _provider()
        assert len(provider.created_specs) == 1
        spec = provider.created_specs[0]
        assert spec.image == "docker.io/example/task:1.0"
        assert spec.ttl_s == 1234
        assert spec.ready_timeout_s == 56
        assert spec.resources.cpu == 4.0
        assert spec.resources.memory_mib == 8192
        assert spec.metadata["harbor-session"] == "example-task__trial-1"
        assert spec.metadata["harbor-task"] == "example-task"
        assert spec.metadata["harbor-benchmark"] == "tb-2-1"

        assert len(provider.exec_calls) == 1
        assert provider.exec_calls[0]["command"] == "mkdir -p /logs/agent /logs/verifier"

    @pytest.mark.parametrize("provider", ["opensandbox", "e2b"])
    def test_a_task_that_allows_internet_keeps_it_and_one_that_does_not_gets_the_provider_default(
        self, tmp_path, provider
    ):
        options = {"resource_requests": {"cpu": 0.25}}
        env = _make_environment(tmp_path, sandbox_provider={provider: {}}, sandbox_provider_options=options)
        assert env.task_env_config.allow_internet is True
        assert env._build_spec().provider_options == {
            **options,
            "network_policy": {"defaultAction": "allow", "egress": []},
        }

        # No policy of its own: the provider applies its default rule, which denies all but the model servers.
        offline = TaskEnvironmentConfig(docker_image="example/task:1.0", allow_internet=False)
        env = _make_environment(
            tmp_path,
            task_env_config=offline,
            sandbox_provider={provider: {}},
            sandbox_provider_options=options,
            allow_unenforced_internet_isolation=True,
        )
        assert env._build_spec().provider_options == options

    @pytest.mark.parametrize(
        "provider",
        [
            {"e2b": {"create": {"allow_internet_access": False}}},
            {"e2b": {"create": {"allow_internet_access": True}}},
            {"opensandbox": {"create": {"network_rule": "no_network"}}},
        ],
    )
    def test_a_task_that_allows_internet_does_not_override_the_egress_the_provider_block_chooses(
        self, tmp_path, provider
    ):
        env = _make_environment(tmp_path, sandbox_provider=provider)
        assert env.task_env_config.allow_internet is True
        assert env._build_spec().provider_options == {}

    def test_a_configured_network_policy_is_kept_for_a_task_that_allows_internet(self, tmp_path):
        policy = {"defaultAction": "deny", "egress": [{"action": "allow", "target": "pypi.org"}]}
        env = _make_environment(
            tmp_path, sandbox_provider={"opensandbox": {}}, sandbox_provider_options={"network_policy": policy}
        )
        assert env._build_spec().provider_options == {"network_policy": policy}

    @pytest.mark.asyncio
    async def test_start_passes_provider_options_through(self, tmp_path):
        env = _make_environment(
            tmp_path,
            sandbox_provider_options={"resource_requests": {"cpu": 0.25, "memory_mib": 1024}},
        )
        await env.start(force_build=False)
        spec = _provider().created_specs[0]
        assert spec.provider_options == {"resource_requests": {"cpu": 0.25, "memory_mib": 1024}}

    @pytest.mark.asyncio
    async def test_start_honours_harbor_resource_overrides(self, tmp_path):
        # Harbor's base constructor applies override_* onto task_env_config, which
        # is what the spec reads. If that ever stops happening the sandbox silently
        # keeps the task's own smaller limits and disk-heavy tasks get evicted.
        env = _make_environment(tmp_path, override_cpus=8, override_memory_mb=16384, override_storage_mb=30720)
        await env.start(force_build=False)
        resources = _provider().created_specs[0].resources
        assert resources.cpu == 8.0
        assert resources.memory_mib == 16384
        assert resources.disk_gib == 30

    @pytest.mark.asyncio
    async def test_start_applies_image_rewrites(self, tmp_path):
        env = _make_environment(
            tmp_path,
            image_rewrites=[{"from": "docker.io/", "to": "mirror.example.com/"}],
        )
        await env.start(force_build=False)
        assert _provider().created_specs[0].image == "mirror.example.com/example/task:1.0"

    @pytest.mark.asyncio
    async def test_stop_always_kills_sandbox(self, tmp_path):
        env = _make_environment(tmp_path)
        await env.start(force_build=False)
        await env.stop(delete=False)

        provider = _provider()
        assert provider.closed_handles == ["sbx-123"]
        assert provider.provider_closed is True
        await env.stop(delete=True)
        assert provider.closed_handles == ["sbx-123"]

    @pytest.mark.asyncio
    async def test_start_failure_on_log_dir_creation(self, tmp_path):
        env = _make_environment(tmp_path)
        original_init = FakeProvider.__init__

        def _init_with_failure(self, **kwargs):
            original_init(self, **kwargs)
            self.queue_exec_result(SandboxExecResult(stdout=None, stderr="disk full", return_code=1))

        FakeProvider.__init__ = _init_with_failure
        try:
            with pytest.raises(RuntimeError, match="disk full"):
                await env.start(force_build=False)
            assert _provider().closed_handles == ["sbx-123"]
        finally:
            FakeProvider.__init__ = original_init


class TestExec:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("user, expected", [(None, "verifier"), ("root", "root"), (1000, 1000)])
    async def test_exec_forwards_explicit_and_default_users(self, tmp_path, user, expected):
        env = _make_environment(tmp_path)
        env.default_user = "verifier"
        await env.start(force_build=False)
        await env.exec("id", user=user)
        assert _provider().exec_calls[-1]["user"] == expected
        await env.stop(delete=True)

    @pytest.mark.asyncio
    async def test_exec_passthrough_and_result_mapping(self, tmp_path):
        env = _make_environment(tmp_path)
        await env.start(force_build=False)
        provider = _provider()
        provider.queue_exec_result(SandboxExecResult(stdout="out", stderr="err", return_code=7))

        result = await env.exec("echo hi", cwd="/app", env={"A": "1"}, timeout_sec=42)
        assert (result.stdout, result.stderr, result.return_code) == ("out", "err", 7)
        call = provider.exec_calls[-1]
        assert call["command"] == "echo hi"
        assert call["cwd"] == "/app"
        assert call["env"] == {"A": "1"}
        assert call["timeout_s"] == 42

    @pytest.mark.asyncio
    async def test_exec_wraps_commands_in_interactive_bash_by_default(self, tmp_path):
        env = _make_environment(tmp_path, exec_shell="bash -ic")
        await env.start(force_build=False)
        await env.exec("tmux -V")
        assert _provider().exec_calls[-1]["command"] == "bash -ic 'tmux -V'"

    @pytest.mark.asyncio
    async def test_exec_applies_default_timeout(self, tmp_path):
        env = _make_environment(tmp_path, default_exec_timeout_s=999)
        await env.start(force_build=False)
        await env.exec("true")
        assert _provider().exec_calls[-1]["timeout_s"] == 999

    @pytest.mark.asyncio
    async def test_exec_default_timeout_covers_verifier_budgets(self, tmp_path):
        # Harbor's verifier calls exec() without timeout_sec, so a small default
        # silently truncates verification and scores the task 0.
        env = _make_environment(tmp_path, exec_shell=None)
        await env.start(force_build=False)
        await env.exec("true")
        assert _provider().exec_calls[-1]["timeout_s"] >= 900

    @pytest.mark.asyncio
    async def test_exec_requires_started_sandbox(self, tmp_path):
        env = _make_environment(tmp_path)
        with pytest.raises(RuntimeError, match="not running"):
            await env.exec("true")

    @pytest.mark.asyncio
    async def test_exec_cpu_pin_wraps_outside_exec_shell(self, tmp_path):
        env = _make_environment(tmp_path, exec_shell="bash -ic", cpu_pin_enabled=True)
        await env.start(force_build=False)
        await env.exec("tmux -V")
        command = _provider().exec_calls[-1]["command"]
        # The pin must wrap the whole `bash -ic '...'` so children inherit it.
        assert command.startswith("__osb_w=4; ")
        assert command.endswith("$__osb_pin bash -ic 'tmux -V'")
        assert "taskset -c $__osb_s-$((__osb_s + __osb_w - 1))" in command
        # Fail-open branch present: unpinned when taskset/nproc can't cooperate.
        assert '__osb_pin=""' in command

    @pytest.mark.asyncio
    async def test_exec_cpu_pin_disabled_by_default(self, tmp_path):
        env = _make_environment(tmp_path, exec_shell=None)
        await env.start(force_build=False)
        await env.exec("true")
        assert _provider().exec_calls[-1]["command"] == "true"

    @pytest.mark.asyncio
    async def test_exec_cpu_pin_width_tracks_task_cpu_default(self, tmp_path):
        # Honor the installed Harbor default: older versions use one CPU,
        # newer versions leave it unset. Do not invent an affinity when unset.
        env = _make_environment(
            tmp_path,
            exec_shell=None,
            cpu_pin_enabled=True,
            task_env_config=TaskEnvironmentConfig(docker_image="docker.io/example/task:1.0"),
        )
        await env.start(force_build=False)
        await env.exec("true")
        command = _provider().exec_calls[-1]["command"]
        width = env.task_env_config.cpus
        if width:
            assert command.startswith(f"__osb_w={width}; ")
            assert command.endswith("$__osb_pin true")
        else:
            assert command == "true"

    def test_cpu_pin_prefix_is_valid_posix_sh(self):
        import shutil
        import subprocess

        if shutil.which("sh") is None:
            pytest.skip("sh not available")
        # Must run under plain POSIX sh; the huge width takes the fail-open
        # branch, which still has to run the command.
        from responses_api_agents.harbor_agent.custom_envs.nemo_gym_sandbox.environment import _cpu_pin_prefix

        script = f"{_cpu_pin_prefix(100000)} echo pinned-ok"
        proc = subprocess.run(["sh", "-c", script], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "pinned-ok"


class TestFileTransfer:
    @pytest.mark.asyncio
    async def test_upload_file_creates_parent(self, tmp_path):
        env = _make_environment(tmp_path)
        await env.start(force_build=False)
        provider = _provider()

        source = tmp_path / "hello.txt"
        source.write_text("hello")
        await env.upload_file(source, "/opt/data/hello.txt")

        assert provider.uploads["/opt/data/hello.txt"] == b"hello"
        assert provider.exec_calls[-1]["command"] == "mkdir -p /opt/data"

    @pytest.mark.asyncio
    async def test_upload_dir_ships_contents_as_tarball(self, tmp_path):
        env = _make_environment(tmp_path)
        await env.start(force_build=False)
        provider = _provider()

        source = tmp_path / "tests"
        (source / "nested").mkdir(parents=True)
        (source / "test.sh").write_text("#!/bin/bash\necho ok\n")
        (source / "nested" / "data.txt").write_text("data")

        await env.upload_dir(source, "/tests")

        [(remote_tar, payload)] = [(path, data) for path, data in provider.uploads.items() if path.endswith(".tar.gz")]
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
            names = {member.name for member in tar.getmembers() if member.isfile()}
        assert names == {"./test.sh", "./nested/data.txt"}

        extract_call = provider.exec_calls[-1]["command"]
        assert f"tar -xzf {remote_tar} -C /tests" in extract_call
        assert "mkdir -p /tests" in extract_call

    @pytest.mark.asyncio
    async def test_upload_dir_falls_back_to_per_file(self, tmp_path):
        env = _make_environment(tmp_path)
        await env.start(force_build=False)
        provider = _provider()

        source = tmp_path / "tests"
        source.mkdir()
        (source / "test.sh").write_text("echo ok")

        provider.queue_exec_result(SandboxExecResult(stdout=None, stderr="tar: not found", return_code=127))
        await env.upload_dir(source, "/tests")

        assert provider.uploads["/tests/test.sh"] == b"echo ok"

    @pytest.mark.asyncio
    async def test_download_file(self, tmp_path):
        env = _make_environment(tmp_path)
        await env.start(force_build=False)
        provider = _provider()
        provider.downloads["/logs/agent/log.txt"] = b"log-line"

        target = tmp_path / "out" / "log.txt"
        await env.download_file("/logs/agent/log.txt", target)
        assert target.read_bytes() == b"log-line"

    @pytest.mark.asyncio
    async def test_download_dir_extracts_tarball(self, tmp_path):
        env = _make_environment(tmp_path)
        await env.start(force_build=False)
        provider = _provider()

        payload = io.BytesIO()
        with tarfile.open(fileobj=payload, mode="w:gz") as tar:
            content = b"reward"
            info = tarfile.TarInfo("./reward.txt")
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))

        async def _exec_and_stash(handle, command, **kwargs):
            provider.exec_calls.append({"command": command, **kwargs})
            if command.startswith("tar -czf"):
                remote_tar = command.split()[2]
                provider.downloads[remote_tar] = payload.getvalue()
            return SandboxExecResult(stdout="", stderr=None, return_code=0)

        provider.exec = _exec_and_stash

        target = tmp_path / "verifier-out"
        await env.download_dir("/logs/verifier", target)
        assert (target / "reward.txt").read_bytes() == b"reward"

    @pytest.mark.asyncio
    async def test_download_dir_falls_back_to_per_file(self, tmp_path):
        env = _make_environment(tmp_path)
        await env.start(force_build=False)
        provider = _provider()
        provider.downloads["/logs/verifier/reward.txt"] = b"1.0"

        provider.queue_exec_result(SandboxExecResult(stdout=None, stderr="tar: not found", return_code=127))
        # rm -f of the leftover tarball.
        provider.queue_exec_result(SandboxExecResult(stdout="", stderr=None, return_code=0))
        provider.queue_exec_result(SandboxExecResult(stdout="/logs/verifier/reward.txt\n", stderr=None, return_code=0))

        target = tmp_path / "verifier-out"
        await env.download_dir("/logs/verifier", target)
        assert (target / "reward.txt").read_bytes() == b"1.0"
