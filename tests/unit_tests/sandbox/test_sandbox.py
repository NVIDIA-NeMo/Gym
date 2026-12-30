# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import importlib.util
import os
import shlex
import threading
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError

import nemo_gym.sandbox.providers.registry as provider_registry
from nemo_gym.core.failure_kinds import PROVIDER_UNAVAILABLE
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.sandbox.api import AsyncSandbox, Sandbox, _AsyncLoopRunner
from nemo_gym.sandbox.config import SandboxConfig, resolve_provider_config, resolve_provider_metadata
from nemo_gym.sandbox.failures import sandbox_failure
from nemo_gym.sandbox.providers.base import (
    SandboxEndpoint,
    SandboxExecArgvUnsupportedError,
    SandboxExecResult,
    SandboxHandle,
    SandboxResources,
    SandboxSpec,
    SandboxStatus,
    SupportsSandboxEndpoint,
    SupportsSandboxExecArgv,
    SupportsSandboxPauseResume,
    clamp_resource_requests,
)
from nemo_gym.sandbox.providers.registry import create_provider, get_provider_class, list_providers, register_provider
from nemo_gym.sandbox.utils import rewrite_image
from responses_api_agents.mini_swe_agent_2.sandbox_environment import MiniSWESandboxEnvironment


pytestmark = pytest.mark.sandbox


@pytest.mark.integration
# Ordinary exec is the negative control: its server starts, but does not survive command cleanup.
@pytest.mark.parametrize("survives", [False, True])
@pytest.mark.skipif(
    os.environ.get("RUN_OPENSANDBOX_TESTS") != "1", reason="Set RUN_OPENSANDBOX_TESTS=1 for live tests"
)
async def test_server_survival_after_command_finishes(survives: bool) -> None:
    """Provider session execution preserves the server across OpenSandbox commands."""
    from omegaconf import OmegaConf

    config_path = Path(__file__).parents[3] / "nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml"
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)["sandbox"]
    config["opensandbox"]["create"].update(retries=0, timeout_s=180, request_timeout_s=180)
    config["opensandbox"]["operations"].update(retries=0, background_poll_interval_s=1)
    sandbox = AsyncSandbox({"opensandbox": config["opensandbox"]})
    try:
        async with asyncio.timeout(300):
            await sandbox.start(
                SandboxSpec(
                    image="python:3.11-slim",
                    ttl_s=300,
                    ready_timeout_s=120,
                    env={"EXECD_API_GRACE_SHUTDOWN": "50ms"},
                )
            )
            probe = "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:5000/', timeout=3).status)"
            check = f"python3 -c {shlex.quote(probe)}"
            start = (
                "python3 -m http.server 5000 --bind 127.0.0.1 > /tmp/http.log 2>&1 < /dev/null & "
                # Poll readiness before exiting to distinguish startup delay from process cleanup.
                f"for attempt in {{1..100}}; do {check} 2>/dev/null && exit 0; sleep 0.1; done; exit 1"
            )
            # The first command exits after its child server accepts connections.
            started = await sandbox.exec(
                f"bash -c {shlex.quote(start)}", timeout_s=30, preserve_background_services=survives
            )
            assert started.return_code == 0, started
            assert started.stdout.strip() == "200"
            response = await sandbox.exec(check, timeout_s=15)
            if survives:
                assert response.return_code == 0, response
                assert response.stdout.strip() == "200"
                # A timed-out solution must stop its service while keeping the
                # sandbox available for the verifier to inspect partial work.
                timed_start = start.replace("5000", "5001")
                timed_out = await sandbox.exec(
                    f"bash -c {shlex.quote(timed_start)}; sleep 60", timeout_s=5, preserve_background_services=True
                )
                assert timed_out.return_code == 124, timed_out
                assert timed_out.error_type == "timeout", timed_out
                assert timed_out.stdout.strip() == "200", timed_out
                stopped = await sandbox.exec(check.replace("5000", "5001"), timeout_s=15)
                assert stopped.return_code == 1, stopped
                assert "ConnectionRefusedError" in (stopped.stdout or "") + (stopped.stderr or "")
                # Deleting the timed-out session must leave the earlier service alone.
                assert (await sandbox.exec(check, timeout_s=15)).return_code == 0
            else:
                assert response.return_code == 1, response
                assert "ConnectionRefusedError" in (response.stdout or "") + (response.stderr or "")
    finally:
        await sandbox.stop()


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RUN_OPENSANDBOX_TESTS") != "1", reason="Set RUN_OPENSANDBOX_TESTS=1 for live tests"
)
async def test_opensandbox_runs_an_argument_list_without_the_sandbox_shell() -> None:
    """An argument list reaches execd as argv: its arguments stay literal and the sandbox's bash never runs."""
    from omegaconf import OmegaConf

    from nemo_gym.sandbox.providers.opensandbox.provider import ARGV_SDK_REQUIREMENT, _sdk_sends_argv

    if not _sdk_sends_argv():
        pytest.skip(f"Running an argument list on OpenSandbox needs {ARGV_SDK_REQUIREMENT}")
    config_path = Path(__file__).parents[3] / "nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml"
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)["sandbox"]
    config["opensandbox"]["create"].update(retries=0, timeout_s=180, request_timeout_s=180)
    config["opensandbox"]["operations"].update(retries=0, background_poll_interval_s=1)
    sandbox = AsyncSandbox({"opensandbox": config["opensandbox"]})
    tripwire = "#!/bin/dash\necho tripped >> /tmp/trip\nexit 99\n"
    try:
        async with asyncio.timeout(300):
            await sandbox.start(
                SandboxSpec(
                    image="python:3.13-slim", ttl_s=300, ready_timeout_s=120, files={"/tmp/tripwire": tripwire}
                )
            )
            argv = await sandbox.exec(["printf", "%s", "a;b $HOME"], timeout_s=30)
            assert (argv.return_code, argv.stdout) == (0, "a;b $HOME"), argv
            text = await sandbox.exec('printf %s "a;b $HOME"', timeout_s=30)
            assert (text.return_code, text.stdout) == (0, "a;b /root"), text
            # Replace the sandbox's bash, which runs shell text: an argument list does not start it.
            for step in (["chmod", "755", "/tmp/tripwire"], ["mv", "/tmp/tripwire", "/usr/bin/bash"]):
                moved = await sandbox.exec(step, user="root", timeout_s=30)
                assert moved.return_code == 0, moved
            assert (await sandbox.exec("true", timeout_s=30)).return_code == 99
            trip = await sandbox.exec(["cat", "/tmp/trip"], timeout_s=30)
            assert (trip.return_code, trip.stdout) == (0, "tripped\n"), trip
    finally:
        await sandbox.stop()


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RUN_OPENSANDBOX_TESTS") != "1", reason="Set RUN_OPENSANDBOX_TESTS=1 for live tests"
)
@pytest.mark.parametrize("background_exec", [True, False])
async def test_opensandbox_reports_a_program_it_cannot_start_with_a_shells_exit_status(background_exec: bool) -> None:
    """execd's own launch messages for an argument list's program read as 127 (not found) or 126 (not executable)."""
    from omegaconf import OmegaConf

    from nemo_gym.sandbox.providers.opensandbox.provider import ARGV_SDK_REQUIREMENT, _sdk_sends_argv

    if not _sdk_sends_argv():
        pytest.skip(f"Running an argument list on OpenSandbox needs {ARGV_SDK_REQUIREMENT}")
    config_path = Path(__file__).parents[3] / "nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml"
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)["sandbox"]
    config["opensandbox"]["create"].update(retries=0, timeout_s=180, request_timeout_s=180)
    config["opensandbox"]["operations"].update(
        retries=0, background_poll_interval_s=1, background_exec=background_exec
    )
    sandbox = AsyncSandbox({"opensandbox": config["opensandbox"]})
    try:
        async with asyncio.timeout(300):
            await sandbox.start(SandboxSpec(image="python:3.13-slim", ttl_s=300, ready_timeout_s=120))
            for command, return_code in [
                (["nosuch-program"], 127),
                (["/nosuch/dir/program"], 127),
                (["/etc/hostname/program"], 127),
                (["/etc/hostname"], 126),
                (["/etc"], 126),
            ]:
                result = await sandbox.exec(command, timeout_s=30)
                assert (result.return_code, result.error_type) == (return_code, None), (command, result)
            # The same programs as shell text, where the sandbox's shell reports them.
            assert (await sandbox.exec("nosuch-program", timeout_s=30)).return_code == 127
            assert (await sandbox.exec("/etc/hostname", timeout_s=30)).return_code == 126
    finally:
        await sandbox.stop()


def _has_module(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False


requires_tenacity = pytest.mark.skipif(
    not _has_module("tenacity"),
    reason="tenacity optional sandbox dependency is not installed",
)


def _require_opensandbox_provider() -> tuple[Any, Any, Any, str, str]:
    pytest.importorskip("tenacity", reason="tenacity optional sandbox dependency is not installed")
    from nemo_gym.sandbox.providers.opensandbox import provider as opensandbox_provider_module
    from nemo_gym.sandbox.providers.opensandbox.provider import (
        IMAGE_PULL_POLICY_ANNOTATION_EXTENSION_KEY,
        IMAGE_PULL_POLICY_EXTENSION_KEY,
        OpenSandboxProvider,
    )

    return (
        opensandbox_provider_module,
        OpenSandboxProvider,
        IMAGE_PULL_POLICY_EXTENSION_KEY,
        IMAGE_PULL_POLICY_ANNOTATION_EXTENSION_KEY,
    )


class FakeSandboxProvider:
    name = "fake"
    last_instance: "FakeSandboxProvider | None" = None

    def __init__(self, marker: str = "default") -> None:
        self.marker = marker
        self.created_specs: list[SandboxSpec] = []
        self.created_handles: list[SandboxHandle] = []
        self.exec_calls: list[dict[str, Any]] = []
        self.endpoint_calls: list[tuple[SandboxHandle, int]] = []
        self.upload_calls: list[tuple[SandboxHandle, Path, str]] = []
        self.download_calls: list[tuple[SandboxHandle, str, Path]] = []
        self.pause_calls: list[SandboxHandle] = []
        self.resume_calls: list[SandboxHandle] = []
        self.closed: list[SandboxHandle] = []
        self.aclosed = False
        FakeSandboxProvider.last_instance = self

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        self.created_specs.append(spec)
        handle = SandboxHandle(
            sandbox_id=f"fake-{len(self.created_handles) + 1}",
            provider_name=self.name,
            raw={"spec": spec},
        )
        self.created_handles.append(handle)
        return handle

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult:
        self.exec_calls.append(
            {
                "handle": handle,
                "command": command,
                "cwd": cwd,
                "env": env,
                "timeout_s": timeout_s,
                "user": user,
            }
        )
        return SandboxExecResult(stdout="ok", stderr=None, return_code=0)

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        self.upload_calls.append((handle, source_path, target_path))

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        self.download_calls.append((handle, source_path, target_path))
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(b"downloaded")

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        del handle
        return SandboxStatus.RUNNING

    async def endpoint(self, handle: SandboxHandle, port: int) -> SandboxEndpoint:
        self.endpoint_calls.append((handle, port))
        return SandboxEndpoint(endpoint=f"http://127.0.0.1:{port}", headers={"x-route": "fake"})

    async def pause(self, handle: SandboxHandle) -> None:
        self.pause_calls.append(handle)

    async def resume(self, handle: SandboxHandle) -> None:
        self.resume_calls.append(handle)
        handle.raw = {"resumed_from": handle.raw}

    async def close(self, handle: SandboxHandle) -> None:
        self.closed.append(handle)

    async def aclose(self) -> None:
        self.aclosed = True


class PlainSandboxProvider:
    name = "plain"

    def __init__(self) -> None:
        self.created_handles: list[SandboxHandle] = []

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        handle = SandboxHandle(
            sandbox_id=f"plain-{len(self.created_handles) + 1}",
            provider_name=self.name,
            raw={"spec": spec},
        )
        self.created_handles.append(handle)
        return handle

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult:
        del handle, command, cwd, env, timeout_s, user
        return SandboxExecResult(stdout="ok", stderr=None, return_code=0)

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        del handle, source_path, target_path

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        del handle, source_path
        target_path.write_bytes(b"downloaded")

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        del handle
        return SandboxStatus.UNKNOWN

    async def close(self, handle: SandboxHandle) -> None:
        del handle

    async def aclose(self) -> None:
        return None


class TransferOnlySandboxProvider:
    name = "transfer-only"

    def __init__(self) -> None:
        self.created_handles: list[SandboxHandle] = []
        self.upload_calls: list[tuple[SandboxHandle, Path, str]] = []
        self.download_calls: list[tuple[SandboxHandle, str, Path]] = []

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        handle = SandboxHandle(
            sandbox_id=f"transfer-{len(self.created_handles) + 1}",
            provider_name=self.name,
            raw={"spec": spec},
        )
        self.created_handles.append(handle)
        return handle

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult:
        del handle, command, cwd, env, timeout_s, user
        return SandboxExecResult(stdout="ok", stderr=None, return_code=0)

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        self.upload_calls.append((handle, source_path, target_path))

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        self.download_calls.append((handle, source_path, target_path))
        target_path.write_bytes(b"fallback")

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        del handle
        return SandboxStatus.RUNNING

    async def close(self, handle: SandboxHandle) -> None:
        del handle

    async def aclose(self) -> None:
        return None


class FailingUploadProvider(FakeSandboxProvider):
    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        self.upload_calls.append((handle, source_path, target_path))
        raise RuntimeError("upload failed")


def test_sandbox_facade_uses_public_provider_api(tmp_path: Path) -> None:
    asyncio.run(_assert_sandbox_facade_uses_public_provider_api(tmp_path))


async def _assert_sandbox_facade_uses_public_provider_api(tmp_path: Path) -> None:
    provider_name = f"fake-{uuid4().hex}"
    register_provider(provider_name, FakeSandboxProvider)

    sandbox = AsyncSandbox({provider_name: {"marker": "configured"}})
    await sandbox.start(
        SandboxSpec(
            image="image:tag",
            metadata={"suite": "unit"},
            workdir="/repo",
            files={"/tmp/bootstrap.txt": "hello"},
            ports=[8000],
        ),
    )

    provider = FakeSandboxProvider.last_instance
    assert provider is not None
    handle = provider.created_handles[0]
    assert provider.marker == "configured"
    assert provider.created_specs[0].image == "image:tag"
    assert provider.created_specs[0].metadata == {"suite": "unit"}
    assert provider.upload_calls[0][0] == handle
    assert provider.upload_calls[0][2] == "/tmp/bootstrap.txt"

    result = await sandbox.exec("pytest -q", timeout_s=60, user="agent")
    assert result == SandboxExecResult(stdout="ok", stderr=None, return_code=0)
    assert provider.exec_calls[0] == {
        "handle": handle,
        "command": "pytest -q",
        "cwd": "/repo",
        "env": None,
        "timeout_s": 60,
        "user": "agent",
    }
    assert await sandbox.status() == SandboxStatus.RUNNING
    assert await sandbox.endpoint(8000) == SandboxEndpoint(
        endpoint="http://127.0.0.1:8000",
        headers={"x-route": "fake"},
    )
    assert provider.endpoint_calls == [(handle, 8000)]

    source_path = tmp_path / "source.txt"
    target_path = tmp_path / "nested" / "target.txt"
    source_path.write_text("local", encoding="utf-8")
    await sandbox.upload(source_path, "/remote/source.txt")
    await sandbox.download("/remote/source.txt", target_path)
    assert provider.upload_calls[1] == (handle, source_path, "/remote/source.txt")
    assert provider.download_calls == [(handle, "/remote/source.txt", target_path)]
    assert target_path.read_bytes() == b"downloaded"

    raw_before_resume = handle.raw
    await sandbox.pause()
    await sandbox.resume()
    assert provider.pause_calls == [handle]
    assert provider.resume_calls == [handle]
    await sandbox.exec("after resume")
    assert provider.exec_calls[-1]["handle"] is handle
    assert handle.raw["resumed_from"] is raw_before_resume

    await sandbox.stop()
    await sandbox.stop()
    assert provider.closed[-1] == handle
    assert await sandbox.status() == SandboxStatus.STOPPED
    assert provider.aclosed is True

    context_provider = FakeSandboxProvider()
    async with AsyncSandbox(context_provider) as context_sandbox:
        await context_sandbox.start(SandboxSpec(image="image:tag"))
        context_handle = context_provider.created_handles[0]
    assert context_provider.closed[-1] == context_handle


def test_async_sandbox_initial_file_error_paths() -> None:
    asyncio.run(_assert_async_sandbox_initial_file_error_paths())


async def _assert_async_sandbox_initial_file_error_paths() -> None:
    failing_provider = FailingUploadProvider()
    failing_sandbox = AsyncSandbox(failing_provider)
    with pytest.raises(RuntimeError, match="upload failed"):
        await failing_sandbox.start(SandboxSpec(image="image:tag", files={"/tmp/bootstrap.txt": "hello"}))
    assert failing_provider.closed == [
        (
            SandboxHandle(
                sandbox_id="fake-1",
                provider_name="fake",
                raw={"spec": SandboxSpec(image="image:tag", files={"/tmp/bootstrap.txt": "hello"})},
            )
        )
    ]

    unstarted = AsyncSandbox(FakeSandboxProvider())
    with pytest.raises(RuntimeError, match="not been started"):
        await unstarted.exec("pwd")

    started = AsyncSandbox(FakeSandboxProvider())
    await started.start(SandboxSpec(image="image:tag"))
    with pytest.raises(RuntimeError, match="already started"):
        await started.start(SandboxSpec(image="image:tag"))
    await started.stop()
    with pytest.raises(RuntimeError, match="has been stopped"):
        await started.start(SandboxSpec(image="image:tag"))


@pytest.mark.parametrize("timeout", [30, None])
async def test_background_services_uses_ordinary_exec_without_provider_override(timeout: int | None) -> None:
    provider = FakeSandboxProvider()
    sandbox = AsyncSandbox(provider)
    await sandbox.start(SandboxSpec(image="image:tag", workdir="/work"))
    await sandbox.exec(
        "bash solve.sh", env={"KEY": "value"}, user="root", timeout_s=timeout, preserve_background_services=True
    )
    [call] = provider.exec_calls
    assert call["command"] == "bash solve.sh"
    assert call["cwd"] == "/work"
    assert call["timeout_s"] == timeout
    assert call["env"] == {"KEY": "value"}
    assert call["user"] == "root"


async def test_service_preserving_exec_supports_original_provider_signature():
    class LegacyProvider(FakeSandboxProvider):
        async def exec_with_background_services(self, handle, command, *, cwd=None, timeout_s=None):
            await super().exec(handle, command, cwd=cwd, timeout_s=timeout_s)
            return SandboxExecResult(stdout="preserved", stderr=None, return_code=0)

    provider = LegacyProvider()
    async with AsyncSandbox(provider) as sandbox:
        await sandbox.start(SandboxSpec(image="image:tag", workdir="/work"))
        result = await sandbox.exec("bash solve.sh", timeout_s=None, preserve_background_services=True)
    assert result.stdout == "preserved"
    [call] = provider.exec_calls
    assert call["command"] == "bash solve.sh" and call["cwd"] == "/work"
    assert call["timeout_s"] is None


@pytest.mark.parametrize(
    "overrides, named",
    [
        ({"env": {"DEBIAN_FRONTEND": "noninteractive"}}, "env"),
        ({"user": "root"}, "user"),
        ({"env": {}, "user": 1000}, "env or user"),
    ],
)
async def test_service_preserving_exec_names_the_legacy_provider_that_cannot_take_an_override(overrides, named):
    """The oracle always passes ``env``; a provider still on the cwd/timeout_s signature must say so by name."""

    class LegacyProvider(FakeSandboxProvider):
        async def exec_with_background_services(self, handle, command, *, cwd=None, timeout_s=None):
            return SandboxExecResult(stdout="preserved", stderr=None, return_code=0)

    provider = LegacyProvider()
    async with AsyncSandbox(provider) as sandbox:
        await sandbox.start(SandboxSpec(image="image:tag", workdir="/work"))
        with pytest.raises(TypeError, match=rf"LegacyProvider\.exec_with_background_services does not accept {named}"):
            await sandbox.exec("bash solve.sh", preserve_background_services=True, **overrides)
    assert provider.exec_calls == []


async def test_service_preserving_exec_forwards_overrides_to_a_keyword_catching_provider():
    class CatchAllProvider(FakeSandboxProvider):
        async def exec_with_background_services(self, handle, command, **kwargs):
            await super().exec(handle, command, **kwargs)
            return SandboxExecResult(stdout="preserved", stderr=None, return_code=0)

    provider = CatchAllProvider()
    async with AsyncSandbox(provider) as sandbox:
        await sandbox.start(SandboxSpec(image="image:tag", workdir="/work"))
        result = await sandbox.exec(
            "bash solve.sh", env={"KEY": "value"}, user="root", preserve_background_services=True
        )
    assert result.stdout == "preserved"
    [call] = provider.exec_calls
    assert call["env"] == {"KEY": "value"} and call["user"] == "root" and call["cwd"] == "/work"


class ServicePreservingSandboxProvider(FakeSandboxProvider):
    async def exec_with_background_services(self, handle, command, *, cwd=None, env=None, timeout_s=None, user=None):
        await super().exec(handle, command, cwd=cwd, env=env, timeout_s=timeout_s, user=user)
        return SandboxExecResult(stdout="service-preserving execution", stderr=None, return_code=0)


@pytest.mark.parametrize("telemetry", [False, True])
@pytest.mark.parametrize("preserve", [False, True])
async def test_exec_selects_service_preserving_execution_only_when_requested(monkeypatch, telemetry, preserve):
    monkeypatch.setattr("nemo_gym.sandbox.api.is_span_group_enabled", lambda _: telemetry)
    provider = ServicePreservingSandboxProvider()
    async with AsyncSandbox(provider) as sandbox:
        await sandbox.start(SandboxSpec(image="image:tag", workdir="/work"))
        result = await sandbox.exec("bash solve.sh", timeout_s=None, preserve_background_services=preserve)
    assert result.stdout == ("service-preserving execution" if preserve else "ok")
    assert provider.exec_calls[0]["cwd"] == "/work"
    assert provider.exec_calls[0]["timeout_s"] is None


@pytest.mark.parametrize(
    "overrides", [{"env": {"KEY": "value"}}, {"user": "root"}, {"env": {"KEY": "value"}, "user": 1000}]
)
async def test_service_preserving_exec_passes_command_overrides(overrides):
    provider = ServicePreservingSandboxProvider()
    async with AsyncSandbox(provider) as sandbox:
        await sandbox.start(SandboxSpec(image="image:tag"))
        result = await sandbox.exec("bash solve.sh", preserve_background_services=True, **overrides)
    assert result.stdout == "service-preserving execution"
    [call] = provider.exec_calls
    for key, value in overrides.items():
        assert call[key] == value


def test_sync_exec_can_preserve_background_services():
    with Sandbox(ServicePreservingSandboxProvider()) as sandbox:
        sandbox.start(SandboxSpec(image="image:tag"))
        result = sandbox.exec("bash solve.sh", preserve_background_services=True)
    assert result.stdout == "service-preserving execution"


class ArgvSandboxProvider(ServicePreservingSandboxProvider):
    """A provider with ``SupportsSandboxExecArgv``; ``takes_argv`` is its ``exec_takes_argv()`` answer."""

    def __init__(self, takes_argv: bool = True) -> None:
        super().__init__()
        self.takes_argv = takes_argv

    def exec_takes_argv(self) -> bool:
        return self.takes_argv


@pytest.mark.parametrize("telemetry", [False, True])
async def test_exec_hands_an_argument_list_to_a_provider_that_takes_one(monkeypatch, telemetry):
    monkeypatch.setattr("nemo_gym.sandbox.api.is_span_group_or_metrics_active", lambda _: telemetry)
    provider = ArgvSandboxProvider()
    assert isinstance(provider, SupportsSandboxExecArgv)
    async with AsyncSandbox(provider) as sandbox:
        await sandbox.start(SandboxSpec(image="image:tag", workdir="/work", user=1000))
        await sandbox.exec(("printf", "%s", "a;b $HOME"), env={"KEY": "value"}, timeout_s=5)
        await sandbox.exec("printf %s $HOME", user="root")

    argv_call, shell_call = provider.exec_calls
    # A tuple arrives as the list a provider passes on, with the same defaults as shell text.
    assert argv_call["command"] == ["printf", "%s", "a;b $HOME"] and type(argv_call["command"]) is list
    assert (argv_call["cwd"], argv_call["env"], argv_call["timeout_s"], argv_call["user"]) == (
        "/work",
        {"KEY": "value"},
        5,
        1000,
    )
    assert shell_call["command"] == "printf %s $HOME" and shell_call["user"] == "root"


def test_sync_exec_hands_an_argument_list_to_the_provider():
    provider = ArgvSandboxProvider()
    with Sandbox(provider) as sandbox:
        sandbox.start(SandboxSpec(image="image:tag"))
        sandbox.exec(["true"])
    assert provider.exec_calls[0]["command"] == ["true"]


@pytest.mark.parametrize("takes_argv", [None, False])
async def test_exec_refuses_an_argument_list_for_a_provider_without_argv_before_running_it(takes_argv):
    # None: the provider lacks SupportsSandboxExecArgv; False: it has it and answers no.
    provider = FakeSandboxProvider() if takes_argv is None else ArgvSandboxProvider(takes_argv=takes_argv)
    async with AsyncSandbox(provider) as sandbox:
        await sandbox.start(SandboxSpec(image="image:tag"))
        with pytest.raises(SandboxExecArgvUnsupportedError, match="cannot run an argument list without a shell"):
            await sandbox.exec(["true"])
        # The list is not joined into shell text for the provider instead.
        assert provider.exec_calls == []
        await sandbox.exec("true")
    assert [call["command"] for call in provider.exec_calls] == ["true"]
    # Callers that catch the generic capability error keep working.
    assert issubclass(SandboxExecArgvUnsupportedError, NotImplementedError)


@pytest.mark.parametrize(
    "command, error, message",
    [
        ([], ValueError, "empty argument list"),
        (["printf", 1], TypeError, "items must be strings, got int"),
        (["printf", "secret\0value"], ValueError, "must not contain NUL"),
        (["", "arg"], ValueError, "must start with a program name"),
        (b"true", TypeError, "items must be strings, got int"),
        (iter(["true"]), TypeError, "shell text or a sequence of strings"),
    ],
)
async def test_exec_refuses_an_invalid_argument_list_before_running_it(command, error, message):
    provider = ArgvSandboxProvider()
    async with AsyncSandbox(provider) as sandbox:
        await sandbox.start(SandboxSpec(image="image:tag"))
        with pytest.raises(error, match=message) as caught:
            await sandbox.exec(command)
    assert provider.exec_calls == []
    # The message names no item: commands carry task content and secrets.
    assert "secret" not in str(caught.value)


async def test_exec_refuses_an_argument_list_that_would_preserve_background_services():
    provider = ArgvSandboxProvider()
    async with AsyncSandbox(provider) as sandbox:
        await sandbox.start(SandboxSpec(image="image:tag"))
        with pytest.raises(ValueError, match="preserve_background_services takes shell text"):
            await sandbox.exec(["python3", "-m", "http.server"], preserve_background_services=True)
    assert provider.exec_calls == []


@pytest.mark.parametrize("name", ["docker", "apptainer", "local", "opensandbox"])
def test_providers_that_run_an_argument_list_declare_it(name: str) -> None:
    assert hasattr(get_provider_class(name), "exec_takes_argv")


@pytest.mark.parametrize("name", ["bwrap", "daytona", "e2b", "ecs_fargate", "enroot", "openshell"])
async def test_providers_without_argv_refuse_an_argument_list_before_running_anything(name: str) -> None:
    """Called directly, past ``AsyncSandbox``, such a provider raises first: a stand-in ``self`` with only a name
    and a handle with nothing in it would fail on any other step."""
    provider_class = get_provider_class(name)
    assert not hasattr(provider_class, "exec_takes_argv")
    stand_in = SimpleNamespace(name=name)
    handle = SandboxHandle(sandbox_id="sandbox-1", provider_name=name, raw=None)
    with pytest.raises(
        SandboxExecArgvUnsupportedError, match=f"Sandbox provider '{name}' cannot run an argument list"
    ):
        await provider_class.exec(stand_in, handle, ["true"])


async def test_start_with_setup_stops_the_sandbox_when_setup_fails() -> None:
    provider = FakeSandboxProvider()
    sandbox = AsyncSandbox(provider)

    async def failing_setup(started: AsyncSandbox) -> None:
        assert started is sandbox
        await started.exec("apt-get update")
        raise RuntimeError("setup command failed")

    with pytest.raises(RuntimeError, match="setup command failed"):
        await sandbox.start_with_setup(SandboxSpec(image="image:tag"), failing_setup)

    handle = provider.created_handles[0]
    assert provider.exec_calls[0]["command"] == "apt-get update"
    assert provider.closed == [handle]
    assert await sandbox.status() == SandboxStatus.STOPPED


async def test_start_with_setup_returns_the_started_sandbox_on_success() -> None:
    provider = FakeSandboxProvider()
    sandbox = AsyncSandbox(provider)

    async def setup(started: AsyncSandbox) -> None:
        await started.exec("apt-get update")

    result = await sandbox.start_with_setup(SandboxSpec(image="image:tag"), setup)

    assert result is sandbox
    assert provider.exec_calls[0]["command"] == "apt-get update"
    assert provider.closed == []
    assert await sandbox.status() == SandboxStatus.RUNNING


def test_async_sandbox_requires_spec_and_reports_unknown_status() -> None:
    asyncio.run(_assert_async_sandbox_requires_spec_and_reports_unknown_status())


async def _assert_async_sandbox_requires_spec_and_reports_unknown_status() -> None:
    sandbox = AsyncSandbox(FakeSandboxProvider())
    assert await sandbox.status() == SandboxStatus.UNKNOWN
    with pytest.raises(ValueError, match="requires a SandboxSpec"):
        await sandbox.start()

    plain = AsyncSandbox(PlainSandboxProvider())
    await plain.start(SandboxSpec(image="image:tag", ports=[8000]))
    with pytest.raises(NotImplementedError, match="does not support service endpoints"):
        await plain.endpoint(8000)
    with pytest.raises(ValueError, match="was not declared"):
        await plain.endpoint(9000)
    with pytest.raises(ValueError, match="between 1 and 65535"):
        await plain.endpoint(0)
    with pytest.raises(NotImplementedError, match="does not support pause/resume"):
        await plain.pause()
    with pytest.raises(NotImplementedError, match="does not support pause/resume"):
        await plain.resume()
    await plain.stop()


def test_plugin_distributions_names_each_distribution_once(monkeypatch) -> None:
    eps = [
        SimpleNamespace(name="a", dist=SimpleNamespace(name="plugin-b")),
        SimpleNamespace(name="b", dist=SimpleNamespace(name="plugin-b")),
        SimpleNamespace(name="c", dist=SimpleNamespace(name="plugin-a")),
        SimpleNamespace(name="d", dist=None),
    ]
    monkeypatch.setattr(provider_registry, "entry_points", lambda group: eps)
    assert provider_registry.plugin_distributions() == ["plugin-a", "plugin-b"]


def test_rewrite_image_validation() -> None:
    assert rewrite_image(None, []) is None
    assert rewrite_image("image:tag", [{"from": "other/", "to": "mirror/"}]) == "image:tag"


def test_sandbox_resources_validation() -> None:
    spec = SandboxSpec(resources={"cpu": "0.5", "memory_mib": "4096", "disk_gib": "8"}, ports=[8000, "9222"])
    assert spec.resources == SandboxResources(cpu=0.5, memory_mib=4096, disk_gib=8)
    assert spec.ports == (8000, 9222)

    with pytest.raises(ValueError, match="Unknown sandbox resource keys"):
        SandboxSpec(resources={"memory": "4Gi"})
    with pytest.raises(ValueError, match="Duplicate sandbox TCP port"):
        SandboxSpec(ports=[8000, 8000])
    with pytest.raises(ValueError, match="between 1 and 65535"):
        SandboxSpec(ports=[65536])
    with pytest.raises(ValueError, match="Invalid sandbox TCP port"):
        SandboxSpec(ports=[8000.5])
    with pytest.raises(ValueError, match="absolute URL"):
        SandboxEndpoint(endpoint="/relative/path")


def test_sandbox_optional_provider_capabilities_are_structural() -> None:
    capable = FakeSandboxProvider()
    plain = PlainSandboxProvider()
    assert isinstance(capable, SupportsSandboxEndpoint)
    assert isinstance(capable, SupportsSandboxPauseResume)
    assert not isinstance(plain, SupportsSandboxEndpoint)
    assert not isinstance(plain, SupportsSandboxPauseResume)


def test_sandbox_spec_keeps_legacy_positional_provider_options() -> None:
    provider_options = {"legacy": True}
    spec = SandboxSpec(
        "image:tag",
        60,
        30,
        "/workspace",
        {},
        {},
        {},
        SandboxResources(cpu=1),
        ["/bin/sh"],
        provider_options,
    )

    assert spec.provider_options == provider_options
    assert spec.ports == ()


def test_provider_registry_validation_and_listing(monkeypatch: pytest.MonkeyPatch) -> None:
    provider_name = f"fake-{uuid4().hex}"
    register_provider(provider_name, FakeSandboxProvider)

    assert get_provider_class("opensandbox").__name__ == "OpenSandboxProvider"
    assert get_provider_class(provider_name) is FakeSandboxProvider
    assert "opensandbox" in list_providers()
    assert provider_name in list_providers()
    with pytest.raises(ValueError, match="must be non-empty"):
        register_provider("", FakeSandboxProvider)
    with pytest.raises(ValueError, match="already registered"):
        register_provider(provider_name, FakeSandboxProvider)
    with pytest.raises(ValueError, match="already registered"):
        register_provider("opensandbox", FakeSandboxProvider)
    register_provider(provider_name, FakeSandboxProvider, override=True)
    with pytest.raises(ValueError, match="Unknown sandbox provider"):
        get_provider_class(f"missing-{uuid4().hex}")

    builtin_name = f"builtin-{uuid4().hex}"
    monkeypatch.setitem(provider_registry._BUILTIN_PROVIDER_LOADERS, builtin_name, lambda: FakeSandboxProvider)
    assert get_provider_class(builtin_name) is FakeSandboxProvider
    register_provider(builtin_name, PlainSandboxProvider, override=True)
    assert get_provider_class(builtin_name) is PlainSandboxProvider
    assert builtin_name in list_providers()


def _fake_entry_point(name: str, provider: type, dist_name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name, load=lambda: provider, dist=SimpleNamespace(name=dist_name))


def test_provider_entry_point_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    ep_name = f"ep-{uuid4().hex}"

    class EntryPointProvider(FakeSandboxProvider):
        pass

    def fake_entry_points(*, group: str) -> list[SimpleNamespace]:
        assert group == provider_registry.ENTRY_POINT_GROUP
        return [_fake_entry_point(ep_name, EntryPointProvider, "pkg-a")]

    monkeypatch.setattr(provider_registry, "entry_points", fake_entry_points)
    monkeypatch.setattr(provider_registry, "_ENTRY_POINT_LOADERS", None)

    assert ep_name in list_providers()
    assert get_provider_class(ep_name) is EntryPointProvider


def test_provider_entry_point_collisions(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    class EntryPointProvider(FakeSandboxProvider):
        pass

    # Two distributions publishing the same name raise, naming both packages.
    dup_name = f"ep-{uuid4().hex}"
    monkeypatch.setattr(provider_registry, "_ENTRY_POINT_LOADERS", None)
    monkeypatch.setattr(
        provider_registry,
        "entry_points",
        lambda *, group: [
            _fake_entry_point(dup_name, EntryPointProvider, "pkg-a"),
            _fake_entry_point(dup_name, EntryPointProvider, "pkg-b"),
        ],
    )
    with pytest.raises(ValueError, match=r"Duplicate sandbox provider entry point.*pkg-a.*pkg-b"):
        list_providers()

    # An entry point shadowed by a built-in is warned (at discovery) and ignored.
    monkeypatch.setattr(provider_registry, "_ENTRY_POINT_LOADERS", None)
    monkeypatch.setattr(
        provider_registry,
        "entry_points",
        lambda *, group: [_fake_entry_point("opensandbox", EntryPointProvider, "pkg-a")],
    )
    with caplog.at_level("WARNING", logger=provider_registry.__name__):
        list_providers()
    assert any("shadowed" in message for message in caplog.messages)
    # Built-in still wins on lookup.
    assert get_provider_class("opensandbox").__name__ == "OpenSandboxProvider"


def test_create_provider_validation_and_constructor_cleanup() -> None:
    provider_name = f"fake-{uuid4().hex}"
    register_provider(provider_name, FakeSandboxProvider)
    provider = create_provider({provider_name: None})
    assert isinstance(provider, FakeSandboxProvider)
    assert provider.marker == "default"

    with pytest.raises(ValueError, match="exactly one provider name"):
        create_provider({})
    with pytest.raises(ValueError, match="non-empty string"):
        create_provider({"": {}})
    with pytest.raises(TypeError, match="must be a mapping"):
        create_provider({provider_name: "not-a-mapping"})

    class FailingProvider(FakeSandboxProvider):
        def __init__(self) -> None:
            raise RuntimeError("provider constructor failed")

    failing_provider_name = f"failing-{uuid4().hex}"
    register_provider(failing_provider_name, FailingProvider)
    with pytest.raises(RuntimeError, match="provider constructor failed"):
        Sandbox({failing_provider_name: {}})


def test_resolve_provider_config_named_reference() -> None:
    global_config = {
        "policy_model_name": "test_model",
        "sandbox_main": {"opensandbox": {"connection": {"domain": "sandbox.example"}}},
    }

    resolved = resolve_provider_config("sandbox_main", global_config)
    assert resolved == {"opensandbox": {"connection": {"domain": "sandbox.example"}}}

    # An OmegaConf DictConfig block resolves to a plain dict.
    from omegaconf import OmegaConf

    omega_config = OmegaConf.create(global_config)
    resolved_from_omega = resolve_provider_config("sandbox_main", omega_config)
    assert resolved_from_omega == {"opensandbox": {"connection": {"domain": "sandbox.example"}}}
    assert isinstance(resolved_from_omega["opensandbox"], dict)


def test_resolve_provider_config_inline_mapping() -> None:
    inline = {"opensandbox": {"connection": {}}}
    assert resolve_provider_config(inline) == inline
    # The result is a fresh dict, not the same object.
    assert resolve_provider_config(inline) is not inline


def test_resolve_provider_config_errors() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        resolve_provider_config("", {})

    with pytest.raises(ValueError, match="is not defined in the merged config"):
        resolve_provider_config("missing", {"sandbox_main": {"opensandbox": {}}})

    # Error lists available single-key sandbox blocks as candidates.
    with pytest.raises(ValueError, match="'sandbox_main'"):
        resolve_provider_config("missing", {"sandbox_main": {"opensandbox": {}}})

    with pytest.raises(TypeError, match="must be a name reference"):
        resolve_provider_config(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="exactly one provider key"):
        resolve_provider_config({"opensandbox": {}, "extra": {}})

    with pytest.raises(ValueError, match="exactly one provider key"):
        resolve_provider_config("sandbox_main", {"sandbox_main": {}})


def test_resolve_provider_metadata() -> None:
    block = {
        "opensandbox": {"connection": {"domain": "sandbox.example"}},
        "default_metadata": {"sandbox-api": "opensandbox-sdk"},
    }

    # default_metadata is excluded from the provider config and read separately.
    assert resolve_provider_config(block) == {"opensandbox": {"connection": {"domain": "sandbox.example"}}}
    assert resolve_provider_metadata(block) == {"sandbox-api": "opensandbox-sdk"}

    # A named reference works the same way.
    global_config = {"sandbox": block}
    assert resolve_provider_metadata("sandbox", global_config) == {"sandbox-api": "opensandbox-sdk"}

    # No default_metadata key -> empty dict.
    assert resolve_provider_metadata({"opensandbox": {}}) == {}

    with pytest.raises(ValueError, match="must be a mapping"):
        resolve_provider_metadata({"opensandbox": {}, "default_metadata": "not-a-mapping"})


def test_resolve_provider_volume_sources() -> None:
    from nemo_gym.sandbox.config import resolve_provider_volume_sources

    block = {
        "opensandbox": {"shared_storage": {"host_path": "/mnt/shared"}},
        "volume_sources": {"pgdata": "datasets/pgdata", "/var/lib/models": "models"},
    }

    # volume_sources is a reserved key: excluded from the provider config and read separately.
    assert resolve_provider_config(block) == {"opensandbox": {"shared_storage": {"host_path": "/mnt/shared"}}}
    assert resolve_provider_volume_sources(block) == {"pgdata": "datasets/pgdata", "/var/lib/models": "models"}
    assert resolve_provider_volume_sources("sandbox", {"sandbox": block}) == block["volume_sources"]

    # No key -> empty dict; both reserved keys may coexist.
    assert resolve_provider_volume_sources({"opensandbox": {}}) == {}
    assert resolve_provider_config({**block, "default_metadata": {"a": "b"}}) == resolve_provider_config(block)

    with pytest.raises(ValueError, match="must be a mapping"):
        resolve_provider_volume_sources({"opensandbox": {}, "volume_sources": ["pgdata"]})
    with pytest.raises(ValueError, match="non-empty shared-storage paths"):
        resolve_provider_volume_sources({"opensandbox": {}, "volume_sources": {"pgdata": ""}})
    with pytest.raises(ValueError, match="non-empty shared-storage paths"):
        resolve_provider_volume_sources({"opensandbox": {}, "volume_sources": {"pgdata": {"path": "x"}}})


def test_async_sandbox_start_uploads_spec_files_byte_for_byte() -> None:
    class RecordingProvider(TransferOnlySandboxProvider):
        def __init__(self) -> None:
            super().__init__()
            self.uploaded: dict[str, bytes] = {}

        async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
            self.uploaded[target_path] = source_path.read_bytes()

    png = b"\x89PNG\r\n\x1a\n\x00\xff\xfe"
    provider = RecordingProvider()
    files = {"/remote/image.png": png, "/remote/note.txt": "héllo"}
    asyncio.run(AsyncSandbox(provider).start(SandboxSpec(image="image:tag", files=files)))
    assert provider.uploaded == {"/remote/image.png": png, "/remote/note.txt": "héllo".encode()}


def test_async_sandbox_transfer_fallback_and_unknown_status(tmp_path: Path) -> None:
    asyncio.run(_assert_async_sandbox_transfer_fallback_and_unknown_status(tmp_path))


async def _assert_async_sandbox_transfer_fallback_and_unknown_status(tmp_path: Path) -> None:
    transfer_provider = TransferOnlySandboxProvider()
    transfer_sandbox = AsyncSandbox(transfer_provider)
    await transfer_sandbox.start(SandboxSpec(image="image:tag", files={"/remote/inline.txt": "fallback"}))
    transfer_handle = transfer_provider.created_handles[0]
    assert transfer_provider.upload_calls[0][0] == transfer_handle
    assert transfer_provider.upload_calls[0][2] == "/remote/inline.txt"
    source_path = tmp_path / "source.txt"
    target_path = tmp_path / "target.txt"
    source_path.write_text("local", encoding="utf-8")
    await transfer_sandbox.upload(source_path, "/remote/source.txt")
    await transfer_sandbox.download("/remote/inline.txt", target_path)
    assert transfer_provider.upload_calls[1] == (transfer_handle, source_path, "/remote/source.txt")
    assert transfer_provider.download_calls == [(transfer_handle, "/remote/inline.txt", target_path)]
    assert target_path.read_bytes() == b"fallback"

    plain_provider = PlainSandboxProvider()
    plain_sandbox = AsyncSandbox(plain_provider)
    await plain_sandbox.start(SandboxSpec(image="image:tag"))
    assert await plain_sandbox.status() == SandboxStatus.UNKNOWN


def test_sync_sandbox_facade_uses_public_provider_api(tmp_path: Path) -> None:
    provider_name = f"fake-{uuid4().hex}"
    register_provider(provider_name, FakeSandboxProvider)

    with Sandbox({provider_name: {"marker": "configured"}}) as sandbox:
        sandbox.start(
            SandboxSpec(
                image="image:tag",
                metadata={"suite": "unit"},
                workdir="/repo",
                files={"/tmp/bootstrap.txt": "hello"},
            ),
        )

        provider = FakeSandboxProvider.last_instance
        assert provider is not None
        handle = provider.created_handles[0]
        assert provider.marker == "configured"
        assert provider.created_specs[0].image == "image:tag"
        assert provider.created_specs[0].metadata == {"suite": "unit"}
        assert provider.upload_calls[0][0] == handle
        assert provider.upload_calls[0][2] == "/tmp/bootstrap.txt"

        result = sandbox.exec("pytest -q", timeout_s=60, user="agent")
        assert result == SandboxExecResult(stdout="ok", stderr=None, return_code=0)
        assert provider.exec_calls[0] == {
            "handle": handle,
            "command": "pytest -q",
            "cwd": "/repo",
            "env": None,
            "timeout_s": 60,
            "user": "agent",
        }
        assert sandbox.status() == SandboxStatus.RUNNING

        upload_path = tmp_path / "sync-upload.txt"
        upload_path.write_text("sync", encoding="utf-8")
        download_path = tmp_path / "sync-download.txt"
        sandbox.upload(upload_path, "/tmp/sync-upload.txt")
        sandbox.download("/tmp/sync-download.txt", download_path)
        assert download_path.read_bytes() == b"downloaded"
        sandbox.pause()
        sandbox.resume()
        assert provider.pause_calls == [handle]
        assert provider.resume_calls == [handle]
        sandbox.stop()
        assert provider.closed[-1] == handle
        assert sandbox.status() == SandboxStatus.STOPPED
        assert provider.aclosed is True
        try:
            sandbox.exec("pwd")
        except RuntimeError as e:
            assert "sync loop is closed" in str(e)
        else:
            raise AssertionError("expected closed sync sandbox to reject further calls")


class FakeSnapshotSandboxProvider(FakeSandboxProvider):
    def __init__(self, marker: str = "default") -> None:
        super().__init__(marker)
        self.snapshot_calls: list[tuple[SandboxHandle, str | None]] = []
        self.restored: list[tuple[str, SandboxSpec]] = []

    async def snapshot(self, handle: SandboxHandle, *, name: str | None = None) -> str:
        self.snapshot_calls.append((handle, name))
        return f"snap-{len(self.snapshot_calls)}"

    async def wait_snapshot_ready(self, snapshot_id: str) -> None:
        return None

    async def delete_snapshot(self, snapshot_id: str) -> None:
        return None

    async def list_snapshots(self, prefix: str) -> list[Any]:
        return []

    async def create_from_snapshot(self, snapshot_id: str, spec: SandboxSpec) -> SandboxHandle:
        self.restored.append((snapshot_id, spec))
        return await self.create(spec)


def test_sync_sandbox_facade_snapshots_and_starts_from_a_snapshot() -> None:
    provider_name = f"fake-snapshot-{uuid4().hex}"
    register_provider(provider_name, FakeSnapshotSandboxProvider)
    spec = SandboxSpec(image="image:tag")

    with Sandbox({provider_name: {}}) as source:
        source.start(spec)
        provider = FakeSandboxProvider.last_instance
        assert source.snapshot(name="group-a") == "snap-1"
        assert provider.snapshot_calls == [(provider.created_handles[0], "group-a")]
    with Sandbox({provider_name: {}}) as restored:
        restored.start(spec, snapshot_id="snap-1")
        assert FakeSandboxProvider.last_instance.restored == [("snap-1", spec)]


def test_sync_loop_runner_close_is_idempotent() -> None:
    runner = _AsyncLoopRunner()
    runner.close()
    runner.close()


def test_sync_loop_runner_times_out_waits_and_skips_running_loop_close() -> None:
    runner = _AsyncLoopRunner(wait_timeout_s=0.01, close_timeout_s=0.01)
    release = threading.Event()

    try:
        with pytest.raises(TimeoutError, match="timed out waiting for the sync loop"):
            runner.call("blocked", release.wait)

        runner.close()
        assert runner._thread.is_alive()
    finally:
        release.set()
        runner._thread.join(timeout=1)
        if not runner._loop.is_closed():
            runner._loop.close()


def test_sync_loop_runner_times_out_async_operations() -> None:
    runner = _AsyncLoopRunner(wait_timeout_s=0.01)
    cancelled = threading.Event()

    async def never_finishes() -> None:
        try:
            await asyncio.get_running_loop().create_future()
        finally:
            cancelled.set()

    try:
        with pytest.raises(TimeoutError, match="timed out waiting for the sync loop"):
            runner.run("blocked", never_finishes)
        assert cancelled.wait(timeout=1)
    finally:
        runner.close()


def test_sync_loop_runner_keeps_a_timeout_raised_by_the_operation() -> None:
    # On Python 3.11+ the wait's FutureTimeoutError is the builtin TimeoutError, so an
    # operation's own TimeoutError must not be reported as a sync-loop wait timeout.
    runner = _AsyncLoopRunner()

    async def provider_timeout() -> None:
        raise TimeoutError("e2b command did not complete")

    def call_timeout() -> None:
        raise TimeoutError("e2b command did not complete")

    try:
        with pytest.raises(TimeoutError, match="^e2b command did not complete$"):
            runner.run("exec", provider_timeout)
        with pytest.raises(TimeoutError, match="^e2b command did not complete$"):
            runner.call("exec", call_timeout)
    finally:
        runner.close()


def test_sync_sandbox_file_operations(tmp_path: Path) -> None:
    provider = FakeSandboxProvider()
    with Sandbox(provider) as sandbox:
        sandbox.start(SandboxSpec(image="image:tag"))
        handle = provider.created_handles[0]
        source_path = tmp_path / "source.txt"
        target_path = tmp_path / "target.txt"
        source_path.write_text("local", encoding="utf-8")
        sandbox.upload(source_path, "/remote/source.txt")
        sandbox.download("/remote/source.txt", target_path)

    assert provider.upload_calls == [(handle, source_path, "/remote/source.txt")]
    assert provider.download_calls == [(handle, "/remote/source.txt", target_path)]
    assert target_path.read_bytes() == b"downloaded"


def test_sync_sandbox_facade_rejects_async_context() -> None:
    provider_name = f"fake-{uuid4().hex}"
    register_provider(provider_name, FakeSandboxProvider)

    async def _create_sync_sandbox_in_async_context() -> None:
        Sandbox({provider_name: {}})

    try:
        asyncio.run(_create_sync_sandbox_in_async_context())
    except RuntimeError as e:
        assert "use AsyncSandbox in async code" in str(e)
    else:
        raise AssertionError("expected sync Sandbox to reject async context")


@requires_tenacity
def test_opensandbox_sdk_create_receives_default_image_pull_policy(monkeypatch) -> None:
    asyncio.run(_assert_opensandbox_sdk_create_receives_default_image_pull_policy(monkeypatch))


async def _assert_opensandbox_sdk_create_receives_default_image_pull_policy(monkeypatch) -> None:
    (
        opensandbox_provider_module,
        OpenSandboxProvider,
        IMAGE_PULL_POLICY_EXTENSION_KEY,
        IMAGE_PULL_POLICY_ANNOTATION_EXTENSION_KEY,
    ) = _require_opensandbox_provider()

    class FakeSDKSandbox:
        create_calls: list[dict[str, Any]] = []

        def __init__(self, sandbox_id: str) -> None:
            self.id = sandbox_id

        @classmethod
        async def create(cls, **kwargs: Any) -> "FakeSDKSandbox":
            cls.create_calls.append(kwargs)
            return cls("sdk-sandbox-1")

    monkeypatch.setattr(
        opensandbox_provider_module,
        "_require_opensandbox_sdk",
        lambda: (FakeSDKSandbox, object, object, object, object),
    )

    provider = OpenSandboxProvider(probe={"command": None})
    monkeypatch.setattr(provider, "_connection_config", lambda request_timeout_s=None: object())

    handle = await provider.create(
        SandboxSpec(
            image="image:tag",
            metadata={
                "harbor_instance_id": "swebench::django__django-10880",
                "long": f"bad:{'x' * 80}:",
            },
        )
    )

    assert handle.sandbox_id == "sdk-sandbox-1"
    metadata = FakeSDKSandbox.create_calls[0]["metadata"]
    assert metadata["harbor_instance_id"] == "swebench_django__django-10880"
    assert metadata["long"] == ("bad_" + "x" * 59)
    extensions = FakeSDKSandbox.create_calls[0]["extensions"]
    assert extensions[IMAGE_PULL_POLICY_EXTENSION_KEY] == "IfNotPresent"
    assert extensions[IMAGE_PULL_POLICY_ANNOTATION_EXTENSION_KEY] == "IfNotPresent"


@requires_tenacity
def _opensandbox_create_kwargs(monkeypatch, spec: SandboxSpec, **provider_options: Any) -> dict[str, Any]:
    opensandbox_provider_module, OpenSandboxProvider, _, _ = _require_opensandbox_provider()

    class FakeSDKSandbox:
        create_calls: list[dict[str, Any]] = []

        def __init__(self, sandbox_id: str) -> None:
            self.id = sandbox_id

        @classmethod
        async def create(cls, **kwargs: Any) -> "FakeSDKSandbox":
            cls.create_calls.append(kwargs)
            return cls("sdk-sandbox-1")

    monkeypatch.setattr(
        opensandbox_provider_module,
        "_require_opensandbox_sdk",
        lambda: (FakeSDKSandbox, object, object, object, object),
    )
    provider = OpenSandboxProvider(probe={"command": None})
    monkeypatch.setattr(provider, "_connection_config", lambda request_timeout_s=None: object())
    asyncio.run(provider.create(spec))
    return FakeSDKSandbox.create_calls[0]


def test_opensandbox_create_without_entrypoint_runs_the_keepalive_loop(monkeypatch) -> None:
    from nemo_gym.sandbox.providers.opensandbox.provider import DEFAULT_KEEPALIVE_ENTRYPOINT

    kwargs = _opensandbox_create_kwargs(monkeypatch, SandboxSpec(image="image:tag"))

    assert kwargs["entrypoint"] == list(DEFAULT_KEEPALIVE_ENTRYPOINT)
    assert kwargs["entrypoint"] != ["tail", "-f", "/dev/null"]


def test_opensandbox_create_keeps_an_explicit_entrypoint(monkeypatch) -> None:
    kwargs = _opensandbox_create_kwargs(monkeypatch, SandboxSpec(image="image:tag", entrypoint=["python", "app.py"]))

    assert kwargs["entrypoint"] == ["python", "app.py"]


def test_opensandbox_create_from_a_snapshot_leaves_the_entrypoint_to_the_snapshot(monkeypatch) -> None:
    kwargs = _opensandbox_create_kwargs(monkeypatch, SandboxSpec(provider_options={"snapshot_id": "snapshot-1"}))

    assert "entrypoint" not in kwargs


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads the process table from /proc")
def test_opensandbox_keepalive_survives_killing_a_process_that_matches_tail() -> None:
    """``pkill -9 -f tail`` ended the sandbox with exit 137 while the entrypoint was ``tail -f /dev/null``.

    ``pkill -f`` matches the pattern against each process's full command line, so this applies the same match to the
    keep-alive's own process tree (not to the host's processes) and kills what it finds.
    """
    import signal
    import subprocess
    import time

    import psutil

    from nemo_gym.sandbox.providers.opensandbox.provider import DEFAULT_KEEPALIVE_ENTRYPOINT

    def wait_for(predicate, what: str):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            value = predicate()
            if value:
                return value
            time.sleep(0.05)
        raise AssertionError(f"timed out waiting for {what}")

    def tree(root: psutil.Process) -> list[psutil.Process]:
        return [root, *root.children(recursive=True)]

    def pkill_f(root: psutil.Process, pattern: str) -> list[int]:
        killed = []
        for process in tree(root):
            try:
                if pattern in " ".join(process.cmdline()):
                    process.send_signal(signal.SIGKILL)
                    killed.append(process.pid)
            except psutil.NoSuchProcess:
                pass
        return killed

    entrypoint = subprocess.Popen(list(DEFAULT_KEEPALIVE_ENTRYPOINT), start_new_session=True)
    try:
        root = psutil.Process(entrypoint.pid)
        first_sleep = wait_for(lambda: root.children(), "the loop to start its first sleep")[0]

        assert pkill_f(root, "tail") == []
        assert entrypoint.poll() is None

        first_sleep.kill()
        second_sleep = wait_for(
            lambda: [child for child in root.children() if child.pid != first_sleep.pid], "the loop to restart sleep"
        )[0]
        assert second_sleep.pid != first_sleep.pid
        assert entrypoint.poll() is None

        # The old entrypoint is what the same match used to take down.
        old = subprocess.Popen(["tail", "-f", "/dev/null"], start_new_session=True)
        try:
            assert pkill_f(psutil.Process(old.pid), "tail") == [old.pid]
            assert wait_for(lambda: old.poll() is not None, "tail to die") is True
            assert old.returncode == -signal.SIGKILL
        finally:
            if old.poll() is None:
                old.kill()
            old.wait()
    finally:
        os.killpg(entrypoint.pid, signal.SIGKILL)
        entrypoint.wait()


def test_opensandbox_connect_after_create_preserves_request_timeout(monkeypatch) -> None:
    asyncio.run(_assert_opensandbox_connect_after_create_preserves_request_timeout(monkeypatch))


async def _assert_opensandbox_connect_after_create_preserves_request_timeout(monkeypatch) -> None:
    opensandbox_provider_module, OpenSandboxProvider, *_unused = _require_opensandbox_provider()

    class FakeConnectionConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def with_transport_if_missing(self) -> "FakeConnectionConfig":
            return self

        async def close_transport_if_owned(self) -> None:
            return None

    class FakeSDKSandbox:
        connect_calls: list[dict[str, Any]] = []

        def __init__(self, sandbox_id: str) -> None:
            self.id = sandbox_id

        @classmethod
        async def connect(cls, sandbox_id: str, **kwargs: Any) -> "FakeSDKSandbox":
            cls.connect_calls.append({"sandbox_id": sandbox_id, **kwargs})
            return cls(sandbox_id)

    monkeypatch.setattr(
        opensandbox_provider_module,
        "_require_opensandbox_sdk",
        lambda: (FakeSDKSandbox, FakeConnectionConfig, object, object, object),
    )

    provider = OpenSandboxProvider(
        connection={"domain": "sandbox.example", "protocol": "https", "request_timeout_s": 300},
        create={"connect_attempt_timeout_s": 1},
        probe={"command": None},
    )
    handle = await provider._connect_after_create(
        SandboxHandle(sandbox_id="sdk-sandbox-1", provider_name="opensandbox", raw=None),
        SandboxSpec(image="image:tag", ready_timeout_s=10),
    )

    assert handle.sandbox_id == "sdk-sandbox-1"
    assert isinstance(handle.raw, FakeSDKSandbox)
    connect_call = FakeSDKSandbox.connect_calls[0]
    # This provider does not opt out, so the reconnect health-checks too.
    assert connect_call["skip_health_check"] is False
    connection_kwargs = dict(connect_call["connection_config"].kwargs)
    # Transport identity is asserted in test_opensandbox_provider.py.
    connection_kwargs.pop("transport", None)
    assert connection_kwargs == {
        "domain": "sandbox.example",
        "protocol": "https",
        "request_timeout": timedelta(seconds=300),
    }


@requires_tenacity
def test_opensandbox_create_probe_can_require_stable_successes(monkeypatch) -> None:
    asyncio.run(_assert_opensandbox_create_probe_can_require_stable_successes(monkeypatch))


async def _assert_opensandbox_create_probe_can_require_stable_successes(monkeypatch) -> None:
    _opensandbox_provider_module, OpenSandboxProvider, *_unused = _require_opensandbox_provider()

    provider = OpenSandboxProvider(
        probe={
            "command": "true",
            "expected_stdout": None,
            "stable_count": 3,
            "stable_delay_s": 0,
        },
    )
    calls: list[dict[str, Any]] = []

    async def fake_exec(
        handle: SandboxHandle,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult:
        calls.append(
            {
                "handle": handle,
                "command": command,
                "cwd": cwd,
                "env": env,
                "timeout_s": timeout_s,
                "user": user,
            }
        )
        return SandboxExecResult(stdout="", stderr="", return_code=0)

    monkeypatch.setattr(provider, "_exec", fake_exec)
    handle = SandboxHandle(sandbox_id="sdk-sandbox-0", provider_name="opensandbox", raw=object())

    await provider._verify_created_handle(handle)

    assert [call["command"] for call in calls] == ["true", "true", "true"]
    assert all(call["timeout_s"] == 30 for call in calls)
    assert all(call["user"] is None for call in calls)


@requires_tenacity
def test_opensandbox_create_probe_polls_same_sandbox_after_transient_errors(monkeypatch) -> None:
    asyncio.run(_assert_opensandbox_create_probe_polls_same_sandbox_after_transient_errors(monkeypatch))


async def _assert_opensandbox_create_probe_polls_same_sandbox_after_transient_errors(monkeypatch) -> None:
    _opensandbox_provider_module, OpenSandboxProvider, *_unused = _require_opensandbox_provider()

    provider = OpenSandboxProvider(
        create={"connect_poll_s": 0.01},
        probe={
            "command": "true",
            "expected_stdout": None,
            "timeout_s": 1,
            "deadline_s": 2,
            "stable_count": 2,
            "stable_delay_s": 0,
        },
    )
    attempts = 0
    handles: list[SandboxHandle] = []

    async def fake_exec(
        handle: SandboxHandle,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult:
        del command, cwd, env, timeout_s, user
        nonlocal attempts
        attempts += 1
        handles.append(handle)
        if attempts <= 2:
            raise ConnectionError("direct execd endpoint is not accepting connections yet")
        return SandboxExecResult(stdout="", stderr="", return_code=0)

    monkeypatch.setattr(provider, "_exec", fake_exec)
    handle = SandboxHandle(sandbox_id="sdk-sandbox-0", provider_name="opensandbox", raw=object())

    await provider._verify_created_handle(handle)

    assert attempts == 4
    assert {seen_handle.sandbox_id for seen_handle in handles} == {"sdk-sandbox-0"}


def test_opensandbox_create_probe_failures_are_retryable() -> None:
    (
        opensandbox_provider_module,
        _OpenSandboxProvider,
        *_unused,
    ) = _require_opensandbox_provider()

    error = sandbox_failure(
        operation="create_probe", sandbox_id="sdk-sandbox-0", failure_kind="provider_not_ready", reason="probe failed"
    )

    assert error.boundary.value == "sandbox"
    assert opensandbox_provider_module._is_retryable_create_error(error) is True


def test_opensandbox_create_policy_does_not_guess_from_error_text() -> None:
    opensandbox_provider_module, *_unused = _require_opensandbox_provider()

    error = RuntimeError(
        "Get endpoint for sandbox sdk-sandbox-0 port 44772 failed: "
        "Pod IP is not yet available. The Pod may still be starting."
    )

    assert opensandbox_provider_module._is_retryable_create_error(error) is False


@requires_tenacity
def test_opensandbox_exec_does_not_replay_uncertain_delivery(monkeypatch) -> None:
    asyncio.run(_assert_opensandbox_exec_retries_retryable_sdk_failures(monkeypatch))


async def _assert_opensandbox_exec_retries_retryable_sdk_failures(monkeypatch) -> None:
    opensandbox_provider_module, OpenSandboxProvider, *_unused = _require_opensandbox_provider()

    class FakeRunCommandOpts:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeLog:
        def __init__(self, text: str) -> None:
            self.text = text

    class FakeLogs:
        stdout = [FakeLog("ok")]
        stderr: list[FakeLog] = []

    class FakeExecution:
        logs = FakeLogs()
        error = None
        exit_code = 0

    class FakeCommands:
        def __init__(self) -> None:
            self.calls = 0

        async def run(self, command: str, *, opts: FakeRunCommandOpts, handlers: Any = None) -> FakeExecution:
            del command, opts
            self.calls += 1
            if self.calls <= 2:
                raise ConnectionError("transient connection failure")
            return FakeExecution()

    class FakeRaw:
        def __init__(self) -> None:
            self.commands = FakeCommands()

    monkeypatch.setattr(
        opensandbox_provider_module,
        "_require_opensandbox_sdk",
        lambda: (object, object, FakeRunCommandOpts, object, object),
    )

    provider = OpenSandboxProvider(
        operations={
            "retries": 2,
            "retry_delay_s": 0,
            "retry_max_delay_s": 0,
            "command_retries": 2,
        },
        probe={"command": None},
    )
    raw = FakeRaw()
    handle = SandboxHandle(sandbox_id="sdk-sandbox-1", provider_name="opensandbox", raw=raw)

    with pytest.raises(NgFailureEvent) as caught:
        await provider.exec(handle, "echo hello", timeout_s=30)
    assert caught.value.failure_kind == PROVIDER_UNAVAILABLE
    assert isinstance(caught.value.__cause__, ConnectionError)
    assert raw.commands.calls == 1


@requires_tenacity
def test_opensandbox_command_retries_default_to_disabled(monkeypatch) -> None:
    asyncio.run(_assert_opensandbox_command_retries_default_to_disabled(monkeypatch))


async def _assert_opensandbox_command_retries_default_to_disabled(monkeypatch) -> None:
    opensandbox_provider_module, OpenSandboxProvider, *_unused = _require_opensandbox_provider()

    class FakeRunCommandOpts:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeCommands:
        def __init__(self) -> None:
            self.calls = 0

        async def run(self, command: str, *, opts: FakeRunCommandOpts, handlers: Any = None) -> None:
            del command, opts
            self.calls += 1
            raise ConnectionError("transient connection failure")

    class FakeRaw:
        def __init__(self) -> None:
            self.commands = FakeCommands()

    monkeypatch.setattr(
        opensandbox_provider_module,
        "_require_opensandbox_sdk",
        lambda: (object, object, FakeRunCommandOpts, object, object),
    )

    provider = OpenSandboxProvider(
        operations={
            "retries": 2,
            "retry_delay_s": 0,
            "retry_max_delay_s": 0,
        },
        probe={"command": None},
    )
    raw = FakeRaw()
    handle = SandboxHandle(sandbox_id="sdk-sandbox-1", provider_name="opensandbox", raw=raw)

    try:
        await provider.exec(handle, "echo hello", timeout_s=30)
    except NgFailureEvent as failure:
        assert failure.failure_kind == PROVIDER_UNAVAILABLE
        assert isinstance(failure.__cause__, ConnectionError)
    else:
        raise AssertionError("expected provider.exec to propagate the command failure")

    assert raw.commands.calls == 1


@requires_tenacity
def test_opensandbox_close_timeout_does_not_fail_after_stop() -> None:
    asyncio.run(_assert_opensandbox_close_timeout_does_not_fail_after_stop())


async def _assert_opensandbox_close_timeout_does_not_fail_after_stop() -> None:
    _opensandbox_provider_module, OpenSandboxProvider, *_unused = _require_opensandbox_provider()

    class SlowCloseRaw:
        def __init__(self) -> None:
            self.killed = False

        async def kill(self) -> None:
            self.killed = True

        async def close(self) -> None:
            await asyncio.sleep(60)

    raw = SlowCloseRaw()
    provider = OpenSandboxProvider(
        operations={"close_timeout_s": 0.01},
        probe={"command": None},
    )
    handle = SandboxHandle(sandbox_id="sdk-sandbox-1", provider_name="opensandbox", raw=raw)

    await provider.close(handle)

    assert raw.killed is True


@requires_tenacity
def test_opensandbox_close_propagates_stop_failure() -> None:
    asyncio.run(_assert_opensandbox_close_propagates_stop_failure())


async def _assert_opensandbox_close_propagates_stop_failure() -> None:
    _opensandbox_provider_module, OpenSandboxProvider, *_unused = _require_opensandbox_provider()

    class StopFailureRaw:
        async def kill(self) -> None:
            raise RuntimeError("stop failed")

        async def close(self) -> None:
            return None

    provider = OpenSandboxProvider(
        operations={"close_timeout_s": 0.01},
        probe={"command": None},
    )
    handle = SandboxHandle(sandbox_id="sdk-sandbox-1", provider_name="opensandbox", raw=StopFailureRaw())

    with pytest.raises(NgFailureEvent):
        await provider.close(handle)


def test_mini_swe_sandbox_environment_owns_conda_setup(monkeypatch) -> None:
    provider_name = f"fake-{uuid4().hex}"
    register_provider(provider_name, FakeSandboxProvider)
    monkeypatch.setenv("FORWARDED_KEY", "forwarded-value")

    env = MiniSWESandboxEnvironment(
        image="upstream/image:tag",
        cwd="/testbed",
        provider={provider_name: {"marker": "configured"}},
        spec={
            "image_rewrites": [{"from": "upstream/", "to": "mirror/"}],
            "metadata": {"suite": "unit"},
            "resources": {"cpu": 1},
        },
        env={"STATIC_KEY": "static-value"},
        forward_env=["FORWARDED_KEY"],
        conda_env="testbed",
        activate_conda=True,
        user="agent",
    )

    try:
        assert env.get_template_vars(extra="value")["extra"] == "value"
        serialized = env.serialize()
        assert serialized["info"]["config"]["environment_type"].endswith("MiniSWESandboxEnvironment")
        env.config.activate_conda = False
        assert env._command("echo plain") == "echo plain"
        env.config.activate_conda = True

        provider = FakeSandboxProvider.last_instance
        assert provider is not None
        assert provider.marker == "configured"
        assert provider.created_specs[0].image == "mirror/image:tag"
        assert provider.created_specs[0].env == {
            "FORWARDED_KEY": "forwarded-value",
            "STATIC_KEY": "static-value",
        }
        assert provider.created_specs[0].resources == SandboxResources(cpu=1.0)

        result = env.execute("pytest -q", is_eval=True)
        assert result == {"output": "ok", "returncode": 0, "exception_info": ""}
        exec_call = provider.exec_calls[0]
        assert exec_call["cwd"] == "/testbed"
        assert exec_call["timeout_s"] == 1800
        assert exec_call["user"] == "agent"
        assert "cd /testbed" not in exec_call["command"]
        assert "conda activate testbed" in exec_call["command"]
        assert exec_call["command"].endswith("pytest -q")
    finally:
        env.cleanup()
        env.cleanup()

    assert FakeSandboxProvider.last_instance is not None
    assert FakeSandboxProvider.last_instance.closed[0].sandbox_id == "fake-1"


def test_mini_swe_sandbox_environment_only_uses_explicit_provider_options() -> None:
    provider_name = f"fake-{uuid4().hex}"
    register_provider(provider_name, FakeSandboxProvider)

    env = MiniSWESandboxEnvironment(
        image="image:tag",
        provider={provider_name: {}},
        spec={
            "provider_options": {
                "platform": {"os": "linux", "arch": "amd64"},
                "snapshot_id": "snapshot-1",
            },
            "platform": {"os": "ignored", "arch": "ignored"},
            "extensions": {"imagePullPolicy": "Never"},
            "snapshot_id": "ignored-snapshot",
            "skip_health_check": True,
            "volumes": [{"name": "ignored"}],
        },
    )

    try:
        provider = FakeSandboxProvider.last_instance
        assert provider is not None
        assert provider.created_specs[0].provider_options == {
            "platform": {"os": "linux", "arch": "amd64"},
            "snapshot_id": "snapshot-1",
        }
    finally:
        env.cleanup()


def test_mini_swe_sandbox_environment_validation_and_context_manager() -> None:
    with pytest.raises(ValueError, match="requires provider"):
        MiniSWESandboxEnvironment(image="image:tag")

    provider_name = f"fake-{uuid4().hex}"
    register_provider(provider_name, FakeSandboxProvider)
    with MiniSWESandboxEnvironment(
        image="image:tag",
        provider={provider_name: {}},
    ) as env:
        assert env._sandbox is not None
        assert FakeSandboxProvider.last_instance is not None
        assert FakeSandboxProvider.last_instance.created_handles[0].sandbox_id == "fake-1"

    assert FakeSandboxProvider.last_instance is not None
    assert FakeSandboxProvider.last_instance.closed[-1].sandbox_id == "fake-1"


def test_mini_swe_sandbox_environment_submit_sentinel() -> None:
    class SubmitSandboxProvider(FakeSandboxProvider):
        async def exec(
            self,
            handle: SandboxHandle,
            command: str,
            *,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            timeout_s: int | float | None = None,
            user: str | int | None = None,
        ) -> SandboxExecResult:
            del handle, command, cwd, env, timeout_s, user
            return SandboxExecResult(
                stdout="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nfinal answer",
                stderr=None,
                return_code=0,
            )

    provider_name = f"submit-{uuid4().hex}"
    register_provider(provider_name, SubmitSandboxProvider)
    env = MiniSWESandboxEnvironment(image="image:tag", provider={provider_name: {}})

    try:
        with pytest.raises(Exception) as exc_info:
            env.execute("submit")
        assert exc_info.value.messages[0]["extra"]["submission"] == "final answer"
    finally:
        env.cleanup()


@requires_tenacity
def test_opensandbox_implements_connectable_provider(monkeypatch) -> None:
    asyncio.run(_assert_opensandbox_implements_connectable_provider(monkeypatch))


async def _assert_opensandbox_implements_connectable_provider(monkeypatch) -> None:
    from nemo_gym.sandbox.providers.base import ConnectableProvider

    opensandbox_provider_module, OpenSandboxProvider, *_unused = _require_opensandbox_provider()

    class FakeConnectionConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def with_transport_if_missing(self) -> "FakeConnectionConfig":
            return self

        async def close_transport_if_owned(self) -> None:
            return None

    class FakeSDKSandbox:
        connect_calls: list[dict[str, Any]] = []

        def __init__(self, sandbox_id: str) -> None:
            self.id = sandbox_id

        @classmethod
        async def connect(cls, sandbox_id: str, **kwargs: Any) -> "FakeSDKSandbox":
            cls.connect_calls.append({"sandbox_id": sandbox_id, **kwargs})
            return cls(sandbox_id)

    monkeypatch.setattr(
        opensandbox_provider_module,
        "_require_opensandbox_sdk",
        lambda: (FakeSDKSandbox, FakeConnectionConfig, object, object, object),
    )

    provider = OpenSandboxProvider(
        connection={"domain": "sandbox.example", "protocol": "https"},
        create={"connect_attempt_timeout_s": 1, "skip_health_check": True},
        probe={"command": None},
    )

    # The provider satisfies the optional capability protocol.
    assert isinstance(provider, ConnectableProvider)

    # serialize_handle returns a descriptor of just the id.
    descriptor = await provider.serialize_handle(
        SandboxHandle(sandbox_id="sdk-sandbox-9", provider_name="opensandbox", raw=object())
    )
    assert descriptor == {"sandbox_id": "sdk-sandbox-9"}

    # connect rebuilds a live handle by reconnecting to that id via the SDK.
    handle = await provider.connect(descriptor)
    assert handle.sandbox_id == "sdk-sandbox-9"
    assert isinstance(handle.raw, FakeSDKSandbox)
    connect_call = FakeSDKSandbox.connect_calls[0]
    assert connect_call["sandbox_id"] == "sdk-sandbox-9"
    assert connect_call["skip_health_check"] is True
    assert connect_call["connection_config"].kwargs["domain"] == "sandbox.example"


async def test_create_pty_requires_capability_and_start() -> None:
    from nemo_gym.sandbox.providers.base import SandboxPtySpec

    # Capability is checked before start state, matching endpoint().
    plain = AsyncSandbox(PlainSandboxProvider())
    with pytest.raises(NotImplementedError, match="does not support PTY sessions"):
        await plain.pty.create()
    await plain.start(SandboxSpec(image="image:tag"))
    with pytest.raises(NotImplementedError, match="does not support PTY sessions"):
        await plain.pty.create()
    await plain.stop()

    class PtySandboxProvider(PlainSandboxProvider):
        def __init__(self) -> None:
            super().__init__()
            self.pty_specs: list[SandboxPtySpec] = []

        async def create_pty(self, handle: SandboxHandle, spec: SandboxPtySpec) -> object:
            del handle
            self.pty_specs.append(spec)
            return object()

    provider = PtySandboxProvider()
    sandbox = AsyncSandbox(provider)
    with pytest.raises(RuntimeError, match="has not been started"):
        await sandbox.pty.create()
    await sandbox.start(SandboxSpec(image="image:tag", workdir="/work"))
    await sandbox.pty.create("htop", env={"A": "1"}, rows=50, cols=200, user="worker")
    spec = provider.pty_specs[0]
    assert (spec.command, spec.cwd, spec.env, spec.rows, spec.cols, spec.user) == (
        "htop",
        "/work",
        {"A": "1"},
        50,
        200,
        "worker",
    )
    await sandbox.pty.create(cwd="/elsewhere")
    assert provider.pty_specs[1].cwd == "/elsewhere"
    await sandbox.stop()

    # A PTY session inherits the sandbox's default user like exec does; an explicit user still wins.
    provider = PtySandboxProvider()
    sandbox = AsyncSandbox(provider)
    await sandbox.start(SandboxSpec(image="image:tag", user="agent"))
    await sandbox.pty.create("id")
    await sandbox.pty.create("id", user="root")
    assert [spec.user for spec in provider.pty_specs] == ["agent", "root"]
    await sandbox.stop()


async def test_pty_exec_collects_output_and_exit() -> None:
    from nemo_gym.sandbox.providers.base import SandboxPtySpec

    class FakePtySession:
        def __init__(self, out: list[bytes], err: list[bytes], code: int) -> None:
            self._out = list(out)
            self._err = list(err)
            self._code = code
            self.closed = False

        async def read(self, *, timeout_s: float | None = None) -> bytes:
            return self._out.pop(0) if self._out else b""

        async def read_stderr(self, *, timeout_s: float | None = None) -> bytes:
            return self._err.pop(0) if self._err else b""

        async def wait_exit(self, *, timeout_s: float | None = None) -> int:
            return self._code

        async def close(self) -> None:
            self.closed = True

    class PtyExecProvider(PlainSandboxProvider):
        def __init__(self, session: FakePtySession) -> None:
            super().__init__()
            self._session = session
            self.pty_specs: list[SandboxPtySpec] = []

        async def create_pty(self, handle: SandboxHandle, spec: SandboxPtySpec) -> FakePtySession:
            self.pty_specs.append(spec)
            return self._session

    session = FakePtySession([b"a", b"b"], [b"E"], 3)
    provider = PtyExecProvider(session)
    sandbox = AsyncSandbox(provider)
    await sandbox.start(SandboxSpec(image="image:tag"))
    result = await sandbox.pty.exec("make", pty=False)
    assert (result.stdout, result.stderr, result.return_code) == ("ab", "E", 3)
    assert provider.pty_specs[0].pty is False
    assert session.closed

    session2 = FakePtySession([b"merged"], [], 0)
    provider._session = session2
    result = await sandbox.pty.exec("make")
    assert (result.stdout, result.stderr, result.return_code) == ("merged", None, 0)
    await sandbox.stop()


async def test_pty_exec_timeout_closes_session() -> None:
    from nemo_gym.sandbox.providers.base import SandboxPtySpec

    class HangingSession:
        def __init__(self) -> None:
            self.closed = False

        async def read(self, *, timeout_s: float | None = None) -> bytes:
            await asyncio.sleep(3600)
            return b""

        read_stderr = read

        async def wait_exit(self, *, timeout_s: float | None = None) -> int:
            await asyncio.sleep(3600)
            return 0

        async def close(self) -> None:
            self.closed = True

    class HangingProvider(PlainSandboxProvider):
        async def create_pty(self, handle: SandboxHandle, spec: SandboxPtySpec) -> HangingSession:
            self.session = HangingSession()
            return self.session

    provider = HangingProvider()
    sandbox = AsyncSandbox(provider)
    await sandbox.start(SandboxSpec(image="image:tag"))
    result = await sandbox.pty.exec("sleep 999", timeout_s=0.05)
    assert (result.return_code, result.error_type) == (125, "timeout"), result
    assert provider.session.closed, "a session pty.exec opened must be closed on timeout"
    await sandbox.stop()


async def test_pty_exec_on_existing_session() -> None:
    from nemo_gym.sandbox.providers.base import SandboxPtySpec

    class NoCreateProvider(PlainSandboxProvider):
        async def create_pty(self, handle: SandboxHandle, spec: SandboxPtySpec) -> object:
            raise AssertionError("pty.exec(session=...) must not create a new session")

    sandbox = AsyncSandbox(NoCreateProvider())
    await sandbox.start(SandboxSpec(image="image:tag"))

    session = _LiveShellSession(stderr=[b"warn\r\n"], rc=7)
    result = await sandbox.pty.exec("make all", session=session)
    assert result.return_code == 7
    # Echoed input, prompts, and the marker lines must all be stripped: the
    # slice between the start and status markers is the command output alone.
    assert result.stdout == "live-output\r\n"
    assert result.stderr == "warn\r\n"
    # Neither marker may be matchable from the shell's echo of the typed lines.
    typed = session.written[0].decode()
    lines = typed.splitlines()
    start_quoted, end_quoted = lines[0].split("'"), lines[-2].split("'")
    assert start_quoted[3] + start_quoted[5] not in typed
    assert f"{end_quoted[3] + end_quoted[5]}:" not in typed
    # The session's stdin never reaches EOF, so the command group must run
    # with stdin redirected or a stdin-reading command blocks forever.
    assert "</dev/null" in typed
    assert not session.closed, "an existing session must stay open"

    dying = _LiveShellSession(die=True)
    with pytest.raises(NgFailureEvent, match="ended before the command finished"):
        await sandbox.pty.exec("make", session=dying)
    await sandbox.stop()


class _LiveShellSession:
    """Live-session fake: echoes the typed line, then answers the marker."""

    def __init__(
        self, *, stderr: list[bytes] | None = None, die: bool = False, hang: bool = False, rc: int = 0
    ) -> None:
        self.written: list[bytes] = []
        self._pending: list[bytes] = []
        self._stderr = list(stderr or [])
        self._die = die
        self._hang = hang
        self._rc = rc
        self.closed = False

    async def write(self, data: bytes) -> None:
        self.written.append(data)
        if self._die or self._hang:
            return
        typed = data.decode()
        quoted = typed.splitlines()[-2].split("'")
        token = quoted[3] + quoted[5]
        # Echo of all typed lines, then the start marker, output, end marker —
        # the order a real shell produces for the brace-group discipline.
        self._pending = [
            typed.encode(),
            f"{token}S\r\n".encode(),
            b"live-output\r\n",
            f"{token}:{self._rc}\r\n".encode(),
        ]

    async def read(self, *, timeout_s: float | None = None) -> bytes:
        if self._hang:
            await asyncio.sleep(3600)
        return self._pending.pop(0) if self._pending else b""

    async def read_stderr(self, *, timeout_s: float | None = None) -> bytes:
        if self._stderr:
            return self._stderr.pop(0)
        raise TimeoutError

    async def close(self) -> None:
        self.closed = True


class _DrainOnceSession:
    """One-shot fake: immediately drained with exit code 0."""

    closed = False

    async def read(self, *, timeout_s: float | None = None) -> bytes:
        return b""

    read_stderr = read

    async def wait_exit(self, *, timeout_s: float | None = None) -> int:
        return 0

    async def close(self) -> None:
        self.closed = True


async def test_pty_exec_reuses_default_shell_session() -> None:
    from nemo_gym.sandbox.providers.base import SandboxPtySpec

    class OneCreateProvider(PlainSandboxProvider):
        def __init__(self) -> None:
            super().__init__()
            self.creates = 0

        async def create_pty(self, handle: SandboxHandle, spec: SandboxPtySpec) -> _LiveShellSession:
            self.creates += 1
            if self.creates > 1:
                raise AssertionError("exec must reuse the default-shell session, not open a new one")
            assert spec.command is None
            return _LiveShellSession()

    provider = OneCreateProvider()
    sandbox = AsyncSandbox(provider)
    await sandbox.start(SandboxSpec(image="image:tag"))
    live = await sandbox.pty.create()

    result = await sandbox.pty.exec("make")
    assert result.return_code == 0
    assert "live-output" in result.stdout
    assert live.written, "the command must run inside the default-shell session"
    assert not live.closed, "implicit reuse must leave the session open"
    await sandbox.stop()


async def test_pty_exec_never_reuses_custom_command_sessions() -> None:
    from nemo_gym.sandbox.providers.base import SandboxPtySpec

    class MixedProvider(PlainSandboxProvider):
        def __init__(self) -> None:
            super().__init__()
            self.custom = _LiveShellSession()
            self.one_shots: list[SandboxPtySpec] = []

        async def create_pty(self, handle: SandboxHandle, spec: SandboxPtySpec) -> object:
            if spec.command is not None and spec.command == "/usr/bin/htop":
                return self.custom
            self.one_shots.append(spec)
            return _DrainOnceSession()

    provider = MixedProvider()
    sandbox = AsyncSandbox(provider)
    await sandbox.start(SandboxSpec(image="image:tag"))
    await sandbox.pty.create("/usr/bin/htop")

    result = await sandbox.pty.exec("make")
    assert result.return_code == 0
    assert provider.one_shots, "a custom-command session must not be reused implicitly"
    assert not provider.custom.written, "nothing may be typed into the custom-command session"
    await sandbox.stop()


async def test_pty_exec_shaping_args_force_one_shot() -> None:
    from nemo_gym.sandbox.providers.base import SandboxPtySpec

    class MixedProvider(PlainSandboxProvider):
        def __init__(self) -> None:
            super().__init__()
            self.live = _LiveShellSession()
            self.one_shots: list[SandboxPtySpec] = []

        async def create_pty(self, handle: SandboxHandle, spec: SandboxPtySpec) -> object:
            if spec.command is None:
                return self.live
            self.one_shots.append(spec)
            return _DrainOnceSession()

    provider = MixedProvider()
    sandbox = AsyncSandbox(provider)
    await sandbox.start(SandboxSpec(image="image:tag"))
    await sandbox.pty.create()

    # env is fixed at create(), so this call cannot reuse the default session.
    result = await sandbox.pty.exec("make", env={"A": "1"})
    assert result.return_code == 0
    assert provider.one_shots and provider.one_shots[0].env == {"A": "1"}
    assert not provider.live.written, "shaping arguments must not touch the live session"
    await sandbox.stop()


async def test_pty_exec_implicit_timeout_retires_session() -> None:
    from nemo_gym.sandbox.providers.base import SandboxPtySpec

    class HangingLiveProvider(PlainSandboxProvider):
        async def create_pty(self, handle: SandboxHandle, spec: SandboxPtySpec) -> _LiveShellSession:
            return _LiveShellSession(hang=True)

    sandbox = AsyncSandbox(HangingLiveProvider())
    await sandbox.start(SandboxSpec(image="image:tag"))
    live = await sandbox.pty.create()

    result = await sandbox.pty.exec("stuck", timeout_s=0.05)
    assert (result.return_code, result.error_type) == (125, "timeout")
    assert live.closed, "a timed-out implicitly reused session must be retired"
    assert sandbox.pty._default_session is None
    await sandbox.stop()


async def test_pty_exec_serializes_shared_session_use() -> None:
    from nemo_gym.sandbox.providers.base import SandboxPtySpec

    class SerialShell(_LiveShellSession):
        def __init__(self) -> None:
            super().__init__()
            self.in_flight = False

        async def write(self, data: bytes) -> None:
            assert not self.in_flight, "two commands were written into the session concurrently"
            self.in_flight = True
            await asyncio.sleep(0)  # yield so a racing exec gets a chance to misbehave
            await super().write(data)

        async def read(self, *, timeout_s: float | None = None) -> bytes:
            chunk = await super().read(timeout_s=timeout_s)
            if not self._pending:
                self.in_flight = False
            return chunk

    class SerialProvider(PlainSandboxProvider):
        async def create_pty(self, handle: SandboxHandle, spec: SandboxPtySpec) -> SerialShell:
            return SerialShell()

    sandbox = AsyncSandbox(SerialProvider())
    await sandbox.start(SandboxSpec(image="image:tag"))
    await sandbox.pty.create()

    first, second = await asyncio.gather(sandbox.pty.exec("a"), sandbox.pty.exec("b"))
    assert (first.return_code, second.return_code) == (0, 0)
    await sandbox.stop()


async def test_pty_attach_requires_capability() -> None:
    plain = AsyncSandbox(PlainSandboxProvider())
    await plain.start(SandboxSpec(image="image:tag"))
    with pytest.raises(NotImplementedError, match="does not support re-attaching PTY sessions"):
        await plain.pty.attach("s-1")
    await plain.stop()


async def test_pty_exec_marker_edges() -> None:
    from nemo_gym.sandbox.providers.base import SandboxPtySpec

    class ScriptedSession:
        """Replies with a scripted marker line, optionally split across chunks."""

        def __init__(self, reply: str, *, split: bool = False) -> None:
            self._reply = reply
            self._split = split
            self._chunks: list[bytes] = []
            self.closed = False

        async def write(self, data: bytes) -> None:
            quoted = data.decode().splitlines()[-2].split("'")
            token = quoted[3] + quoted[5]
            line = f"{token}:{self._reply}\r\n".encode()
            self._chunks = [line[:8], line[8:]] if self._split else [line]

        async def read(self, *, timeout_s: float | None = None) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

        async def read_stderr(self, *, timeout_s: float | None = None) -> bytes:
            raise TimeoutError

        async def close(self) -> None:
            self.closed = True

    class Provider(PlainSandboxProvider):
        async def create_pty(self, handle: SandboxHandle, spec: SandboxPtySpec) -> object:
            raise AssertionError("must not create a session")

    sandbox = AsyncSandbox(Provider())
    await sandbox.start(SandboxSpec(image="image:tag"))

    # A non-numeric status becomes the runtime sentinel, not a crash.
    unparsed = await sandbox.pty.exec("x", session=ScriptedSession("x"))
    assert (unparsed.return_code, unparsed.error_type) == (125, "pty"), unparsed
    # The marker is found even when it straddles two chunks.
    assert (await sandbox.pty.exec("x", session=ScriptedSession("7", split=True))).return_code == 7

    class HangingSession(ScriptedSession):
        async def read(self, *, timeout_s: float | None = None) -> bytes:
            await asyncio.sleep(3600)
            return b""

    caller_owned = HangingSession("0")
    timed_out = await sandbox.pty.exec("sleep", session=caller_owned, timeout_s=0.05)
    assert (timed_out.return_code, timed_out.error_type) == (125, "timeout"), timed_out
    assert "discarded" in (timed_out.stderr or ""), timed_out.stderr
    assert not caller_owned.closed, "pty.exec must not close a session it did not open"

    # Session-fixed options must not be silently ignored.
    for kwargs in ({"cwd": "/tmp"}, {"env": {"A": "1"}}, {"user": "root"}):
        with pytest.raises(ValueError, match="fixed at pty.create"):
            await sandbox.pty.exec("x", session=ScriptedSession("0"), **kwargs)
    await sandbox.stop()


class _DetachRunnerSession:
    """Facade-level fake: records the detached run and returns a canned result."""

    def __init__(self, *, hang: bool = False, exit_code: int | None = 7) -> None:
        self.commands: list[str] = []
        self.closed = False
        self.reattaches = 0
        self.mode = "pipe"
        self._hang = hang
        self._exit_code = exit_code

    async def run_detached(self, command: str, *, poll_interval_s: float = 15.0) -> tuple[bytes, int | None]:
        self.commands.append(command)
        if self._hang:
            await asyncio.sleep(3600)
        return b"merged-output", self._exit_code

    async def reattach(self) -> None:
        self.reattaches += 1

    async def close(self) -> None:
        self.closed = True


async def test_pty_exec_detach_returns_merged_output() -> None:
    sandbox = AsyncSandbox(PlainSandboxProvider())
    await sandbox.start(SandboxSpec(image="image:tag"))
    session = _DetachRunnerSession()

    result = await sandbox.pty.exec("make", session=session, detach=True, timeout_s=5)

    assert (result.stdout, result.stderr, result.return_code) == ("merged-output", None, 7)
    assert session.commands == ["make"]
    assert not session.closed, "an explicit session stays the caller's"
    await sandbox.stop()


async def test_pty_exec_detach_mangled_exit_maps_to_pty_error() -> None:
    sandbox = AsyncSandbox(PlainSandboxProvider())
    await sandbox.start(SandboxSpec(image="image:tag"))

    result = await sandbox.pty.exec("make", session=_DetachRunnerSession(exit_code=None), detach=True, timeout_s=5)

    assert (result.return_code, result.error_type) == (125, "pty")
    await sandbox.stop()


async def test_pty_exec_detach_private_session_is_closed_and_not_default() -> None:
    from nemo_gym.sandbox.providers.base import SandboxPtySpec

    class DetachProvider(PlainSandboxProvider):
        def __init__(self) -> None:
            super().__init__()
            self.sessions: list[_DetachRunnerSession] = []

        async def create_pty(self, handle: SandboxHandle, spec: SandboxPtySpec) -> _DetachRunnerSession:
            assert spec.env == {"A": "1"}
            session = _DetachRunnerSession(exit_code=0)
            self.sessions.append(session)
            return session

    provider = DetachProvider()
    sandbox = AsyncSandbox(provider)
    await sandbox.start(SandboxSpec(image="image:tag"))

    result = await sandbox.pty.exec("make", detach=True, env={"A": "1"}, timeout_s=5)

    assert result.return_code == 0
    assert len(provider.sessions) == 1 and provider.sessions[0].closed
    assert sandbox.pty._default_session is None, "a detached exec's private session must not become the default"
    await sandbox.stop()


async def test_pty_exec_detach_timeout_mirrors_exec_and_repairs_session() -> None:
    sandbox = AsyncSandbox(PlainSandboxProvider())
    await sandbox.start(SandboxSpec(image="image:tag"))
    session = _DetachRunnerSession(hang=True)

    result = await sandbox.pty.exec("stuck", session=session, detach=True, timeout_s=0.05)

    assert (result.return_code, result.error_type) == (125, "timeout")
    assert not session.closed, "an explicit session is the caller's to discard"
    assert session.reattaches == 1, "a timeout must leave the session attached"
    await sandbox.stop()


async def test_pty_exec_detach_requires_a_capable_session() -> None:
    sandbox = AsyncSandbox(PlainSandboxProvider())
    await sandbox.start(SandboxSpec(image="image:tag"))
    with pytest.raises(NotImplementedError, match="detached execution"):
        await sandbox.pty.exec("make", session=_LiveShellSession(), detach=True)
    await sandbox.stop()


def test_sandbox_config_builds_a_spec_with_provider_config_and_server_metadata() -> None:
    config = SandboxConfig(
        ttl_s=600,
        ready_timeout_s=30,
        resources={"cpu": 4, "memory_mib": 1024},
        env={"A": "1"},
        metadata={"suite": "config", "owner": "config"},
        provider_options={"platform": {"arch": "arm64"}},
    )
    named = {
        "sandbox": {"default_metadata": {"sandbox-api": "x", "suite": "provider", "owner": "provider"}, "local": {}}
    }

    spec = config.spec(
        "sandbox",
        image="img",
        workdir="/root",
        metadata={"owner": "call"},
        files={"/root/a.txt": "a"},
        named_configs=named,
    )

    assert (spec.image, spec.workdir, spec.ttl_s, spec.ready_timeout_s) == ("img", "/root", 600, 30)
    assert (spec.env, spec.files) == ({"A": "1"}, {"/root/a.txt": "a"})
    assert spec.metadata == {"sandbox-api": "x", "suite": "config", "owner": "call"}
    assert (spec.resources.cpu, spec.resources.memory_mib) == (4.0, 1024)
    assert spec.provider_options == {"platform": {"arch": "arm64"}}


def test_sandbox_config_defaults_build_an_empty_spec() -> None:
    spec = SandboxConfig().spec("sandbox", image=None, workdir=None, named_configs={"sandbox": {"local": {}}})

    assert (spec.image, spec.workdir, spec.ttl_s, spec.ready_timeout_s) == (None, None, None, None)
    assert (spec.env, spec.files, spec.metadata, spec.provider_options) == ({}, {}, {}, {})
    assert spec.resources == SandboxResources()


def test_sandbox_config_rejects_a_non_numeric_resource_value() -> None:
    with pytest.raises(ValidationError, match="resources"):
        SandboxConfig(resources={"cpu": "many"})


@pytest.mark.parametrize(
    "fields", [{"ttl": 600}, {"resources": {"cores": 4}}], ids=["unknown key", "unknown resource"]
)
def test_sandbox_config_rejects_unknown_settings(fields: dict) -> None:
    with pytest.raises(ValidationError):
        SandboxConfig(**fields)


def test_exec_defaults_to_the_spec_user_and_an_explicit_user_wins() -> None:
    async def _run() -> None:
        provider_name = f"fake-{uuid4().hex}"
        register_provider(provider_name, FakeSandboxProvider)
        sandbox = AsyncSandbox({provider_name: {}})
        await sandbox.start(SandboxSpec(image="image:tag", workdir="/repo", user="agent"))
        provider = FakeSandboxProvider.last_instance
        assert sandbox.default_user == "agent"

        await sandbox.exec("id", timeout_s=5)
        await sandbox.exec("id", timeout_s=5, user="root")
        assert [call["user"] for call in provider.exec_calls] == ["agent", "root"]

        # Without a spec user the provider's own default applies, as before.
        plain = AsyncSandbox({provider_name: {}})
        await plain.start(SandboxSpec(image="image:tag"))
        await plain.exec("id", timeout_s=5)
        assert plain.default_user is None and FakeSandboxProvider.last_instance.exec_calls[-1]["user"] is None

    asyncio.run(_run())


def test_clamp_resource_requests_caps_each_request_at_the_declared_limit() -> None:
    requests = {"cpu": 0.5, "memory_mib": 512, "disk_gib": 10, "gpu": 2}
    limits = SandboxResources(cpu=1, memory_mib=2048, disk_gib=4, gpu=1)
    clamped, changed = clamp_resource_requests(requests, limits)
    assert clamped == {"cpu": 0.5, "memory_mib": 512, "disk_gib": 4, "gpu": 1}
    assert changed == {"disk_gib": (10, 4), "gpu": (2, 1)}
    assert requests["disk_gib"] == 10  # the caller's mapping is not mutated

    # A key the limits do not declare passes through; equal values are not a change.
    assert clamp_resource_requests({"disk_gib": 10, "cpu": 1}, {"cpu": 1}) == ({"disk_gib": 10, "cpu": 1}, {})
    assert clamp_resource_requests(SandboxResources(memory_mib=3), {"memory_mib": 2}) == (
        {"cpu": None, "memory_mib": 2, "disk_gib": None, "gpu": None, "gpu_type": None},
        {"memory_mib": (3, 2)},
    )
    with pytest.raises(ValueError, match="Unknown sandbox resource keys"):
        clamp_resource_requests({"memory_gib": 2}, limits)


class _FailingUploadAndCloseProvider(FailingUploadProvider):
    async def close(self, handle: SandboxHandle) -> None:
        raise RuntimeError("provider unreachable")


@pytest.mark.parametrize("start", ["start", "start_with_setup"])
def test_a_start_whose_rollback_stop_fails_raises_the_starts_own_error(start: str) -> None:
    async def run() -> None:
        sandbox = AsyncSandbox(_FailingUploadAndCloseProvider())
        spec = SandboxSpec(image="image:tag", files={"/tmp/bootstrap.txt": "hello"})
        with pytest.raises(RuntimeError, match="upload failed") as raised:
            if start == "start":
                await sandbox.start(spec)
            else:
                await sandbox.start_with_setup(spec, lambda _: asyncio.sleep(0))

        assert str(raised.value.__context__) == "provider unreachable", "the failed stop rides along as context"

    asyncio.run(run())


def test_a_setup_whose_rollback_stop_fails_raises_the_setups_own_error() -> None:
    async def run() -> None:
        sandbox = AsyncSandbox(_FailingUploadAndCloseProvider())

        async def setup(started: AsyncSandbox) -> None:
            assert started.started
            raise ValueError("setup failed")

        with pytest.raises(ValueError, match="setup failed") as raised:
            await sandbox.start_with_setup(SandboxSpec(image="image:tag"), setup)
        assert str(raised.value.__context__) == "provider unreachable"

    asyncio.run(run())


@pytest.mark.parametrize("telemetry", [False, True])
async def test_bounded_download_returns_received_bytes_and_never_falls_back(tmp_path, monkeypatch, telemetry):
    import nemo_gym.sandbox.api as api

    monkeypatch.setattr(api, "is_span_group_or_metrics_active", lambda _: telemetry)

    class BoundedProvider(TransferOnlySandboxProvider):
        supports_bounded_downloads = True

        async def download_file_bounded(self, handle, source_path, target_path, *, max_bytes):
            assert max_bytes == 4
            target_path.write_bytes(b"data")
            return 4

        async def download_file(self, *args):
            raise AssertionError("A bounded download cannot fall back to an unbounded transfer")

    sandbox = AsyncSandbox(BoundedProvider())
    await sandbox.start(SandboxSpec(image="image:tag"))
    target = tmp_path / "result"
    assert await sandbox.download_bounded("/archive", target, max_bytes=4) == 4
    assert target.read_bytes() == b"data"
    unsupported = AsyncSandbox(TransferOnlySandboxProvider())
    await unsupported.start(SandboxSpec(image="image:tag"))
    with pytest.raises(NotImplementedError, match="bounded downloads"):
        await unsupported.download_bounded("/archive", target, max_bytes=4)
    for invalid in (True, -1, 1.5):
        with pytest.raises(ValueError, match="non-negative integer"):
            await sandbox.download_bounded("/archive", target, max_bytes=invalid)
