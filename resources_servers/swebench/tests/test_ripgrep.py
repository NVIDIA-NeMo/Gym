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
"""The pinned ripgrep that the SWE-bench resources server stages into the agent's task sandbox."""

import asyncio
import hashlib
import io
import re
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call

import pytest
import yaml
from pytest import MonkeyPatch

import resources_servers.swebench.app as app_module
import resources_servers.swebench.ripgrep as ripgrep_module
from benchmarks.swebench.multimodal.prepare import is_prepared_data_current
from nemo_gym.client import ServerClient
from nemo_gym.core import PROVIDER_IO_TIMEOUT, FailureBoundary, NgFailureEvent
from resources_servers.swebench.app import SwebenchResourcesServer, SwebenchResourcesServerConfig
from resources_servers.swebench.ripgrep import (
    AGENT_RIPGREP,
    AGENT_RUNTIME_DIR,
    DEFAULT_RIPGREP_PATH,
    NEMO_GYM_ROOT,
    RIPGREP_SHA256,
    ensure_ripgrep,
)


TEST_SPEC = SimpleNamespace(
    instance_image_key="img:key", instance_id="chartjs__Chart.js-10157", repo="chartjs/Chart.js"
)
OK = SimpleNamespace(return_code=0, error_type=None, stderr="")


def make_server(ripgrep: Path | None) -> SwebenchResourcesServer:
    return SwebenchResourcesServer(
        config=SwebenchResourcesServerConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="",
            sandbox_provider="test",
            sandbox_config=dict(),
            is_verifying_golden_patch=False,
            agent_ripgrep_path=ripgrep,
        ),
        server_client=MagicMock(spec=ServerClient),
    )


def a_sandbox() -> MagicMock:
    """A sandbox whose start runs the setup step and whose commands succeed."""
    sandbox = MagicMock()

    async def start_with_setup(spec: Any, setup: Any) -> MagicMock:
        await setup(sandbox)
        return sandbox

    sandbox.start_with_setup = AsyncMock(side_effect=start_with_setup)
    sandbox.exec = AsyncMock(return_value=OK)
    sandbox.upload = AsyncMock()
    return sandbox


@pytest.fixture
def ripgrep(tmp_path: Path) -> Path:
    path = tmp_path / "rg"
    path.write_bytes(b"rg")
    return path


@pytest.fixture
def no_provider(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "get_global_config_dict", lambda: {})
    monkeypatch.setattr(app_module, "resolve_provider_config", lambda *_: MagicMock())
    monkeypatch.setattr(app_module, "resolve_provider_metadata", lambda *_: {})
    monkeypatch.setattr(app_module, "patch_swebench_multilingual_sandbox", AsyncMock())


@pytest.mark.parametrize("split", ["multimodal", "multimodal_test"])
def test_the_opencode_recipes_pin_the_staged_ripgrep(split: str) -> None:
    recipe = yaml.safe_load((NEMO_GYM_ROOT / "benchmarks" / "swebench" / split / "opencode.yaml").read_text())
    agent = recipe[f"swebench_{split}_opencode_agent"]["responses_api_agents"]["opencode_agent"]
    resources = recipe[f"swebench_{split}_opencode_agent_resources_server"]["resources_servers"]["swebench"]

    assert agent["sandbox_ripgrep_sha256"] == RIPGREP_SHA256
    assert agent["sandbox_ripgrep_path"] == AGENT_RIPGREP
    assert AGENT_RUNTIME_DIR in agent["sandbox_path_prefix"]
    assert NEMO_GYM_ROOT / resources["agent_ripgrep_path"] == DEFAULT_RIPGREP_PATH


async def test_the_task_sandbox_gets_ripgrep_published_after_its_upload(
    ripgrep: Path, no_provider: None, monkeypatch: MonkeyPatch
) -> None:
    server = make_server(ripgrep)
    sandbox = a_sandbox()
    monkeypatch.setattr(SwebenchResourcesServer, "new_task_sandbox", lambda self, session_id, spec: sandbox)

    await server._create_sandbox(TEST_SPEC, task_session_id="session-1")

    remote = sandbox.upload.await_args.args[1]
    assert re.fullmatch(r"/tmp/nemo-gym-swebench/\.rg-[0-9a-f]{32}", remote)
    sandbox.upload.assert_awaited_once_with(ripgrep, remote)
    assert sandbox.exec.await_args_list == [
        call("mkdir -p /tmp/nemo-gym-swebench", timeout_s=60),
        call(
            f"chmod 0755 /tmp/nemo-gym-swebench {remote} && mv -f -- {remote} /tmp/nemo-gym-swebench/rg", timeout_s=60
        ),
    ]


async def test_the_verifier_sandbox_gets_no_ripgrep(
    ripgrep: Path, no_provider: None, monkeypatch: MonkeyPatch
) -> None:
    server = make_server(ripgrep)
    sandbox = a_sandbox()
    monkeypatch.setattr(app_module, "AsyncSandbox", MagicMock(return_value=sandbox))

    await server._create_sandbox(TEST_SPEC)

    sandbox.upload.assert_not_awaited()
    sandbox.exec.assert_not_awaited()


async def test_without_agent_ripgrep_path_the_task_sandbox_gets_none(
    no_provider: None, monkeypatch: MonkeyPatch
) -> None:
    server = make_server(None)
    sandbox = a_sandbox()
    monkeypatch.setattr(SwebenchResourcesServer, "new_task_sandbox", lambda self, session_id, spec: sandbox)

    await server._create_sandbox(TEST_SPEC, task_session_id="session-1")

    sandbox.upload.assert_not_awaited()


def test_a_missing_ripgrep_refuses_to_start_the_server(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=re.escape("agent_ripgrep_path is missing")):
        make_server(tmp_path / "rg")


async def test_ripgrep_uploads_are_limited_to_two_per_server(ripgrep: Path) -> None:
    server = make_server(ripgrep)
    entered: asyncio.Queue[str] = asyncio.Queue()
    release = asyncio.Event()
    active = peak = 0

    async def upload(source: Path, destination: str) -> None:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        entered.put_nowait(destination)
        try:
            await release.wait()
        finally:
            active -= 1

    sandboxes = [a_sandbox() for _ in range(3)]
    for sandbox in sandboxes:
        sandbox.upload.side_effect = upload
    tasks = [asyncio.create_task(server._stage_agent_ripgrep(sandbox, ripgrep)) for sandbox in sandboxes]
    try:
        await asyncio.wait_for(entered.get(), 5)
        await asyncio.wait_for(entered.get(), 5)
        await asyncio.sleep(0)
        assert peak == 2 and entered.empty()
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 5)
    assert sum(sandbox.upload.await_count for sandbox in sandboxes) == 3


def _io_timeout() -> NgFailureEvent:
    return NgFailureEvent(
        boundary=FailureBoundary.SANDBOX, failure_kind=PROVIDER_IO_TIMEOUT, failure_reason="upload timed out"
    )


@pytest.mark.parametrize("typed", [False, True], ids=["timeout", "provider-io-timeout"])
async def test_a_timed_out_upload_is_retried_once_at_a_fresh_path(
    ripgrep: Path, monkeypatch: MonkeyPatch, typed: bool
) -> None:
    server = make_server(ripgrep)
    sandbox = a_sandbox()
    sandbox.upload.side_effect = [_io_timeout() if typed else TimeoutError("upload timed out"), None]
    sleep = AsyncMock()
    monkeypatch.setattr(app_module.asyncio, "sleep", sleep)

    await server._stage_agent_ripgrep(sandbox, ripgrep)

    paths = [upload.args[1] for upload in sandbox.upload.await_args_list]
    assert len(paths) == len(set(paths)) == 2
    # Only the successful upload is published.
    assert sandbox.exec.await_args.args[0] == (
        f"chmod 0755 {AGENT_RUNTIME_DIR} {paths[1]} && mv -f -- {paths[1]} {AGENT_RIPGREP}"
    )
    sleep.assert_awaited_once()


async def test_two_timed_out_uploads_fail_without_publishing(ripgrep: Path, monkeypatch: MonkeyPatch) -> None:
    server = make_server(ripgrep)
    sandbox = a_sandbox()
    errors = [TimeoutError("first"), TimeoutError("second")]
    sandbox.upload.side_effect = errors
    monkeypatch.setattr(app_module.asyncio, "sleep", AsyncMock())

    with pytest.raises(TimeoutError) as caught:
        await server._stage_agent_ripgrep(sandbox, ripgrep)

    assert caught.value is errors[1]
    assert all("mv -f --" not in command.args[0] for command in sandbox.exec.await_args_list)


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("upload refused"),
        NgFailureEvent(boundary=FailureBoundary.HARNESS, failure_kind=PROVIDER_IO_TIMEOUT, failure_reason="other"),
    ],
    ids=["ordinary", "other-boundary"],
)
async def test_other_upload_failures_are_not_retried_or_published(
    ripgrep: Path, monkeypatch: MonkeyPatch, error: Exception
) -> None:
    server = make_server(ripgrep)
    sandbox = a_sandbox()
    sandbox.upload.side_effect = error
    sleep = AsyncMock()
    monkeypatch.setattr(app_module.asyncio, "sleep", sleep)

    with pytest.raises(type(error)):
        await server._stage_agent_ripgrep(sandbox, ripgrep)

    sandbox.upload.assert_awaited_once()
    sleep.assert_not_awaited()
    assert all("mv -f --" not in command.args[0] for command in sandbox.exec.await_args_list)


@pytest.mark.parametrize("stage", ["mkdir", "publish"])
async def test_a_failed_command_fails_the_setup_with_its_status(ripgrep: Path, stage: str) -> None:
    server = make_server(ripgrep)
    sandbox = a_sandbox()
    failed = SimpleNamespace(return_code=7, error_type=None, stderr="read-only file system")
    sandbox.exec.side_effect = [failed] if stage == "mkdir" else [OK, failed]

    with pytest.raises(RuntimeError, match="return_code=7.*read-only file system"):
        await server._stage_agent_ripgrep(sandbox, ripgrep)

    assert sandbox.upload.await_count == (0 if stage == "mkdir" else 1)


def _archive(member: str, content: bytes) -> bytes:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as tar:
        info = tarfile.TarInfo(member)
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))
    return stream.getvalue()


def _serve(monkeypatch: MonkeyPatch, archive: bytes) -> MagicMock:
    response = MagicMock()
    response.__enter__.return_value.read.return_value = archive
    urlopen = MagicMock(return_value=response)
    monkeypatch.setattr(ripgrep_module.urllib.request, "urlopen", urlopen)
    return urlopen


def test_ensure_ripgrep_downloads_checks_and_installs_the_pinned_build(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    executable = b"#!/bin/sh\necho rg\n"
    archive = _archive(ripgrep_module.RIPGREP_MEMBER, executable)
    monkeypatch.setattr(ripgrep_module, "RIPGREP_ARCHIVE_SHA256", hashlib.sha256(archive).hexdigest())
    monkeypatch.setattr(ripgrep_module, "RIPGREP_SHA256", hashlib.sha256(executable).hexdigest())
    urlopen = _serve(monkeypatch, archive)
    target = tmp_path / "cache" / "rg"

    assert ripgrep_module.ensure_ripgrep(target) == target.resolve()
    assert target.read_bytes() == executable and target.stat().st_mode & 0o777 == 0o755
    # A second call finds the checked copy and downloads nothing.
    assert ripgrep_module.ensure_ripgrep(target) == target.resolve()
    urlopen.assert_called_once()


def test_ensure_ripgrep_refuses_an_archive_with_another_digest(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    _serve(monkeypatch, _archive(ripgrep_module.RIPGREP_MEMBER, b"tampered"))

    with pytest.raises(ValueError, match="ripgrep archive .* has SHA-256"):
        ensure_ripgrep(tmp_path / "rg")
    assert not (tmp_path / "rg").exists()


def test_without_download_a_differing_ripgrep_is_reported_missing(tmp_path: Path) -> None:
    (tmp_path / "rg").write_bytes(b"not the pinned build")
    with pytest.raises(FileNotFoundError, match=RIPGREP_SHA256):
        ensure_ripgrep(tmp_path / "rg", allow_download=False)


def test_a_cached_jsonl_is_current_only_with_the_pinned_ripgrep(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    jsonl = tmp_path / "data.jsonl"
    jsonl.write_text("{}\n")
    rg = tmp_path / "rg"
    monkeypatch.setattr(ripgrep_module, "DEFAULT_RIPGREP_PATH", rg)

    assert not is_prepared_data_current(jsonl)
    rg.write_bytes(b"rg")
    monkeypatch.setattr(ripgrep_module, "RIPGREP_SHA256", hashlib.sha256(b"rg").hexdigest())
    assert is_prepared_data_current(jsonl)
    assert not is_prepared_data_current(tmp_path / "absent.jsonl")
