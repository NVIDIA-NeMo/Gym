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
import contextlib
import json
import logging
import os
import shutil
import subprocess
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Callable

import anyio
import pytest

from nemo_gym.core.failure_kinds import PROVIDER_UNAVAILABLE
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.providers.base import (
    SandboxExecResult,
    SandboxHandle,
    SandboxResources,
    SandboxSpec,
    SandboxStatus,
)
from nemo_gym.sandbox.providers.docker import provider as docker_provider
from tests.unit_tests.sandbox.cli_testing import is_running, requires_sh, stand_in_cli


pytestmark = pytest.mark.sandbox


FAKE_BINARY = "/usr/bin/docker"


# --------------------------------------------------------------------------- #
# Test helpers
# --------------------------------------------------------------------------- #
class RunRecorder:
    """Stand-in for DockerProvider._run that records argv and returns canned output."""

    def __init__(self, responder: Callable[[list[str]], tuple[int, str, str]]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._responder = responder

    async def __call__(
        self,
        argv: list[str],
        *,
        timeout_s: float | None,
        stdin: bytes | None = None,
        semaphore: asyncio.Semaphore | None = None,
    ) -> tuple[int, str, str]:
        self.calls.append({"argv": list(argv), "timeout_s": timeout_s, "stdin": stdin, "semaphore": semaphore})
        return self._responder(list(argv))


def _contains_seq(haystack: list[str], needle: list[str]) -> bool:
    return any(haystack[i : i + len(needle)] == needle for i in range(len(haystack) - len(needle) + 1))


def _make_handle(
    *,
    name: str = "nemo-gym-x",
    image: str = "img",
    shell: str = "sh",
    env: dict[str, str] | None = None,
    published_ports: tuple[int, ...] = (),
) -> SandboxHandle:
    inst = docker_provider._DockerContainer(
        name=name,
        image=image,
        shell=shell,
        env=env or {},
        published_ports=published_ports,
    )
    return SandboxHandle(sandbox_id=name, provider_name="docker", raw=inst)


@pytest.fixture(autouse=True)
def _forget_the_daemon_disk_limit_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    # What the provider learns about the daemon's disk limit is kept for the process, so each test starts without it.
    monkeypatch.setattr(docker_provider, "_disk_limit_refusal", None)
    monkeypatch.setattr(docker_provider, "_disk_limit_warning_logged", False)


@pytest.fixture
def fake_binary(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(docker_provider, "_require_docker", lambda: FAKE_BINARY)
    return FAKE_BINARY


def _make_provider(
    monkeypatch: pytest.MonkeyPatch, responder: Callable[[list[str]], tuple[int, str, str]], **kwargs: Any
) -> tuple[Any, RunRecorder]:
    # Pin the exec shell by default so create tests skip the auto-detect probe; pass exec={} to opt in.
    kwargs.setdefault("exec", {"exec_shell": "sh"})
    provider = docker_provider.DockerProvider(**kwargs)
    rec = RunRecorder(responder)
    monkeypatch.setattr(provider, "_run", rec)
    return provider, rec


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def test_require_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_provider.shutil, "which", lambda _name: "/opt/docker")
    assert docker_provider._require_docker() == "/opt/docker"

    monkeypatch.setattr(docker_provider.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="docker"):
        docker_provider._require_docker()


def test_coerce_config() -> None:
    coerce = docker_provider._coerce_config
    cls = docker_provider.DockerExecConfig

    assert coerce(None, cls) == cls()
    existing = cls(concurrency=4)
    assert coerce(existing, cls) is existing
    assert coerce({"concurrency": 7}, cls).concurrency == 7
    with pytest.raises(TypeError):
        coerce(123, cls)


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="start_timeout_s"):
        docker_provider.DockerCreateConfig(start_timeout_s=0)
    with pytest.raises(ValueError, match="pids_limit"):
        docker_provider.DockerCreateConfig(pids_limit=0)
    with pytest.raises(ValueError, match="transport_retries"):
        docker_provider.DockerCreateConfig(transport_retries=-1)
    with pytest.raises(ValueError, match="transport_retry_delay_s"):
        docker_provider.DockerCreateConfig(transport_retry_delay_s=-1)
    with pytest.raises(ValueError, match="publish_host"):
        docker_provider.DockerCreateConfig(publish_host="localhost")
    with pytest.raises(ValueError, match="default_timeout_s"):
        docker_provider.DockerExecConfig(default_timeout_s=-1)
    with pytest.raises(ValueError, match="concurrency"):
        docker_provider.DockerExecConfig(concurrency=0)
    with pytest.raises(ValueError, match="exec_shell"):
        docker_provider.DockerExecConfig(exec_shell="")
    with pytest.raises(ValueError, match="timeout_s"):
        docker_provider.DockerProbeConfig(timeout_s=0)
    with pytest.raises(ValueError, match="deadline_s"):
        docker_provider.DockerProbeConfig(deadline_s=0)
    with pytest.raises(ValueError, match="stable_count"):
        docker_provider.DockerProbeConfig(stable_count=0)
    with pytest.raises(ValueError, match="stable_delay_s"):
        docker_provider.DockerProbeConfig(stable_delay_s=-1)
    # command=None disables the timeout_s validation gate.
    assert docker_provider.DockerProbeConfig(command=None, timeout_s=0).command is None


def test_resource_flags() -> None:
    res = SandboxResources(cpu=2, memory_mib=1024, gpu=1, disk_gib=50, gpu_type="h100")
    flags = docker_provider._resource_limit_flags(res) + docker_provider._resource_passthrough_flags(res)
    assert _contains_seq(flags, ["--cpus", "2"])
    assert _contains_seq(flags, ["--memory", "1024m"])
    assert _contains_seq(flags, ["--memory-swap", "1024m"])  # hard cap: swap == memory
    assert _contains_seq(flags, ["--gpus", "1"])
    # disk_gib depends on the daemon's storage driver (see _disk_limit_flags), and gpu_type has no flag.
    assert "50" not in flags and "h100" not in flags

    empty = SandboxResources()
    assert docker_provider._resource_limit_flags(empty) + docker_provider._resource_passthrough_flags(empty) == []


def test_normalize_image() -> None:
    normalize = docker_provider._normalize_image
    assert normalize("ubuntu:22.04") == "ubuntu:22.04"
    assert normalize("docker://ubuntu:22.04") == "ubuntu:22.04"
    assert normalize("ghcr.io/org/img:tag") == "ghcr.io/org/img:tag"


def test_port_binding_helpers() -> None:
    assert docker_provider._publish_arg("127.0.0.1", 5000) == "127.0.0.1::5000/tcp"
    assert docker_provider._publish_arg("::1", 5000) == "[::1]::5000/tcp"
    assert docker_provider._parse_port_binding("127.0.0.1:49153") == ("127.0.0.1", 49153)
    assert docker_provider._parse_port_binding("[::1]:49154") == ("::1", 49154)


def test_to_sandbox_status() -> None:
    to_status = docker_provider._to_sandbox_status
    assert to_status("running") is SandboxStatus.RUNNING
    assert to_status("paused") is SandboxStatus.RUNNING
    assert to_status("created") is SandboxStatus.STARTING
    assert to_status("restarting") is SandboxStatus.STARTING
    assert to_status("exited") is SandboxStatus.STOPPED
    assert to_status("dead") is SandboxStatus.STOPPED
    assert to_status("nonsense") is SandboxStatus.UNKNOWN
    assert to_status(None) is SandboxStatus.UNKNOWN


def test_is_runtime_failure() -> None:
    assert docker_provider._is_runtime_failure("Error response from daemon: No such container: x") is True
    assert docker_provider._is_runtime_failure("Cannot connect to the Docker daemon") is True
    assert docker_provider._is_runtime_failure("ls: cannot access") is False


def test_is_missing_container() -> None:
    assert docker_provider._is_missing_container("No such container: x") is True
    assert docker_provider._is_missing_container("Error: No such object: y") is True
    assert docker_provider._is_missing_container("permission denied") is False


def test_is_create_transport_failure() -> None:
    assert docker_provider._is_create_transport_failure("Cannot connect to the Docker daemon") is True
    assert docker_provider._is_create_transport_failure("read: connection reset by peer") is True
    assert docker_provider._is_create_transport_failure("invalid reference format") is False


def test_is_name_conflict() -> None:
    conflict = 'Conflict. The container name "/nemo-gym-x" is already in use by container "0123456789abcdef".'
    assert docker_provider._is_name_conflict(conflict) is True
    assert docker_provider._is_name_conflict("the container name is invalid") is False


def test_coerce_str_list() -> None:
    f = docker_provider._coerce_str_list
    assert f(None, "volumes") == []
    assert f("/h:/c", "volumes") == ["/h:/c"]
    assert f(["/h:/c", "/h2:/c2:ro"], "volumes") == ["/h:/c", "/h2:/c2:ro"]
    with pytest.raises(docker_provider.DockerCreateError, match="run_args"):
        f(123, "run_args")


def test_redact_argv() -> None:
    argv = [FAKE_BINARY, "run", "--env", "SECRET=abc123", "--name", "x", "--env", "PLAIN", "img"]
    red = docker_provider._redact_argv(argv)
    assert "SECRET=abc123" not in red
    assert "SECRET=***" in red
    assert "PLAIN" in red  # no '=' -> left untouched
    assert red[:2] == [FAKE_BINARY, "run"]


def test_constructor_requires_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_provider.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError):
        docker_provider.DockerProvider()


# --------------------------------------------------------------------------- #
# create
# --------------------------------------------------------------------------- #
async def test_create_builds_argv_and_runs_probe(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "run" in argv:
            return (0, "cid", "")
        if "exec" in argv:
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    provider, rec = _make_provider(monkeypatch, responder)
    spec = SandboxSpec(
        image="ubuntu:22.04",
        workdir="/sandbox",
        env={"FOO": "bar"},
        resources={"cpu": 2, "memory_mib": 1024, "gpu": 1},
        ports=[5000, 9222],
    )
    handle = await provider.create(spec)

    assert handle.provider_name == "docker"
    assert handle.sandbox_id.startswith(docker_provider.CONTAINER_NAME_PREFIX)
    assert handle.raw.image == "ubuntu:22.04"
    assert handle.raw.env == {"FOO": "bar"}
    assert handle.raw.published_ports == (5000, 9222)

    run_argv = rec.calls[0]["argv"]
    assert run_argv[:4] == [FAKE_BINARY, "run", "-d", "--name"]
    assert run_argv[4] == handle.sandbox_id
    assert run_argv[5:7] == ["--label", f"{docker_provider.SANDBOX_LABEL}=1"]
    assert "--init" in run_argv
    assert "--rm" not in run_argv  # no ttl_s -> no self-remove
    assert _contains_seq(run_argv, ["-w", "/sandbox"])
    assert _contains_seq(run_argv, ["--env", "FOO=bar"])
    assert _contains_seq(run_argv, ["--cpus", "2.0"])
    assert _contains_seq(run_argv, ["--memory", "1024m"])
    assert _contains_seq(run_argv, ["--gpus", "1"])
    assert _contains_seq(run_argv, ["--publish", "127.0.0.1::5000/tcp"])
    assert _contains_seq(run_argv, ["--publish", "127.0.0.1::9222/tcp"])
    assert run_argv[-5:] == ["--entrypoint", "/bin/sh", "ubuntu:22.04", "-c", docker_provider.DEFAULT_KEEPALIVE_CMD]

    probe_argv = rec.calls[1]["argv"]
    assert "exec" in probe_argv
    assert handle.sandbox_id in probe_argv
    assert probe_argv[-3:] == ["sh", "-c", docker_provider.READY_PROBE_COMMAND]
    assert rec.calls[1]["timeout_s"] == 30


async def test_create_strips_docker_prefix(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "exec" in argv:
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    provider, rec = _make_provider(monkeypatch, responder)
    handle = await provider.create(SandboxSpec(image="docker://ubuntu:22.04"))
    assert handle.raw.image == "ubuntu:22.04"
    assert rec.calls[0]["argv"][-3] == "ubuntu:22.04"


async def test_create_skips_cgroup_resource_limits(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "exec" in argv:
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    provider, rec = _make_provider(monkeypatch, responder, create={"apply_resource_limits": False})
    await provider.create(
        SandboxSpec(image="ubuntu:22.04", resources={"cpu": 2, "memory_mib": 1024, "gpu": 1, "disk_gib": 30})
    )

    run_argv = rec.calls[0]["argv"]
    assert "--cpus" not in run_argv
    assert "--memory" not in run_argv
    assert "--storage-opt" not in run_argv
    assert not any("info" in call["argv"] for call in rec.calls)  # the daemon is not asked about a limit not applied
    assert _contains_seq(run_argv, ["--gpus", "1"])  # passthrough is always applied


# --------------------------------------------------------------------------- #
# create: disk limit
# --------------------------------------------------------------------------- #
OVERLAY2_ON_XFS = {"Driver": "overlay2", "DriverStatus": [["Backing Filesystem", "xfs"], ["Supports d_type", "true"]]}
OVERLAY2_ON_EXT4 = {"Driver": "overlay2", "DriverStatus": [["Backing Filesystem", "extfs"]]}
CONTAINERD_IMAGE_STORE = {"Driver": "overlayfs", "DriverStatus": [["driver-type", "io.containerd.snapshotter.v1"]]}
ROOTLESS_OVERLAY2_ON_XFS = {**OVERLAY2_ON_XFS, "SecurityOptions": ["name=seccomp,profile=builtin", "name=rootless"]}
PQUOTA_REFUSAL = (
    "docker: Error response from daemon: --storage-opt is supported only for overlay over xfs with 'pquota' "
    "mount option.\nSee 'docker run --help'."
)


def _daemon(
    info: dict[str, Any] | None, *, run_refusal: str | None = None
) -> Callable[[list[str]], tuple[int, str, str]]:
    """A Docker CLI whose ``docker info`` prints ``info`` (or fails when ``None``) and whose ``docker run`` refuses a
    ``--storage-opt`` with ``run_refusal``."""

    def responder(argv: list[str]) -> tuple[int, str, str]:
        if argv[1] == "info":
            return (0, json.dumps(info), "") if info is not None else (1, "", "Cannot connect to the Docker daemon")
        if argv[1] == "run" and run_refusal is not None and "--storage-opt" in argv:
            return (125, "", run_refusal)
        if argv[1] == "exec":
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    return responder


def _calls(rec: RunRecorder, subcommand: str) -> list[list[str]]:
    return [call["argv"] for call in rec.calls if call["argv"][1] == subcommand]


def _disk_limit_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "disk_gib" in r.getMessage()]


@pytest.mark.parametrize(
    ("info", "refusal"),
    [
        (OVERLAY2_ON_XFS, ""),
        (OVERLAY2_ON_EXT4, "storage driver 'overlay2' is on 'extfs', not on xfs"),
        ({"Driver": "overlay2"}, "storage driver 'overlay2' is on 'unknown', not on xfs"),
        (
            CONTAINERD_IMAGE_STORE,
            "the containerd image store (storage driver 'overlayfs') ignores a container size limit",
        ),
        (ROOTLESS_OVERLAY2_ON_XFS, "a rootless daemon sets no storage quota"),
        # Docker takes a size on these too, but counts it another way, so the provider does not send it.
        ({"Driver": "btrfs", "DriverStatus": [["Btrfs", ""]]}, "the storage driver is 'btrfs', not overlay2"),
        ({"Driver": "zfs", "DriverStatus": None}, "the storage driver is 'zfs', not overlay2"),
        ({"Driver": "vfs"}, "the storage driver is 'vfs', not overlay2"),
        # A CLI that answers `docker info` in another shape, such as podman's, names no storage driver.
        ({"host": {}, "store": {"graphDriverName": "overlay"}}, "the storage driver is 'unknown', not overlay2"),
    ],
)
def test_storage_driver_refusal(info: dict[str, Any], refusal: str) -> None:
    assert docker_provider._storage_driver_refusal(info) == refusal


async def test_create_without_a_disk_request_does_not_ask_the_daemon(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    provider, rec = _make_provider(monkeypatch, _daemon(OVERLAY2_ON_XFS))
    with caplog.at_level(logging.DEBUG, logger=docker_provider.LOGGER.name):
        await provider.create(SandboxSpec(image="ubuntu:22.04", resources={"cpu": 2, "memory_mib": 1024}))

    assert _calls(rec, "info") == []
    assert "--storage-opt" not in _calls(rec, "run")[0]
    assert "disk_gib" not in caplog.text


async def test_create_limits_the_writable_layer_where_the_daemon_enforces_it(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    provider, rec = _make_provider(monkeypatch, _daemon(OVERLAY2_ON_XFS))
    with caplog.at_level(logging.DEBUG, logger=docker_provider.LOGGER.name):
        await provider.create(SandboxSpec(image="ubuntu:22.04", resources={"disk_gib": 30}))
        await provider.create(SandboxSpec(image="ubuntu:22.04", resources={"disk_gib": 1}))

    first, second = _calls(rec, "run")
    assert _contains_seq(first, ["--storage-opt", "size=30G"])  # Docker reads G as GiB
    assert _contains_seq(second, ["--storage-opt", "size=1G"])
    assert first.index("--storage-opt") < first.index("ubuntu:22.04")
    assert _calls(rec, "info") == [[FAKE_BINARY, "info", "--format", "{{json .}}"]]  # asked once
    assert "disk_gib" not in caplog.text


@pytest.mark.parametrize("disk_gib", [0, -5])
async def test_create_rejects_a_disk_request_that_is_not_positive(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, disk_gib: int
) -> None:
    provider, rec = _make_provider(monkeypatch, _daemon(OVERLAY2_ON_EXT4))
    with pytest.raises(docker_provider.DockerCreateError, match=f"disk_gib must be greater than 0, got {disk_gib}"):
        await provider.create(SandboxSpec(image="ubuntu:22.04", resources={"disk_gib": disk_gib}))
    assert rec.calls == []


@pytest.mark.parametrize(
    ("info", "named"),
    [
        (OVERLAY2_ON_EXT4, "storage driver 'overlay2' is on 'extfs'"),
        (CONTAINERD_IMAGE_STORE, "the containerd image store"),
        (ROOTLESS_OVERLAY2_ON_XFS, "a rootless daemon"),
        ({"Driver": "btrfs"}, "the storage driver is 'btrfs', not overlay2"),
    ],
)
async def test_create_reports_once_a_disk_request_the_daemon_cannot_enforce(
    fake_binary: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    info: dict[str, Any],
    named: str,
) -> None:
    provider, rec = _make_provider(monkeypatch, _daemon(info))
    # Agents build a provider for each rollout, so a second provider must not repeat the report either.
    other, other_rec = _make_provider(monkeypatch, _daemon(info))
    with caplog.at_level(logging.DEBUG, logger=docker_provider.LOGGER.name):
        handle = await provider.create(SandboxSpec(image="ubuntu:22.04", resources={"disk_gib": 30, "cpu": 2}))
        await provider.create(SandboxSpec(image="python:3.13", resources={"disk_gib": 20}))
        await other.create(SandboxSpec(image="python:3.13", resources={"disk_gib": 20}))

    assert handle.sandbox_id.startswith(docker_provider.CONTAINER_NAME_PREFIX)  # the sandbox still starts
    runs = _calls(rec, "run") + _calls(other_rec, "run")
    assert len(runs) == 3 and not any("--storage-opt" in argv for argv in runs)
    assert _contains_seq(runs[0], ["--cpus", "2.0"])  # the other limits are still applied
    assert len(_calls(rec, "info")) == 1 and _calls(other_rec, "info") == []

    (warning,) = _disk_limit_warnings(caplog)
    assert "resources.disk_gib=30 for image='ubuntu:22.04' is not enforced" in warning
    assert named in warning
    assert "xfs mounted with pquota" in warning
    later = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG and "disk_gib=20" in r.getMessage()]
    assert len(later) == 2


async def test_create_starts_without_the_limit_when_docker_run_refuses_it(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # `docker info` cannot tell an xfs mounted with pquota from one without; `docker run` refuses on the latter.
    provider, rec = _make_provider(monkeypatch, _daemon(OVERLAY2_ON_XFS, run_refusal=PQUOTA_REFUSAL))
    with caplog.at_level(logging.DEBUG, logger=docker_provider.LOGGER.name):
        handle = await provider.create(SandboxSpec(image="ubuntu:22.04", resources={"disk_gib": 30, "cpu": 2}))
        await provider.create(SandboxSpec(image="ubuntu:22.04", resources={"disk_gib": 30}))

    refused, retried, later = _calls(rec, "run")
    assert _contains_seq(refused, ["--storage-opt", "size=30G"])
    assert retried == [arg for arg in refused if arg not in ("--storage-opt", "size=30G")]
    assert handle.sandbox_id in retried and _contains_seq(retried, ["--cpus", "2.0"])
    assert _calls(rec, "rm") == [[FAKE_BINARY, "rm", "-f", handle.sandbox_id]]  # the refused container is cleared
    assert "--storage-opt" not in later  # the daemon is not asked for a limit again
    (warning,) = _disk_limit_warnings(caplog)
    assert "resources.disk_gib=30 for image='ubuntu:22.04' is not enforced: the daemon refused the limit" in warning
    assert "supported only for overlay over xfs with 'pquota' mount option" in warning


async def test_create_fails_as_before_when_docker_run_fails_for_another_reason(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    provider, rec = _make_provider(monkeypatch, _daemon(OVERLAY2_ON_XFS, run_refusal="invalid reference format"))
    with caplog.at_level(logging.DEBUG, logger=docker_provider.LOGGER.name):
        with pytest.raises(docker_provider.DockerCreateError, match="invalid reference format"):
            await provider.create(SandboxSpec(image="ubuntu:22.04", resources={"disk_gib": 30}))

    assert len(_calls(rec, "run")) == 1  # not retried without the limit
    assert "disk_gib" not in caplog.text
    assert docker_provider._disk_limit_refusal == ""  # the daemon still counts as one that enforces the limit


async def test_a_docker_run_that_times_out_with_the_limit_is_not_taken_for_a_refusal(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if argv[1] == "run":
            # As DockerProvider._run words it: the timeout quotes the command, the option among its arguments.
            raise TimeoutError(f"docker command timed out after 600s: {argv}")
        if argv[1] == "inspect":
            return (1, "", "No such object")
        return _daemon(OVERLAY2_ON_XFS)(argv)

    provider, rec = _make_provider(monkeypatch, responder, create={"transport_retries": 0})
    with caplog.at_level(logging.DEBUG, logger=docker_provider.LOGGER.name):
        with pytest.raises(docker_provider.DockerCreateError, match="timed out") as raised:
            await provider.create(SandboxSpec(image="ubuntu:22.04", resources={"disk_gib": 30}))

    assert "--storage-opt" in str(raised.value)
    assert len(_calls(rec, "run")) == 1  # not retried without the limit
    assert "disk_gib" not in caplog.text
    assert docker_provider._disk_limit_refusal == ""


async def test_create_asks_again_after_docker_info_gave_no_answer(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    answers: list[dict[str, Any] | None] = [None, OVERLAY2_ON_XFS]

    def responder(argv: list[str]) -> tuple[int, str, str]:
        return _daemon(answers.pop(0) if argv[1] == "info" else OVERLAY2_ON_XFS)(argv)

    provider, rec = _make_provider(monkeypatch, responder)
    with caplog.at_level(logging.WARNING, logger=docker_provider.LOGGER.name):
        await provider.create(SandboxSpec(image="ubuntu:22.04", resources={"disk_gib": 30}))
        await provider.create(SandboxSpec(image="ubuntu:22.04", resources={"disk_gib": 30}))

    unlimited, limited = _calls(rec, "run")
    assert "--storage-opt" not in unlimited
    assert _contains_seq(limited, ["--storage-opt", "size=30G"])
    (warning,) = _disk_limit_warnings(caplog)
    assert "`docker info` did not describe the storage driver (code=1): Cannot connect to the Docker daemon" in warning


async def test_create_security_flags(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "exec" in argv:
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    provider, rec = _make_provider(
        monkeypatch,
        responder,
        create={
            "network": "none",
            "read_only": True,
            "cap_drop": ["ALL"],
            "security_opt": ["no-new-privileges"],
            "pids_limit": 512,
            "extra_run_args": ["--dns", "1.1.1.1"],
        },
    )
    await provider.create(SandboxSpec(image="ubuntu:22.04"))

    run_argv = rec.calls[0]["argv"]
    assert _contains_seq(run_argv, ["--network", "none"])
    assert "--read-only" in run_argv
    assert _contains_seq(run_argv, ["--cap-drop", "ALL"])
    assert _contains_seq(run_argv, ["--security-opt", "no-new-privileges"])
    assert _contains_seq(run_argv, ["--pids-limit", "512"])
    assert _contains_seq(run_argv, ["--dns", "1.1.1.1"])


async def test_create_no_init_when_disabled(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "exec" in argv:
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    provider, rec = _make_provider(monkeypatch, responder, create={"use_init": False})
    await provider.create(SandboxSpec(image="ubuntu:22.04"))
    assert "--init" not in rec.calls[0]["argv"]


async def test_create_uses_spec_entrypoint(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "exec" in argv:
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    provider, rec = _make_provider(monkeypatch, responder)
    await provider.create(SandboxSpec(image="ubuntu:22.04", entrypoint=["/bin/bash", "-lc", "serve"]))

    run_argv = rec.calls[0]["argv"]
    assert run_argv[-5:] == ["--entrypoint", "/bin/bash", "ubuntu:22.04", "-lc", "serve"]
    assert docker_provider.DEFAULT_KEEPALIVE_CMD not in run_argv


async def test_create_requires_image(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    with pytest.raises(docker_provider.DockerCreateError, match="image is required"):
        await provider.create(SandboxSpec(image=None))


async def test_create_run_failure_cleans_up(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "run" in argv:
            return (1, "", "boom")
        return (0, "", "")  # force-remove during cleanup

    provider, rec = _make_provider(monkeypatch, responder)
    with pytest.raises(docker_provider.DockerCreateError, match="failed"):
        await provider.create(SandboxSpec(image="ubuntu:22.04"))
    assert any(c["argv"][:3] == [FAKE_BINARY, "rm", "-f"] for c in rec.calls)


async def test_create_run_timeout_cleans_up(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "run" in argv:
            raise TimeoutError("slow")
        if "inspect" in argv:
            return (1, "", "No such object")
        return (0, "", "")

    provider, rec = _make_provider(
        monkeypatch,
        responder,
        create={"transport_retries": 0, "transport_retry_delay_s": 0},
    )
    with pytest.raises(docker_provider.DockerCreateError, match="timed out"):
        await provider.create(SandboxSpec(image="ubuntu:22.04"))
    assert any(c["argv"][:3] == [FAKE_BINARY, "rm", "-f"] for c in rec.calls)


async def test_create_recovers_container_after_lost_run_response(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "run" in argv:
            return (1, "", "Cannot connect to the Docker daemon")
        if "inspect" in argv:
            return (0, "1\tubuntu:22.04\trunning\n", "")
        if "exec" in argv:
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    provider, rec = _make_provider(
        monkeypatch,
        responder,
        create={"transport_retries": 2, "transport_retry_delay_s": 0},
    )
    handle = await provider.create(SandboxSpec(image="ubuntu:22.04"))

    assert handle.raw.image == "ubuntu:22.04"
    assert sum("run" in call["argv"] for call in rec.calls) == 1
    assert any("inspect" in call["argv"] for call in rec.calls)
    assert not any(call["argv"][:3] == [FAKE_BINARY, "rm", "-f"] for call in rec.calls)


async def test_create_finishes_start_after_run_leaves_owned_container_created(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = False

    def responder(argv: list[str]) -> tuple[int, str, str]:
        nonlocal started
        if "run" in argv:
            return (1, "cid\n", 'error during connect: Post "/containers/cid/start": EOF')
        if "start" in argv:
            started = True
            return (1, "", 'error during connect: Post "/containers/cid/start": EOF')
        if "inspect" in argv:
            state = "running" if started else "created"
            return (0, f"1\tubuntu:22.04\t{state}\n", "")
        if "exec" in argv:
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    provider, rec = _make_provider(
        monkeypatch,
        responder,
        create={"transport_retries": 2, "transport_retry_delay_s": 0},
    )
    handle = await provider.create(SandboxSpec(image="ubuntu:22.04"))

    assert handle.raw.image == "ubuntu:22.04"
    assert sum("run" in call["argv"] for call in rec.calls) == 1
    assert sum("start" in call["argv"] for call in rec.calls) == 1
    assert sum("inspect" in call["argv"] for call in rec.calls) >= 2
    assert not any(call["argv"][:3] == [FAKE_BINARY, "rm", "-f"] for call in rec.calls)


async def test_create_removes_owned_created_container_when_start_cannot_recover(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "run" in argv:
            return (1, "cid\n", 'error during connect: Post "/containers/cid/start": EOF')
        if "start" in argv:
            return (1, "", "port is already allocated")
        if "inspect" in argv:
            return (0, "1\tubuntu:22.04\tcreated\n", "")
        return (0, "", "")

    provider, rec = _make_provider(
        monkeypatch,
        responder,
        create={"transport_retries": 0, "transport_retry_delay_s": 0},
    )
    with pytest.raises(docker_provider.DockerCreateError, match="exact-name reconciliation"):
        await provider.create(SandboxSpec(image="ubuntu:22.04"))

    assert any("start" in call["argv"] for call in rec.calls)
    assert any(call["argv"][:3] == [FAKE_BINARY, "rm", "-f"] for call in rec.calls)


async def test_create_retries_same_name_when_transport_fails_before_create(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_attempts = 0

    def responder(argv: list[str]) -> tuple[int, str, str]:
        nonlocal run_attempts
        if "run" in argv:
            run_attempts += 1
            if run_attempts == 1:
                return (1, "", "Cannot connect to the Docker daemon")
            return (0, "cid", "")
        if "inspect" in argv:
            return (1, "", "No such object")
        if "exec" in argv:
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    provider, rec = _make_provider(
        monkeypatch,
        responder,
        create={"transport_retries": 1, "transport_retry_delay_s": 0},
    )
    handle = await provider.create(SandboxSpec(image="ubuntu:22.04"))

    run_calls = [call["argv"] for call in rec.calls if "run" in call["argv"]]
    assert len(run_calls) == 2
    assert run_calls[0] == run_calls[1]
    assert handle.sandbox_id == run_calls[0][4]


async def test_create_refuses_to_reconcile_unowned_name(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "run" in argv:
            return (1, "", "Cannot connect to the Docker daemon")
        if "inspect" in argv:
            return (0, "0\tubuntu:22.04\trunning\n", "")
        return (0, "", "")

    provider, rec = _make_provider(
        monkeypatch,
        responder,
        create={"transport_retries": 0, "transport_retry_delay_s": 0},
    )
    with pytest.raises(docker_provider.DockerCreateError, match="ownership/image mismatch"):
        await provider.create(SandboxSpec(image="ubuntu:22.04"))

    assert not any(call["argv"][:3] == [FAKE_BINARY, "rm", "-f"] for call in rec.calls)


async def test_create_probe_failure_cleans_up(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "run" in argv:
            return (0, "", "")
        if "exec" in argv:
            return (1, "", "probe broke")
        return (0, "", "")  # force-remove during cleanup

    provider, rec = _make_provider(monkeypatch, responder)
    with pytest.raises(docker_provider.DockerCreateVerificationError):
        await provider.create(SandboxSpec(image="ubuntu:22.04"))
    assert any(c["argv"][:3] == [FAKE_BINARY, "rm", "-f"] for c in rec.calls)


async def test_resolve_shell_configured_skips_probe(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, rec = _make_provider(monkeypatch, lambda argv: (0, "", ""), exec={"exec_shell": "/bin/zsh"})
    assert await provider._resolve_shell("c") == "/bin/zsh"
    assert rec.calls == []  # configured -> no probe


async def test_resolve_shell_autodetects_bash(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        return (0, "/bin/bash", "") if "command -v bash" in argv else (0, "", "")

    provider, _rec = _make_provider(monkeypatch, responder, exec={})
    assert await provider._resolve_shell("c") == "bash"


async def test_resolve_shell_falls_back_to_sh(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (1, "", "not found"), exec={})
    assert await provider._resolve_shell("c") == "sh"


async def test_resolve_shell_suppresses_probe_error(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(argv: list[str]) -> tuple[int, str, str]:
        raise TimeoutError("slow")

    provider, _rec = _make_provider(monkeypatch, boom, exec={})
    assert await provider._resolve_shell("c") == "sh"


async def test_create_autodetects_bash_shell(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "run" in argv:
            return (0, "cid", "")
        if "command -v bash" in argv:
            return (0, "/bin/bash", "")
        if "exec" in argv:
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    provider, _rec = _make_provider(monkeypatch, responder, exec={})
    handle = await provider.create(SandboxSpec(image="ubuntu:22.04"))
    assert handle.raw.shell == "bash"


async def test_create_provider_options_volumes_and_run_args(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "exec" in argv:
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    provider, rec = _make_provider(monkeypatch, responder)
    await provider.create(
        SandboxSpec(
            image="ubuntu:22.04",
            provider_options={"volumes": ["/h:/c", "/h2:/c2:ro"], "run_args": ["--dns", "8.8.8.8"]},
        )
    )
    run_argv = rec.calls[0]["argv"]
    assert _contains_seq(run_argv, ["-v", "/h:/c"])
    assert _contains_seq(run_argv, ["-v", "/h2:/c2:ro"])
    assert _contains_seq(run_argv, ["--dns", "8.8.8.8"])


async def test_create_provider_options_bad_type_raises(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    with pytest.raises(docker_provider.DockerCreateError, match="volumes"):
        await provider.create(SandboxSpec(image="ubuntu:22.04", provider_options={"volumes": 123}))


async def test_create_ttl_s_bounds_keepalive_and_self_removes(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        return (0, docker_provider.READY_PROBE_EXPECTED, "") if "exec" in argv else (0, "", "")

    provider, rec = _make_provider(monkeypatch, responder)
    await provider.create(SandboxSpec(image="ubuntu:22.04", ttl_s=90))
    run_argv = rec.calls[0]["argv"]
    assert "--rm" in run_argv
    assert run_argv[-5:] == ["--entrypoint", "/bin/sh", "ubuntu:22.04", "-c", "sleep 90"]


async def test_create_ttl_s_ignored_with_entrypoint(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        return (0, docker_provider.READY_PROBE_EXPECTED, "") if "exec" in argv else (0, "", "")

    provider, rec = _make_provider(monkeypatch, responder)
    with caplog.at_level("WARNING"):
        await provider.create(SandboxSpec(image="ubuntu:22.04", ttl_s=90, entrypoint=["/bin/bash", "-lc", "serve"]))
    assert "ttl_s is not enforced" in caplog.text
    run_argv = rec.calls[0]["argv"]
    assert "--rm" not in run_argv
    assert run_argv[-5:] == ["--entrypoint", "/bin/bash", "ubuntu:22.04", "-lc", "serve"]


# --------------------------------------------------------------------------- #
# exec
# --------------------------------------------------------------------------- #
async def test_create_does_not_pass_the_spec_user_to_docker_run(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # In overlay mode the Dockerfile's final USER may not exist in the base image yet, so `docker run --user`
    # would fail the create. The sandbox facade applies the default to every exec instead.
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "run" in argv:
            return (0, "cid", "")
        if "exec" in argv:
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    provider, rec = _make_provider(monkeypatch, responder)
    await provider.create(SandboxSpec(image="ubuntu:22.04", user="agent"))
    assert rec.calls[0]["argv"][:2] == [FAKE_BINARY, "run"]
    assert "--user" not in rec.calls[0]["argv"]


async def test_exec_normal_with_cwd_and_env(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, rec = _make_provider(monkeypatch, lambda argv: (0, "hello", ""))
    result = await provider.exec(_make_handle(), "echo hi", cwd="/work", env={"A": "b"})

    assert result.return_code == 0
    assert result.stdout == "hello"
    assert result.error_type is None

    argv = rec.calls[0]["argv"]
    assert argv[:2] == [FAKE_BINARY, "exec"]
    assert _contains_seq(argv, ["-w", "/work"])
    assert _contains_seq(argv, ["--env", "A=b"])
    assert argv[-4:] == ["nemo-gym-x", "sh", "-c", "echo hi"]
    assert rec.calls[0]["timeout_s"] == 180


async def test_exec_reapplies_create_env_and_overrides_call_env(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    handle = _make_handle(env={"A": "from-create", "B": "base"})

    await provider.exec(handle, "env", env={"A": "from-call"})

    argv = rec.calls[0]["argv"]
    assert _contains_seq(argv, ["--env", "A=from-call"])
    assert _contains_seq(argv, ["--env", "B=base"])
    assert "A=from-create" not in argv


async def test_exec_empty_streams_are_strings(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    result = await provider.exec(_make_handle(), "true")
    assert result.return_code == 0
    assert result.stdout == ""
    assert result.stderr == ""


async def test_exec_uses_handle_shell(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # exec runs under the shell resolved at create (bash for conda images that use `source`).
    provider, rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    await provider.exec(_make_handle(shell="bash"), "source x && echo hi")
    assert rec.calls[0]["argv"][-4:] == ["nemo-gym-x", "bash", "-c", "source x && echo hi"]


async def test_exec_hands_an_argument_list_to_docker_without_the_shell(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The list is the tail of the ``docker exec`` command line: the program's argv, with no ``<shell> -c``."""
    provider, rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    assert provider.exec_takes_argv()
    handle = _make_handle(shell="bash", env={"BASE": "1"})

    await provider.exec(handle, ("printf", "%s", "a;b $HOME"), cwd="/work", env={"KEY": "v"}, user="alice", stdin=b"")
    await provider.exec(handle, "printf %s $HOME", user="root")

    # User, environment, working directory and stdin are handled as for shell text.
    assert rec.calls[0]["argv"] == [
        fake_binary,
        "exec",
        "-i",
        "-w",
        "/work",
        "--env",
        "BASE=1",
        "--env",
        "KEY=v",
        "--user",
        "alice",
        "nemo-gym-x",
        "printf",
        "%s",
        "a;b $HOME",
    ]
    assert rec.calls[1]["argv"][-4:] == ["nemo-gym-x", "bash", "-c", "printf %s $HOME"]


@pytest.mark.parametrize(
    "user,expect_user_flag",
    [(None, None), ("root", "0"), (0, "0"), ("alice", "alice"), (1000, "1000")],
)
async def test_exec_user_mapping(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, user: Any, expect_user_flag: str | None
) -> None:
    provider, rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    await provider.exec(_make_handle(), "whoami", user=user)
    argv = rec.calls[0]["argv"]

    if expect_user_flag is None:
        assert "--user" not in argv
    else:
        assert _contains_seq(argv, ["--user", expect_user_flag])


async def test_exec_keeps_the_group_of_the_default_user(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review (round 14): the probe through the sandbox facade. A ``name:group`` default (Harbor's ``[agent].user``
    ``agent:shared``) must reach ``docker exec`` as ``--user agent:shared``, as Harbor's ``-u`` passes it, not as
    the name alone."""
    from nemo_gym.sandbox.api import AsyncSandbox

    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "run" in argv:
            return (0, "cid", "")
        if "exec" in argv:
            return (0, docker_provider.READY_PROBE_EXPECTED, "")
        return (0, "", "")

    provider, rec = _make_provider(monkeypatch, responder)
    sandbox = AsyncSandbox(provider)
    await sandbox.start(SandboxSpec(image="ubuntu:22.04", user="agent:shared"))
    await sandbox.exec("id")
    argv = rec.calls[-1]["argv"]
    assert argv[:2] == [FAKE_BINARY, "exec"]
    assert _contains_seq(argv, ["--user", "agent:shared"])
    # The default a running sandbox is switched to keeps its group the same way (a resolved `uid:gid`).
    sandbox.set_default_user("1000:1000")
    await sandbox.exec("id")
    assert _contains_seq(rec.calls[-1]["argv"], ["--user", "1000:1000"])


async def test_exec_passes_stdin(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, rec = _make_provider(monkeypatch, lambda argv: (0, "ok", ""))
    await provider.exec(_make_handle(), "cat", stdin=b"prompt-bytes")
    assert rec.calls[0]["stdin"] == b"prompt-bytes"
    assert "-i" in rec.calls[0]["argv"]


async def test_exec_timeout(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        raise TimeoutError("too slow")

    provider, _rec = _make_provider(monkeypatch, responder)
    result = await provider.exec(_make_handle(), "sleep 99", timeout_s=1)

    assert result.return_code == docker_provider.SANDBOX_RUNTIME_RETURN_CODE
    assert result.error_type == "timeout"
    assert result.stdout is None


async def test_exec_runtime_failure(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (1, "", "Error: No such container: nemo-gym-x"))
    result = await provider.exec(_make_handle(), "echo hi")

    assert result.return_code == docker_provider.SANDBOX_RUNTIME_RETURN_CODE
    assert result.error_type == "sandbox"
    assert "No such container" in result.stderr


async def test_exec_command_failure_is_not_runtime_error(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (2, "", "ls: cannot access"))
    result = await provider.exec(_make_handle(), "ls /nope")
    assert result.return_code == 2
    assert result.error_type is None


# --------------------------------------------------------------------------- #
# upload / download
# --------------------------------------------------------------------------- #
async def test_upload_builds_mkdir_and_cp(fake_binary: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    provider, rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    src = tmp_path / "src.txt"
    src.write_bytes(b"payload")

    await provider.upload_file(_make_handle(), src, "/etc/app.conf")

    exec_calls = [c for c in rec.calls if "exec" in c["argv"]]
    cp_calls = [c for c in rec.calls if "cp" in c["argv"]]
    assert exec_calls and "mkdir -p /etc" in exec_calls[0]["argv"][-1]
    assert _contains_seq(exec_calls[0]["argv"], ["--user", "0"])  # mkdir runs as root
    assert cp_calls[0]["argv"] == [FAKE_BINARY, "cp", str(src), "nemo-gym-x:/etc/app.conf"]


async def test_uploads_take_their_own_bound_not_the_exec_bound(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A running harness holds an exec slot for as long as it runs, so an upload (a rollout stop's marker) must not
    wait for one: both of its commands take the upload bound."""
    provider, rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    src = tmp_path / "src.txt"
    src.write_bytes(b"payload")

    await provider.upload_file(_make_handle(), src, "/session/expire.request")

    assert provider.uploads_independent_of_execs() is True
    assert [call["semaphore"] for call in rec.calls] == [provider._upload_semaphore] * 2
    assert provider._upload_semaphore is not provider._semaphore


async def test_an_upload_runs_while_a_command_holds_every_exec_slot(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider = docker_provider.DockerProvider(exec={"exec_shell": "sh", "concurrency": 1})
    started: list[list[str]] = []

    class _Process:
        returncode = 0
        pid = 1

        async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
            return b"", b""

    async def fake_exec(*argv: str, **_kwargs: Any) -> _Process:
        started.append(list(argv))
        return _Process()

    monkeypatch.setattr(docker_provider.asyncio, "create_subprocess_exec", fake_exec)
    src = tmp_path / "src.txt"
    src.write_bytes(b"payload")

    async with provider._semaphore:  # a harness's command holds the only exec slot
        await asyncio.wait_for(provider.upload_file(_make_handle(), src, "/session/expire.request"), timeout=5)

    assert [argv[1] for argv in started] == ["exec", "cp"]


async def test_upload_mkdir_timeout_raises_the_upload_error(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        if "exec" in argv:
            raise TimeoutError("docker command timed out")
        return 0, "", ""

    provider, _rec = _make_provider(monkeypatch, responder)
    src = tmp_path / "src.txt"
    src.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="mkdir parent.*timed out"):
        await provider.upload_file(_make_handle(), src, "/etc/app.conf")


async def test_upload_no_parent_skips_mkdir(fake_binary: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    provider, rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    src = tmp_path / "src.txt"
    src.write_bytes(b"payload")

    await provider.upload_file(_make_handle(), src, "out.txt")  # relative -> no parent dir

    assert not any("exec" in c["argv"] for c in rec.calls)
    assert rec.calls[0]["argv"] == [FAKE_BINARY, "cp", str(src), "nemo-gym-x:out.txt"]


async def test_upload_mkdir_failure_raises(fake_binary: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (1, "", "denied") if "exec" in argv else (0, "", ""))
    src = tmp_path / "src.txt"
    src.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="mkdir parent"):
        await provider.upload_file(_make_handle(), src, "/etc/app.conf")


async def test_upload_cp_failure_raises(fake_binary: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (0, "", "") if "exec" in argv else (1, "", "boom"))
    src = tmp_path / "src.txt"
    src.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="docker cp upload"):
        await provider.upload_file(_make_handle(), src, "/etc/app.conf")


async def test_download_builds_cp(fake_binary: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    provider, rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    dest = tmp_path / "nested" / "local.txt"

    await provider.download_file(_make_handle(), "/var/log/app.log", dest)

    assert dest.parent.exists()  # local parent created
    assert rec.calls[0]["argv"] == [FAKE_BINARY, "cp", "nemo-gym-x:/var/log/app.log", str(dest)]


async def test_download_cp_failure_raises(fake_binary: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (1, "", "missing"))
    with pytest.raises(RuntimeError, match="docker cp download"):
        await provider.download_file(_make_handle(), "/var/log/app.log", tmp_path / "local.txt")


@pytest.mark.parametrize(
    "stderr",
    [
        "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?",
        "Error response from daemon: No such container: nemo-gym-x",
        "Error response from daemon: container abc is not running",
        "error during connect: Get http://docker.sock/v1.41/containers: connection refused",
    ],
)
async def test_download_daemon_or_container_unavailable_is_a_typed_provider_failure(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stderr: str
) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (1, "", stderr))
    with pytest.raises(NgFailureEvent) as caught:
        await provider.download_file(_make_handle(), "/tmp/workspace.tar.gz", tmp_path / "local.tar.gz")

    assert caught.value.failure_kind == PROVIDER_UNAVAILABLE
    assert caught.value.operation == "download"
    assert caught.value.details.provider == "docker"
    assert caught.value.details.sandbox_id == "nemo-gym-x"


@pytest.mark.parametrize(
    "stderr",
    [
        "Error response from daemon: Could not find the file /tmp/workspace.tar.gz in container nemo-gym-x",
        "lstat /tmp/workspace.tar.gz: no such file or directory",
    ],
)
async def test_download_of_a_missing_file_stays_a_plain_error(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stderr: str
) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (1, "", stderr))
    with pytest.raises(RuntimeError, match="docker cp download") as caught:
        await provider.download_file(_make_handle(), "/tmp/workspace.tar.gz", tmp_path / "local.tar.gz")

    assert not isinstance(caught.value, NgFailureEvent)


# --------------------------------------------------------------------------- #
# status
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "state,expected",
    [
        ("running", SandboxStatus.RUNNING),
        ("created", SandboxStatus.STARTING),
        ("exited", SandboxStatus.STOPPED),
        ("weird", SandboxStatus.UNKNOWN),
    ],
)
async def test_status_maps_state(
    fake_binary: str, monkeypatch: pytest.MonkeyPatch, state: str, expected: SandboxStatus
) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (0, f"{state}\n", ""))
    assert await provider.status(_make_handle()) is expected


async def test_status_missing_container_is_stopped(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (1, "", "Error: No such object: nemo-gym-x"))
    assert await provider.status(_make_handle()) is SandboxStatus.STOPPED


async def test_status_other_error_is_unknown(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (1, "", "some daemon hiccup"))
    assert await provider.status(_make_handle()) is SandboxStatus.UNKNOWN


async def test_status_timeout_is_unknown(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        raise TimeoutError("slow")

    provider, _rec = _make_provider(monkeypatch, responder)
    assert await provider.status(_make_handle()) is SandboxStatus.UNKNOWN


async def test_endpoint_resolves_declared_dynamic_port(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, rec = _make_provider(
        monkeypatch,
        lambda argv: (0, "127.0.0.1:49153\n", ""),
    )
    resolved = await provider.endpoint(_make_handle(published_ports=(5000,)), 5000)
    assert resolved.endpoint == "http://127.0.0.1:49153"
    assert resolved.headers == {}
    assert rec.calls[0]["argv"] == [FAKE_BINARY, "port", "nemo-gym-x", "5000/tcp"]


async def test_endpoint_rejects_undeclared_or_missing_port(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    with pytest.raises(ValueError, match="was not declared"):
        await provider.endpoint(_make_handle(), 5000)
    with pytest.raises(RuntimeError, match="no host binding"):
        await provider.endpoint(_make_handle(published_ports=(5000,)), 5000)


# --------------------------------------------------------------------------- #
# close / aclose
# --------------------------------------------------------------------------- #
async def test_close_success(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    await provider.close(_make_handle())
    assert rec.calls[0]["argv"] == [FAKE_BINARY, "rm", "-f", "nemo-gym-x"]


async def test_close_missing_container_is_success(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (1, "", "No such container: nemo-gym-x"))
    await provider.close(_make_handle())  # does not raise


async def test_close_real_failure_raises(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (1, "", "permission denied"))
    with pytest.raises(RuntimeError, match="docker rm -f failed"):
        await provider.close(_make_handle())


async def test_close_timeout_raises(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def responder(argv: list[str]) -> tuple[int, str, str]:
        raise TimeoutError("slow")

    provider, _rec = _make_provider(monkeypatch, responder)
    with pytest.raises(TimeoutError):
        await provider.close(_make_handle())


async def test_aclose(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))
    assert await provider.aclose() is None


# --------------------------------------------------------------------------- #
# readiness probe
# --------------------------------------------------------------------------- #
async def test_verify_skipped_when_command_none(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (0, "", ""), probe={"command": None})

    async def boom(*_a: Any, **_k: Any) -> SandboxExecResult:
        raise AssertionError("exec should not be called when probe is disabled")

    monkeypatch.setattr(provider, "exec", boom)
    await provider._verify_created_handle(_make_handle())


async def test_verify_single_attempt_failure(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda argv: (0, "", ""))  # probe.deadline_s is None by default

    async def fail(*_a: Any, **_k: Any) -> SandboxExecResult:
        return SandboxExecResult(stdout="", stderr="nope", return_code=1)

    monkeypatch.setattr(provider, "exec", fail)
    with pytest.raises(docker_provider.DockerCreateVerificationError, match="failed readiness probe"):
        await provider._verify_created_handle(_make_handle())


async def test_verify_polls_until_stable(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(
        monkeypatch, lambda argv: (0, "", ""), probe={"deadline_s": 5, "stable_count": 2, "stable_delay_s": 0}
    )
    results = iter(
        [
            SandboxExecResult(stdout="", stderr="warming up", return_code=1),
            SandboxExecResult(stdout=docker_provider.READY_PROBE_EXPECTED, stderr="", return_code=0),
            SandboxExecResult(stdout=docker_provider.READY_PROBE_EXPECTED, stderr="", return_code=0),
        ]
    )

    async def fake_exec(*_a: Any, **_k: Any) -> SandboxExecResult:
        return next(results)

    monkeypatch.setattr(provider, "exec", fake_exec)
    await provider._verify_created_handle(_make_handle())


async def test_verify_deadline_exceeded(fake_binary: str, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _rec = _make_provider(
        monkeypatch, lambda argv: (0, "", ""), probe={"deadline_s": 0.01, "stable_delay_s": 0.02}
    )

    async def always_fail(*_a: Any, **_k: Any) -> SandboxExecResult:
        return SandboxExecResult(stdout="", stderr="nope", return_code=1)

    monkeypatch.setattr(provider, "exec", always_fail)
    with pytest.raises(docker_provider.DockerCreateVerificationError, match="within"):
        await provider._verify_created_handle(_make_handle())


# --------------------------------------------------------------------------- #
# _run against real lightweight binaries (exercises subprocess plumbing)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(shutil.which("echo") is None, reason="echo not available")
async def test_run_real_echo(fake_binary: str) -> None:
    provider = docker_provider.DockerProvider()
    code, out, err = await provider._run([shutil.which("echo"), "hi"], timeout_s=10)
    assert code == 0
    assert out.strip() == "hi"
    assert err == ""


@requires_sh
async def test_a_stop_cut_short_by_its_limit_kills_the_docker_command_and_can_be_retried(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The stop's limit (120 s) is shorter than the docker command's own (180 s): the limit must not leave
    # `docker rm -f` running.
    cli = stand_in_cli(tmp_path)
    monkeypatch.setattr(docker_provider, "_require_docker", lambda: str(cli.path))
    provider = docker_provider.DockerProvider()
    sandbox = AsyncSandbox(provider, SandboxSpec())
    sandbox._handle = _make_handle()
    sandbox._stopped = False

    with pytest.raises(TimeoutError):
        await sandbox.stop(timeout_s=0.5)
    assert not is_running(cli.last_pid())

    cli.hang.unlink()
    await sandbox.stop()
    assert sandbox._stopped


@requires_sh
async def test_a_cancelled_docker_command_is_killed(fake_binary: str, tmp_path: Path) -> None:
    cli = stand_in_cli(tmp_path)
    provider = docker_provider.DockerProvider()
    with anyio.move_on_after(0.5):
        await provider._run([str(cli.path)], timeout_s=None)
    assert not is_running(cli.last_pid())


@pytest.mark.skipif(shutil.which("cat") is None, reason="cat not available")
async def test_run_real_stdin(fake_binary: str) -> None:
    provider = docker_provider.DockerProvider()
    code, out, _err = await provider._run([shutil.which("cat")], timeout_s=10, stdin=b"piped")
    assert code == 0
    assert out == "piped"


@pytest.mark.skipif(shutil.which("sleep") is None, reason="sleep not available")
async def test_run_real_timeout(fake_binary: str) -> None:
    provider = docker_provider.DockerProvider()
    with pytest.raises(TimeoutError):
        await provider._run([shutil.which("sleep"), "5"], timeout_s=0.1)


# --------------------------------------------------------------------------- #
# Reattaching to a container another process created
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_serialize_handle_returns_only_the_sandbox_id(fake_binary: str) -> None:
    provider = docker_provider.DockerProvider(exec={"exec_shell": "sh"})
    handle = _make_handle(name="nemo-gym-a", image="img:1", shell="bash", env={"K": "v"}, published_ports=(8080,))

    descriptor = await provider.serialize_handle(handle)

    assert descriptor == {"sandbox_id": "nemo-gym-a"}


@pytest.mark.asyncio
async def test_connect_rebuilds_a_handle_for_a_running_container(
    monkeypatch: pytest.MonkeyPatch, fake_binary: str
) -> None:
    """A resources server creates the container; the agent server only gets the descriptor."""
    provider, rec = _make_provider(monkeypatch, lambda _argv: (0, "true\timg:1\n", ""))

    handle = await provider.connect({"sandbox_id": "nemo-gym-a"})

    assert handle.sandbox_id == "nemo-gym-a"
    assert handle.provider_name == "docker"
    assert handle.raw.image == "img:1"
    assert handle.raw.shell == "sh"
    assert handle.raw.env == {}
    assert _contains_seq(rec.calls[0]["argv"], ["inspect"])


@pytest.mark.asyncio
async def test_connect_carries_the_ports_serialize_layered_on(
    monkeypatch: pytest.MonkeyPatch, fake_binary: str
) -> None:
    """``AsyncSandbox.serialize()`` adds a top-level ``ports`` key; connect() must read it back."""
    provider, _rec = _make_provider(monkeypatch, lambda _argv: (0, "true\timg:1\n", ""))

    handle = await provider.connect({"sandbox_id": "nemo-gym-a", "ports": [8080]})

    assert handle.raw.published_ports == (8080,)


@pytest.mark.asyncio
async def test_connect_refuses_a_stopped_container(monkeypatch: pytest.MonkeyPatch, fake_binary: str) -> None:
    """Exec against a stopped container fails later and less clearly, so refuse here."""
    provider, _rec = _make_provider(monkeypatch, lambda _argv: (0, "false\timg:1\n", ""))

    with pytest.raises(docker_provider.DockerCreateError, match="not running"):
        await provider.connect({"sandbox_id": "nemo-gym-a"})


@pytest.mark.asyncio
async def test_connect_refuses_an_unknown_container(monkeypatch: pytest.MonkeyPatch, fake_binary: str) -> None:
    provider, _rec = _make_provider(monkeypatch, lambda _argv: (1, "", "No such object: nemo-gym-a\n"))

    with pytest.raises(docker_provider.DockerCreateError, match="No such object"):
        await provider.connect({"sandbox_id": "nemo-gym-a"})


@pytest.mark.asyncio
async def test_connect_requires_a_sandbox_id(fake_binary: str) -> None:
    provider = docker_provider.DockerProvider(exec={"exec_shell": "sh"})

    with pytest.raises(docker_provider.DockerCreateError, match="requires a sandbox_id"):
        await provider.connect({"image": "img:1"})


def test_service_options_and_pull_policy_become_run_flags(fake_binary: str) -> None:
    """M28: the Docker provider applies Compose's tmpfs, ulimits, sysctls, security_opt and pull_policy."""
    from nemo_gym.sandbox.providers import provider_service_option_fields

    provider = docker_provider.DockerProvider(exec={"exec_shell": "sh"})
    assert provider_service_option_fields("docker") == {"tmpfs", "ulimits", "sysctls", "security_opt"}
    assert provider.service_options() == {}
    assert provider.service_options(
        tmpfs=("/run", "/tmp:size=64m"),
        ulimits={"nofile": {"soft": 1024, "hard": 2048}, "nproc": 64},
        sysctls={"net.core.somaxconn": "1024"},
        security_opt=("seccomp=unconfined",),
    ) == {
        "run_args": [
            "--tmpfs",
            "/run",
            "--tmpfs",
            "/tmp:size=64m",
            "--ulimit",
            "nofile=1024:2048",
            "--ulimit",
            "nproc=64",
            "--sysctl",
            "net.core.somaxconn=1024",
            "--security-opt",
            "seccomp=unconfined",
        ]
    }
    with pytest.raises(ValueError, match="soft and hard"):
        provider.service_options(ulimits={"nofile": {"soft": 1}})
    assert provider.pull_policy_options("always") == {"run_args": ["--pull", "always"]}
    with pytest.raises(ValueError, match="always, missing or never"):
        provider.pull_policy_options("Always")


# --------------------------------------------------------------------------- #
# Disk limit against a real Docker daemon
# --------------------------------------------------------------------------- #
_DISK_LIMIT_IMAGE = os.environ.get("GYM_TEST_DOCKER_DISK_LIMIT_IMAGE")
real_docker_disk_limit = pytest.mark.skipif(
    shutil.which("docker") is None or not _DISK_LIMIT_IMAGE,
    reason="needs docker and GYM_TEST_DOCKER_DISK_LIMIT_IMAGE, an image with sh and dd such as busybox",
)


@contextlib.asynccontextmanager
async def _sandbox_asking_for_one_gib(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> AsyncIterator[tuple[AsyncSandbox, bool]]:
    """A sandbox on the real daemon that asks for ``disk_gib=1``, with a bind mount at ``/bind`` and a named volume
    at ``/vol``, and whether the daemon set the limit on its container."""
    docker = shutil.which("docker")
    volume = f"nemo-gym-disk-limit-{uuid.uuid4().hex[:12]}"
    bind = tmp_path / "bind"
    bind.mkdir()
    spec = SandboxSpec(
        image=_DISK_LIMIT_IMAGE,
        resources={"disk_gib": 1},
        provider_options={"volumes": [f"{bind}:/bind", f"{volume}:/vol"]},
    )
    sandbox = AsyncSandbox(docker_provider.DockerProvider())
    try:
        with caplog.at_level(logging.WARNING, logger=docker_provider.LOGGER.name):
            await sandbox.start(spec)
        inspect = subprocess.run(
            [docker, "inspect", "--format", "{{json .HostConfig.StorageOpt}}", sandbox._handle.sandbox_id],
            capture_output=True,
            text=True,
            timeout=60,
        )
        yield sandbox, (json.loads(inspect.stdout or "null") or {}).get("size") == "1G"
    finally:
        await sandbox.stop()
        subprocess.run([docker, "volume", "rm", "-f", volume], capture_output=True, timeout=60)


async def _write_mib(sandbox: AsyncSandbox, mib: int, path: str) -> SandboxExecResult:
    """Write ``mib`` MiB of random bytes to ``path`` in the sandbox, then remove the file."""
    result = await sandbox.exec(f"dd if=/dev/urandom of={path} bs=1M count={mib}", timeout_s=900)
    await sandbox.exec(f"rm -f {path}", timeout_s=120)
    return result


@real_docker_disk_limit
async def test_real_docker_limits_the_writable_layer_and_not_the_mounts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async with _sandbox_asking_for_one_gib(tmp_path, caplog) as (sandbox, limited):
        if not limited:
            pytest.skip("this Docker daemon does not enforce a container size limit")
        assert _disk_limit_warnings(caplog) == []
        assert (await _write_mib(sandbox, 200, "/within")).return_code == 0
        past = await _write_mib(sandbox, 1100, "/past")  # past the 1 GiB limit
        # The write itself failed for lack of space: a timeout or a failure to start `dd` is not the limit at work.
        assert past.error_type is None and past.return_code not in (None, 0), past
        output = (past.stderr or "") + (past.stdout or "")
        assert "No space left on device" in output or "Disk quota exceeded" in output, past
        assert (await _write_mib(sandbox, 1100, "/bind/past")).return_code == 0  # a bind mount is not covered
        assert (await _write_mib(sandbox, 1100, "/vol/past")).return_code == 0  # nor is a named volume
        assert (await _write_mib(sandbox, 200, "/again")).return_code == 0  # the sandbox outlives the failed write


@real_docker_disk_limit
async def test_real_docker_starts_and_reports_a_limit_the_daemon_cannot_enforce(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async with _sandbox_asking_for_one_gib(tmp_path, caplog) as (sandbox, limited):
        if limited:
            pytest.skip("this Docker daemon enforces a container size limit")
        (warning,) = _disk_limit_warnings(caplog)
        assert f"resources.disk_gib=1 for image={_DISK_LIMIT_IMAGE!r} is not enforced" in warning
        assert (await _write_mib(sandbox, 200, "/within")).return_code == 0
