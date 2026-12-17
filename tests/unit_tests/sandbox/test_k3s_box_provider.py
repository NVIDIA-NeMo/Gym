# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from nemo_gym.sandbox.providers import k3s_box
from nemo_gym.sandbox.providers.base import (
    SandboxCreateError,
    SandboxEndpoint,
    SandboxExecResult,
    SandboxHandle,
    SandboxSpec,
)
from nemo_gym.sandbox.providers.k3s_box.provider import (
    AS_OWNER,
    CNI_FILE,
    KIT_FILES,
    WRITE,
    K3sBoxProvider,
    _duration_s,
    _release_name,
)
from nemo_gym.sandbox.providers.registry import register_provider
from nemo_gym.sandbox.testing import FakeSandboxProvider


class RecordingBox(FakeSandboxProvider):
    """The inner provider: records every box command and upload, and answers from ``replies`` (substring -> result)."""

    name = "k3s_box_test_inner"
    last: "RecordingBox"

    def __init__(self) -> None:
        super().__init__()
        self.commands: list[str] = []
        self.uploads: list[str] = []
        self.specs: list[SandboxSpec] = []
        self.replies: dict[str, SandboxExecResult] = {}
        self.background: list[tuple[str, dict | None]] = []
        RecordingBox.last = self

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        self.specs.append(spec)
        return await super().create(spec)

    async def exec(self, handle, command, **kwargs) -> SandboxExecResult:
        self.commands.append(command)
        for text, result in self.replies.items():
            if text in command:
                return result
        return SandboxExecResult(stdout="pod/web-0\n" if " get pod " in command else "", stderr="", return_code=0)

    async def exec_with_background_services(self, handle, command, **kwargs) -> SandboxExecResult:
        self.background.append((command, kwargs.get("env")))
        return await self.exec(handle, command, **kwargs)

    async def endpoint(self, handle, port) -> SandboxEndpoint:
        return SandboxEndpoint(endpoint=f"https://osb.example/proxy/{port}", headers={"OPEN-SANDBOX-API-KEY": "k"})

    async def upload_file(self, handle, source_path, target_path) -> None:
        self.uploads.append(target_path)


register_provider(RecordingBox.name, RecordingBox, override=True)


def make_provider(tmp_path, **kwargs) -> K3sBoxProvider:
    kit = tmp_path / "kit"
    kit.mkdir(exist_ok=True)
    for name in (*KIT_FILES, CNI_FILE):
        (kit / name).write_text("x")
    (tmp_path / "bundles").mkdir(exist_ok=True)
    (tmp_path / "bundles" / "000--t").with_suffix(".tar").write_text("x")
    return K3sBoxProvider(
        inner={RecordingBox.name: {}},
        box_image="box:1",
        kit_files_dir=str(kit),
        image_bundle_dir=str(tmp_path / "bundles"),
        **kwargs,
    )


@pytest.fixture
def provider(tmp_path):
    return make_provider(tmp_path)


def helm_spec(tmp_path: Path, **helm) -> SandboxSpec:
    (tmp_path / "000--t" / "environment" / "chart").mkdir(parents=True, exist_ok=True)
    options = {
        "task_dir": str(tmp_path / "000--t"),
        "environment_dir": str(tmp_path / "000--t" / "environment"),
        "task_name": "org/fix-the-web",
        "chart_path": "chart",
        "namespace": "default",
        "values_files": ["task.values.yaml"],
        "helm_timeout": "600s",
        "ready_timeout_sec": 300,
        "main_selector": "app=web",
        "main_container": "main",
    } | helm
    return SandboxSpec(
        workdir="/home/agent",
        env={"OMP_NUM_THREADS": "8"},
        resources={"cpu": 8, "disk_gib": 40},
        provider_options={"helm": options, "network_policy": {"defaultAction": "allow"}},
    )


async def test_create_starts_a_deny_all_box_and_the_chart_then_resolves_one_pod(provider, tmp_path):
    handle = await provider.create(helm_spec(tmp_path))
    box = RecordingBox.last
    assert box.specs[0].image == "box:1" and box.specs[0].resources.disk_gib == 75
    assert box.specs[0].provider_options == {"network_policy": {"defaultAction": "deny", "egress": []}}
    assert "/tmp/sre/images.tar" in box.uploads and "/tmp/sre/kit/up.sh" in box.uploads
    install = next(c for c in box.commands if " helm " in c and " install " in c)
    assert "install hb-fix-the-web /tmp/sre/env/chart" in install and "-f /tmp/sre/env/task.values.yaml" in install
    assert any("wait --for=condition=Ready pod -l app=web --timeout=300s" in c for c in box.commands)
    assert (handle.raw.pod, handle.raw.container, handle.provider_name) == ("web-0", "main", "k3s_box")


async def test_a_spec_without_helm_settings_is_refused_before_any_box(provider):
    with pytest.raises(SandboxCreateError, match="Helm chart tasks only"):
        await provider.create(SandboxSpec(image="ubuntu:24.04"))


async def test_a_failed_install_closes_the_box(provider, tmp_path):
    spec = helm_spec(tmp_path)
    # The inner provider exists once K3sBoxProvider is built, so the failure is scripted before create runs.
    RecordingBox.last.replies[" install "] = SandboxExecResult(stdout="", stderr="chart broken", return_code=1)
    with pytest.raises(SandboxCreateError, match="helm install failed"):
        await provider.create(spec)
    assert RecordingBox.last.closed == ["fake-1"]


# The second stderr is OpenSandbox's: it adds its own error line after kubectl's.
@pytest.mark.parametrize("tail", ["\n", "\nCommandExecError: 3"])
async def test_exec_runs_in_the_pod_as_the_user_and_reads_the_commands_exit(provider, tmp_path, tail):
    handle = await provider.create(helm_spec(tmp_path))
    box = RecordingBox.last
    box.replies[" exec -i web-0"] = SandboxExecResult(
        stdout="out", stderr=f"boom\ncommand terminated with exit code 3{tail}", return_code=3
    )
    result = await provider.exec(handle, "make test", cwd="/home/agent", env={"A": "1"}, user="agent")
    sent = box.commands[-1]
    assert "kubectl -n default exec -i web-0 -c main -- runuser -u agent -- env OMP_NUM_THREADS=8 A=1 bash -c" in sent
    assert shlex.quote("cd /home/agent && make test") in sent
    assert (result.return_code, result.stderr, result.error_type) == (3, "boom", None)


async def test_a_kubectl_failure_is_a_connection_error_not_the_commands_exit(provider, tmp_path):
    handle = await provider.create(helm_spec(tmp_path))
    RecordingBox.last.replies[" exec -i web-0"] = SandboxExecResult(
        stdout="", stderr="error: unable to upgrade connection: container not found", return_code=1
    )
    result = await provider.exec(handle, "true")
    assert result.error_type == "connection"


async def test_a_handle_survives_serialize_and_connect(provider, tmp_path):
    handle = await provider.create(helm_spec(tmp_path))
    rebuilt = await provider.connect(await provider.serialize_handle(handle))
    assert rebuilt.raw == handle.raw


def test_release_name_and_helm_durations():
    assert _release_name("sre-world/frappe-07-deletes-jobs-fail") == "hb-frappe-07-deletes-jobs-fail"
    assert len(_release_name("x" * 80)) == 50
    assert (_duration_s("1800s"), _duration_s("1h30m")) == (1800, 5400)
    with pytest.raises(ValueError):
        _duration_s("30")


async def test_model_route_opens_the_tunnel_service_and_one_egress_allowance(tmp_path, monkeypatch):
    tunnels = []

    async def run_tunnel(url, headers, target, token, connected):
        tunnels.append((url, headers, target, token))
        connected.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(k3s_box.provider, "run_tunnel", run_tunnel)
    route = make_provider(tmp_path, model_route="127.0.0.1:18090")
    handle = await route.create(helm_spec(tmp_path))
    box = RecordingBox.last
    assert box.specs[0].ports == (9000,) and box.specs[0].provider_options["network_policy"]["egress"] == []
    [(url, headers, target, token)] = tunnels
    assert (url, headers, target) == (
        "wss://osb.example/proxy/9000",
        {"OPEN-SANDBOX-API-KEY": "k"},
        ("127.0.0.1", 18090),
    )
    server = next((c, env) for c, env in box.background if "tunnel_server.py" in c)
    assert server[1] == {"K3S_BOX_TUNNEL_TOKEN": token} and token not in server[0]
    applied = [json.loads(shlex.split(c)[2])["items"] for c in box.commands if "kubectl apply" in c]
    assert [i["kind"] for i in applied[0]] == ["Namespace", "Service", "Endpoints"]
    [policy] = applied[1]
    assert policy["spec"]["podSelector"] == {"matchLabels": {"app": "web"}}
    assert policy["spec"]["egress"][0]["to"] == [{"ipBlock": {"cidr": "10.99.0.2/32"}}]
    assert box.commands.index(next(c for c in box.commands if " install " in c)) < box.commands.index(
        next(c for c in box.commands if "NetworkPolicy" in c)
    )
    await route.close(handle)
    assert route._tunnels == {}


def test_transfers_run_as_the_owner_of_the_deepest_existing_directory(tmp_path):
    # The scripts as the main pod runs them, with a runuser stand-in that records the user and runs the command.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "runuser").write_text('#!/bin/sh\necho "$2" >> "$RUNUSER_LOG"; shift 3; exec "$@"\n')
    (bin_dir / "runuser").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "RUNUSER_LOG": str(tmp_path / "users")}
    owned = tmp_path / "session"
    owned.mkdir()
    source = tmp_path / "runner.sh"
    source.write_text("echo hi\n")
    target = owned / "new" / "runner.sh"
    write = ["sh", "-c", AS_OWNER, "sh", str(target.parent), "sh", "-c", WRITE, "sh", str(target), "755"]
    subprocess.run(write, stdin=source.open("rb"), env=env, check=True)
    read = subprocess.run(
        ["sh", "-c", AS_OWNER, "sh", str(target), "cat", "--", str(target)], env=env, check=True, capture_output=True
    )
    assert read.stdout == b"echo hi\n" and target.stat().st_mode & 0o777 == 0o755
    # Each transfer ran as the owner of the nearest directory that existed (this test's user, not root).
    assert (tmp_path / "users").read_text().split() == [owned.owner(), target.owner()]


async def test_upload_and_download_go_through_the_owner_script(tmp_path):
    provider = make_provider(tmp_path)
    handle = await provider.create(helm_spec(tmp_path))
    box = RecordingBox.last
    source = tmp_path / "f.sh"
    source.write_text("x")
    source.chmod(0o640)
    await provider.upload_file(handle, source, "/tmp/s/f.sh")
    await provider.download_file(handle, "/tmp/s/out.json", tmp_path / "out.json")
    up = next(c for c in box.commands if "cat >" in c)
    down = next(c for c in box.commands if " cat -- " in c)
    assert shlex.quote(AS_OWNER) in up and " sh /tmp/s " in up and "/tmp/s/f.sh 640 < /tmp/sre/stage-" in up
    assert " sh /tmp/s/out.json cat -- /tmp/s/out.json > /tmp/sre/fetch-" in down
