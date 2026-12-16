# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import shlex
from pathlib import Path

import pytest

from nemo_gym.sandbox.providers.base import SandboxCreateError, SandboxExecResult, SandboxHandle, SandboxSpec
from nemo_gym.sandbox.providers.k3s_box.provider import CNI_FILE, KIT_FILES, K3sBoxProvider, _duration_s, _release_name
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

    exec_with_background_services = exec

    async def upload_file(self, handle, source_path, target_path) -> None:
        self.uploads.append(target_path)


register_provider(RecordingBox.name, RecordingBox, override=True)


@pytest.fixture
def provider(tmp_path):
    kit = tmp_path / "kit"
    kit.mkdir()
    for name in (*KIT_FILES, CNI_FILE):
        (kit / name).write_text("x")
    (tmp_path / "bundles").mkdir()
    (tmp_path / "bundles" / "000--t").with_suffix(".tar").write_text("x")
    return K3sBoxProvider(
        inner={RecordingBox.name: {}},
        box_image="box:1",
        kit_files_dir=str(kit),
        image_bundle_dir=str(tmp_path / "bundles"),
    )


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


async def test_exec_runs_in_the_pod_as_the_user_and_reads_the_commands_exit(provider, tmp_path):
    handle = await provider.create(helm_spec(tmp_path))
    box = RecordingBox.last
    box.replies[" exec -i web-0"] = SandboxExecResult(
        stdout="out", stderr="boom\ncommand terminated with exit code 3\n", return_code=3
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
