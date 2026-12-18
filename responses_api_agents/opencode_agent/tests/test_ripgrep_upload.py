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
"""A sandbox without a working rg gets the agent server's pinned ripgrep; one with a working rg keeps it."""

import hashlib
import io
import tarfile

import pytest

from responses_api_agents.opencode_agent import app, ripgrep
from responses_api_agents.opencode_agent.ripgrep import RIPGREP_VERSION, UnsupportedRipgrepPlatform, host_ripgrep
from responses_api_agents.opencode_agent.tests.test_sandbox_extensions import (
    episode,
    index,
    intercept,
    positional,
    record,
    result,
    seed_status,
)
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import setup  # noqa: F401


RG_PROBE = "rg --version >/dev/null"
# The staging step's health check of its pinned copy.
STAGE = '"$3" --version'
RG = b"#!/bin/sh\necho 'ripgrep 15.1.0'\n"


def missing_rg(sandbox, machine="x86_64"):
    """Answer the rg probe as a sandbox whose task PATH has no working rg."""

    async def reply(command, **_):
        return result(app._RIPGREP_MISSING, stdout=f"{machine}\n")

    intercept(sandbox, RG_PROBE, reply)


def host_rg(monkeypatch, tmp_path):
    """Serve RG as the agent server's cached ripgrep and record the machines asked for."""
    path = tmp_path / "rg"
    path.write_bytes(RG)
    asked = []

    async def fake(machine, **_):
        asked.append(machine)
        return path, hashlib.sha256(RG).hexdigest()

    monkeypatch.setattr(app, "host_ripgrep", fake)
    return asked


async def test_a_missing_rg_is_uploaded_from_the_agent_server_and_staged_as_a_pin(setup, monkeypatch, tmp_path):
    agent, sandbox = setup
    missing_rg(sandbox)
    asked = host_rg(monkeypatch, tmp_path)
    events = record(sandbox)
    response, _ = await episode(agent, sandbox)
    assert response.status == "completed"
    assert asked == ["x86_64"]
    directory = sandbox.directory
    upload = f"{directory}/ripgrep-upload/rg"
    assert sandbox.files[upload] == RG.decode()
    probe, install = index(events, RG_PROBE), index(events, "install_opencode_runtime.sh")
    assert probe < install
    # The upload replaces the installer's package install, and is checked and staged where OpenCode looks.
    assert events[install].startswith("NG_OPENCODE_SKIP_RIPGREP=1 bash ")
    stage = index(events, STAGE)
    assert install < stage
    assert positional(events[stage]) == [
        upload,
        hashlib.sha256(RG).hexdigest(),
        f"{directory}/cache/opencode/bin/.pinned-rg",
        f"{directory}/cache/opencode/bin/rg",
    ]


async def test_a_working_rg_on_the_task_path_skips_the_upload(setup, monkeypatch, tmp_path):
    agent, sandbox = setup
    asked = host_rg(monkeypatch, tmp_path)
    agent.config.sandbox_path_prefix = ["/opt/tools/bin"]
    events = record(sandbox)
    response, _ = await episode(agent, sandbox)
    assert response.status == "completed"
    assert asked == []
    assert not any(path.endswith("/ripgrep-upload/rg") for path in sandbox.files)
    # The probe looks on the same PATH as the task, prefix first.
    assert events[index(events, RG_PROBE)].startswith('PATH=/opt/tools/bin:"$PATH"\n')
    assert not any("NG_OPENCODE_SKIP_RIPGREP" in event for event in events)


@pytest.mark.parametrize(
    "settings", [{"sandbox_ripgrep_upload": False}, {"sandbox_ripgrep_download": True}], ids=["off", "download"]
)
async def test_turning_the_upload_off_leaves_rg_to_the_installer(setup, monkeypatch, tmp_path, settings):
    agent, sandbox = setup
    missing_rg(sandbox)
    asked = host_rg(monkeypatch, tmp_path)
    for name, value in settings.items():
        setattr(agent.config, name, value)
    events = record(sandbox)
    response, _ = await episode(agent, sandbox)
    assert response.status == "completed"
    assert asked == [] and not any(RG_PROBE in event for event in events)


async def test_a_pinned_rg_is_used_without_probing(setup, monkeypatch, tmp_path):
    agent, sandbox = setup
    asked = host_rg(monkeypatch, tmp_path)
    agent.config.sandbox_ripgrep_path = "/mnt/cache/rg"
    agent.config.sandbox_ripgrep_sha256 = "ab" * 32
    events = record(sandbox)
    response, _ = await episode(agent, sandbox)
    assert response.status == "completed"
    assert asked == [] and not any(RG_PROBE in event for event in events)


def test_a_machine_without_a_pinned_release_refuses_the_seed(setup):
    agent, sandbox = setup
    missing_rg(sandbox, machine="s390x")
    response = seed_status(agent, raise_server_exceptions=False)
    assert response.status_code == 422
    assert "No pinned ripgrep 15.1.0 for sandbox machine 's390x'" in response.text
    assert "sandbox_ripgrep_path" in response.text


def release_archive(target, data=RG):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        info = tarfile.TarInfo(f"ripgrep-{RIPGREP_VERSION}-{target}/rg")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class Response:
    def __init__(self, data):
        self.data = data

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    def raise_for_status(self):
        pass

    async def read(self):
        return self.data


def serve(monkeypatch, archives):
    """Serve ``archives`` (target -> bytes) as the GitHub release downloads, recording the URLs fetched."""
    fetched = []

    async def fake_request(method, url, **_):
        fetched.append(url)
        target = url.rsplit(f"ripgrep-{RIPGREP_VERSION}-", 1)[1].removesuffix(".tar.gz")
        return Response(archives[target])

    monkeypatch.setattr(ripgrep, "request", fake_request)
    return fetched


async def test_the_host_downloads_once_checks_the_archive_and_extracts_rg(monkeypatch, tmp_path):
    archive = release_archive("x86_64-unknown-linux-musl")
    monkeypatch.setitem(
        ripgrep.RIPGREP_RELEASES, "x86_64", ("x86_64-unknown-linux-musl", hashlib.sha256(archive).hexdigest())
    )
    fetched = serve(monkeypatch, {"x86_64-unknown-linux-musl": archive})
    path, digest = await host_ripgrep("x86_64", cache_dir=tmp_path)
    assert path.read_bytes() == RG and digest == hashlib.sha256(RG).hexdigest()
    assert path.stat().st_mode & 0o111
    assert fetched == [
        f"https://github.com/BurntSushi/ripgrep/releases/download/{RIPGREP_VERSION}/"
        f"ripgrep-{RIPGREP_VERSION}-x86_64-unknown-linux-musl.tar.gz"
    ]
    # A cached archive that still matches its pin is reused, and a changed rg is replaced from it.
    path.write_bytes(b"tampered")
    assert await host_ripgrep("x86_64", cache_dir=tmp_path) == (path, digest)
    assert path.read_bytes() == RG and len(fetched) == 1


async def test_an_archive_that_differs_from_its_pin_is_refused_and_not_cached(monkeypatch, tmp_path):
    serve(monkeypatch, {"x86_64-unknown-linux-musl": release_archive("x86_64-unknown-linux-musl", b"other")})
    with pytest.raises(ValueError, match="expected " + ripgrep.RIPGREP_RELEASES["x86_64"][1]):
        await host_ripgrep("x86_64", cache_dir=tmp_path)
    assert not any(path.is_file() for path in tmp_path.rglob("*"))


async def test_an_unknown_machine_has_no_release(tmp_path):
    with pytest.raises(UnsupportedRipgrepPlatform, match="supported: aarch64, x86_64"):
        await host_ripgrep("riscv64", cache_dir=tmp_path)
