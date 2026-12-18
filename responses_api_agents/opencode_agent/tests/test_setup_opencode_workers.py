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
"""Several worker processes share one local OpenCode install."""

import io
import multiprocessing
import os
import shutil
import tarfile
import time
from pathlib import Path

import pytest

from responses_api_agents.opencode_agent import setup_opencode as setup


def _executable(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A host with a system npm whose global prefix is not on PATH, and no opencode yet."""
    monkeypatch.setattr(setup, "_LOCAL_PREFIX", tmp_path / ".opencode_node")
    monkeypatch.setattr(setup, "_INSTALL_LOCK", tmp_path / ".opencode_node.lock", raising=False)
    monkeypatch.setattr(setup, "_INSTALL_RECORD", tmp_path / ".opencode_node.installed", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    _executable(tmp_path / "system" / "npm", f"echo {tmp_path / 'npm-global'}\n")
    monkeypatch.setenv("PATH", str(tmp_path / "system"))

    def npm_install(npm_bin: str, version: str | None) -> None:
        with (tmp_path / "installs").open("a") as log:
            log.write(f"{os.getpid()}\n")
        # Long enough for the other worker to reach the install while this one is still in it.
        time.sleep(0.5)
        _executable(tmp_path / "npm-global" / "bin" / "opencode", "echo 1.2.3\n")

    monkeypatch.setattr(setup, "_npm_install", npm_install)
    return tmp_path


def _first_local_call(results: "multiprocessing.Queue[str]") -> None:
    try:
        setup.ensure_opencode("1.2.3")
        results.put(shutil.which("opencode") or "not on PATH")
    except Exception as error:
        results.put(repr(error))


def test_concurrent_first_calls_in_two_workers_install_once(host: Path) -> None:
    context = multiprocessing.get_context("fork")
    results = context.Queue()
    workers = [context.Process(target=_first_local_call, args=(results,)) for _ in range(2)]
    for worker in workers:
        worker.start()
    found = [results.get(timeout=60) for _ in workers]
    for worker in workers:
        worker.join(timeout=60)

    # Both workers can run the tool, and only one of them installed it.
    assert found == [str(host / "npm-global" / "bin" / "opencode")] * 2
    assert len((host / "installs").read_text().splitlines()) == 1


def test_an_interrupted_node_toolchain_is_unpacked_again(host: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = host / ".opencode_node"
    # An extraction that stopped before it finished: node is there, npm is not.
    _executable(prefix / "bin" / "node", "")

    def download(url: str, destination: Path) -> None:
        with tarfile.open(destination, "w:xz") as archive:
            for name in ("node", "npm"):
                info = tarfile.TarInfo(f"node-v1-linux-x64/bin/{name}")
                info.size = len(b"#!/bin/sh\n")
                info.mode = 0o755
                archive.addfile(info, io.BytesIO(b"#!/bin/sh\n"))

    monkeypatch.setattr(setup.urllib.request, "urlretrieve", download)

    assert setup._install_node_locally() == prefix / "bin"
    assert (prefix / "bin" / "npm").is_file()

    # A finished toolchain is reused without another download.
    monkeypatch.setattr(setup.urllib.request, "urlretrieve", lambda url, destination: pytest.fail("downloaded again"))
    assert setup._install_node_locally() == prefix / "bin"


def test_a_new_pin_reinstalls_instead_of_adopting_the_old_install(host: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def npm_install(npm_bin: str, version: str | None) -> None:
        with (host / "installs").open("a") as log:
            log.write(f"{version}\n")
        _executable(host / "npm-global" / "bin" / "opencode", f"echo {version}\n")

    monkeypatch.setattr(setup, "_npm_install", npm_install)
    setup.ensure_opencode("1.2.3")

    # A later process, whose PATH does not hold the earlier install, asks for the next pinned release.
    monkeypatch.setenv("PATH", str(host / "system"))
    setup.ensure_opencode("1.2.4")

    assert (host / "installs").read_text().splitlines() == ["1.2.3", "1.2.4"]
    assert setup.installed_opencode_version() == "1.2.4"
