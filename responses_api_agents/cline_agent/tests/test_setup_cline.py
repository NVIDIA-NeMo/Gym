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

import multiprocessing
import os
import time
from multiprocessing.synchronize import Barrier
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from responses_api_agents.cline_agent import setup_cline
from responses_api_agents.cline_agent.setup_cline import _cline_version, ensure_cline


@pytest.fixture(autouse=True)
def isolated_install_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setup_cline, "_LOCAL_PREFIX", tmp_path / ".cline_node")
    monkeypatch.setattr(setup_cline, "_INSTALL_LOCK", tmp_path / "cline.install.lock")
    monkeypatch.setattr(setup_cline, "_INSTALL_RECORD", tmp_path / "cline.installed.json")


def _install_in_worker(start: Barrier) -> None:
    start.wait(timeout=10)
    ensure_cline("3.0.55")


@pytest.mark.parametrize("system_npm", [True, False])
def test_workers_share_one_install_and_adopt_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system_npm: bool
) -> None:
    bin_dir = tmp_path / "npm" / "bin"
    cline = bin_dir / "cline"
    installs = tmp_path / "installs"

    def provision_node(destination: Path) -> Path:
        destination.mkdir(parents=True, exist_ok=True)
        for name, body in (("node", "printf 'Cline CLI 3.0.55\\n'"), ("npm", "exit 0")):
            executable = destination / name
            executable.write_text(f"#!/bin/sh\n{body}\n")
            executable.chmod(0o755)
        return destination

    def install(_npm: str, version: str | None) -> None:
        assert version == "3.0.55"
        with installs.open("a") as log:
            log.write("install\n")
        time.sleep(0.1)
        bin_dir.mkdir(parents=True, exist_ok=True)
        # Exercise the real version probe: finding Cline is insufficient unless PATH also has Node.
        cline.write_text("#!/usr/bin/env node\n")
        cline.chmod(0o755)

    system_bin = provision_node(tmp_path / "system" / "bin") if system_npm else tmp_path / "empty"
    monkeypatch.setenv("PATH", str(system_bin))
    monkeypatch.setattr(setup_cline.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(
        setup_cline, "_install_node_locally", lambda: provision_node(setup_cline._LOCAL_PREFIX / "bin")
    )
    monkeypatch.setattr(setup_cline, "_npm_install", install)
    monkeypatch.setattr(setup_cline, "_npm_global_bin", lambda _: str(bin_dir))
    context = multiprocessing.get_context("fork")
    start = context.Barrier(2)
    workers = [context.Process(target=_install_in_worker, args=(start,)) for _ in range(2)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=15)
        assert [worker.exitcode for worker in workers] == [0, 0]
        assert installs.read_text().splitlines() == ["install"]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)


def test_cline_version_parses_cli_output() -> None:
    result = SimpleNamespace(returncode=0, stdout="Cline CLI 3.0.55\n", stderr="")
    with patch("responses_api_agents.cline_agent.setup_cline.subprocess.run", return_value=result):
        assert _cline_version("/usr/bin/cline") == "3.0.55"


def test_version_probe_disables_auto_update(monkeypatch: pytest.MonkeyPatch) -> None:
    # Every `cline` call, `--version` included, arms Cline's self-update: on exit it spawns a
    # detached `npm update -g cline` that replaces the pinned install and briefly removes the
    # binary under concurrent task spawns. Only the exact value "1" turns it off.
    monkeypatch.setenv("CLINE_NO_AUTO_UPDATE", "0")
    result = SimpleNamespace(returncode=0, stdout="3.0.55\n", stderr="")
    with patch("responses_api_agents.cline_agent.setup_cline.subprocess.run", return_value=result) as run:
        assert _cline_version("/usr/bin/cline") == "3.0.55"
    assert run.call_args.kwargs["env"]["CLINE_NO_AUTO_UPDATE"] == "1"
    assert os.environ["CLINE_NO_AUTO_UPDATE"] == "0"


def test_selected_pin_reuses_preinstalled_cline_on_offline_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEMO_GYM_SELECTED_NPM_CLI", "cline")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    cline = tmp_path / "cline"
    cline.write_text('#!/bin/sh\n[ "$CLINE_NO_AUTO_UPDATE" = 1 ] && echo "Cline CLI 3.0.55"\n')
    cline.chmod(0o755)
    monkeypatch.setattr(setup_cline, "_install_node_locally", lambda: pytest.fail("unexpected Node download"))

    ensure_cline("3.0.55")
    assert os.environ["PATH"] == str(tmp_path)


def test_exact_existing_version_is_reused() -> None:
    with (
        patch("responses_api_agents.cline_agent.setup_cline.shutil.which", return_value="/usr/bin/cline"),
        patch("responses_api_agents.cline_agent.setup_cline._cline_version", return_value="3.0.55"),
        patch("responses_api_agents.cline_agent.setup_cline._npm_install") as npm_install,
    ):
        ensure_cline("3.0.55")
    npm_install.assert_not_called()


def test_stale_existing_version_is_replaced(tmp_path: Path) -> None:
    installed = False

    def which(command: str) -> str | None:
        if command == "npm":
            return "/usr/bin/npm"
        if command == "cline":
            return "/opt/new/bin/cline" if installed else "/usr/bin/cline"
        return None

    def install(_npm: str, version: str | None) -> None:
        nonlocal installed
        assert version == "3.0.55"
        installed = True

    def version(binary: str) -> str:
        return "3.0.55" if binary == "/opt/new/bin/cline" else "3.0.13"

    with (
        patch("responses_api_agents.cline_agent.setup_cline.Path.home", return_value=tmp_path),
        patch("responses_api_agents.cline_agent.setup_cline.shutil.which", side_effect=which),
        patch("responses_api_agents.cline_agent.setup_cline._cline_version", side_effect=version),
        patch("responses_api_agents.cline_agent.setup_cline._npm_install", side_effect=install) as npm_install,
        patch("responses_api_agents.cline_agent.setup_cline._npm_global_bin", return_value=None),
    ):
        ensure_cline("3.0.55")
    npm_install.assert_called_once_with("/usr/bin/npm", "3.0.55")


def test_install_that_does_not_satisfy_pin_fails(tmp_path: Path) -> None:
    def which(command: str) -> str | None:
        return {"cline": "/usr/bin/cline", "npm": "/usr/bin/npm"}.get(command)

    with (
        patch("responses_api_agents.cline_agent.setup_cline.Path.home", return_value=tmp_path),
        patch("responses_api_agents.cline_agent.setup_cline.shutil.which", side_effect=which),
        patch("responses_api_agents.cline_agent.setup_cline._cline_version", return_value="3.0.13"),
        patch("responses_api_agents.cline_agent.setup_cline._npm_install"),
        patch("responses_api_agents.cline_agent.setup_cline._npm_global_bin", return_value=None),
        pytest.raises(RuntimeError, match="expected '3.0.55'"),
    ):
        ensure_cline("3.0.55")
