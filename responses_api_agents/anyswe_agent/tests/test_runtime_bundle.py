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
"""Building and packing the ``auto`` agent runtime bundle."""

import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest

from responses_api_agents.anyswe_agent import app as anyswe_app
from responses_api_agents.anyswe_agent.app import GymAgentHarnessProcessor, _pack_runtime
from responses_api_agents.anyswe_agent.tests.test_app import _config


class TestRuntimeBundle:
    def test_selected_pi_release_gets_its_own_reusable_install(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(anyswe_app, "__file__", str(tmp_path / "app.py"))
        monkeypatch.setattr(anyswe_app, "PARENT_DIR", tmp_path)
        scripts = tmp_path / "setup_scripts"
        scripts.mkdir()
        (scripts / "pi_agent_deps.sh").write_text('echo "$PI_VERSION" >> "$DEPS_DIR/installs"')
        cfg = _config(agent_server_module="responses_api_agents.pi_agent.app", agent_kwargs={"pi_version": "1.5.2"})
        processor = GymAgentHarnessProcessor(config=cfg)
        first = processor.setup()
        cfg.agent_kwargs["pi_version"] = "0.80.2"
        second = processor.setup()
        cfg.agent_kwargs["pi_version"] = "1.5.2"
        assert processor.setup() == first
        assert (first / "installs").read_text().splitlines() == ["1.5.2"]
        assert (second / "installs").read_text().splitlines() == ["0.80.2"]

    def test_recipe_changes_when_nemo_gym_changes(self, tmp_path: Path) -> None:
        (tmp_path / "nemo_gym" / "token_id_capture").mkdir(parents=True)
        library_file = tmp_path / "nemo_gym" / "token_id_capture" / "lineage.py"
        library_file.write_text("VERSION = 1\n")
        (tmp_path / "pyproject.toml").write_text("[project]\n")
        processor = GymAgentHarnessProcessor(config=_config(agent_server_module="responses_api_agents.x_agent.app"))

        with patch.object(anyswe_app, "PARENT_DIR", tmp_path):
            before = processor._recipe()
            assert processor._recipe() == before
            library_file.write_text("VERSION = 2\n")
            after_library_change = processor._recipe()
            (tmp_path / "pyproject.toml").write_text("[project]\nversion = '2'\n")
            after_pyproject_change = processor._recipe()

        assert len({before, after_library_change, after_pyproject_change}) == 3

    def test_concurrent_archive_rebuilds_do_not_collide(self, tmp_path: Path) -> None:
        deps = tmp_path / "deps"
        (deps / "bin").mkdir(parents=True)
        (deps / "bin" / "python").write_text("#!/bin/sh\n")
        archive_path = tmp_path / ".deps.tar.gz"
        real_open = tarfile.open
        raced = []

        class _RacingArchive:
            """Another server rebuilds the same archive between this one's write and its replace()."""

            def __init__(self, archive: tarfile.TarFile) -> None:
                self.archive = archive

            def __enter__(self) -> tarfile.TarFile:
                return self.archive.__enter__()

            def __exit__(self, *exc_info) -> None:
                self.archive.__exit__(*exc_info)
                if not raced:
                    raced.append(True)
                    _pack_runtime(deps, archive_path)

        def open_and_race(*args, **kwargs):
            return _RacingArchive(real_open(*args, **kwargs))

        with patch.object(anyswe_app.tarfile, "open", open_and_race):
            _pack_runtime(deps, archive_path)

        assert raced
        with tarfile.open(archive_path) as archive:
            assert "./bin/python" in archive.getnames()
        assert sorted(path.name for path in tmp_path.iterdir()) == [".deps.tar.gz", "deps"]

    def test_setup_script_reinstalls_nemo_gym_from_the_checkout(self) -> None:
        helper = (Path(__file__).parent.parent / "setup_scripts" / "_portable_python.sh").read_text()
        assert 'install_python_packages --no-deps --force-reinstall "$NEMO_GYM_ROOT"' in helper
        assert 'install_python_packages --no-deps --reinstall "$NEMO_GYM_ROOT"' in helper

    def test_cline_setup_script_disables_auto_update(self) -> None:
        # Any `cline` call, `--version` included, otherwise spawns a detached `npm update -g cline`
        # against $DEPS_DIR on exit, unpinning the bundle the sandbox mounts.
        script = (Path(__file__).parent.parent / "setup_scripts" / "cline_agent_deps.sh").read_text()
        calls = [
            line.strip() for line in script.splitlines() if "bin/cline" in line and not line.lstrip().startswith("#")
        ]
        assert calls
        assert all(line.startswith("CLINE_NO_AUTO_UPDATE=1 ") for line in calls)


@pytest.mark.parametrize(
    "metadata",
    [
        "responses_api_agents/hermes_agent/pyproject.toml",
        "responses_api_agents/hermes_agent/uv.lock",
        "uv.lock",
        "setup.py",
    ],
)
def test_recipe_changes_with_migrated_dependency_metadata(tmp_path: Path, metadata: str) -> None:
    path = tmp_path / metadata
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("before")
    processor = GymAgentHarnessProcessor(config=_config())
    with patch.object(anyswe_app, "PARENT_DIR", tmp_path):
        before = processor._recipe()
        assert processor._recipe() == before
        path.write_text("after")
        assert processor._recipe() != before
