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

import subprocess
from unittest.mock import patch

import pytest

from resources_servers.scicode.setup_grading_env import ensure_grading_env


def test_failed_install_is_not_marked_ready(tmp_path):
    target = tmp_path / "grader"
    with patch("resources_servers.scicode.setup_grading_env.shutil.which", return_value="uv"):
        with patch(
            "resources_servers.scicode.setup_grading_env.subprocess.run",
            side_effect=subprocess.CalledProcessError(1, "uv"),
        ):
            with pytest.raises(subprocess.CalledProcessError):
                ensure_grading_env(target)
    assert not (target / ".requirements-sha256").exists()


def test_completed_environment_can_start_offline(tmp_path):
    target = tmp_path / "grader"
    (target / "bin").mkdir(parents=True)
    (target / "bin" / "python").touch()
    with patch("resources_servers.scicode.setup_grading_env.shutil.which", return_value="uv"):
        with patch("resources_servers.scicode.setup_grading_env.subprocess.run"):
            ensure_grading_env(target)
    with patch("resources_servers.scicode.setup_grading_env.shutil.which", return_value=None):
        with patch("resources_servers.scicode.setup_grading_env.subprocess.run") as run:
            assert ensure_grading_env(target) == target / "bin" / "python"
            run.assert_not_called()


def test_changed_fingerprint_recreates_interpreter_and_syncs_locked_packages(tmp_path):
    target = tmp_path / "grader"
    (target / "bin").mkdir(parents=True)
    (target / "bin/python").touch()
    marker = target / ".requirements-sha256"
    marker.write_text("previous fingerprint")
    with (
        patch("resources_servers.scicode.setup_grading_env.PYTHON_VERSION", "3.12"),
        patch("resources_servers.scicode.setup_grading_env.shutil.which", return_value="uv"),
        patch("resources_servers.scicode.setup_grading_env.subprocess.run") as run,
    ):
        ensure_grading_env(target)
    assert run.call_args_list[0].args[0] == ["uv", "venv", "--clear", "--python", "3.12", str(target)]
    install = run.call_args_list[1].args[0]
    assert install[:3] == ["uv", "pip", "sync"]
    assert install[-1].endswith("grading-requirements.lock")
    assert "-r" not in install
    assert marker.read_text() != "previous fingerprint"


def test_failed_update_invalidates_previous_marker(tmp_path):
    target = tmp_path / "grader"
    target.mkdir()
    marker = target / ".requirements-sha256"
    marker.write_text("previous fingerprint")
    with (
        patch("resources_servers.scicode.setup_grading_env.shutil.which", return_value="uv"),
        patch(
            "resources_servers.scicode.setup_grading_env.subprocess.run",
            side_effect=subprocess.CalledProcessError(1, "uv"),
        ),
        pytest.raises(subprocess.CalledProcessError),
    ):
        ensure_grading_env(target)
    assert not marker.exists()
