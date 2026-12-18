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
from pathlib import Path

import pytest
import setup_scoring


def test_install_is_locked_and_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "uv.lock").write_text("lock-one")
    monkeypatch.setattr(setup_scoring, "PROJECT", project)
    monkeypatch.delenv("LONGMT_SCORING_PYTHON", raising=False)
    calls = []

    def run(argv: list[str], **kwargs: object) -> None:
        calls.append(argv)
        assert "--managed-python" in argv
        assert kwargs["timeout"] == 1800
        assert (
            Path(kwargs["env"]["UV_PYTHON_INSTALL_DIR"]).parent == Path(kwargs["env"]["UV_PROJECT_ENVIRONMENT"]).parent
        )
        target = Path(kwargs["env"]["UV_PROJECT_ENVIRONMENT"]) / "bin/python"
        target.parent.mkdir(parents=True)
        target.touch()

    monkeypatch.setattr(setup_scoring.subprocess, "run", run)
    monkeypatch.setattr(setup_scoring, "validate_python", lambda _: None)
    first = setup_scoring.ensure_scoring_python(tmp_path / "cache")
    assert setup_scoring.ensure_scoring_python(tmp_path / "cache") == first
    assert len(calls) == 1 and "--locked" in calls[0] and "3.12" in calls[0]
    (project / "uv.lock").write_text("lock-two")
    assert setup_scoring.ensure_scoring_python(tmp_path / "cache") != first


def test_failed_install_never_marks_ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LONGMT_SCORING_PYTHON", raising=False)
    monkeypatch.setattr(setup_scoring, "PROJECT", tmp_path)
    (tmp_path / "uv.lock").write_text("lock")

    def fail(*args: object, **kwargs: object) -> None:
        raise subprocess.CalledProcessError(1, "uv")

    monkeypatch.setattr(setup_scoring.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        setup_scoring.ensure_scoring_python(tmp_path / "cache")
    assert not list((tmp_path / "cache").glob("*/ready"))


def test_override_is_validated_without_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "python"
    monkeypatch.setenv("LONGMT_SCORING_PYTHON", str(target))
    validated = []
    monkeypatch.setattr(setup_scoring, "validate_python", validated.append)
    assert setup_scoring.ensure_scoring_python(tmp_path / "cache") == target
    assert validated == [target] and not (tmp_path / "cache").exists()


def test_setup_lock_wait_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LONGMT_SCORING_PYTHON", raising=False)
    monkeypatch.setattr(setup_scoring, "PROJECT", tmp_path)
    (tmp_path / "uv.lock").write_text("lock")
    times = iter([0.0, 1801.0])
    monkeypatch.setattr(setup_scoring.time, "monotonic", lambda: next(times))

    def locked(*args: object) -> None:
        raise BlockingIOError("another installer holds the lock")

    monkeypatch.setattr(setup_scoring.fcntl, "flock", locked)
    with pytest.raises(TimeoutError, match="setup lock timed out"):
        setup_scoring.ensure_scoring_python(tmp_path / "cache")
    assert not list((tmp_path / "cache").glob("*/ready"))
