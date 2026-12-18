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
"""Required search tooling is available before Resources accepts a recorded-context episode."""

import os
import shutil
import subprocess

import pytest

from resources_servers.partner_if.recorded_context import setup_ripgrep


def test_startup_adopts_installed_component_binary_with_empty_path(monkeypatch):
    monkeypatch.setenv("PATH", "")
    executable = setup_ripgrep.ensure_ripgrep()
    assert shutil.which("rg") == executable
    assert subprocess.check_output([executable, "--version"], text=True).startswith("ripgrep ")


def test_existing_binary_is_reused_without_changing_path(monkeypatch):
    previous = os.environ["PATH"]
    executable = shutil.which("rg")
    assert setup_ripgrep.ensure_ripgrep() == executable
    assert os.environ["PATH"] == previous


def test_missing_component_install_fails_before_inference(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(setup_ripgrep.sysconfig, "get_path", lambda _: str(tmp_path))
    with pytest.raises(RuntimeError, match="uv sync --locked"):
        setup_ripgrep.ensure_ripgrep()
