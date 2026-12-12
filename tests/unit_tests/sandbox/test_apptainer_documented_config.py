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
import re
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from nemo_gym.sandbox.config import resolve_provider_config, resolve_provider_metadata
from nemo_gym.sandbox.providers.apptainer.provider import ApptainerProvider
from nemo_gym.sandbox.providers.registry import create_provider


ROOT = Path(__file__).resolve().parents[3]
SHIPPED = ROOT / "nemo_gym/sandbox/providers/apptainer/configs/apptainer.yaml"
EXPECTED_ALLOWLIST = [
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "TZ",
    "TMPDIR",
    "APPTAINER_CACHEDIR",
    "APPTAINER_TMPDIR",
]


def _resolved(monkeypatch: pytest.MonkeyPatch, bin_dir: str | None = None) -> dict:
    if bin_dir is None:
        monkeypatch.delenv("NEMO_GYM_APPTAINER_BIN", raising=False)
    else:
        monkeypatch.setenv("NEMO_GYM_APPTAINER_BIN", bin_dir)
    cfg = OmegaConf.to_container(OmegaConf.load(SHIPPED), resolve=True)
    return {"sandbox": cfg["sandbox"]}


def _block(monkeypatch: pytest.MonkeyPatch) -> dict:
    return resolve_provider_config("sandbox", _resolved(monkeypatch))["apptainer"]


def test_shipped_config_resolves_to_the_single_apptainer_provider(monkeypatch):
    assert list(resolve_provider_config("sandbox", _resolved(monkeypatch))) == ["apptainer"]


def test_container_start_drops_the_host_environment(monkeypatch):
    assert "--cleanenv" in _block(monkeypatch)["create"]["extra_start_args"]


def test_every_exec_drops_the_host_environment(monkeypatch):
    assert "--cleanenv" in _block(monkeypatch)["exec"]["extra_exec_args"]


def test_exec_does_not_use_fakeroot_for_root(monkeypatch):
    assert _block(monkeypatch)["exec"]["fakeroot_for_root"] is False


def test_container_start_never_mounts_the_user_home(monkeypatch):
    assert "--no-home" in _block(monkeypatch)["create"]["extra_start_args"]


def test_bin_path_is_null_without_the_env_variable(monkeypatch):
    assert _block(monkeypatch)["bin_path"] is None


def test_every_shipped_key_is_a_real_provider_field(monkeypatch, tmp_path):
    stub = tmp_path / "apptainer"
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)
    config = resolve_provider_config("sandbox", _resolved(monkeypatch, str(tmp_path)))
    assert config["apptainer"]["bin_path"] == str(tmp_path)
    assert isinstance(create_provider(config), ApptainerProvider)


def test_default_metadata_names_the_apptainer_cli(monkeypatch):
    assert resolve_provider_metadata("sandbox", _resolved(monkeypatch)) == {"sandbox-api": "apptainer-cli"}


def test_shipped_cli_env_allowlist_holds_no_credentials(monkeypatch):
    allowlist = _block(monkeypatch)["subprocess_env_allowlist"]
    assert allowlist == EXPECTED_ALLOWLIST
    assert not [name for name in allowlist if re.search("KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", name, re.IGNORECASE)]
