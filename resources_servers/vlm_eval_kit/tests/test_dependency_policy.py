# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import tomllib
from importlib.metadata import version
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version


ROOT = Path(__file__).resolve().parents[3]


def test_vlm_configuration_dependencies_accept_the_patched_root_runtime() -> None:
    with (ROOT / "pyproject.toml").open("rb") as stream:
        root = tomllib.load(stream)
    with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as stream:
        component = tomllib.load(stream)
    with (ROOT / "uv.lock").open("rb") as stream:
        locked = {package["name"]: package.get("version") for package in tomllib.load(stream)["package"]}

    hydra = next(Requirement(value) for value in root["project"]["dependencies"] if value.startswith("hydra-core"))
    omega = next(Requirement(value) for value in component["project"]["dependencies"] if value.startswith("omegaconf"))
    assert Version("1.3.6") not in hydra.specifier
    assert Version(locked["hydra-core"]) in hydra.specifier
    assert Version(locked["omegaconf"]) in omega.specifier
    assert Version(version("hydra-core")) in hydra.specifier
    assert Version(version("omegaconf")) in omega.specifier
    assert Version("2.4.0.dev4") not in omega.specifier
