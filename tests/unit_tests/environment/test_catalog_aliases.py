# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Renamed catalog selectors and paths retain behavior without a duplicate folder."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

import nemo_gym
import nemo_gym.environment.assets as assets
from nemo_gym import _resolve_under_cwd_or_install
from nemo_gym.config.global_config import GlobalConfigDictParser
from nemo_gym.environment.registry import _discover_environments_in_dir, resolve_catalog_entry


REPO = Path(__file__).resolve().parents[3]


def test_vision2code_catalog_alias_selects_the_canonical_config(caplog) -> None:
    entries = _discover_environments_in_dir(REPO / "environments")
    canonical = entries["vision2code_recreation"]
    previous = resolve_catalog_entry("vision2code", "environment", entries=entries.values())
    assert previous.config_path == canonical.config_path
    assert previous.lifecycle == "deprecated"
    assert "deprecated" in caplog.text and "vision2code_recreation" in caplog.text
    assert not (REPO / "environments/vision2code").exists()


@pytest.mark.parametrize("name", ["vision2code", "vision2code/config"])
def test_vision2code_asset_alias_keeps_selector_flavors(name, monkeypatch, caplog) -> None:
    monkeypatch.setattr(assets, "component_search_roots", lambda: [REPO])
    canonical = assets.asset_config_path("environment", "vision2code_recreation")
    assert assets.asset_config_path("environment", name) == canonical
    assert "deprecated" in caplog.text


def test_vision2code_previous_config_path_loads_the_same_include_tree(monkeypatch, caplog) -> None:
    monkeypatch.setattr(nemo_gym, "component_search_roots", lambda: [REPO])
    parser = GlobalConfigDictParser()
    _, previous = parser.load_extra_config_paths(["environments/vision2code/config.yaml"])
    _, canonical = parser.load_extra_config_paths(["environments/vision2code_recreation/config.yaml"])
    assert OmegaConf.to_container(OmegaConf.merge(*previous)) == OmegaConf.to_container(OmegaConf.merge(*canonical))
    assert "deprecated" in caplog.text


@pytest.mark.parametrize("absolute", [False, True])
def test_path_alias_preserves_explicit_files_and_search_root_precedence(
    tmp_path, monkeypatch, caplog, absolute
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    relative = Path("environments/vision2code/config.yaml")
    replacement = first / "environments/vision2code_recreation/config.yaml"
    replacement.parent.mkdir(parents=True)
    replacement.write_text("config_paths: []\n")
    monkeypatch.setattr(nemo_gym, "component_search_roots", lambda: [first, second])
    requested = first / relative if absolute else relative
    assert _resolve_under_cwd_or_install(requested) == replacement
    assert "deprecated" in caplog.text
    caplog.clear()
    explicit = (first if absolute else second) / relative
    explicit.parent.mkdir(parents=True)
    explicit.write_text("custom: true\n")
    assert _resolve_under_cwd_or_install(requested) == explicit
    assert not caplog.records


def test_explicit_environment_entry_takes_precedence_over_alias(tmp_path) -> None:
    environments = tmp_path / "environments"
    for name in ("vision2code", "vision2code_recreation"):
        folder = environments / name
        folder.mkdir(parents=True)
        (folder / "config.yaml").write_text("config_paths: []\n")
    entries = _discover_environments_in_dir(environments)
    assert entries["vision2code"].config_path == environments / "vision2code/config.yaml"
    assert entries["vision2code"].lifecycle != "deprecated"
