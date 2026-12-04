# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from responses_api_agents.apex_agent import build_image as build_image_module
from responses_api_agents.apex_agent.build_image import CONFIG_PATH, build_image, default_image_settings, main


def test_defaults_are_the_shipped_agent_config_s() -> None:
    image, build = default_image_settings()

    agent = OmegaConf.load(CONFIG_PATH).apex_agent.responses_api_agents.apex_agent
    assert image == "responses_api_agents/apex_agent/images/archipelago.sif" == agent.image
    assert build.source_revision == agent.image_build.source_revision
    assert len(build.source_revision) == 40
    assert build.enabled is True


def test_it_builds_the_configured_pinned_source(monkeypatch) -> None:
    calls = []

    def fake_resolve_image(**kwargs):
        calls.append(kwargs)
        return "/built/archipelago.sif"

    monkeypatch.setattr(build_image_module, "resolve_image", fake_resolve_image)

    assert build_image() == "/built/archipelago.sif"

    _, expected_build = default_image_settings()
    (call,) = calls
    assert call["image"] == "responses_api_agents/apex_agent/images/archipelago.sif"
    assert call["image_build"] == expected_build
    assert call["sandbox_provider"] == {"apptainer": {}}
    assert call["agent_dir"] == Path(build_image_module.__file__).parent


def test_overrides_reach_the_build(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(build_image_module, "resolve_image", lambda **kwargs: calls.append(kwargs) or "done")

    build_image(image="/shared/images/archipelago.sif", source_root="/src/archipelago")

    assert calls[0]["image"] == "/shared/images/archipelago.sif"
    assert calls[0]["image_build"].source_root == "/src/archipelago"
    # A disabled automatic build in a user's config does not stop an explicit prebuild.
    assert calls[0]["image_build"].enabled is True


def test_an_existing_image_is_reused_without_building(monkeypatch, tmp_path: Path) -> None:
    image = tmp_path / "archipelago.sif"
    image.write_bytes(b"sif")

    def refuse_build(*args, **kwargs):
        raise AssertionError("an existing image must not be rebuilt")

    monkeypatch.setattr("responses_api_agents.apex_agent.runtime_setup._build_archipelago_sif", refuse_build)

    assert build_image(image=str(image)) == str(image.resolve())


def test_a_missing_image_is_built_once_at_its_path(monkeypatch, tmp_path: Path) -> None:
    built = []

    def fake_build(agent_dir, target, build):
        built.append((target, build.source_revision))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"sif")
        return target

    monkeypatch.setattr("responses_api_agents.apex_agent.runtime_setup._build_archipelago_sif", fake_build)
    image = tmp_path / "images" / "archipelago.sif"
    target = image.parent.resolve() / image.name

    assert build_image(image=str(image)) == str(target)
    # The second run finds the image and does not build again.
    assert build_image(image=str(image)) == str(target)
    assert built == [(target, default_image_settings()[1].source_revision)]


def test_main_reports_the_image(monkeypatch, capsys) -> None:
    monkeypatch.setattr(build_image_module, "resolve_image", lambda **kwargs: "/built/archipelago.sif")

    main([])

    assert capsys.readouterr().out.strip() == "Archipelago image ready: /built/archipelago.sif"


def test_main_rejects_unknown_arguments() -> None:
    with pytest.raises(SystemExit):
        main(["--bogus"])
