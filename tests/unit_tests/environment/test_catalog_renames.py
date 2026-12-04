# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

from nemo_gym.environment.assets import asset_config_path
from nemo_gym.environment.catalog_renames import MOVED_RUN_PRESETS, RENAMED_CATALOG_NAMES
from nemo_gym.environment.comparison import resolve_benchmark_reward_metric
from nemo_gym.environment.registry import EnvironmentCatalogEntry, discover_environment_catalog, resolve_catalog_entry


REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def catalog() -> tuple[EnvironmentCatalogEntry, ...]:
    """The repository's catalog, discovered once."""
    return discover_environment_catalog()


@pytest.fixture(scope="module")
def catalog_kinds(catalog: tuple[EnvironmentCatalogEntry, ...]) -> dict[str, str]:
    """The kind of every manifest in the repository's catalog, by catalog name."""
    return {entry.name: entry.kind for entry in catalog if entry.manifest_path is not None}


def test_every_new_name_is_a_manifest_and_no_old_name_is(catalog_kinds: dict[str, str]) -> None:
    for old, new in RENAMED_CATALOG_NAMES.items():
        assert new in catalog_kinds, f"`{old}` was renamed to `{new}`, which no manifest names"
        assert old not in catalog_kinds, f"`{old}` was renamed but a manifest still names it"


def test_renames_do_not_chain() -> None:
    # Each old name maps straight to a current name, so one lookup is enough and a cycle cannot form.
    assert not set(RENAMED_CATALOG_NAMES.values()) & set(RENAMED_CATALOG_NAMES)


def test_every_new_name_is_a_benchmark(catalog_kinds: dict[str, str]) -> None:
    # `renamed_catalog_name` applies a rename only to a benchmark name.
    assert {catalog_kinds[new] for new in RENAMED_CATALOG_NAMES.values()} == {"benchmark"}


def test_every_old_name_still_selects_a_config(catalog_kinds: dict[str, str]) -> None:
    for old, new in RENAMED_CATALOG_NAMES.items():
        assert Path(asset_config_path(catalog_kinds[new], old)).is_file(), f"`{old}` no longer selects a config"


@pytest.mark.parametrize(
    ("old", "config"),
    [
        # A harness's config that is now a run preset keeps running under its old name.
        ("swebench/verified/opencode_legacy_agent", "swebench/verified/opencode_legacy_agent.yaml"),
        ("deepsearchqa/configs/deepsearchqa_cline", "deepsearchqa/configs/deepsearchqa_cline.yaml"),
        # A run preset that moved into its catalog entry's folder keeps running under its old name.
        (
            "terminal_bench_science/miniswe_legacy_agent",
            "terminal_bench_science/resources_server/miniswe_legacy_agent.yaml",
        ),
        (
            "terminal_bench_science/codex_deepseek_flash",
            "terminal_bench_science/resources_server/codex_deepseek_flash.yaml",
        ),
        # An old name for its taskset's default config selects that config, at its new path if it moved.
        ("deepswe/opencode", "deepswe/opencode.yaml"),
        ("terminal_bench_science/codex", "terminal_bench_science/resources_server/codex.yaml"),
    ],
)
def test_an_old_name_selects_the_config_it_selected_before(old: str, config: str) -> None:
    assert Path(asset_config_path("benchmark", old)) == (REPO_ROOT / "benchmarks" / config).resolve()


def test_the_catalog_lists_no_old_name(catalog: tuple[EnvironmentCatalogEntry, ...]) -> None:
    # An old name whose config is now a run preset would otherwise be listed as an entry without a manifest.
    assert sorted({entry.name for entry in catalog} & set(RENAMED_CATALOG_NAMES)) == []


def test_terminal_bench_science_routes_are_separate_entries(catalog: tuple[EnvironmentCatalogEntry, ...]) -> None:
    # The Harbor route and the resources-server route differ in task coverage and in how a verifier timeout is
    # scored, so their scores never share a catalog name.
    benchmark_dir = (REPO_ROOT / "benchmarks" / "terminal_bench_science").resolve()
    resolved = {
        old: Path(resolve_catalog_entry(old, "benchmark", entries=catalog).manifest_path or "").resolve()
        for old in (
            "terminal_bench_science/miniswe",
            "terminal_bench_science/codex",
            "terminal_bench_science/miniswe_legacy_agent",
        )
    }

    assert resolved == {
        "terminal_bench_science/miniswe": benchmark_dir / "manifest.yaml",
        "terminal_bench_science/codex": benchmark_dir / "resources_server" / "manifest.yaml",
        "terminal_bench_science/miniswe_legacy_agent": benchmark_dir / "resources_server" / "manifest.yaml",
    }
    assert (
        Path(asset_config_path("benchmark", "terminal_bench_science/resources_server"))
        == benchmark_dir / "resources_server" / "codex.yaml"
    )


def test_every_moved_run_preset_left_its_old_path_and_is_selected_by_its_new_name() -> None:
    for old, new in MOVED_RUN_PRESETS.items():
        assert not (REPO_ROOT / "benchmarks" / f"{old}.yaml").exists(), f"`{old}` still has a config at its old path"
        assert Path(asset_config_path("benchmark", new)) == (REPO_ROOT / "benchmarks" / f"{new}.yaml").resolve()


def test_every_old_name_resolves_to_its_replacements_manifest(catalog: tuple[EnvironmentCatalogEntry, ...]) -> None:
    # `gym env validate`, `test` and `publish` need the manifest.
    for old, new in RENAMED_CATALOG_NAMES.items():
        entry = resolve_catalog_entry(old, "benchmark", entries=catalog)
        assert (entry.name, entry.manifest_path is not None) == (new, True), f"`{old}` does not resolve to `{new}`"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("swebench/verified/opencode_legacy_agent", "swebench/verified"),
        ("deepsearchqa/configs/deepsearchqa_codex", "deepsearchqa/long_run"),
    ],
)
def test_the_reward_lookup_follows_an_old_name_whose_config_is_a_run_preset(
    old: str, new: str, catalog: tuple[EnvironmentCatalogEntry, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("nemo_gym.environment.registry.discover_environment_catalog", lambda: catalog)

    metric = resolve_benchmark_reward_metric(old)

    assert (metric.low, metric.high) == (0.0, 1.0)
    assert metric.definition_source == f"{(REPO_ROOT / 'benchmarks' / new / 'manifest.yaml').resolve()}:reward"
