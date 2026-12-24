# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from pathlib import Path

import pytest

import nemo_gym.environment.registry as registry_module
from nemo_gym import NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME
from nemo_gym.environment.manifest import dump_manifest
from nemo_gym.environment.registry import (
    RegistryError,
    _discover_environments_in_dir,
    discover_environment_catalog,
    discover_environments,
    resolve_catalog_entry,
)


def _make_env(environments_dir: Path, name: str, config_body: str) -> Path:
    env_dir = environments_dir / name
    env_dir.mkdir(parents=True)
    config_path = env_dir / "config.yaml"
    config_path.write_text(config_body)
    return config_path


_ENV_CONFIG = """{name}:
  resources_servers:
    {name}:
      entrypoint: app.py
      domain: agent
      description: {name} test environment
{name}_simple_agent:
  responses_api_agents:
    simple_agent:
      entrypoint: app.py
      resources_server:
        type: resources_servers
        name: {name}
      model_server:
        type: responses_api_models
        name: policy_model
"""


def _manifest(name: str, kind: str = "environment", **updates) -> dict:
    dataset = {
        "name": name,
        "type": "benchmark" if kind == "benchmark" else "example",
        "jsonl_fpath": f"{kind}s/{name}/data/example.jsonl",
    }
    data = {
        "name": name,
        "version": "0.1.0",
        "kind": kind,
        "integration_profile": "custom-gym-verifier",
        "domain": "other",
        "description": f"{name} manifest entry",
        "modality": "text",
        "licensing": "Apache-2.0",
        "authors": ["Test Author"],
        "reward": {"range": [0, 1], "higher_is_better": True},
        "resources_server": name.replace("/", "_"),
        "agent_server": "simple_agent",
        "model_server": "policy_model",
        "datasets": [dataset],
    }
    if kind == "benchmark":
        prompt = f"benchmarks/{name}/prompt.yaml"
        dataset.update(prepare_script=f"benchmarks/{name}/prepare.py", prompt_config=prompt)
        data.update(canonical_split="test", standard_prompt_config=prompt)
    data.update(updates)
    return data


def _write_manifest(
    root: Path,
    tree: str,
    path_name: str,
    data: dict,
    *,
    with_config: bool = True,
) -> Path:
    manifest_path = root / tree / path_name / "manifest.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(dump_manifest(data), encoding="utf-8")
    if with_config:
        manifest_path.with_name("config.yaml").write_text("{}\n", encoding="utf-8")
    return manifest_path


class TestDiscoverEnvironments:
    def test_discovers_by_directory_name_with_metadata(self, tmp_path: Path) -> None:
        envs_dir = tmp_path / "environments"
        _make_env(envs_dir, "alpha", _ENV_CONFIG.format(name="alpha"))
        _make_env(envs_dir, "beta", _ENV_CONFIG.format(name="beta"))

        environments = _discover_environments_in_dir(envs_dir)

        assert set(environments) == {"alpha", "beta"}
        alpha = environments["alpha"]
        assert alpha.name == "alpha"
        assert alpha.config_path == envs_dir / "alpha" / "config.yaml"
        assert alpha.path == envs_dir / "alpha"
        assert alpha.description == "alpha test environment"
        assert alpha.domain == "agent"

    def test_missing_directory_returns_empty(self, tmp_path: Path) -> None:
        assert _discover_environments_in_dir(tmp_path / "does_not_exist") == {}

    def test_ignores_dirs_without_config_and_loose_files(self, tmp_path: Path) -> None:
        envs_dir = tmp_path / "environments"
        _make_env(envs_dir, "real", _ENV_CONFIG.format(name="real"))
        (envs_dir / "not_an_env").mkdir()  # dir without a config.yaml
        (envs_dir / "__init__.py").write_text("")  # loose file

        assert set(_discover_environments_in_dir(envs_dir)) == {"real"}

    def test_pulled_harbor_datasets_are_not_scanned(self, tmp_path: Path) -> None:
        """A fetched dataset under environments/harbor/ is data: discovery stops at its manifest.toml."""
        envs_dir = tmp_path / "environments"
        _make_env(envs_dir, "real", _ENV_CONFIG.format(name="real"))
        # A task inside the pulled dataset ships its own manifest.yaml (a Kubernetes task, say) that would
        # be read as a catalog manifest with the wrong name if the walk descended into the dataset.
        stray = _write_manifest(tmp_path, "environments", "harbor/terminal-bench-4.0.0/k8s-task", _manifest("k8s"))
        with pytest.raises(registry_module.RegistryError):
            _discover_environments_in_dir(envs_dir)

        (envs_dir / "harbor" / "terminal-bench-4.0.0" / registry_module.HARBOR_DATASET_MANIFEST).write_text(
            '[dataset]\nsource = "harbor-package-store"\n', encoding="utf-8"
        )
        assert set(_discover_environments_in_dir(envs_dir)) == {"real"}
        assert stray.is_file()

    def test_interrupted_fetch_staging_clone_is_not_scanned(self, tmp_path: Path) -> None:
        """A staging clone an interrupted first fetch left behind is never read as catalog entries.

        ``nemo_gym.data.tasks.harbor.hub.fetch_dataset`` clones into a hidden ``.nemo-gym-harbor-*`` folder inside the
        dataset folder, and the dataset's ``manifest.toml`` is only written once the first task is moved in. A fetch
        killed mid-clone leaves the clone, a copy of every task, with no ``manifest.toml`` above it to stop the walk,
        so hidden folders are skipped as recursive task discovery skips them.
        """
        envs_dir = tmp_path / "environments"
        _make_env(envs_dir, "real", _ENV_CONFIG.format(name="real"))
        dataset = "harbor/terminal_bench_4"
        staging = f"{dataset}/.nemo-gym-harbor-k2x9c/repo/tasks/k8s-task"
        stray = _write_manifest(tmp_path, "environments", staging, _manifest("k8s"))
        assert not (envs_dir / dataset / registry_module.HARBOR_DATASET_MANIFEST).exists()
        # Any other hidden folder (a tool's cache, say) is data too, at whatever depth.
        _write_manifest(tmp_path, "environments", ".cache/stale", _manifest("stale"))

        assert set(_discover_environments_in_dir(envs_dir)) == {"real"}
        assert stray.is_file()

    def test_local_dataset_root_stays_a_catalog_entry_once_its_manifest_toml_is_written(self, tmp_path: Path) -> None:
        """A local dataset registered by a manifest.yaml at its root keeps its entry after preparation.

        Preparing an untracked local dataset writes a Harbor ``manifest.toml`` at its root
        (``nemo_gym.data.tasks.harbor.manifest.check_manifest``). That file stops the walk into the task folders
        below, which are data, but the root's own ``manifest.yaml`` is a catalog entry before and after that write.
        """
        envs_dir = tmp_path / "environments"
        _make_env(envs_dir, "real", _ENV_CONFIG.format(name="real"))
        root = _write_manifest(tmp_path, "environments", "harbor/local_dataset", _manifest("harbor/local_dataset"))
        (root.parent / "hello-world").mkdir()
        (root.parent / "hello-world" / "task.toml").write_text("[metadata]\n", encoding="utf-8")
        before = _discover_environments_in_dir(envs_dir)
        assert set(before) == {"real", "harbor/local_dataset"}
        assert before["harbor/local_dataset"].path == root.parent

        (root.parent / registry_module.HARBOR_DATASET_MANIFEST).write_text(
            '[dataset]\nsource = "local"\n', encoding="utf-8"
        )
        # A task folder's own manifest.yaml below the dataset root is still never read as a catalog entry.
        _write_manifest(tmp_path, "environments", "harbor/local_dataset/k8s-task", _manifest("k8s"))
        after = _discover_environments_in_dir(envs_dir)
        assert set(after) == {"real", "harbor/local_dataset"}
        assert after["harbor/local_dataset"].path == root.parent

    def test_unparseable_or_metadataless_configs_still_discovered(self, tmp_path: Path) -> None:
        # Configs without a parseable resources_servers block (or malformed YAML) must still be
        # discovered by name, just with no description/domain — never crash discovery.
        envs_dir = tmp_path / "environments"
        _make_env(envs_dir, "no_rs", "agent_only:\n  responses_api_agents:\n    a: {}\n")  # no resources_servers
        _make_env(envs_dir, "top_list", "- x\n- y\n")  # top-level not a mapping
        _make_env(envs_dir, "scalar_top", "top: just_a_string\n")  # top-level value not a dict
        _make_env(envs_dir, "rs_not_dict", "top:\n  resources_servers: not_a_mapping\n")  # rs not a dict
        _make_env(envs_dir, "broken", "key: [unclosed\n")  # malformed YAML -> load raises

        environments = _discover_environments_in_dir(envs_dir)

        assert set(environments) == {"no_rs", "top_list", "scalar_top", "rs_not_dict", "broken"}
        for entry in environments.values():
            assert entry.description is None
            assert entry.domain is None

    def test_metadata_tolerates_unset_interpolations(self, tmp_path: Path) -> None:
        # A config referencing an unset interpolation must still be discoverable: the shared metadata
        # reader reads the inline `domain` from the raw config and tolerates the unresolved value.
        envs_dir = tmp_path / "environments"
        _make_env(
            envs_dir,
            "needs_key",
            "needs_key:\n"
            "  resources_servers:\n"
            "    needs_key:\n"
            "      entrypoint: app.py\n"
            "      domain: other\n"
            "      api_key: ${some_unset_key}\n",
        )

        environments = _discover_environments_in_dir(envs_dir)
        assert "needs_key" in environments
        assert environments["needs_key"].domain == "other"


class TestRealEnvironments:
    def test_workplace_assistant_is_discoverable(self) -> None:
        # The repo ships environments/workplace_assistant/ — the registry must find it by name.
        environments = discover_environments()
        assert "workplace_assistant" in environments
        assert environments["workplace_assistant"].config_path.name == "config.yaml"


class TestDiscoverEnvironmentsAcrossRoots:
    def test_extra_root_surfaces_user_environments_alongside_builtins(self, tmp_path: Path, monkeypatch) -> None:
        _make_env(tmp_path / "environments", "custom_env", _ENV_CONFIG.format(name="custom_env"))
        monkeypatch.setenv(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, str(tmp_path))

        environments = discover_environments()

        assert "custom_env" in environments  # a user-supplied environment is discovered
        assert "workplace_assistant" in environments  # ...alongside the built-ins

    def test_cwd_is_scanned_by_default(self, tmp_path: Path, monkeypatch) -> None:
        _make_env(tmp_path / "environments", "cwd_env", _ENV_CONFIG.format(name="cwd_env"))
        monkeypatch.chdir(tmp_path)

        assert "cwd_env" in discover_environments()


class TestEnvironmentCatalog:
    def test_nested_manifest_resolves_named_config_and_preserves_catalog_names(self, tmp_path, monkeypatch) -> None:
        manifest_path = _write_manifest(
            tmp_path,
            "benchmarks",
            "foo/config_web",
            _manifest("foo/config_web", "benchmark", config_path="../config_web.yaml"),
            with_config=False,
        )
        config = manifest_path.parent.parent / "config_web.yaml"
        config.write_text("agent:\n  responses_api_agents:\n    a:\n      datasets:\n      - {type: benchmark}\n")
        other = config.with_name("config_other.yaml")
        other.write_text(config.read_text())
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])

        entries = {entry.name: entry for entry in discover_environment_catalog()}

        assert set(entries) == {"foo/config_web", "foo/config_other"}
        assert entries["foo/config_web"].config_path == config.resolve()
        assert entries["foo/config_web"].manifest_path == manifest_path
        assert entries["foo/config_other"].status == "no-manifest"

    def test_manifest_suppresses_legacy_alias_by_resolved_config_path(self, tmp_path, monkeypatch) -> None:
        path = _write_manifest(
            tmp_path,
            "benchmarks",
            "foo/web",
            _manifest("foo/web", "benchmark", config_path="../config_web.yaml"),
            with_config=False,
        )
        path.parent.parent.joinpath("config_web.yaml").write_text(
            "agent:\n  responses_api_agents:\n    a:\n      datasets:\n      - {type: benchmark}\n"
        )
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])
        assert [entry.name for entry in discover_environment_catalog()] == ["foo/web"]

    def test_discovers_manifest_and_legacy_union(self, tmp_path: Path, monkeypatch) -> None:
        manifest_path = _write_manifest(
            tmp_path,
            "environments",
            "manifest_env",
            _manifest("manifest_env", experimental=False),
        )
        _make_env(tmp_path / "environments", "legacy_env", _ENV_CONFIG.format(name="legacy_env"))
        benchmark = tmp_path / "benchmarks" / "legacy_benchmark" / "config.yaml"
        benchmark.parent.mkdir(parents=True)
        benchmark.write_text(
            "bench_agent:\n"
            "  responses_api_agents:\n"
            "    simple_agent:\n"
            "      domain: math\n"
            "      description: Legacy benchmark\n"
            "      datasets:\n"
            "      - {name: test, type: benchmark, jsonl_fpath: data.jsonl}\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])

        entries = {(entry.kind, entry.name): entry for entry in discover_environment_catalog()}

        assert set(entries) == {
            ("environment", "manifest_env"),
            ("environment", "legacy_env"),
            ("benchmark", "legacy_benchmark"),
        }
        manifest_entry = entries[("environment", "manifest_env")]
        assert manifest_entry.status is None
        assert manifest_entry.manifest_path == manifest_path
        assert manifest_entry.version == "0.1.0"
        assert manifest_entry.integration_profile == "custom-gym-verifier"
        assert (manifest_entry.resources_server, manifest_entry.agent_server) == ("manifest_env", "simple_agent")
        legacy_benchmark = entries[("benchmark", "legacy_benchmark")]
        assert legacy_benchmark.status == "no-manifest"
        assert legacy_benchmark.domain == "math"
        assert legacy_benchmark.description == "Legacy benchmark"
        # Discovery does not resolve configs without a manifest.
        assert (legacy_benchmark.resources_server, legacy_benchmark.agent_server) == (None, None)

    def test_nested_manifest_identity_uses_its_relative_path(self, tmp_path: Path, monkeypatch) -> None:
        _write_manifest(tmp_path, "environments", "suite/alpha", _manifest("suite/alpha"))
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])

        entry = resolve_catalog_entry("suite/alpha")

        assert entry.path == tmp_path / "environments" / "suite" / "alpha"

    @pytest.mark.parametrize(
        ("tree", "path_name", "manifest"),
        [
            ("environments", "path-name", _manifest("declared-name")),
            ("benchmarks", "wrong-kind", _manifest("wrong-kind", "environment")),
        ],
    )
    def test_rejects_manifest_identity_that_disagrees_with_path(
        self,
        tmp_path: Path,
        monkeypatch,
        tree: str,
        path_name: str,
        manifest: dict,
    ) -> None:
        _write_manifest(tmp_path, tree, path_name, manifest)
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])

        with pytest.raises(RegistryError, match="catalog path"):
            discover_environment_catalog()

    def test_manifest_requires_a_sibling_config(self, tmp_path: Path, monkeypatch) -> None:
        _write_manifest(
            tmp_path,
            "environments",
            "missing_config",
            _manifest("missing_config"),
            with_config=False,
        )
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])

        with pytest.raises(RegistryError, match="sibling config.yaml"):
            discover_environment_catalog()

    def test_malformed_manifest_does_not_break_catalog_discovery(self, tmp_path: Path, monkeypatch) -> None:
        directory = tmp_path / "environments" / "draft"
        directory.mkdir(parents=True)
        (directory / "manifest.yaml").write_text("name: [invalid\n", encoding="utf-8")
        (directory / "config.yaml").write_text("{}\n", encoding="utf-8")
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])

        entries = discover_environment_catalog()

        assert resolve_catalog_entry("draft", "environment", entries=entries).status == "no-manifest"

    def test_root_precedence_wins_before_manifest_precedence(self, tmp_path: Path, monkeypatch) -> None:
        high = tmp_path / "high"
        low = tmp_path / "low"
        _make_env(high / "environments", "shared", _ENV_CONFIG.format(name="shared"))
        _write_manifest(low, "environments", "shared", _manifest("shared"))
        _write_manifest(high, "environments", "manifest_wins", _manifest("manifest_wins"))
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [high, low])

        entries = {(entry.kind, entry.name): entry for entry in discover_environment_catalog()}

        assert entries[("environment", "shared")].status == "no-manifest"
        assert entries[("environment", "shared")].path == high / "environments" / "shared"
        assert entries[("environment", "manifest_wins")].status == "experimental"

    def test_benchmark_manifest_suppresses_only_its_sibling_config(self, tmp_path: Path, monkeypatch) -> None:
        _write_manifest(tmp_path, "benchmarks", "suite", _manifest("suite", "benchmark"))
        flavored = tmp_path / "benchmarks" / "suite" / "strict.yaml"
        flavored.write_text(
            "agent:\n  responses_api_agents:\n    a:\n      datasets:\n      - {type: benchmark}\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])

        entries = {(entry.kind, entry.name): entry for entry in discover_environment_catalog()}

        assert entries[("benchmark", "suite")].status == "experimental"
        assert entries[("benchmark", "suite/strict")].status == "no-manifest"
        assert ("benchmark", "suite/manifest") not in entries

    def test_resolution_requires_kind_only_for_cross_kind_collision(self, tmp_path: Path, monkeypatch) -> None:
        _write_manifest(tmp_path, "environments", "shared", _manifest("shared"))
        _write_manifest(tmp_path, "benchmarks", "shared", _manifest("shared", "benchmark"))
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])

        entries = discover_environment_catalog()
        with pytest.raises(RegistryError, match="ambiguous"):
            resolve_catalog_entry("shared", entries=entries)
        assert resolve_catalog_entry("shared", "environment", entries=entries).kind == "environment"
        assert resolve_catalog_entry("shared", "benchmark", entries=entries).kind == "benchmark"

    def test_manifest_metadata_is_available_through_legacy_environment_api(self, tmp_path: Path) -> None:
        manifest_path = _write_manifest(tmp_path, "environments", "alpha", _manifest("alpha"))

        environments = _discover_environments_in_dir(tmp_path / "environments")

        assert environments["alpha"].manifest_path == manifest_path
        assert environments["alpha"].status == "experimental"

    def test_discovers_only_runnable_resource_server_configs(self, tmp_path: Path, monkeypatch) -> None:
        configs = tmp_path / "resources_servers" / "mcqa" / "configs"
        configs.mkdir(parents=True)
        configs.joinpath("mcqa.yaml").write_text(
            "resource:\n"
            "  resources_servers:\n"
            "    mcqa: {entrypoint: app.py, domain: knowledge, description: Multiple choice scoring}\n"
            "agent:\n"
            "  responses_api_agents:\n"
            "    simple_agent:\n"
            "      datasets:\n"
            "      - {name: train, type: train, jsonl_fpath: train.jsonl}\n",
            encoding="utf-8",
        )
        configs.joinpath("science.yaml").write_text(
            "resource:\n"
            "  resources_servers:\n"
            "    mcqa: {entrypoint: app.py, domain: knowledge}\n"
            "agent:\n"
            "  responses_api_agents:\n"
            "    simple_agent:\n"
            "      datasets:\n"
            "      - {name: test, type: benchmark, jsonl_fpath: test.jsonl}\n",
            encoding="utf-8",
        )
        # Malformed: `datasets` is not a list, so the config declares no dataset and is not runnable.
        configs.joinpath("broken.yaml").write_text(
            "resource:\n"
            "  resources_servers:\n"
            "    mcqa: {entrypoint: app.py, domain: knowledge}\n"
            "agent:\n"
            "  responses_api_agents:\n"
            "    simple_agent:\n"
            "      datasets: 1\n",
            encoding="utf-8",
        )
        pure = tmp_path / "resources_servers" / "judge" / "configs"
        pure.mkdir(parents=True)
        pure.joinpath("judge.yaml").write_text(
            "judge:\n  resources_servers:\n    judge: {entrypoint: app.py, domain: other}\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])

        entries = {(entry.kind, entry.name): entry for entry in discover_environment_catalog()}

        assert set(entries) == {
            ("environment", "resources_servers/mcqa"),
            ("benchmark", "resources_servers/mcqa/science"),
        }
        assert entries[("environment", "resources_servers/mcqa")].resources_server_selector == "mcqa"
        science = entries[("benchmark", "resources_servers/mcqa/science")]
        assert science.resources_server_selector == "mcqa/science"
        assert science.path == tmp_path / "resources_servers" / "mcqa"

        deduplicated = registry_module._discover_resource_workloads(
            tmp_path / "resources_servers",
            claimed=frozenset({("environment", "mcqa")}),
        )
        assert set(deduplicated) == {("benchmark", "resources_servers/mcqa/science")}

    @staticmethod
    def _write_server_config(root: Path, file_name: str, dataset_type: str = "train") -> None:
        configs = root / "resources_servers" / "judge" / "configs"
        configs.mkdir(parents=True, exist_ok=True)
        configs.joinpath(file_name).write_text(
            "resource:\n"
            "  resources_servers:\n"
            "    judge: {entrypoint: app.py, domain: other}\n"
            "agent:\n"
            "  responses_api_agents:\n"
            "    simple_agent:\n"
            "      datasets:\n"
            f"      - {{name: data, type: {dataset_type}, jsonl_fpath: data.jsonl}}\n",
            encoding="utf-8",
        )

    def test_an_entry_hides_the_server_config_it_loads_whatever_its_name(self, tmp_path: Path, monkeypatch) -> None:
        for file_name in ("strict.yaml", "lenient.yaml", "loose.yaml"):
            self._write_server_config(tmp_path, file_name)
        # Neither entry has the config's own name ("strict", "lenient"), so only what the entries load can hide a row.
        manifest_path = _write_manifest(
            tmp_path, "environments", "judge/strict_variant", _manifest("judge/strict_variant"), with_config=False
        )
        manifest_path.with_name("config.yaml").write_text(
            "config_paths:\n- resources_servers/judge/configs/strict.yaml\n", encoding="utf-8"
        )
        _make_env(
            tmp_path / "environments",
            "legacy_judge",
            "config_paths:\n- resources_servers/judge/configs/lenient.yaml\n",
        )
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])

        names = [entry.name for entry in discover_environment_catalog()]

        assert names == ["judge/strict_variant", "legacy_judge", "resources_servers/judge/loose"]

    def test_an_entry_of_the_other_kind_leaves_the_server_config_listed(self, tmp_path: Path, monkeypatch) -> None:
        self._write_server_config(tmp_path, "strict.yaml")
        benchmark = tmp_path / "benchmarks" / "judge_bench" / "config.yaml"
        benchmark.parent.mkdir(parents=True)
        benchmark.write_text(
            "config_paths:\n- resources_servers/judge/configs/strict.yaml\n"
            "bench_agent:\n"
            "  responses_api_agents:\n"
            "    simple_agent:\n"
            "      datasets:\n"
            "      - {name: test, type: benchmark, jsonl_fpath: test.jsonl}\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])

        entries = {(entry.kind, entry.name) for entry in discover_environment_catalog()}

        # The benchmark loads the config for its server; the config's own training set stays listed.
        assert entries == {("benchmark", "judge_bench"), ("environment", "resources_servers/judge/strict")}

    def test_an_entry_in_another_root_hides_the_server_config_it_loads(self, tmp_path: Path, monkeypatch) -> None:
        extra, base = tmp_path / "extra", tmp_path / "base"
        self._write_server_config(base, "strict.yaml")
        _make_env(
            extra / "environments", "judge_env", "config_paths:\n- resources_servers/judge/configs/strict.yaml\n"
        )
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [extra, base])

        assert [entry.name for entry in discover_environment_catalog()] == ["judge_env"]


class TestReadEnvironmentDetails:
    def test_extracts_resources_servers_agent_datasets_and_value(self, tmp_path: Path) -> None:
        from nemo_gym.environment.registry import read_environment_details

        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "env:\n"
            "  resources_servers:\n"
            "    my_rs:\n"
            "      domain: agent\n"
            "      description: Desc\n"
            "      value: The value\n"
            "env_agent:\n"
            "  responses_api_agents:\n"
            "    simple_agent:\n"
            "      datasets:\n"
            "      - {name: train, type: train}\n"
            "      - {name: example, type: example}\n"
        )

        details = read_environment_details(cfg)

        assert details["domain"] == "agent" and details["description"] == "Desc"
        assert details["value"] == "The value"
        assert details["resources_servers"] == ["my_rs"]
        assert details["agents"] == ["simple_agent"]
        assert details["datasets"] == ["train", "example"]

    def test_skips_datasets_that_are_not_a_list(self, tmp_path: Path) -> None:
        from nemo_gym.environment.registry import read_environment_details

        cfg = tmp_path / "config.yaml"
        cfg.write_text("env_agent:\n  responses_api_agents:\n    simple_agent:\n      datasets: 1\n")

        details = read_environment_details(cfg)

        assert details["agents"] == ["simple_agent"]
        assert details["datasets"] == []


def _workload(name: str, server: str | None, *, manifest: bool = True) -> registry_module.EnvironmentCatalogEntry:
    root = Path("/catalog") / name
    return registry_module.EnvironmentCatalogEntry(
        name=name,
        config_path=root / "config.yaml",
        path=root,
        kind="benchmark",
        manifest_path=root / "manifest.yaml" if manifest else None,
        resources_server=server,
    )


def test_a_server_used_by_manifest_workloads_is_validated_through_each_of_them(tmp_path: Path) -> None:
    catalog = [_workload("bench_b", "rubric"), _workload("bench_a", "rubric"), _workload("other", "elsewhere")]

    found = registry_module.manifest_workloads_for_server("rubric", tmp_path, catalog)

    assert [entry.name for entry in found] == ["bench_b", "bench_a"]


@pytest.mark.parametrize("legacy_output", registry_module.LEGACY_SERVER_OUTPUTS)
def test_either_legacy_output_keeps_a_server_on_the_legacy_contract(tmp_path: Path, legacy_output: str) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / legacy_output).write_text("{}\n")

    assert registry_module.manifest_workloads_for_server("rubric", tmp_path, [_workload("bench", "rubric")]) == ()


def test_a_server_no_manifest_workload_names_stays_on_the_legacy_contract(tmp_path: Path) -> None:
    catalog = [_workload("bench", "elsewhere"), _workload("unmigrated", "rubric", manifest=False)]

    assert registry_module.manifest_workloads_for_server("rubric", tmp_path, catalog) == ()


def test_manifest_workloads_default_to_the_discovered_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry_module, "discover_environment_catalog", lambda: (_workload("bench", "rubric"),))

    assert [entry.name for entry in registry_module.manifest_workloads_for_server("rubric", tmp_path)] == ["bench"]


class TestRenamedCatalogNames:
    def test_a_renamed_name_resolves_to_its_replacement_with_a_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from nemo_gym.environment.catalog_renames import RENAMED_CATALOG_NAMES

        _write_manifest(tmp_path, "benchmarks", "suite", _manifest("suite", "benchmark"))
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])
        monkeypatch.setitem(RENAMED_CATALOG_NAMES, "suite/opencode", "suite")

        with caplog.at_level("WARNING"):
            entry = resolve_catalog_entry("suite/opencode", "benchmark")

        assert entry.name == "suite"
        assert "Catalog name `suite/opencode` is deprecated" in caplog.text

    @pytest.mark.parametrize("kind", ["benchmark", None])
    def test_an_old_name_whose_config_is_now_a_run_preset_is_unlisted_and_resolves_to_its_replacement(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, kind: str | None
    ) -> None:
        # Without its manifest, the preset's path name would be listed as an entry with no manifest, and the commands
        # that need the manifest (validate, test, publish, reward lookup) would stop at it.
        from nemo_gym.environment.catalog_renames import RENAMED_CATALOG_NAMES

        manifest_path = _write_manifest(tmp_path, "benchmarks", "suite", _manifest("suite", "benchmark"))
        preset = tmp_path / "benchmarks" / "suite" / "hermes.yaml"
        preset.write_text("agent:\n  responses_api_agents:\n    a:\n      datasets:\n      - {type: benchmark}\n")
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])
        monkeypatch.setitem(RENAMED_CATALOG_NAMES, "suite/hermes", "suite")

        assert [entry.name for entry in discover_environment_catalog()] == ["suite"]
        with caplog.at_level("WARNING"):
            entry = resolve_catalog_entry("suite/hermes", kind)

        assert (entry.name, entry.manifest_path) == ("suite", manifest_path)
        assert "Catalog name `suite/hermes` is deprecated: it was renamed to `suite`" in caplog.text

    def test_an_environment_named_like_an_old_benchmark_name_is_listed_and_resolves_to_itself(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Every renamed name was a benchmark's, so an environment of that name is unaffected.
        from nemo_gym.environment.catalog_renames import RENAMED_CATALOG_NAMES

        _write_manifest(tmp_path, "benchmarks", "bird/lite", _manifest("bird/lite", "benchmark"))
        environment_config = _make_env(tmp_path / "environments", "bird", _ENV_CONFIG.format(name="bird"))
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])
        monkeypatch.setitem(RENAMED_CATALOG_NAMES, "bird", "bird/lite")

        assert {(entry.kind, entry.name) for entry in discover_environment_catalog()} == {
            ("benchmark", "bird/lite"),
            ("environment", "bird"),
        }
        with caplog.at_level("WARNING"):
            entry = resolve_catalog_entry("bird", "environment")

        assert (entry.kind, entry.config_path) == ("environment", environment_config)
        assert "deprecated" not in caplog.text

    def test_an_old_benchmark_name_is_not_followed_for_an_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from nemo_gym.environment.catalog_renames import RENAMED_CATALOG_NAMES

        _write_manifest(tmp_path, "environments", "suite", _manifest("suite", "environment"))
        monkeypatch.setattr(registry_module, "component_search_roots", lambda: [tmp_path])
        monkeypatch.setitem(RENAMED_CATALOG_NAMES, "suite/opencode", "suite")

        with pytest.raises(RegistryError, match="Unknown catalog entry 'suite/opencode' with kind 'environment'"):
            resolve_catalog_entry("suite/opencode", "environment")
