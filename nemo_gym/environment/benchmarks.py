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
"""Benchmark discovery and preparation utilities."""

import sys
from glob import glob
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel

from nemo_gym import PARENT_DIR
from nemo_gym.config.config_types import BenchmarkDatasetConfig, ConfigError, DatasetConfig
from nemo_gym.config.global_config import (
    POLICY_MODEL_KEY_NAME,
    GlobalConfigDictParser,
    GlobalConfigDictParserConfig,
    get_first_server_config_dict,
    resolve_dataset_agent,
    taskset_environment_server_name,
)
from nemo_gym.environment.discovery import (
    _parse_no_environment_tolerating_unset_values,
    _scan_servers_for_metadata,
    discover_components,
)


BENCHMARKS_SUBDIR = "benchmarks"
BENCHMARKS_DIR = PARENT_DIR / BENCHMARKS_SUBDIR
MANIFEST_FILENAME = "manifest.yaml"


class BenchmarkConfig(BaseModel):
    name: str  # this is a dataset name, not the config name (they are usually the same)
    path: Path
    # None when the dataset routes by taskset to an Environment Server that fronts several agents.
    agent_name: Optional[str]
    num_repeats: int
    dataset: BenchmarkDatasetConfig | DatasetConfig
    # The Environment Server a taskset dataset routes to; None for datasets routed by agent.
    environment_server: Optional[str] = None
    domain: Optional[str] = None
    description: Optional[str] = None

    @classmethod
    def from_config_path(cls, config_path: Path, *, strict: bool = True) -> "Optional[BenchmarkConfig]":
        return cls.from_initial_config_dict(
            path=config_path, initial_config_dict=OmegaConf.load(config_path), strict=strict
        )

    @classmethod
    def from_initial_config_dict(
        cls, path: Path, initial_config_dict: DictConfig, *, strict: bool = True
    ) -> "Optional[BenchmarkConfig]":
        if POLICY_MODEL_KEY_NAME not in initial_config_dict:
            initial_config_dict = OmegaConf.merge(
                initial_config_dict, GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT
            )

        # `strict=True` (default): unset `???`/`${...}` values are errors, as non-listing workflows expect.
        # `strict=False`: a listing-only offline parse that tolerates those runtime-only values (see the helper).
        if strict:
            global_config_dict = GlobalConfigDictParser().parse_no_environment(
                initial_global_config_dict=initial_config_dict
            )
        else:
            global_config_dict = _parse_no_environment_tolerating_unset_values(initial_config_dict)

        # A benchmark dataset may be declared by an agent block (legacy) or a resources server
        # block (decoupled layout). `resolve_dataset_agent` is the same resolver rollout
        # dispatch uses, so the listed agent is always the agent that runs.
        datasets: List[BenchmarkDatasetConfig] = []
        declaring_instance_names: List[str] = []
        for server_instance_name in global_config_dict:
            server_config = global_config_dict[server_instance_name]
            if not isinstance(server_config, (dict, DictConfig)):
                continue
            is_agent = "responses_api_agents" in server_config
            if not is_agent and "resources_servers" not in server_config:
                continue

            inner_server_config = get_first_server_config_dict(global_config_dict, server_instance_name)

            for dataset in inner_server_config.get("datasets") or []:
                if dataset["type"] != "benchmark":
                    continue

                datasets.append(BenchmarkDatasetConfig.model_validate(dataset))
                declaring_instance_names.append(str(server_instance_name))

        if len(datasets) < 1:
            return

        # A config resolving to several benchmark datasets is an eval suite. Reporting the first would alias
        # the suite to whichever benchmark happened to sort first, under the suite's own name.
        if len(datasets) > 1:
            print(
                f"Warning: skipping '{path}': it resolves to {len(datasets)} benchmark datasets, "
                "so it is an eval suite rather than a single benchmark.",
                file=sys.stderr,
            )
            return

        dataset = datasets[0]

        try:
            agent_name = resolve_dataset_agent(
                global_config_dict, declaring_instance_names[0], pin=dataset.agent, taskset=dataset.taskset
            )
        except ConfigError as e:
            raise ConfigError(f"Benchmark config {path}: dataset {dataset.name!r}: {e}") from e

        # Keep inline metadata precedence, then fill missing fields from the config already resolved above.
        raw = OmegaConf.to_container(initial_config_dict, resolve=False, throw_on_missing=False)
        domain, description = _scan_servers_for_metadata(raw)
        resolved_domain, resolved_description = _scan_servers_for_metadata(global_config_dict)

        return cls(
            domain=domain if domain is not None else resolved_domain,
            description=description if description is not None else resolved_description,
            name=dataset.name,
            path=path,
            agent_name=agent_name,
            num_repeats=dataset.num_repeats,
            dataset=dataset,
            environment_server=taskset_environment_server_name(global_config_dict, dataset.taskset),
        )


def _benchmark_config_name(rel_config_path: Path) -> str:
    """The name of the benchmark config, given its path relative to ``benchmarks/``, sans ``.yaml``.

    This is the identity we key benchmarks by when no manifest names the config, so a listed benchmark is always a
    valid ``--benchmark`` argument.
    """
    rel = rel_config_path.with_suffix("")
    parts = rel.parts
    if len(parts) == 2 and parts[1] == "config":
        return parts[0]
    return rel.as_posix()


def _is_benchmark_config(config_path: Path) -> bool:
    """True if the config declares exactly one `type: benchmark` dataset in its own structure.

    A raw single-file parse (no `config_paths`/interpolation resolution), so it's format-agnostic and can't
    fail on includes. Declaring several makes it an eval suite rather than a benchmark: there is no single
    name, agent, or repeat count to catalog it under, so it is not a valid `--benchmark` argument. An
    unparseable file is kept (returns True) so the resolve step surfaces a diagnostic.
    """
    if config_path.name == MANIFEST_FILENAME:
        return False

    def count(node: object) -> int:
        if isinstance(node, dict):
            return (1 if node.get("type") == "benchmark" else 0) + sum(count(v) for v in node.values())
        if isinstance(node, list):
            return sum(count(v) for v in node)
        return 0

    try:
        return count(yaml.safe_load(config_path.read_text(errors="ignore"))) == 1
    except yaml.YAMLError:
        return True


def _benchmark_config_paths(benchmarks_dir: Path) -> List[Path]:
    """Sorted config paths under one dir that declare a benchmark, discovered by content.

    A config is a benchmark iff it declares exactly one `type: benchmark` dataset, regardless of filename, so
    we scan every yaml. :func:`_is_benchmark_config` is a cheap prefilter (pay the resolve cost only on real
    candidates) that also catches non-`config.yaml` names like tau2's `configs/*.yaml`. Empty if dir missing.
    """
    if not benchmarks_dir.is_dir():
        return []
    config_paths = [benchmarks_dir / p for p in glob("**/*.yaml", root_dir=benchmarks_dir, recursive=True)]
    return sorted(p for p in config_paths if _is_benchmark_config(p))


def _catalog_names_by_config(benchmarks_dir: Path) -> dict[Path, list[str]]:
    """The catalog names of each config that loadable benchmark manifests under ``benchmarks_dir`` point at."""
    # Imported here: the registry imports this module.
    from nemo_gym.environment.manifest import ManifestError
    from nemo_gym.environment.registry import RegistryError, _manifest_entry, _manifest_paths

    names: dict[Path, list[str]] = {}
    for manifest_path in _manifest_paths(benchmarks_dir):
        try:
            entry = _manifest_entry(benchmarks_dir, manifest_path, "benchmark")
        except (ManifestError, RegistryError):
            continue  # the catalog skips or refuses it; the config keeps its path name
        names.setdefault(entry.config_path.resolve(), []).append(entry.name)
    return names


def _discover_benchmarks_in_dir(benchmarks_dir: Path) -> Dict[str, BenchmarkConfig]:
    """Map benchmark name -> :class:`BenchmarkConfig` for every benchmark config under one dir.

    A config that a manifest points at is listed under the manifest's catalog name, which ``--benchmark`` selects;
    any other config under its path name, unless that name is a catalog name, which selects the manifest's config.
    """
    catalog_names = _catalog_names_by_config(benchmarks_dir)
    claimed = {name for names in catalog_names.values() for name in names}
    benchmarks_dict = dict()
    for config_path in _benchmark_config_paths(benchmarks_dir):
        try:
            # Listing has no runtime context, so tolerate unset runtime-only values.
            maybe_bc = BenchmarkConfig.from_config_path(config_path, strict=False)
        except Exception as e:
            # Still unresolvable (e.g. missing runtime-only values) — skip with a warning rather than fail
            # the whole listing, so it isn't silently invisible.
            print(
                f"Warning: skipping benchmark config '{config_path}': could not resolve it "
                f"({type(e).__name__}: {str(e).splitlines()[0]}).",
                file=sys.stderr,
            )
            continue
        if not maybe_bc:
            continue

        names = catalog_names.get(config_path.resolve())
        if names is None:
            path_name = _benchmark_config_name(config_path.relative_to(benchmarks_dir))
            if path_name in claimed:
                continue
            names = [path_name]
        benchmarks_dict.update(dict.fromkeys(names, maybe_bc))

    return benchmarks_dict


def discover_benchmarks() -> Dict[str, BenchmarkConfig]:
    """Map benchmark name -> :class:`BenchmarkConfig` for every discoverable benchmark config.

    Scans the ``benchmarks/`` subdir of every :func:`~nemo_gym.environment.discovery.component_search_roots` root
    (``NEMO_GYM_EXTRA_ROOTS`` + cwd + built-ins), merged so user benchmarks shadow same-named built-ins.
    """
    return discover_components(BENCHMARKS_SUBDIR, _discover_benchmarks_in_dir)


# Backward-compatibility shims (CLI refactor): these symbols moved to `nemo_gym.cli.eval`.
# Re-exported lazily to avoid a circular import; accessing them emits a DeprecationWarning.
from nemo_gym.utils.compat import moved_attr_getter  # noqa: E402


__getattr__ = moved_attr_getter(
    __name__,
    {
        "list_benchmarks": "nemo_gym.cli.eval",
        "PrepareBenchmarkConfig": "nemo_gym.environment.benchmark_preparation",
        "prepare_benchmark": "nemo_gym.cli.eval",
    },
)
