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
"""Read-only catalog for manifest-backed and legacy environments and benchmarks."""

import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional

import yaml
from omegaconf import DictConfig, ListConfig, OmegaConf

from nemo_gym import PARENT_DIR, component_search_roots
from nemo_gym.config.config_types import ConfigError
from nemo_gym.data.tasks.harbor.dataset_config import TASKSET_FILE
from nemo_gym.data.tasks.harbor.entries import ENTRIES_SUBDIR, committed_entry_folder
from nemo_gym.data.tasks.harbor.taskset import read_taskset
from nemo_gym.environment.benchmarks import MANIFEST_FILENAME, _benchmark_config_name, _benchmark_config_paths
from nemo_gym.environment.catalog_renames import renamed_catalog_name, renamed_catalog_name_warning
from nemo_gym.environment.discovery import iter_server_configs, read_config_metadata
from nemo_gym.environment.manifest import (
    EnvironmentManifest,
    ManifestError,
    load_manifest,
    resolve_manifest_config_path,
)


logger = logging.getLogger(__name__)

ENVIRONMENTS_SUBDIR = "environments"
# Written at the root of every pulled Harbor dataset (nemo_gym/data/tasks/harbor/manifest.py); discovery stops there.
HARBOR_DATASET_MANIFEST = "manifest.toml"
ENVIRONMENTS_DIR = PARENT_DIR / ENVIRONMENTS_SUBDIR
BENCHMARKS_SUBDIR = "benchmarks"
RESOURCES_SERVERS_SUBDIR = "resources_servers"
ENVIRONMENT_CONFIG_FILENAME = "config.yaml"

CatalogKind = Literal["environment", "benchmark"]
CatalogStatus = Literal["experimental", "no-manifest"]


class RegistryError(ConfigError):
    """A catalog entry is invalid or cannot be selected unambiguously."""


@dataclass(frozen=True)
class EnvironmentCatalogEntry:
    """A discovered runnable unit and its lightweight catalog metadata."""

    # Preserve the historical EnvironmentEntry constructor prefix.
    name: str
    config_path: Path
    path: Path
    description: Optional[str] = None
    domain: Optional[str] = None
    kind: CatalogKind = "environment"
    status: Optional[CatalogStatus] = "no-manifest"
    manifest_path: Optional[Path] = None
    version: Optional[str] = None
    integration_profile: Optional[str] = None
    modality: Optional[tuple[str, ...]] = None
    licensing: Optional[str] = None
    lifecycle: Optional[str] = None
    resources_server_selector: Optional[str] = None
    # Set from the manifest. Entries without one leave these unset, because resolving every legacy config would
    # slow discovery; the catalog views read them from the config when needed.
    resources_server: Optional[str] = None
    agent_server: Optional[str] = None
    # The Harbor target a Harbor-backed workload runs (the manifest's `harbor_target`); `gym eval run` composes its
    # environment server, `gym env start` does not.
    harbor_target: Optional[str] = None
    taskset_path: Path | None = None
    taskset_version: str | None = None


@dataclass(frozen=True)
class EnvironmentEntry(EnvironmentCatalogEntry):
    """A discovered environment: its name, where it lives, and lightweight metadata."""

    kind: CatalogKind = field(default="environment", init=False)


def _enum_value(value: object) -> Optional[str]:
    if value is None:
        return None
    return str(getattr(value, "value", value))


def _path_identity(tree_dir: Path, manifest_path: Path) -> str:
    relative = manifest_path.parent.relative_to(tree_dir)
    if relative == Path("."):
        raise RegistryError(f"Manifest '{manifest_path}' must be inside a named catalog directory.")
    return relative.as_posix()


def folder_in_other_catalog_tree(tree_dir: Path, name: str) -> Path | None:
    """The folder in the other catalog tree of ``tree_dir``'s search root that has the top-level name of ``name``.

    ``tree_dir`` is a search root's ``benchmarks/`` or ``environments/`` folder, and ``name`` a catalog name in it, which
    is its folder path there. A catalog name identifies one entry whatever its kind, so a top-level folder name is used
    in only one of the two trees. `gym env init` and `gym env validate` refuse a name this returns a folder for.
    Discovery does not, so search roots whose trees already share a name keep listing both entries.
    """
    other_subdir = {ENVIRONMENTS_SUBDIR: BENCHMARKS_SUBDIR, BENCHMARKS_SUBDIR: ENVIRONMENTS_SUBDIR}[tree_dir.name]
    folder = tree_dir.parent / other_subdir / name.split("/", 1)[0]
    return folder if folder.is_dir() else None


def _manifest_entry(
    tree_dir: Path,
    manifest_path: Path,
    expected_kind: CatalogKind,
) -> EnvironmentCatalogEntry:
    expected_name = _path_identity(tree_dir, manifest_path)
    manifest: EnvironmentManifest = load_manifest(manifest_path)
    actual_kind = _enum_value(manifest.kind)
    if actual_kind != expected_kind:
        raise RegistryError(
            f"Manifest '{manifest_path}' declares kind '{actual_kind}', "
            f"but its catalog path requires '{expected_kind}'."
        )
    if manifest.name != expected_name:
        raise RegistryError(
            f"Manifest '{manifest_path}' declares name '{manifest.name}', "
            f"but its catalog path requires '{expected_name}'."
        )

    config_path = resolve_manifest_config_path(manifest_path, manifest)
    if not config_path.is_file():
        expected = (
            "a sibling config.yaml" if manifest.config_path == ENVIRONMENT_CONFIG_FILENAME else manifest.config_path
        )
        raise RegistryError(f"Manifest '{manifest_path}' requires {expected} (resolved to '{config_path}').")

    values = {
        "name": manifest.name,
        "config_path": config_path,
        "path": manifest_path.parent,
        "description": manifest.description,
        "domain": _enum_value(manifest.domain),
        "status": "experimental" if manifest.experimental else None,
        "manifest_path": manifest_path,
        "version": manifest.version,
        "integration_profile": _enum_value(manifest.integration_profile),
        "modality": tuple(modality.value for modality in manifest.modality),
        "licensing": manifest.licensing,
        "lifecycle": _enum_value(manifest.lifecycle),
        "resources_server": manifest.resources_server,
        "agent_server": manifest.agent_server,
        "harbor_target": manifest.harbor_target,
    }
    if expected_kind == "environment":
        return EnvironmentEntry(**values)
    return EnvironmentCatalogEntry(kind="benchmark", **values)


def _legacy_entry(name: str, config_path: Path, kind: CatalogKind) -> EnvironmentCatalogEntry:
    domain, description = read_config_metadata(config_path)
    values = {
        "name": name,
        "config_path": config_path,
        "path": config_path.parent,
        "description": description,
        "domain": domain,
    }
    if kind == "environment":
        return EnvironmentEntry(**values)
    return EnvironmentCatalogEntry(kind="benchmark", **values)


def _dataset_blocks(server_config: DictConfig | dict) -> List[DictConfig | dict]:
    """The dataset mappings a server block declares; none when ``datasets`` is not a list, as in a malformed config."""
    datasets = server_config.get("datasets")
    if not isinstance(datasets, (list, ListConfig)):
        return []
    return [dataset for dataset in datasets if isinstance(dataset, (dict, DictConfig))]


def _runnable_resource_config(
    config_path: Path,
) -> tuple[CatalogKind, Optional[str], Optional[str]] | None:
    """Read a resource-tree config that carries its own runnable workload."""
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError):
        return None

    servers = tuple(iter_server_configs(raw))
    if not any(group == "resources_servers" for group, _name, _config in servers):
        return None
    datasets = [
        dataset
        for group, _name, config in servers
        if group == "responses_api_agents"
        for dataset in _dataset_blocks(config)
    ]
    if not datasets:
        return None
    kind: CatalogKind = (
        "benchmark" if any(dataset.get("type") == "benchmark" for dataset in datasets) else "environment"
    )
    domain = next((str(config["domain"]) for _group, _name, config in servers if config.get("domain")), None)
    description = next(
        (str(config["description"]) for _group, _name, config in servers if config.get("description")),
        None,
    )
    return kind, domain, description


def _resource_workload_identity(resources_dir: Path, config_path: Path) -> tuple[str, str]:
    relative = config_path.relative_to(resources_dir)
    component = relative.parts[0]
    flavor = config_path.stem
    name = f"resources_servers/{component}" + (f"/{flavor}" if flavor != component else "")
    selector = component + (f"/{flavor}" if flavor != component else "")
    return name, selector


def _discover_resource_workloads(
    resources_dir: Path,
    *,
    claimed: frozenset[tuple[CatalogKind, str]] = frozenset(),
) -> Dict[tuple[CatalogKind, str], EnvironmentCatalogEntry]:
    """Discover legacy runnable workloads colocated with resources servers."""
    if not resources_dir.is_dir():
        return {}

    entries: Dict[tuple[CatalogKind, str], EnvironmentCatalogEntry] = {}
    for config_path in sorted(resources_dir.glob("*/configs/*.yaml")):
        metadata = _runnable_resource_config(config_path)
        if metadata is None:
            continue
        kind, domain, description = metadata
        name, selector = _resource_workload_identity(resources_dir, config_path)
        canonical_name = selector.rsplit("/", 1)[-1]
        if (kind, canonical_name) in claimed:
            continue
        key = (kind, name)
        if key in claimed or key in entries:
            continue
        values = {
            "name": name,
            "config_path": config_path,
            "path": config_path.parent.parent,
            "description": description,
            "domain": domain,
            "resources_server_selector": selector,
        }
        entries[key] = (
            EnvironmentEntry(**values) if kind == "environment" else EnvironmentCatalogEntry(kind=kind, **values)
        )
    return entries


def _legacy_config_paths(tree_dir: Path, kind: CatalogKind) -> Iterable[tuple[str, Path]]:
    if kind == "benchmark":
        for config_path in _benchmark_config_paths(tree_dir):
            yield _benchmark_config_name(config_path.relative_to(tree_dir)), config_path
        return

    for child in sorted(tree_dir.iterdir()):
        config_path = child / ENVIRONMENT_CONFIG_FILENAME
        if child.is_dir() and config_path.is_file():
            yield child.name, config_path


def _manifest_paths(tree_dir: Path) -> List[Path]:
    """Every ``manifest.yaml`` under ``tree_dir``, without descending into Harbor datasets.

    A fetched dataset (``nemo_gym.data.tasks.harbor.hub.fetch_ref``) lands under ``environments/harbor/`` with a
    Harbor ``manifest.toml`` at its root and hundreds of task folders below. Those folders are data, not
    catalog entries, so the walk stops at any folder holding that file instead of scanning every task. The
    folder itself is still read: a local dataset registered by a ``manifest.yaml`` at its root gets the same
    ``manifest.toml`` the first time it is prepared (``nemo_gym.data.tasks.harbor.manifest.check_manifest``) and
    stays a catalog entry.

    Hidden folders are skipped at every depth, as recursive task discovery skips them
    (``nemo_gym.data.tasks.harbor.task.discover_tasks``): the fetch stages its clone, a copy of every task, in a hidden
    ``.nemo-gym-harbor-*`` folder inside the dataset folder, and a first fetch killed mid-clone leaves it there
    before the ``manifest.toml`` that would stop the walk above it is written.
    """
    found: List[Path] = []
    for current, dirnames, filenames in os.walk(tree_dir):
        if HARBOR_DATASET_MANIFEST in filenames:
            dirnames[:] = []
        dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
        if MANIFEST_FILENAME in filenames:
            found.append(Path(current) / MANIFEST_FILENAME)
    return sorted(found)


def _discover_registry_tree(
    tree_dir: Path,
    kind: CatalogKind,
    *,
    claimed: frozenset[tuple[CatalogKind, str]] = frozenset(),
) -> Dict[tuple[CatalogKind, str], EnvironmentCatalogEntry]:
    """Discover one catalog tree without importing or resolving runnable components."""
    if not tree_dir.is_dir():
        return {}

    entries: Dict[tuple[CatalogKind, str], EnvironmentCatalogEntry] = {}
    manifest_configs: set[Path] = set()
    for manifest_path in _manifest_paths(tree_dir):
        key = (kind, _path_identity(tree_dir, manifest_path))
        if key in claimed:
            continue
        try:
            entry = _manifest_entry(tree_dir, manifest_path, kind)
        except ManifestError:
            continue
        entries[key] = entry
        manifest_configs.add(entry.config_path.resolve())

    for name, config_path in _legacy_config_paths(tree_dir, kind):
        key = (kind, name)
        if key in claimed or key in entries or config_path.resolve() in manifest_configs:
            continue
        if renamed_catalog_name(name, kind) is not None:
            continue  # listed under the name that replaced it; `--benchmark <old name>` still selects this config
        entries[key] = _legacy_entry(name, config_path, kind)
    return entries


def _discover_environments_in_dir(environments_dir: Path) -> Dict[str, EnvironmentEntry]:
    """Map environment name to its effective manifest or legacy entry under one directory."""
    return {
        name: entry
        for (_kind, name), entry in _discover_registry_tree(environments_dir, "environment").items()
        if isinstance(entry, EnvironmentEntry)
    }


def discover_environments() -> Dict[str, EnvironmentEntry]:
    """Discover environments with standard component-root precedence."""
    environments: Dict[str, EnvironmentEntry] = {}
    for root in component_search_roots():
        claimed = frozenset(("environment", name) for name in environments)
        discovered = _discover_registry_tree(root / ENVIRONMENTS_SUBDIR, "environment", claimed=claimed)
        environments.update(
            (name, entry) for (_kind, name), entry in discovered.items() if isinstance(entry, EnvironmentEntry)
        )
    return environments


def _taskset_entries(root: Path, *, roots: list[Path] | None = None) -> Iterable[EnvironmentCatalogEntry]:
    """Read one root in isolation or respect the supplied search order for catalog discovery."""
    if roots is None:
        roots = [root]
    seen: set[str] = set()
    pulled = root / ENTRIES_SUBDIR
    authored = root / ENVIRONMENTS_SUBDIR
    for path in sorted([*pulled.glob(f"*/{TASKSET_FILE}"), *authored.glob(f"*/{TASKSET_FILE}")]):
        if path.parent == pulled or path.parent.name.startswith(".") or path.is_symlink() or path.parent.is_symlink():
            continue
        # A folder in a higher-priority root shadows this target even if it has no taskset.yaml.
        if path.parent.parent == pulled and committed_entry_folder(path.parent.name, roots=roots) != path.parent:
            continue
        try:
            taskset = read_taskset(path.parent)
        except (ValueError, OSError) as error:
            raise RegistryError(f"Invalid taskset {path}: {error}") from error
        if taskset.name in seen:
            raise RegistryError(f"Duplicate taskset {taskset.name!r} under {authored}")
        seen.add(taskset.name)
        yield EnvironmentCatalogEntry(
            name=taskset.name,
            kind=taskset.kind,
            path=path.parent,
            config_path=path,
            description=taskset.description,
            version=taskset.version,
            licensing=taskset.licensing,
            status=None,
            taskset_path=path,
            taskset_version=taskset.version,
            harbor_target=path.parent.name if path.parent.parent == pulled else str(path.parent.resolve()),
        )


def _same_harbor_target(target: str | None, taskset: EnvironmentCatalogEntry) -> bool:
    """A manifest can select the same entry by its bare name or by a path to the folder."""
    return target is not None and (
        target == taskset.harbor_target or Path(target).expanduser().resolve() == taskset.path.resolve()
    )


def discover_environment_catalog() -> tuple[EnvironmentCatalogEntry, ...]:
    """Discover manifest and legacy runnable units across all workload locations."""
    entries: Dict[tuple[CatalogKind, str], EnvironmentCatalogEntry] = {}
    roots = component_search_roots()
    for root in roots:
        for kind, subdir in (("environment", ENVIRONMENTS_SUBDIR), ("benchmark", BENCHMARKS_SUBDIR)):
            discovered = _discover_registry_tree(root / subdir, kind, claimed=frozenset(entries))
            entries.update(discovered)
        entries.update(_discover_resource_workloads(root / RESOURCES_SERVERS_SUBDIR, claimed=frozenset(entries)))
        # While a workload still has a config, keep its selector and composition version.
        for taskset in _taskset_entries(root, roots=roots):
            key = (taskset.kind, taskset.name)
            # A config and its converted tasks may coexist, but they must identify the same catalog entry.
            for existing in entries.values():
                if existing.manifest_path is None or not existing.path.is_relative_to(root):
                    continue
                if _same_harbor_target(existing.harbor_target, taskset) or existing.path == taskset.path:
                    if (existing.kind, existing.name) != key:
                        raise RegistryError(
                            f"{taskset.taskset_path} must keep {existing.kind} name {existing.name!r} "
                            f"from {existing.manifest_path}"
                        )
            previous = entries.get(key)
            if previous is None:
                entries[key] = taskset
            elif previous.taskset_path is None and previous.path.is_relative_to(root):
                if previous.harbor_target and not _same_harbor_target(previous.harbor_target, taskset):
                    raise RegistryError(f"{previous.manifest_path} selects a different target for {taskset.name!r}")
                entries[key] = replace(previous, taskset_path=taskset.taskset_path, taskset_version=taskset.version)
    return tuple(sorted(entries.values(), key=lambda entry: (entry.name.casefold(), entry.name, entry.kind)))


# The outputs of the legacy five-example server contract. A server that has either one stays on that contract.
LEGACY_SERVER_OUTPUTS = ("example_metrics.json", "example_rollouts.jsonl")


def manifest_workloads_for_server(
    server_name: str, server_dir: Path, catalog: Iterable[EnvironmentCatalogEntry] | None = None
) -> tuple[EnvironmentCatalogEntry, ...]:
    """The manifest workloads whose verifier fixtures validate a resources server, or none when it keeps the legacy
    five-example contract.

    A resources server that only manifest workloads use carries committed verifier fixtures instead of the legacy
    ``data/example_metrics.json`` and ``data/example_rollouts.jsonl``. It is validated through every manifest workload
    that names it (each has its own reward contract) when at least one does and the server has neither legacy output.
    Either output keeps the server on the legacy contract, so a partly migrated server is still checked as before.

    ``catalog`` defaults to the discovered catalog; ``server_dir`` is the server's directory, holding its ``data/``.
    """
    workloads = tuple(
        entry
        for entry in (discover_environment_catalog() if catalog is None else catalog)
        if entry.manifest_path is not None and entry.resources_server == server_name
    )
    if any((Path(server_dir) / "data" / name).exists() for name in LEGACY_SERVER_OUTPUTS):
        return ()
    return workloads


def resolve_catalog_entry(
    name: str,
    kind: CatalogKind | str | None = None,
    *,
    entries: Iterable[EnvironmentCatalogEntry] | None = None,
) -> EnvironmentCatalogEntry:
    """Resolve a catalog name, requiring its kind only for a cross-kind collision.

    A renamed catalog name (:data:`~nemo_gym.environment.catalog_renames.RENAMED_CATALOG_NAMES`) that no manifest
    claims resolves to the name that replaced it, with a deprecation warning. Discovery lists no config under an old
    name, so this holds when the old name's config is now a run preset.
    """
    selected_kind = _enum_value(kind)
    if selected_kind not in (None, "environment", "benchmark"):
        raise RegistryError(f"Unknown catalog kind '{selected_kind}'.")

    entries = tuple(discover_environment_catalog() if entries is None else entries)
    matches = [
        entry for entry in entries if entry.name == name and (selected_kind is None or entry.kind == selected_kind)
    ]
    if not matches and (renamed := renamed_catalog_name(name, selected_kind)) is not None:
        logger.warning(renamed_catalog_name_warning(name, renamed))
        return resolve_catalog_entry(renamed, selected_kind, entries=entries)
    if not matches:
        suffix = f" with kind '{selected_kind}'" if selected_kind else ""
        raise RegistryError(f"Unknown catalog entry '{name}'{suffix}.")
    if len(matches) > 1:
        kinds = ", ".join(sorted(entry.kind for entry in matches))
        raise RegistryError(f"Catalog name '{name}' is ambiguous ({kinds}); specify a kind.")
    return matches[0]


def read_environment_details(config_path: Path) -> Dict[str, object]:
    """Deep-parse an environment config for the ``gym list environments <name>`` inspect view.

    Returns ``domain``, ``description`` (via :func:`~nemo_gym.environment.discovery.read_config_metadata`), plus
    ``value``, ``resources_servers`` and ``agents`` (the server names written in this file), and dataset
    ``names`` read from the config's server blocks. Files the config loads or inherits from are not read.
    Never raises: an unreadable config yields empty/None fields.
    """
    domain, description = read_config_metadata(config_path)
    try:
        raw = OmegaConf.to_container(OmegaConf.load(config_path), resolve=False, throw_on_missing=False)
    except Exception:
        raw = None

    value: Optional[str] = None
    resources_servers: List[str] = []
    agents: List[str] = []
    datasets: List[str] = []
    for group_key, server_name, server_config in iter_server_configs(raw):
        if group_key == "resources_servers":
            resources_servers.append(server_name)
            if value is None and server_config.get("value"):
                value = str(server_config["value"])
        elif group_key == "responses_api_agents":
            agents.append(server_name)
            for dataset in _dataset_blocks(server_config):
                if dataset.get("name"):
                    datasets.append(str(dataset["name"]))

    return {
        "domain": domain,
        "description": description,
        "value": value,
        "resources_servers": resources_servers,
        "agents": agents,
        "datasets": datasets,
    }
