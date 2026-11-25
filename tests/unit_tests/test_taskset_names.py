# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Repository check: a taskset names the catalog entry its tasks belong to, as `<catalog name>[:<label>]`.

Results carry the catalog name in `_ng_taskset` (and an episode request's in `task_id.taskset`), so every dataset a
catalog config declares names its taskset, and every manifest's config runs that manifest's taskset. A config that a
manifest points at may only declare tasksets named after that manifest. A run preset (a config with no manifest) is
held to the one manifest whose dataset it runs, else to the manifest whose config sits beside it (when the configs of
several manifests sit there, the one its tasksets and routes name), or else to the nearest manifest above it. The
optional label is run-local, such as a split (`:train`), a harness route (`:opencode`) or another test set of the entry
(`:conv`). A config in a catalog folder that no manifest owns yet names nothing, and configs outside the catalog trees,
such as a resources server's example config, name no catalog entry, so only the renamed names are refused there.
"""

import re
import subprocess
import sys
from functools import cache
from pathlib import Path

import pytest
import yaml
from omegaconf import DictConfig, ListConfig, OmegaConf

from nemo_gym.config.config_types import ConfigPathNotFoundError
from nemo_gym.config.global_config import GlobalConfigDictParser
from nemo_gym.data.taskset_renames import RENAMED_TASKSETS
from nemo_gym.environment.catalog_renames import RENAMED_CATALOG_NAMES
from nemo_gym.environment.discovery import iter_server_configs
from nemo_gym.environment.registry import discover_environment_catalog


REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_TREES = ("benchmarks", "environments")
ROUTES_KEY = "environment_server_routes"
# A label is one name with no `/` or `:`, so `<catalog name>:<label>` splits at the only `:`.
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_INCLUDED = "its config includes the dataset from a resources server config, outside the catalog trees"
_TASK_FOLDERS = "a task-folder benchmark: `gym eval run` writes its dataset and route from `harbor_target`"
# Manifests whose config declares no dataset that names them, and why. This list only shrinks: an entry that is no
# longer needed fails the check.
UNNAMED_MANIFESTS = {
    "agentic_if_realworld": _INCLUDED,
    "example_single_tool_call": _INCLUDED,
    "mm_coding_single": _INCLUDED,
    "rna_design": _INCLUDED,
    "terminal_bench_2_1": _TASK_FOLDERS,
    "terminal_bench_4": _TASK_FOLDERS,
    "terminal_bench_science": _TASK_FOLDERS,
    "vision2code": _INCLUDED,
}


def taskset_problem(taskset: str, catalog_name: str) -> str | None:
    """Why ``taskset`` does not name the catalog entry ``catalog_name``, or None when it does."""
    if taskset == catalog_name:
        return None
    if not taskset.startswith(f"{catalog_name}:"):
        return f"must be `{catalog_name}` or `{catalog_name}:<label>`"
    if not LABEL.fullmatch(taskset.removeprefix(f"{catalog_name}:")):
        return "its label must be one name of letters, digits, `_`, `.` or `-`"
    return None


def renamed_problem(taskset: str) -> str | None:
    """Why ``taskset`` is a renamed name, or None when it is not."""
    if taskset in RENAMED_TASKSETS:
        return f"was renamed to {', '.join(f'`{new}`' for new in RENAMED_TASKSETS[taskset])}"
    catalog_name = taskset.partition(":")[0]
    if catalog_name in RENAMED_CATALOG_NAMES:
        return f"names `{catalog_name}`, which was renamed to `{RENAMED_CATALOG_NAMES[catalog_name]}`"
    return None


def _tracked_yaml() -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "*.yaml", "*.yml"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return [REPO_ROOT / line for line in listed.stdout.splitlines()]


def _load(path: Path) -> object:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError):
        return None


def _route_keys(config: object) -> set[str]:
    routes = config.get(ROUTES_KEY) if isinstance(config, (dict, DictConfig)) else None
    return {str(key) for key in routes} if isinstance(routes, (dict, DictConfig)) else set()


def _datasets(config: object) -> list[dict | DictConfig]:
    """The dataset entries of every server block in ``config``."""
    found = []
    for _group, _name, server in iter_server_configs(config):
        datasets = server.get("datasets")
        for dataset in datasets if isinstance(datasets, (list, ListConfig)) else ():
            if isinstance(dataset, (dict, DictConfig)):
                found.append(dataset)
    return found


def _dataset_tasksets(config: object) -> set[str]:
    return {str(dataset["taskset"]) for dataset in _datasets(config) if dataset.get("taskset") is not None}


@cache
def _composed(config_path: Path) -> dict:
    """The config as a run merges it from its `config_paths`, without resolving any value."""
    _paths, configs = GlobalConfigDictParser().load_extra_config_paths([str(config_path)])
    return OmegaConf.to_container(OmegaConf.merge(*configs), resolve=False, throw_on_missing=False)


@cache
def _catalog_names_by_config() -> dict[Path, str]:
    """The catalog name each manifest gives its config."""
    return {
        entry.config_path.resolve(): entry.name
        for entry in discover_environment_catalog()
        if entry.manifest_path is not None and REPO_ROOT in entry.manifest_path.resolve().parents
    }


@cache
def _catalog_names_by_dataset() -> dict[str, set[str]]:
    """The catalog names of the manifests that declare each dataset file."""
    names: dict[str, set[str]] = {}
    for entry in discover_environment_catalog():
        if entry.manifest_path is None or REPO_ROOT not in entry.manifest_path.resolve().parents:
            continue
        for dataset in (_load(entry.manifest_path) or {}).get("datasets") or ():
            names.setdefault(str(dataset.get("jsonl_fpath")), set()).add(entry.name)
    return names


@cache
def _manifest_folders() -> dict[Path, str]:
    return {
        entry.manifest_path.resolve().parent: entry.name
        for entry in discover_environment_catalog()
        if entry.manifest_path is not None and REPO_ROOT in entry.manifest_path.resolve().parents
    }


def _declared_names(config_path: Path) -> set[tuple[str, str]]:
    """The config's own routes and the tasksets of every dataset it runs, its own or included, as ``(kind, name)``."""
    own = _load(config_path)
    if not isinstance(own, dict):
        return set()
    # A route the config takes from a component it includes belongs to that component.
    named = {("route", key) for key in _route_keys(own)}
    try:
        composed = _composed(config_path)
    except ConfigPathNotFoundError:
        composed = own  # a config that includes a missing file still declares its own datasets
    return named | {("taskset", taskset) for taskset in _dataset_tasksets(composed)}


def _owning_catalog_name(config_path: Path) -> str | None:
    """The catalog name a config's tasksets must carry, or None when no catalog entry owns the config.

    A run preset is matched first by what it runs: the one manifest that declares its datasets' files
    (`hle_diamond/opencode.yaml` runs `hle_diamond/text`'s rows). Otherwise it is matched by where it sits: beside the
    config of exactly one manifest (`deepsearchqa/configs/deepsearchqa_codex.yaml` beside `deepsearchqa/long_run`'s
    Claude Code copy), else under the nearest manifest above it. When the configs of several manifests sit beside it,
    it is held to the one of them that its tasksets and routes name: `terminal_bench_science/miniswe_legacy_agent.yaml`
    sits beside the configs of `terminal_bench_science` (`miniswe.yaml`) and `terminal_bench_science/resources_server`
    (`codex.yaml`). When they name none of them, or more than one, the nearest manifest above holds it.
    """
    config_path = config_path.resolve()
    names = _catalog_names_by_config()
    if (name := names.get(config_path)) is not None:
        return name
    if config_path.relative_to(REPO_ROOT).parts[0] not in CATALOG_TREES:
        return None
    try:
        datasets = _datasets(_composed(config_path))
    except ConfigPathNotFoundError:
        datasets = _datasets(_load(config_path))
    declared = _catalog_names_by_dataset()
    runs = {frozenset(owners) for dataset in datasets if (owners := declared.get(str(dataset.get("jsonl_fpath"))))}
    if len(runs) == 1 and len(owners := runs.pop()) == 1:
        return next(iter(owners))
    beside = {name for config, name in names.items() if config.parent == config_path.parent}
    if len(beside) > 1:
        beside &= {name.partition(":")[0] for _kind, name in _declared_names(config_path)}
    if len(beside) == 1:
        return beside.pop()
    folders = _manifest_folders()
    return next((folders[folder] for folder in config_path.parents if folder in folders), None)


def test_every_catalog_config_names_its_catalog_entry_in_its_tasksets() -> None:
    problems = []
    for path in _tracked_yaml():
        if path.name == "manifest.yaml" or (catalog_name := _owning_catalog_name(path)) is None:
            continue
        for kind, name in sorted(_declared_names(path)):
            if (problem := taskset_problem(name, catalog_name)) is not None:
                problems.append(f"{path.relative_to(REPO_ROOT)}: {kind} `{name}` {problem}")
    assert not problems, "Tasksets that do not name their catalog entry:\n" + "\n".join(problems)


def test_every_dataset_of_a_catalog_config_declares_its_taskset() -> None:
    # Rollout collection records the declared taskset on every result, so a dataset without one leaves its results
    # unnamed. Only the config's own declarations count; one it includes from another catalog config is checked there.
    problems = []
    for path in _tracked_yaml():
        if path.name == "manifest.yaml" or (catalog_name := _owning_catalog_name(path)) is None:
            continue
        own = _load(path)
        for dataset in _datasets(own) if isinstance(own, dict) else ():
            if dataset.get("taskset") is None:
                problems.append(
                    f"{path.relative_to(REPO_ROOT)}: dataset `{dataset.get('name')}` sets no `taskset`; "
                    f"name it `{catalog_name}`, or `{catalog_name}:<label>` for a split such as `:train`"
                )
    assert not problems, "Datasets that do not name their taskset:\n" + "\n".join(problems)


def test_every_manifests_config_runs_its_taskset() -> None:
    problems = []
    for config_path, catalog_name in sorted(_catalog_names_by_config().items()):
        try:
            tasksets = _dataset_tasksets(_composed(config_path))
        except ConfigPathNotFoundError:
            tasksets = _dataset_tasksets(_load(config_path))
        named = any(taskset_problem(taskset, catalog_name) is None for taskset in tasksets)
        if named == (catalog_name in UNNAMED_MANIFESTS):
            listed = "is listed in UNNAMED_MANIFESTS but names it; remove the entry" if named else "names no dataset"
            problems.append(f"{config_path.relative_to(REPO_ROOT)}: `{catalog_name}` {listed}")
    assert not problems, "Manifest configs that do not run their taskset:\n" + "\n".join(problems)


@pytest.mark.parametrize(
    ("declares", "owner"),
    [
        ({"datasets": [{"name": "benchmark", "taskset": "suite/server"}]}, "suite/server"),
        ({"datasets": [{"name": "example", "taskset": "suite/server:example"}]}, "suite/server"),
        ({"routes": ["suite/server"]}, "suite/server"),
        ({"datasets": [{"name": "benchmark", "taskset": "suite:relay"}]}, "suite"),
        # Naming neither entry, or both, leaves the nearest manifest above to hold it.
        ({"datasets": [{"name": "benchmark"}]}, "suite"),
        ({"datasets": [{"name": "a", "taskset": "suite"}, {"name": "b", "taskset": "suite/server"}]}, "suite"),
    ],
)
def test_a_run_preset_beside_several_entries_configs_belongs_to_the_one_it_names(
    declares: dict, owner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As in Terminal-Bench-Science's folder: the Harbor entry's config and the resources-server entry's config, whose
    # manifest sits in a subfolder and points up at it, share the folder with the run presets.
    root = tmp_path.resolve()
    folder = root / "benchmarks" / "suite"
    folder.mkdir(parents=True)
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "REPO_ROOT", root)
    monkeypatch.setattr(
        module,
        "_catalog_names_by_config",
        lambda: {folder / "harbor.yaml": "suite", folder / "server.yaml": "suite/server"},
    )
    monkeypatch.setattr(module, "_catalog_names_by_dataset", lambda: {})
    monkeypatch.setattr(module, "_manifest_folders", lambda: {folder: "suite", folder / "server": "suite/server"})
    config: dict = {
        "suite_agent": {"responses_api_agents": {"relay_agent": {"datasets": declares.get("datasets", [])}}}
    }
    if "routes" in declares:
        config[ROUTES_KEY] = {route: "suite_environment_server" for route in declares["routes"]}
    preset = folder / "preset.yaml"
    preset.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert _owning_catalog_name(preset) == owner


def test_no_config_uses_a_renamed_taskset() -> None:
    problems = []
    for path in _tracked_yaml():
        config = _load(path)
        for name in sorted(_route_keys(config) | _dataset_tasksets(config)):
            if (problem := renamed_problem(name)) is not None:
                problems.append(f"{path.relative_to(REPO_ROOT)}: `{name}` {problem}")
    assert not problems, "Configs that use a renamed taskset:\n" + "\n".join(problems)


@pytest.mark.parametrize(
    ("taskset", "problem"),
    [
        ("swebench/verified", None),
        ("swebench/verified:opencode", None),
        ("swebench/verified:train-2", None),
        ("swebench:verified", "must be `swebench/verified` or `swebench/verified:<label>`"),
        ("swebench/verified/opencode", "must be `swebench/verified` or `swebench/verified:<label>`"),
        ("swebench/verifiedx", "must be `swebench/verified` or `swebench/verified:<label>`"),
        ("swebench/verified:", "its label must be one name"),
        ("swebench/verified:a:b", "its label must be one name"),
        ("swebench/verified:a/b", "its label must be one name"),
    ],
)
def test_a_taskset_is_its_catalog_name_and_an_optional_label(taskset: str, problem: str | None) -> None:
    found = taskset_problem(taskset, "swebench/verified")
    assert found == problem if problem is None else found.startswith(problem)


def test_a_taskset_under_a_renamed_catalog_name_is_refused() -> None:
    # `bird_interact:c_interact` would otherwise read as the catalog name `bird_interact` and a label.
    assert renamed_problem("bird_interact:c_interact") is not None
    assert renamed_problem("bird_interact:anything") == (
        "names `bird_interact`, which was renamed to `bird_interact/lite/c_interact`"
    )
    assert renamed_problem("bird_interact/lite/c_interact") is None
