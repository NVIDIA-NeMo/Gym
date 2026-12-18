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
"""Repository check: a taskset names the catalog entry its tasks belong to, as `<catalog name>[:<label>]`.

Results carry the catalog name in `_ng_taskset` (and an episode request's in `task_id.taskset`), so every dataset a
catalog config declares names its taskset, and every manifest's config runs that manifest's taskset. A config that a
manifest points at may only declare tasksets named after that manifest. A run preset (a config with no manifest) is
held to the manifest whose dataset it runs, else to the manifest whose config sits beside it (when the configs of
several manifests sit there, the one its tasksets and routes name), or else to the nearest manifest above it. When
several manifests declare that dataset, as entries that run the same rows with different tools do, the preset may name
any of them that is its place's entry or nested under it, or any of them when none is. The optional label is run-local,
such as a split (`:train`), a harness route (`:opencode`) or a smoke run (`:smoke`). A config in a catalog folder that
no manifest owns yet names nothing, and configs outside the catalog trees, such as a resources server's example config,
name no catalog entry, so only the renamed names are refused there. A suite's config, one that includes the configs of
other entries, holds the datasets it takes from them to those entries.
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
_SUITE = "a suite: its config only combines other entries' configs, whose datasets name those entries"
# Manifests whose config declares no dataset that names them, and why. This list only shrinks: an entry that is no
# longer needed fails the check.
UNNAMED_MANIFESTS = {
    "agentic_if_realworld": _INCLUDED,
    "example_single_tool_call": _INCLUDED,
    "litmus-bench": _SUITE,
    "mm_coding_single": _INCLUDED,
    "rna_design": _INCLUDED,
    "shellbench": _TASK_FOLDERS,
    "terminal_bench_2_1": _TASK_FOLDERS,
    "terminal_bench_4": _TASK_FOLDERS,
    "terminal_bench_science": _TASK_FOLDERS,
    "vision2code": _INCLUDED,
}
# Run presets held to the entry their place gives, not to the entry that declares their dataset, and why. A dataset
# file names rows, not the tools an entry grants, so the check cannot tell these presets from that entry's own runs.
# This list only shrinks: an entry that is no longer needed fails the check.
NOT_HELD_TO_THEIR_DATASET = {
    "benchmarks/browsecomp/configs/browsecomp_opencode_legacy_agent.yaml": (
        "runs builtin_search's questions from prepare.py's rows file, for the deprecated relay agent"
    ),
}
# Configs in a catalog folder that run a measurement no manifest declares yet, so no catalog name fits their tasksets,
# and why. Their place alone would hold them to a neighbouring entry they do not measure. This list only shrinks: an
# entry that a manifest points at fails the check.
_PREFIX_PASS_K_ARM = (
    "an arm of prefix pass@K whose rows no manifest declares; only the AutomationBench arm has an entry, and the README "
    "says not to compare an AutomationBench prefix pass@K with a SWE one"
)
WITHOUT_A_CATALOG_ENTRY = {
    "benchmarks/prefix_pass_k/deepswe.yaml": _PREFIX_PASS_K_ARM,
    "benchmarks/prefix_pass_k/pro.yaml": _PREFIX_PASS_K_ARM,
    "benchmarks/prefix_pass_k/verified.yaml": _PREFIX_PASS_K_ARM,
}
# Training environments' configs whose datasets name no taskset yet, and why. A new environment names its taskset from
# the start. This list only shrinks: a listed config whose datasets all name their taskset fails the check.
_AWAITING_TRAINING_OWNERS = (
    "training set from #6317: adding `taskset:` changes what its rows carry, so it waits for the training owners' OK "
    "(follow-up)"
)
_TRAINING_CONFIG_IN_A_BENCHMARK = (
    "training config main added beside a benchmark; adding `taskset:` changes what its rows carry, so it waits for "
    "the training owners' OK, as the training sets from #6317 do (follow-up)"
)
TRAINING_SETS_WITHOUT_A_TASKSET = {
    "benchmarks/litmus-bench/config_train.yaml": _TRAINING_CONFIG_IN_A_BENCHMARK,
    "environments/abstention/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/arc_agi/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/blackjack/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/calendar/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/calendar_v2/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/circle_click/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/circle_count/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/claude_code_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/claude_code_reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/cline_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/code_gen/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/codex_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/codex_reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/hermes_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/hermes_reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/instruction_following/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/kilocode_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/langgraph_orchestrator_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/langgraph_orchestrator_reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/langgraph_parallel_thinking_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/langgraph_parallel_thinking_reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/langgraph_reflection_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/langgraph_reflection_reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/langgraph_rewoo_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/langgraph_rewoo_reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/nemo_fabric_deepagents_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/nemo_fabric_deepagents_reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/openclaw_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/openclaw_reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/opencode_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/opencode_reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/pi_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/pi_reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/prime_agent_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/prime_agent_reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/simple_strands_math/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/simple_strands_reasoning_gym/config.yaml": _AWAITING_TRAINING_OWNERS,
    "environments/workplace_assistant/config.yaml": _AWAITING_TRAINING_OWNERS,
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


def tasksets_problem(taskset: str, catalog_names: frozenset[str]) -> str | None:
    """Why ``taskset`` names none of the catalog entries ``catalog_names``, or None when it names one."""
    problems = [taskset_problem(taskset, name) for name in sorted(catalog_names)]
    if None in problems:
        return None
    if len(problems) == 1:
        return problems[0]
    return f"must name one of {_listed(catalog_names)}, each with an optional `:<label>`"


def _listed(catalog_names: frozenset[str]) -> str:
    names = [f"`{name}`" for name in sorted(catalog_names)]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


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
    tasksets = _dataset_tasksets(composed) - _member_tasksets(config_path)
    return named | {("taskset", taskset) for taskset in tasksets}


def _member_tasksets(config_path: Path) -> set[str]:
    """The tasksets a suite takes from the configs of other catalog entries that it includes.

    `litmus-bench`'s config only combines the configs of `litmus-bench/direct` and
    `litmus-bench/tier7`, whose datasets name those entries; each is held to its own entry, not to the suite's.
    """
    own = _load(config_path)
    members: set[str] = set()
    for included in (own.get("config_paths") or ()) if isinstance(own, dict) else ():
        member_path = (REPO_ROOT / str(included)).resolve()
        member = _catalog_names_by_config().get(member_path)
        if member is None or member_path == config_path.resolve():
            continue
        members |= {
            taskset for taskset in _dataset_tasksets(_composed(member_path)) if not taskset_problem(taskset, member)
        }
    return members


def _dataset_owners(config_path: Path) -> frozenset[str]:
    """The catalog names of the manifests that declare the dataset files a config runs, when all its files agree.

    Only datasets that name a taskset count: a dataset without one that the config includes from a resources server,
    such as the Arena server's `validation` set, is not one of the config's tasksets.
    """
    try:
        datasets = _datasets(_composed(config_path))
    except ConfigPathNotFoundError:
        datasets = _datasets(_load(config_path))
    declared = _catalog_names_by_dataset()
    runs = {
        frozenset(owners)
        for dataset in datasets
        if dataset.get("taskset") is not None and (owners := declared.get(str(dataset.get("jsonl_fpath"))))
    }
    return runs.pop() if len(runs) == 1 else frozenset()


def _placed_catalog_name(config_path: Path) -> str | None:
    """The catalog name a config's place gives: the one manifest config beside it, else the nearest manifest above."""
    beside = {name for config, name in _catalog_names_by_config().items() if config.parent == config_path.parent}
    if len(beside) == 1:
        return beside.pop()
    folders = _manifest_folders()
    return next((folders[folder] for folder in config_path.parents if folder in folders), None)


def _named_beside(config_path: Path) -> str | None:
    """The one entry, of several whose configs sit beside a config, that the config's tasksets and routes name.

    `terminal_bench_science/miniswe_legacy_agent.yaml` sits beside the configs of `terminal_bench_science`
    (`miniswe.yaml`) and `terminal_bench_science/all_tasks` (`codex.yaml`), and runs rows that no manifest
    declares.
    """
    beside = {name for config, name in _catalog_names_by_config().items() if config.parent == config_path.parent}
    named = beside & {name.partition(":")[0] for _kind, name in _declared_names(config_path)}
    return named.pop() if len(beside) > 1 and len(named) == 1 else None


def _owning_catalog_names(config_path: Path) -> frozenset[str]:
    """The catalog names a config's tasksets may carry, one of them each; empty when no catalog entry owns the config.

    A run preset is matched first by what it runs: the manifests that declare its datasets' files
    (`hle_diamond/pi.yaml` runs `hle_diamond/text`'s rows). Otherwise it is matched by where it sits: beside the config
    of exactly one manifest (`deepsearchqa/configs/deepsearchqa_codex.yaml` beside `deepsearchqa/long_run`'s Claude
    Code copy), else under the nearest manifest above it. When it runs no manifest's rows and the configs of several
    manifests sit beside it, it is held to the one of them that its tasksets and routes name. When several manifests
    declare its files, an entry that gives the model tools nests under the one it extends, so the preset may name any
    of them that is its place's entry or nested under it, or any of them when none is: `hle_diamond/pi_search.yaml`
    runs the text rows that `hle_diamond/text` runs without tools and its three nested entries run with tools. A
    config in `WITHOUT_A_CATALOG_ENTRY` has none.
    """
    config_path = config_path.resolve()
    if (name := _catalog_names_by_config().get(config_path)) is not None:
        return frozenset({name})
    relative = config_path.relative_to(REPO_ROOT)
    if relative.parts[0] not in CATALOG_TREES or relative.as_posix() in WITHOUT_A_CATALOG_ENTRY:
        return frozenset()
    placed = _placed_catalog_name(config_path)
    owners = frozenset() if relative.as_posix() in NOT_HELD_TO_THEIR_DATASET else _dataset_owners(config_path)
    if len(owners) > 1 and placed is not None:
        owners = frozenset(name for name in owners if name == placed or name.startswith(f"{placed}/")) or owners
    if owners:
        return owners
    if (named := _named_beside(config_path)) is not None:
        return frozenset({named})
    return frozenset() if placed is None else frozenset({placed})


def test_every_catalog_config_names_its_catalog_entry_in_its_tasksets() -> None:
    problems = []
    for path in _tracked_yaml():
        if path.name == "manifest.yaml" or not (catalog_names := _owning_catalog_names(path)):
            continue
        for kind, name in sorted(_declared_names(path)):
            if (problem := tasksets_problem(name, catalog_names)) is not None:
                problems.append(f"{path.relative_to(REPO_ROOT)}: {kind} `{name}` {problem}")
    assert not problems, "Tasksets that do not name their catalog entry:\n" + "\n".join(problems)


def test_every_preset_not_held_to_its_dataset_still_needs_the_exception() -> None:
    problems = []
    for relative in sorted(NOT_HELD_TO_THEIR_DATASET):
        path = REPO_ROOT / relative
        if not path.is_file():
            problems.append(f"{relative}: no such config; remove the entry")
            continue
        owners = _dataset_owners(path.resolve())
        tasksets = _dataset_tasksets(_composed(path))
        if not owners or all(tasksets_problem(taskset, owners) is None for taskset in tasksets):
            problems.append(
                f"{relative}: no entry declares its dataset, or its tasksets name one that does; remove it"
            )
    assert not problems, "Entries of NOT_HELD_TO_THEIR_DATASET that are no longer needed:\n" + "\n".join(problems)


def test_every_config_without_a_catalog_entry_still_needs_the_exception() -> None:
    problems = []
    for relative in sorted(WITHOUT_A_CATALOG_ENTRY):
        path = REPO_ROOT / relative
        if not path.is_file():
            problems.append(f"{relative}: no such config; remove the entry")
        elif (name := _catalog_names_by_config().get(path.resolve())) is not None:
            problems.append(f"{relative}: `{name}`'s manifest points at it; remove the entry")
    assert not problems, "Entries of WITHOUT_A_CATALOG_ENTRY that are no longer needed:\n" + "\n".join(problems)


def test_every_training_set_without_a_taskset_still_needs_the_exception() -> None:
    problems = []
    for relative in sorted(TRAINING_SETS_WITHOUT_A_TASKSET):
        path = REPO_ROOT / relative
        if not path.is_file():
            problems.append(f"{relative}: no such config; remove the entry")
            continue
        own = _load(path)
        if all(dataset.get("taskset") is not None for dataset in (_datasets(own) if isinstance(own, dict) else ())):
            problems.append(f"{relative}: every dataset names its taskset; remove the entry")
    assert not problems, "Entries of TRAINING_SETS_WITHOUT_A_TASKSET that are no longer needed:\n" + "\n".join(
        problems
    )


def test_a_preset_whose_rows_several_entries_declare_names_one_of_them() -> None:
    # Four entries run the HLE-Diamond text rows: with no tools, in a code sandbox, with Tavily search, or with
    # upstream's web tools. A preset in `benchmarks/hle_diamond/` that runs those rows may name any of them, but not
    # `hle_diamond`, the entry its folder holds, whose rows are the full set.
    text_entries = frozenset(
        {
            "hle_diamond/text",
            "hle_diamond/text/code_execution",
            "hle_diamond/text/tavily_search",
            "hle_diamond/text/with_tools",
        }
    )
    assert _owning_catalog_names(REPO_ROOT / "benchmarks/hle_diamond/pi_search.yaml") == text_entries
    assert tasksets_problem("hle_diamond/text/tavily_search", text_entries) is None
    assert tasksets_problem("hle_diamond/text:opencode", text_entries) is None
    assert tasksets_problem("hle_diamond", text_entries) == (
        "must name one of `hle_diamond/text`, `hle_diamond/text/code_execution`, `hle_diamond/text/tavily_search` or "
        "`hle_diamond/text/with_tools`, each with an optional `:<label>`"
    )
    # Only the entries at or below its place count: HLE's presets run rows that a suite's entry outside `hle` declares
    # too, and may name `hle` or an entry nested under it, but not the suite's entry.
    hle_entries = frozenset({"hle", "hle/code_execution", "hle/tavily_search"})
    assert _dataset_owners((REPO_ROOT / "benchmarks/hle/pi.yaml").resolve()) > hle_entries
    assert _owning_catalog_names(REPO_ROOT / "benchmarks/hle/pi.yaml") == hle_entries


@pytest.mark.parametrize("folder", ["apex_shortlist", "browsecomp/configs", "hle", "hle_diamond"])
def test_a_relay_copy_names_the_taskset_of_the_preset_it_copies(folder: str) -> None:
    # A deprecated `*_legacy_agent` copy runs the tasks, tools and scoring of the session preset it copies, only behind
    # the legacy_agent relay, so it files its results under the same taskset.
    def tasksets(config_path: Path) -> set[str]:
        datasets = _datasets(_composed(config_path.resolve()))
        return {str(dataset.get("taskset")) for dataset in datasets if dataset.get("taskset") is not None}

    copies = sorted((REPO_ROOT / "benchmarks" / folder).glob("*_legacy_agent.yaml"))
    assert copies
    for copy in copies:
        preset = copy.with_name(copy.name.removesuffix("_legacy_agent.yaml") + ".yaml")
        assert tasksets(copy) == tasksets(preset) != set(), copy.relative_to(REPO_ROOT)


def test_a_dataset_without_a_taskset_does_not_pick_the_entry() -> None:
    # The GLM judge config also composes the Arena resources server's `validation` set, which names no taskset and
    # sits at `lmarena_v3`'s data file; the preset runs `lmarena_v3/nano35`'s rows.
    config = (REPO_ROOT / "benchmarks/lmarena_v3/config_nano35_glm53_judge.yaml").resolve()
    assert "benchmarks/lmarena_v3/data/lmarena_v3_validation.jsonl" in {
        str(dataset.get("jsonl_fpath")) for dataset in _datasets(_composed(config))
    }
    assert _owning_catalog_names(config) == {"lmarena_v3/nano35"}


def test_every_dataset_of_a_catalog_config_declares_its_taskset() -> None:
    # Rollout collection records the declared taskset on every result, so a dataset without one leaves its results
    # unnamed. Only the config's own declarations count; one it includes from another catalog config is checked there.
    problems = []
    for path in _tracked_yaml():
        if path.name == "manifest.yaml" or not (catalog_names := _owning_catalog_names(path)):
            continue
        if path.relative_to(REPO_ROOT).as_posix() in TRAINING_SETS_WITHOUT_A_TASKSET:
            continue
        own = _load(path)
        for dataset in _datasets(own) if isinstance(own, dict) else ():
            if dataset.get("taskset") is None:
                problems.append(
                    f"{path.relative_to(REPO_ROOT)}: dataset `{dataset.get('name')}` sets no `taskset`; "
                    f"name it {_listed(catalog_names)}, with `:<label>` for a split such as `:train`"
                )
    assert not problems, "Datasets that do not name their taskset:\n" + "\n".join(problems)


def test_every_manifests_config_runs_its_taskset() -> None:
    problems = []
    for config_path, catalog_name in sorted(_catalog_names_by_config().items()):
        if config_path.relative_to(REPO_ROOT).as_posix() in TRAINING_SETS_WITHOUT_A_TASKSET:
            continue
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

    assert _owning_catalog_names(preset) == {owner}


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


def test_a_suite_holds_the_datasets_it_includes_to_their_own_entries() -> None:
    # `litmus-bench` runs the direct and Tier 7 sets by including their entries' configs; their tasksets name those
    # entries, so they are not the suite's own.
    suite = REPO_ROOT / "benchmarks/litmus-bench/config.yaml"
    assert _member_tasksets(suite) == {"litmus-bench/direct", "litmus-bench/tier7"}
    assert {name for kind, name in _declared_names(suite) if kind == "taskset"} == set()
    assert _owning_catalog_names(suite) == frozenset({"litmus-bench"})


# The taskset each config runs, its catalog part only (labels such as `:example` are left out). A taskset fixes the
# tasks, the tools the task gives the model, the limits and the scoring method; the policy model, the harness and the
# judge and user simulator's models are run settings that the run's resolved config and provenance record.
TASKSET_IDENTITIES = {
    # The tasks change: the problems without the expert background.
    "benchmarks/scicode_verified/config.yaml": {"scicode_verified"},
    "benchmarks/scicode_verified/configs/no_background.yaml": {"scicode_verified/no_background"},
    # The tools change: the model reads raw PDFs with tools instead of rendered pages in one turn.
    "benchmarks/gdp_pdf/config.yaml": {"gdp_pdf"},
    "benchmarks/gdp_pdf/opencode.yaml": {"gdp_pdf/raw_pdf"},
    # The tools change: OpenCode's sandbox replaces the 14 image tools. Serving those 14 tools over MCP does not.
    "benchmarks/agentic_mme/config.yaml": {"agentic_mme"},
    "benchmarks/agentic_mme/opencode_server_tools.yaml": {"agentic_mme"},
    "benchmarks/agentic_mme/opencode.yaml": {"agentic_mme/code_execution"},
    # The tools change on the full set: none, running code, Tavily search, upstream's web tools.
    "benchmarks/hle_diamond/config.yaml": {"hle_diamond"},
    "benchmarks/hle_diamond/opencode_full.yaml": {"hle_diamond/code_execution"},
    "benchmarks/hle_diamond/opencode_search_full.yaml": {"hle_diamond/tavily_search"},
    "benchmarks/hle_diamond/opencode_hle_tools_full.yaml": {"hle_diamond/with_tools"},
    # Shared: each subset's variants differ only in the judge model, a run setting.
    "benchmarks/lmarena_v3/config_nano35_gemini38flash_judge.yaml": {"lmarena_v3/nano35"},
    "benchmarks/lmarena_v3/config_nano35_glm53_judge.yaml": {"lmarena_v3/nano35"},
    "benchmarks/lmarena_v3/config_super35_gemini38flash_judge.yaml": {"lmarena_v3/super35"},
    "benchmarks/lmarena_v3/config_super35_glm53_judge.yaml": {"lmarena_v3/super35"},
}


@pytest.mark.parametrize("config_path, tasksets", TASKSET_IDENTITIES.items())
def test_a_variant_shares_a_taskset_only_when_it_changes_a_run_setting(config_path: str, tasksets: set[str]) -> None:
    # What the config runs, its includes merged: a preset that includes another entry's config runs that entry's set.
    declared = {name.partition(":")[0] for name in _dataset_tasksets(_composed(REPO_ROOT / config_path))}
    assert declared == tasksets
