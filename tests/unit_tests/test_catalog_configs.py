# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Repository check: every config in the catalog trees that declares tasks belongs to a catalog entry.

A config under `benchmarks/` or `environments/` declares tasks when it declares a dataset or a taskset route
(`environment_server_routes`) of its own, or sets `harbor_target`. Each such config is the config of a manifest (the
manifest's `config_path`, by default the `config.yaml` beside it), or a run preset of an entry that has a manifest:
every dataset and route it declares names that entry's taskset, `<catalog name>` or `<catalog name>:<label>`, and a
`harbor_target` it sets is a manifest's. Without the check, a benchmark or environment merges without a manifest and
`gym list` shows it with no selection details.

Which entry a config's tasksets must name is `tests/unit_tests/test_taskset_names.py`'s check; this one asks only
that they name an entry that has a manifest. A task-folder dataset committed under `environments/harbor/` needs no
manifest, so it is not checked here.
"""

from functools import cache
from pathlib import Path

import pytest
import yaml

from nemo_gym.data.tasks.harbor.prepare import HARBOR_TARGET_KEY
from nemo_gym.environment.registry import (
    BENCHMARKS_SUBDIR,
    ENVIRONMENTS_SUBDIR,
    EnvironmentCatalogEntry,
    _manifest_entry,
    _manifest_paths,
)
from tests.unit_tests.test_taskset_names import (
    REPO_ROOT,
    _datasets,
    _load,
    _route_keys,
    _tracked_yaml,
    taskset_problem,
)


_GUIDE = (
    "fern/versions/latest/pages/contribute/environments/adding-a-benchmark.mdx, "
    '"Prepare data and complete the manifest"'
)
_NO_FINITE_REWARD = (
    "Aviary adds up the reward of every tool call and step, so the episode reward has no finite bound for a manifest's "
    "`reward.range` (#6317, Left out)"
)
_AVIARY_BBH = (
    "its two configs (bundled and remote tasks) run on the Aviary resources server, which adds up every step's reward "
    "as for `aviary_gsm8k`; with no `config.yaml`, `gym list` never listed it for the backfill"
)
_ADDED_WITHOUT_MANIFEST = "merged without a manifest after the manifest backfill; a manifest is for its owners"
_SUITE = (
    "a model's evaluation suite: it copies several benchmarks' datasets into one run and names none of their tasksets"
)
_PREFIX_PASS_K = "prefix-conditioned pass@K, a scoring method over SWE tasks, not a benchmark (#6403, Left out)"
_IN_6317 = "#6317 adds its manifest"
_IN_6403 = "#6403 adds its manifest"
_PRESET_IN_6403 = "a run preset of an entry whose manifest #6403 adds; it names that taskset once the manifest exists"
_LEFT_OUT_IN_6403 = (
    "#6403 leaves it out (another prompt, scorer or model) and adds its folder's manifest; it names that taskset once "
    "the manifest exists, as the other configs #6403 leaves out do"
)
# Configs that declare tasks but belong to no catalog entry, and why. This list only shrinks: a listed config that
# now belongs to an entry, or no longer exists, fails the check until its line is removed. The lines that cite #6317 or
# #6403 go when those merge and these configs name their tasksets.
UNCATALOGUED_CONFIGS: dict[str, str] = {
    "benchmarks/nemotron_3.5_super/batch_configs/core.yaml": _SUITE,
    "benchmarks/nemotron_3.5_super/eval_container_config_with_staged.yaml": _SUITE,
    "benchmarks/prefix_pass_k/deepswe.yaml": _PREFIX_PASS_K,
    "benchmarks/prefix_pass_k/pro.yaml": _PREFIX_PASS_K,
    "benchmarks/prefix_pass_k/verified.yaml": _PREFIX_PASS_K,
    "benchmarks/wildclawbench/config.yaml": f"{_ADDED_WITHOUT_MANIFEST} (#6015)",
    "environments/aviary_bbh/config_bundled.yaml": _AVIARY_BBH,
    "environments/aviary_bbh/config_remote.yaml": _AVIARY_BBH,
    "environments/aviary_bixbench/config.yaml": _NO_FINITE_REWARD,
    "environments/aviary_gsm8k/config.yaml": _NO_FINITE_REWARD,
    "environments/aviary_hotpotqa/config.yaml": _NO_FINITE_REWARD,
    "environments/gym_v/config.yaml": f"{_ADDED_WITHOUT_MANIFEST} (#5983)",
    "environments/nemo_user_sim/config.yaml": (
        "routes its tasksets to an environment server that fronts several agents, and a manifest describes one agent"
    ),
    "environments/ui_generation_agentic/base.yaml": (
        f"the harness-neutral base its four harness configs include; routes a train taskset the user supplies. "
        f"{_ADDED_WITHOUT_MANIFEST} (#6012)"
    ),
    "environments/visgym/config.yaml": f"{_ADDED_WITHOUT_MANIFEST} (#5984)",
    # Manifests #6403 adds, and the configs beside them.
    "benchmarks/agent_arena/config.yaml": _IN_6403,
    "benchmarks/big_finance/config.yaml": _IN_6403,
    "benchmarks/chemreason_bench/config.yaml": _IN_6403,
    "benchmarks/genrm_mmrb1/genrm.yaml": _IN_6403,
    "benchmarks/genrm_mmrb1/llm_as_a_judge.yaml": _LEFT_OUT_IN_6403,
    "benchmarks/genrm_mmrb2/genrm.yaml": _IN_6403,
    "benchmarks/genrm_mmrb2/llm_as_a_judge.yaml": _LEFT_OUT_IN_6403,
    "benchmarks/job_bench/claude_code.yaml": _IN_6403,
    "benchmarks/job_bench/codex.yaml": _PRESET_IN_6403,
    "benchmarks/job_bench/hermes.yaml": _PRESET_IN_6403,
    "benchmarks/job_bench/pi.yaml": _PRESET_IN_6403,
    "benchmarks/labbench2_pdf/config.yaml": _IN_6403,
    "benchmarks/long_transduction/config.yaml": _IN_6403,
    "benchmarks/nullable_tool_args/config.yaml": _IN_6403,
    "benchmarks/scicode_verified/config.yaml": _IN_6403,
    "benchmarks/scicode_verified/configs/no_background.yaml": _LEFT_OUT_IN_6403,
    "benchmarks/swe_atlas_qa/config.yaml": _IN_6403,
    "benchmarks/vision_arena_v1/config.yaml": _IN_6403,
    "benchmarks/webarena/config.yaml": _IN_6403,
    "benchmarks/webvoyager/config.yaml": _IN_6403,
    "benchmarks/webvoyager/configs/nano_omni.yaml": _LEFT_OUT_IN_6403,
    "benchmarks/webvoyager/configs/qwen35_122b_a10b.yaml": _LEFT_OUT_IN_6403,
    "benchmarks/workspace_bench/claude_code.yaml": _IN_6403,
    "benchmarks/workspace_bench/codex.yaml": _PRESET_IN_6403,
    "benchmarks/workspace_bench/hermes.yaml": _PRESET_IN_6403,
    "benchmarks/workspace_bench/pi.yaml": _PRESET_IN_6403,
    # Manifests #6317 adds.
    "environments/abstention/config.yaml": _IN_6317,
    "environments/arc_agi/config.yaml": _IN_6317,
    "environments/blackjack/config.yaml": _IN_6317,
    "environments/calendar/config.yaml": _IN_6317,
    "environments/calendar_v2/config.yaml": _IN_6317,
    "environments/circle_click/config.yaml": _IN_6317,
    "environments/circle_count/config.yaml": _IN_6317,
    "environments/claude_code_math/config.yaml": _IN_6317,
    "environments/claude_code_reasoning_gym/config.yaml": _IN_6317,
    "environments/cline_math/config.yaml": _IN_6317,
    "environments/code_gen/config.yaml": _IN_6317,
    "environments/codex_math/config.yaml": _IN_6317,
    "environments/codex_reasoning_gym/config.yaml": _IN_6317,
    "environments/hermes_math/config.yaml": _IN_6317,
    "environments/hermes_reasoning_gym/config.yaml": _IN_6317,
    "environments/instruction_following/config.yaml": _IN_6317,
    "environments/kilocode_math/config.yaml": _IN_6317,
    "environments/langgraph_orchestrator_math/config.yaml": _IN_6317,
    "environments/langgraph_orchestrator_reasoning_gym/config.yaml": _IN_6317,
    "environments/langgraph_parallel_thinking_math/config.yaml": _IN_6317,
    "environments/langgraph_parallel_thinking_reasoning_gym/config.yaml": _IN_6317,
    "environments/langgraph_reflection_math/config.yaml": _IN_6317,
    "environments/langgraph_reflection_reasoning_gym/config.yaml": _IN_6317,
    "environments/langgraph_rewoo_math/config.yaml": _IN_6317,
    "environments/langgraph_rewoo_reasoning_gym/config.yaml": _IN_6317,
    "environments/nemo_fabric_deepagents_math/config.yaml": _IN_6317,
    "environments/nemo_fabric_deepagents_reasoning_gym/config.yaml": _IN_6317,
    "environments/openclaw_math/config.yaml": _IN_6317,
    "environments/openclaw_reasoning_gym/config.yaml": _IN_6317,
    "environments/opencode_math/config.yaml": _IN_6317,
    "environments/opencode_reasoning_gym/config.yaml": _IN_6317,
    "environments/pi_math/config.yaml": _IN_6317,
    "environments/pi_reasoning_gym/config.yaml": _IN_6317,
    "environments/prime_agent_math/config.yaml": _IN_6317,
    "environments/prime_agent_reasoning_gym/config.yaml": _IN_6317,
    "environments/reasoning_gym/config.yaml": _IN_6317,
    "environments/simple_strands_math/config.yaml": _IN_6317,
    "environments/simple_strands_reasoning_gym/config.yaml": _IN_6317,
    "environments/workplace_assistant/config.yaml": _IN_6317,
}


@cache
def _manifest_entries() -> tuple[EnvironmentCatalogEntry, ...]:
    """The entry of every manifest in this checkout's catalog trees; a manifest that does not load fails the check."""
    entries = []
    for subdir, kind in ((BENCHMARKS_SUBDIR, "benchmark"), (ENVIRONMENTS_SUBDIR, "environment")):
        tree = REPO_ROOT / subdir
        entries.extend(_manifest_entry(tree, manifest_path, kind) for manifest_path in _manifest_paths(tree))
    return tuple(entries)


@cache
def _manifest_configs() -> frozenset[Path]:
    return frozenset(entry.config_path.resolve() for entry in _manifest_entries())


@cache
def _manifest_harbor_targets() -> frozenset[str]:
    return frozenset(entry.harbor_target for entry in _manifest_entries() if entry.harbor_target is not None)


def _taskset_problem(taskset: str) -> str | None:
    """Why ``taskset`` does not name an entry that has a manifest, or None when it does."""
    catalog_name = taskset.partition(":")[0]
    if catalog_name not in {entry.name for entry in _manifest_entries()}:
        return f"names `{catalog_name}`, which has no manifest"
    return taskset_problem(taskset, catalog_name)


def uncatalogued_problems(path: Path) -> list[str]:
    """Why the config at ``path`` declares tasks but is neither a manifest's config nor a run preset of an entry that
    has a manifest; empty when it is one of those or declares no tasks."""
    if path.resolve() in _manifest_configs():
        return []
    config = _load(path)
    if not isinstance(config, dict):
        return []
    problems = []
    for dataset in _datasets(config):
        taskset = dataset.get("taskset")
        if taskset is None:
            problems.append(f"dataset `{dataset.get('name')}` sets no `taskset`")
        elif (problem := _taskset_problem(str(taskset))) is not None:
            problems.append(f"dataset `{dataset.get('name')}`'s taskset `{taskset}` {problem}")
    for key in sorted(_route_keys(config)):
        if (problem := _taskset_problem(key)) is not None:
            problems.append(f"route `{key}` {problem}")
    target = config.get(HARBOR_TARGET_KEY)
    if target is not None and target not in _manifest_harbor_targets():
        problems.append(f"`{HARBOR_TARGET_KEY}: {target}` is no manifest's `{HARBOR_TARGET_KEY}`")
    return problems


def test_every_config_that_declares_tasks_belongs_to_a_catalog_entry() -> None:
    trees = (BENCHMARKS_SUBDIR, ENVIRONMENTS_SUBDIR)
    problems = []
    for path in _tracked_yaml():
        relative = path.relative_to(REPO_ROOT)
        if relative.parts[0] not in trees or path.name == "manifest.yaml":
            continue
        found = uncatalogued_problems(path)
        listed = relative.as_posix() in UNCATALOGUED_CONFIGS
        if found and not listed:
            problems.append(
                f"{relative}: {'; '.join(found)}. For a new benchmark or environment, add a manifest.yaml whose "
                f"config this is ({_GUIDE}). For a run preset, name the entry it runs in each dataset's `taskset` and "
                f"each route key, `<catalog name>` or `<catalog name>:<label>`"
            )
        elif listed and not found:
            problems.append(f"{relative}: belongs to a catalog entry now; remove it from UNCATALOGUED_CONFIGS")
    for relative in sorted(UNCATALOGUED_CONFIGS):
        if not (REPO_ROOT / relative).is_file():
            problems.append(f"{relative}: no longer exists; remove it from UNCATALOGUED_CONFIGS")
    assert not problems, "Configs that declare tasks outside every catalog entry:\n" + "\n".join(problems)


def _agent_block(datasets: list[dict]) -> dict:
    return {"my_agent": {"responses_api_agents": {"simple_agent": {"datasets": datasets}}}}


@pytest.mark.parametrize(
    ("config", "problems"),
    [
        pytest.param(
            _agent_block([{"name": "d", "type": "benchmark", "taskset": "swebench/verified"}]), [], id="entry"
        ),
        pytest.param(
            _agent_block([{"name": "d", "type": "train", "taskset": "swebench/verified:train"}]), [], id="label"
        ),
        pytest.param({"harbor_target": "terminal_bench_4"}, [], id="manifest-harbor-target"),
        pytest.param({"policy_model": {"responses_api_models": {"vllm_model": {}}}}, [], id="no-tasks"),
        pytest.param(
            _agent_block([{"name": "d", "type": "example"}]), ["dataset `d` sets no `taskset`"], id="example-unnamed"
        ),
        pytest.param(
            _agent_block([{"name": "d", "type": "benchmark", "taskset": "no_such_entry"}]),
            ["dataset `d`'s taskset `no_such_entry` names `no_such_entry`, which has no manifest"],
            id="no-manifest",
        ),
        pytest.param(
            _agent_block([{"name": "d", "type": "benchmark", "taskset": "swebench/verified:a/b"}]),
            [
                "dataset `d`'s taskset `swebench/verified:a/b` "
                "its label must be one name of letters, digits, `_`, `.` or `-`"
            ],
            id="bad-label",
        ),
        pytest.param(
            {"environment_server_routes": {"no_such_entry:train": "some_environment_server"}},
            ["route `no_such_entry:train` names `no_such_entry`, which has no manifest"],
            id="route",
        ),
        pytest.param(
            {"harbor_target": "no_such_target"},
            ["`harbor_target: no_such_target` is no manifest's `harbor_target`"],
            id="harbor-target",
        ),
    ],
)
def test_a_config_belongs_to_an_entry_when_every_taskset_it_declares_has_a_manifest(
    tmp_path: Path, config: dict, problems: list[str]
) -> None:
    path = tmp_path / "preset.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert uncatalogued_problems(path) == problems


def test_a_manifests_config_belongs_to_its_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(_agent_block([{"name": "d", "type": "benchmark"}])), encoding="utf-8")
    assert uncatalogued_problems(path) == ["dataset `d` sets no `taskset`"]
    # Which taskset a manifest's own config names is the taskset-name check's concern, not this one's.
    monkeypatch.setattr(f"{__name__}._manifest_configs", lambda: frozenset({path.resolve()}))
    assert uncatalogued_problems(path) == []
