# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every config that binds this agent is one the agent accepts, once the run describes its policy model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from nemo_gym.config import GlobalConfigDictParser
from responses_api_agents.nooa_agent.app import NOOAAgentConfig
from responses_api_agents.nooa_agent.tests.test_app import POLICY_MODEL


ROOT = Path(__file__).resolve().parents[3]
AGENT_CONFIG = "responses_api_agents/nooa_agent/configs/nooa_agent.yaml"

# Each case is the config paths a run names, in order. `nooa_atom_agent.yaml` inherits from an entry it
# does not load itself, so it is named after the config that defines that entry.
CONFIGS = [
    [AGENT_CONFIG],
    [AGENT_CONFIG, "responses_api_agents/nooa_agent/configs/nooa_atom_agent.yaml"],
    ["responses_api_agents/nooa_agent/configs/nooa_sandboxed.yaml"],
    ["benchmarks/swebench/pro/nooa.yaml"],
    ["benchmarks/swebench/pro/atom.yaml"],
    ["benchmarks/terminal_bench_2_1/nooa.yaml"],
    ["benchmarks/terminal_bench_2_1/atom.yaml"],
    ["benchmarks/gdpval/nooa.yaml"],
    ["benchmarks/terminal_bench_4/nooa.yaml"],
    ["benchmarks/officeqa_pro/configs/nooa.yaml"],
    ["benchmarks/babyvision_opencode_question_only/nooa.yaml"],
    ["resources_servers/example_session_state_mgmt/configs/example_session_state_mgmt_nooa.yaml"],
]

# What a benchmark asks of Atom: one unattended agent, with the features that would add model calls off.
ATOM_BENCHMARK_KWARGS = {
    "turn_method": "handle_batch",
    "benchmark_policy": "no_reflection_no_titles_v1",
    "experimental_done_reflection": False,
    "benchmark_allow_session_titles": False,
}
ATOM_CONFIGS = {
    "responses_api_agents/nooa_agent/configs/nooa_atom_agent.yaml": {"turn_method": "handle_batch"},
    "benchmarks/swebench/pro/atom.yaml": ATOM_BENCHMARK_KWARGS,
    "benchmarks/terminal_bench_2_1/atom.yaml": ATOM_BENCHMARK_KWARGS,
    "benchmarks/terminal_bench_4/nooa.yaml": ATOM_BENCHMARK_KWARGS,
    "benchmarks/babyvision_opencode_question_only/nooa.yaml": ATOM_BENCHMARK_KWARGS,
}


def _agent_blocks(paths: list[str]) -> dict[str, dict[str, Any]]:
    """The settings of every `nooa_agent` server the merged config declares, by instance name.

    A setting the config leaves for the run to give (`???`) takes the test's policy model; one the config
    sets itself is kept.
    """
    parser = GlobalConfigDictParser()
    try:
        _, configs = parser.load_extra_config_paths([str(ROOT / path) for path in paths])
    except ImportError as error:
        pytest.skip(f"loading {paths[-1]} needs a package this environment lacks: {error}")
    config = OmegaConf.merge(*configs)
    parser._recursively_swap_keys(config)
    blocks: dict[str, dict[str, Any]] = {}
    for name, instance in config.items():
        servers = instance.get("responses_api_agents") if OmegaConf.is_dict(instance) else None
        if not servers or "nooa_agent" not in servers:
            continue
        block = servers.nooa_agent
        left_to_the_run = {key for key in block if OmegaConf.is_missing(block, key)}
        assert left_to_the_run <= set(POLICY_MODEL), f"{name} leaves more than the policy model to the run"
        settings = {key: value for key, value in POLICY_MODEL.items() if key in left_to_the_run}
        blocks[str(name)] = OmegaConf.to_container(OmegaConf.merge(block, settings), resolve=True)
    return blocks


@pytest.mark.parametrize("paths", CONFIGS, ids=[paths[-1] for paths in CONFIGS])
def test_a_config_that_binds_this_agent_loads_once_the_policy_model_is_given(paths):
    blocks = _agent_blocks(paths)
    assert blocks, "the config declares no nooa_agent server"
    for name, block in blocks.items():
        config = NOOAAgentConfig(**{"name": name, "host": "localhost", "port": 8001, **block})
        assert config.entrypoint == "app.py" and config.model_server.name == "policy_model"
        assert config.context_window == POLICY_MODEL["context_window"]
        expected = ATOM_CONFIGS.get(paths[-1])
        if expected is None:
            assert (config.agent, config.agent_kwargs) == ("nooa_bench.gym:BenchAgentHarness", {})
        else:
            assert (config.agent, config.agent_kwargs) == ("nooa_atom.gym:AtomHarness", expected)


def test_the_atom_config_does_not_load_without_the_config_it_inherits_from():
    """It names no `config_paths` of its own: a run lists `nooa_agent.yaml` before it."""
    parser = GlobalConfigDictParser()
    _, configs = parser.load_extra_config_paths(
        [str(ROOT / "responses_api_agents/nooa_agent/configs/nooa_atom_agent.yaml")]
    )
    with pytest.raises(Exception, match="nooa_agent"):
        parser._recursively_swap_keys(OmegaConf.merge(*configs))


def test_a_config_keeps_the_policy_settings_and_limits_it_sets_itself():
    (vision,) = _agent_blocks(["benchmarks/babyvision_opencode_question_only/nooa.yaml"]).values()
    assert (vision["media_inputs"], vision["timeout"]) == (["image"], 1800)
    (terminal,) = _agent_blocks(["benchmarks/terminal_bench_4/nooa.yaml"]).values()
    assert terminal["timeout"] == 28800
    (example,) = _agent_blocks(
        ["resources_servers/example_session_state_mgmt/configs/example_session_state_mgmt_nooa.yaml"]
    ).values()
    assert (example["execution_mode"], example["embedded_local_shell"]) == ("embedded", True)
