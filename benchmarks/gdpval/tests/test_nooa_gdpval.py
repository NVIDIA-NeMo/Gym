# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

from benchmarks.gdpval import prepare as preparation
from environment_servers.single_agent_turn_legacy.app import (
    SingleAgentTurnLegacyEnvironmentServer,
    SingleAgentTurnLegacyEnvironmentServerConfig,
)
from nemo_gym.benchmarks import BenchmarkConfig, _benchmark_config_name, _benchmark_config_paths
from nemo_gym.client import ServerClient
from nemo_gym.config import GlobalConfigDictParser


ROOT = Path(__file__).resolve().parents[3]


def test_nooa_recipe_preserves_gdpval_tools_grading_and_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("nooa")
    pytest.importorskip("datasets")
    from nemo_gym.config import environment_server_for_agent, environment_servers_by_agent
    from nemo_gym.rollout_collection import RolloutCollectionHelper
    from nemo_gym.train_data_utils import TrainDataProcessor
    from resources_servers.gdpval.app import GDPValResourcesServerConfig
    from responses_api_agents.nooa_agent.config import NOOAAgentConfig
    from responses_api_agents.nooa_agent.task_agent import _latest_user_text

    monkeypatch.setenv("TAVILY_API_KEY", "unused")
    monkeypatch.setenv("GDPVAL_SANDBOX_IMAGE", "fixture:1")
    monkeypatch.setenv("PERSIST_DELIVERABLES_DIR", str(tmp_path / "deliverables"))
    monkeypatch.setattr("nemo_gym.config.global_config._find_open_port_using_range", lambda **_: 12345)
    recipe = ROOT / "benchmarks/gdpval/nooa.yaml"
    assert recipe in _benchmark_config_paths(recipe.parent)
    assert _benchmark_config_name(recipe.relative_to(ROOT / "benchmarks")) == "gdpval/nooa"
    benchmark = BenchmarkConfig.from_config_path(recipe, strict=False)
    assert benchmark is not None
    assert benchmark.agent_name == "gdpval_nooa_agent"
    assert benchmark.dataset.jsonl_fpath == Path("benchmarks/gdpval/data/gdpval_benchmark.jsonl")
    assert benchmark.dataset.prepare_script == Path("benchmarks/gdpval/prepare.py")
    assert benchmark.dataset.prompt_config == Path("benchmarks/gdpval/prompts/nooa.yaml")

    parser = GlobalConfigDictParser()
    _, configs = parser.load_extra_config_paths([str(recipe)])
    config = OmegaConf.merge(*configs)
    parser._recursively_swap_keys(config)
    _, baseline_configs = parser.load_extra_config_paths([str(recipe.parent / "config.yaml")])
    baseline = OmegaConf.merge(*baseline_configs)
    parser._recursively_swap_keys(baseline)
    resource_block = config.gdpval_resources_server.resources_servers.gdpval
    # Preserve every canonical resources/judge/provider setting except the dataset declaration.
    for name, block in baseline.items():
        if name not in {
            "config_paths",
            "gdpval_resources_server",
            "gdpval_stirrup_agent",
            "gdpval_environment_server",
        }:
            assert config[name] == block
    expected_resources = OmegaConf.to_container(baseline.gdpval_resources_server.resources_servers.gdpval)
    actual_resources = OmegaConf.to_container(resource_block)
    assert len(actual_resources.pop("datasets")) == 1
    assert actual_resources == expected_resources
    assert resource_block.allowed_agents == ["stirrup_agent", "pi_agent", "codex_agent", "nooa_agent"]
    assert (
        config.rollout_collection_driver == "resources_servers.gdpval.multistage_orchestrator:run_rollout_collection"
    )
    environment_block = config.gdpval_environment_server.environment_servers.single_agent_turn_legacy
    expected_environment = OmegaConf.to_container(
        baseline.gdpval_environment_server.environment_servers.single_agent_turn_legacy
    )
    expected_environment["agent_server"]["name"] = benchmark.agent_name
    assert OmegaConf.to_container(environment_block) == expected_environment
    environment = SingleAgentTurnLegacyEnvironmentServerConfig(
        name="gdpval_environment_server",
        host="localhost",
        port=8000,
        **OmegaConf.to_container(environment_block, resolve=True),
    )
    agent = NOOAAgentConfig(
        name=benchmark.agent_name,
        host="localhost",
        port=8001,
        **OmegaConf.to_container(config.gdpval_nooa_agent.responses_api_agents.nooa_agent, resolve=True),
    )
    resources = GDPValResourcesServerConfig(
        name="gdpval_resources_server",
        host="localhost",
        port=8002,
        **OmegaConf.to_container(resource_block, resolve=True),
    )
    assert agent.nooa.execution_mode == "sandboxed"
    assert agent.resources_server == environment.resources_server
    assert agent.model_server.name == "policy_model"
    assert agent.max_policy_calls is None
    assert resources.entrypoint == "app.py"
    assert environment.resources_tool_transports == ["direct_http"]

    task = {
        "task_id": "fixture",
        "sector": "Finance",
        "occupation": "Auditor",
        "prompt": "Audit {this}.",
        "reference_files": ["reference_files/ledger.xlsx"],
        "reference_file_urls": ["https://example.invalid/private-download-url"],
        "rubric_json": [{"criterion": "private grading criterion", "score": 1}],
        "rubric_pretty": "private grading rubric",
    }
    monkeypatch.setattr("datasets.load_dataset", lambda *args, **kwargs: [task])
    monkeypatch.setattr(preparation, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(preparation, "OUTPUT_FPATH", tmp_path / "data/gdpval.jsonl")
    source = preparation.prepare()
    original = source.read_bytes()
    resource_block.datasets[0].jsonl_fpath = str(source)
    instances = parser.filter_for_server_instance_configs(config)
    assert [instance.name for instance in instances if instance.SERVER_TYPE == "environment_servers"] == [
        environment.name
    ]
    config.update(
        {"mode": "train_preparation", "output_dirpath": str(tmp_path / "collated"), "should_download": False}
    )
    TrainDataProcessor().run(config)
    collated = tmp_path / "collated/benchmark.jsonl"
    (row,) = RolloutCollectionHelper().preprocess_examples(
        [json.loads(line) for line in collated.read_text().splitlines()], global_config_dict=config
    )
    assert row["task_source"] == resources.name
    assert row["agent_ref"]["name"] == agent.name
    assert environment_server_for_agent(agent.name, environment_servers_by_agent(config)) == environment.name
    adapter = SingleAgentTurnLegacyEnvironmentServer(
        config=environment, server_client=MagicMock(spec=ServerClient, global_config_dict=config)
    )
    request = adapter._episode_request_from_row(row)
    task_input = request.task.task_input
    prompt = _latest_user_text(task_input.responses_create_params)
    assert "Sector: Finance\nOccupation: Auditor\n\nAudit {this}." in prompt
    assert "- reference_files/ledger.xlsx" in prompt
    assert "code_exec" not in prompt
    assert "await self.finish(reason=..., paths=[...])" in prompt
    for key in ("rubric_json", "rubric_pretty", "reference_file_urls"):
        assert task_input.task_data[key] == task[key]
        assert str(task[key]) not in prompt
    policy_input = task_input.responses_create_params.model_dump_json()
    assert "private grading" not in policy_input
    assert "private-download-url" not in policy_input
    tools = task_input.responses_create_params.model_dump(exclude_unset=True)["tools"]
    assert tools == json.loads((recipe.parent / "tools.json").read_text())
    assert {tool["name"] for tool in tools} == {"finish", "abandon_task_finish", "web_search", "fetch_web_page"}
    finish = next(tool for tool in tools if tool["name"] == "finish")
    assert set(finish["parameters"]["properties"]) == {"reason", "paths"}
    assert source.read_bytes() == original


def test_nooa_prompt_adds_only_the_finish_sentence_to_the_harness_neutral_prompt() -> None:
    prompts = ROOT / "benchmarks/gdpval/prompts"
    neutral = OmegaConf.load(prompts / "harness-neutral.yaml").user
    nooa = OmegaConf.load(prompts / "nooa.yaml").user
    (added,) = [line for line in nooa.splitlines() if line not in neutral.splitlines()]
    assert "await self.finish(reason=..., paths=[...])" in added
    assert "`return_result` does not submit any files" in added
    assert nooa.replace(added + "\n", "", 1) == neutral


def _merged(recipe: Path) -> dict:
    parser = GlobalConfigDictParser()
    _, configs = parser.load_extra_config_paths([str(recipe)])
    config = OmegaConf.merge(*configs)
    parser._recursively_swap_keys(config)
    return OmegaConf.to_container(config)


def test_atom_recipe_is_the_nooa_recipe_with_atom_and_the_task_tools_over_mcp(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("nooa")
    from responses_api_agents.nooa_agent.config import NOOAInvocationConfig

    monkeypatch.setenv("TAVILY_API_KEY", "unused")
    monkeypatch.setenv("GDPVAL_SANDBOX_IMAGE", "fixture:1")
    recipe = ROOT / "benchmarks/gdpval/atom.yaml"
    assert _benchmark_config_name(recipe.relative_to(ROOT / "benchmarks")) == "gdpval/atom"
    benchmark = BenchmarkConfig.from_config_path(recipe, strict=False)
    assert benchmark is not None
    assert benchmark.agent_name == "gdpval_nooa_agent"
    # The rows without the tool list: a NOOA session with tools in its request needs a direct HTTP grant.
    assert benchmark.dataset.jsonl_fpath == Path("benchmarks/gdpval/data/gdpval_benchmark_harness_neutral.jsonl")
    assert benchmark.dataset.prepare_script == Path("benchmarks/gdpval/prepare_harness_neutral.py")
    assert benchmark.dataset.prompt_config == Path("benchmarks/gdpval/prompts/atom.yaml")

    atom = _merged(recipe)
    nooa = _merged(recipe.parent / "nooa.yaml")
    resources = atom["gdpval_resources_server"]["resources_servers"]["gdpval"]
    environment = atom["gdpval_environment_server"]["environment_servers"]["single_agent_turn_legacy"]
    agent = atom["gdpval_nooa_agent"]["responses_api_agents"]["nooa_agent"]
    assert resources.pop("expose_tools_over_mcp") is True
    assert environment.pop("resources_tool_transports") == ["mcp"]
    invocation = NOOAInvocationConfig.model_validate(agent.pop("nooa"))
    assert invocation.agent_class == "nooa_atom.gym:AtomHarness"
    assert invocation.invocation_adapter == "responses_api_agents.nooa_agent.atom_adapter:invoke_atom"
    assert invocation.execution_mode == "sandboxed"
    assert invocation.mcp_grants is True

    # Everything else is nooa.yaml's: the resources server, its judges and sandbox, and the agent's other settings.
    nooa_resources = nooa["gdpval_resources_server"]["resources_servers"]["gdpval"]
    nooa_environment = nooa["gdpval_environment_server"]["environment_servers"]["single_agent_turn_legacy"]
    nooa_agent = nooa["gdpval_nooa_agent"]["responses_api_agents"]["nooa_agent"]
    assert len(resources.pop("datasets")) == len(nooa_resources.pop("datasets")) == 1
    assert resources == nooa_resources
    assert nooa_environment.pop("resources_tool_transports") == ["direct_http"]
    assert environment == nooa_environment
    nooa_agent.pop("nooa")
    assert agent == nooa_agent


def test_atom_prompt_adds_only_the_mcp_finish_sentence_to_the_harness_neutral_prompt() -> None:
    prompts = ROOT / "benchmarks/gdpval/prompts"
    neutral = OmegaConf.load(prompts / "harness-neutral.yaml").user
    atom = OmegaConf.load(prompts / "atom.yaml").user
    (added,) = [line for line in atom.splitlines() if line not in neutral.splitlines()]
    assert "await self.gdpval_resources_server.finish(reason=..., paths=[...])" in added
    assert "`return_result` does not submit any files" in added
    assert atom.replace(added + "\n", "", 1) == neutral
