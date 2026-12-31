# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The configs that run GDPVal with a session harness in place of Stirrup (``benchmarks/gdpval/<harness>.yaml``)."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.environment import BenchmarkConfig
from responses_api_agents.codex_agent.app import CodexAgentConfig
from responses_api_agents.hermes_agent.app import HermesAgentConfig
from responses_api_agents.openclaw_agent.app import OpenClawAgentConfig
from responses_api_agents.opencode_agent.app import OpenCodeAgentConfig
from responses_api_agents.pi_agent.app import PiAgentConfig


_BENCHMARK_DIR = Path(__file__).resolve().parents[3] / "benchmarks" / "gdpval"
# Each harness config here (<harness>.yaml), with its agent's config class.
_HARNESS_CONFIGS = {
    "pi": PiAgentConfig,
    "codex": CodexAgentConfig,
    "opencode": OpenCodeAgentConfig,
    "openclaw": OpenClawAgentConfig,
    "hermes": HermesAgentConfig,
}
# GDPVal's time limit per task, in seconds.
_TIME_LIMIT_SECONDS = 12600
# The setting that stops each preset's run (<preset>.yaml): agent instance, agent type and field.
_TIME_LIMIT_FIELDS = {
    "config": ("gdpval_stirrup_agent", "stirrup_agent", "sandbox_runner_timeout_seconds"),
    # atom.yaml loads nooa.yaml and swaps only the agent class, so it keeps NOOA's limit.
    "atom": ("gdpval_nooa_agent", "nooa_agent", "timeout"),
    "codex": ("gdpval_codex_agent", "codex_agent", "timeout"),
    "hermes": ("gdpval_hermes_agent", "hermes_agent", "sandbox_runner_timeout_seconds"),
    "nooa": ("gdpval_nooa_agent", "nooa_agent", "timeout"),
    "openclaw": ("gdpval_openclaw_agent", "openclaw_agent", "timeout"),
    "opencode": ("gdpval_opencode_agent", "opencode_agent", "timeout"),
    "openhands": ("gdpval_openhands_agent", "openhands_agent", "timeout"),
    "pi": ("gdpval_pi_agent", "pi_agent", "timeout"),
}
# The policy model a NOOA run declares (nooa.yaml leaves it unset), so that nooa.yaml and atom.yaml resolve.
_NOOA_POLICY = {
    "gdpval_nooa_agent": {
        "responses_api_agents": {
            "nooa_agent": {
                "context_window": 262144,
                "max_output_tokens": 32768,
                "temperature": 1.0,
                "top_p": 0.95,
                "reasoning_effort": "high",
                "media_inputs": [],
            }
        }
    }
}


@pytest.fixture(autouse=True)
def _opensandbox_env(monkeypatch):
    # benchmarks/gdpval/config.yaml includes the OpenSandbox provider config, whose api_key has no default.
    monkeypatch.setenv("OPENSANDBOX_API_KEY", "test-key")


def _resolve(path: Path, overrides: dict | None = None) -> dict:
    initial = OmegaConf.merge(
        OmegaConf.load(path), GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT, overrides or {}
    )
    config = GlobalConfigDictParser().parse_no_environment(initial_global_config_dict=initial)
    return OmegaConf.to_container(config, resolve=True)


@pytest.mark.parametrize("harness", _HARNESS_CONFIGS)
def test_harness_replaces_stirrup_and_reaches_the_task_tools_over_mcp(harness):
    path = _BENCHMARK_DIR / f"{harness}.yaml"
    benchmark = BenchmarkConfig.from_config_path(path)
    config = _resolve(path)
    (agent_type,) = config[benchmark.agent_name]["responses_api_agents"]
    agent = config[benchmark.agent_name]["responses_api_agents"][agent_type]
    environment = config["gdpval_environment_server"]["environment_servers"]["single_agent_turn_legacy"]

    assert benchmark.dataset.jsonl_fpath == Path("benchmarks/gdpval/data/gdpval_benchmark_harness_neutral.jsonl")
    assert benchmark.dataset.prompt_config == Path("benchmarks/gdpval/prompts/harness-neutral.yaml")
    assert benchmark.dataset.prepare_script == Path("benchmarks/gdpval/prepare_harness_neutral.py")
    agents = [name for name, value in config.items() if isinstance(value, dict) and "responses_api_agents" in value]
    assert agents == [benchmark.agent_name]
    # gym env start and gym env prefetch read the first key of every top-level mapping.
    assert all(value for value in config.values() if isinstance(value, dict))
    _, _, timeout_field = _TIME_LIMIT_FIELDS[harness]
    assert agent[timeout_field] < environment["default_episode_timeout_seconds"]
    # Every session is rejected when one model call may use more tokens than the window holds.
    if "max_output_tokens" in agent and "context_window" in agent:
        assert agent["max_output_tokens"] <= agent["context_window"]
    # An episode beyond the agent's concurrency waits with its sandbox started and its deadline running.
    assert agent["concurrency"] >= environment["max_concurrent_episodes"]
    # The agent ignores keys its config class does not define, so a misspelled setting would be dropped silently.
    # Gym reads datasets and description itself.
    assert agent.keys() - {"datasets", "description"} - _HARNESS_CONFIGS[harness].model_fields.keys() == set()
    # Building the config also runs its validators, such as the limits on timeouts and compaction.
    _HARNESS_CONFIGS[harness].model_validate({**agent, "name": benchmark.agent_name})
    # Only the agent, the agents the resources server allows and the tool transport differ from config.yaml, so the
    # judges, scoring, sandbox and multi-stage driver are the ones Stirrup runs with.
    overrides = OmegaConf.to_container(OmegaConf.load(path))
    assert overrides.keys() == {
        "config_paths",
        "gdpval_stirrup_agent",
        "gdpval_resources_server",
        benchmark.agent_name,
        "gdpval_environment_server",
    }
    assert overrides["config_paths"] == ["benchmarks/gdpval/config.yaml"]
    assert overrides["gdpval_resources_server"] == {
        "resources_servers": {"gdpval": {"allowed_agents": [agent_type], "expose_tools_over_mcp": True}}
    }
    assert overrides["gdpval_environment_server"] == {
        "environment_servers": {
            "single_agent_turn_legacy": {
                "agent_server": {"type": "responses_api_agents", "name": benchmark.agent_name},
                "resources_tool_transports": ["mcp"],
            }
        }
    }


def test_every_preset_gives_a_task_the_same_time_limit():
    # Every preset runs the `gdpval` taskset, and only the harness may differ between them, so each stops a task at
    # the same limit and their scores stay comparable.
    presets = {path.stem for path in _BENCHMARK_DIR.glob("*.yaml")} - {"manifest"}
    assert presets == _TIME_LIMIT_FIELDS.keys()
    for preset, (instance, agent_type, field) in _TIME_LIMIT_FIELDS.items():
        config = _resolve(_BENCHMARK_DIR / f"{preset}.yaml", _NOOA_POLICY if preset in ("nooa", "atom") else None)
        assert config[instance]["responses_api_agents"][agent_type][field] == _TIME_LIMIT_SECONDS, preset
        # The episode bound also covers the install before the run and the judging after it.
        environment = config["gdpval_environment_server"]["environment_servers"]["single_agent_turn_legacy"]
        assert environment["default_episode_timeout_seconds"] == 18000, preset
