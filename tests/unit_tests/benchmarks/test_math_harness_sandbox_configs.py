# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Published math harness recipes keep the harness and its symbolic grader in different sandboxes."""

import re
import shlex
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from omegaconf import DictConfig, OmegaConf

import nemo_gym.cli.main as cli_main
from environment_servers.single_agent_turn.app import (
    SingleAgentTurnEnvironmentServer,
    SingleAgentTurnEnvironmentServerConfig,
)
from environment_servers.single_agent_turn_legacy.app import (
    SingleAgentTurnLegacyEnvironmentServer,
    SingleAgentTurnLegacyEnvironmentServerConfig,
)
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import BaseServerConfig
from nemo_gym.config.global_config import GlobalConfigDictParser, GlobalConfigDictParserConfig


def resolve(path: str, monkeypatch: pytest.MonkeyPatch) -> DictConfig:
    monkeypatch.setenv("OPENSANDBOX_API_KEY", "test-only")
    return GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.merge(
                GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
                {
                    "config_paths": [path],
                    "policy_model_name": "math-model",
                    "error_on_agent_without_environment_server": True,
                },
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )


@pytest.mark.parametrize(
    "harness", ["claude_code", "cline", "codex", "hermes", "kilocode", "openclaw", "opencode", "pi", "prime_agent"]
)
def test_math_environment_lends_native_harness_its_model_only_workspace(
    harness: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MATH_HARNESS_SANDBOX_IMAGE", f"image/{harness}")
    environment = f"{harness}_math"
    config = resolve(f"environments/{environment}/config.yaml", monkeypatch)
    env = config[f"{environment}_environment_server"].environment_servers
    assert list(env) == ["single_agent_turn_legacy"]
    placement = env.single_agent_turn_legacy
    assert placement.resources_server.name == "math_with_judge"
    assert placement.sandbox_provider == "sandbox"
    assert placement.sandbox_config.image == f"image/{harness}"
    assert placement.sandbox_config.workdir == "/workspace"
    assert placement.sandbox_config.network == "model_only"
    assert placement.sandbox_config.model_server == "policy_model"
    assert config.sandbox.opensandbox.networking.enforces_network_policy is True
    assert config.absolute_ip_server_types == ["responses_api_models"]
    assert config.head_server.host == "127.0.0.1"

    agents = config[placement.agent_server.name].responses_api_agents
    agent_type = harness if harness == "prime_agent" else f"{harness}_agent"
    assert list(agents) == [agent_type]
    agent = agents[agent_type]
    assert agent.entrypoint == "app.py"
    assert agent.resources_server.name == placement.resources_server.name
    assert agent.model_server.name == placement.sandbox_config.model_server
    assert any(dataset.jsonl_fpath == f"environments/{environment}/data/example.jsonl" for dataset in agent.datasets)
    assert config.math_with_judge.resources_servers.math_with_judge.should_use_judge is False


@pytest.mark.parametrize("harness", ["pi", "opencode"])
def test_apex_keeps_the_agent_owned_science_image_and_allocates_an_offline_grader(
    harness: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(f"{harness.upper()}_SANDBOX_IMAGE", f"science/{harness}")
    config = resolve(f"benchmarks/apex_shortlist/{harness}.yaml", monkeypatch)
    placement = config.apex_shortlist_math_with_judge_environment_server.environment_servers.single_agent_turn_legacy
    assert placement.require_agent_owned_sandbox is True
    assert placement.verifier_sandbox.provider == "sandbox"
    assert placement.verifier_sandbox.resources.memory_mib > 4096
    assert "sandbox_config" not in placement
    agent = config[placement.agent_server.name].responses_api_agents[f"{harness}_agent"]
    assert agent.sandbox_provider == "sandbox"
    assert agent.network_access == "model_only"
    assert agent.sandbox_config.image == f"science/{harness}"
    assert agent.sandbox_config.workdir == "/workspace"
    assert agent.resources_server.name == placement.resources_server.name
    assert agent.datasets[0].num_repeats == 16


# Servers that grade in a sandbox the Environment Server lends them, so a documented command that starts one must also
# load a sandbox provider.
_SANDBOX_GRADED = (
    "math_with_judge",
    "math_with_autograder",
    "physics_judge",
    "polymath",
    "ugphysics_judge",
    "math_tool_rewards",
    "code_gen",
)
_SERVERS = {
    "single_agent_turn": (SingleAgentTurnEnvironmentServer, SingleAgentTurnEnvironmentServerConfig),
    "single_agent_turn_legacy": (SingleAgentTurnLegacyEnvironmentServer, SingleAgentTurnLegacyEnvironmentServerConfig),
}


def _starts_a_sandbox_graded_server(command: str) -> bool:
    if not command.startswith("gym env start") and not (
        command.startswith("gym eval run") and "--no-serve" not in command
    ):
        return False
    tokens = shlex.split(command)
    for flag, value in zip(tokens, tokens[1:]):
        if flag == "--resources-server" and value.split("/")[0] in _SANDBOX_GRADED:
            return True
        config = {
            "--benchmark": Path("benchmarks", value, "config.yaml"),
            "--environment": Path("environments", value, "config.yaml"),
            "--config": Path(value),
        }.get(flag)
        if config is not None and config.is_file() and any(name in config.read_text() for name in _SANDBOX_GRADED):
            return True
    return False


def _documented_start_commands() -> list:
    readmes = sorted(
        path
        for root in ("benchmarks", "environments", "resources_servers")
        for path in Path(root).rglob("README.md")
        if ".venv" not in path.parts
    )
    commands = []
    for readme in readmes:
        for block in re.findall(r"```[a-zA-Z]*\n(.*?)```", readme.read_text(), flags=re.DOTALL):
            for line in block.replace("\\\n", " ").splitlines():
                command = line.split(" #")[0].strip()
                if _starts_a_sandbox_graded_server(command):
                    commands.append(pytest.param(command, id=f"{readme.parent}-{len(commands)}"))
    return commands


@pytest.mark.skipif(shutil.which("docker") is None, reason="provider startup requires the Docker CLI")
@pytest.mark.parametrize("command", _documented_start_commands())
def test_a_documented_start_command_loads_the_provider_its_sandboxes_need(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for variable in ("OPENSANDBOX_API_KEY", "MATH_HARNESS_SANDBOX_IMAGE", "CODE_GEN_SANDBOX_IMAGE"):
        monkeypatch.setenv(variable, "test-only")
    monkeypatch.setattr(sys, "argv", shlex.split(command))
    with patch.object(cli_main, "dispatch") as dispatch:
        cli_main.main()
    _, overrides = dispatch.call_args.args

    config = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.merge(
                {"policy_base_url": "http://policy.invalid/v1", "policy_api_key": "test", "policy_model_name": "test"},
                OmegaConf.from_dotlist([option.lstrip("+") for option in overrides]),
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    for name, block in config.items():
        if not isinstance(block, DictConfig) or "environment_servers" not in block:
            continue
        for kind, settings in block.environment_servers.items():
            if kind not in _SERVERS:
                continue
            server_class, config_class = _SERVERS[kind]
            # Startup validates the settings, such as a sandbox ttl_s that outlasts the episode.
            server_config = config_class(name=name, **settings)
            if settings.get("verifier_sandbox"):
                server = server_class(
                    config=server_config,
                    server_client=ServerClient(
                        head_server_config=BaseServerConfig(host="localhost", port=1), global_config_dict=config
                    ),
                )
                # The startup check: it refuses a grader's placement whose provider the config does not define.
                server.check_sandbox_provider()
            elif settings.get("sandbox_config"):
                # An agent's placement also needs a reachable model host, which only a running server has.
                assert settings.sandbox_provider in config, (
                    f"{name} names undefined provider {settings.sandbox_provider}"
                )
    # A legacy_agent relay lends no verifier sandbox, so a grader whose agent it relays refuses to start.
    relayed = {
        OmegaConf.select(block, "environment_servers.legacy_agent.agent_server.name")
        for block in config.values()
        if isinstance(block, DictConfig)
    }
    for name, block in config.items():
        if not isinstance(block, DictConfig) or name not in relayed:
            continue
        for settings in block.get("responses_api_agents", {}).values():
            graded = config[settings.resources_server.name].get("resources_servers", {})
            assert not any(kind in _SANDBOX_GRADED for kind in graded), f"a legacy_agent relay serves {name}"
