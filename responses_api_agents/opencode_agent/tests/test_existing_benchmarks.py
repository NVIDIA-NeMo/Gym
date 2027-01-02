# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf

from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig, get_first_server_config_dict
from nemo_gym.environment import discover_agents
from responses_api_agents.opencode_agent.app import OpenCodeAgentConfig, _session_opencode_config_error
from responses_api_agents.opencode_agent.runtime import OPENCODE_VERSION
from responses_api_agents.opencode_sandboxed_agent.app import OpenCodeSandboxedAgentConfig


def _resolve_config(
    path: str, monkeypatch: pytest.MonkeyPatch, *, cli_args: tuple[str, ...] = (), overrides: dict | None = None
) -> DictConfig:
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    monkeypatch.setattr("sys.argv", ["gym", *cli_args])
    return GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            skip_load_from_cli=not cli_args,
            skip_load_from_dotenv=True,
            offline=True,
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": ["responses_api_models/vllm_model/configs/vllm_model.yaml", path],
                    "policy_base_url": "http://unused.invalid/v1",
                    "policy_api_key": "unused",
                    "policy_model_name": "test-model",
                    **(overrides or {}),
                }
            ),
        )
    )


@pytest.mark.parametrize("override", [False, True])
def test_permission_profile_loads_with_cli_override(override: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    cli_args = (
        ("++opencode_agent.responses_api_agents.opencode_agent.opencode_config.permission.edit=deny",)
        if override
        else ()
    )
    config = _resolve_config(
        "responses_api_agents/opencode_agent/configs/opencode_agent.yaml", monkeypatch, cli_args=cli_args
    )
    settings = get_first_server_config_dict(config, "opencode_agent")
    permissions = settings.opencode_config.permission
    assert permissions.edit == ("deny" if override else {"**": "allow"})
    assert permissions["*"] == "allow"
    assert permissions.bash["*"] == "allow"
    for command in (
        "*git submodule add*",
        "*git submodule update*",
        "*git submodule sync*",
        "*git submodule init*",
        "*git archive*--remote*",
        "*git *://*",
        "*git *@*:*",
    ):
        assert permissions.bash[command] == "deny"
    assert [permissions[tool] for tool in ("webfetch", "websearch", "skill")] == ["deny"] * 3
    # OpenCode applies the last matching rule, so the denials must follow "*"; a `tools` map would be placed before it.
    assert list(permissions).index("*") < list(permissions).index("webfetch")
    assert "tools" not in settings.opencode_config
    assert settings.opencode_version == OPENCODE_VERSION


@pytest.mark.parametrize("recipe", ["opencode", "opencode_server_tools"])
def test_agentic_mme_sessions_turn_off_automatic_compaction(recipe: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    _, configs = GlobalConfigDictParser().load_extra_config_paths([f"benchmarks/agentic_mme/{recipe}.yaml"])
    agent = OmegaConf.merge(*configs).agentic_mme_opencode_agent.responses_api_agents.opencode_agent
    opencode_config = OmegaConf.to_container(agent.opencode_config, resolve=True)
    assert opencode_config["compaction"] == {"auto": False}
    assert opencode_config["tools"]["task"] is False
    # The server-tools recipe adds its tool switches to the base recipe's settings.
    assert ("bash" in opencode_config["tools"]) == (recipe == "opencode_server_tools")
    assert _session_opencode_config_error(opencode_config) is None


def test_permission_profile_is_not_a_standalone_agent_variant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    assert list(discover_agents()["opencode_agent"].variants) == ["opencode_agent", "opencode_legacy_agent"]


@pytest.mark.parametrize(
    ("recipe", "prefix"),
    [
        ("swebench/verified/opencode_legacy_agent", "swebench_verified"),
        ("swebench/multilingual/opencode_legacy_agent", "swebench_multilingual"),
        ("swebench/multimodal/opencode_legacy_agent", "swebench_multimodal"),
        ("swebench/pro/opencode_legacy_agent", "swebench_pro"),
        # terminal_bench_2_1/opencode runs on the Harbor environment server; its relay recipe keeps the bindings.
        ("terminal_bench_2_1/opencode_legacy_agent", "terminal_bench_2_1"),
    ],
)
def test_existing_benchmarks_keep_legacy_bindings(recipe: str, prefix: str, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _resolve_config(f"benchmarks/{recipe}.yaml", monkeypatch)
    agent_name = f"{prefix}_opencode_sandboxed_agent"
    assert f"{prefix}_opencode_agent" not in config
    assert list(config[agent_name].responses_api_agents) == ["opencode_sandboxed_agent"]
    settings = get_first_server_config_dict(config, agent_name)
    agent_config = OpenCodeSandboxedAgentConfig.model_validate(
        OmegaConf.to_container(settings, resolve=True) | {"name": agent_name}
    )
    assert agent_config.resources_server.name == f"{prefix}_opencode_resources_server"
    resources = get_first_server_config_dict(config, agent_config.resources_server.name)
    assert "opencode_sandboxed_agent" in resources.allowed_agents
    assert settings.entrypoint == "app.py"
    assert settings.datasets
    environment = get_first_server_config_dict(config, f"{prefix}_environment_server")
    assert environment.agent_server.name == agent_name


@pytest.mark.parametrize("staged", [False, True])
def test_nemotron_overlays_still_bind_existing_agents(staged: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    suffix = "_with_staged" if staged else ""
    config = _resolve_config(f"benchmarks/nemotron_3.5_super/eval_container_config{suffix}.yaml", monkeypatch)
    for prefix, dataset, repeats in (
        ("swebench_verified", "swebench_verified", 3),
        ("swebench_multilingual", "swebench_multilingual", 3),
        ("swebench_pro", "swebench_pro", 3),
    ):
        agent_name = f"{prefix}_opencode_sandboxed_agent"
        assert f"{prefix}_opencode_agent" not in config
        assert list(config[agent_name].responses_api_agents) == ["opencode_sandboxed_agent"]
        settings = get_first_server_config_dict(config, agent_name)
        assert settings.resources_server.name == f"{prefix}_opencode_resources_server"
        assert settings.remote_opencode_binary_path == "/mnt/s3-data/data/bxyu/opencode/opencode-linux-x64"
        if staged:
            assert [(item.name, item.num_repeats) for item in settings.datasets] == [(dataset, repeats)]
        else:
            assert settings.datasets == []
        environment = get_first_server_config_dict(config, f"{prefix}_environment_server")
        assert environment.agent_server.name == agent_name


def _deepswe_agent_config(config: DictConfig) -> OpenCodeAgentConfig:
    settings = get_first_server_config_dict(config, "deepswe_opencode_agent")
    return OpenCodeAgentConfig.model_validate(
        OmegaConf.to_container(settings, resolve=True) | {"name": "deepswe_opencode_agent"}
    )


def test_deepswe_runs_opencode_sessions_in_the_resources_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _resolve_config("benchmarks/deepswe/opencode.yaml", monkeypatch)
    assert "deepswe_opencode_sandboxed_agent" not in config
    assert list(config.deepswe_opencode_agent.responses_api_agents) == ["opencode_agent"]
    agent_config = _deepswe_agent_config(config)
    assert agent_config.timeout == 10800
    assert agent_config.max_output_tokens == agent_config.context_window == 262144
    assert agent_config.report_agent_sandbox_oom is True
    # The previous recipe let OpenCode read the repository's AGENTS.md or CLAUDE.md.
    assert agent_config.session_project_config is True
    # Resources lends its no-network task sandbox; the agent never creates one.
    assert agent_config.sandbox_provider is None
    assert agent_config.opencode_config["permission"]["bash"]["*git fetch*"] == "deny"
    resources = get_first_server_config_dict(config, "deepswe_opencode_resources_server")
    assert [(dataset.name, dataset.num_repeats) for dataset in resources.datasets] == [("deepswe_v1_1", 10)]
    # The Environment Server routes the deepswe taskset to the resources server; the agent has no binding of its own.
    assert agent_config.resources_server is None
    assert config.environment_server_routes == {"deepswe": "deepswe_environment_server"}
    # The harness presets' agents are listed too (resources_servers/deepswe tests that); OpenCode needs only its own.
    assert "opencode_agent" in resources.allowed_agents
    assert resources.enforce_agent_no_network is True
    assert resources.sandbox_model_server.name == agent_config.model_server.name
    environment = config.deepswe_environment_server.environment_servers
    assert list(environment) == ["single_agent_turn"]
    episode = environment.single_agent_turn
    assert episode.agent_server.name == "deepswe_opencode_agent"
    assert episode.resources_server.name == "deepswe_opencode_resources_server"
    # An episode ends before the provider reclaims its agent sandbox.
    assert agent_config.timeout < episode.default_episode_timeout_seconds <= resources.sandbox_config.ttl_s


@pytest.mark.parametrize("staged", [False, True])
def test_nemotron_overlays_bind_deepswe_opencode_sessions(staged: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    suffix = "_with_staged" if staged else ""
    config = _resolve_config(f"benchmarks/nemotron_3.5_super/eval_container_config{suffix}.yaml", monkeypatch)
    assert "deepswe_opencode_sandboxed_agent" not in config
    agent_config = _deepswe_agent_config(config)
    # The no-network agent sandbox runs the mounted binary, checked against its digest.
    assert agent_config.sandbox_executable_path == "/mnt/s3-data/data/bxyu/opencode/opencode-linux-x64"
    assert agent_config.sandbox_executable_sha256 == (
        "0254a429cd0e6cf0ba53fc01672cf98e4a8dc728f7fa94be88f1e4b3645e6ded"  # pragma: allowlist secret
    )
    resources = get_first_server_config_dict(config, "deepswe_opencode_resources_server")
    assert [(dataset.name, dataset.num_repeats) for dataset in resources.datasets] == (
        [("deepswe_v1_1", 5)] if staged else []
    )
    environment = get_first_server_config_dict(config, "deepswe_environment_server")
    assert environment.agent_server.name == "deepswe_opencode_agent"


def test_the_agentenv_recipe_runs_opencode_sessions_on_agentenv(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _resolve_config("benchmarks/swebench/verified/opencode_agentenv.yaml", monkeypatch)

    assert config.sandbox.default_metadata["sandbox-api"] == "e2b"
    assert config.sandbox.e2b.create.auto_resume is False and config.sandbox.e2b.create.renew_ttl_s > 0
    resources = get_first_server_config_dict(config, "swebench_verified_opencode_agent_resources_server")
    assert resources.sandbox_checkpoint.parallelism == 64
    environment = get_first_server_config_dict(config, "swebench_verified_opencode_single_agent_turn")
    assert environment.agent_server.name == "swebench_verified_opencode_agent"


def _opencode_wildcard_match(text: str, pattern: str) -> bool:
    # OpenCode's Wildcard.match: * and ? are wildcards (* also matches /), and a trailing " *" is optional.
    escaped = re.sub(r"[.+^${}()|[\]\\]", lambda m: "\\" + m.group(0), pattern).replace("*", ".*").replace("?", ".")
    if escaped.endswith(" .*"):
        escaped = escaped[:-3] + "( .*)?"
    return re.fullmatch(escaped, text, re.S) is not None


def _opencode_permission_action(permission: dict, tool: str, pattern: str) -> str:
    # OpenCode turns the permission map into rules in key order and applies the last rule that matches.
    rules = []
    for key, value in permission.items():
        if isinstance(value, str):
            rules.append((key, "*", value))
        else:
            rules.extend((key, rule_pattern, action) for rule_pattern, action in value.items())
    matches = [
        action
        for key, rule_pattern, action in rules
        if _opencode_wildcard_match(tool, key) and _opencode_wildcard_match(pattern, rule_pattern)
    ]
    return matches[-1] if matches else "ask"


@pytest.mark.parametrize(
    ("recipe", "agent_name", "extra"),
    [
        ("benchmarks/officeqa_pro/config.yaml", "officeqa_pro_opencode_agent", {}),
        ("benchmarks/gdp_pdf/opencode.yaml", "gdp_pdf_opencode", {"gdp_pdf_sandbox_image": "unused"}),
    ],
)
def test_document_benchmarks_keep_file_tools_in_the_task(
    recipe: str, agent_name: str, extra: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _resolve_config(recipe, monkeypatch, overrides=extra)
    settings = get_first_server_config_dict(config, agent_name)
    permission = OmegaConf.to_container(settings.opencode_config.permission, resolve=True)
    assert list(permission)[0] == "*" and permission["*"] == "allow"

    def action(tool: str, pattern: str) -> str:
        return _opencode_permission_action(permission, tool, pattern)

    # The file tools ask for external_directory with "<directory>/*".
    for directory in ("/workspace/task/docs", "/workspace", "/tmp/scratch"):
        assert action("external_directory", f"{directory}/*") == "allow", directory
    for directory in ("/", "/mnt", "/mnt/data", "/etc", "/tmp/nemo-gym-opencode-sessions/x/data"):
        assert action("external_directory", f"{directory}/*") == "deny", directory
    for command in ("pdftotext /workspace/docs/a.pdf -", "ls /tmp", "rg -n total /workspace", "find . -name '*.pdf'"):
        assert action("bash", command) == "allow", command
    for command in (
        "ls /mnt",
        "find / -name '*.csv'",
        "find /",
        "rg -l cpi /",
        "rg -i cpi / --glob x",
        "grep -rl cpi /",
    ):
        assert action("bash", command) == "deny", command
    # Unrelated tools keep the profile's own rules.
    assert action("read", "/workspace/task/docs/a.pdf") == "allow"
    assert action("webfetch", "*") == "deny"
