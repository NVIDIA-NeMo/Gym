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
"""The harness presets (benchmarks/mcp_atlas/<harness>.yaml), composed as `gym eval run --benchmark mcp_atlas/<harness>
--agent-type <harness>` composes them: the preset, then the config `--agent-type` loads.

Each runs its harness on config.yaml's resources server, backend, judge and tasks, in a sandbox of its own, and takes the
task's tools over MCP. Each preset names its own agent and environment server, so presets compose with each other and
with other benchmarks in one run."""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from benchmarks.mcp_atlas.prepare_harness_neutral import harness_neutral
from nemo_gym.benchmarks import BenchmarkConfig, _benchmark_config_name
from nemo_gym.config.global_config import (
    GlobalConfigDictParser,
    GlobalConfigDictParserConfig,
    _load_config_yaml,
)


GYM = Path(__file__).resolve().parents[3]
BENCHMARK = GYM / "benchmarks" / "mcp_atlas"
# preset -> (the config `--agent-type` loads, the agent implementation)
PRESETS = {
    "codex": ("responses_api_agents/codex_agent/configs/codex_agent.yaml", "codex_agent"),
    "hermes": ("responses_api_agents/hermes_agent/configs/hermes_agent.yaml", "hermes_agent"),
    "openclaw": ("responses_api_agents/openclaw_agent/configs/openclaw_agent.yaml", "openclaw_agent"),
    "opencode": ("responses_api_agents/opencode_agent/configs/opencode_agent.yaml", "opencode_agent"),
    "pi": ("responses_api_agents/pi_agent/configs/pi_agent.yaml", "pi_agent"),
}
# The max_model_len the presets' context settings assume.
SERVED = 262144
# Each sandboxed harness stops on its own after this long.
HARNESS_S = 2400
# The name the resources server's MCP endpoint lists itself under, which harnesses prefix its tools with.
MCP_NAME = "atlas"
# The image each preset's sandbox starts from, with the image variables set as in _compose.
IMAGES = {
    "codex": "codex-image",
    "hermes": "python:3.12",
    "openclaw": "python:3.12",
    "opencode": "opencode-image",
    "pi": "pi-image",
}
# Another benchmark the presets must leave alone when a run selects them together.
OTHER = "benchmarks/nullable_tool_args/config.yaml"


def _compose(paths: list[str], monkeypatch: pytest.MonkeyPatch):
    for name in ("OPENSANDBOX_DOMAIN", "OPENSANDBOX_API_KEY"):
        monkeypatch.setenv(name, "unused")
    monkeypatch.setenv("CODEX_SANDBOX_IMAGE", IMAGES["codex"])
    monkeypatch.setenv("OPENCODE_REFERENCE_SANDBOX_IMAGE", IMAGES["opencode"])
    monkeypatch.setenv("PI_SANDBOX_IMAGE", IMAGES["pi"])
    monkeypatch.chdir(GYM)
    parser = GlobalConfigDictParser()
    config = parser.parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": [*paths, "responses_api_models/vllm_model/configs/vllm_model.yaml"],
                    "policy_base_url": "http://127.0.0.1:1/v1",
                    "policy_api_key": "unused",
                    "policy_model_name": "policy",
                }
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
        )
    )
    return parser, config


def compose(preset: str, monkeypatch: pytest.MonkeyPatch):
    # The order `gym eval run` gives them: the benchmark, then the --agent-type config.
    return _compose([f"benchmarks/mcp_atlas/{preset}.yaml", PRESETS[preset][0]], monkeypatch)


def _instances(config, kind: str) -> list[str]:
    return [name for name, value in config.items() if OmegaConf.is_dict(value) and kind in value]


def _settings(config, name: str) -> dict:
    """A server's settings, without the address composition assigns."""
    settings = OmegaConf.to_container(config[name], resolve=True)
    for server in next(iter(settings.values())).values():
        server.pop("host", None)
        server.pop("port", None)
    return settings


def _environment(config, preset: str):
    return config[f"mcp_atlas_{preset}_environment_server"].environment_servers.single_agent_turn_legacy


def _harness(config, preset: str):
    return config[f"mcp_atlas_{preset}_agent"].responses_api_agents[PRESETS[preset][1]]


def test_every_preset_is_tested() -> None:
    assert {path.stem for path in BENCHMARK.glob("*.yaml")} - {"config", "manifest"} == set(PRESETS)


def test_the_presets_are_configs_of_the_one_taskset(monkeypatch: pytest.MonkeyPatch) -> None:
    """A harness preset is a config of config.yaml's taskset: no manifest or folder of its own. If the resources server
    ever restricts agents (allowed_agents), it must list every preset's harness."""
    assert [path.name for path in BENCHMARK.rglob("manifest.yaml")] == ["manifest.yaml"]
    assert not [path for path in BENCHMARK.iterdir() if path.is_dir() and path.name in PRESETS]
    _, base = _compose(["benchmarks/mcp_atlas/config.yaml"], monkeypatch)
    allowed = base.mcp_atlas.resources_servers.mcp_atlas.get("allowed_agents")
    if allowed is not None:
        assert {impl for _, impl in PRESETS.values()} <= set(allowed)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_the_preset_runs_the_tasks_once_on_its_harness(preset: str, monkeypatch: pytest.MonkeyPatch) -> None:
    parser, config = compose(preset, monkeypatch)
    _, base = _compose(["benchmarks/mcp_atlas/config.yaml"], monkeypatch)
    agent_config, impl = PRESETS[preset]
    instance = f"mcp_atlas_{preset}_agent"
    path = BENCHMARK / f"{preset}.yaml"

    assert _benchmark_config_name(path.relative_to(GYM / "benchmarks")) == f"mcp_atlas/{preset}"
    benchmark = BenchmarkConfig.from_config_path(path, strict=False)
    assert benchmark is not None and benchmark.agent_name == instance

    # One agent and one environment server run the tasks: the harness's. simple_agent is gone, with its rows.
    assert _instances(config, "responses_api_agents") == [instance]
    assert _instances(config, "environment_servers") == [f"mcp_atlas_{preset}_environment_server"]
    harness = _harness(config, preset)
    assert harness.resources_server.name == "mcp_atlas"
    assert [dataset.type for dataset in harness.datasets] == ["benchmark"]
    environment = _environment(config, preset)
    assert (environment.agent_server.name, environment.resources_server.name) == (instance, "mcp_atlas")

    # The resources server (backend, sandbox, limits) and judge are config.yaml's, which also serves its tools over MCP.
    served = _settings(config, "mcp_atlas")
    expected = _settings(base, "mcp_atlas")
    expected["resources_servers"]["mcp_atlas"] |= {
        "expose_tools_over_mcp": True,
        "mcp_server_name": MCP_NAME,
        "mcp_bearer_token": True,
    }
    assert served == expected
    assert _settings(config, "mcp_atlas_judge_model") == _settings(base, "mcp_atlas_judge_model")
    # `--agent-type` accepts it: every row runs on an agent of the selected harness.
    parser._raise_on_ignored_agent_type(config, parser._agent_instances(_load_config_yaml(GYM / agent_config)))


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_a_sandboxed_harness_gets_the_tools_over_mcp_and_rows_it_accepts(
    preset: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, config = compose(preset, monkeypatch)
    harness = _harness(config, preset)
    assert list(_environment(config, preset).resources_tool_transports) == ["mcp"]
    # The harness's sandbox calls the resources server's /mcp by address.
    assert harness.sandbox_provider == "sandbox" and harness.sandbox_config.image == IMAGES[preset]
    assert config.use_absolute_ip and "resources_servers" in config.absolute_ip_server_types
    if preset == "opencode":
        # The agent's benchmark permissions refuse OpenCode's own web tools.
        permission = harness.opencode_config.permission
        assert (permission.webfetch, permission.websearch) == ("deny", "deny")
    # Nothing run-wide changes the rows; the harness-neutral rows carry the prompt only.
    assert not config.get("responses_create_params")
    dataset = harness.datasets[0]
    assert dataset.prepare_script == "benchmarks/mcp_atlas/prepare_harness_neutral.py"
    row = {
        "task_id": "t",
        "responses_create_params": {"input": [{"role": "user", "content": "q"}], "tools": [{"name": "x"}]},
        "verifier_metadata": {"enabled_tools": ["x"]},
    }
    assert harness_neutral(row) == {
        **row,
        "responses_create_params": {"input": row["responses_create_params"]["input"]},
    }


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_the_sandbox_reaches_only_the_model_and_tools(preset: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The model cannot reach the web from the harness's shell, so nothing downloads the runtime in the sandbox: it is
    in the image (OpenCode, Pi, Codex) or uploaded by the agent server (OpenClaw, and Hermes always)."""
    _, config = compose(preset, monkeypatch)
    harness = _harness(config, preset)
    assert harness.network_access == "model_and_tools"
    # Moving the model servers to an address the sandbox reaches leaves the judge's on loopback.
    assert config.mcp_atlas_judge_model.responses_api_models.vllm_model.host == "127.0.0.1"
    if preset == "opencode":
        assert harness.opencode_version == "1.17.11"
        assert harness.sandbox_executable_path == "/usr/local/bin/opencode" and harness.sandbox_executable_sha256
    elif preset == "pi":
        assert (harness.pi_version, harness.sandbox_runtime_dir) == ("1.5.2", "/opt")
    elif preset == "codex":
        assert (harness.codex_version, harness.sandbox_runtime_dir) == ("0.144.4", "/opt/codex-runtime")
    elif preset == "openclaw":
        assert harness.sandbox_runtime_upload is True and harness.sandbox_runtime_dir is None


def test_pi_tool_names_fit_its_64_character_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pi names each MCP tool `<mcp_server_name>_<tool>` and refuses one over 64 characters."""
    _, config = compose("pi", monkeypatch)
    server = config.mcp_atlas.resources_servers.mcp_atlas.mcp_server_name
    catalog = json.loads((GYM / "resources_servers/mcp_atlas/tool_catalog.json").read_text())
    names = [tool["name"] for tool in catalog["tools"]]
    assert max(len(f"{server}_{name}") for name in names) <= 64
    # Under config.yaml's own name, some would not fit.
    assert max(len(f"mcp_atlas_{name}") for name in names) > 64


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_the_episode_fits_its_deadline_and_admission(preset: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The deadline covers the task sandbox's start, the harness's sandbox, its run and the judge; episodes beyond the
    task sandboxes the resources server runs wait in the queue, before their deadline starts."""
    _, config = compose(preset, monkeypatch)
    harness = _harness(config, preset)
    environment = _environment(config, preset)
    server = config.mcp_atlas.resources_servers.mcp_atlas
    cap = server.sandbox_max_concurrency

    assert environment.max_concurrent_episodes == cap and environment.queue_timeout_seconds >= 86400
    # No episode waits for an agent slot with its deadline running (Hermes and Codex default to 32, OpenCode to 8).
    assert harness.concurrency >= cap
    stop = harness.sandbox_runner_timeout_seconds if preset == "hermes" else harness.timeout
    assert stop == HARNESS_S
    harness_sandbox = harness.sandbox_config.get("ready_timeout_s", 0)
    # The task sandbox's start, the harness's sandbox, its run, and at least 20 minutes for its runtime and the judge.
    assert environment.default_episode_timeout_seconds >= (
        server.sandbox_startup_timeout_s + harness_sandbox + HARNESS_S + 1200
    )
    # A tool call the harness abandons keeps the session busy until the resources server's own deadline, so the
    # harness waits that long and the model reads the server's timeout message.
    mcp_timeout = {"pi": "sandbox_mcp_timeout_seconds"}.get(preset, "mcp_tool_timeout_seconds")
    if preset != "hermes":
        assert harness[mcp_timeout] > server.tool_call_timeout_s + 10


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_a_reply_always_fits_the_served_context(preset: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _, config = compose(preset, monkeypatch)
    harness = _harness(config, preset)
    if preset == "codex":
        # Codex sends no output limit and compacts once a reply that called a tool leaves less than two replies.
        assert harness.model_context_window == SERVED
        assert harness.model_auto_compact_token_limit + 2 * 32768 <= SERVED
    elif preset in ("opencode", "pi"):
        # OpenCode and Pi ask for max_output_tokens on every call and keep the prompt below context_window.
        assert harness.context_window + harness.max_output_tokens <= SERVED
    elif preset == "hermes":
        # Hermes compresses its context at compression_threshold (default 0.85) of context_length.
        assert harness.context_length == SERVED and harness.get("compression_enabled", True)
        assert harness.get("compression_threshold", 0.85) * harness.context_length + harness.max_tokens <= SERVED
        assert harness.max_turns == 256
    else:
        # OpenClaw lowers a call's output to what the prompt leaves.
        assert harness.context_window == SERVED and harness.max_output_tokens == 32768


@pytest.mark.parametrize(
    "presets", [["pi", "codex"], ["opencode", "hermes"], sorted(PRESETS)], ids=["pi+codex", "opencode+hermes", "all"]
)
def test_presets_compose_with_each_other_and_another_benchmark(
    presets: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """One run can select several presets and another benchmark: each keeps its own harness, environment server and
    rows, no relay is generated, and the other benchmark's servers and rows are unchanged."""
    _, config = _compose([*(f"benchmarks/mcp_atlas/{preset}.yaml" for preset in presets), OTHER], monkeypatch)
    _, other = _compose([OTHER], monkeypatch)

    for preset in presets:
        environment = _environment(config, preset)
        assert environment.agent_server.name == f"mcp_atlas_{preset}_agent"
        assert environment.resources_server.name == "mcp_atlas"
        assert _harness(config, preset).resources_server.name == "mcp_atlas"
    assert config.mcp_atlas.resources_servers.mcp_atlas.mcp_server_name == MCP_NAME
    assert config.mcp_atlas.resources_servers.mcp_atlas.mcp_bearer_token is True
    # Every environment server the presets add is their own; none is a generated legacy_agent relay.
    added = set(_instances(config, "environment_servers")) - set(_instances(other, "environment_servers"))
    assert added == {f"mcp_atlas_{preset}_environment_server" for preset in presets}
    assert not config.get("responses_create_params")
    for name in _instances(other, "responses_api_agents") + _instances(other, "environment_servers"):
        assert _settings(config, name) == _settings(other, name), name
