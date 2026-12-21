# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise preparation and the Gym Harbor loader without a network, Docker daemon or model."""

import hashlib
import json
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest
import yaml
from omegaconf import DictConfig, OmegaConf

import nemo_gym.cli.main as cli_main
from benchmarks.apex_agents_pro import prepare
from nemo_gym import NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME
from nemo_gym.config.global_config import GlobalConfigDictParser, get_global_config_dict
from nemo_gym.data.tasks.harbor import prepare_builds
from nemo_gym.data.tasks.harbor.build_options import BuildOptions
from nemo_gym.data.tasks.harbor.build_tools import ImageBuilder
from nemo_gym.data.tasks.harbor.digest import content_hash
from nemo_gym.data.tasks.harbor.materialize import agent_instance, environment_server_instance
from nemo_gym.data.tasks.harbor.prepare import build_run, harbor_benchmark, prepare_target
from nemo_gym.environment.assets import asset_config_path
from tests.unit_tests.data.tasks.harbor.harbor_build_helpers import REPO, FakeTool


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    source = tmp_path / "source"
    task = source / "task-1"
    (task / "tests/bin").mkdir(parents=True)
    (task / "environment/apps").mkdir(parents=True)
    (task / "environment/filesystem").mkdir()
    (task / "environment/filesystem/report.csv").write_text("amount\n12\n")
    (task / "environment/Dockerfile").write_text(
        "FROM debian:trixie-slim\nCOPY filesystem /filesystem\nENV FAKETIME_TIMESTAMP_FILE=/run/apps/task_clock\n"
    )
    (task / "environment/apps/Dockerfile").write_text('FROM debian:trixie-slim\nCMD ["/app/start.sh"]\n')
    (task / "environment/docker-compose.yaml").write_text(
        """services:
  main:
    volumes: [workspace:/filesystem]
  apps:
    network_mode: service:main
    build: {context: ., dockerfile: apps/Dockerfile}
    volumes: [workspace:/filesystem]
volumes: {workspace: {}}
"""
    )
    (task / "instruction.md").write_text("Prepare the report.\n")
    (task / "tests/Dockerfile").write_text("FROM python:3.12-slim\nCOPY . /tests\n")
    (task / "tests/test.sh").write_text("exit 0\n")
    (task / "task.toml").write_text(
        """
schema_version = "1.4"
artifacts = ["/filesystem", {source = "/var/lib/studio/final", service = "apps"}]
[task]
name = "mercor/task-1"
[agent]
timeout_sec = 10800.0
[environment]
cpus = 4
memory_mb = 24000
[[environment.mcp_servers]]
name = "mail"
transport = "streamable-http"
url = "http://localhost:5003/mcp"
[verifier]
environment_mode = "separate"
timeout_sec = 1800.0
[verifier.env]
OPENROUTER_API_KEY = "${OPENROUTER_API_KEY:-}"
ANTHROPIC_API_KEY = "${ANTHROPIC_API_KEY:-}"
REWARDKIT_JUDGE = "${REWARDKIT_JUDGE:-openrouter/deepseek/deepseek-v4.1-flash}"
REWARDKIT_REASONING_EFFORT = "${REWARDKIT_REASONING_EFFORT:-low}"
[[verifier.collect]]
command = "/app/capture.sh final"
service = "apps"
[verifier.environment]
build_timeout_sec = 900.0
"""
    )
    manifest = source / "dataset.toml"
    manifest.write_text(f'[[tasks]]\nname = "mercor/task-1"\ndigest = "sha256:{content_hash(task)}"\n')
    monkeypatch.setattr(prepare, "MANIFEST_SHA256", hashlib.sha256(manifest.read_bytes()).hexdigest())
    monkeypatch.setattr(prepare, "TASK_COUNT", 1)
    return source


@pytest.mark.parametrize(
    ("name", "backend"), [("apex_agents_pro", "opensandbox"), ("apex_agents_pro/single_container", "docker")]
)
def test_catalog_selects_toolbelt_with_the_expected_isolation(name: str, backend: str) -> None:
    config = Path(asset_config_path("benchmark", name))
    assert config == prepare.BENCHMARK / f"harbor_{backend}_react_toolbelt.yaml"
    preset = harbor_benchmark(config)
    assert preset is not None
    assert preset.target == f"benchmarks/apex_agents_pro/data/{backend}/apex_agents_pro"
    assert preset.agent.impl_name == "react_toolbelt_agent"


@pytest.mark.parametrize("backend", ["opensandbox", "docker"])
def test_prepare_and_load_harbor_preset(
    release: Path, tmp_path: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APEX_JUDGE_API_KEY", "test-credential")
    rows = prepare.prepare(release, backend=backend, output=tmp_path / "data")
    root = rows.parent / "apex_agents_pro"
    row = json.loads(rows.read_text())
    assert row["task_input"]["responses_create_params"]["input"] == [
        {"role": "user", "content": "Prepare the report.\n"}
    ]
    assert "test-credential" not in rows.read_text()
    source = json.loads((rows.parent / "source.json").read_text())
    assert source["tasks"]["task-1"] == f"sha256:{content_hash(release / 'task-1')}"
    assert source["revision"] == prepare.REVISION
    assert (root / "task-1/tests/mercor.sh").read_text() == "exit 0\n"
    assert (root / "task-1/tests/bin/apex_score.py").read_bytes() == (prepare.BENCHMARK / "score.py").read_bytes()

    # Only the image builder is simulated. Let Gym plan the builds, check the
    # Compose document, load both sandbox images and materialize its own rows.
    monkeypatch.setattr(prepare_builds, "ImageBuilder", partial(ImageBuilder, run=FakeTool("docker")))
    prepared = prepare_target(
        str(root),
        output_root=tmp_path / "out",
        sandbox_provider=backend,
        shared_storage=backend == "opensandbox",
        build=BuildOptions(tool="docker"),
    )
    assert not prepared.skipped
    (task,) = prepared.tasks
    assert task.verifier_image and task.image != task.verifier_image
    assert task.config.agent.timeout_sec == 21600
    assert task.config.verifier.timeout_sec == 1800
    assert task.config.verifier.environment_mode == "separate"
    assert not task.config.environment.env
    actual = json.loads(prepared.rows_path.read_text())
    assert actual["task_input"]["task_data"].pop("_ng_dataset_digest")
    assert actual == row
    service = "apps" if backend == "opensandbox" else "main"
    assert task.config.verifier.collect[0].service == task.config.artifacts[1].service == service
    if backend == "opensandbox":
        services = yaml.safe_load((task.path / "environment/docker-compose.yaml").read_text())["services"]
        assert services["main"]["network_mode"] == "service:apps"
        assert services["apps"]["expose"] == ["5003"]
        assert services["apps"]["mem_limit"] == "24000m"
        assert "network_mode" not in services["apps"]
    else:
        assert not task.needs_compose
        image = (task.path / "environment/Dockerfile").read_text()
        assert "COPY --from=workspace /filesystem/ /filesystem/" in image
        assert 'ENTRYPOINT ["/usr/bin/env", "-u", "FAKETIME_TIMESTAMP_FILE", "/app/start.sh"]' in image

    preset = harbor_benchmark(asset_config_path("benchmark", f"apex_agents_pro/harbor_{backend}"))
    assert preset is not None
    assert preset.target == f"benchmarks/apex_agents_pro/data/{backend}/apex_agents_pro"
    _, tokens = build_run(prepared, preset.agent, sandbox=backend, overrides=[], benchmark_run=True)
    paths = json.loads(tokens[0].split("=", 1)[1])
    parser = GlobalConfigDictParser()
    _, configs = parser.load_extra_config_paths(paths)
    config = OmegaConf.merge(*configs)
    assert isinstance(config, DictConfig)
    parser._recursively_swap_keys(config)
    assert config.num_repeats == 4
    policy = config.policy_model.responses_api_models.vllm_model
    assert policy.sampling_overrides == {"temperature": 1.0, "top_p": 0.95}
    assert policy.propagate_context_overflow_errors and policy.refit_output_budget_to_prompt
    harness = config[agent_instance(prepared.taskset)].responses_api_agents.opencode_agent
    assert harness.context_window == 262144
    assert harness.max_output_tokens == 131072
    assert harness.mcp_tool_timeout_seconds > 300
    assert harness.exclude_compaction_summaries
    assert harness.image_input is False
    config.policy_image_input = True
    assert harness.image_input is True
    assert harness.opencode_config.agent.build.steps == 1000
    # Only the environment server resolves the credential at verification time.
    assert task.config.verifier.env == {
        "APEX_JUDGE_API_KEY": "${APEX_JUDGE_API_KEY}",
        "APEX_JUDGE_BASE_URL": "${APEX_JUDGE_BASE_URL:-https://openrouter.ai/api/v1}",
        "REWARDKIT_JUDGE": "${REWARDKIT_JUDGE:-openrouter/deepseek/deepseek-v4.1-flash}",
        "REWARDKIT_REASONING_EFFORT": "${REWARDKIT_REASONING_EFFORT:-low}",
    }
    secrets = config[environment_server_instance(prepared.taskset)].environment_servers.harbor.secrets
    assert secrets == {
        "REWARDKIT_JUDGE": "openrouter/deepseek/deepseek-v4.1-flash",
        "REWARDKIT_REASONING_EFFORT": "low",
        "APEX_JUDGE_BASE_URL": "https://openrouter.ai/api/v1",
    }
    config.judge_model_name, config.judge_base_url = "openai/test", "https://judge.invalid/v1"
    config.judge_reasoning_effort = "high"
    assert secrets == {
        "REWARDKIT_JUDGE": "openai/test",
        "REWARDKIT_REASONING_EFFORT": "high",
        "APEX_JUDGE_BASE_URL": "https://judge.invalid/v1",
    }


@pytest.mark.parametrize(("backend", "model"), [("docker", None), ("opensandbox", "custom-policy")])
@pytest.mark.parametrize(
    ("suffix", "agent"),
    [
        pytest.param("", "opencode_agent", id="opencode"),
        pytest.param("_stirrup", "stirrup_agent", id="stirrup"),
        pytest.param("_react_toolbelt", "react_toolbelt_agent", id="react_toolbelt"),
    ],
)
def test_harbor_cli_expands_preset(
    release: Path,
    tmp_path: Path,
    backend: str,
    model: str | None,
    suffix: str,
    agent: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Use the shipped presets with the same relative paths, but isolate all inputs, builds and run outputs.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "env.yaml").write_text("{}")
    for key in (NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, "NEMO_GYM_CONFIG_DICT", "NEMO_GYM_CONFIG_DICT_FILE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("APEX_JUDGE_API_KEY", "private-judge-key")
    monkeypatch.setenv("POLICY_API_KEY", "policy-key")
    monkeypatch.delenv("NEMO_GYM_BUILD_REPOSITORY", raising=False)
    if backend == "opensandbox":
        monkeypatch.setenv("OPENSANDBOX_API_KEY", "sandbox-key")
        monkeypatch.setenv("APEX_SHARED_STORAGE", "/shared/apex")
        monkeypatch.setenv("NEMO_GYM_BUILD_REPOSITORY", REPO)
    prepare.prepare(release, backend=backend, output=tmp_path / "benchmarks/apex_agents_pro/data")
    tool = FakeTool("docker")
    monkeypatch.setattr(prepare_builds, "ImageBuilder", partial(ImageBuilder, run=tool))
    calls = []
    monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: calls.append((target, overrides)))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gym",
            "eval",
            "run",
            "--benchmark",
            f"apex_agents_pro/harbor_{backend}{suffix}",
            "--sandbox",
            backend,
            "--model-url",
            "http://policy.invalid/v1",
            *(["--model", model] if model else []),
            "--output",
            "results/pro/rollouts.jsonl",
            "++default_host=192.0.2.20",
            "++judge_model_name=openai/test",
            "++judge_base_url=https://judge.invalid/v1",
            "++judge_reasoning_effort=medium",
        ],
    )
    cli_main.main()
    ((target, overrides),) = calls
    assert target == "nemo_gym.cli.eval:e2e_rollout_collection"
    summary = json.loads(Path("results/pro/rollouts_run_summary.json").read_text())
    assert summary["agent"] == {"instance": agent, "implementation": agent}
    assert [(row["task_id"], row["rollout_index"]) for row in summary["tasks"]] == [("task-1", i) for i in range(4)]
    assert all(float(row["input"]["metadata"]["agent_timeout_sec"]) == 21600 for row in summary["tasks"])

    config = get_global_config_dict()
    name = agent_instance(prepare.TASKSET)
    instances = GlobalConfigDictParser().filter_for_server_instance_configs(config)
    assert [instance.name for instance in instances if instance.SERVER_TYPE == "responses_api_agents"] == [name]
    environment = environment_server_instance(prepare.TASKSET)
    assert [instance.name for instance in instances if instance.SERVER_TYPE == "environment_servers"] == [environment]
    server = config[environment].environment_servers.harbor
    assert server.agent_server.name == name
    assert server.sandbox_provider == "sandbox"
    assert server.sandbox_ready_timeout_s == 7200
    assert server.harness_setup_allowance_s == (1800 if agent == "react_toolbelt_agent" else 900)
    assert server.default_episode_timeout_seconds == 45000
    assert server.secrets == {
        "REWARDKIT_JUDGE": "openai/test",
        "REWARDKIT_REASONING_EFFORT": "medium",
        "APEX_JUDGE_BASE_URL": "https://judge.invalid/v1",
    }
    assert "private-judge-key" not in OmegaConf.to_yaml(config, resolve=True)
    assert "private-judge-key" not in str(overrides)

    assert config.use_absolute_ip
    policy = config.policy_model.responses_api_models.vllm_model
    assert (policy.base_url, policy.model, policy.api_key) == (
        "http://policy.invalid/v1",
        model or "policy-model",
        "policy-key",
    )
    assert policy.sampling_overrides == {"temperature": 1.0, "top_p": 0.95}
    assert config.builds.platform == "linux/amd64"
    assert any(command[1] == "push" for command in tool.calls) == (backend == "opensandbox")
    if backend == "opensandbox":
        provider = config.sandbox.opensandbox
        assert provider.networking.enabled and provider.networking.loopback_forwarding
        assert provider.shared_storage.host_path == "/shared/apex"
        assert provider.operations.background_exec
    else:
        assert config.absolute_ip_route_fallback and "docker" in config.sandbox

    assert list(config[name].responses_api_agents) == [agent]
    harness = config[name].responses_api_agents[agent]
    assert harness.model_server.name == "policy_model"
    if agent == "react_toolbelt_agent":
        assert harness.resources_server is None
        # The pinned Harbor adapter supplies the leaderboard prompt.
        assert harness.get("system_prompt") is None
        assert harness.model_name == policy.model
        assert harness.concurrency == 4
        assert harness.sandbox_install_timeout_seconds == server.harness_setup_allowance_s
        assert harness.max_steps == 1000 and harness.wall_clock_timeout_sec == 21600
        assert harness.context_window_tokens == 262144
        assert harness.orchestrator_extra_args == {
            "max_tokens": 131072,
            "reasoning_effort": "high",
            "temperature": 1.0,
            "top_p": 0.95,
        }
    elif agent == "stirrup_agent":
        assert "/filesystem" in harness.system_prompt
        assert harness.context_window_tokens == 262144
        assert harness.max_completion_tokens_cap == 131072
        assert harness.agent_max_turns == 1000 and harness.sandbox_runner_timeout_seconds == 21600
        assert harness.sandbox_install_timeout_seconds <= server.harness_setup_allowance_s
        assert (harness.temperature, harness.top_p) == (1.0, 0.95)
        assert harness.context_summarization_cutoff == 0.7
        assert harness.enable_thinking and harness.truncation_recovery and harness.context_overflow_recovery
        assert harness.mcp_tools and harness.finish_reason_as_answer
        assert "final answer in reason" in harness.system_prompt
        assert not harness.code_exec and not harness.view_image
    else:
        assert "/filesystem" in harness.system_prompt
        assert harness.context_window == 262144 and harness.max_output_tokens == 131072
        assert harness.opencode_config.agent.build.steps == 1000 and harness.timeout == 21600


@pytest.mark.parametrize("problem", ["manifest", "folder", "asset"])
def test_rejects_wrong_release_without_publishing(release: Path, tmp_path: Path, problem: str) -> None:
    if problem == "manifest":
        (release / "dataset.toml").write_text("")
    elif problem == "folder":
        (release / "task-2").mkdir()
    else:
        (release / "task-1/environment/filesystem/report.csv").write_text("bad LFS pointer")
    with pytest.raises(ValueError, match="dataset.toml|published task folders|task-1 does not match"):
        prepare.prepare(release, backend="docker", output=tmp_path / "out")
    assert not (tmp_path / "out/docker").exists()


@pytest.mark.skipif(shutil.which("bash") is None, reason="requires bash")
@pytest.mark.parametrize("provider", ["openai", "openrouter"])
def test_judge_failure_removes_stale_rewards_and_exits_ungraded(tmp_path: Path, provider: str) -> None:
    wrapper = (prepare.BENCHMARK / "test.sh").read_text().replace("/tests/", "./").replace("/logs/verifier/", "./")
    (tmp_path / "mercor.sh").write_text(
        f'echo "${provider.upper()}_API_BASE ${provider.upper()}_API_KEY" > received\n'
        "echo 0.9 > reward.json\necho 0.9 > reward.txt\nexit 1\n"
    )
    result = subprocess.run(
        ["bash", "-c", wrapper],
        cwd=tmp_path,
        env={"REWARDKIT_JUDGE": f"{provider}/test", "APEX_JUDGE_BASE_URL": "test-url", "APEX_JUDGE_API_KEY": "key"},
    )
    assert (tmp_path / "received").read_text() == "test-url key\n"
    assert result.returncode == 75
    assert not list(tmp_path.glob("reward.*"))
