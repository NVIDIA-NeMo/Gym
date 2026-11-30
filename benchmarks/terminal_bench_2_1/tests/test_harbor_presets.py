# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Terminal-Bench 2.1 presets that run on the Harbor environment server, and the recipes that stay on the relay."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf

import nemo_gym.cli.eval as cli_eval
import nemo_gym.cli.main as cli_main
import nemo_gym.config.global_config as global_config
from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.config.global_config import check_legacy_relay_servers
from nemo_gym.data.tasks.harbor import load_task
from nemo_gym.data.tasks.harbor.prepare import PreparedTaskset, build_run, harbor_benchmark
from tests.unit_tests.data.tasks.harbor.harbor_build_helpers import PULL_DOCKERFILE, write_task


BENCHMARK_DIR = Path(__file__).resolve().parents[1]
ROOT = BENCHMARK_DIR.parents[1]


@pytest.mark.parametrize(
    ("preset", "harness"),
    [("terminus_2", "terminus_2_agent"), ("opencode", "opencode_agent")],
)
def test_preset_runs_the_entry_with_its_harness(preset: str, harness: str) -> None:
    benchmark = harbor_benchmark(BENCHMARK_DIR / f"{preset}.yaml")
    assert benchmark.target == "terminal_bench_2_1"
    assert (benchmark.agent.instance_name, benchmark.agent.impl_name) == (harness, harness)


@pytest.mark.parametrize("harness", ["terminus_2_agent", "opencode_agent"])
def test_model_server_reads_the_harness_header_without_its_app(harness: str) -> None:
    """A model server imports the harness package in its own environment to read the assistant-message header, so
    the package must not load the harness's app (Terminus 2's needs Harbor, which only the agent's environment has)."""
    code = (
        f"import sys; import responses_api_agents.{harness} as p; getattr(p, '_assistant_message_header', None); "
        f"sys.exit('responses_api_agents.{harness}.app' in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def _merged_run_config(tmp_path: Path, preset: str, agent_type: str | None, overrides: list[str]) -> DictConfig:
    """Merge the config files and CLI overrides produced for this Harbor run."""
    args = argparse.Namespace(target=None, agent=None, agent_type=agent_type)
    agent, _, _ = cli_eval._benchmark_agent(args, [], harbor_benchmark(BENCHMARK_DIR / f"{preset}.yaml"))
    folder = tmp_path / "ds"
    tasks = [load_task(write_task(folder / "a", dockerfile=PULL_DOCKERFILE))]
    prepared = PreparedTaskset("ds", folder, tasks, tmp_path / "out" / "tasks.jsonl", tmp_path / "out")
    prepared.output_dir.mkdir(parents=True)
    _, tokens = build_run(prepared, agent, sandbox=None, overrides=list(overrides))
    paths = [
        json.loads(entry) if entry.startswith('"') else entry
        for token in tokens
        if token.startswith("+config_paths=[")
        for entry in token[len("+config_paths=[") : -1].split(",")
    ]
    _, configs = GlobalConfigDictParser().load_extra_config_paths(paths)
    # The command-line overrides `build_run` passes on apply after every config file.
    dotlist = [token.lstrip("+") for token in tokens if not token.startswith("+config_paths=")]
    return OmegaConf.merge(*configs, OmegaConf.from_dotlist(dotlist))


@pytest.mark.parametrize("preset", ["terminus_2", "opencode"])
@pytest.mark.parametrize("agent_type", [None, "pi_agent"])
def test_preset_keeps_eight_repeats_over_the_entrys_default(tmp_path: Path, preset: str, agent_type) -> None:
    """The run config's `num_repeats` is the entry's default (1); the preset's 8 follows it, for its own harness and
    a swapped-in one, and the command line still wins."""
    assert _merged_run_config(tmp_path / "default", preset, agent_type, []).num_repeats == 8
    assert _merged_run_config(tmp_path / "override", preset, agent_type, ["+num_repeats=1"]).num_repeats == 1


@pytest.mark.parametrize(
    ("command", "preset"), [(("eval", "run"), "terminus_2_legacy_agent"), (("env", "start"), "inkling_small")]
)
def test_relay_cli_fails_before_preparing_data_or_starting_servers(
    command: tuple[str, str],
    preset: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    from nemo_gym.data.dataset_preparation import TrainDataProcessor
    from nemo_gym.server_runtime.registry_server import HeadServer

    def unexpected_work(*args, **kwargs):
        pytest.fail("relay preflight must run before dataset or server startup")

    monkeypatch.setattr(TrainDataProcessor, "run", unexpected_work)
    monkeypatch.setattr(HeadServer, "run_webserver", unexpected_work)
    monkeypatch.setattr("nemo_gym.server_runtime.supervisor.server_supervisor.initialize_ray", unexpected_work)
    monkeypatch.setattr(global_config, "_GLOBAL_CONFIG_DICT", None)
    for name in ("NEMO_GYM_CONFIG_DICT", "NEMO_GYM_CONFIG_DICT_FILE", "NEMO_GYM_ALLOW_LEGACY_RELAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gym",
            *command,
            "--benchmark",
            f"terminal_bench_2_1/{preset}",
            "--model-type",
            "vllm_model",
            "--model-url",
            "http://127.0.0.1:1/v1",
            "--model",
            "local",
            "--model-api-key",
            "dummy",
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli_main.main()
    assert error.value.code == 1
    stdout, stderr = capsys.readouterr()
    assert "NEMO_GYM_ALLOW_LEGACY_RELAY=1" in stdout + stderr


def test_terminus_harbor_runs_without_the_relay_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NEMO_GYM_ALLOW_LEGACY_RELAY", raising=False)
    config = GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.merge(
                GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
                _merged_run_config(tmp_path, "terminus_2", None, []),
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    environment = config[config.environment_server_routes.ds].environment_servers.harbor
    assert "terminus_2_agent" in config[environment.agent_server.name].responses_api_agents
    check_legacy_relay_servers(config)


@pytest.mark.parametrize(
    "config",
    [
        "benchmarks/terminal_bench_2_1/terminus_2_legacy_agent.yaml",
        "benchmarks/terminal_bench_2_1/opencode_legacy_agent.yaml",
        "benchmarks/terminal_bench_2_1/inkling_small.yaml",
        "benchmarks/nemotron_3.5_super/eval_container_config.yaml",
        "benchmarks/nemotron_3.5_super/eval_container_config_with_staged.yaml",
    ],
)
def test_relay_recipes_still_compose_their_own_servers(config: str) -> None:
    """These include no Harbor-backed preset, so `--benchmark`/`--config` keep composing the resources server."""
    assert harbor_benchmark(ROOT / config) is None
