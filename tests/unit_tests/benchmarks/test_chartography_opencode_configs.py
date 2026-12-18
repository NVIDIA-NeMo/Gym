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
"""Chartography's OpenCode config starts opencode_agent in a sandbox that the resources server lends, behind an
Environment Server, with the manifest's rows. pi.yaml runs the same rows with pi_agent in that sandbox."""

import hashlib
import json
from pathlib import Path, PurePosixPath
from unittest.mock import MagicMock

import pytest
import yaml
from omegaconf import OmegaConf

from environment_servers.single_agent_turn_legacy.app import (
    SingleAgentTurnLegacyEnvironmentServer,
    SingleAgentTurnLegacyEnvironmentServerConfig,
)
from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import ConfigMissingValuesError
from nemo_gym.config.global_config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.data.dataset_preparation import TrainDataProcessor, TrainDataProcessorConfig


ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = "benchmarks/chartography_opencode/config.yaml"
PI = "benchmarks/chartography_opencode/pi.yaml"
# The deployment names the Pi runtime of its sandbox image.
PI_RUNTIME = {
    "chartography_pi_agent": {"responses_api_agents": {"pi_agent": {"sandbox_runtime_dir": "/opt/pi-runtime"}}}
}
# The setting with the judge its header names, as `gym env start` and a training launch load it.
JUDGE_PAIRING = (
    "resources_servers/chartography/configs/chartography_opencode.yaml",
    "resources_servers/chartography/configs/judge_model_openai.yaml",
)
# The no-tools setting, whose grading the OpenCode setting repeats.
PLAIN = (
    "resources_servers/chartography/configs/chartography.yaml",
    "resources_servers/chartography/configs/judge_model_openai.yaml",
)


def resolve(*config_paths: str, **overrides: object) -> tuple[GlobalConfigDictParser, dict]:
    parser = GlobalConfigDictParser()
    config = parser.parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.merge(
                GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
                {"config_paths": [str(ROOT / path) for path in config_paths], **overrides},
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    return parser, config


def test_benchmark_config_routes_the_rows_through_an_agent_session():
    parser, config = resolve(BENCHMARK)
    started = {instance.name for instance in parser.filter_for_server_instance_configs(config)}
    assert started == {
        "policy_model",
        "judge_model",
        "chartography_opencode",
        "chartography_opencode_agent",
        "chartography_opencode_environment_server",
    }

    environment = config["chartography_opencode_environment_server"]["environment_servers"]
    pairing = environment["single_agent_turn_legacy"]
    assert pairing["resources_server"]["name"] == "chartography_opencode"
    assert pairing["agent_server"]["name"] == "chartography_opencode_agent"
    # OpenCode works with its own tools in the sandbox; the resources server grants none.
    assert list(pairing["resources_tool_transports"]) == []

    # The resources server grades as in the simple_agent setting, and lends each episode a sandbox that reaches
    # only the policy model.
    resources = config["chartography_opencode"]["resources_servers"]["chartography"]
    _, plain_config = resolve(*PLAIN)
    plain = plain_config["chartography"]["resources_servers"]["chartography"]
    for field in plain.keys() - {"description", "value", "host"}:
        assert resources[field] == plain[field], field
    assert "sandbox_provider" not in plain
    assert resources["sandbox_provider"] in config
    assert resources["sandbox_network_access"] == "model_only"
    assert resources["sandbox_model_server"]["name"] == "policy_model"

    # The agent borrows that sandbox, so it keeps the default network and starts no sandbox of its own.
    agent = config["chartography_opencode_agent"]["responses_api_agents"]["opencode_agent"]
    assert agent["resources_server"]["name"] == "chartography_opencode"
    assert "sandbox_provider" not in agent and "network_access" not in agent
    assert agent["thinking"] is True and agent["image_input"] is True
    assert agent["opencode_config"]["compaction"]["auto"] is False
    assert "agent" not in agent["opencode_config"]  # no step limit, so token capture can join every call
    assert {name for name, on in agent["opencode_config"]["tools"].items() if not on} == {
        "webfetch",
        "websearch",
        "task",
    }

    # The benchmark's rows replace the example rows, and match its manifest.
    manifest = yaml.safe_load((ROOT / "benchmarks/chartography_opencode/manifest.yaml").read_text())
    assert manifest["agent_server"] == "opencode_agent"
    datasets = [OmegaConf.to_container(dataset) for dataset in agent["datasets"]]
    assert [{k: v for k, v in d.items() if k in manifest["datasets"][0]} for d in datasets] == manifest["datasets"]


def test_only_the_policy_model_takes_a_launcher_s_host_address():
    """The lent sandbox may reach every port of the policy model's host, so no other server listens there.

    A server's own host wins over default_host, so the judge (it spends the judge's key for any caller), the agent
    (a request without a session runs OpenCode on the host) and the resources and Environment Servers of the
    OpenCode setting stay on loopback.
    """
    parser, config = resolve(BENCHMARK, default_host="10.1.2.3")
    hosts = {
        instance.name: instance.get_inner_run_server_config_dict()["host"]
        for instance in parser.filter_for_server_instance_configs(config)
    }
    assert hosts["policy_model"] == "10.1.2.3"
    assert {name: host for name, host in hosts.items() if name != "policy_model"} == dict.fromkeys(
        hosts.keys() - {"policy_model"}, "127.0.0.1"
    )


def test_the_judge_stays_on_loopback_with_the_setting_s_judge_config():
    """The judge spends its key for any caller, so it stays off the address the lent sandbox may reach."""
    parser, config = resolve(*JUDGE_PAIRING, default_host="10.1.2.3")
    judge = next(i for i in parser.filter_for_server_instance_configs(config) if i.name == "judge_model")
    assert judge.get_inner_run_server_config_dict()["host"] == "127.0.0.1"


def test_episodes_are_admitted_at_the_agent_s_rate_and_end_before_the_sandbox_expires():
    _, config = resolve(BENCHMARK)
    pairing = config["chartography_opencode_environment_server"]["environment_servers"]["single_agent_turn_legacy"]
    agent = config["chartography_opencode_agent"]["responses_api_agents"]["opencode_agent"]
    sandbox = config["chartography_opencode"]["resources_servers"]["chartography"]["sandbox_config"]
    # Each seed starts a sandbox, so admitting more episodes than OpenCode runs would leave sandboxes idle.
    assert pairing["max_concurrent_episodes"] == agent["concurrency"]
    # The episode covers the sandbox start and OpenCode's run, and ends before the sandbox's TTL.
    deadline = pairing["default_episode_timeout_seconds"]
    assert sandbox["ready_timeout_s"] + agent["timeout"] < deadline < sandbox["ttl_s"]


def test_the_agent_pins_the_opencode_build_of_the_shared_sandbox_image():
    """The sandbox image is visual_coding_opencode's, so the agent pins the same OpenCode binary and plugin
    dependencies at the same paths; the image's build checks the plugin archive against that digest."""
    _, ours = resolve(BENCHMARK)
    _, theirs = resolve("resources_servers/visual_coding_opencode/configs/visual_coding_opencode.yaml")
    agent = ours["chartography_opencode_agent"]["responses_api_agents"]["opencode_agent"]
    image_agent = theirs["visual_coding_opencode_agent"]["responses_api_agents"]["opencode_agent"]
    for field in (
        "opencode_version",
        "sandbox_executable_path",
        "sandbox_executable_sha256",
        "sandbox_plugin_dependencies_path",
        "sandbox_plugin_dependencies_sha256",
    ):
        assert agent[field] == image_agent[field], field
    resources = ours["chartography_opencode"]["resources_servers"]["chartography"]
    image_resources = theirs["visual_coding_opencode"]["resources_servers"]["visual_coding_opencode"]
    assert resources["sandbox_workdir"] == image_resources["sandbox_workdir"]  # the image's WORKDIR
    dockerfile = (ROOT / "resources_servers/visual_coding_opencode/sandbox_image/Dockerfile").read_text()
    # The build installs this OpenCode release, checks the binary against the pinned digest and copies the
    # plugin archive to the pinned path.
    assert f"/download/v{agent['opencode_version']}/" in dockerfile
    assert f"{agent['sandbox_executable_sha256']}  {agent['sandbox_executable_path']}" in dockerfile
    assert PurePosixPath(agent["sandbox_plugin_dependencies_path"]).name in dockerfile
    assert f"WORKDIR {resources['sandbox_workdir']}" in dockerfile


def test_only_the_opencode_setting_scores_unfinished_runs_zero():
    _, ours = resolve(BENCHMARK)
    _, plain = resolve(*PLAIN)
    assert ours["chartography_opencode"]["resources_servers"]["chartography"]["score_unfinished_as_zero"] is True
    assert "score_unfinished_as_zero" not in plain["chartography"]["resources_servers"]["chartography"]


def test_pi_config_needs_the_sandbox_image_s_pi_runtime():
    with pytest.raises(ConfigMissingValuesError, match="chartography_pi_agent.*sandbox_runtime_dir"):
        resolve(PI)


def test_pi_config_replaces_only_the_agent():
    parser, config = resolve(PI, default_host="10.1.2.3", **PI_RUNTIME)
    _, opencode = resolve(BENCHMARK, default_host="10.1.2.3")
    hosts = {
        instance.name: instance.get_inner_run_server_config_dict()["host"]
        for instance in parser.filter_for_server_instance_configs(config)
    }
    # No OpenCode agent starts, and only the policy model listens where the lent sandbox may reach.
    assert hosts == {
        "policy_model": "10.1.2.3",
        "judge_model": "127.0.0.1",
        "chartography_opencode": "127.0.0.1",
        "chartography_pi_agent": "127.0.0.1",
        "chartography_opencode_environment_server": "127.0.0.1",
    }

    # The resources server (sandbox, grading) and the judge are the OpenCode benchmark's.
    for name in ("chartography_opencode", "judge_model"):
        assert config[name] == opencode[name], name
    # So is the Environment Server, apart from the agent it runs.
    environment = "chartography_opencode_environment_server"
    pairing = config[environment]["environment_servers"]["single_agent_turn_legacy"]
    theirs = opencode[environment]["environment_servers"]["single_agent_turn_legacy"]
    assert pairing["agent_server"] == {"type": "responses_api_agents", "name": "chartography_pi_agent"}
    assert {k: v for k, v in pairing.items() if k != "agent_server"} == {
        k: v for k, v in theirs.items() if k != "agent_server"
    }

    # Pi runs the same rows and repeats under OpenCode's limits, in the sandbox the resources server lends.
    pi = config["chartography_pi_agent"]["responses_api_agents"]["pi_agent"]
    theirs = opencode["chartography_opencode_agent"]["responses_api_agents"]["opencode_agent"]
    for field in (
        "datasets",
        "resources_server",
        "concurrency",
        "timeout",
        "context_window",
        "max_output_tokens",
        "image_input",
    ):
        assert pi[field] == theirs[field], field
    assert pi["auto_compaction"] is False
    assert "sandbox_provider" not in pi and "network_access" not in pi
    assert pairing["max_concurrent_episodes"] == pi["concurrency"]


def _collate(config, rows: list[str], tmp_path: Path) -> list[dict]:
    """Write ``rows`` as the benchmark's prepared file and collate it as `gym eval run` does, refusing bad rows."""
    pi = config["chartography_pi_agent"]["responses_api_agents"]["pi_agent"]
    prepared = tmp_path / pi["datasets"][0]["jsonl_fpath"]
    prepared.parent.mkdir(parents=True, exist_ok=True)
    prepared.write_text("\n".join(rows) + "\n")
    processor = TrainDataProcessor()
    declaring = processor.load_and_validate_server_instance_configs(
        TrainDataProcessorConfig(
            output_dirpath=str(tmp_path / "out"), mode="train_preparation", should_download=False
        ),
        config,
    )
    assert [instance.name for instance in declaring] == ["chartography_pi_agent"]
    [collated] = processor._collate_samples_single_type(
        "benchmark", declaring, task_data_validation="error", output_dir=tmp_path / "out"
    )
    return [json.loads(line) for line in collated.read_text().splitlines()]


def test_prepared_rows_run_under_pi(tmp_path, monkeypatch):
    _, config = resolve(PI, **PI_RUNTIME)
    pi = config["chartography_pi_agent"]["responses_api_agents"]["pi_agent"]
    # The example rows are in the prepared format (the bare question, then the chart); they stand in for the file.
    examples = (ROOT / "resources_servers/chartography/data/example.jsonl").read_text().splitlines()
    monkeypatch.chdir(tmp_path)
    rows = _collate(config, examples, tmp_path)
    # Collation makes the protocol's ten runs of each task.
    assert len(rows) == len(examples) * pi["datasets"][0]["num_repeats"]

    # The rows are checked against the resources server's schema, so a row it cannot grade stops preparation.
    malformed = json.loads(examples[0])
    del malformed["verifier_metadata"]
    with pytest.raises(ValueError, match="task_data validation against the `chartography` schema"):
        _collate(config, [json.dumps(malformed)], tmp_path)

    name = "chartography_opencode_environment_server"
    pairing = OmegaConf.to_container(config[name]["environment_servers"]["single_agent_turn_legacy"], resolve=True)
    adapter = SingleAgentTurnLegacyEnvironmentServer(
        config=SingleAgentTurnLegacyEnvironmentServerConfig(
            name=name,
            host="localhost",
            port=1,
            entrypoint="app.py",
            resources_server=pairing["resources_server"],
            agent_server=pairing["agent_server"],
            tool_servers=[],
        ),
        server_client=MagicMock(spec=ServerClient),
    )
    for index, row in enumerate(rows):
        # Collation stamps the declaring instance; the Environment Server takes only rows of its own instances.
        assert row["task_source"] == "chartography_pi_agent"
        request = adapter._episode_request_from_row(row | {"_ng_task_index": index, "_ng_rollout_index": 0})
        assert request.task.task_id.taskset == "chartography_pi_agent"


TRAINING = (
    "resources_servers/chartography/configs/chartography_opencode_training.yaml",
    "resources_servers/chartography/configs/judge_model_openai.yaml",
)
# OpenCode 1.17.11's default.txt, the system prompt the OpenCode setting's model sees (its SHA-256 at revision
# 67aec2212010d67775c35e696d8b8b54902eb338), and the three sentences the training setting removes from it.
OPENCODE_DEFAULT_PROMPT_SHA256 = (
    "9346d9789d01249331e56b93d7836f183c7185fa817a4c85e990d695f29d46ca"  # pragma: allowlist secret
)
REMOVED = (
    " You MUST answer concisely with fewer than 4 lines (not including tool use or code generation), unless user asks"
    " for detail.",
    " One word answers are best.",
    "You MUST answer concisely with fewer than 4 lines of text (not including tool use or code generation), unless user"
    " asks for detail.\n\n",
)
LIBRARY_LINE = (
    "- The Python libraries in this sandbox are Pillow, NumPy, SciPy, OpenCV (cv2) and Matplotlib. No other library is"
    " installed, and none can be installed.\n"
)
CHART_LINE = "- The task's chart is saved at /workspace/chart.png. Open that path in your tools.\n"


def test_the_training_setting_grades_as_the_opencode_setting_and_changes_only_agent_controls():
    _, training = resolve(*TRAINING)
    _, base = resolve(*JUDGE_PAIRING)
    resources = dict(training["chartography_opencode"]["resources_servers"]["chartography"])
    # The one resources setting it adds writes the chart where the prompt says it is.
    assert resources.pop("sandbox_chart_path") == "/workspace/chart.png"
    assert resources == base["chartography_opencode"]["resources_servers"]["chartography"]
    agent = training["chartography_opencode_agent"]["responses_api_agents"]["opencode_agent"]
    base_agent = base["chartography_opencode_agent"]["responses_api_agents"]["opencode_agent"]
    assert set(agent.keys()) - set(base_agent.keys()) == {
        "system_prompt",
        "system_prompt_mode",
        "report_agent_sandbox_oom",
        "raise_oom_score_adj",
    }
    for field in base_agent.keys():
        assert agent[field] == base_agent[field], field
    assert agent["system_prompt_mode"] == "replace"
    assert CHART_LINE.strip() in agent["system_prompt"]


def test_the_training_prompt_is_opencode_s_default_without_the_length_caps():
    """Only the answer-length caps are removed and the library and chart lines added, so the prompt stays the one the
    model saw."""
    _, training = resolve(*TRAINING)
    prompt = training["chartography_opencode_agent"]["responses_api_agents"]["opencode_agent"]["system_prompt"]
    assert all(sentence not in prompt for sentence in REMOVED)
    restored = prompt.replace(LIBRARY_LINE + CHART_LINE, "", 1)
    anchor = "Here are some examples to demonstrate appropriate verbosity:"
    restored = restored.replace(
        "Answer the user's question directly, without elaboration, explanation, or details. Avoid",
        "Answer the user's question directly, without elaboration, explanation, or details." + REMOVED[1] + " Avoid",
        1,
    ).replace(
        "command line interface. Answer the user's", "command line interface." + REMOVED[0] + " Answer the user's", 1
    )
    restored = restored.replace("IMPORTANT: Before you begin work", REMOVED[2] + "IMPORTANT: Before you begin work", 1)
    assert anchor in restored
    assert hashlib.sha256(restored.encode()).hexdigest() == OPENCODE_DEFAULT_PROMPT_SHA256


def test_the_training_prompt_names_the_libraries_of_the_sandbox_image():
    dockerfile = (ROOT / "resources_servers/visual_coding_opencode/sandbox_image/Dockerfile").read_text()
    for package in ("pillow", "numpy", "scipy", "opencv-python-headless", "matplotlib"):
        assert f'"{package}==' in dockerfile, package
    assert dockerfile.count("==") == 5  # no other pinned Python package that the prompt leaves out
