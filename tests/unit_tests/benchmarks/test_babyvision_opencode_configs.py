# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BabyVision's configs start opencode_agent in a sandbox that the resources server lends, behind an Environment Server,
with the manifest's rows. pi.yaml runs the same rows with pi_agent in that sandbox."""

import json
from pathlib import Path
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
from nemo_gym.core.responses_api_types import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.data.dataset_preparation import TrainDataProcessor, TrainDataProcessorConfig
from responses_api_agents.pi_agent.app import PiAgent, PiAgentConfig


ROOT = Path(__file__).resolve().parents[3]
OPENCODE = "benchmarks/babyvision_opencode/config.yaml"
PI = "benchmarks/babyvision_opencode/pi.yaml"
# The deployment names the Pi runtime of its sandbox image.
PI_RUNTIME = {
    "visual_coding_pi_agent": {"responses_api_agents": {"pi_agent": {"sandbox_runtime_dir": "/opt/pi-runtime"}}}
}


def resolve(config_path: str, **overrides: object) -> tuple[GlobalConfigDictParser, dict]:
    parser = GlobalConfigDictParser()
    config = parser.parse(
        GlobalConfigDictParserConfig(
            initial_global_config_dict=OmegaConf.merge(
                GlobalConfigDictParserConfig.NO_MODEL_GLOBAL_CONFIG_DICT,
                {"config_paths": [str(ROOT / config_path)], **overrides},
            ),
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            offline=True,
        )
    )
    return parser, config


@pytest.mark.parametrize("benchmark", ["babyvision_opencode", "babyvision_opencode_question_only"])
def test_benchmark_config_routes_the_rows_through_an_agent_session(benchmark):
    parser, config = resolve(f"benchmarks/{benchmark}/config.yaml")
    started = {instance.name for instance in parser.filter_for_server_instance_configs(config)}
    assert started == {
        "policy_model",
        "visual_coding_opencode",
        "visual_coding_opencode_judge_model",
        "visual_coding_opencode_agent",
        "visual_coding_opencode_environment_server",
    }

    environment = config["visual_coding_opencode_environment_server"]["environment_servers"]
    pairing = environment["single_agent_turn_legacy"]
    assert pairing["resources_server"]["name"] == "visual_coding_opencode"
    assert pairing["agent_server"]["name"] == "visual_coding_opencode_agent"

    # The resources server lends each episode a sandbox that reaches only the policy model.
    resources = config["visual_coding_opencode"]["resources_servers"]["visual_coding_opencode"]
    assert resources["sandbox_provider"] in config
    assert resources["sandbox_network_access"] == "model_only"
    assert resources["sandbox_model_server"]["name"] == "policy_model"
    assert resources["sandbox_config"]["resources"] == {"cpu": 2, "memory_mib": 8192}

    # The agent borrows that sandbox, so it keeps the default network and starts no sandbox of its own.
    agent = config["visual_coding_opencode_agent"]["responses_api_agents"]["opencode_agent"]
    assert "sandbox_provider" not in agent and "network_access" not in agent
    assert agent["opencode_config"]["compaction"]["auto"] is False
    assert "agent" not in agent["opencode_config"]  # no step limit, so token capture can join every call

    # The benchmark's rows replace the example rows, and match its manifest.
    manifest = yaml.safe_load((ROOT / "benchmarks" / benchmark / "manifest.yaml").read_text())
    assert manifest["agent_server"] == "opencode_agent"
    # A manifest mirrors the dataset declaration without prepare_dependencies, which only preparation reads.
    mirrored = [OmegaConf.to_container(dataset) for dataset in agent["datasets"]]
    assert [{k: v for k, v in dataset.items() if k != "prepare_dependencies"} for dataset in mirrored] == manifest[
        "datasets"
    ]


def test_only_the_policy_model_takes_a_launcher_s_host_address():
    """The lent sandbox may reach every port of the policy model's host, so no other server listens there.

    NeMo RL sets default_host to the node's address. A server's own host wins over it, so the judge (it spends the
    judge's key for any caller), the agent (a request without a session runs OpenCode on the host) and the resources
    and Environment Servers stay on loopback.
    """
    parser, config = resolve("benchmarks/babyvision_opencode/config.yaml", default_host="10.1.2.3")
    hosts = {
        instance.name: instance.get_inner_run_server_config_dict()["host"]
        for instance in parser.filter_for_server_instance_configs(config)
    }
    assert hosts == {
        "policy_model": "10.1.2.3",
        "visual_coding_opencode": "127.0.0.1",
        "visual_coding_opencode_judge_model": "127.0.0.1",
        "visual_coding_opencode_agent": "127.0.0.1",
        "visual_coding_opencode_environment_server": "127.0.0.1",
    }


def test_episodes_are_admitted_at_the_agent_s_rate_and_end_before_the_sandbox_expires():
    _, config = resolve("benchmarks/babyvision_opencode/config.yaml")
    pairing = config["visual_coding_opencode_environment_server"]["environment_servers"]["single_agent_turn_legacy"]
    agent = config["visual_coding_opencode_agent"]["responses_api_agents"]["opencode_agent"]
    sandbox = config["visual_coding_opencode"]["resources_servers"]["visual_coding_opencode"]["sandbox_config"]
    # Each seed starts a sandbox, so admitting more episodes than OpenCode runs would leave sandboxes idle.
    assert pairing["max_concurrent_episodes"] == agent["concurrency"]
    # The episode covers the sandbox start and OpenCode's run, and ends before the sandbox's TTL.
    deadline = pairing["default_episode_timeout_seconds"]
    assert sandbox["ready_timeout_s"] + agent["timeout"] < deadline < sandbox["ttl_s"]


def test_the_sandbox_image_carries_the_pinned_plugin_dependencies():
    """The image carries OpenCode's plugin dependencies (from agentic_if's lockfile) and binary, each to its pin."""
    _, config = resolve("resources_servers/visual_coding_opencode/configs/visual_coding_opencode.yaml")
    agent = config["visual_coding_opencode_agent"]["responses_api_agents"]["opencode_agent"]
    image = ROOT / "resources_servers" / "visual_coding_opencode" / "sandbox_image"
    for name in ("package.json", "package-lock.json"):
        assert (image / "opencode" / name).read_bytes() == (
            ROOT / "benchmarks/agentic_if/opencode" / name
        ).read_bytes()
    dockerfile = (image / "Dockerfile").read_text()
    archive = agent["sandbox_plugin_dependencies_path"]
    assert f"COPY --from=plugin-archive /{Path(archive).name} {Path(archive).parent}/" in dockerfile
    # The build checks the archive against the pin, so the image and the config cannot drift apart.
    assert f"{agent['sandbox_plugin_dependencies_sha256']}  /{Path(archive).name}" in dockerfile
    # The same holds for the OpenCode binary: the build downloads the pinned version and checks it against the pin.
    assert f"/download/v{agent['opencode_version']}/" in dockerfile
    assert f"{agent['sandbox_executable_sha256']}  {agent['sandbox_executable_path']}" in dockerfile


def test_pi_config_needs_the_sandbox_image_s_pi_runtime():
    with pytest.raises(ConfigMissingValuesError, match="visual_coding_pi_agent.*sandbox_runtime_dir"):
        resolve(PI)


def test_pi_config_replaces_only_the_agent():
    parser, config = resolve(PI, default_host="10.1.2.3", **PI_RUNTIME)
    _, opencode = resolve(OPENCODE, default_host="10.1.2.3")
    hosts = {
        instance.name: instance.get_inner_run_server_config_dict()["host"]
        for instance in parser.filter_for_server_instance_configs(config)
    }
    # No OpenCode agent starts, and only the policy model listens where the lent sandbox may reach.
    assert hosts == {
        "policy_model": "10.1.2.3",
        "visual_coding_opencode": "127.0.0.1",
        "visual_coding_opencode_judge_model": "127.0.0.1",
        "visual_coding_pi_agent": "127.0.0.1",
        "visual_coding_opencode_environment_server": "127.0.0.1",
    }

    # The resources server (sandbox, grading) and the judge are the OpenCode benchmark's.
    for name in ("visual_coding_opencode", "visual_coding_opencode_judge_model"):
        assert config[name] == opencode[name], name
    # So is the Environment Server, apart from the agent it runs.
    environment = "visual_coding_opencode_environment_server"
    pairing = config[environment]["environment_servers"]["single_agent_turn_legacy"]
    theirs = opencode[environment]["environment_servers"]["single_agent_turn_legacy"]
    assert pairing["agent_server"] == {"type": "responses_api_agents", "name": "visual_coding_pi_agent"}
    assert {k: v for k, v in pairing.items() if k != "agent_server"} == {
        k: v for k, v in theirs.items() if k != "agent_server"
    }

    # Pi runs the same rows under OpenCode's limits, in the sandbox the resources server lends.
    pi = config["visual_coding_pi_agent"]["responses_api_agents"]["pi_agent"]
    theirs = opencode["visual_coding_opencode_agent"]["responses_api_agents"]["opencode_agent"]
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
    pi = config["visual_coding_pi_agent"]["responses_api_agents"]["pi_agent"]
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
    assert [instance.name for instance in declaring] == ["visual_coding_pi_agent"]
    [collated] = processor._collate_samples_single_type(
        "benchmark", declaring, task_data_validation="error", output_dir=tmp_path / "out"
    )
    return [json.loads(line) for line in collated.read_text().splitlines()]


def test_prepared_rows_run_under_pi(tmp_path, monkeypatch):
    _, config = resolve(PI, **PI_RUNTIME)
    pi = config["visual_coding_pi_agent"]["responses_api_agents"]["pi_agent"]
    # The example rows that are BabyVision tasks in prepare.py's format stand in for the prepared file.
    examples = (ROOT / "resources_servers/visual_coding_opencode/data/example.jsonl").read_text().splitlines()[-2:]
    monkeypatch.chdir(tmp_path)
    rows = _collate(config, examples, tmp_path)
    assert len(rows) == len(examples) * pi["datasets"][0]["num_repeats"]

    # The rows are checked against the resources server's schema, so a row it cannot grade stops preparation.
    malformed = json.loads(examples[0])
    del malformed["expected_answer"]
    with pytest.raises(ValueError, match="task_data validation against the `visual_coding_opencode` schema"):
        _collate(config, [json.dumps(malformed)], tmp_path)

    name = "visual_coding_opencode_environment_server"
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
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = config
    agent = PiAgent(
        config=PiAgentConfig(name="visual_coding_pi_agent", **OmegaConf.to_container(pi, resolve=True)),
        server_client=client,
    )
    for index, row in enumerate(rows):
        # Collation stamps the declaring instance; the Environment Server takes only rows of its own instances.
        assert row["task_source"] == "visual_coding_pi_agent"
        request = adapter._episode_request_from_row(row | {"_ng_task_index": index, "_ng_rollout_index": 0})
        assert request.task.task_id.taskset == "visual_coding_pi_agent"
        # Pi's own request validation takes the row's request.
        body = NeMoGymResponseCreateParamsNonStreaming.model_validate(row["responses_create_params"])
        _, media = agent._validate_request(body)
        # The row's image, which the agent writes into the sandbox and attaches.
        assert len(media) == 1
