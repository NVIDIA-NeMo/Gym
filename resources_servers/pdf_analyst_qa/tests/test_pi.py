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

import json
from pathlib import Path

import pytest
from fastapi import HTTPException
from omegaconf import DictConfig, OmegaConf

from environment_servers.single_agent_turn_legacy.app import (
    SingleAgentTurnLegacyEnvironmentServer,
    SingleAgentTurnLegacyEnvironmentServerConfig,
)
from nemo_gym.client import ServerClient
from nemo_gym.config import (
    BaseServerConfig,
    GlobalConfigDictParser,
    GlobalConfigDictParserConfig,
    get_first_server_config_dict,
)
from nemo_gym.core import ModelCallSampling
from nemo_gym.data import TrainDataProcessor
from nemo_gym.data.dataset_preparation import TrainDataProcessorConfig
from responses_api_agents.pi_agent.app import PiAgent, PiAgentConfig


AGENT = "pdf_analyst_qa_pi_agent"
ENVIRONMENT = "pdf_analyst_qa_environment_server"
ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_ROWS = ROOT / "resources_servers/pdf_analyst_qa/data/example/gym_input.jsonl"
RESOURCES = "pdf_analyst_qa_resources_server"


def _parse(monkeypatch, overrides: dict | None = None) -> DictConfig:
    monkeypatch.setenv("PDF_ANALYST_QA_DOCUMENT_IMAGE", "example@sha256:" + "a" * 64)
    monkeypatch.setenv("OPENSANDBOX_DOMAIN", "sandbox.example")
    monkeypatch.setenv("OPENSANDBOX_API_KEY", "fixture-key")
    monkeypatch.setattr("nemo_gym.config.global_config.gethostbyname", lambda _: "192.0.2.20")
    monkeypatch.setattr("nemo_gym.config.global_config._find_open_port_using_range", lambda *args, **kwargs: 12345)
    return GlobalConfigDictParser().parse(
        GlobalConfigDictParserConfig(
            skip_load_from_cli=True,
            skip_load_from_dotenv=True,
            initial_global_config_dict=OmegaConf.create(
                {
                    "config_paths": [str(ROOT / "environments/pdf_analyst_qa/pi_example.yaml")],
                    "policy_base_url": "http://unused.invalid/v1",
                    "policy_api_key": "unused",
                    "policy_model_name": "test-model",
                }
                | (overrides or {})
            ),
        )
    )


@pytest.fixture
def config(monkeypatch) -> DictConfig:
    return _parse(monkeypatch)


def _settings(config: DictConfig, name: str) -> dict:
    return OmegaConf.to_container(get_first_server_config_dict(config, name), resolve=True) | {"name": name}


def test_pi_replaces_opencode_under_the_same_limits(config):
    parser = GlobalConfigDictParser()
    assert {instance.name for instance in parser.filter_for_server_instance_configs(config)} == {
        AGENT,
        ENVIRONMENT,
        RESOURCES,
        "policy_model",
    }
    opencode = OmegaConf.load(ROOT / "environments/pdf_analyst_qa/config.yaml").pdf_analyst_qa_agent
    opencode = opencode.responses_api_agents.opencode_agent
    pi = PiAgentConfig.model_validate(_settings(config, AGENT))
    for limit in ("context_window", "max_output_tokens", "image_input", "network_access"):
        assert getattr(pi, limit) == opencode[limit], limit
    assert pi.auto_compaction is opencode.opencode_config.compaction.auto is False
    resources = get_first_server_config_dict(config, RESOURCES)
    assert pi.timeout == resources.rollout_timeout_s == config.pdf_analyst_qa_agent_timeout_s
    assert "pi_agent" in resources.allowed_agents
    # The sandbox reaches only the model server, so Pi runs from the image's runtime instead of downloading one.
    assert pi.sandbox_runtime_dir == "/opt/cli/pi-runtime"
    environment = SingleAgentTurnLegacyEnvironmentServerConfig.model_validate(_settings(config, ENVIRONMENT))
    assert (environment.agent_server.name, environment.resources_server.name) == (AGENT, RESOURCES)
    assert environment.max_concurrent_episodes == pi.concurrency
    assert pi.host == environment.host == resources.host == "127.0.0.1"


def test_control_servers_stay_on_loopback_under_a_default_host(monkeypatch):
    config = _parse(monkeypatch, {"default_host": "192.0.2.30"})
    assert get_first_server_config_dict(config, "policy_model").host == "192.0.2.30"
    for name in (AGENT, ENVIRONMENT, RESOURCES):
        assert get_first_server_config_dict(config, name).host == "127.0.0.1", name


def test_training_row_reaches_pi_with_sampling_beside_the_task(config, tmp_path):
    declaring = [
        instance
        for instance in GlobalConfigDictParser().filter_for_server_instance_configs(config)
        if instance.datasets
    ]
    [collated] = TrainDataProcessor()._collate_samples_single_type("example", declaring, output_dir=tmp_path)
    [row] = [json.loads(line) for line in collated.read_text().splitlines()]
    assert row["task_source"] == AGENT

    # A training framework sends its sampling values beside the task; the Environment Server carries them to the
    # model calls, and the request Pi receives is the task's own.
    sampling = {"temperature": 1.0, "top_p": 0.9, "max_output_tokens": 8192}
    client = ServerClient(head_server_config=BaseServerConfig(host="127.0.0.1", port=0), global_config_dict=config)
    adapter = SingleAgentTurnLegacyEnvironmentServer(
        config=SingleAgentTurnLegacyEnvironmentServerConfig.model_validate(_settings(config, ENVIRONMENT)),
        server_client=client,
    )
    request = adapter._episode_request_from_row(
        row | {"_ng_model_sampling": sampling, "_ng_task_index": 0, "_ng_rollout_index": 0}
    )
    assert adapter.applies_model_sampling and request.model_sampling == ModelCallSampling(**sampling)

    agent = PiAgent(config=PiAgentConfig.model_validate(_settings(config, AGENT)), server_client=client)
    # What the Environment Server activates the agent with.
    body = request.task.task_input.responses_create_params
    validated, media = agent._validate_request(body)
    prompt, _ = agent._conversation_input(validated)
    assert prompt == row["responses_create_params"]["input"][-1]["content"] and media == []
    # Unlike OpenCode here, Pi refuses sampling values written into the task's request.
    for field, value in sampling.items():
        with pytest.raises(HTTPException) as refused:
            agent._validate_request(body.model_copy(update={field: value}))
        assert refused.value.status_code == 422


def test_preparation_checks_rows_against_the_resources_server_schema(monkeypatch, tmp_path):
    # pi.yaml's Pi agent names the resources server, as the OpenCode agent does, so preparation checks the rows of
    # a dataset YAML that includes it against that server's task schema instead of taking them unchecked.
    [row] = [json.loads(line) for line in EXAMPLE_ROWS.read_text().splitlines()]
    del row["documents"]
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps(row) + "\n")
    dataset = {"name": "example", "type": "example", "jsonl_fpath": str(rows)}
    config = _parse(
        monkeypatch,
        {
            "config_paths": [str(ROOT / "environments/pdf_analyst_qa/pi.yaml")],
            "pdf_analyst_qa_document_prefix": "custom-dataset",
            AGENT: {"responses_api_agents": {"pi_agent": {"datasets": [dataset]}}},
        },
    )
    processor = TrainDataProcessor()
    settings = TrainDataProcessorConfig(output_dirpath=str(tmp_path / "out"), mode="example_validation")
    in_scope = processor.load_and_validate_server_instance_configs(settings, config)
    with pytest.raises(ValueError, match="against the `pdf_analyst_qa` schema"):
        processor._collate_samples_single_type(
            "example",
            in_scope,
            task_data_validation=settings.effective_task_data_validation,
            output_dir=tmp_path / "prepared",
        )


def test_training_harness_prompt_and_step_limit():
    settings = OmegaConf.load(ROOT / "environments/pdf_analyst_qa/config.yaml")
    agent = settings.pdf_analyst_qa_agent.responses_api_agents.opencode_agent
    assert agent.opencode_config.agent.build.steps == 60
    assert "`pdftotext`" in agent.system_prompt and "`pdftoppm`" in agent.system_prompt
    assert "`-png`" in agent.system_prompt
