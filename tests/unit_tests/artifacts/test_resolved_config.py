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
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from omegaconf import OmegaConf

from nemo_gym.artifacts.resolved_config import write_resolved_config
from nemo_gym.config.secret_utils import MASKED_VALUE, hide_secrets_in_container
from nemo_gym.utils.path_utils import resolved_config_path_for


def test_resolved_config_path_for() -> None:
    assert resolved_config_path_for(Path("out/weather_rollouts.jsonl")) == Path(
        "out/weather_rollouts_resolved_config.yaml"
    )


def test_hide_secrets_in_container_masks_leaves_and_keeps_input() -> None:
    original = {
        "policy_api_key": "sk-1",
        "model": "m",
        "nested": [{"password": "p", "name": "n"}],
        "tokens": ["a", "b"],
    }
    masked = hide_secrets_in_container(original)
    assert masked == {
        "policy_api_key": MASKED_VALUE,
        "model": "m",
        "nested": [{"password": MASKED_VALUE, "name": "n"}],
        "tokens": [MASKED_VALUE, MASKED_VALUE],
    }
    assert original["policy_api_key"] == "sk-1"


def test_write_resolved_config_masks_secrets_and_keeps_interpolations(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("UNSET_ENV_FOR_TEST", raising=False)
    config = OmegaConf.create(
        {
            "policy_api_key": "${oc.env:UNSET_ENV_FOR_TEST}",
            "base": "x",
            "url": "http://${base}/v1",
            "agent": {"auth_token": "literal"},
        }
    )
    rollouts = tmp_path / "run" / "rollouts.jsonl"

    path = write_resolved_config(config, rollouts)

    assert path == tmp_path / "run" / "rollouts_resolved_config.yaml"
    assert yaml.safe_load(path.read_text()) == {
        "policy_api_key": MASKED_VALUE,
        "base": "x",
        "url": "http://${base}/v1",
        "agent": {"auth_token": MASKED_VALUE},
    }
    assert "literal" not in path.read_text()


def test_write_resolved_config_accepts_a_plain_dict(tmp_path: Path) -> None:
    config = {"policy_api_key": "sk-canary", "url": "http://${base}/v1", "base": "x"}  # pragma: allowlist secret

    path = write_resolved_config(config, tmp_path / "rollouts.jsonl")

    assert yaml.safe_load(path.read_text()) == {
        "policy_api_key": MASKED_VALUE,
        "url": "http://${base}/v1",
        "base": "x",
    }
    assert "sk-canary" not in path.read_text()


def test_write_resolved_config_overwrites_and_leaves_no_temp_files(tmp_path: Path) -> None:
    rollouts = tmp_path / "rollouts.jsonl"
    write_resolved_config(OmegaConf.create({"attempt": 1}), rollouts)
    path = write_resolved_config(OmegaConf.create({"attempt": 2}), rollouts)

    assert yaml.safe_load(path.read_text()) == {"attempt": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["rollouts_resolved_config.yaml"]


def test_hide_secrets_in_container_masks_every_header_value_and_keeps_header_names() -> None:
    original = {
        "openai_default_headers": {"X-Auth": "credential-canary", "Authorization": "Bearer another-canary"},
        "token_id_capture": {"enabled": True, "sink": "pkg:Sink"},
    }

    masked = hide_secrets_in_container(original)

    assert masked["openai_default_headers"] == {"X-Auth": MASKED_VALUE, "Authorization": MASKED_VALUE}
    assert masked["token_id_capture"] == {"enabled": True, "sink": "pkg:Sink"}
    assert original["openai_default_headers"]["X-Auth"] == "credential-canary"


def test_write_resolved_config_never_writes_header_credentials(tmp_path: Path) -> None:
    config = OmegaConf.create({"openai_default_headers": {"X-Auth": "credential-canary", "Api-Id": "another-canary"}})

    path = write_resolved_config(config, tmp_path / "rollouts.jsonl")

    text = path.read_text()
    assert "credential-canary" not in text and "another-canary" not in text
    assert yaml.safe_load(text) == {"openai_default_headers": {"X-Auth": MASKED_VALUE, "Api-Id": MASKED_VALUE}}


def test_no_serve_collection_saves_the_config_before_collecting(tmp_path: Path, monkeypatch) -> None:
    import nemo_gym.cli.eval as cli_eval
    import nemo_gym.rollouts.rollout_collection as rollout_collection
    import nemo_gym.telemetry.setup as telemetry_setup

    monkeypatch.setenv("NO_SERVE_BASE_FOR_TEST", "base")
    rollouts = tmp_path / "run.jsonl"
    attempt = {"n": 1}

    def global_config():
        return OmegaConf.create(
            {
                "input_jsonl_fpath": str(tmp_path / "tasks.jsonl"),
                "output_jsonl_fpath": str(rollouts),
                "disable_health_check": True,
                "policy_api_key": "sk-canary",
                "url": "${oc.env:NO_SERVE_BASE_FOR_TEST}/v1",
                "attempt": attempt["n"],
            }
        )

    seen: dict = {}

    class FakeHelper:
        async def run_from_config(self, config) -> None:
            seen["yaml"] = yaml.safe_load((tmp_path / "run_resolved_config.yaml").read_text())

    monkeypatch.setattr(cli_eval, "get_global_config_dict", global_config)
    monkeypatch.setattr(rollout_collection, "RolloutCollectionHelper", FakeHelper)
    monkeypatch.setattr(telemetry_setup, "init_telemetry", lambda **kwargs: None)
    monkeypatch.setattr(telemetry_setup, "shutdown_telemetry", lambda *args, **kwargs: None)

    cli_eval.collect_rollouts()
    assert seen["yaml"]["policy_api_key"] == MASKED_VALUE
    assert seen["yaml"]["url"] == "${oc.env:NO_SERVE_BASE_FOR_TEST}/v1"
    assert seen["yaml"]["attempt"] == 1

    attempt["n"] = 2
    cli_eval.collect_rollouts()
    assert seen["yaml"]["attempt"] == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run_resolved_config.yaml"]


@pytest.mark.parametrize("serve", [True, False])
def test_cli_saves_versions_from_the_deployment(tmp_path: Path, monkeypatch, serve: bool) -> None:
    import nemo_gym.cli.eval as cli
    import nemo_gym.rollouts.rollout_collection as collection
    from nemo_gym.telemetry import setup

    output = tmp_path / "run.jsonl"
    config = OmegaConf.create(
        {
            "output_jsonl_fpath": str(output),
            "split": "train",
            "reuse_existing_data_preparation": True,
            "disable_aggregation": True,
            "disable_health_check": True,
            "first": {"responses_api_agents": {"opencode_agent": {"opencode_version": "latest"}}},
        }
    )
    if not serve:
        config.input_jsonl_fpath = str(tmp_path / "tasks.jsonl")
        config.second = {"responses_api_agents": {"pi_agent": {"pi_version": "1.0.0"}}}
        config.stock = {
            "responses_api_agents": {
                "harness_agent": {
                    "agent": "hermes",
                    "agent_kwargs": {"hermes_version": "latest", "hermes_repo": "https://github.com/old/fork"},
                }
            }
        }
    deployed = OmegaConf.create(
        {
            "stock": {"responses_api_agents": {"harness_agent": {"agent": "hermes", "agent_kwargs": {}}}},
            "first": {"responses_api_agents": {"opencode_agent": {"opencode_version": "2.4.3"}}},
            "second": {
                "responses_api_agents": {
                    "harness_agent": {
                        "agent": "hermes",
                        "agent_kwargs": {
                            "hermes_repo": "https://github.com/example/hermes",
                            "hermes_version": "a" * 40,
                        },
                    }
                }
            },
        }
    )
    monkeypatch.setattr(cli, "get_global_config_dict", lambda: config)
    monkeypatch.setattr(collection, "get_global_config_dict", lambda: config)
    monkeypatch.setattr(cli, "_interrupt_on_sigterm", lambda: None)
    monkeypatch.setattr(
        collection.RolloutCollectionHelper,
        "setup_server_client",
        lambda *_: SimpleNamespace(global_config_dict=deployed),
    )

    # Stop at the first store operation, after the collector reads the head's actual deployment and before dispatch.
    class Collected(Exception):
        pass

    def stop(*args, **kwargs):
        raise Collected

    monkeypatch.setattr(collection, "_start_or_resume_store", stop)
    for name in ("configure_telemetry_env", "init_telemetry", "shutdown_telemetry"):
        monkeypatch.setattr(setup, name, lambda *args, **kwargs: None)
    if serve:
        prepared = output.with_suffix("") / "preprocessed_datasets" / "train.jsonl"
        prepared.parent.mkdir(parents=True)
        prepared.write_text("{}\n")
        monkeypatch.setattr(cli.GlobalConfigDictParser, "filter_for_server_instance_configs", lambda *args: [])
        monkeypatch.setattr(cli, "_validate_split_datasets_declared", lambda *args: None)
        # The real supervisor updates the global config in place before serving its YAML and starting its workers.
        supervisor = SimpleNamespace(start=lambda _: config.merge_with(deployed), shutdown=lambda: None)
        monkeypatch.setattr(cli, "ServerSupervisor", lambda: supervisor)
    with pytest.raises(Collected):
        (cli.e2e_rollout_collection if serve else cli.collect_rollouts)()
    saved = yaml.safe_load(resolved_config_path_for(output).read_text())
    assert saved["output_jsonl_fpath"] == str(output)
    assert saved["first"] == OmegaConf.to_container(deployed.first)
    assert saved["second"] == OmegaConf.to_container(deployed.second)
    assert saved["stock"] == OmegaConf.to_container(deployed.stock)


@pytest.mark.parametrize(
    ("adapter", "settings", "deployed_settings"),
    [
        ("terminus_2_agent", {"harbor_version": "latest"}, {"harbor_version": "0.1.9"}),
        ("nooa_agent", {"nooa_version": "latest", "harness_repo": "old"}, {"nooa_version": "a" * 40}),
        ("qwen_code_agent", {"qwen_version": "latest"}, {"qwen_code_version": "1.0.0"}),
    ],
)
def test_wrapper_artifact_uses_adapter_version_fields(tmp_path, adapter, settings, deployed_settings):
    from nemo_gym.artifacts.resolved_config import record_deployed_harness_versions

    def config(kwargs):
        return OmegaConf.create(
            {
                "server": {
                    "responses_api_agents": {
                        "anyswe_agent": {
                            "agent_server_module": f"responses_api_agents.{adapter}.app",
                            "agent_kwargs": kwargs,
                        }
                    }
                }
            }
        )

    output = tmp_path / "rollouts.jsonl"
    record_deployed_harness_versions(config(settings), config(deployed_settings), output)
    saved = yaml.safe_load(resolved_config_path_for(output).read_text())
    assert saved["server"]["responses_api_agents"]["anyswe_agent"]["agent_kwargs"] == deployed_settings


@pytest.mark.parametrize(
    ("wrapper", "requested_agent", "requested_id", "deployed_agent", "deployed_id"),
    [
        ("harness_exa_search", "deepagents", None, "mini_swe", None),
        ("harness_agent", "deepagents", "custom.one", "deepagents", "custom.two"),
        ("nemo_fabric_agent", None, "custom.one", None, "custom.two"),
    ],
)
def test_artifact_records_the_deployed_fabric_adapter(
    tmp_path, wrapper, requested_agent, requested_id, deployed_agent, deployed_id
):
    from nemo_gym.artifacts.resolved_config import record_deployed_harness_versions

    def config(agent, adapter_id, version, prompt):
        settings = {"nemo_fabric_version": version, "system_prompt": prompt}
        if adapter_id:
            settings["adapter_id"] = adapter_id
        server = {"agent": agent, "agent_kwargs": settings} if agent else settings
        return OmegaConf.create({"server": {"responses_api_agents": {wrapper: server}}})

    requested = config(requested_agent, requested_id, "latest", "requested prompt")
    deployed = config(deployed_agent, deployed_id, "1.0.0", "deployed prompt")
    output = tmp_path / "rollouts.jsonl"
    record_deployed_harness_versions(requested, deployed, output)
    saved = yaml.safe_load(resolved_config_path_for(output).read_text())
    assert saved["server"] == OmegaConf.to_container(deployed.server)
