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
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest
import requests
from omegaconf import DictConfig, OmegaConf
from pytest import MonkeyPatch

import nemo_gym.cli.eval as cli_eval
import nemo_gym.client.server_client
import nemo_gym.config.global_config
import nemo_gym.server_runtime.base_server
from nemo_gym import NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, PARENT_DIR
from nemo_gym.cli.eval import _validate_prepared_split_file_exists, _validate_split_datasets_declared
from nemo_gym.cli.main import main
from nemo_gym.config.config_types import ConfigError, ResponsesAPIAgentServerInstanceConfig
from nemo_gym.config.global_config import NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME
from nemo_gym.data.tasks.harbor.prepare import AgentSelection


def _make_agent_instance_config(name: str, dataset_specs: list) -> ResponsesAPIAgentServerInstanceConfig:
    server_type_config_dict = {
        "responses_api_agents": {
            "simple_agent": {
                "host": "127.0.0.1",
                "port": 12345,
                "entrypoint": "app.py",
                "datasets": [
                    {
                        "name": d["name"],
                        "type": d["type"],
                        "jsonl_fpath": d.get("jsonl_fpath", f"path/{d['name']}.jsonl"),
                        "license": None if d["type"] == "example" else "Apache 2.0",
                    }
                    for d in dataset_specs
                ],
                "resources_server": {
                    "type": "resources_servers",
                    "name": f"{name}_resources_server",
                },
                "model_server": {
                    "type": "responses_api_models",
                    "name": "policy_model",
                },
            }
        }
    }
    return ResponsesAPIAgentServerInstanceConfig(
        name=name,
        server_type_config_dict=DictConfig(server_type_config_dict),
        responses_api_agents=server_type_config_dict["responses_api_agents"],
    )


class TestValidateSplitDatasetsDeclared:
    def test_passes_when_a_dataset_of_the_split_type_is_declared(self) -> None:
        configs = [_make_agent_instance_config("my_agent", [{"name": "train_data", "type": "train"}])]
        _validate_split_datasets_declared("train", configs)

    def test_fails_fast_when_only_example_data_is_declared(self) -> None:
        configs = [
            _make_agent_instance_config(
                "example_agent",
                [{"name": "example", "type": "example", "jsonl_fpath": "resources_servers/x/data/example.jsonl"}],
            )
        ]
        with pytest.raises(ConfigError) as exc_info:
            _validate_split_datasets_declared("train", configs)
        message = str(exc_info.value)
        # The error must name the requested split, list what is declared, and give the
        # copy-pasteable --no-serve recipe for the example file.
        assert "No dataset of type `train`" in message
        assert "example_agent: example (type: example)" in message
        assert "--no-serve --input resources_servers/x/data/example.jsonl" in message

    def test_fails_when_no_datasets_are_declared_at_all(self) -> None:
        configs = [_make_agent_instance_config("bare_agent", [])]
        with pytest.raises(ConfigError, match=r"- \(none\)"):
            _validate_split_datasets_declared("validation", configs)

    def test_mismatched_split_lists_declared_types(self) -> None:
        configs = [_make_agent_instance_config("val_agent", [{"name": "val_data", "type": "validation"}])]
        with pytest.raises(ConfigError, match=r"val_agent: val_data \(type: validation\)"):
            _validate_split_datasets_declared("train", configs)


class TestValidatePreparedSplitFileExists:
    def test_passes_when_the_file_exists(self, tmp_path: Path) -> None:
        fpath = tmp_path / "train.jsonl"
        fpath.write_text("{}\n")
        _validate_prepared_split_file_exists(fpath, "train", tmp_path)

    def test_fails_with_the_split_and_the_files_actually_prepared(self, tmp_path: Path) -> None:
        (tmp_path / "validation.jsonl").write_text("{}\n")
        with pytest.raises(ConfigError, match=r"split `train`.*\['validation.jsonl'\]"):
            _validate_prepared_split_file_exists(tmp_path / "train.jsonl", "train", tmp_path)

    def test_fails_with_none_when_the_output_dir_is_missing(self, tmp_path: Path) -> None:
        missing_dir = tmp_path / "does_not_exist"
        with pytest.raises(ConfigError, match=r"none"):
            _validate_prepared_split_file_exists(missing_dir / "train.jsonl", "train", missing_dir)


def test_aggregate_cli_exits_nonzero_after_saving_failed_agent_entry(tmp_path: Path) -> None:
    """A single-agent HTTP 500 must fail the real CLI process after saving error details."""
    shard = tmp_path / "shard.jsonl"
    shard.write_text(
        json.dumps({"agent_ref": {"name": "agent_a"}, "_ng_task_index": 0, "_ng_rollout_index": 0, "reward": 1.0})
        + "\n"
    )
    output = tmp_path / "rollouts.jsonl"
    script = dedent("""\
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, patch

        from aiohttp import ClientResponseError
        from omegaconf import OmegaConf
        from nemo_gym.cli.main import main
        from nemo_gym.rollouts import RolloutCollectionHelper

        error = ClientResponseError(
            request_info=SimpleNamespace(real_url="http://agent/aggregate_metrics"),
            history=(), status=500, message="aggregation unavailable",
        )
        client = SimpleNamespace(
            post=AsyncMock(side_effect=error),
            global_config_dict=OmegaConf.create({
                "agent_a": {"responses_api_agents": {"impl": {}}},
                "environment": {"environment_servers": {"legacy_agent": {"agent_server": {"name": "agent_a"}}}},
            }),
        )
        with patch.object(RolloutCollectionHelper, "setup_server_client", return_value=client):
            main()
        """)

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "eval",
            "aggregate",
            "--input",
            str(shard),
            "--output",
            str(output),
            "--no-health-check",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert "Aggregation failed for agents: agent_a" in completed.stdout + completed.stderr
    metrics = json.loads((tmp_path / "rollouts_aggregate_metrics.json").read_text())
    assert metrics[0]["aggregation_error"]["http_status"] == 500
    assert json.loads(output.read_text()) == json.loads(shard.read_text())


class TestEvalRunNoServeWithoutHeadServer:
    """`gym eval run --no-serve` collects against servers that are already running, so nothing listening
    on the head server port is the user's most likely mistake (#2687). Driven through the real `main()`
    so the whole path is exercised: the config is parsed, the rows are materialized, and the head server
    fetch is the only thing faked (it refuses the connection, exactly as a closed port does)."""

    def _arrange_no_serve_run_against_a_closed_port(self, tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
        input_path = tmp_path / "input.jsonl"
        input_path.write_text(json.dumps({"responses_create_params": {"input": "hi"}}) + "\n")
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "gym",
                "eval",
                "run",
                "--no-serve",
                "--agent",
                "simple_agent",
                "-i",
                str(input_path),
                "-o",
                str(tmp_path / "out.jsonl"),
            ],
        )
        # Deterministic config: env.yaml is read from the first of NEMO_GYM_EXTRA_ROOTS, cwd, and the install
        # root that has one, and a set NEMO_GYM_CONFIG_DICT skips parsing (and the head server fetch) entirely.
        # So clear both, shadow any developer env.yaml with an empty one in cwd, and force a fresh parse.
        monkeypatch.delenv(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, raising=False)
        monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)
        (tmp_path / "env.yaml").write_text("")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(nemo_gym.config.global_config, "_GLOBAL_CONFIG_DICT", None)
        # Rich soft-wraps at 80 columns when stdout is not a TTY, which would split the message mid-sentence.
        monkeypatch.setenv("COLUMNS", "1000")

        # `requests.exceptions.ConnectionError` is what `ServerClient.load_from_global_config` catches; it is
        # unrelated to the builtin `ConnectionError`, which would sail straight through.
        def refuse(*args, **kwargs):
            raise requests.exceptions.ConnectionError("[Errno 61] Connection refused")

        monkeypatch.setattr(nemo_gym.client.server_client.requests, "get", refuse)

    def test_exits_one_with_a_single_error_line_and_no_traceback(
        self, tmp_path: Path, monkeypatch: MonkeyPatch, capsys
    ) -> None:
        self._arrange_no_serve_run_against_a_closed_port(tmp_path, monkeypatch)

        with pytest.raises(SystemExit) as exit_info:
            main()

        assert exit_info.value.code == 1
        captured = capsys.readouterr()
        assert "Error: Could not connect to the head server at http://127.0.0.1:11000." in captured.out
        assert "Start it with: `gym env start`." in captured.out
        assert "Traceback" not in captured.out + captured.err
        assert "ValueError" not in captured.out + captured.err


@pytest.mark.parametrize("retryable, expected_exit", [(1, 75), (0, 76)])
@pytest.mark.parametrize("require_complete", [False, True])
def test_collect_rollouts_preserves_incomplete_exit_and_shuts_down_telemetry(
    tmp_path, monkeypatch, retryable, expected_exit, require_complete
):
    from nemo_gym.rollouts.rollout_collection import RolloutCollectionHelper
    from nemo_gym.rollouts.rollout_records import coverage_path_for
    from nemo_gym.telemetry import setup

    output = tmp_path / "output.jsonl"
    config = DictConfig(
        {"input_jsonl_fpath": "input.jsonl", "output_jsonl_fpath": str(output), "require_complete": require_complete}
    )
    monkeypatch.setattr(cli_eval, "get_global_config_dict", lambda: config)
    events = []
    monkeypatch.setattr(setup, "configure_telemetry_env", lambda config: events.append("configure"))
    monkeypatch.setattr(setup, "init_telemetry", lambda **kwargs: events.append("init"))
    monkeypatch.setattr(setup, "shutdown_telemetry", lambda: events.append("shutdown"))

    async def collect(self, config):
        events.append("collect")
        coverage_path_for(output).write_text(
            json.dumps(
                {
                    "complete": False,
                    "expected": 1,
                    "successful": 0,
                    "retryable": retryable,
                    "outcomes_recorded": 1,
                }
            )
        )

    monkeypatch.setattr(RolloutCollectionHelper, "run_from_config", collect)
    if require_complete:
        with pytest.raises(SystemExit) as error:
            cli_eval.collect_rollouts()
        assert error.value.code == expected_exit
    else:
        cli_eval.collect_rollouts()
    assert events == ["configure", "init", "collect", "shutdown"]


@pytest.mark.parametrize("fails", [False, True])
def test_aggregate_rollouts_sets_up_telemetry_before_aggregating_and_shuts_it_down(monkeypatch, fails):
    from nemo_gym.rollouts.rollout_collection import RolloutAggregationHelper
    from nemo_gym.telemetry import setup

    config = DictConfig({"input_glob": "shards/*.jsonl", "output_jsonl_fpath": "merged.jsonl"})
    monkeypatch.setattr(cli_eval, "get_global_config_dict", lambda: config)
    events = []
    monkeypatch.setattr(setup, "configure_telemetry_env", lambda config: events.append("configure"))
    monkeypatch.setattr(setup, "init_telemetry", lambda **kwargs: events.append(("init", kwargs)))
    monkeypatch.setattr(setup, "shutdown_telemetry", lambda: events.append("shutdown"))

    async def aggregate(self, config):
        events.append("aggregate")
        if fails:
            raise RuntimeError("aggregation failed")

    monkeypatch.setattr(RolloutAggregationHelper, "run_from_config", aggregate)
    if fails:
        with pytest.raises(RuntimeError):
            cli_eval.aggregate_rollouts()
    else:
        cli_eval.aggregate_rollouts()

    # Set up before the run summary is recorded, and shut down on every path so gauges are flushed.
    assert events == [
        "configure",
        ("init", {"server_name": "driver", "server_type": "driver"}),
        "aggregate",
        "shutdown",
    ]


_REFUSED_LIMIT = (
    "HTTP 400: litellm.BadRequestError: AzureException BadRequestError - max_tokens is too large: 131072. This model "
    "supports at most 32768 completion tokens, whereas you provided 131072."
)


@pytest.mark.parametrize(
    ("kind", "message", "has_output_limit", "hinted"),
    [
        ("model_request_rejected", _REFUSED_LIMIT, True, True),
        (
            "model_request_rejected",
            "max_tokens: 64001 > 64000, which is the maximum allowed number of output tokens for claude-opus-4-1",
            True,
            True,
        ),
        ("model_request_rejected", "max_tokens=131072 cannot be greater than max_model_len=32768", True, True),
        # The harness has no limit of its own, so the flag would be refused.
        ("model_request_rejected", _REFUSED_LIMIT, False, False),
        # A parameter the model does not take, or another invalid setting, is no limit to lower.
        (
            "model_request_rejected",
            "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
            True,
            False,
        ),
        (
            "model_request_rejected",
            "Unsupported value: 'temperature' does not support 0.2 with this model.",
            True,
            False,
        ),
        # A graded request error is the model's own result.
        ("model_request_error", _REFUSED_LIMIT, True, False),
    ],
    ids=["openai", "anthropic", "vllm", "no-limit-setting", "unsupported-parameter", "other-setting", "other-kind"],
)
def test_output_limit_hint_names_the_flag_only_for_a_refused_limit_the_harness_can_lower(
    kind, message, has_output_limit, hinted
):
    agent = AgentSelection(Path("agent.yaml"), "agent", "agent", has_output_limit=has_output_limit)
    refused = {"status": "failed", "failure_kind": kind, "failure": {"message": message}}
    summary = {"tasks": [refused, refused | {"failure_kind": None}, {"status": "result", "failure_kind": None}]}

    hint = cli_eval._output_limit_hint(summary, agent)

    if hinted:
        assert hint == (
            "1 rollout(s) were not graded: the model endpoint refused the harness's output-token limit as above the "
            "model's cap (model_request_rejected). Run again with a lower limit: --max-output-tokens <n>."
        )
    else:
        assert hint is None


@pytest.mark.parametrize(
    "model_type",
    [
        "azure_openai_model",
        "base_model",
        "inference_provider",
        "litellm_model",
        "local_vllm_model",
        "openai_model",
        "switchyard_model",
        "vllm_model",
    ],
)
def test_policy_model_name_is_read_from_every_kind_of_model_server(model_type):
    config = OmegaConf.load(PARENT_DIR / "responses_api_models" / model_type / "configs" / f"{model_type}.yaml")
    config.policy_model_name = "org/some-model"

    assert cli_eval._policy_model_name(config) == "org/some-model"


def test_policy_model_name_is_the_one_the_server_sends_when_its_config_names_the_model_literally():
    config = OmegaConf.create(
        {
            "policy_model_name": "from-env-yaml",
            "policy_model": {"responses_api_models": {"openai_model": {"openai_model": "from-the-server-config"}}},
            "judge_model": {"responses_api_models": {"openai_model": {"openai_model": "judge"}}},
        }
    )

    assert cli_eval._policy_model_name(config) == "from-the-server-config"


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"policy_model": None},
        {"judge_model": {"responses_api_models": {"openai_model": {"openai_model": "judge"}}}},
        {"policy_model": {"responses_api_models": {"custom_model": {"entrypoint": "app.py"}}}},
    ],
    ids=["no-servers", "unset", "judge-only", "server-names-no-model"],
)
def test_policy_model_name_is_none_when_the_config_names_no_policy_model(config):
    assert cli_eval._policy_model_name(OmegaConf.create(config)) is None


def test_policy_model_name_leaves_out_credentials_in_a_url():
    server = {"model": "https://user:secret@models.example/checkpoint?token=secret"}  # pragma: allowlist secret
    config = OmegaConf.create({"policy_model": {"responses_api_models": {"vllm_model": server}}})

    assert cli_eval._policy_model_name(config) == "https://models.example/checkpoint"
