# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import re
import shutil
from pathlib import Path
from unittest.mock import MagicMock, mock_open

from omegaconf import OmegaConf
from pydantic import ValidationError
from pytest import MonkeyPatch, mark, raises, warns

import nemo_gym.config.global_config
import nemo_gym.data.dataset_preparation
from nemo_gym import _resolve_under_cwd_or_install
from nemo_gym.config.config_types import (
    DatasetConfig,
    ResourcesServerInstanceConfig,
    ResponsesAPIAgentServerInstanceConfig,
)
from nemo_gym.config.global_config import DictConfig, GlobalConfigDictParser
from nemo_gym.data.dataset_preparation import (
    AvgMinMax,
    CategoricalMetrics,
    DatasetMetrics,
    DatasetValidatorState,
    StringMetrics,
    TrainDataProcessor,
    TrainDataProcessorConfig,
    compute_sample_metrics,
    validate_backend_credentials,
)


def load_example_multi_step_test_global_config_dict() -> DictConfig:
    return GlobalConfigDictParser().parse_no_environment(
        initial_global_config_dict=DictConfig(
            {
                "config_paths": [
                    "resources_servers/example_multi_step/configs/example_multi_step.yaml",
                    "responses_api_models/openai_model/configs/openai_model.yaml",
                ],
                # For policy_model
                "policy_base_url": "",
                "policy_api_key": "",
                "policy_model_name": "",
            }
        ),
    )


def _make_agent_instance_config(name: str, dataset_specs: list) -> "ResponsesAPIAgentServerInstanceConfig":
    """Build an in-memory ResponsesAPIAgentServerInstanceConfig with the given datasets."""

    def _default_license(dataset_type: str) -> str | None:
        return None if dataset_type == "example" else "Apache 2.0"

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
                        "num_repeats": d.get("num_repeats", 1),
                        "gitlab_identifier": d.get("gitlab_identifier"),
                        "license": d.get("license", _default_license(d["type"])),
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


class TestLoadAndValidateServerInstanceConfigs:
    @mark.parametrize("interpolated", [False, True], ids=["literal-path", "interpolated-path"])
    @mark.parametrize(
        "source_settings",
        [
            {
                "source": {
                    "type": "gitlab",
                    "dataset_name": "example_multi_step",
                    "version": "0.0.1",
                    "artifact_fpath": "train.jsonl",
                }
            },
            {
                "source": {
                    "type": "huggingface",
                    "repo_id": "nvidia/example_multi_step",
                    "artifact_fpath": "train.jsonl",
                }
            },
            {
                "gitlab_identifier": {
                    "dataset_name": "example_multi_step",
                    "version": "0.0.1",
                    "artifact_fpath": "train.jsonl",
                }
            },
            {"huggingface_identifier": {"repo_id": "nvidia/example_multi_step", "artifact_fpath": "train.jsonl"}},
            {
                "gitlab_identifier": {
                    "dataset_name": "example_multi_step",
                    "version": "0.0.1",
                    "artifact_fpath": "train.jsonl",
                },
                "huggingface_identifier": {"repo_id": "nvidia/example_multi_step", "artifact_fpath": "train.jsonl"},
            },
        ],
        ids=["gitlab-source", "huggingface-source", "gitlab-identifier", "huggingface-identifier", "fallback-pair"],
    )
    def test_dataset_path_resolution_preserves_source_metadata(
        self, source_settings: dict[str, dict[str, str]], interpolated: bool
    ) -> None:
        repo = Path(__file__).resolve().parents[3]
        config = OmegaConf.load(repo / "resources_servers/example_multi_step/configs/example_multi_step.yaml")
        datasets = config.example_multi_step_simple_agent.responses_api_agents.simple_agent.datasets
        original = OmegaConf.to_container(datasets[0], resolve=False)
        original.pop("source")
        original.update(source_settings)
        expected = DatasetConfig.model_validate(original)
        datasets[0] = original
        del datasets[1:]
        config.selected_train_input = "selected-train.jsonl"
        if interpolated:
            datasets[0].jsonl_fpath = "${selected_train_input}"
        before = OmegaConf.to_container(config, resolve=False)

        owners = TrainDataProcessor().load_and_validate_server_instance_configs(
            TrainDataProcessorConfig(output_dirpath="", mode="train_preparation"), config
        )

        assert len(owners) == 1 and owners[0].name == "example_multi_step_simple_agent"
        assert len(owners[0].datasets) == 1
        actual = owners[0].datasets[0]
        assert actual.jsonl_fpath == ("selected-train.jsonl" if interpolated else expected.jsonl_fpath)
        assert actual.model_dump(exclude={"jsonl_fpath"}) == expected.model_dump(exclude={"jsonl_fpath"})
        assert OmegaConf.to_container(config, resolve=False) == before

    @mark.parametrize("unused_value", ["${undefined_key}", "${oc.env:LAB_TEST_UNSET_VARIABLE}"])
    def test_resolves_dataset_paths_without_resolving_all_server_fields(
        self, unused_value: str, monkeypatch: MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LAB_TEST_UNSET_VARIABLE", raising=False)
        global_config_dict = DictConfig(
            {
                "selected_input": "selected.jsonl",
                "selected_prepare_script": "benchmarks/example/prepare.py",
                "selected_prepare_project": "resources_servers/example",
                "selected_prompt_config": "prompts/custom.yaml",
                "agent": {
                    "responses_api_agents": {
                        "simple_agent": {
                            "host": "127.0.0.1",
                            "port": 12345,
                            "entrypoint": "app.py",
                            "runtime_only_setting": "${runtime_only_value}",
                            "datasets": [
                                {
                                    "name": "benchmark",
                                    "type": "benchmark",
                                    "jsonl_fpath": "${selected_input}",
                                    "prompt_config": "${selected_prompt_config}",
                                    "prepare_script": "${selected_prepare_script}",
                                    "prepare_project": "${selected_prepare_project}",
                                    "num_repeats": 1,
                                }
                            ],
                            "resources_server": {
                                "type": "resources_servers",
                                "name": "resources",
                            },
                            "model_server": {
                                "type": "responses_api_models",
                                "name": "policy_model",
                            },
                        }
                    }
                },
            }
        )

        datasets = global_config_dict.agent.responses_api_agents.simple_agent.datasets
        datasets[0].unused_extra = unused_value
        datasets.append({"name": "unused", "type": "example", "jsonl_fpath": unused_value})

        result = TrainDataProcessor().load_and_validate_server_instance_configs(
            config=TrainDataProcessorConfig(output_dirpath="", mode="train_preparation"),
            global_config_dict=global_config_dict,
        )

        dataset = result[0].datasets[0]
        assert dataset.jsonl_fpath == Path("selected.jsonl")
        assert dataset.prepare_script == Path("benchmarks/example/prepare.py")
        assert dataset.prepare_project == Path("resources_servers/example")
        assert dataset.prompt_config == Path("prompts/custom.yaml")
        assert result[0].get_inner_run_server_config().model_extra["runtime_only_setting"] == "${runtime_only_value}"

    def test_unresolved_selected_path_names_dataset(self) -> None:
        repo = Path(__file__).resolve().parents[3]
        config = OmegaConf.load(repo / "resources_servers/example_multi_step/configs/example_multi_step.yaml")
        datasets = config.example_multi_step_simple_agent.responses_api_agents.simple_agent.datasets
        del datasets[1:]
        datasets[0].name = "broken_train"
        datasets[0].jsonl_fpath = "${undefined_key}"

        with raises(ValueError, match="Could not resolve paths for dataset 'broken_train'"):
            TrainDataProcessor().load_and_validate_server_instance_configs(
                TrainDataProcessorConfig(output_dirpath="", mode="train_preparation"), config
            )

    def test_prepared_dataset_path_resolves_before_loading(self, tmp_path: Path) -> None:
        prepared = tmp_path / "prepared.jsonl"
        prepared.write_text("{}\n")
        instance = _make_agent_instance_config(
            "prepared_agent",
            [{"name": "prepared", "type": "benchmark", "jsonl_fpath": "${paths.prepared}"}],
        )
        global_config = DictConfig(
            {
                "paths": {"prepared": str(prepared)},
                "prepared_agent": OmegaConf.to_container(instance.server_type_config_dict),
            }
        )
        config = TrainDataProcessorConfig(
            output_dirpath=str(tmp_path / "collated"), mode="train_preparation", should_download=False
        )
        processor = TrainDataProcessor()
        instances = processor.load_and_validate_server_instance_configs(config, global_config)
        assert Path(instances[0].datasets[0].jsonl_fpath) == prepared
        processor.load_datasets(config, instances)

    def test_load_and_validate_server_instance_configs_sanity(self, monkeypatch: MonkeyPatch) -> None:
        # Fix the port returned
        find_open_port_mock = MagicMock()
        find_open_port_mock.return_value = 12345
        monkeypatch.setattr(nemo_gym.config.global_config, "_find_open_port_using_range", find_open_port_mock)

        config = TrainDataProcessorConfig(
            output_dirpath="",
            mode="example_validation",
            should_download=False,
        )
        processor = TrainDataProcessor()
        actual_agent_configs_with_data = processor.load_and_validate_server_instance_configs(
            config=config,
            global_config_dict=load_example_multi_step_test_global_config_dict(),
        )

        expected_agent_configs_with_data_dict = [
            {
                "name": "example_multi_step_simple_agent",
                "responses_api_agents": {
                    "simple_agent": {
                        "host": "127.0.0.1",
                        "port": 12345,
                        "entrypoint": "app.py",
                        "num_workers": None,
                        "uvicorn_reuse_port": None,
                        "datasets": [
                            {
                                "name": "example",
                                "type": "example",
                                "jsonl_fpath": "resources_servers/example_multi_step/data/example.jsonl",
                                "taskset": None,
                                "num_repeats": 1,
                                "source": None,
                                "gitlab_identifier": None,
                                "huggingface_identifier": None,
                                "license": None,
                            }
                        ],
                        "resources_server": {
                            "type": "resources_servers",
                            "name": "example_multi_step_resources_server",
                        },
                        "model_server": {
                            "type": "responses_api_models",
                            "name": "policy_model",
                        },
                    }
                },
            }
        ]
        actual_agent_configs_with_data_dict = [
            c.model_dump(mode="json", warnings="none") for c in actual_agent_configs_with_data
        ]
        assert expected_agent_configs_with_data_dict == actual_agent_configs_with_data_dict

    def test_load_and_validate_server_instance_configs_filters_out_of_scope_datasets(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """The returned list must (a) drop agents whose datasets are all out
        of scope for the mode, and (b) restrict mixed agents to their
        in-scope datasets only."""
        agent_in_scope_only = _make_agent_instance_config("agent_in_scope_only", [{"name": "ex", "type": "example"}])
        agent_out_of_scope_only = _make_agent_instance_config(
            "agent_out_of_scope_only", [{"name": "train", "type": "train"}]
        )
        agent_mixed = _make_agent_instance_config(
            "agent_mixed",
            [
                {"name": "ex", "type": "example"},
                {"name": "train", "type": "train"},
            ],
        )

        monkeypatch.setattr(
            GlobalConfigDictParser,
            "filter_for_server_instance_configs",
            lambda self, _global_config_dict: [
                agent_in_scope_only,
                agent_out_of_scope_only,
                agent_mixed,
            ],
        )

        config = TrainDataProcessorConfig(
            output_dirpath="",
            mode="example_validation",
            should_download=False,
        )
        processor = TrainDataProcessor()
        result = processor.load_and_validate_server_instance_configs(
            config=config,
            global_config_dict=DictConfig({}),
        )

        result_names = [c.name for c in result]
        assert result_names == ["agent_in_scope_only", "agent_mixed"], result_names

        result_datasets = {c.name: [(d.name, d.type) for d in c.datasets] for c in result}
        assert result_datasets == {
            "agent_in_scope_only": [("ex", "example")],
            "agent_mixed": [("ex", "example")],
        }


class TestLoadDatasets:
    def test_load_datasets_sanity(self) -> None:
        config = TrainDataProcessorConfig(
            output_dirpath="",
            mode="example_validation",
            should_download=False,
        )
        processor = TrainDataProcessor()

        server_type_config_dict = {
            "responses_api_agents": {
                "simple_agent": {
                    "host": "127.0.0.1",
                    "port": 12345,
                    "entrypoint": "app.py",
                    "datasets": [
                        {
                            "name": "example",
                            "type": "example",
                            "jsonl_fpath": "resources_servers/example_multi_step/data/example.jsonl",
                            "num_repeats": 1,
                            "gitlab_identifier": None,
                            "license": None,
                        }
                    ],
                    "resources_server": {
                        "type": "resources_servers",
                        "name": "example_multi_step_resources_server",
                    },
                    "model_server": {
                        "type": "responses_api_models",
                        "name": "policy_model",
                    },
                }
            }
        }
        processor.load_datasets(
            config=config,
            server_instance_configs=[
                ResponsesAPIAgentServerInstanceConfig(
                    name="example_multi_step_simple_agent",
                    server_type_config_dict=DictConfig(server_type_config_dict),
                    responses_api_agents=server_type_config_dict["responses_api_agents"],
                ),
            ],
        )

    def test_load_datasets_missing_example_dataset_raises_AssertionError(self) -> None:
        config = TrainDataProcessorConfig(
            output_dirpath="",
            mode="example_validation",
            should_download=False,
        )
        processor = TrainDataProcessor()

        server_type_config_dict = {
            "responses_api_agents": {
                "simple_agent": {
                    "host": "127.0.0.1",
                    "port": 12345,
                    "entrypoint": "app.py",
                    "datasets": [
                        {
                            "name": "example",
                            "type": "example",
                            "jsonl_fpath": "resources_servers/example_multi_step/data/example_missing.jsonl",
                            "num_repeats": 1,
                            "gitlab_identifier": None,
                            "license": None,
                        }
                    ],
                    "resources_server": {
                        "type": "resources_servers",
                        "name": "example_multi_step_resources_server",
                    },
                    "model_server": {
                        "type": "responses_api_models",
                        "name": "policy_model",
                    },
                }
            }
        }
        with raises(
            AssertionError,
            match="You must provide the above missing example jsonl files!",
        ):
            processor.load_datasets(
                config=config,
                server_instance_configs=[
                    ResponsesAPIAgentServerInstanceConfig(
                        name="example_multi_step_simple_agent",
                        server_type_config_dict=DictConfig(server_type_config_dict),
                        responses_api_agents=server_type_config_dict["responses_api_agents"],
                    ),
                ],
            )

    def test_load_datasets_missing_train_dataset_shouldnt_download_raises_AssertionError(
        self,
    ) -> None:
        config = TrainDataProcessorConfig(
            output_dirpath="",
            mode="train_preparation",
            should_download=False,
        )
        processor = TrainDataProcessor()

        server_type_config_dict = {
            "responses_api_agents": {
                "simple_agent": {
                    "host": "127.0.0.1",
                    "port": 12345,
                    "entrypoint": "app.py",
                    "datasets": [
                        {
                            "name": "train",
                            "type": "train",
                            "jsonl_fpath": "some/nonexiststent/path",
                            "gitlab_identifier": {
                                "dataset_name": "example_multi_step",
                                "version": "0.0.1",
                                "artifact_fpath": "train.jsonl",
                            },
                            "license": "Apache 2.0",
                        }
                    ],
                    "resources_server": {
                        "type": "resources_servers",
                        "name": "example_multi_step_resources_server",
                    },
                    "model_server": {
                        "type": "responses_api_models",
                        "name": "policy_model",
                    },
                }
            }
        }
        with raises(
            AssertionError,
            match="Missing local datasets. You must provide local datasets since download is disabled.",
        ):
            processor.load_datasets(
                config=config,
                server_instance_configs=[
                    ResponsesAPIAgentServerInstanceConfig(
                        name="example_multi_step_simple_agent",
                        server_type_config_dict=DictConfig(server_type_config_dict),
                        responses_api_agents=server_type_config_dict["responses_api_agents"],
                    ),
                ],
            )

    def test_load_datasets_missing_credentials(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(nemo_gym.data.dataset_preparation, "get_global_config_dict", lambda: DictConfig({}))

        config = TrainDataProcessorConfig(
            output_dirpath="",
            mode="train_preparation",
            should_download=True,
        )
        processor = TrainDataProcessor()

        server_type_config_dict = {
            "responses_api_agents": {
                "simple_agent": {
                    "host": "127.0.0.1",
                    "port": 12345,
                    "entrypoint": "app.py",
                    "datasets": [
                        {
                            "name": "train",
                            "type": "train",
                            "jsonl_fpath": "some/nonexistent/path.jsonl",
                            "num_repeats": 1,
                            "gitlab_identifier": {
                                "dataset_name": "example_multi_step",
                                "version": "0.0.1",
                                "artifact_fpath": "train.jsonl",
                            },
                            "license": "Apache 2.0",
                        }
                    ],
                    "resources_server": {
                        "type": "resources_servers",
                        "name": "example_multi_step_resources_server",
                    },
                    "model_server": {
                        "type": "responses_api_models",
                        "name": "policy_model",
                    },
                }
            }
        }

        with raises(AssertionError, match="GitLab backend selected but missing credentials"):
            processor.load_datasets(
                config=config,
                server_instance_configs=[
                    ResponsesAPIAgentServerInstanceConfig(
                        name="example_multi_step_simple_agent",
                        server_type_config_dict=DictConfig(server_type_config_dict),
                        responses_api_agents=server_type_config_dict["responses_api_agents"],
                    ),
                ],
            )

    def test_missing_prepared_dataset_reports_configured_prepare_command(
        self, tmp_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        config_path = tmp_path / "environment.yaml"
        nested_config_path = tmp_path / "resources.yaml"
        server_type_config_dict = {
            "responses_api_agents": {
                "simple_agent": {
                    "host": "127.0.0.1",
                    "port": 12345,
                    "entrypoint": "app.py",
                    "datasets": [
                        {
                            "name": "prepared_validation",
                            "type": "validation",
                            "jsonl_fpath": str(tmp_path / "missing.jsonl"),
                            "prepare_script": str(tmp_path / "prepare.py"),
                            "license": "Apache 2.0",
                        }
                    ],
                }
            }
        }
        config_path.write_text(
            f"""environment:
  responses_api_agents:
    simple_agent:
      datasets:
        - name: prepared_validation
          type: validation
          jsonl_fpath: {tmp_path / "missing.jsonl"}
          prepare_script: {tmp_path / "prepare.py"}
"""
        )
        nested_config_path.write_text("resources: {}\n")
        monkeypatch.setattr(
            nemo_gym.data.dataset_preparation,
            "get_global_config_dict",
            lambda: DictConfig({"config_paths": [str(config_path), str(nested_config_path)]}),
        )

        with raises(
            ValueError,
            match=rf"gym eval prepare --config {re.escape(str(config_path))}",
        ):
            TrainDataProcessor().load_datasets(
                config=TrainDataProcessorConfig(output_dirpath="", mode="train_preparation", should_download=True),
                server_instance_configs=[
                    ResponsesAPIAgentServerInstanceConfig(
                        name="prepared_validation_agent",
                        server_type_config_dict=DictConfig(server_type_config_dict),
                        responses_api_agents=server_type_config_dict["responses_api_agents"],
                    )
                ],
            )

    def test_validate_backend_credentials_missing(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(
            nemo_gym.data.dataset_preparation,
            "get_global_config_dict",
            lambda: DictConfig({}),
        )

        is_valid, error_msg = validate_backend_credentials("gitlab")
        assert not is_valid
        assert "GitLab backend selected but missing credentials" in error_msg
        assert "mlflow_tracking_uri" in error_msg
        assert "mlflow_tracking_token" in error_msg

        is_valid, error_msg = validate_backend_credentials("huggingface")
        assert not is_valid
        assert "HuggingFace backend selected but missing credentials" in error_msg
        assert "hf_token" in error_msg

    def test_validate_backend_credentials_valid(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(
            nemo_gym.data.dataset_preparation,
            "get_global_config_dict",
            lambda: DictConfig(
                {
                    "mlflow_tracking_uri": "https://example.com",
                    "mlflow_tracking_token": "token123",
                }
            ),
        )

        is_valid, error_msg = validate_backend_credentials("gitlab")
        assert is_valid is True
        assert error_msg == ""


class TestValidateSamplesAndAggregateMetrics:
    def test_validate_samples_and_aggregate_metrics_sanity(self, monkeypatch: MonkeyPatch) -> None:
        mock_write_file = mock_open()
        write_filenames = []

        original_open = open

        def custom_open(filename, mode="r"):
            if mode == "w":
                write_filenames.append(filename)
                return mock_write_file()

            return original_open(filename, mode)

        monkeypatch.setattr("builtins.open", custom_open)

        processor = TrainDataProcessor()

        server_type_config_dict = {
            "responses_api_agents": {
                "simple_agent": {
                    "host": "127.0.0.1",
                    "port": 12345,
                    "entrypoint": "app.py",
                    "datasets": [
                        {
                            "name": "example",
                            "type": "example",
                            "jsonl_fpath": "resources_servers/example_multi_step/data/example.jsonl",
                            "num_repeats": 1,
                            "gitlab_identifier": None,
                            "license": None,
                        }
                    ],
                    "resources_server": {
                        "type": "resources_servers",
                        "name": "example_multi_step_resources_server",
                    },
                    "model_server": {
                        "type": "responses_api_models",
                        "name": "policy_model",
                    },
                }
            }
        }
        actual_dataset_type_to_aggregate_metrics = processor.validate_samples_and_aggregate_metrics(
            server_instance_configs=[
                ResponsesAPIAgentServerInstanceConfig(
                    name="example_multi_step_simple_agent",
                    server_type_config_dict=DictConfig(server_type_config_dict),
                    responses_api_agents=server_type_config_dict["responses_api_agents"],
                ),
            ],
            overwrite_metrics_conflicts=False,
        )

        expected_dataset_type_to_aggregate_metrics = {
            "example": DatasetMetrics(
                is_aggregated=False,
                number_of_examples=5,
                number_of_tools=AvgMinMax(
                    is_aggregated=False,
                    total=5,
                    average=0,
                    min=2.0,
                    max=2.0,
                    stddev=0,
                ),
                json_dumped_number_of_words=AvgMinMax(
                    is_aggregated=False,
                    total=5,
                    average=0,
                    min=1499.0,
                    max=1509.0,
                    stddev=0,
                ),
                number_of_turns=AvgMinMax(
                    is_aggregated=False,
                    total=5,
                    average=0,
                    min=1.0,
                    max=1.0,
                    stddev=0,
                ),
                temperature=AvgMinMax(
                    is_aggregated=False,
                    total=0,
                    average=0,
                    min=float("inf"),
                    max=float("-inf"),
                    stddev=0,
                ),
                id=AvgMinMax(
                    is_aggregated=True,
                    total=5,
                    average=2.0,
                    min=0.0,
                    max=4.0,
                    stddev=1.58,
                ),
                expected_synonym_values=AvgMinMax(
                    is_aggregated=True,
                    total=10,
                    average=559.0,
                    min=407.0,
                    max=711.0,
                    stddev=160.22,
                ),
                minefield_label_value=AvgMinMax(
                    is_aggregated=True,
                    total=5,
                    average=299.0,
                    min=299.0,
                    max=299.0,
                    stddev=0.0,
                ),
                expected_synonyms=StringMetrics(unique_count=2, total_count=10),
                minefield_label=StringMetrics(unique_count=1, total_count=5),
            )
        }
        assert (
            expected_dataset_type_to_aggregate_metrics.get("example").model_dump()
            == actual_dataset_type_to_aggregate_metrics.get("example").model_dump()
        )

        # The sidecar already exists on disk and matches the freshly computed metrics, so the
        # (previously unconditional) rewrite is now skipped -- no metrics file is written.
        assert write_filenames == []

    def test_validate_samples_and_aggregate_metrics_skips_rewrite_when_sidecar_matches(self, tmp_path: Path) -> None:
        """An up-to-date metrics sidecar must not be rewritten.

        Rewriting a sidecar that already matches the freshly computed metrics is redundant, and when the
        dataset lives in a shared, read-only directory the redundant ``open(..., "w")`` raises
        ``PermissionError`` for any user who does not own the pre-staged file. This reproduces that setup
        by making the sidecar read-only between the two passes.
        """
        processor = TrainDataProcessor()

        # Copy the bundled example dataset into a writable temp dir so we can toggle its permissions
        # without touching the repo. The dataset is the same one exercised by the sanity test, so its
        # metrics aggregate cleanly.
        source_fpath = _resolve_under_cwd_or_install("resources_servers/example_multi_step/data/example.jsonl")
        data_fpath = tmp_path / "example.jsonl"
        shutil.copyfile(source_fpath, data_fpath)
        metrics_fpath = data_fpath.with_name(f"{data_fpath.stem}_metrics.json")

        server_type_config_dict = {
            "responses_api_agents": {
                "simple_agent": {
                    "host": "127.0.0.1",
                    "port": 12345,
                    "entrypoint": "app.py",
                    "datasets": [
                        {
                            "name": "example",
                            "type": "example",
                            "jsonl_fpath": str(data_fpath),
                            "num_repeats": 1,
                            "gitlab_identifier": None,
                            "license": None,
                        }
                    ],
                    "resources_server": {"type": "resources_servers", "name": "test_resources_server"},
                    "model_server": {"type": "responses_api_models", "name": "policy_model"},
                }
            }
        }
        server_config = ResponsesAPIAgentServerInstanceConfig(
            name="test_agent",
            server_type_config_dict=DictConfig(server_type_config_dict),
            responses_api_agents=server_type_config_dict["responses_api_agents"],
        )

        # First pass creates the sidecar next to the dataset.
        processor.validate_samples_and_aggregate_metrics([server_config], overwrite_metrics_conflicts=False)
        assert metrics_fpath.exists()
        original_bytes = metrics_fpath.read_bytes()

        # Make the sidecar read-only, mimicking a shared dataset dir owned by another user. The old
        # unconditional rewrite raised PermissionError here; the second pass must instead be a no-op.
        metrics_fpath.chmod(0o444)
        try:
            processor.validate_samples_and_aggregate_metrics([server_config], overwrite_metrics_conflicts=False)
        finally:
            metrics_fpath.chmod(0o644)

        assert metrics_fpath.read_bytes() == original_bytes

    def test_validate_samples_and_aggregate_metrics_conflict_raises_ValueError(self, monkeypatch: MonkeyPatch) -> None:
        mock_write_file = mock_open()
        write_filenames = []

        original_open = open

        def custom_open(filename, mode="r"):
            if mode == "w":
                write_filenames.append(filename)
                return mock_write_file()

            if Path(filename) == _resolve_under_cwd_or_install(
                "resources_servers/example_multi_step/data/example.jsonl"
            ):
                return original_open(filename, mode)
            elif filename == Path("resources_servers/example_multi_step/data/example_metrics.json"):
                with original_open(filename, mode) as f:
                    read_data = json.loads(f.read())

                read_data["some extra field to cause a conflict"] = "lmao"
                return mock_open(read_data=json.dumps(read_data))()
            else:
                raise NotImplementedError

        monkeypatch.setattr("builtins.open", custom_open)

        processor = TrainDataProcessor()

        server_type_config_dict = {
            "responses_api_agents": {
                "simple_agent": {
                    "host": "127.0.0.1",
                    "port": 12345,
                    "entrypoint": "app.py",
                    "datasets": [
                        {
                            "name": "example",
                            "type": "example",
                            "jsonl_fpath": "resources_servers/example_multi_step/data/example.jsonl",
                            "num_repeats": 1,
                            "gitlab_identifier": None,
                            "license": None,
                        }
                    ],
                    "resources_server": {
                        "type": "resources_servers",
                        "name": "example_multi_step_resources_server",
                    },
                    "model_server": {
                        "type": "responses_api_models",
                        "name": "policy_model",
                    },
                }
            }
        }
        with raises(
            ValueError,
            match="Found conflicting aggregate metrics that need to be corrected:",
        ):
            processor.validate_samples_and_aggregate_metrics(
                server_instance_configs=[
                    ResponsesAPIAgentServerInstanceConfig(
                        name="example_multi_step_simple_agent",
                        server_type_config_dict=DictConfig(server_type_config_dict),
                        responses_api_agents=server_type_config_dict["responses_api_agents"],
                    ),
                ],
                overwrite_metrics_conflicts=False,
            )

        assert write_filenames == [Path("resources_servers/example_multi_step/data/example_metrics_conflict.json")]

    def test_validate_samples_and_aggregate_metrics_single_sample(self) -> None:
        processor = TrainDataProcessor()

        state = DatasetValidatorState()
        processor._validate_samples_and_aggregate_metrics_single_sample(
            state=state,
            sample_idx=12345,
            sample_dict_str="some non json str",
        )
        assert state.offending_example_idxs == [12345]

        state = DatasetValidatorState()
        processor._validate_samples_and_aggregate_metrics_single_sample(
            state=state,
            sample_idx=12345,
            sample_dict_str='{"some irrelevant key": 2}',
        )
        assert state.offending_example_idxs == [12345]

        state = DatasetValidatorState()
        processor._validate_samples_and_aggregate_metrics_single_sample(
            state=state,
            sample_idx=12345,
            sample_dict_str='{"responses_create_params": {"input": []}, "temperature": 0.1}',
        )
        assert state.offending_example_idxs == []

        expected_metrics = DatasetMetrics(
            is_aggregated=False,
            number_of_examples=1,
            number_of_tools=AvgMinMax(
                is_aggregated=False,
                total=0,
                average=0,
                min=float("inf"),
                max=float("-inf"),
                stddev=0,
            ),
            json_dumped_number_of_words=AvgMinMax(
                is_aggregated=False,
                total=1,
                average=0,
                min=2.0,
                max=2.0,
                stddev=0,
            ),
            number_of_turns=AvgMinMax(
                is_aggregated=False,
                total=0,
                average=0,
                min=float("inf"),
                max=float("-inf"),
                stddev=0,
            ),
            temperature=AvgMinMax(
                is_aggregated=False,
                total=0,
                average=0,
                min=float("inf"),
                max=float("-inf"),
                stddev=0,
            ),
        )
        assert expected_metrics.model_dump() == state.metrics.model_dump()

    def test_non_responses_rows_keep_existing_zero_metrics(self) -> None:
        processor = TrainDataProcessor()
        state = DatasetValidatorState()

        processor._validate_samples_and_aggregate_metrics_single_sample(
            state=state,
            sample_idx=0,
            sample_dict_str=json.dumps({"environment_owned_input": "value"}),
            require_responses=False,
        )

        output = state.metrics.aggregate().model_dump_for_output()
        assert output["Number of examples"] == 1
        for name in (
            "Number of tools",
            "Json-dumped number of words (proxy for token count)",
            "Number of turns",
            "Temperature",
        ):
            assert output[name] == {
                "Total # non-null values": 0,
                "Average": 0,
                "Min": 0,
                "Max": 0,
                "Standard deviation": 0,
            }
        assert "Number of tasks" not in output
        assert "Json-dumped task-input words (proxy for token count)" not in output

    def test_validate_materialized_task_metrics_with_owner_hook(self) -> None:
        processor = TrainDataProcessor()
        state = DatasetValidatorState()
        sample = {
            "task_id": {"taskset": "test_environment:example", "task_id": "1042"},
            "task_input": {
                "category": "reasoning",
                "context": {},
            },
        }

        processor._validate_samples_and_aggregate_metrics_single_sample(
            state=state,
            sample_idx=0,
            sample_dict_str=json.dumps(sample),
            dataset_metrics_hook=lambda task_input: {
                "Categories": task_input["category"],
                "Context coverage": bool(task_input["context"]),
            },
        )

        assert state.offending_example_idxs == []
        assert state.metrics.number_of_examples == 1
        assert state.metrics.number_of_tasks == 1
        output = state.metrics.aggregate().model_dump_for_output()
        zero_metric = {
            "Total # non-null values": 0,
            "Average": 0,
            "Min": 0,
            "Max": 0,
            "Standard deviation": 0,
        }
        assert output == {
            "Number of examples": 1,
            "Number of tasks": 1,
            "Number of tools": zero_metric,
            "Json-dumped number of words (proxy for token count)": zero_metric,
            "Json-dumped task-input words (proxy for token count)": {
                "Total # non-null values": 1,
                "Average": len(json.dumps(sample["task_input"]).split()),
                "Min": len(json.dumps(sample["task_input"]).split()),
                "Max": len(json.dumps(sample["task_input"]).split()),
                "Standard deviation": 0,
            },
            "Number of turns": zero_metric,
            "Temperature": zero_metric,
            "Tasksets": {
                "counts": {"test_environment:example": 1},
                "unique_count": 1,
                "total_count": 1,
            },
            "Categories": {
                "counts": {"reasoning": 1},
                "unique_count": 1,
                "total_count": 1,
            },
            "Context coverage": {
                "Total # non-null values": 1,
                "Average": 0,
                "Min": 0,
                "Max": 0,
                "Standard deviation": 0,
            },
        }

    def test_dataset_metrics_hook_lookup_warns_when_the_server_dir_is_missing(
        self, tmp_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        # A schema home that resolves to no directory anywhere used to be skipped silently (NVBug 6900465).
        monkeypatch.chdir(tmp_path)
        rs = ResourcesServerInstanceConfig(
            name="plugin_rs",
            server_type_config_dict=DictConfig({}),
            resources_servers={"no_such_server_xyz": {"entrypoint": "app.py", "domain": "agent"}},
        )
        with warns(UserWarning, match=r"no resources_servers/no_such_server_xyz directory"):
            assert TrainDataProcessor._dataset_metrics_hook_for(rs, [rs]) is None

    def test_categorical_metrics_merge_distributions(self) -> None:
        left = CategoricalMetrics()
        left.observe("first")
        right = CategoricalMetrics()
        right.observe("second")
        right.observe("first")

        left.add(right)

        assert left.aggregate().model_dump() == {
            "counts": {"first": 2, "second": 1},
            "unique_count": 2,
            "total_count": 3,
        }

    def test_categorical_metrics_caps_labels_with_other_bucket(self) -> None:
        metrics = CategoricalMetrics()
        for index in range(nemo_gym.data.dataset_preparation.MAX_CATEGORICAL_LABELS + 2):
            metrics.observe(f"label-{index}")

        aggregated = metrics.aggregate()

        assert len(aggregated.counts) == nemo_gym.data.dataset_preparation.MAX_CATEGORICAL_LABELS + 1
        assert aggregated.counts["Other"] == 2
        assert aggregated.unique_count == nemo_gym.data.dataset_preparation.MAX_CATEGORICAL_LABELS + 1
        assert aggregated.total_count == nemo_gym.data.dataset_preparation.MAX_CATEGORICAL_LABELS + 2

    def test_numeric_close_tolerance_validation(self, monkeypatch: MonkeyPatch) -> None:
        """Test numeric_close with various numeric values to validate tolerance thresholds"""
        processor = TrainDataProcessor()

        test_cases = [
            # Large numbers within tolerance (0.005)
            (100.000, 100.004, True),  # diff = 0.004
            (1.000, 1.005, True),  # at scale boundary
            (10.000, 10.004, True),  # medium scale
            (1000.0, 1000.004, True),  # large scale
            # Large numbers exceeding tolerance
            (100.000, 100.006, False),  # diff = 0.006 > 0.005
            (1000.0, 1000.01, False),  # diff = 0.01 > 0.005
            # Small numbers within tolerance
            (0.500, 0.5004, True),  # diff = 0.0004
            (0.999, 0.9994, True),  # near scale=1
            (0.1, 0.10049, True),  # very small
            # Small numbers exceeding tolerance
            (0.500, 0.5006, False),  # diff = 0.0006 > 0.005
            # Edge cases around scale = 1.0
            (0.999, 1.0039, True),  # crosses boundary, diff = 0.0049
            (0.999, 0.9994, True),  # below boundary, diff = 0.0006
            # Exact equality
            (100.0, 100.0, True),
            (0.5, 0.5, True),
            (1.0, 1.0, True),
        ]

        for prev_value, new_value, should_pass in test_cases:
            mock_write = mock_open()
            prev_metrics = {"test_field": prev_value}

            original_open = open

            def custom_open(filename, mode="r", *args, **kwargs):
                filename_str = str(filename)
                actual_mode = kwargs.get("mode", mode)

                if "test_metrics.json" in filename_str and "r" in actual_mode:
                    return mock_open(read_data=json.dumps(prev_metrics))()
                if "w" in actual_mode or "a" in actual_mode:
                    return mock_write()
                return original_open(filename, actual_mode, *args, **kwargs)

            monkeypatch.setattr("builtins.open", custom_open)
            monkeypatch.setattr("pathlib.Path.exists", lambda self: True)

            new_metrics = {"test_field": new_value}
            result = processor._validate_aggregate_metrics(new_metrics, Path("test_metrics.json"))

            if should_pass:
                assert result is None, f"Expected pass for {prev_value} vs {new_value}"
            else:
                assert result is not None, f"Expected fail for {prev_value} vs {new_value}"
                assert "_conflict.json" in str(result)

            monkeypatch.undo()

    def test_validate_aggregate_metrics_structure(self, monkeypatch: MonkeyPatch) -> None:
        """Test validation of metric structure: extra fields, missing fields, and lists"""
        processor = TrainDataProcessor()

        # Format: (prev_metrics, new_metrics, should_pass)
        test_cases = [
            # Extra fields (allowed)
            (
                {"field1": 10, "field2": 20},
                {"field1": 10, "field2": 20, "field3": 30},  # extra top-level
                True,
            ),
            (
                {"nested": {"a": 1}},
                {"nested": {"a": 1, "b": 2}},  # extra nested
                True,
            ),
            (
                {"field1": 10},
                {"field1": 10, "field2": 20, "field3": {"nested": "value"}},  # multiple extra
                True,
            ),
            # Missing fields (not allowed)
            (
                {"field1": 10, "field2": 20},
                {"field1": 10},  # missing field2
                False,
            ),
            (
                {"nested": {"a": 1, "b": 2}},
                {"nested": {"a": 1}},  # missing nested.b
                False,
            ),
            (
                {"field1": 10, "field2": 20, "field3": 30},
                {"field1": 10},  # missing multiple
                False,
            ),
            # List comparisons (reordering allowed)
            (
                {"items": [1, 2, 3]},
                {"items": [3, 1, 2]},  # reordered
                True,
            ),
            (
                {"items": ["a", "b", "c"]},
                {"items": ["c", "b", "a"]},  # strings reordered
                True,
            ),
            (
                {"items": [1, 1, 2, 3]},
                {"items": [3, 2, 1, 1]},  # duplicates reordered
                True,
            ),
            # Different list elements (fail)
            (
                {"items": [1, 2, 3]},
                {"items": [1, 2, 4]},  # different element
                False,
            ),
            (
                {"items": [1, 2, 3]},
                {"items": [1, 2]},  # different length
                False,
            ),
            (
                {"items": [1, 1, 2]},
                {"items": [1, 2, 2]},  # different duplicates
                False,
            ),
            (
                {"items": [{"a": 1}, {"b": 2}]},
                {"items": [{"b": 2}, {"a": 1}]},  # lists containing dicts
                True,
            ),
        ]

        for prev_metrics, new_metrics, should_pass in test_cases:
            mock_write = mock_open()
            original_open = open

            def custom_open(filename, mode="r", *args, **kwargs):
                filename_str = str(filename)
                actual_mode = kwargs.get("mode", mode)

                if "test_metrics.json" in filename_str and "r" in actual_mode:
                    return mock_open(read_data=json.dumps(prev_metrics))()
                if "w" in actual_mode or "a" in actual_mode:
                    return mock_write()
                return original_open(filename, actual_mode, *args, **kwargs)

            monkeypatch.setattr("builtins.open", custom_open)
            monkeypatch.setattr("pathlib.Path.exists", lambda self: True)

            result = processor._validate_aggregate_metrics(new_metrics, Path("test_metrics.json"))

            if should_pass:
                assert result is None
            else:
                assert result is not None
                assert "_conflict.json" in str(result)

            monkeypatch.undo()


_GOOD_ROW = {"responses_create_params": {"input": "What is 2+2?"}}
# A Chat Completions tool: name, description and parameters sit under "function" instead of on the tool itself.
_CHAT_COMPLETIONS_TOOL_ROW = {
    "responses_create_params": {
        "input": "What is 2+2?",
        "tools": [
            {
                "type": "function",
                "function": {"name": "add", "description": "Add", "parameters": {"type": "object", "properties": {}}},
            }
        ],
    }
}


def _agent_config_for(data_fpath: Path, *, num_repeats: int = 1) -> ResponsesAPIAgentServerInstanceConfig:
    server_type_config_dict = {
        "responses_api_agents": {
            "simple_agent": {
                "host": "127.0.0.1",
                "port": 12345,
                "entrypoint": "app.py",
                "datasets": [
                    {
                        "name": "train",
                        "type": "train",
                        "jsonl_fpath": str(data_fpath),
                        "num_repeats": num_repeats,
                        "gitlab_identifier": None,
                        "license": "Apache 2.0",
                    }
                ],
                "resources_server": {"type": "resources_servers", "name": "test_resources_server"},
                "model_server": {"type": "responses_api_models", "name": "policy_model"},
            }
        }
    }
    return ResponsesAPIAgentServerInstanceConfig(
        name="test_agent",
        server_type_config_dict=DictConfig(server_type_config_dict),
        responses_api_agents=server_type_config_dict["responses_api_agents"],
    )


class TestRequestValidationReport:
    """Rows that fail request validation are reported per collation mode, with bounded detail."""

    def _write(self, tmp_path: Path, rows: list) -> Path:
        data_fpath = tmp_path / "train.jsonl"
        data_fpath.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return data_fpath

    def test_error_mode_raises_with_counts_and_first_location(self, tmp_path: Path) -> None:
        data_fpath = self._write(tmp_path, [_CHAT_COMPLETIONS_TOOL_ROW, _GOOD_ROW, _CHAT_COMPLETIONS_TOOL_ROW])

        with raises(ValueError) as error:
            TrainDataProcessor().validate_samples_and_aggregate_metrics(
                [_agent_config_for(data_fpath)], overwrite_metrics_conflicts=False, task_data_validation="error"
            )

        message = str(error.value)
        assert f"{data_fpath}: 2/3 rows failed request validation" in message
        assert "  row 0: responses_create_params.tools.0." in message
        assert "  row 2: responses_create_params.tools.0." in message
        assert "  row 1:" not in message

    def test_error_mode_lists_every_failing_file_and_writes_no_sidecar(self, tmp_path: Path) -> None:
        first_fpath = tmp_path / "first" / "train.jsonl"
        second_fpath = tmp_path / "second" / "train.jsonl"
        for data_fpath in (first_fpath, second_fpath):
            data_fpath.parent.mkdir()
            data_fpath.write_text(json.dumps(_CHAT_COMPLETIONS_TOOL_ROW) + "\n" + json.dumps(_GOOD_ROW) + "\n")

        with raises(ValueError) as error:
            TrainDataProcessor().validate_samples_and_aggregate_metrics(
                [_agent_config_for(first_fpath), _agent_config_for(second_fpath)],
                overwrite_metrics_conflicts=False,
                task_data_validation="error",
            )

        assert f"{first_fpath}: 1/2 rows failed request validation" in str(error.value)
        assert f"{second_fpath}: 1/2 rows failed request validation" in str(error.value)
        # A sidecar that left out the rejected rows would conflict with the fixed file's metrics on the next run.
        assert not (first_fpath.parent / "train_metrics.json").exists()
        assert not (second_fpath.parent / "train_metrics.json").exists()

    def test_warn_mode_prints_and_keeps_going(self, tmp_path: Path, capsys) -> None:
        data_fpath = self._write(tmp_path, [_CHAT_COMPLETIONS_TOOL_ROW, _GOOD_ROW])

        metrics = TrainDataProcessor().validate_samples_and_aggregate_metrics(
            [_agent_config_for(data_fpath)], overwrite_metrics_conflicts=False, task_data_validation="warn"
        )

        assert "[request validation]" in capsys.readouterr().out
        assert metrics["train"].number_of_examples == 1

    def test_off_mode_does_not_report(self, tmp_path: Path, capsys) -> None:
        data_fpath = self._write(tmp_path, [_CHAT_COMPLETIONS_TOOL_ROW, _GOOD_ROW])

        TrainDataProcessor().validate_samples_and_aggregate_metrics(
            [_agent_config_for(data_fpath)], overwrite_metrics_conflicts=False, task_data_validation="off"
        )

        assert "request validation" not in capsys.readouterr().out

    def test_detail_is_capped_and_repeats_count_once(self, tmp_path: Path) -> None:
        data_fpath = self._write(tmp_path, [_CHAT_COMPLETIONS_TOOL_ROW] * 8 + [_GOOD_ROW, "not a row"])

        state = TrainDataProcessor()._validate_samples_and_aggregate_metrics_single_dataset(
            _agent_config_for(data_fpath, num_repeats=3).datasets[0]
        )

        assert state.number_of_source_rows == 10
        assert state.number_of_rejected_source_rows == 9
        assert len(state.rejected_source_row_reasons) == DatasetValidatorState.MAX_RECORDED_REJECTIONS
        assert [reason.split(":")[0] for reason in state.rejected_source_row_reasons] == ["0", "1", "2", "3", "4"]
        assert state.rejection_summary("train.jsonl").endswith("  ... and 4 more rows")
        # Every repeated copy is still left out of the metrics.
        assert len(state.offending_example_idxs) == 27

    def test_row_that_is_not_an_object_names_the_row(self, tmp_path: Path) -> None:
        data_fpath = self._write(tmp_path, [[1]])

        state = TrainDataProcessor()._validate_samples_and_aggregate_metrics_single_dataset(
            _agent_config_for(data_fpath).datasets[0]
        )

        assert state.rejected_source_row_reasons[0].startswith("0: row: Input should be")

    def test_row_without_request_is_not_rejected_but_left_out_of_metrics(self, tmp_path: Path, capsys) -> None:
        # toolsandbox_agent and aviary_agent fill in an omitted request, so error mode must not refuse the row.
        # The metrics stay what they were before the request check: the row is left out of them.
        data_fpath = self._write(tmp_path, [{"task_idx": 0}, _GOOD_ROW])

        metrics = TrainDataProcessor().validate_samples_and_aggregate_metrics(
            [_agent_config_for(data_fpath)], overwrite_metrics_conflicts=False, task_data_validation="error"
        )

        assert "request validation" not in capsys.readouterr().out
        assert metrics["train"].number_of_examples == 1
        assert (tmp_path / "train_metrics.json").exists()
        assert compute_sample_metrics(json.dumps({"task_idx": 0})) == (DatasetMetrics(), True)

    def test_row_without_request_still_needs_valid_controls(self, tmp_path: Path) -> None:
        data_fpath = self._write(tmp_path, [{"task_idx": 0, "_ng_skip_token_capture": "invalid"}])

        with raises(ValueError, match="1/1 rows failed request validation"):
            TrainDataProcessor().validate_samples_and_aggregate_metrics(
                [_agent_config_for(data_fpath)], overwrite_metrics_conflicts=False, task_data_validation="error"
            )

    def test_not_json_is_described(self, tmp_path: Path) -> None:
        data_fpath = tmp_path / "train.jsonl"
        data_fpath.write_text("{not json\n")

        state = TrainDataProcessor()._validate_samples_and_aggregate_metrics_single_dataset(
            _agent_config_for(data_fpath).datasets[0]
        )

        assert state.rejected_source_row_reasons[0].startswith("0: not valid JSON:")


class TestIterDatasetLines:
    def test_iter_dataset_lines_num_repeats(self, tmp_path):
        """Test _iter_dataset_lines with different num_repeats values"""
        processor = TrainDataProcessor()

        # Create a test dataset file
        test_file = tmp_path / "test_data.jsonl"
        test_data = ['{"id": 1, "content": "line1"}', '{"id": 2, "content": "line2"}']
        test_file.write_text("\n".join(test_data) + "\n")

        # Test default behavior (num_repeats defaults to 1 when not specified)
        config = DatasetConfig(name="test", type="example", jsonl_fpath=str(test_file))
        lines = list(processor._iter_dataset_lines(config))
        expected = ['{"id": 1, "content": "line1"}\n', '{"id": 2, "content": "line2"}\n']
        assert lines == expected

        # Test num_repeats=1 (explicit)
        config = DatasetConfig(name="test", type="example", jsonl_fpath=str(test_file), num_repeats=1)
        lines = list(processor._iter_dataset_lines(config))
        assert lines == expected

        # Test num_repeats=3
        config = DatasetConfig(name="test", type="example", jsonl_fpath=str(test_file), num_repeats=3)
        lines = list(processor._iter_dataset_lines(config))
        expected_repeated = [
            '{"id": 1, "content": "line1"}\n',
            '{"id": 1, "content": "line1"}\n',
            '{"id": 1, "content": "line1"}\n',
            '{"id": 2, "content": "line2"}\n',
            '{"id": 2, "content": "line2"}\n',
            '{"id": 2, "content": "line2"}\n',
        ]
        assert lines == expected_repeated


class TestDatasetConfigNumRepeats:
    def test_dataset_config_num_repeats_valid_values(self):
        """Test DatasetConfig with valid num_repeats values"""

        # Test default (when not specified, defaults to 1)
        config = DatasetConfig(name="test", type="example", jsonl_fpath="test.jsonl")
        assert config.num_repeats == 1

        # Test valid positive integers
        for repeats in [1, 2, 5, 10, 100]:
            config = DatasetConfig(name="test", type="example", jsonl_fpath="test.jsonl", num_repeats=repeats)
            assert config.num_repeats == repeats

    def test_dataset_config_num_repeats_invalid_values(self):
        """Test DatasetConfig with invalid num_repeats values"""

        # Test zero
        with raises(ValidationError, match="Input should be greater than or equal to 1"):
            DatasetConfig(name="test", type="example", jsonl_fpath="test.jsonl", num_repeats=0)

        # Test negative values
        with raises(ValidationError, match="Input should be greater than or equal to 1"):
            DatasetConfig(name="test", type="example", jsonl_fpath="test.jsonl", num_repeats=-1)


class TestNumRepeatsMetricsAggregation:
    def test_validate_samples_with_num_repeats(self, tmp_path):
        """Test that metrics and sample enumeration work correctly with num_repeats"""
        processor = TrainDataProcessor()

        # Test with valid samples and num_repeats=2
        test_file = tmp_path / "test_data.jsonl"
        test_data = [
            '{"responses_create_params": {"input": [{"role": "user", "content": "test1"}]}, "temperature": 0.5}',
            '{"invalid": "sample"}',  # Invalid sample for testing enumeration
        ]
        test_file.write_text("\n".join(test_data) + "\n")

        config = DatasetConfig(name="test", type="example", jsonl_fpath=str(test_file), num_repeats=2)
        state = processor._validate_samples_and_aggregate_metrics_single_dataset(config)

        # Should process 4 samples total (2 lines * 2 repeats), but only valid ones count in metrics
        # The metrics count only tracks successful processing (only 2 successful out of 4 total)
        assert state.metrics.number_of_examples == 2
        # Indices 2,3 should be offending (both repeats of the invalid sample)
        assert state.offending_example_idxs == [2, 3]


class TestNumRepeatsDataPreparation:
    def test_prepare_samples_with_num_repeats(self, tmp_path, monkeypatch: MonkeyPatch):
        """Test that data preparation correctly repeats samples based on num_repeats"""
        write_filenames_to_mock = dict()
        original_open = open

        def custom_open(filename, mode="r"):
            if mode in ["w", "wb"]:
                write_filenames_to_mock[filename] = mock_open()
                return write_filenames_to_mock[filename]()
            if filename in write_filenames_to_mock:
                write_mock: MagicMock = write_filenames_to_mock[filename]
                written_data = write_mock.return_value.write.call_args_list[0].args[0]
                return mock_open(read_data=written_data)()
            return original_open(filename, mode)

        monkeypatch.setattr("builtins.open", custom_open)

        processor = TrainDataProcessor()
        test_file = tmp_path / "test_data.jsonl"
        test_data = [
            '{"responses_create_params": {"input": [{"role": "user", "content": "test1"}]}}',
            '{"responses_create_params": {"input": [{"role": "user", "content": "test2"}]}}',
        ]
        test_file.write_text("\n".join(test_data) + "\n")

        config = TrainDataProcessorConfig(output_dirpath="", mode="example_validation", should_download=False)
        server_type_config_dict = {
            "responses_api_agents": {
                "simple_agent": {
                    "host": "127.0.0.1",
                    "port": 12345,
                    "entrypoint": "app.py",
                    "datasets": [
                        {
                            "name": "example",
                            "type": "example",
                            "jsonl_fpath": str(test_file),
                            "num_repeats": 3,
                            "gitlab_identifier": None,
                            "license": None,
                        }
                    ],
                    "resources_server": {"type": "resources_servers", "name": "test_resources_server"},
                    "model_server": {"type": "responses_api_models", "name": "policy_model"},
                }
            }
        }
        server_config = ResponsesAPIAgentServerInstanceConfig(
            name="test_agent",
            server_type_config_dict=DictConfig(server_type_config_dict),
            responses_api_agents=server_type_config_dict["responses_api_agents"],
        )

        processor.collate_samples(
            config=config,
            server_instance_configs=[server_config],
            dataset_type_to_aggregate_metrics={
                "example": DatasetMetrics(
                    is_aggregated=False,
                    number_of_examples=6,
                    number_of_tools=AvgMinMax(is_aggregated=False, total=6, average=0.0, min=0.0, max=0.0),
                    json_dumped_number_of_words=AvgMinMax(
                        is_aggregated=False, total=6, average=100.0, min=50.0, max=150.0
                    ),
                    number_of_turns=AvgMinMax(is_aggregated=False, total=6, average=1.0, min=1.0, max=1.0),
                    temperature=AvgMinMax(
                        is_aggregated=False, total=0, average=0, min=float("inf"), max=float("-inf")
                    ),
                )
            },
        )

        # Verify 6 writes occurred (2 lines * 3 repeats each)
        expected_prepare_file = Path("prepared/example") / f"{test_file.stem}_prepare.jsonl"
        prepare_mock = write_filenames_to_mock[expected_prepare_file]
        assert len(prepare_mock.return_value.write.call_args_list) == 6


class TestCollateSamples:
    def test_collate_samples_sanity(self, monkeypatch: MonkeyPatch) -> None:
        write_filenames_to_mock = dict()

        original_open = open

        def custom_open(filename, mode="r"):
            if mode in ["w", "wb"]:
                write_filenames_to_mock[filename] = mock_open()
                return write_filenames_to_mock[filename]()

            if filename in write_filenames_to_mock:
                write_mock: MagicMock = write_filenames_to_mock[filename]
                written_data = write_mock.return_value.write.call_args_list[0].args[0]
                return mock_open(read_data=written_data)()
            return original_open(filename, mode)

        monkeypatch.setattr("builtins.open", custom_open)

        processor = TrainDataProcessor()

        config = TrainDataProcessorConfig(
            output_dirpath="",
            mode="example_validation",
            should_download=False,
        )
        server_type_config_dict = {
            "responses_api_agents": {
                "simple_agent": {
                    "host": "127.0.0.1",
                    "port": 12345,
                    "entrypoint": "app.py",
                    "datasets": [
                        {
                            "name": "example",
                            "type": "example",
                            "jsonl_fpath": "resources_servers/example_multi_step/data/example.jsonl",
                            "num_repeats": 1,
                            "gitlab_identifier": None,
                            "license": None,
                        }
                    ],
                    "resources_server": {
                        "type": "resources_servers",
                        "name": "example_multi_step_resources_server",
                    },
                    "model_server": {
                        "type": "responses_api_models",
                        "name": "policy_model",
                    },
                }
            }
        }
        processor.collate_samples(
            config=config,
            server_instance_configs=[
                ResponsesAPIAgentServerInstanceConfig(
                    name="example_multi_step_simple_agent",
                    server_type_config_dict=DictConfig(server_type_config_dict),
                    responses_api_agents=server_type_config_dict["responses_api_agents"],
                ),
            ],
            dataset_type_to_aggregate_metrics={
                "example": DatasetMetrics(
                    is_aggregated=False,
                    number_of_examples=5,
                    number_of_tools=AvgMinMax(is_aggregated=False, total=5, average=10.0, min=2.0, max=2.0),
                    json_dumped_number_of_words=AvgMinMax(
                        is_aggregated=False,
                        total=5,
                        average=7520.0,
                        min=1499.0,
                        max=1509.0,
                    ),
                    number_of_turns=AvgMinMax(is_aggregated=False, total=5, average=5.0, min=1.0, max=1.0),
                    temperature=AvgMinMax(
                        is_aggregated=False,
                        total=0,
                        average=0,
                        min=float("inf"),
                        max=float("-inf"),
                    ),
                )
            },
        )

        assert list(write_filenames_to_mock.keys()) == [
            Path("example_metrics.json"),
            Path("prepared/example/example_prepare.jsonl"),
            Path("example.jsonl"),
        ]

    def test_collate_creates_missing_parent_dir(self, tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
        # A fresh run creates its own prepared-output directory, without writing beside the input.
        missing_dir = tmp_path / "does" / "not" / "exist"
        assert not missing_dir.exists()
        cfg = _make_agent_instance_config(
            "ex", [{"name": "example", "type": "example", "jsonl_fpath": str(missing_dir / "data.jsonl")}]
        )
        processor = TrainDataProcessor()
        # Bypass the dataset read so the source file isn't needed; we're exercising the write path.
        monkeypatch.setattr(processor, "_iter_dataset_lines", lambda d: iter(['{"foo": "bar"}']))

        paths = processor._collate_samples_single_type("example", [cfg], output_dir=tmp_path / "prepared")

        prepare_path = tmp_path / "prepared/data_prepare.jsonl"
        assert paths == [prepare_path]
        assert not missing_dir.exists()
        assert prepare_path.exists()  # parent dir auto-created; write did not crash
        assert json.loads(prepare_path.read_text().strip())["foo"] == "bar"

    def test_collate_writes_each_task_once_when_the_run_sets_num_repeats(self, tmp_path: Path) -> None:
        # A dataset's num_repeats copies each task; a run's --num-repeats replaces it, so each task is written once.
        data = tmp_path / "data.jsonl"
        data.write_text('{"id": 0}\n{"id": 1}\n')
        cfg = _make_agent_instance_config(
            "ex", [{"name": "example", "type": "example", "jsonl_fpath": str(data), "num_repeats": 3}]
        )
        for num_repeats, expected in ((None, [0, 0, 0, 1, 1, 1]), (2, [0, 1])):
            (path,) = TrainDataProcessor()._collate_samples_single_type(
                "example", [cfg], num_repeats=num_repeats, output_dir=tmp_path / "prepared"
            )
            assert [json.loads(line)["id"] for line in path.read_text().splitlines()] == expected

    def test_collate_samples_metrics_conflict_raises_ValueError(self, monkeypatch: MonkeyPatch) -> None:
        write_filenames_to_mock = dict()

        original_open = open

        def custom_open(filename, mode="r"):
            if mode in ["w", "wb"]:
                write_filenames_to_mock[filename] = mock_open()
                return write_filenames_to_mock[filename]()

            if filename in write_filenames_to_mock:
                write_mock: MagicMock = write_filenames_to_mock[filename]
                written_data = write_mock.return_value.write.call_args_list[0].args[0]
                return mock_open(read_data=written_data)()

            if filename == Path("example_metrics.json"):
                read_data = {"some extra field to cause a conflict": "lmao"}
                return mock_open(read_data=json.dumps(read_data))()
            return original_open(filename, mode)

        monkeypatch.setattr("builtins.open", custom_open)

        monkeypatch.setattr(nemo_gym.data.dataset_preparation.Path, "exists", lambda *args, **kwargs: True)

        processor = TrainDataProcessor()

        config = TrainDataProcessorConfig(
            output_dirpath="",
            mode="example_validation",
            should_download=False,
        )
        server_type_config_dict = {
            "responses_api_agents": {
                "simple_agent": {
                    "host": "127.0.0.1",
                    "port": 12345,
                    "entrypoint": "app.py",
                    "datasets": [
                        {
                            "name": "example",
                            "type": "example",
                            "jsonl_fpath": "resources_servers/example_multi_step/data/example.jsonl",
                            "num_repeats": 1,
                            "gitlab_identifier": None,
                            "license": None,
                        }
                    ],
                    "resources_server": {
                        "type": "resources_servers",
                        "name": "example_multi_step_resources_server",
                    },
                    "model_server": {
                        "type": "responses_api_models",
                        "name": "policy_model",
                    },
                }
            }
        }
        with raises(
            ValueError,
            match="Found conflicting aggregate metrics that need to be corrected:",
        ):
            processor.collate_samples(
                config=config,
                server_instance_configs=[
                    ResponsesAPIAgentServerInstanceConfig(
                        name="example_multi_step_simple_agent",
                        server_type_config_dict=DictConfig(server_type_config_dict),
                        responses_api_agents=server_type_config_dict["responses_api_agents"],
                    ),
                ],
                dataset_type_to_aggregate_metrics={
                    "example": DatasetMetrics(
                        is_aggregated=False,
                        number_of_examples=5,
                        number_of_tools=AvgMinMax(is_aggregated=False, total=5, average=10.0, min=2.0, max=2.0),
                        json_dumped_number_of_words=AvgMinMax(
                            is_aggregated=False,
                            total=5,
                            average=7520.0,
                            min=1499.0,
                            max=1509.0,
                        ),
                        number_of_turns=AvgMinMax(is_aggregated=False, total=5, average=5.0, min=1.0, max=1.0),
                        temperature=AvgMinMax(
                            is_aggregated=False,
                            total=0,
                            average=0,
                            min=float("inf"),
                            max=float("-inf"),
                        ),
                    )
                },
            )

        assert list(write_filenames_to_mock.keys()) == [
            Path("example_metrics_conflict.json"),
        ]


def _instance(name: str, server_type: str, impl: dict):
    from omegaconf import OmegaConf

    from nemo_gym.config.config_types import maybe_get_server_instance_config

    cfg, err = maybe_get_server_instance_config(name, OmegaConf.create({server_type: {"impl": impl}}))
    assert err is None, err
    return cfg


def _dataset(tmp_path: Path, name: str, rows: list) -> dict:
    fpath = tmp_path / f"{name}.jsonl"
    fpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return {"name": name, "type": "example", "jsonl_fpath": str(fpath)}


class TestCollateTaskSourceStamping:
    """Pins the collate stamping contract (dataset-decoupling RFC): rows are stamped with
    task_source (the declaring instance) and carry NO agent_ref — the agent is a run-time
    choice, never part of the data. This is also the processed-format contract external
    training frameworks consume."""

    ROWS = [{"responses_create_params": {"input": []}, "question": "q1"}]

    def test_runs_sharing_a_dataset_do_not_overwrite_prepared_rows(self, tmp_path):
        source = tmp_path / "source.jsonl"
        source.write_text(json.dumps(self.ROWS[0]) + "\n")
        original = source.read_bytes()
        prepared = []
        for name in ("first", "second"):
            cfg = _make_agent_instance_config(
                name, [{"name": "shared", "type": "example", "jsonl_fpath": str(source)}]
            )
            (path,) = TrainDataProcessor()._collate_samples_single_type("example", [cfg], output_dir=tmp_path / name)
            prepared.append(path)
        assert self._read(prepared[0])[0]["task_source"] == "first"
        assert self._read(prepared[1])[0]["task_source"] == "second"
        assert source.read_bytes() == original
        assert not source.with_name("source_prepare.jsonl").exists()

    def _collate(self, tmp_path, monkeypatch, configs):
        monkeypatch.chdir(tmp_path)
        return TrainDataProcessor()._collate_samples_single_type(
            type="example", server_instance_configs=configs, output_dir=tmp_path / "prepared"
        )

    def _read(self, path: Path) -> list:
        return [json.loads(line) for line in open(path)]

    def test_rs_declared_dataset_stamps_task_source_only(self, tmp_path, monkeypatch) -> None:
        rs = _instance(
            "math_rs",
            "resources_servers",
            {"entrypoint": "app.py", "domain": "math", "datasets": [_dataset(tmp_path, "d1", self.ROWS)]},
        )
        paths = self._collate(tmp_path, monkeypatch, [rs])
        rows = self._read(paths[0])
        assert rows[0]["task_source"] == "math_rs"
        assert "agent_ref" not in rows[0]

    def test_agent_declared_dataset_also_stamps_task_source_only(self, tmp_path, monkeypatch) -> None:
        agent = _instance(
            "tau2_agent",
            "responses_api_agents",
            {"entrypoint": "app.py", "datasets": [_dataset(tmp_path, "d3", self.ROWS)]},
        )
        paths = self._collate(tmp_path, monkeypatch, [agent])
        rows = self._read(paths[0])
        assert rows[0]["task_source"] == "tau2_agent"
        assert "agent_ref" not in rows[0]

    def test_materialized_rows_keep_their_own_task_source(self, tmp_path, monkeypatch) -> None:
        """A Harbor row names its dataset itself (`task_source` is the dataset folder's name, written at
        preparation) and routes by taskset, so collate keeps it; a materialized row without one, and every flat
        row, is stamped with the declaring instance as before."""
        materialized = {
            "task_id": {"taskset": "tb21", "task_id": "hello"},
            "task_input": {"responses_create_params": {"input": []}, "task_data": {"_ng_digest": "d" * 64}},
        }
        rows = [materialized | {"task_source": "tb21"}, materialized, materialized | {"task_source": ""}]
        agent = _instance(
            "harbor_tb21_agent",
            "responses_api_agents",
            # Declared as the Harbor run config does: already materialized rows, no `taskset` to materialize by.
            {"entrypoint": "app.py", "datasets": [_dataset(tmp_path, "d5", rows)]},
        )
        paths = self._collate(tmp_path, monkeypatch, [agent])
        assert [row["task_source"] for row in self._read(paths[0])] == [
            "tb21",
            "harbor_tb21_agent",
            "harbor_tb21_agent",
        ]

    def test_catalog_edits_between_two_runs_do_not_conflict_with_the_metrics_sidecar(
        self, tmp_path, monkeypatch
    ) -> None:
        """The entry's `domain`, `verified` and `allowed_agents` are catalog declarations, not properties of the
        rows, so the metrics sidecar beside the rows records none of them: flipping `verified` after baselining,
        widening or dropping `allowed_agents` or changing `domain` between two runs of one taskset and agent (a
        `[gym]` edit of a Harbor dataset) validates against the first run's sidecar. A `license` edit still
        conflicts, as for any Gym dataset, and the conflict names the sidecar to delete."""
        materialized = {
            "task_id": {"taskset": "ds", "task_id": "hello"},
            "task_input": {"responses_create_params": {"input": []}, "task_data": {"_ng_digest": "d" * 64}},
            "task_source": "ds",
        }
        base = _dataset(tmp_path, "tasks_hermes_agent", [materialized]) | {
            "type": "validation",
            "license": "Apache 2.0",
            "domain": "coding",
            "verified": False,
            "allowed_agents": ["hermes_agent"],
        }

        def declared(entry: dict):
            return _instance("harbor_ds_agent", "responses_api_agents", {"entrypoint": "app.py", "datasets": [entry]})

        monkeypatch.chdir(tmp_path)
        processor = TrainDataProcessor()
        processor.validate_samples_and_aggregate_metrics([declared(base)], overwrite_metrics_conflicts=False)
        sidecar = tmp_path / "tasks_hermes_agent_metrics.json"
        recorded = json.loads(sidecar.read_text())
        assert {"name", "type", "license", "jsonl_fpath"} <= set(recorded)
        assert not {"domain", "verified", "allowed_agents"} & set(recorded)
        edits = [
            {"verified": True},
            {"allowed_agents": ["hermes_agent", "codex_agent"]},
            {"domain": "agent"},
            {"allowed_agents": None, "domain": None},
        ]
        for edit in edits:
            entry = {key: value for key, value in (base | edit).items() if value is not None}
            processor.validate_samples_and_aggregate_metrics([declared(entry)], overwrite_metrics_conflicts=False)
        assert json.loads(sidecar.read_text()) == recorded
        assert not list(tmp_path.glob("*_conflict.json"))
        with raises(ValueError, match="Found conflicting aggregate metrics") as excinfo:
            processor.validate_samples_and_aggregate_metrics(
                [declared(base | {"license": "MIT"})], overwrite_metrics_conflicts=False
            )
        assert str(sidecar) in str(excinfo.value)

    def test_the_per_split_sidecar_keeps_the_preparation_fields_an_existing_one_records(
        self, tmp_path, monkeypatch
    ) -> None:
        """Review (Yu He, M37): `collate_samples` writes `<split>_metrics.json` from the entry minus agent and
        taskset, preparation fields included, and validates an existing sidecar key by key. Leaving the catalog
        keys out of it must not drop `prepare_script` and `prepare_dependencies` too, or every dataset prepared
        before conflicts with its own sidecar. The sidecar an earlier release wrote validates and is left as is."""
        rows = [{"responses_create_params": {"input": [{"role": "user", "content": "hi"}]}}]
        entry = _dataset(tmp_path, "local", rows) | {
            "type": "train",
            "license": "MIT",
            "prepare_script": str(tmp_path / "prepare.py"),
            "prepare_dependencies": ["datasets"],
        }
        agent = _instance("agent", "responses_api_agents", {"entrypoint": "app.py", "datasets": [entry]})
        metrics = DatasetMetrics(
            is_aggregated=False,
            number_of_examples=1,
            number_of_tools=AvgMinMax(is_aggregated=False, total=1, average=0.0, min=0.0, max=0.0),
            json_dumped_number_of_words=AvgMinMax(is_aggregated=False, total=1, average=9.0, min=9.0, max=9.0),
            number_of_turns=AvgMinMax(is_aggregated=False, total=1, average=1.0, min=1.0, max=1.0),
            temperature=AvgMinMax(is_aggregated=False, total=0, average=0, min=float("inf"), max=float("-inf")),
        )
        out = tmp_path / "out"
        out.mkdir()
        # The sidecar the earlier release wrote for this split: the entry minus agent and taskset, then the metrics.
        previous = DatasetConfig.model_validate(entry).model_dump(mode="json", exclude={"agent", "taskset"})
        previous |= metrics.aggregate().model_dump_for_output()
        assert {"prepare_script", "prepare_dependencies"} <= set(previous)
        (out / "train_metrics.json").write_text(json.dumps(previous, indent=4))
        monkeypatch.chdir(tmp_path)
        config = TrainDataProcessorConfig(output_dirpath=str(out), mode="train_preparation", should_download=False)
        TrainDataProcessor().collate_samples(
            config=config, server_instance_configs=[agent], dataset_type_to_aggregate_metrics={"train": metrics}
        )
        assert not list(out.glob("*_conflict.json"))
        assert json.loads((out / "train_metrics.json").read_text()) == previous
        # The catalog declarations still stay out of a fresh per-split sidecar.
        catalog = _instance(
            "agent",
            "responses_api_agents",
            {"entrypoint": "app.py", "datasets": [entry | {"domain": "math", "verified": True}]},
        )
        fresh = tmp_path / "fresh"
        fresh.mkdir()
        TrainDataProcessor().collate_samples(
            config=TrainDataProcessorConfig(
                output_dirpath=str(fresh), mode="train_preparation", should_download=False
            ),
            server_instance_configs=[catalog],
            dataset_type_to_aggregate_metrics={"train": metrics},
        )
        written = json.loads((fresh / "train_metrics.json").read_text())
        assert {"prepare_script", "prepare_dependencies"} <= set(written)
        assert not {"domain", "verified", "allowed_agents"} & set(written)

    def test_a_benchmark_entry_without_a_prepare_script_collates_its_rows(self, tmp_path, monkeypatch) -> None:
        """The generated entry of a hub dataset without a license: `type: benchmark`, no `prepare_script`
        (the rows were written by the run that generated it), `verified: false`. Collate accepts it through the
        typed config and keeps the rows' own `task_source`."""
        materialized = {
            "task_id": {"taskset": "tb21", "task_id": "hello"},
            "task_input": {"responses_create_params": {"input": []}, "task_data": {"_ng_digest": "d" * 64}},
            "task_source": "tb21",
        }
        entry = _dataset(tmp_path, "tb21", [materialized]) | {"type": "benchmark", "verified": False}
        agent = _instance("harbor_tb21_agent", "responses_api_agents", {"entrypoint": "app.py", "datasets": [entry]})
        (declared,) = agent.datasets
        assert declared.type == "benchmark" and declared.prepare_script is None and declared.verified is False
        monkeypatch.chdir(tmp_path)
        paths = TrainDataProcessor()._collate_samples_single_type(
            type="benchmark", server_instance_configs=[agent], output_dir=tmp_path / "prepared"
        )
        (row,) = self._read(paths[0])
        assert row["task_source"] == "tb21" and row["task_id"] == {"taskset": "tb21", "task_id": "hello"}

    def test_incoming_legacy_agent_ref_is_stripped_with_warning(self, tmp_path, monkeypatch) -> None:
        legacy_rows = [
            {"responses_create_params": {"input": []}, "agent_ref": {"type": "responses_api_agents", "name": "old"}}
        ]
        rs = _instance(
            "math_rs",
            "resources_servers",
            {"entrypoint": "app.py", "domain": "math", "datasets": [_dataset(tmp_path, "d4", legacy_rows)]},
        )
        import pytest

        with pytest.warns(DeprecationWarning, match="stripped legacy agent_ref from 1 rows"):
            paths = self._collate(tmp_path, monkeypatch, [rs])
        rows = self._read(paths[0])
        assert "agent_ref" not in rows[0]
        assert rows[0]["task_source"] == "math_rs"

    def test_processed_format_contract(self, tmp_path, monkeypatch) -> None:
        """The contract external consumers rely on: every collated row has task_source and
        responses_create_params; agent_ref is never emitted. Guard against silent format drift."""
        rs = _instance(
            "math_rs",
            "resources_servers",
            {"entrypoint": "app.py", "domain": "math", "datasets": [_dataset(tmp_path, "d5", self.ROWS)]},
        )
        paths = self._collate(tmp_path, monkeypatch, [rs])
        for row in self._read(paths[0]):
            assert "responses_create_params" in row
            assert isinstance(row["task_source"], str) and row["task_source"]
            assert "agent_ref" not in row

    def test_same_fpath_two_declarations_get_distinct_prepare_files(self, tmp_path, monkeypatch) -> None:
        """Previously the second declaration silently truncated the first's prepared file."""
        shared = _dataset(tmp_path, "shared", self.ROWS)
        a = _instance("agent_a", "responses_api_agents", {"entrypoint": "app.py", "datasets": [dict(shared)]})
        b = _instance("agent_b", "responses_api_agents", {"entrypoint": "app.py", "datasets": [dict(shared)]})
        paths = self._collate(tmp_path, monkeypatch, [a, b])
        assert len(paths) == len(set(paths)) == 2
        stamps = [self._read(p)[0]["task_source"] for p in paths]
        assert sorted(stamps) == ["agent_a", "agent_b"]

    def test_same_fpath_repeated_within_one_instance_gets_distinct_prepare_files(self, tmp_path, monkeypatch) -> None:
        """The instance-qualified fallback name alone collides when ONE instance declares the
        same path several times; every declaration must still get its own prepared file."""
        shared = _dataset(tmp_path, "shared", self.ROWS)
        declarations = [dict(shared, name=f"decl_{i}") for i in range(3)]
        a = _instance("agent_a", "responses_api_agents", {"entrypoint": "app.py", "datasets": declarations})
        b = _instance("agent_b", "responses_api_agents", {"entrypoint": "app.py", "datasets": [dict(shared)]})
        paths = self._collate(tmp_path, monkeypatch, [a, b])
        assert len(paths) == len(set(paths)) == 4
        stamps = sorted(self._read(p)[0]["task_source"] for p in paths)
        assert stamps == ["agent_a", "agent_a", "agent_a", "agent_b"]

    def test_same_fpath_same_dataset_name_repeated_gets_numbered_prepare_files(self, tmp_path, monkeypatch) -> None:
        shared = _dataset(tmp_path, "shared", self.ROWS)
        a = _instance(
            "agent_a", "responses_api_agents", {"entrypoint": "app.py", "datasets": [dict(shared) for _ in range(4)]}
        )
        paths = self._collate(tmp_path, monkeypatch, [a])
        assert len(paths) == len(set(paths)) == 4

    def test_num_repeats_validates_each_source_row_once_with_jsonl_index(self, tmp_path, monkeypatch, capsys) -> None:
        # num_repeats duplicates every line; validation must still count each source row once
        # and report its index in the jsonl file, not the post-repeat stream index.
        schema_dir = tmp_path / "resources_servers" / "impl"
        schema_dir.mkdir(parents=True)
        (schema_dir / "task_data.py").write_text(
            "from pydantic import BaseModel, ConfigDict\n"
            "class TaskData(BaseModel):\n"
            "    model_config = ConfigDict(extra='allow')\n"
            "    question: str\n"
        )
        rows = [
            {"responses_create_params": {"input": []}, "question": "good"},
            {"responses_create_params": {"input": []}, "question": 123},
        ]
        d = _dataset(tmp_path, "rep", rows) | {"num_repeats": 3}
        rs = _instance("rep_rs", "resources_servers", {"entrypoint": "app.py", "domain": "math", "datasets": [d]})
        monkeypatch.chdir(tmp_path)
        TrainDataProcessor()._collate_samples_single_type(
            type="example", server_instance_configs=[rs], task_data_validation="warn", output_dir=tmp_path / "prepared"
        )
        summary = capsys.readouterr().out
        assert "1/2 rows failed" in summary
        assert "row 1:" in summary


class TestDeclaringInstanceValidation:
    def _validate(self, configs_dict):
        from omegaconf import OmegaConf

        cfg = TrainDataProcessorConfig(output_dirpath="out", mode="example_validation")
        return TrainDataProcessor().load_and_validate_server_instance_configs(cfg, OmegaConf.create(configs_dict))

    def test_rs_declared_datasets_are_in_scope(self, tmp_path) -> None:
        d = _dataset(tmp_path, "d4", [{"responses_create_params": {"input": []}}])
        out = self._validate(
            {"my_rs": {"resources_servers": {"impl": {"entrypoint": "a.py", "domain": "math", "datasets": [d]}}}}
        )
        assert [c.name for c in out] == ["my_rs"]

    def test_unused_train_input_does_not_resolve_missing_environment(self, tmp_path, monkeypatch) -> None:
        monkeypatch.delenv("AGENTVISTA_UNUSED_TRAIN_JSONL", raising=False)
        example = _dataset(tmp_path, "selected", [{"responses_create_params": {"input": []}}])
        train = {
            **example,
            "name": "unused",
            "type": "train",
            "license": "MIT",
            "jsonl_fpath": "${oc.env:AGENTVISTA_UNUSED_TRAIN_JSONL}",
        }
        selected = self._validate(
            {
                "example_path": example["jsonl_fpath"],
                "fixture_agent": {
                    "responses_api_agents": {
                        "impl": {
                            "entrypoint": "a.py",
                            "datasets": [{**example, "jsonl_fpath": "${example_path}"}, train],
                        }
                    }
                },
            }
        )
        assert selected[0].get_inner_run_server_config().datasets[0].jsonl_fpath == example["jsonl_fpath"]

    def test_model_server_datasets_rejected(self, tmp_path) -> None:
        d = _dataset(tmp_path, "d5", [{"responses_create_params": {"input": []}}])
        with raises(ValueError, match="cannot be declared on model servers"):
            self._validate({"my_model": {"responses_api_models": {"impl": {"entrypoint": "a.py", "datasets": [d]}}}})

    def test_agent_declarations_do_not_warn_yet(self, tmp_path) -> None:
        """Both declaration homes are equally supported until the config migration lands;
        the deprecation warning ships with that PR (see NOTE(dataset-decoupling))."""
        import warnings as _warnings

        d = _dataset(tmp_path, "d6", [{"responses_create_params": {"input": []}}])
        with _warnings.catch_warnings():
            _warnings.simplefilter("error", DeprecationWarning)
            out = self._validate(
                {
                    "my_agent": {
                        "responses_api_agents": {
                            "impl": {
                                "entrypoint": "a.py",
                                "resources_server": {"type": "resources_servers", "name": "some_rs"},
                                "datasets": [d],
                            }
                        }
                    }
                }
            )
        assert [c.name for c in out] == ["my_agent"]


def test_preparation_hint_resolves_interpolated_path(tmp_path: Path) -> None:
    from nemo_gym.config.config_types import BenchmarkDatasetConfig
    from nemo_gym.data.dataset_preparation import _prepare_command

    config = tmp_path / "config.yaml"
    config.write_text(
        """prepare_script_args:
  output_dir: old
agent:
  datasets:
    - jsonl_fpath: ${undefined_output}/unrelated.jsonl
      prepare_script: unrelated_prepare.py
    - jsonl_fpath: ${prepare_script_args.output_dir}/tasks.jsonl
      prepare_script: prepare.py
"""
    )
    runtime = OmegaConf.create({"config_paths": [str(config)], "prepare_script_args": {"output_dir": "selected"}})
    dataset = BenchmarkDatasetConfig(name="tasks", type="benchmark", jsonl_fpath="selected/tasks.jsonl")
    assert _prepare_command(runtime, dataset) == f"gym eval prepare --config {config}"


class TestCollateTypedTaskRows:
    TASK = {
        "task_id": {"taskset": "env:opencode", "task_id": "a:1"},
        "task_input": {"responses_create_params": {"input": "x"}, "task_data": {"q": 1}},
    }

    def _collate(self, tmp_path, monkeypatch, rows, taskset="env:opencode"):
        monkeypatch.chdir(tmp_path)
        dataset = _dataset(tmp_path, "d", rows) | {"taskset": taskset}
        rs = _instance(
            "env_rs", "resources_servers", {"entrypoint": "app.py", "domain": "math", "datasets": [dataset]}
        )
        paths = TrainDataProcessor()._collate_samples_single_type(
            type="example", server_instance_configs=[rs], output_dir=tmp_path / "prepared"
        )
        return [json.loads(line) for line in open(paths[0])]

    def test_typed_rows_in_a_taskset_dataset_collate_unchanged(self, tmp_path, monkeypatch) -> None:
        """A dataset that declares a taskset may hold prepared task rows of that taskset; collate keeps them."""
        assert self._collate(tmp_path, monkeypatch, [self.TASK]) == [self.TASK | {"task_source": "env_rs"}]

    def test_a_typed_row_of_another_taskset_is_refused(self, tmp_path, monkeypatch) -> None:
        other = self.TASK | {"task_id": {"taskset": "other", "task_id": "a:1"}}
        with raises(ValueError, match="differs from the dataset taskset"):
            self._collate(tmp_path, monkeypatch, [other])

    def test_a_typed_row_under_the_examples_spelling_collates_as_officeqa_pro_example(
        self, tmp_path, monkeypatch
    ) -> None:
        """Rows collated as `officeqa_pro:examples`, the name before the label became the split's, still run."""
        old = self.TASK | {"task_id": {"taskset": "officeqa_pro:examples", "task_id": "a:1"}}
        rows = self._collate(tmp_path, monkeypatch, [old], taskset="officeqa_pro:example")

        assert [row["task_id"] for row in rows] == [{"taskset": "officeqa_pro:example", "task_id": "a:1"}]

    def test_a_typed_row_prepared_under_a_renamed_taskset_collates_under_the_new_name(
        self, tmp_path, monkeypatch, caplog
    ) -> None:
        """Rows prepared before `swebench:verified` became `swebench/verified` still run, under the new name."""
        old = self.TASK | {"task_id": {"taskset": "swebench:verified", "task_id": "a:1"}}
        rows = self._collate(tmp_path, monkeypatch, [old], taskset="swebench/verified")

        assert [row["task_id"] for row in rows] == [{"taskset": "swebench/verified", "task_id": "a:1"}]
        assert any("'swebench:verified'" in r.getMessage() and "d.jsonl" in r.getMessage() for r in caplog.records)
