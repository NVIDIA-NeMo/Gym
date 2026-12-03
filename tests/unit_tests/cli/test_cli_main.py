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
import logging
import os
import re
import sys
import types
from pathlib import Path

import pytest
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import DictConfig, OmegaConf
from pytest import MonkeyPatch

import nemo_gym.cli.eval as cli_eval
import nemo_gym.cli.main as cli_main
import nemo_gym.config.global_config as gc
import nemo_gym.server_runtime.supervisor.server_supervisor
from nemo_gym import NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, WORKING_DIR
from nemo_gym.cli.main import main
from nemo_gym.config.config_types import (
    AgentCompositionError,
    ConfigMissingValuesError,
)
from nemo_gym.config.global_config import NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME
from nemo_gym.environment.assets import asset_config_path


@pytest.fixture(autouse=True)
def _isolate_extra_roots_env(monkeypatch: MonkeyPatch):
    # `main()` folds `--search-dir` into NEMO_GYM_EXTRA_ROOTS by mutating os.environ directly; delenv gives
    # each test a clean baseline and restores the original on teardown (even after main() reassigns the key),
    # so the roots never leak between tests.
    monkeypatch.delenv(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, raising=False)


def _dispatch_for(monkeypatch: MonkeyPatch, argv: list[str]) -> tuple[str, list[str]]:
    """Run the gym router for `argv` and return the (target, overrides) handed to dispatch."""
    captured: dict = {}

    def fake_dispatch(target: str, overrides: list[str]) -> None:
        captured["target"] = target
        captured["overrides"] = overrides

    monkeypatch.setattr(cli_main, "dispatch", fake_dispatch)
    monkeypatch.setattr(sys, "argv", ["gym", *argv])
    main()
    return captured["target"], captured["overrides"]


def _split_overrides(overrides: list[str]) -> tuple[set[str], set[str]]:
    """Split overrides into (config paths, other overrides) as sets, so tests never assert ordering."""
    prefix = "+config_paths=["
    config_tokens = [o for o in overrides if o.startswith(prefix) and o.endswith("]")]
    assert len(config_tokens) <= 1  # --config and the asset selectors coalesce into a single token
    paths = set(config_tokens[0][len(prefix) : -1].split(",")) if config_tokens else set()
    others = {o for o in overrides if o not in config_tokens}
    return paths, others


# `gym <command>` -> the legacy ng_<command> function it dispatches to, for the config-accepting commands.
CONFIG_COMMANDS = [
    (["env", "start"], "nemo_gym.cli.env:run"),
    (["env", "resolve"], "nemo_gym.cli.env:dump_config"),
    (["env", "validate"], "nemo_gym.cli.env:validate"),
    (["eval", "prepare"], "nemo_gym.cli.eval:prepare_benchmark"),
    (["eval", "aggregate"], "nemo_gym.cli.eval:aggregate_rollouts"),
    (["eval", "run"], "nemo_gym.cli.eval:e2e_rollout_collection"),
    (["eval", "reverify"], "nemo_gym.cli.eval:reverify_rollouts"),
    (["dataset", "collate"], "nemo_gym.cli.dataset:prepare_data"),
]


class TestConfigFlag:
    @pytest.mark.parametrize("command, expected_target", CONFIG_COMMANDS)
    def test_config_becomes_config_paths(self, monkeypatch: MonkeyPatch, command, expected_target) -> None:
        """`gym <command> --config X` dispatches to ng_<command> with +config_paths=[X]."""
        target, overrides = _dispatch_for(monkeypatch, [*command, "--config", "my.yaml"])
        assert target == expected_target
        assert overrides == ["+config_paths=[my.yaml]"]

    def test_repeated_config_joined_into_one_list(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["env", "start", "--config", "a.yaml", "--config", "b.yaml"])

        # We have this set of asserts to avoid asserting configs order in the string
        assert len(overrides) == 1
        override = overrides[0]
        assert override.startswith("+config_paths=[")
        assert override.endswith("]")
        assert "a.yaml" in override
        assert "b.yaml" in override

    def test_config_is_prepended_before_passthrough_overrides(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["env", "start", "--config", "a.yaml", "+foo=bar"])
        assert len(overrides) == 2
        assert "+config_paths=[a.yaml]" in overrides
        assert "+foo=bar" in overrides

    def test_without_config_no_config_paths_added(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["env", "start", "+foo=bar"])
        assert overrides == ["+foo=bar"]

    def test_config_rejected_on_non_config_command(self, monkeypatch: MonkeyPatch) -> None:
        # `dataset rm` does not declare --config, so the router must reject it rather than leak it downstream.
        monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: None)
        monkeypatch.setattr(sys, "argv", ["gym", "dataset", "rm", "--config", "x.yaml"])
        with pytest.raises(SystemExit):
            main()


class TestStorageFlag:
    @pytest.mark.parametrize(
        "argv, expected_target",
        [
            (["dataset", "upload"], "nemo_gym.cli.dataset:upload_jsonl_dataset_to_hf_cli"),
            (["dataset", "upload", "--storage", "hf"], "nemo_gym.cli.dataset:upload_jsonl_dataset_to_hf_cli"),
            (["dataset", "upload", "--storage", "gitlab"], "nemo_gym.cli.dataset:upload_jsonl_dataset_cli"),
            (["dataset", "download"], "nemo_gym.cli.dataset:download_jsonl_dataset_from_hf_cli"),
            (["dataset", "download", "--storage", "hf"], "nemo_gym.cli.dataset:download_jsonl_dataset_from_hf_cli"),
            (["dataset", "download", "--storage", "gitlab"], "nemo_gym.cli.dataset:download_jsonl_dataset_cli"),
        ],
    )
    def test_storage_selects_backend(self, monkeypatch: MonkeyPatch, argv, expected_target) -> None:
        target, _ = _dispatch_for(monkeypatch, argv)
        assert target == expected_target

    def test_storage_does_not_leak_into_overrides(self, monkeypatch: MonkeyPatch) -> None:
        # --storage only selects the target; it must not appear in the Hydra overrides.
        _, overrides = _dispatch_for(monkeypatch, ["dataset", "upload", "--storage", "gitlab", "+foo=bar"])
        assert overrides == ["+foo=bar"]

    def test_invalid_storage_value_is_rejected(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["gym", "dataset", "upload", "--storage", "s3"])
        with pytest.raises(SystemExit):
            main()


class TestEvalRunFlags:
    @pytest.mark.parametrize(
        "flag_argv, expected_override",
        [
            # --agent is mode-dependent, so it is covered in TestAgentSelector rather than here.
            (["--input", "in.jsonl"], "+input_jsonl_fpath=in.jsonl"),
            (["-i", "in.jsonl"], "+input_jsonl_fpath=in.jsonl"),
            (["--output", "out.jsonl"], "+output_jsonl_fpath=out.jsonl"),
            (["-o", "out.jsonl"], "+output_jsonl_fpath=out.jsonl"),
            (["--limit", "1024"], "+limit=1024"),
            (["--task-ids", "a, b"], '+task_ids=["a","b"]'),
            (["--task-ids-file", "subset_v1.txt"], "+task_ids_fpath='subset_v1.txt'"),
            (["--num-repeats", "4"], "+num_repeats=4"),
            (["--interleave-repeats"], "+interleave_repeats=true"),
            (["--concurrency", "10"], "+num_samples_in_parallel=10"),
            (["--prompt-config", "p.yaml"], "+prompt_config=p.yaml"),
            (["--split", "benchmark"], "+split=benchmark"),
            (["--model", "openai/gpt-oss-120b"], "+policy_model_name=openai/gpt-oss-120b"),
            (["-m", "openai/gpt-oss-120b"], "+policy_model_name=openai/gpt-oss-120b"),
            (["--model-url", "http://0.0.0.0:10240/v1"], "+policy_base_url=http://0.0.0.0:10240/v1"),
            (["--model-api-key", "sk-your-api-key"], "+policy_api_key=sk-your-api-key"),
            (["--temperature", "1.0"], "+responses_create_params.temperature=1.0"),
            (["--top-p", "1.0"], "+responses_create_params.top_p=1.0"),
            (["--max-output-tokens", "4096"], "+responses_create_params.max_output_tokens=4096"),
            (["--resume"], "+resume_from_cache=true"),
            (["--no-health-check"], "+disable_health_check=true"),
            (["--health-check-workers", "4"], "+health_check_workers=4"),
            (
                ["--health-check-ignore", "model_call_missing_token_counts,model_call_zero_completion_tokens"],
                '+health_check_ignored_checks=["model_call_missing_token_counts","model_call_zero_completion_tokens"]',
            ),
            (
                ["--health-max-not-final-failure-fraction", "0.05"],
                "+health_check_max_not_final_failure_fraction=0.05",
            ),
            (
                ["--health-max-final-failure-fraction", "0.01"],
                "+health_check_max_final_failure_fraction=0.01",
            ),
        ],
    )
    def test_flag_maps_to_single_override(self, monkeypatch: MonkeyPatch, flag_argv, expected_override) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["eval", "run", *flag_argv])
        assert overrides == [expected_override]

    def test_unset_flags_contribute_nothing(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["eval", "run", "--no-serve", "--agent", "x"])
        assert overrides == ["+agent_name=x"]

    def test_default_dispatches_e2e(self, monkeypatch: MonkeyPatch) -> None:
        target, _ = _dispatch_for(monkeypatch, ["eval", "run"])
        assert target == "nemo_gym.cli.eval:e2e_rollout_collection"

    def test_no_serve_dispatches_collect_without_override(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["eval", "run", "--no-serve"])
        assert target == "nemo_gym.cli.eval:collect_rollouts"
        assert overrides == []

    def test_readme_collect_rollouts_example(self, monkeypatch: MonkeyPatch) -> None:
        # From resources_servers/my_weather_tool README:
        #   ng_collect_rollouts +agent_name=... +input_jsonl_fpath=... +output_jsonl_fpath=... +limit=1024 +num_repeats=1
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "eval",
                "run",
                "--no-serve",
                "--agent",
                "my_weather_tool_simple_agent",
                "--input",
                "resources_servers/my_weather_tool/data/example.jsonl",
                "--output",
                "resources_servers/my_weather_tool/data/example_rollouts.jsonl",
                "--limit",
                "1024",
                "--num-repeats",
                "1",
            ],
        )
        assert target == "nemo_gym.cli.eval:collect_rollouts"
        assert set(overrides) == {
            "+agent_name=my_weather_tool_simple_agent",
            "+input_jsonl_fpath=resources_servers/my_weather_tool/data/example.jsonl",
            "+output_jsonl_fpath=resources_servers/my_weather_tool/data/example_rollouts.jsonl",
            "+limit=1024",
            "+num_repeats=1",
        }

    def test_readme_model_and_sampling_example(self, monkeypatch: MonkeyPatch) -> None:
        # From the gpt-oss eval example: ++policy_* and ++responses_create_params.* overrides.
        _, overrides = _dispatch_for(
            monkeypatch,
            [
                "eval",
                "run",
                "--model",
                "openai/gpt-oss-120b",
                "--model-url",
                "http://0.0.0.0:10240/v1",
                "--model-api-key",
                "dummy_key",
                "--temperature",
                "1.0",
                "--top-p",
                "1.0",
            ],
        )
        assert set(overrides) == {
            "+policy_model_name=openai/gpt-oss-120b",
            "+policy_base_url=http://0.0.0.0:10240/v1",
            "+policy_api_key=dummy_key",
            "+responses_create_params.temperature=1.0",
            "+responses_create_params.top_p=1.0",
        }

    def test_flags_compose_with_config_and_passthrough(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "eval",
                "run",
                "--no-serve",
                "--config",
                "b.yaml",
                "--agent",
                "a",
                "+responses_create_params.tool_choice=auto",
            ],
        )
        assert target == "nemo_gym.cli.eval:collect_rollouts"
        assert "+config_paths=[b.yaml]" in overrides
        assert "+agent_name=a" in overrides
        assert "+responses_create_params.tool_choice=auto" in overrides  # unknown +override passes through


class TestEvalCompareCommands:
    @pytest.mark.parametrize(
        ("command", "target"),
        [
            ("compare", "nemo_gym.cli.eval:compare"),
            ("compare-suite", "nemo_gym.cli.eval:compare_suite"),
        ],
    )
    def test_commands_dispatch_independently(self, monkeypatch: MonkeyPatch, command: str, target: str) -> None:
        actual_target, overrides = _dispatch_for(monkeypatch, ["eval", command])
        assert actual_target == target
        assert overrides == []

    def test_suite_is_discoverable_in_eval_help(self, monkeypatch: MonkeyPatch, capsys) -> None:
        monkeypatch.setattr(sys, "argv", ["gym", "eval", "--help"])
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 0
        assert "compare-suite" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("command", "accepted", "absent"),
        [
            ("compare", ("--baseline", "--candidates", "--agent", "--confidence-level"), ("--suite", "--level")),
            ("compare-suite", ("--suite", "--confidence-level"), ("--baseline", "--candidates", "--agent", "--level")),
        ],
    )
    def test_command_help_lists_only_its_own_inputs(
        self, monkeypatch: MonkeyPatch, capsys, command: str, accepted: tuple[str, ...], absent: tuple[str, ...]
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["gym", "eval", command, "--help"])
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 0
        help_text = capsys.readouterr().out
        for flag in (*accepted, "--output-dir", "--report-format"):
            assert flag in help_text
        for flag in absent:
            assert flag not in help_text

    @pytest.mark.parametrize(
        ("command", "flag", "value"),
        [
            ("compare", "--suite", "suite.yaml"),
            ("compare", "--level", "suite"),
            ("compare", "--level", "run"),
            ("compare-suite", "--level", "suite"),
            ("compare-suite", "--baseline", "base.jsonl"),
            ("compare-suite", "--candidates", "candidate.jsonl"),
            ("compare-suite", "--baseline-agg-metrics", "base.json"),
            ("compare-suite", "--candidates-agg-metrics", "candidate.json"),
            ("compare-suite", "--agent", "agent"),
            ("compare-suite", "--baseline-agent", "agent"),
            ("compare-suite", "--candidate-agents", "agent"),
        ],
    )
    def test_commands_reject_flags_from_the_other_interface(
        self, monkeypatch: MonkeyPatch, capsys, command: str, flag: str, value: str
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["gym", "eval", command, flag, value])
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 2
        stderr = capsys.readouterr().err
        assert "unrecognized arguments" in stderr
        assert flag in stderr

    @pytest.mark.parametrize("command", ["compare", "compare-suite"])
    def test_both_commands_accept_confidence_level(self, monkeypatch: MonkeyPatch, command: str) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["eval", command, "--confidence-level", "0.9"])
        assert target == f"nemo_gym.cli.eval:{command.replace('-', '_')}"
        assert overrides == ["+confidence_level=0.9"]


class TestEvalExportFlags:
    def test_flags_dispatch_as_hydra_overrides(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "eval",
                "export",
                "--format",
                "atif",
                "--rollouts",
                "rollouts.jsonl",
                "--output-dir",
                "atif",
                "--session-id",
                "evaluation-42",
                "--agent-version",
                "2.3.1",
            ],
        )

        assert target == "nemo_gym.cli.eval:export_run"
        assert set(overrides) == {
            "+exporter=atif",
            "+rollouts_jsonl_fpath='rollouts.jsonl'",
            "+output_dirpath='atif'",
            "+session_id='evaluation-42'",
            "+agent_version='2.3.1'",
        }


class TestEvalExportExporterArgument:
    def test_defaults_to_atif_and_passes_overrides_through_unchanged(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            ["eval", "export", "+rollouts_jsonl_fpath=r.jsonl", "+meta.k=v", "++a=1", "hydra.run.dir=/tmp/log", "~b"],
        )

        assert target == "nemo_gym.cli.eval:export_run"
        assert overrides == [
            "+exporter=atif",
            "+rollouts_jsonl_fpath=r.jsonl",
            "+meta.k=v",
            "++a=1",
            "hydra.run.dir=/tmp/log",
            "~b",
        ]

    def test_a_captured_override_follows_the_translated_flags_for_the_default_exporter(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        _, overrides = _dispatch_for(
            monkeypatch,
            ["eval", "export", "++session_id=override", "--session-id", "original", "--rollouts", "r.jsonl"],
        )

        assert overrides.index("+session_id='original'") < overrides.index("++session_id=override")
        assert overrides[0] == "+exporter=atif"

    def test_positional_exporter_is_passed_as_an_override(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["eval", "export", "atif", "+rollouts_jsonl_fpath=r.jsonl"])

        assert overrides == ["+exporter=atif", "+rollouts_jsonl_fpath=r.jsonl"]

    def test_deprecated_format_flag_still_selects_the_exporter(
        self, monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["eval", "export", "--format", "atif"])

        assert overrides == ["+exporter=atif"]
        assert "`--format` is deprecated" in caplog.text

    def test_unknown_exporter_is_rejected_with_the_choices(
        self, monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture
    ) -> None:
        with pytest.raises(SystemExit):
            _dispatch_for(monkeypatch, ["eval", "export", "nope", "+rollouts_jsonl_fpath=r.jsonl"])

        assert "unknown exporter 'nope'; choose from: atif" in capsys.readouterr().err


class TestEnvTestResourceServerFlag:
    def test_no_target_refuses_instead_of_testing_every_server(self, monkeypatch: MonkeyPatch) -> None:
        with pytest.raises(SystemExit) as exc_info:
            _dispatch_for(monkeypatch, ["env", "test"])
        assert exc_info.value.code == 2

    def test_all_flag_runs_every_server(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["env", "test", "--all"])
        assert target == "nemo_gym.cli.env:test_all"
        assert overrides == []

    @pytest.mark.parametrize("argv", [["--all", "--resources-server", "gpqa"], ["--all", "gpqa"]])
    def test_all_flag_conflicts_with_a_named_target(self, monkeypatch: MonkeyPatch, capsys, argv) -> None:
        with pytest.raises(SystemExit) as exc_info:
            _dispatch_for(monkeypatch, ["env", "test", *argv])
        assert exc_info.value.code == 2
        assert "cannot be combined with a named target" in capsys.readouterr().err

    def test_resource_server_name_translates_to_entrypoint(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["env", "test", "--resources-server", "gpqa"])
        assert target == "nemo_gym.cli.env:test"
        assert overrides == ["+entrypoint=resources_servers/gpqa"]

    def test_direct_entrypoint_override_also_runs_single(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["env", "test", "+entrypoint=resources_servers/gpqa"])
        assert target == "nemo_gym.cli.env:test"
        assert overrides == ["+entrypoint=resources_servers/gpqa"]

    def test_workload_name_runs_manifest_fixture(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["env", "test", "gpqa"])
        assert target == "nemo_gym.cli.env:test_environment_manifest"
        assert overrides == ['+onboarding_name="gpqa"']

    def test_direct_onboarding_name_override_runs_manifest_fixture(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["env", "test", "+onboarding_name=gpqa"])
        assert target == "nemo_gym.cli.env:test_environment_manifest"
        assert overrides == ["+onboarding_name=gpqa"]

    def test_manifest_fixture_flags(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            ["env", "test", "gpqa", "--kind", "benchmark", "--update-expected", "--json"],
        )
        assert target == "nemo_gym.cli.env:test_environment_manifest"
        assert set(overrides) == {
            '+onboarding_name="gpqa"',
            "+catalog_kind=benchmark",
            "+update_expected=true",
            "+json=true",
        }

    @pytest.mark.parametrize(
        "argv",
        [
            ["gpqa", "--resources-server", "mcqa"],
            ["--kind", "benchmark"],
            ["--update-expected"],
            ["--json"],
        ],
    )
    def test_manifest_options_do_not_leak_into_legacy_tests(self, monkeypatch: MonkeyPatch, argv: list[str]) -> None:
        monkeypatch.setattr(sys, "argv", ["gym", "env", "test", *argv])
        with pytest.raises(SystemExit):
            main()


class TestDatasetFlags:
    def test_upload_hf_default(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            ["dataset", "upload", "-i", "data/train.jsonl", "--name", "my_ds", "--split", "train", "--create-pr"],
        )
        assert target == "nemo_gym.cli.dataset:upload_jsonl_dataset_to_hf_cli"
        assert set(overrides) == {
            "+input_jsonl_fpath=data/train.jsonl",
            "+dataset_name=my_ds",
            "+split=train",
            "+create_pr=true",
        }

    def test_upload_gitlab(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "dataset",
                "upload",
                "--storage",
                "gitlab",
                "-i",
                "data/train.jsonl",
                "--name",
                "my_ds",
                "--revision",
                "0.0.1",
            ],
        )
        assert target == "nemo_gym.cli.dataset:upload_jsonl_dataset_cli"
        overrides.remove(
            "+revision=0.0.1"
        )  # we set both version and revision because GitLab and HF use different keys
        assert set(overrides) == {
            "+input_jsonl_fpath=data/train.jsonl",
            "+dataset_name=my_ds",
            "+version=0.0.1",
        }

    def test_download_hf_default(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "dataset",
                "download",
                "--repo-id",
                "org/my_ds",
                "--artifact",
                "train.jsonl",
                "--output-dir",
                "./data",
                "--split",
                "train",
            ],
        )
        assert target == "nemo_gym.cli.dataset:download_jsonl_dataset_from_hf_cli"
        assert set(overrides) == {
            "+repo_id=org/my_ds",
            "+artifact_fpath=train.jsonl",
            "+output_dirpath=./data",
            "+split=train",
        }

    def test_download_gitlab(self, monkeypatch: MonkeyPatch) -> None:
        # On download, --revision is GitLab-only and maps to +version (HF download has no revision field).
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "dataset",
                "download",
                "--storage",
                "gitlab",
                "--name",
                "my_ds",
                "--revision",
                "0.0.1",
                "--artifact",
                "train.jsonl",
                "-o",
                "./train.jsonl",
            ],
        )
        assert target == "nemo_gym.cli.dataset:download_jsonl_dataset_cli"
        assert set(overrides) == {
            "+dataset_name=my_ds",
            "+version=0.0.1",
            "+artifact_fpath=train.jsonl",
            "+output_fpath=./train.jsonl",
        }

    def test_rm(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["dataset", "rm", "--name", "my_ds"])
        assert target == "nemo_gym.cli.dataset:delete_jsonl_dataset_from_gitlab_cli"
        assert overrides == ["+dataset_name=my_ds"]

    def test_migrate_revision_maps_to_hf_revision(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            ["dataset", "migrate", "-i", "data/train.jsonl", "--name", "my_ds", "--revision", "r1", "--create-pr"],
        )
        assert target == "nemo_gym.cli.dataset:upload_jsonl_dataset_to_hf_and_delete_gitlab_cli"
        assert set(overrides) == {
            "+input_jsonl_fpath=data/train.jsonl",
            "+dataset_name=my_ds",
            "+revision=r1",
            "+create_pr=true",
        }

    def test_render(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch, ["dataset", "render", "-i", "raw.jsonl", "--prompt-config", "p.yaml", "-o", "out.jsonl"]
        )
        assert target == "nemo_gym.cli.dataset:materialize_prompts_cli"
        assert set(overrides) == {
            "+input_jsonl_fpath=raw.jsonl",
            "+prompt_config=p.yaml",
            "+output_jsonl_fpath=out.jsonl",
        }

    def test_collate(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "dataset",
                "collate",
                "--config",
                "c.yaml",
                "--mode",
                "train_preparation",
                "--output-dir",
                "./prep",
                "--download",
            ],
        )
        assert target == "nemo_gym.cli.dataset:prepare_data"
        assert set(overrides) == {
            "+config_paths=[c.yaml]",
            "+mode=train_preparation",
            "+output_dirpath=./prep",
            "+should_download=true",
        }

    def test_bool_flags_omitted_when_unset(self, monkeypatch: MonkeyPatch) -> None:
        # --create-pr not passed -> no +create_pr override leaks in.
        _, overrides = _dispatch_for(monkeypatch, ["dataset", "upload", "--input", "d.jsonl", "--name", "my_ds"])
        assert set(overrides) == {"+input_jsonl_fpath=d.jsonl", "+dataset_name=my_ds"}

    def test_collate_mode_rejects_invalid_choice(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["gym", "dataset", "collate", "--mode", "bogus"])
        with pytest.raises(SystemExit):
            main()


class TestEvalAggregateFlags:
    def test_aggregate_flags(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "eval",
                "aggregate",
                "-i",
                "results/rollouts-*.jsonl",
                "-o",
                "out.jsonl",
                "--no-health-check",
                "--health-check-workers",
                "3",
                "--health-check-ignore",
                "model_call_missing_token_counts,model_call_zero_completion_tokens",
            ],
        )
        assert target == "nemo_gym.cli.eval:aggregate_rollouts"
        assert set(overrides) == {
            "+input_glob='results/rollouts-*.jsonl'",
            "+output_jsonl_fpath=out.jsonl",
            "+disable_health_check=true",
            "+health_check_workers=3",
            '+health_check_ignored_checks=["model_call_missing_token_counts","model_call_zero_completion_tokens"]',
        }

    def test_comma_separated_input_glob_is_one_string_override(self, monkeypatch: MonkeyPatch) -> None:
        # The flag help offers comma-separated globs. Left unquoted, Hydra reads `a,b` as a sweep and
        # `gym eval aggregate` fails with "Ambiguous value for argument" before reading any shard.
        _, overrides = _dispatch_for(monkeypatch, ["eval", "aggregate", "-i", "a/*.jsonl,b/*.jsonl"])
        assert overrides == ["+input_glob='a/*.jsonl,b/*.jsonl'"]
        parsed = OverridesParser.create().parse_override(overrides[0])
        assert not parsed.is_sweep_override()
        assert parsed.value() == "a/*.jsonl,b/*.jsonl"


class TestFriendlyValidationError:
    """No flag is argparse-required (every value can also be supplied as a Hydra `+key=value` override).
    A missing required value therefore surfaces from the command's own model_validate as a pydantic
    ValidationError, which the router renders as a concise message + exit 2 instead of a raw traceback."""

    def test_format_lists_missing_and_invalid_fields(self) -> None:
        from pydantic import ValidationError

        from nemo_gym.cli.main import _handle_pydantic_validation_error
        from nemo_gym.config.config_types import BaseNeMoGymCLIConfig

        # A CLI config (so it passes the scoping check) with one missing and one invalid field.
        class _Model(BaseNeMoGymCLIConfig):
            required_path: str
            count: int

        class _FakeParser:
            message: str = ""

            def error(self, message: str) -> None:
                self.message = message

        recorder = _FakeParser()
        try:
            _Model.model_validate({"count": "not-an-int"})
        except ValidationError as exc:
            _handle_pydantic_validation_error(exc, recorder)

        assert "missing required configuration: required_path" in recorder.message
        assert "+required_path=<value>" in recorder.message
        assert "invalid configuration: count" in recorder.message

    def test_validation_error_from_dispatch_is_rendered_cleanly(self, monkeypatch: MonkeyPatch, capsys) -> None:
        from nemo_gym.config.config_types import BaseNeMoGymCLIConfig

        # A CLI config (BaseNeMoGymCLIConfig subclass) failing validation is the user's mistake -> friendly.
        class _Config(BaseNeMoGymCLIConfig):
            materialized_inputs_jsonl_fpath: str

        def _raise_validation_error(target: str, overrides: list[str]) -> None:
            _Config.model_validate({})  # missing required field -> ValidationError

        monkeypatch.setattr(cli_main, "dispatch", _raise_validation_error)
        monkeypatch.setattr(sys, "argv", ["gym", "eval", "aggregate"])

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 2
        err = capsys.readouterr().err
        assert "gym eval aggregate: error:" in err
        assert "missing required configuration: materialized_inputs_jsonl_fpath" in err

    def test_non_config_validation_error_is_reraised(self, monkeypatch: MonkeyPatch) -> None:
        # A ValidationError from a non-CLI-config model (e.g. a server response validated deep inside a
        # command) is a real error, not a user-config mistake: it must propagate, not be rendered as a
        # misleading "invalid configuration".
        from pydantic import BaseModel, ValidationError

        class _ServerResponse(BaseModel):  # NOT a BaseNeMoGymCLIConfig subclass
            count: int

        def _raise_validation_error(target: str, overrides: list[str]) -> None:
            _ServerResponse.model_validate({"count": "not-an-int"})

        monkeypatch.setattr(cli_main, "dispatch", _raise_validation_error)
        monkeypatch.setattr(sys, "argv", ["gym", "eval", "run"])

        with pytest.raises(ValidationError):
            main()

    # #2686: BaseServerConfig is not a CLI config, so the router keeps re-raising its ValidationError (test above).
    # The parser therefore reports a bad head_server value as a ConfigError at the source, which every command
    # turns into a single `Error:` line and exit 1 before any server (or Ray) starts.

    def _run_real_cli_with_a_malformed_head_server(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, capsys, argv: list[str]
    ) -> str:
        """Drive the real router + config parse for `gym <argv> ++head_server.port=notanint`; return stdout."""
        monkeypatch.setenv("COLUMNS", "1000")  # rich soft-wraps at 80 columns off-TTY, splitting the message
        # env.yaml is read from cwd before the install root, so an empty one shadows a developer's own.
        (tmp_path / "env.yaml").write_text("")
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)
        monkeypatch.setattr(gc, "_GLOBAL_CONFIG_DICT", None)
        monkeypatch.setattr(sys, "argv", ["gym", *argv, "++head_server.port=notanint"])

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert "Error:" in captured.out
        assert "head_server.port" in captured.out
        assert "Traceback" not in captured.out + captured.err
        return captured.out

    @pytest.mark.parametrize(
        "argv",
        [
            ["env", "validate"],  # printed "Config is valid." before the fix
            ["env", "resolve"],  # dumped `port: notanint` and exited 0 before the fix
            ["eval", "run", "--no-serve", "--agent", "simple_agent", "-i", "in.jsonl", "-o", "out"],  # raw traceback
        ],
        ids=["env-validate", "env-resolve", "eval-run-no-serve"],
    )
    def test_malformed_head_server_override_is_a_config_error_not_a_traceback(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, capsys, argv: list[str]
    ) -> None:
        # A real row, so that without the fix `eval run` gets past its input checks to the head-server lookup.
        (tmp_path / "in.jsonl").write_text(
            json.dumps({"responses_create_params": {"input": [{"role": "user", "content": "hi"}]}}) + "\n"
        )

        out = self._run_real_cli_with_a_malformed_head_server(monkeypatch, tmp_path, capsys, argv)

        assert "Config is valid" not in out

    def test_malformed_head_server_is_rejected_before_any_server_starts(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, capsys
    ) -> None:
        # The issue's headline: `gym env start` used to initialise Ray and spawn the head server, then die on the
        # bad value inside HeadServer.run_webserver. `run` now fails in its config parse, before ServerSupervisor exists.
        import nemo_gym.cli.env as cli_env

        class _NoServerMayStart:
            def __init__(self, *args, **kwargs) -> None:
                raise AssertionError("ServerSupervisor must not be built for a malformed head_server")

        monkeypatch.setattr(cli_env, "ServerSupervisor", _NoServerMayStart)
        monkeypatch.setattr(
            nemo_gym.server_runtime.supervisor.server_supervisor, "ServerSupervisor", _NoServerMayStart
        )

        self._run_real_cli_with_a_malformed_head_server(monkeypatch, tmp_path, capsys, ["env", "start"])

    # #4710: the `gym dataset` entrypoints wear @exit_cleanly_on_config_error and the prompt loader raises
    # ConfigErrors, so a mistyped path or a broken prompt file is one `Error:` line and exit 1, not a traceback.

    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            (
                ["dataset", "collate", "--config", "missing_config.yaml", "--output-dir", "out"],
                "config_paths entry 'missing_config.yaml' was not found",
            ),
            (
                ["dataset", "render", "-i", "in.jsonl", "--prompt-config", "missing_prompt.yaml", "-o", "out.jsonl"],
                "Prompt config 'missing_prompt.yaml' was not found",
            ),
            (
                ["dataset", "render", "-i", "in.jsonl", "--prompt-config", "no_user.yaml", "-o", "out.jsonl"],
                "and an optional `system` string (user: Field required)",
            ),
            (
                ["dataset", "render", "-i", "in.jsonl", "--prompt-config", "bad.yaml", "-o", "out.jsonl"],
                "is not valid YAML",
            ),
            (
                ["dataset", "render", "-i", "missing.jsonl", "--prompt-config", "good.yaml", "-o", "out.jsonl"],
                "Input file not found: 'missing.jsonl' (--input)",
            ),
        ],
        ids=[
            "collate-missing-config",
            "render-missing-prompt-config",
            "render-prompt-without-user",
            "render-invalid-yaml",
            "render-missing-input",
        ],
    )
    def test_dataset_config_mistake_is_a_clean_error_not_a_traceback(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, capsys, request, argv: list[str], expected: str
    ) -> None:
        from nemo_gym.data.prompt import load_prompt_config

        # The loader caches by the path string, and these relative names would otherwise outlive this tmp_path.
        load_prompt_config.cache_clear()
        request.addfinalizer(load_prompt_config.cache_clear)
        monkeypatch.setenv("COLUMNS", "1000")  # rich soft-wraps at 80 columns off-TTY, splitting the message
        (tmp_path / "env.yaml").write_text("")  # shadows a developer's own env.yaml, which is read from cwd first
        (tmp_path / "in.jsonl").write_text(json.dumps({"question": "1+1?"}) + "\n")
        (tmp_path / "good.yaml").write_text('user: "{question}"\n')
        (tmp_path / "no_user.yaml").write_text("system: hi\n")
        (tmp_path / "bad.yaml").write_text("user: [unclosed\n")
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, raising=False)
        monkeypatch.delenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, raising=False)
        monkeypatch.setattr(gc, "_GLOBAL_CONFIG_DICT", None)
        monkeypatch.setattr(sys, "argv", ["gym", *argv])

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert "Error:" in captured.out
        assert expected in captured.out
        assert "Traceback" not in captured.out + captured.err
        assert not (tmp_path / "out.jsonl").exists()


class TestDispatch:
    """Exercise the real `dispatch` (every router test above stubs it), so argv rewriting and
    module/attribute resolution are actually covered."""

    def test_dispatch_imports_target_and_rewrites_argv(self, monkeypatch: MonkeyPatch) -> None:
        # Direct unit test of dispatch (no parser): it splits "module:func", imports the module,
        # resolves the attribute, rewrites sys.argv to argv[0] + overrides, then calls the target.
        # A synthetic module registered in sys.modules keeps this decoupled from any real target.
        captured: dict = {}

        def recorder() -> None:
            captured["argv"] = list(sys.argv)

        fake_module = types.ModuleType("my_module.my_submodule")
        fake_module.my_function = recorder
        monkeypatch.setitem(sys.modules, "my_module.my_submodule", fake_module)
        # argv starts with the parsed command tokens; dispatch must drop them but keep argv[0].
        monkeypatch.setattr(sys, "argv", ["my_command", "subcommand", "--some-flag", "some-value"])
        cli_main.dispatch("my_module.my_submodule:my_function", ["+a=1", "+b=2"])
        assert captured["argv"] == ["my_command", "+a=1", "+b=2"]

    def test_main_to_dispatch_end_to_end(self, monkeypatch: MonkeyPatch) -> None:
        # Drive dispatch from main() with only the leaf target stubbed: the target string is split,
        # the module is imported, the attribute is resolved, and sys.argv is rewritten for real.
        # Mix `--flag` asset selectors (translated and coalesced into +config_paths) with raw
        # `+`/`++` Hydra passthroughs.
        captured: dict = {}

        def recorder() -> None:
            captured["argv"] = list(sys.argv)

        monkeypatch.setattr("nemo_gym.cli.eval.e2e_rollout_collection", recorder)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "gym",
                "eval",
                "run",
                "--benchmark",
                "aime24",
                "--model-type",
                "openai_model",
                "++responses_create_params.reasoning.effort=low",
                "+wandb_project=gym-dev",
            ],
        )
        main()
        # dispatch drops the parsed command tokens, keeping argv[0] and the resolved overrides.
        assert captured["argv"][0] == "gym"
        config_paths, others = _split_overrides(captured["argv"][1:])
        assert any(p.endswith("benchmarks/aime24/config.yaml") for p in config_paths)
        assert any(p.endswith("responses_api_models/openai_model/configs/openai_model.yaml") for p in config_paths)
        assert others == {"++responses_create_params.reasoning.effort=low", "+wandb_project=gym-dev"}

    def test_dispatch_raises_on_unresolvable_attribute(self, monkeypatch: MonkeyPatch) -> None:
        # A typo in a Command target must surface as a resolution error, not silently no-op.
        monkeypatch.setattr(sys, "argv", ["gym"])
        with pytest.raises(AttributeError):
            cli_main.dispatch("nemo_gym.cli.eval:no_such_function", [])


class TestEvalProfileFlags:
    def test_profile_flags(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch, ["eval", "profile", "--inputs", "in.jsonl", "--rollouts", "r.jsonl"]
        )
        assert target == "nemo_gym.cli.eval:reward_profile"
        assert set(overrides) == {
            "+materialized_inputs_jsonl_fpath=in.jsonl",
            "+rollouts_jsonl_fpath=r.jsonl",
        }

    def test_profile_does_not_accept_config(self, monkeypatch: MonkeyPatch) -> None:
        # reward_profile reads file paths, not config_paths, so --config is not offered and is rejected.
        monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: None)
        monkeypatch.setattr(sys, "argv", ["gym", "eval", "profile", "--config", "x.yaml"])
        with pytest.raises(SystemExit):
            main()


class TestDatasetValidateFlags:
    @pytest.mark.parametrize(
        "name",
        [
            "current(1).jsonl",
            "current,failed.jsonl",
            "plain.jsonl",
            "résumé.jsonl",
            "日本語.jsonl",
            r"dir\name.jsonl",
            r"C:\Users\me\out.jsonl",
            "it's.jsonl",
            r"a\'b.jsonl",
            r"trail\\",
        ],
    )
    def test_output_reaches_the_validation_run_quoted(self, monkeypatch: MonkeyPatch, name: str) -> None:
        # The file name is not a Hydra expression: unquoted, `(` is a parse error and `,` is ambiguous. It is
        # also not JSON: Hydra keeps `\uXXXX` and a doubled backslash literally, so the override must parse
        # back to the exact name the user typed, Unicode and backslashes included.

        captured: list = []
        monkeypatch.setattr(cli_eval, "validate_target", lambda args, overrides: captured.append(overrides))
        monkeypatch.setattr(sys, "argv", ["gym", "dataset", "validate", "tasks", "--output", name])
        main()
        assert len(captured) == 1 and len(captured[0]) == 1
        assert captured[0][0].startswith("+output_jsonl_fpath='")
        parsed = OverridesParser.create().parse_overrides(captured[0])[0]
        assert (parsed.key_or_group, parsed.value()) == ("output_jsonl_fpath", name)


class TestEvalReverifyFlags:
    @pytest.mark.parametrize(
        "flag_argv, expected_override",
        [
            (["--input-format", "atif"], "+input_format=atif"),
            (["--inputs", "in.jsonl"], "+materialized_inputs_jsonl_fpath=in.jsonl"),
            (["--rollouts", "r.jsonl"], "+rollouts_jsonl_fpath=r.jsonl"),
            (["--atif-manifest", "manifest.jsonl"], "+atif_manifest_jsonl_fpath=manifest.jsonl"),
            (["--output", "out.jsonl"], "+output_jsonl_fpath=out.jsonl"),
            (["-o", "out.jsonl"], "+output_jsonl_fpath=out.jsonl"),
            (["--concurrency", "10"], "+num_samples_in_parallel=10"),
            (["--limit", "50"], "+limit=50"),
            (["--force"], "+force=true"),
            (["--overwrite"], "+overwrite=true"),
            (["--resume"], "+resume_from_cache=true"),
            (["--disable-aggregation"], "+disable_aggregation=true"),
            (["--judge-failed-only"], "+judge_failed_only=true"),
            (["--append"], "+append=true"),
        ],
    )
    def test_flag_maps_to_single_override(self, monkeypatch: MonkeyPatch, flag_argv, expected_override) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["eval", "reverify", *flag_argv])
        assert overrides == [expected_override]

    def test_unset_flags_contribute_nothing(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["eval", "reverify"])
        assert overrides == []

    def test_dispatches_to_reverify_rollouts(self, monkeypatch: MonkeyPatch) -> None:
        target, _ = _dispatch_for(monkeypatch, ["eval", "reverify"])
        assert target == "nemo_gym.cli.eval:reverify_rollouts"

    def test_all_flags_compose(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(
            monkeypatch,
            [
                "eval",
                "reverify",
                "--inputs",
                "inputs.jsonl",
                "--rollouts",
                "rollouts.jsonl",
                "--output",
                "out.jsonl",
                "--concurrency",
                "10",
                "--limit",
                "50",
                "--force",
                "--overwrite",
                "--resume",
                "--disable-aggregation",
                "--judge-failed-only",
            ],
        )
        assert set(overrides) == {
            "+materialized_inputs_jsonl_fpath=inputs.jsonl",
            "+rollouts_jsonl_fpath=rollouts.jsonl",
            "+output_jsonl_fpath=out.jsonl",
            "+num_samples_in_parallel=10",
            "+limit=50",
            "+force=true",
            "+overwrite=true",
            "+resume_from_cache=true",
            "+disable_aggregation=true",
            "+judge_failed_only=true",
        }


class TestEnvRunFlags:
    def test_model_flags(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "env",
                "start",
                "--config",
                "c.yaml",
                "--model",
                "gpt",
                "--model-url",
                "http://x",
                "--model-api-key",
                "k",
            ],
        )
        assert target == "nemo_gym.cli.env:run"
        assert set(overrides) == {
            "+config_paths=[c.yaml]",
            "+policy_model_name=gpt",
            "+policy_base_url=http://x",
            "+policy_api_key=k",
        }


class TestModelFlag:
    """`--model` is the single served-model identifier (name, HF id, or local checkpoint path) for any backend."""

    def test_local_vllm_deployment_flow(self, monkeypatch: MonkeyPatch) -> None:
        # The deployment invocation: select the local vLLM server type and pass the checkpoint to serve via --model.
        _, overrides = _dispatch_for(
            monkeypatch,
            ["eval", "run", "--model-type", "local_vllm_model", "--model", "Qwen/Qwen3-8B"],
        )
        paths, others = _split_overrides(overrides)
        assert paths == {str(WORKING_DIR / "responses_api_models/local_vllm_model/configs/local_vllm_model.yaml")}
        assert others == {"+policy_model_name=Qwen/Qwen3-8B"}

    def test_short_alias_on_env_run(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["env", "start", "-m", "/ckpt/path"])
        assert overrides == ["+policy_model_name=/ckpt/path"]


class TestEnvInitFlags:
    def test_resource_server_translates_to_entrypoint(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["env", "init", "--resources-server", "my_server"])
        assert target == "nemo_gym.cli.env:init_resources_server"
        assert overrides == ["+entrypoint=resources_servers/my_server"]

    @pytest.mark.parametrize("flag, kind", [("--environment", "environment"), ("--benchmark", "benchmark")])
    def test_workload_target_dispatches_to_new_scaffold(self, monkeypatch: MonkeyPatch, flag: str, kind: str) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["env", "init", flag, "sample"])
        assert target == "nemo_gym.cli.env:init_environment"
        assert overrides == [f"+scaffold_kind={kind}", '+scaffold_name="sample"']

    def test_direct_scaffold_kind_override_dispatches_to_new_scaffold(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            ["env", "init", "+scaffold_kind=environment", "+scaffold_name=sample"],
        )
        assert target == "nemo_gym.cli.env:init_environment"
        assert overrides == ["+scaffold_kind=environment", "+scaffold_name=sample"]

    def test_workload_scaffold_flags(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "env",
                "init",
                "--benchmark",
                "sample",
                "--profile",
                "custom-gym-verifier",
                "--reuse-verifier",
                "shared",
                "--reward-range",
                "-1",
                "1",
                "--lower-is-better",
            ],
        )
        assert target == "nemo_gym.cli.env:init_environment"
        assert set(overrides) == {
            "+scaffold_kind=benchmark",
            '+scaffold_name="sample"',
            "+profile=custom-gym-verifier",
            "+reuse_verifier='shared'",
            "+reward_range=[-1.0,1.0]",
            "+higher_is_better=false",
        }

    @pytest.mark.parametrize(
        "argv",
        [
            ["--environment", "one", "--benchmark", "two"],
            ["--higher-is-better", "--lower-is-better"],
            ["--environment", "one", "--resources-server", "two"],
        ],
    )
    def test_mutually_exclusive_flags_are_rejected(self, monkeypatch: MonkeyPatch, argv: list[str]) -> None:
        monkeypatch.setattr(sys, "argv", ["gym", "env", "init", *argv])
        with pytest.raises(SystemExit):
            main()

    def test_profile_is_closed(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["gym", "env", "init", "--environment", "sample", "--profile", "other"])
        with pytest.raises(SystemExit):
            main()

    def test_yaml_scalar_like_name_stays_a_string(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["env", "init", "--environment", "true"])
        parsed = OverridesParser.create().parse_overrides(overrides)[1]
        assert parsed.value() == "true"

    def test_scaffold_options_are_rejected_for_legacy_init(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(
            sys,
            "argv",
            ["gym", "env", "init", "--resources-server", "sample", "--profile", "custom-gym-verifier"],
        )
        with pytest.raises(SystemExit):
            main()


class TestEnvValidateOnboardingFlags:
    def test_name_selects_manifest_backed_workload(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["env", "validate", "gpqa", "--kind", "benchmark"])
        assert target == "nemo_gym.cli.env:validate"
        assert set(overrides) == {'+onboarding_name="gpqa"', "+catalog_kind=benchmark"}

    def test_manifest_sync_and_json_flags(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            ["env", "validate", "--manifest", "benchmarks/gpqa/manifest.yaml", "--sync", "--json"],
        )
        assert target == "nemo_gym.cli.env:validate"
        assert set(overrides) == {
            "+manifest_path='benchmarks/gpqa/manifest.yaml'",
            "+sync=true",
            "+json=true",
        }


class TestEnvPublishFlags:
    def test_name_kind_and_json(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            ["env", "publish", "gpqa", "--kind", "benchmark", "--json"],
        )
        assert target == "nemo_gym.cli.env:publish_environment_manifest"
        assert set(overrides) == {
            '+onboarding_name="gpqa"',
            "+catalog_kind=benchmark",
            "+json=true",
        }


class TestEnvPackagesFlags:
    def test_flags(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["env", "packages", "--resources-server", "gpqa", "--outdated"])
        assert target == "nemo_gym.cli.env:pip_list"
        assert set(overrides) == {
            "+entrypoint=resources_servers/gpqa",
            "+outdated=true",
        }


class TestJsonFlag:
    @pytest.mark.parametrize(
        "argv, expected_target",
        [
            (["list", "benchmarks", "--json"], "nemo_gym.cli.env:list_environments"),
            (["list", "agents", "--json"], "nemo_gym.cli.agents:list_agents"),
            (["list", "models", "--json"], "nemo_gym.cli.models:list_models"),
            (["env", "status", "--json"], "nemo_gym.cli.env:status"),
        ],
    )
    def test_json_becomes_config_override(self, monkeypatch: MonkeyPatch, argv, expected_target) -> None:
        # Reporting commands surface --json as the reserved `json` config key, read centrally by cli.output.emit.
        target, overrides = _dispatch_for(monkeypatch, argv)
        assert target == expected_target
        expected = ["+catalog_kind=benchmark", "+json=true"] if argv[:2] == ["list", "benchmarks"] else ["+json=true"]
        assert overrides == expected

    def test_no_json_no_override(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["list", "benchmarks"])
        assert overrides == ["+catalog_kind=benchmark"]

    @pytest.mark.parametrize(
        "argv, expected_target",
        [
            (["--json", "list", "benchmarks"], "nemo_gym.cli.env:list_environments"),
            (["--json", "list", "agents"], "nemo_gym.cli.agents:list_agents"),
            (["--json", "env", "status"], "nemo_gym.cli.env:status"),
            (["--json", "search", "math"], "nemo_gym.cli.env:list_environments"),
        ],
    )
    def test_json_before_subcommand_applies(self, monkeypatch: MonkeyPatch, argv, expected_target) -> None:
        # `gym --json list benchmarks` must behave like `gym list benchmarks --json`, not drop the flag.
        target, overrides = _dispatch_for(monkeypatch, argv)
        assert target == expected_target
        assert "+json=true" in overrides

    def test_json_before_subcommand_matches_trailing_form(self, monkeypatch: MonkeyPatch) -> None:
        leading = _dispatch_for(monkeypatch, ["--json", "list", "benchmarks"])
        trailing = _dispatch_for(monkeypatch, ["list", "benchmarks", "--json"])
        assert leading == trailing

    def test_json_rejected_for_command_without_json_output(self, monkeypatch: MonkeyPatch) -> None:
        # Silently dropping it is what made this a bug; a command with no JSON output must say so.
        with pytest.raises(SystemExit) as exc_info:
            _dispatch_for(monkeypatch, ["--json", "env", "start", "--resources-server", "mcqa"])
        assert exc_info.value.code == 2

    def test_json_still_applies_to_version(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["--version", "--json"])
        assert overrides == ["+json=true"]


class TestSearch:
    def test_search_query_only_defaults_to_unified_environment_catalog(self, monkeypatch: MonkeyPatch) -> None:
        # `gym search <query>` (no type) searches the unified environment catalog.
        target, overrides = _dispatch_for(monkeypatch, ["search", "math"])
        assert target == "nemo_gym.cli.env:list_environments"
        assert overrides == ["+query='math'"]

    @pytest.mark.parametrize(
        "component_type, expected_target, expected_kind",
        [
            ("benchmarks", "nemo_gym.cli.env:list_environments", "benchmark"),
            ("environments", "nemo_gym.cli.env:list_environments", "environment"),
            ("agents", "nemo_gym.cli.agents:list_agents", None),
            ("models", "nemo_gym.cli.models:list_models", None),
            ("resources-servers", "nemo_gym.cli.resources_servers:list_resources_servers", None),
        ],
    )
    def test_search_type_routes_to_that_listing(
        self, monkeypatch, component_type, expected_target, expected_kind
    ) -> None:
        # `gym search <type> <query>` runs that type's listing, filtered by the query.
        target, overrides = _dispatch_for(monkeypatch, ["search", component_type, "swe"])
        assert target == expected_target
        assert overrides == ([f"+catalog_kind={expected_kind}"] if expected_kind else []) + ["+query='swe'"]

    def test_search_json(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["search", "math", "--json"])
        assert set(overrides) == {"+query='math'", "+json=true"}

    @pytest.mark.parametrize(
        "query", ["(A)", "a b", "[x]", "A|B", '"quoted" task', "it's", "résumé", r"back\slash", r"ends\\"]
    )
    def test_search_query_with_special_chars_is_hydra_safe(self, monkeypatch: MonkeyPatch, query) -> None:
        # The query is quoted so Hydra's override grammar accepts characters that are otherwise syntax,
        # e.g. `gym search agents "(A)"` used to raise an override parse error. The quoted override must
        # both be valid Hydra and round-trip back to the original query string, Unicode and backslashes too.
        _, overrides = _dispatch_for(monkeypatch, ["search", "agents", query])
        assert len(overrides) == 1 and overrides[0].startswith("+query='")
        parsed = OverridesParser.create().parse_overrides(overrides)[0]
        assert parsed.value() == query

    def test_version_json_dispatches_with_override(self, monkeypatch: MonkeyPatch) -> None:
        # `gym --version --json` is the top-level path; it still forwards +json=true to the version command.
        target, overrides = _dispatch_for(monkeypatch, ["--version", "--json"])
        assert target == "nemo_gym.cli.general:version"
        assert overrides == ["+json=true"]

    def test_env_packages_json_maps_to_uv_format(self, monkeypatch: MonkeyPatch) -> None:
        # env packages delegates to `uv pip list`, so --json maps onto its own --format=json rather than +json=true.
        target, overrides = _dispatch_for(monkeypatch, ["env", "packages", "--resources-server", "mcqa", "--json"])
        assert target == "nemo_gym.cli.env:pip_list"
        assert set(overrides) == {"+entrypoint=resources_servers/mcqa", "+format=json"}

    def test_env_packages_without_json(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["env", "packages", "--resources-server", "mcqa"])
        assert overrides == ["+entrypoint=resources_servers/mcqa"]


class TestVerboseFlag:
    @pytest.mark.parametrize("flag", ["-v", "--verbose"])
    def test_verbose_injects_config_override(self, monkeypatch: MonkeyPatch, flag: str) -> None:
        # --verbose flows through the config (so it reaches servers), not just the local logger.
        _, overrides = _dispatch_for(monkeypatch, ["env", "status", flag])
        assert overrides == ["+verbose=true"]

    def test_no_verbose_no_override(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["env", "status"])
        assert overrides == []

    def test_verbose_prepended_before_other_overrides(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["eval", "run", "--no-serve", "--verbose", "--agent", "a", "+x=1"])
        assert "+verbose=true" in overrides
        assert "+agent_name=a" in overrides
        assert "+x=1" in overrides

    def test_config_verbose_sets_debug_on_load(self, monkeypatch: MonkeyPatch) -> None:
        # The server-side path: a config carrying `verbose` (forwarded via env var) raises the log level.
        monkeypatch.setattr(gc, "_GLOBAL_CONFIG_DICT", None)
        monkeypatch.setenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, "verbose: true\nsome_server: {}\n")
        root = logging.getLogger()
        original = root.level
        try:
            root.setLevel(logging.WARNING)
            gc.get_global_config_dict()
            assert root.level == logging.DEBUG
        finally:
            root.setLevel(original)

    def test_config_without_verbose_keeps_level(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(gc, "_GLOBAL_CONFIG_DICT", None)
        monkeypatch.setenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, "some_server: {}\n")
        root = logging.getLogger()
        original = root.level
        try:
            root.setLevel(logging.WARNING)
            gc.get_global_config_dict()
            assert root.level == logging.WARNING
        finally:
            root.setLevel(original)


class TestAssetSelectors:
    """Named selectors (--benchmark, --resources-server, --model-type) that resolve a name to a default config path.

    Each example mirrors a real invocation from the docs/READMEs, so the sugar stays faithful to the documented
    config paths it replaces. The legacy `+config_paths=[...]` form each one is derived from is cited inline.
    """

    @pytest.mark.parametrize(
        "argv, expected_config",
        [
            # benchmarks/gsm8k/README.md: ng_prepare_benchmark "+config_paths=[benchmarks/gsm8k/config.yaml]"
            (["eval", "prepare", "--benchmark", "gsm8k"], "benchmarks/gsm8k/config.yaml"),
            # benchmarks/aime25-x/README.md: ng_prepare_benchmark "+config_paths=[benchmarks/aime25-x/config.yaml]"
            (["eval", "prepare", "--benchmark", "aime25-x"], "benchmarks/aime25-x/config.yaml"),
            # benchmarks/gpqa/README.md: ng_run "+config_paths=[benchmarks/gpqa/config.yaml]" (start a benchmark's servers)
            (["env", "start", "--benchmark", "gpqa"], "benchmarks/gpqa/config.yaml"),
            # README.md / quickstart.mdx: resources_servers/mcqa/configs/mcqa.yaml
            (["env", "start", "--resources-server", "mcqa"], "resources_servers/mcqa/configs/mcqa.yaml"),
            # model-server/vllm.mdx: resources_servers/example_multi_step/configs/example_multi_step.yaml
            (
                ["env", "start", "--resources-server", "example_multi_step"],
                "resources_servers/example_multi_step/configs/example_multi_step.yaml",
            ),
            # README.md / quickstart.mdx: responses_api_models/openai_model/configs/openai_model.yaml
            (
                ["env", "start", "--model-type", "openai_model"],
                "responses_api_models/openai_model/configs/openai_model.yaml",
            ),
            # model-server/vllm.mdx: responses_api_models/vllm_model/configs/vllm_model.yaml
            (
                ["env", "start", "--model-type", "vllm_model"],
                "responses_api_models/vllm_model/configs/vllm_model.yaml",
            ),
        ],
    )
    def test_name_resolves_to_config_path(self, monkeypatch: MonkeyPatch, argv, expected_config) -> None:
        _, overrides = _dispatch_for(monkeypatch, argv)
        assert overrides == [f"+config_paths=[{WORKING_DIR / (expected_config)}]"]

    @pytest.mark.parametrize(
        "argv, expected_configs",
        [
            (
                # multi-environment-training.mdx: start two training environments together.
                ["env", "start", "--resources-server", "example_single_tool_call", "--resources-server", "mcqa"],
                [
                    "resources_servers/example_single_tool_call/configs/example_single_tool_call.yaml",
                    "resources_servers/mcqa/configs/mcqa.yaml",
                ],
            ),
            (
                ["eval", "run", "--benchmark", "gsm8k", "--benchmark", "gpqa"],
                ["benchmarks/gsm8k/config.yaml", "benchmarks/gpqa/config.yaml"],
            ),
        ],
    )
    def test_composable_selector_accumulates(self, monkeypatch: MonkeyPatch, argv, expected_configs) -> None:
        # These feed the same +config_paths list as --config, so repeating one composes rather than replaces.
        _, overrides = _dispatch_for(monkeypatch, argv)
        paths, _ = _split_overrides(overrides)
        assert paths == {str(WORKING_DIR / config) for config in expected_configs}

    def test_quickstart_resource_server_plus_model(self, monkeypatch: MonkeyPatch) -> None:
        # README.md / quickstart.mdx:
        #   ng_run "+config_paths=[resources_servers/mcqa/configs/mcqa.yaml,
        #                          responses_api_models/openai_model/configs/openai_model.yaml]"
        target, overrides = _dispatch_for(
            monkeypatch, ["env", "start", "--resources-server", "mcqa", "--model-type", "openai_model"]
        )
        assert target == "nemo_gym.cli.env:run"
        paths, others = _split_overrides(overrides)
        assert paths == {
            str(WORKING_DIR / "resources_servers/mcqa/configs/mcqa.yaml"),
            str(WORKING_DIR / "responses_api_models/openai_model/configs/openai_model.yaml"),
        }
        assert others == set()

    def test_gpqa_benchmark_plus_model(self, monkeypatch: MonkeyPatch) -> None:
        # benchmarks/gpqa/README.md:
        #   ng_run "+config_paths=[benchmarks/gpqa/config.yaml,responses_api_models/vllm_model/configs/vllm_model.yaml]"
        _, overrides = _dispatch_for(monkeypatch, ["eval", "run", "--benchmark", "gpqa", "--model-type", "vllm_model"])
        paths, others = _split_overrides(overrides)
        assert paths == {
            str(WORKING_DIR / "benchmarks/gpqa/config.yaml"),
            str(WORKING_DIR / "responses_api_models/vllm_model/configs/vllm_model.yaml"),
        }
        assert others == set()

    def test_cli_reference_e2e_rollout_example(self, monkeypatch: MonkeyPatch) -> None:
        # fern .../reference/cli-commands.mdx ng_e2e_collect_rollouts example:
        #   config_paths="responses_api_models/openai_model/configs/openai_model.yaml,
        #                 resources_servers/math_with_judge/configs/math_with_judge.yaml"
        #   ng_e2e_collect_rollouts "+config_paths=[$config_paths]"
        #       ++output_jsonl_fpath=results/test_e2e_rollout_collection/aime24.jsonl ++split=validation
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "eval",
                "run",
                "--resources-server",
                "math_with_judge",
                "--model-type",
                "openai_model",
                "--output",
                "results/test_e2e_rollout_collection/aime24.jsonl",
                "--split",
                "validation",
            ],
        )
        assert target == "nemo_gym.cli.eval:e2e_rollout_collection"
        paths, others = _split_overrides(overrides)
        assert paths == {
            str(WORKING_DIR / "resources_servers/math_with_judge/configs/math_with_judge.yaml"),
            str(WORKING_DIR / "responses_api_models/openai_model/configs/openai_model.yaml"),
        }
        assert others == {
            "+output_jsonl_fpath=results/test_e2e_rollout_collection/aime24.jsonl",
            "+split=validation",
        }

    def test_cli_reference_prepare_data_example(self, monkeypatch: MonkeyPatch) -> None:
        # fern .../reference/cli-commands.mdx ng_prepare_data example:
        #   config_paths includes resources_servers/example_multi_step/configs/example_multi_step.yaml
        #   ng_prepare_data "+config_paths=[...]" +output_dirpath=data/example_multi_step +mode=example_validation
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "dataset",
                "collate",
                "--resources-server",
                "example_multi_step",
                "--mode",
                "example_validation",
                "--output-dir",
                "data/example_multi_step",
            ],
        )
        assert target == "nemo_gym.cli.dataset:prepare_data"
        paths, others = _split_overrides(overrides)
        assert paths == {str(WORKING_DIR / "resources_servers/example_multi_step/configs/example_multi_step.yaml")}
        assert others == {
            "+mode=example_validation",
            "+output_dirpath=data/example_multi_step",
        }

    def test_collate_model_type_selector(self, monkeypatch: MonkeyPatch) -> None:
        # `dataset collate` accepts --model-type so model-dependent data workflows (e.g. train_preparation that
        # generates with a model) can select the model by name instead of an internal config path.
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "dataset",
                "collate",
                "--resources-server",
                "format_verification/freeform_formatting",
                "--model-type",
                "vllm_model",
                "--mode",
                "train_preparation",
            ],
        )
        assert target == "nemo_gym.cli.dataset:prepare_data"
        paths, others = _split_overrides(overrides)
        assert paths == {
            str(WORKING_DIR / "resources_servers/format_verification/configs/freeform_formatting.yaml"),
            str(WORKING_DIR / "responses_api_models/vllm_model/configs/vllm_model.yaml"),
        }
        assert others == {"+mode=train_preparation"}

    def test_resource_server_flavor_syntax(self, monkeypatch: MonkeyPatch) -> None:
        # `<server>/<flavor>` picks a named config inside the server's configs/ dir; math_with_judge ships several
        # flavoured configs (see reference/faq.mdx, which pairs a math_with_judge dataset flavour for profiling).
        _, overrides = _dispatch_for(monkeypatch, ["eval", "run", "--resources-server", "math_with_judge/dapo17k"])
        assert overrides == [
            f"+config_paths=[{WORKING_DIR / 'resources_servers/math_with_judge/configs/dapo17k.yaml'}]"
        ]

    def test_benchmark_flavor_syntax(self, monkeypatch: MonkeyPatch) -> None:
        # Benchmarks are flavoured too: flavor is a sibling `<flavor>.yaml` (no configs/ dir), default `config`.
        # e.g. benchmarks/finance_sec_search ships config_web_search.yaml alongside the default config.yaml.
        _, overrides = _dispatch_for(
            monkeypatch, ["eval", "prepare", "--benchmark", "finance_sec_search/config_web_search"]
        )
        assert overrides == [f"+config_paths=[{WORKING_DIR / 'benchmarks/finance_sec_search/config_web_search.yaml'}]"]

    def test_environment_selector_resolves_to_config(self, monkeypatch: MonkeyPatch) -> None:
        # Environments mirror benchmarks: `--environment <name>` loads `environments/<name>/config.yaml`.
        # Used by `gym env start` / `gym eval run` for environments/ (see environments/*/README.md).
        _, overrides = _dispatch_for(monkeypatch, ["env", "start", "--environment", "circle_count"])
        assert overrides == [f"+config_paths=[{WORKING_DIR / 'environments/circle_count/config.yaml'}]"]

    def test_nested_manifest_wins_over_legacy_flavor_with_the_same_name(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        suite = tmp_path / "benchmarks" / "suite"
        nested = suite / "example"
        nested.mkdir(parents=True)
        (suite / "example.yaml").write_text("dataset:\n  type: benchmark\n", encoding="utf-8")
        (nested / "config.yaml").write_text("dataset:\n  type: benchmark\n", encoding="utf-8")
        (nested / "manifest.yaml").write_text(
            json.dumps(
                {
                    "name": "suite/example",
                    "version": "0.1.0",
                    "kind": "benchmark",
                    "integration_profile": "custom-gym-verifier",
                    "domain": "other",
                    "description": "Nested benchmark",
                    "modality": "text",
                    "authors": ["Test"],
                    "reward": {"range": [0, 1], "higher_is_better": True},
                    "resources_server": "scorer",
                    "agent_server": "simple_agent",
                    "model_server": "policy_model",
                    "datasets": [
                        {
                            "name": "validation",
                            "type": "benchmark",
                            "jsonl_fpath": "data.jsonl",
                            "prepare_script": "prepare.py",
                        }
                    ],
                    "canonical_split": "validation",
                    "standard_prompt_config": "prompt.yaml",
                }
            ),
            encoding="utf-8",
        )

        _, overrides = _dispatch_for(
            monkeypatch,
            ["env", "start", "--benchmark", "suite/example", "--search-dir", str(tmp_path)],
        )

        assert overrides == [f"+config_paths=[{(nested / 'config.yaml').resolve()}]"]

    def test_selectors_merge_into_single_config_paths(self, monkeypatch: MonkeyPatch) -> None:
        # --config and multiple asset selectors all feed one +config_paths list (Hydra rejects duplicates).
        # _split_overrides asserts they coalesce into a single token.
        _, overrides = _dispatch_for(
            monkeypatch,
            ["eval", "run", "--config", "extra.yaml", "--resources-server", "mcqa", "--model-type", "openai_model"],
        )
        paths, others = _split_overrides(overrides)
        assert paths == {
            "extra.yaml",  # raw --config value passes through verbatim; only name selectors get rooted
            str(WORKING_DIR / "resources_servers/mcqa/configs/mcqa.yaml"),
            str(WORKING_DIR / "responses_api_models/openai_model/configs/openai_model.yaml"),
        }
        assert others == set()

    def test_unknown_benchmark_errors_with_available_hint(self, monkeypatch: MonkeyPatch, capsys) -> None:
        monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: None)
        monkeypatch.setattr(sys, "argv", ["gym", "eval", "prepare", "--benchmark", "does_not_exist"])
        with pytest.raises(SystemExit):
            main()
        err = capsys.readouterr().err
        assert "benchmarks/does_not_exist/config.yaml" in err
        assert "does not exist" in err
        assert "benchmarks/" in err

    def test_unknown_flavor_error_points_at_configs_dir(self, monkeypatch: MonkeyPatch, capsys) -> None:
        # For a known server with an unknown flavor, the hint should point at that server's configs/ dir.
        monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: None)
        monkeypatch.setattr(sys, "argv", ["gym", "env", "start", "--resources-server", "mcqa/nope"])
        with pytest.raises(SystemExit):
            main()
        err = capsys.readouterr().err
        assert "resources_servers/mcqa/configs/nope.yaml" in err
        assert "resources_servers/mcqa/configs/" in err


class TestAgentSelector:
    """`--agent-type NAME[/FLAVOR]` resolves a named harness to its config and adds it to `+config_paths`."""

    HERMES = "responses_api_agents/hermes_agent/configs/hermes_agent.yaml"

    @staticmethod
    def _selection(config_path: str | Path) -> str:
        """The token that tells the parser which config `--agent-type` selected."""
        return f"+_selected_agent_config='{config_path}'"

    def _resolve(self, monkeypatch: MonkeyPatch, *argv: str) -> DictConfig:
        """Resolve `gym <argv>` the way the dispatched command parses it, without starting anything."""
        _, hydra_overrides = _dispatch_for(monkeypatch, list(argv))
        monkeypatch.setattr(sys, "argv", ["gym", *hydra_overrides])
        return gc.GlobalConfigDictParser().parse(
            gc.GlobalConfigDictParserConfig(
                initial_global_config_dict=DictConfig(
                    {
                        "policy_base_url": "https://example.invalid/v1",
                        "policy_api_key": "test-placeholder",
                        "policy_model_name": "test-model",
                        "anthropic_api_key": "test-placeholder",
                    }
                ),
                skip_load_from_dotenv=True,
                offline=True,
            )
        )

    def _resolve_langgraph_selection(
        self, monkeypatch: MonkeyPatch, *selection: str, overrides: tuple[str, ...] = ()
    ) -> DictConfig:
        return self._resolve(
            monkeypatch, "eval", "run", "--benchmark", "aime24", "--model-type", "openai_model", *selection, *overrides
        )

    @pytest.mark.parametrize("flavor", ["reflection", "parallel_thinking", "orchestrator", "rewoo"])
    def test_langgraph_flavor_replaces_the_benchmark_agent(self, monkeypatch: MonkeyPatch, flavor: str) -> None:
        original = self._resolve_langgraph_selection(monkeypatch)
        resolved = self._resolve_langgraph_selection(monkeypatch, "--agent-type", f"langgraph_agent/{flavor}_agent")
        old_name = "aime24_math_with_judge_simple_agent"
        new_name = "aime24_math_with_judge_langgraph_agent"
        instances = gc.GlobalConfigDictParser()._agent_instances(resolved)
        assert [(instance.name, instance.agent_type) for instance in instances] == [(new_name, "langgraph_agent")]
        agent = resolved[new_name].responses_api_agents.langgraph_agent
        assert agent.entrypoint == f"{flavor}_agent.py"
        for binding in ("resources_server", "model_server", "datasets"):
            assert agent[binding] == original[old_name].responses_api_agents.simple_agent[binding]
        environment = resolved.aime24_math_with_judge_environment_server.environment_servers
        assert list(environment) == ["single_agent_turn_legacy"]
        assert environment.single_agent_turn_legacy.agent_server.name == new_name
        assert environment.single_agent_turn_legacy.resources_tool_transports == []
        assert resolved.agent_map[old_name] == new_name
        assert "_selected_agent_config" not in resolved
        assert (
            len([value for value in resolved.values() if OmegaConf.is_dict(value) and "environment_servers" in value])
            == 1
        )

    def test_langgraph_selection_preserves_composed_name_overrides(self, monkeypatch: MonkeyPatch) -> None:
        resolved = self._resolve_langgraph_selection(
            monkeypatch,
            "--agent-type",
            "langgraph_agent/reflection_agent",
            overrides=(
                "++aime24_math_with_judge_langgraph_agent.responses_api_agents.langgraph_agent.max_reflections=4",
            ),
        )
        agent = resolved.aime24_math_with_judge_langgraph_agent.responses_api_agents.langgraph_agent
        assert agent.max_reflections == 4
        assert agent.resources_server.name == "aime24_math_with_judge_resources_server"

    def test_loading_langgraph_config_does_not_swap_the_benchmark_agent(self, monkeypatch: MonkeyPatch) -> None:
        resolved = self._resolve_langgraph_selection(
            monkeypatch, "--config", "responses_api_agents/langgraph_agent/configs/reflection_agent.yaml"
        )
        assert resolved.reflection_agent.responses_api_agents.langgraph_agent.resources_server is None
        environment = resolved.aime24_math_with_judge_environment_server.environment_servers.single_agent_turn_legacy
        assert environment.agent_server.name == "aime24_math_with_judge_simple_agent"
        # math_with_judge serves no tools, so its Environment Server grants the agent none.
        assert environment.get("resources_tool_transports", []) == []

    @pytest.mark.parametrize(
        "command",
        [
            ["env", "start"],
            ["env", "validate"],
            ["env", "prefetch"],
            ["eval", "run"],
        ],
    )
    def test_name_resolves_to_config_path(self, monkeypatch: MonkeyPatch, command) -> None:
        _, overrides = _dispatch_for(monkeypatch, [*command, "--agent-type", "hermes_agent"])
        assert overrides == [
            f"+config_paths=[{WORKING_DIR / self.HERMES}]",
            self._selection(WORKING_DIR / self.HERMES),
        ]

    def test_agent_type_loads_what_config_loads_and_records_the_selection(self, monkeypatch: MonkeyPatch) -> None:
        COMMAND = ["env", "start"]
        target, by_name = _dispatch_for(monkeypatch, [*COMMAND, "--agent-type", "hermes_agent"])
        by_path = _dispatch_for(monkeypatch, [*COMMAND, "--config", str(WORKING_DIR / self.HERMES)])
        # Only the selector asks the parser to check that the composed config runs the agent.
        assert (target, by_name) == (by_path[0], [*by_path[1], self._selection(WORKING_DIR / self.HERMES)])

    def test_flavor_resolves_to_flavor_file(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(
            monkeypatch, ["env", "start", "--agent-type", "cvdp_agent/cvdp_agent_generic_hermes"]
        )
        expected = WORKING_DIR / "responses_api_agents/cvdp_agent/configs/cvdp_agent_generic_hermes.yaml"
        assert overrides == [f"+config_paths=[{expected}]", self._selection(expected)]

    def test_composes_with_benchmark_into_one_config_paths_token(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(
            monkeypatch,
            ["eval", "run", "--agent-type", "hermes_agent", "--benchmark", "gpqa", "--model-type", "vllm_model"],
        )
        paths, others = _split_overrides(overrides)
        assert paths == {
            str(WORKING_DIR / self.HERMES),
            str(WORKING_DIR / "benchmarks/gpqa/config.yaml"),
            str(WORKING_DIR / "responses_api_models/vllm_model/configs/vllm_model.yaml"),
        }
        assert others == {self._selection(WORKING_DIR / self.HERMES)}

    def test_composes_with_explicit_config(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(
            monkeypatch, ["env", "start", "--config", "mine.yaml", "--agent-type", "hermes_agent"]
        )
        paths, others = _split_overrides(overrides)
        assert paths == {"mine.yaml", str(WORKING_DIR / self.HERMES)}
        assert others == {self._selection(WORKING_DIR / self.HERMES)}

    def test_unset_flag_contributes_nothing(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["env", "start", "--benchmark", "gpqa"])
        assert overrides == [f"+config_paths=[{WORKING_DIR / 'benchmarks/gpqa/config.yaml'}]"]

    def test_agent_type_resolves_to_config_path(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["env", "start", "--agent-type", "hermes_agent"])
        assert overrides == [
            f"+config_paths=[{WORKING_DIR / self.HERMES}]",
            self._selection(WORKING_DIR / self.HERMES),
        ]

    def test_agent_still_names_a_running_instance(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["eval", "run", "--no-serve", "-a", "gpqa_mcqa_simple_agent"])
        assert target == "nemo_gym.cli.eval:collect_rollouts"
        assert overrides == ["+agent_name=gpqa_mcqa_simple_agent"]

    def test_agent_and_agent_type_are_independent(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(
            monkeypatch, ["eval", "run", "--agent-type", "hermes_agent", "--agent", "gpqa_mcqa_simple_agent"]
        )
        paths, others = _split_overrides(overrides)
        assert paths == {str(WORKING_DIR / self.HERMES)}
        assert others == {"+agent_name=gpqa_mcqa_simple_agent", self._selection(WORKING_DIR / self.HERMES)}

    @pytest.mark.parametrize(
        ("workload", "selector", "running"),
        [
            # The taskset routes to a single_agent_turn Environment Server that binds OpenCode.
            (
                ["eval", "run", "--benchmark", "swebench/pro/opencode"],
                "codex_agent",
                "swebench_pro_opencode_agent (opencode_agent)",
            ),
            (
                ["eval", "run", "--benchmark", "swebench/pro/opencode"],
                "claude_code_agent",
                "swebench_pro_opencode_agent (opencode_agent)",
            ),
            # `gym env start` serves the two-step flow, so it refuses the selection before starting servers too.
            (
                ["env", "start", "--benchmark", "swebench/pro/opencode"],
                "hermes_agent",
                "swebench_pro_opencode_agent (opencode_agent)",
            ),
            # A taskset routed to single_agent_turn_legacy, and rows that go to the benchmark's own agent.
            (
                ["eval", "run", "--benchmark", "enterpriseops_gym"],
                "codex_agent",
                "enterpriseops_gym_stirrup_agent (stirrup_agent)",
            ),
            # A benchmark profile is composed only onto an agent that an environment server runs through agent
            # sessions: a relayed agent owns the episode in its own /run.
            (["eval", "run", "--benchmark", "critpt"], "claude_code_agent", "critpt_benchmark_agent (critpt_agent)"),
            # ... and only where an agent is bound to a resources server for the profile to take the place of.
            (
                ["eval", "run", "--benchmark", "biomnibench_da"],
                "claude_code_agent",
                "biomnibench_da (harbor_agent_general)",
            ),
            # Naming a session harness composes nothing, whether or not it ships a benchmark profile.
            (["eval", "run", "--benchmark", "gpqa"], "hermes_agent", "gpqa_mcqa_simple_agent (simple_agent)"),
            (["eval", "run", "--benchmark", "gpqa"], "droid_agent", "gpqa_mcqa_simple_agent (simple_agent)"),
            # Selecting one benchmark's harness does not run it on the other.
            (
                ["eval", "run", "--benchmark", "gpqa", "--benchmark", "swebench/pro/opencode"],
                "opencode_agent",
                "gpqa_mcqa_simple_agent (simple_agent)",
            ),
        ],
    )
    def test_selection_no_task_runs_on_is_refused(
        self, monkeypatch: MonkeyPatch, workload: list[str], selector: str, running: str
    ) -> None:
        # A session agent sets `resources_server: null`, so composition never puts it in place of the workload's agent.
        with pytest.raises(AgentCompositionError) as error:
            self._resolve(monkeypatch, *workload, "--agent-type", selector, "--model-type", "vllm_model")
        message = str(error.value)
        assert message.startswith(f"--agent loaded {selector} ({selector}), but these tasks")
        (listed,) = [line for line in message.splitlines() if line.startswith("  - ")]
        assert listed.endswith(f"runs {running}") or listed.endswith(f"runs on {running}")

    @pytest.mark.parametrize(
        ("workload", "selector", "overrides", "running"),
        [
            # The taskset route already binds the selected type.
            (
                ["eval", "run", "--benchmark", "swebench/pro/opencode"],
                "opencode_agent",
                [],
                ("swebench_pro_opencode_agent", "opencode_agent"),
            ),
            # The documented example: a `???`-bound harness is composed onto the benchmark's agent.
            (
                ["eval", "run", "--benchmark", "terminal_bench_2_1/opencode_legacy_agent"],
                "terminus_2_sandboxed_agent",
                [],
                ("terminal_bench_2_1_terminus_2_sandboxed_agent", "terminus_2_sandboxed_agent"),
            ),
            # A session agent's composable profile leaves `resources_server.name` unset, so it is composed.
            (
                ["eval", "run", "--benchmark", "hle"],
                "codex_agent/profiles/benchmark",
                [
                    "++hle_equivalence_llm_judge_codex_agent.responses_api_agents.codex_agent.sandbox_runtime_dir=/opt",
                    "++hle_equivalence_llm_judge_codex_agent.responses_api_agents.codex_agent.sandbox_config.image=x",
                ],
                ("hle_equivalence_llm_judge_codex_agent", "codex_agent"),
            ),
            # A Harbor-backed benchmark declares no datasets until `gym eval run` prepares its target.
            (
                ["env", "start", "--benchmark", "terminal_bench_4/miniswe"],
                "mini_swe_agent/mini_swe_agent_sandboxed",
                [],
                ("mini_swe_agent", "mini_swe_agent"),
            ),
        ],
    )
    def test_selection_the_run_uses_is_accepted(
        self,
        monkeypatch: MonkeyPatch,
        workload: list[str],
        selector: str,
        overrides: list[str],
        running: tuple[str, str],
    ) -> None:
        resolved = self._resolve(
            monkeypatch, *workload, "--agent-type", selector, "--model-type", "vllm_model", *overrides
        )
        instances = {
            (agent.name, agent.agent_type) for agent in gc.GlobalConfigDictParser()._agent_instances(resolved)
        }
        assert running in instances
        assert "_selected_agent_config" not in resolved

    _PROFILE = "claude_code_agent/profiles/benchmark"

    # What each harness's benchmark profile leaves for the caller to supply (`???`).
    _PROFILE_SETTINGS = {
        "claude_code_agent": {"sandbox_config.image": "ubuntu:24.04"},
        "codex_agent": {"sandbox_config.image": "ubuntu:24.04", "sandbox_runtime_dir": "/opt/codex"},
    }

    def _profile_overrides(self, composed: str, harness: str) -> list[str]:
        settings = f"++{composed}.responses_api_agents.{harness}"
        return [f"{settings}.{key}={value}" for key, value in self._PROFILE_SETTINGS[harness].items()]

    @pytest.mark.parametrize("harness", ["claude_code_agent", "codex_agent"])
    @pytest.mark.parametrize(
        ("benchmark", "stem", "resources_server"),
        [
            ("gpqa", "gpqa_mcqa", "gpqa_mcqa_resources_server"),
            ("aime25", "aime25_math_with_judge", "aime25_math_with_judge_resources_server"),
            ("gsm8k", "gsm8k_math_with_judge", "gsm8k_math_with_judge_resources_server"),
        ],
    )
    def test_session_harness_runs_a_benchmark_wired_to_another_agent(
        self, monkeypatch: MonkeyPatch, benchmark: str, stem: str, resources_server: str, harness: str
    ) -> None:
        """`--benchmark B --agent-type H/profiles/benchmark --sandbox docker` composes H onto B's agent."""
        composed = f"{stem}_{harness}"
        resolved = self._resolve(
            monkeypatch,
            *[
                "eval",
                "run",
                "--benchmark",
                benchmark,
                "--agent-type",
                f"{harness}/profiles/benchmark",
                "--sandbox",
                "docker",
            ],
            *["--model-type", "vllm_model"],
            *self._profile_overrides(composed, harness),
        )

        agents = {agent.name: agent for agent in gc.GlobalConfigDictParser()._agent_instances(resolved)}
        # The harness replaces the benchmark's agent: neither that agent nor an unrouted harness instance is left.
        assert {name: agent.agent_type for name, agent in agents.items()} == {composed: harness}
        settings = agents[composed].server_config
        assert settings.resources_server.name == resources_server
        assert [dataset.name for dataset in settings.datasets] == [benchmark]
        assert settings.sandbox_provider == "sandbox"
        # The benchmark's own environment server runs the episode, now with the harness.
        environment = resolved[f"{stem}_environment_server"].environment_servers.single_agent_turn_legacy
        assert environment.agent_server.name == composed
        assert environment.resources_server.name == resources_server
        # `--sandbox` replaces the provider the profile loads: a sandbox block holds exactly one.
        assert set(resolved.sandbox) - {"default_metadata"} == {"docker"}
        assert "_selected_agent_config" not in resolved and "_selected_sandbox_config" not in resolved

    def test_session_harness_profile_keeps_its_own_sandbox_provider_without_the_flag(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused")
        composed = "gpqa_mcqa_claude_code_agent"
        resolved = self._resolve(
            monkeypatch,
            *["eval", "run", "--benchmark", "gpqa", "--agent-type", self._PROFILE],
            *["--model-type", "vllm_model"],
            *self._profile_overrides(composed, "claude_code_agent"),
        )
        assert set(resolved.sandbox) - {"default_metadata"} == {"opensandbox"}

    def test_harness_named_without_its_profile_is_refused_with_the_selection_that_runs_it(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """Nothing is composed for the plain name: the refusal names the profile, and selecting it composes."""
        composed = "gpqa_mcqa_claude_code_agent"
        argv = ["eval", "run", "--benchmark", "gpqa", "--sandbox", "docker", "--model-type", "vllm_model"]
        argv += self._profile_overrides(composed, "claude_code_agent")
        with pytest.raises(AgentCompositionError) as error:
            self._resolve(monkeypatch, *argv, "--agent-type", "claude_code_agent")
        message = str(error.value)
        assert "Did you mean `--agent claude_code_agent/profiles/benchmark`?" in message

        resolved = self._resolve(monkeypatch, *argv, "--agent-type", "claude_code_agent/profiles/benchmark")
        agents = {agent.name: agent.agent_type for agent in gc.GlobalConfigDictParser()._agent_instances(resolved)}
        assert agents == {composed: "claude_code_agent"}

    def test_agent_naming_an_instance_of_the_loaded_configs_collects_from_it(self, monkeypatch: MonkeyPatch) -> None:
        """As before: the name is the run's `agent_name`, and nothing else about the config changes."""
        argv = ["eval", "run", "--benchmark", "gpqa", "--model-type", "vllm_model"]
        named = self._resolve(monkeypatch, *argv, "--agent", "gpqa_mcqa_simple_agent")
        assert named.pop("agent_name") == "gpqa_mcqa_simple_agent"
        assert OmegaConf.to_container(named, resolve=False) == OmegaConf.to_container(
            self._resolve(monkeypatch, *argv), resolve=False
        )

    @pytest.mark.parametrize(
        ("workload", "agent", "overrides"),
        [
            (["--benchmark", "gpqa"], "non_executing_simple_agent", []),
            (["--benchmark", "terminal_bench_2_1/opencode_legacy_agent"], "terminus_2_sandboxed_agent", []),
            (
                ["--benchmark", "gpqa", "--sandbox", "docker"],
                "claude_code_agent/profiles/benchmark",
                ["++gpqa_mcqa_claude_code_agent.responses_api_agents.claude_code_agent.sandbox_config.image=x"],
            ),
        ],
    )
    def test_agent_naming_an_agent_to_run_selects_it_as_agent_type_does(
        self, monkeypatch: MonkeyPatch, workload: list[str], agent: str, overrides: list[str]
    ) -> None:
        argv = ["eval", "run", *workload, "--model-type", "vllm_model", *overrides]
        by_agent = self._resolve(monkeypatch, *argv, "--agent", agent)
        by_agent_type = self._resolve(monkeypatch, *argv, "--agent-type", agent)
        assert "agent_name" not in by_agent
        assert OmegaConf.to_container(by_agent, resolve=False) == OmegaConf.to_container(by_agent_type, resolve=False)
        for leftover in ("_agent", "_agent_type_config", "_selected_agent_config"):
            assert leftover not in by_agent

    def test_agent_naming_a_session_agent_selects_its_benchmark_profile(self, monkeypatch: MonkeyPatch) -> None:
        """The plain name runs the agent: it resolves exactly as the profile spelled out does."""
        argv = ["eval", "run", "--benchmark", "gpqa", "--sandbox", "docker", "--model-type", "vllm_model"]
        argv += ["++gpqa_mcqa_claude_code_agent.responses_api_agents.claude_code_agent.sandbox_config.image=img"]
        named = self._resolve(monkeypatch, *argv, "--agent", "claude_code_agent")
        spelled_out = self._resolve(monkeypatch, *argv, "--agent", "claude_code_agent/profiles/benchmark")
        assert OmegaConf.to_container(named, resolve=False) == OmegaConf.to_container(spelled_out, resolve=False)
        agents = {agent.name: agent.agent_type for agent in gc.GlobalConfigDictParser()._agent_instances(named)}
        assert agents == {"gpqa_mcqa_claude_code_agent": "claude_code_agent"}

    def test_agent_type_naming_a_session_agent_is_still_refused_with_the_selection_that_runs_it(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        argv = ["eval", "run", "--benchmark", "gpqa", "--sandbox", "docker", "--model-type", "vllm_model"]
        with pytest.raises(AgentCompositionError) as error:
            self._resolve(monkeypatch, *argv, "--agent-type", "claude_code_agent")
        message = str(error.value)
        assert message.startswith("--agent loaded claude_code_agent (claude_code_agent), but these tasks")
        assert "Did you mean `--agent claude_code_agent/profiles/benchmark`?" in message
        assert "The selected agent is none of these" not in message

    @pytest.mark.parametrize(
        ("agent", "reason"),
        [
            ("openhands_agent", "openhands_agent ships no benchmark profile"),
            ("tau2", "The selected agent is none of these, so nothing in this run would use it."),
        ],
    )
    def test_agent_that_cannot_be_swapped_in_by_name_is_refused_in_plain_words(
        self, monkeypatch: MonkeyPatch, agent: str, reason: str
    ) -> None:
        """A sandboxed agent with no benchmark profile, and an agent that carries its own tasks."""
        argv = ["env", "validate", "--benchmark", "gpqa", "--model-type", "vllm_model", "--agent", agent]
        with pytest.raises(AgentCompositionError) as error:
            self._resolve(monkeypatch, *argv)
        message = str(error.value)
        assert reason in message
        assert "Drop --agent to run the benchmark's own agent" in message

    @pytest.mark.parametrize(
        ("benchmark", "reason"),
        [
            ("critpt", "through the agent's own /run"),
            ("swebench/pro/opencode", "creates the task's sandbox and lends it"),
        ],
    )
    def test_agent_naming_a_session_agent_is_refused_where_its_profile_would_not_run_in_a_sandbox(
        self, monkeypatch: MonkeyPatch, benchmark: str, reason: str
    ) -> None:
        """The profile spelled out composes onto such a workload; the plain name asks for the agent and is refused."""
        argv = ["eval", "run", "--benchmark", benchmark, "--model-type", "vllm_model"]
        with pytest.raises(AgentCompositionError) as error:
            self._resolve(monkeypatch, *argv, "--agent", "claude_code_agent")
        message = " ".join(str(error.value).split())
        assert message.startswith("--agent claude_code_agent cannot run these tasks.")
        assert reason in message

    def test_agent_naming_a_config_block_that_inheritance_consumes_is_not_an_instance(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """The benchmark's Claude Code agent inherits from the block named `claude_code_agent`, which is gone once
        the config is merged. The name selects the agent the run already binds, so nothing is routed to a name the
        servers do not have."""
        argv = ["eval", "run", "--config", "benchmarks/legal_agent_bench/config_claude_code.yaml"]
        argv += ["--model-type", "vllm_model", "++default_host=127.0.0.1"]
        named = self._resolve(monkeypatch, *argv, "--agent", "claude_code_agent")
        assert "agent_name" not in named
        instances = {agent.name for agent in gc.GlobalConfigDictParser()._agent_instances(named)}
        assert "claude_code_agent" not in instances

    def test_agent_naming_neither_an_instance_nor_an_agent_resolves_as_before_with_advice(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """A run whose rows an environment server routes never used the name, so it still resolves; the command
        that starts the servers says what the name is close to."""
        argv = ["eval", "run", "--benchmark", "gpqa", "--model-type", "vllm_model"]
        named = self._resolve(monkeypatch, *argv, "--agent", "gpqa_mcqa_simple_agnt")
        advice = gc.GlobalConfigDictParser().unknown_agent_name_advice(named)
        assert named.pop("agent_name") == "gpqa_mcqa_simple_agnt"
        assert OmegaConf.to_container(named, resolve=False) == OmegaConf.to_container(
            self._resolve(monkeypatch, *argv), resolve=False
        )
        assert advice.startswith("agent_name 'gpqa_mcqa_simple_agnt' names no agent instance of this config")
        assert "Agent instances: gpqa_mcqa_simple_agent." in advice
        assert "Did you mean `gpqa_mcqa_simple_agent`" in advice

    def test_agent_naming_an_instance_that_a_loaded_config_composes_collects_from_it(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """A `--config` that loads an unbound agent composes it onto the benchmark's agent under a new name. That
        name is an instance of the run, and the name it replaces is reported as routing reports it."""
        template = "responses_api_agents/non_executing_simple_agent/configs/non_executing_simple_agent.yaml"
        argv = ["eval", "run", "--benchmark", "aime24", "--config", template, "--model-type", "vllm_model"]
        composed = "aime24_math_with_judge_non_executing_simple_agent"
        named = self._resolve(monkeypatch, *argv, "--agent", composed)
        assert named.agent_name == composed
        assert composed in {agent.name for agent in gc.GlobalConfigDictParser()._agent_instances(named)}
        assert gc.GlobalConfigDictParser().unknown_agent_name_advice(named) is None
        assert OmegaConf.to_container(named, resolve=False) == OmegaConf.to_container(
            self._resolve(monkeypatch, *argv, f"+agent_name={composed}"), resolve=False
        )

        with pytest.raises(AgentCompositionError, match="Routing names agent instances that no longer exist"):
            self._resolve(monkeypatch, *argv, "--agent", "aime24_math_with_judge_simple_agent")

    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            # Decided by the configs the run loads, so the parser gets the name and the config it would load.
            (["eval", "run", "--benchmark", "gpqa", "--agent", "hermes_agent"], {"+_agent='hermes_agent'"}),
            # A bare override that argparse reads as the TARGET does not make the name a task-folder agent.
            (["eval", "run", "--agent", "hermes_agent", "+limit=1"], {"+_agent='hermes_agent'"}),
            # Not decided from the configs: servers already running, a task TARGET, and next to --agent-type.
            (["eval", "run", "--no-serve", "--agent", "some_instance"], {"+agent_name=some_instance"}),
            (["eval", "run", "--agent-type", "hermes_agent", "--agent", "an_instance"], {"+agent_name=an_instance"}),
        ],
    )
    def test_agent_flag_translation(self, monkeypatch: MonkeyPatch, argv: list[str], expected: set[str]) -> None:
        _, overrides = _dispatch_for(monkeypatch, argv)
        selection = {token for token in overrides if token.startswith(("+_agent=", "+agent_name="))}
        assert selection == expected
        if "+_agent='hermes_agent'" in expected:
            (config,) = [token for token in overrides if token.startswith("+_agent_type_config=")]
            assert config.endswith("responses_api_agents/hermes_agent/configs/hermes_agent.yaml'")

    @pytest.mark.parametrize(
        "command", [["env", "start"], ["env", "validate"], ["env", "prefetch"], ["env", "resolve"]]
    )
    def test_agent_resolves_the_same_config_on_commands_that_collect_no_rollouts(
        self, monkeypatch: MonkeyPatch, command: list[str]
    ) -> None:
        """Starting the servers and then collecting from them needs both commands to select the same agent."""
        selection = ["--benchmark", "gpqa", "--model-type", "vllm_model", "--agent", "claude_code_agent"]
        selection += self._profile_overrides("gpqa_mcqa_claude_code_agent", "claude_code_agent")
        resolved = self._resolve(monkeypatch, *command, *selection)
        collected = self._resolve(monkeypatch, "eval", "run", *selection)
        agents = {agent.name: agent.agent_type for agent in gc.GlobalConfigDictParser()._agent_instances(resolved)}
        assert agents == {"gpqa_mcqa_claude_code_agent": "claude_code_agent"}
        assert agents == {
            agent.name: agent.agent_type for agent in gc.GlobalConfigDictParser()._agent_instances(collected)
        }
        assert "agent_name" not in resolved

    @pytest.mark.parametrize(
        "command", [["env", "start"], ["env", "validate"], ["env", "prefetch"], ["env", "resolve"]]
    )
    def test_agent_naming_a_workload_instance_changes_nothing_on_commands_that_collect_no_rollouts(
        self, monkeypatch: MonkeyPatch, command: list[str]
    ) -> None:
        """The workload already has the instance and there is nothing to collect from, so the servers start as
        the configs wrote them, even when an agent of the same name ships."""
        argv = [*command, "--environment", "example_single_tool_call", "--model-type", "vllm_model"]
        by_agent = self._resolve(monkeypatch, *argv, "--agent", "example_single_tool_call_simple_agent")
        assert "agent_name" not in by_agent
        assert OmegaConf.to_container(by_agent, resolve=False) == OmegaConf.to_container(
            self._resolve(monkeypatch, *argv), resolve=False
        )

    @pytest.mark.parametrize("command", [["eval", "run"], ["env", "start"]])
    def test_agent_naming_the_agent_a_workload_already_runs_keeps_its_instance(
        self, monkeypatch: MonkeyPatch, command: list[str]
    ) -> None:
        """GPQA runs simple_agent with its own settings; naming simple_agent does not swap in the shipped
        defaults, which `--agent-type simple_agent` does."""
        argv = [*command, "--benchmark", "gpqa", "--model-type", "vllm_model"]
        unchanged = self._resolve(monkeypatch, *argv)
        named = self._resolve(monkeypatch, *argv, "--agent", "simple_agent")
        assert "agent_name" not in named
        assert OmegaConf.to_container(named, resolve=False) == OmegaConf.to_container(unchanged, resolve=False)
        replaced = self._resolve(monkeypatch, *argv, "--agent-type", "simple_agent")
        assert OmegaConf.to_container(replaced, resolve=False) != OmegaConf.to_container(unchanged, resolve=False)

    def test_agent_naming_a_mistyped_flavor_is_an_error(
        self, monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture
    ) -> None:
        """NAME/FLAVOR cannot be an instance name, so it is not kept as one."""
        monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: None)
        argv = ["gym", "eval", "run", "--benchmark", "aime24", "--agent", "langgraph_agent/reflexion_agent"]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            main()
        error = capsys.readouterr().err
        assert "reflection_agent" in error
        # The message names the flag that was typed.
        assert "--agent langgraph_agent/reflexion_agent" in " ".join(error.split())

    def test_agent_takes_an_env_yaml_override_addressed_to_the_composed_instance(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """The missing-value error tells the user to give the value in env.yaml, so env.yaml can hold it: the
        block is applied to the composed agent, as the same override on the command line is."""
        composed = "gpqa_mcqa_claude_code_agent"
        dotenv = tmp_path / "env.yaml"
        dotenv.write_text(
            f"{composed}:\n  responses_api_agents:\n    claude_code_agent:\n"
            "      sandbox_config:\n        image: ubuntu:24.04\n"
        )
        argv = ["eval", "run", "--benchmark", "gpqa", "--agent", "claude_code_agent", "--model-type", "vllm_model"]
        _, hydra_overrides = _dispatch_for(monkeypatch, argv)
        monkeypatch.setattr(sys, "argv", ["gym", *hydra_overrides])
        resolved = gc.GlobalConfigDictParser().parse(
            gc.GlobalConfigDictParserConfig(
                initial_global_config_dict=DictConfig(
                    {
                        "policy_base_url": "https://example.invalid/v1",
                        "policy_api_key": "test-placeholder",
                        "policy_model_name": "test-model",
                        "anthropic_api_key": "test-placeholder",
                    }
                ),
                dotenv_path=dotenv,
                offline=True,
            )
        )
        agent = resolved[composed].responses_api_agents.claude_code_agent
        assert agent.sandbox_config.image == "ubuntu:24.04"
        assert agent.resources_server.name == "gpqa_mcqa_resources_server"

    @pytest.mark.parametrize(
        ("selection", "max_steps"),
        [
            # `--agent-type` loads the agent's shipped config in place of the benchmark's agent, settings included.
            (["--agent-type", "simple_agent"], None),
            # The plain name keeps a benchmark that already runs the agent, with the setting env.yaml gives it.
            (["--agent", "simple_agent"], 7),
        ],
    )
    def test_env_yaml_block_for_the_benchmarks_own_agent_does_not_collide_with_a_selection_of_its_type(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, selection: list[str], max_steps: int | None
    ) -> None:
        """Composition reuses the instance's name when the selected agent is the benchmark's own type; an
        env.yaml block for that instance is a setting of the benchmark, not an override held for composition."""
        dotenv = tmp_path / "env.yaml"
        dotenv.write_text("gpqa_mcqa_simple_agent:\n  responses_api_agents:\n    simple_agent:\n      max_steps: 7\n")
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        argv = ["eval", "run", "--benchmark", "gpqa", *selection, "--model-type", "vllm_model"]
        _, hydra_overrides = _dispatch_for(monkeypatch, argv)
        monkeypatch.setattr(sys, "argv", ["gym", *hydra_overrides])
        resolved = gc.GlobalConfigDictParser().parse(
            gc.GlobalConfigDictParserConfig(
                initial_global_config_dict=DictConfig(
                    {
                        "policy_base_url": "https://example.invalid/v1",
                        "policy_api_key": "test-placeholder",
                        "policy_model_name": "test-model",
                    }
                ),
                dotenv_path=dotenv,
                offline=True,
            )
        )
        agents = {agent.name: agent.agent_type for agent in gc.GlobalConfigDictParser()._agent_instances(resolved)}
        assert agents == {"gpqa_mcqa_simple_agent": "simple_agent"}
        assert resolved.gpqa_mcqa_simple_agent.responses_api_agents.simple_agent.get("max_steps") == max_steps
        # Where the selected agent's config replaces the instance, the run says the env.yaml settings are left out.
        not_applied = [message for message in warnings if message.startswith("The env.yaml settings")]
        assert len(not_applied) == (1 if max_steps is None else 0)
        assert all("`simple_agent.max_steps` for `gpqa_mcqa_simple_agent`" in message for message in not_applied)

    def test_env_yaml_bindings_the_replacing_agent_carries_over_are_not_reported_as_left_out(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """Composition carries the replaced instance's bindings over, so an env.yaml block that only sets one of
        them is applied and no warning says otherwise."""
        dotenv = tmp_path / "env.yaml"
        dotenv.write_text("gpqa_mcqa_simple_agent:\n  responses_api_agents:\n    simple_agent:\n      datasets: []\n")
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        argv = ["eval", "run", "--benchmark", "gpqa", "--agent-type", "simple_agent", "--model-type", "vllm_model"]
        _, hydra_overrides = _dispatch_for(monkeypatch, argv)
        monkeypatch.setattr(sys, "argv", ["gym", *hydra_overrides])
        resolved = gc.GlobalConfigDictParser().parse(
            gc.GlobalConfigDictParserConfig(
                initial_global_config_dict=DictConfig(
                    {
                        "policy_base_url": "https://example.invalid/v1",
                        "policy_api_key": "test-placeholder",
                        "policy_model_name": "test-model",
                    }
                ),
                dotenv_path=dotenv,
                offline=True,
            )
        )
        assert resolved.gpqa_mcqa_simple_agent.responses_api_agents.simple_agent.datasets == []
        assert not [message for message in warnings if message.startswith("The env.yaml settings")]

    def test_agent_naming_the_workloads_type_is_refused_when_a_loaded_config_composes_another_agent(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """The benchmark's agent is a Simple Agent, but a config the run loads composes another agent in its
        place, so the workload no longer runs the named type and the name is not a no-op."""
        template = "responses_api_agents/non_executing_simple_agent/configs/non_executing_simple_agent.yaml"
        argv = ["env", "validate", "--benchmark", "aime24", "--model-type", "vllm_model", "--config", template]
        composed = self._resolve(monkeypatch, *argv)
        agents = {agent.agent_type for agent in gc.GlobalConfigDictParser()._agent_instances(composed)}
        assert agents == {"non_executing_simple_agent"}
        with pytest.raises(AgentCompositionError) as error:
            self._resolve(monkeypatch, *argv, "--agent", "simple_agent")
        assert "2 agent instances leave their 'resources_server' unset" in str(error.value)
        # Without the other config, the plain name keeps the benchmark's own Simple Agent.
        kept = self._resolve(monkeypatch, *argv[:-2], "--agent", "simple_agent")
        assert {agent.agent_type for agent in gc.GlobalConfigDictParser()._agent_instances(kept)} == {"simple_agent"}

    def test_agent_naming_the_workloads_type_is_refused_when_env_yaml_composes_another_agent(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """The unbound agent that replaces the benchmark's can come from env.yaml as well as from a config file."""
        template = Path("responses_api_agents/non_executing_simple_agent/configs/non_executing_simple_agent.yaml")
        dotenv = tmp_path / "env.yaml"
        dotenv.write_text(template.read_text())
        argv = ["env", "validate", "--benchmark", "aime24", "--model-type", "vllm_model", "--agent", "simple_agent"]
        _, hydra_overrides = _dispatch_for(monkeypatch, argv)
        monkeypatch.setattr(sys, "argv", ["gym", *hydra_overrides])
        with pytest.raises(AgentCompositionError) as error:
            gc.GlobalConfigDictParser().parse(
                gc.GlobalConfigDictParserConfig(
                    initial_global_config_dict=DictConfig(
                        {
                            "policy_base_url": "https://example.invalid/v1",
                            "policy_api_key": "test-placeholder",
                            "policy_model_name": "test-model",
                        }
                    ),
                    dotenv_path=dotenv,
                    offline=True,
                )
            )
        assert "2 agent instances leave their 'resources_server' unset" in str(error.value)

    @pytest.mark.parametrize(
        ("override", "expected"),
        [
            ([], "gpqa_mcqa_simple_agent"),
            (["++agent_name=some_other_instance"], "some_other_instance"),
            (["++agent_name=null"], None),
        ],
    )
    def test_agent_naming_an_instance_leaves_an_explicit_agent_name_as_given(
        self, monkeypatch: MonkeyPatch, override: list[str], expected: str | None
    ) -> None:
        """A wrapper that appends its own routing override to a command with a default `--agent` keeps it."""
        argv = [
            "eval",
            "run",
            "--benchmark",
            "gpqa",
            "--model-type",
            "vllm_model",
            "--agent",
            "gpqa_mcqa_simple_agent",
        ]
        resolved = self._resolve(monkeypatch, *argv, *override)
        assert resolved.get("agent_name") == expected

    def test_agent_type_warning_names_the_selection_that_loads_the_same_config(self, monkeypatch: MonkeyPatch) -> None:
        """`--agent NAME` keeps a workload that already runs NAME, so it is not the same selection."""
        warnings: list[str] = []
        monkeypatch.setattr(cli_main.logger, "warning", lambda message, *args: warnings.append(message))
        argv = ["eval", "run", "--benchmark", "gpqa", "--model-type", "vllm_model"]
        old = self._resolve(monkeypatch, *argv, "--agent-type", "simple_agent")
        (warning,) = [message for message in warnings if message.startswith("--agent-type is being replaced")]
        assert "`--agent simple_agent/simple_agent` loads the same config" in warning
        same = self._resolve(monkeypatch, *argv, "--agent", "simple_agent/simple_agent")
        assert OmegaConf.to_container(old, resolve=False) == OmegaConf.to_container(same, resolve=False)

    def test_env_resolve_takes_the_model_flags_of_env_start(self, monkeypatch: MonkeyPatch) -> None:
        selection = ["--benchmark", "gpqa", "--model-type", "vllm_model", "--model", "served-model"]
        selection += ["--model-url", "https://example.invalid/v1", "--model-api-key", "test-placeholder"]
        _, resolve_overrides = _dispatch_for(monkeypatch, ["env", "resolve", *selection])
        _, start_overrides = _dispatch_for(monkeypatch, ["env", "start", *selection])
        assert resolve_overrides == start_overrides

    def test_agent_resolves_a_workload_that_inherits_from_the_agents_own_block(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """As `--agent-type` does: the block to inherit from arrives with the selected agent's config."""
        workload = tmp_path / "workload.yaml"
        workload.write_text(
            """\
my_resources_server:
  resources_servers:
    mcqa:
      entrypoint: app.py
      domain: knowledge
      verified: false
      description: d
      value: v
my_agent:
  _inherit_from: simple_agent
  responses_api_agents:
    simple_agent:
      resources_server:
        type: resources_servers
        name: my_resources_server
      model_server:
        type: responses_api_models
        name: policy_model
"""
        )
        argv = ["eval", "run", "--config", str(workload), "--model-type", "vllm_model"]
        by_agent = self._resolve(monkeypatch, *argv, "--agent", "simple_agent")
        by_agent_type = self._resolve(monkeypatch, *argv, "--agent-type", "simple_agent")
        assert OmegaConf.to_container(by_agent, resolve=False) == OmegaConf.to_container(by_agent_type, resolve=False)

    def test_advice_for_an_agent_folder_that_ships_no_config_of_its_name(self, monkeypatch: MonkeyPatch) -> None:
        argv = ["eval", "run", "--benchmark", "gpqa", "--model-type", "vllm_model"]
        advice = gc.GlobalConfigDictParser().unknown_agent_name_advice(
            self._resolve(monkeypatch, *argv, "--agent", "swe_agents")
        )
        assert "`swe_agents` is an agent folder that ships no config of that name" in advice
        assert "pass `--agent swe_agents` on its own" not in advice

    def test_agent_on_a_command_that_collects_no_rollouts_must_name_an_agent_or_an_instance(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        argv = ["env", "start", "--benchmark", "gpqa", "--model-type", "vllm_model", "--agent", "hermes_agnet"]
        with pytest.raises(AgentCompositionError) as error:
            self._resolve(monkeypatch, *argv)
        message = str(error.value)
        assert message.startswith("--agent hermes_agnet names neither an agent to run")
        assert "gpqa_mcqa_simple_agent" in message

    def test_overrides_for_the_agents_own_block_do_not_make_its_name_an_instance(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """Only a config file defines an instance: settings given for the block the profile is composed from are
        overrides, so the name still selects the agent."""
        argv = ["eval", "run", "--benchmark", "gpqa", "--model-type", "vllm_model", "--agent", "claude_code_agent"]
        argv += ["++claude_code_agent.responses_api_agents.claude_code_agent.sandbox_config.image=img"]
        resolved = self._resolve(monkeypatch, *argv)
        agents = {agent.name: agent.agent_type for agent in gc.GlobalConfigDictParser()._agent_instances(resolved)}
        assert agents == {"gpqa_mcqa_claude_code_agent": "claude_code_agent"}
        assert "agent_name" not in resolved

    def test_agent_name_set_directly_gets_advice_when_it_names_no_instance(self, monkeypatch: MonkeyPatch) -> None:
        argv = ["eval", "run", "--benchmark", "gpqa", "--model-type", "vllm_model"]
        advice = gc.GlobalConfigDictParser().unknown_agent_name_advice

        message = advice(self._resolve(monkeypatch, *argv, "+agent_name=claude_code_agent"))
        assert message.startswith("agent_name 'claude_code_agent' names no agent instance of this config")
        assert "pass `--agent claude_code_agent` on its own" in message
        assert advice(self._resolve(monkeypatch, *argv, "+agent_name=gpqa_mcqa_simple_agent")) is None
        assert advice(self._resolve(monkeypatch, *argv)) is None

    def test_starting_the_servers_warns_about_an_agent_name_that_names_no_instance(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """`gym eval run` says so before it prepares data or starts a server, and does not refuse the run."""
        resolved = self._resolve(
            monkeypatch, "eval", "run", "--benchmark", "gpqa", "--model-type", "vllm_model", "--agent", "gpqa_agnt"
        )
        warnings: list[str] = []
        monkeypatch.setattr(cli_eval, "get_global_config_dict", lambda: resolved)
        monkeypatch.setattr(cli_eval.logger, "warning", lambda message, *args: warnings.append(message))

        class Reached(Exception):
            pass

        def stop(*args: object, **kwargs: object) -> None:
            raise Reached

        monkeypatch.setattr("nemo_gym.rollouts.rollout_collection.E2ERolloutCollectionConfig.model_validate", stop)
        with pytest.raises(Reached):
            cli_eval.e2e_rollout_collection()
        (warning,) = warnings
        assert warning.startswith("agent_name 'gpqa_agnt' names no agent instance of this config")

    def test_resolving_a_config_accepts_an_agent_name_it_does_not_define(self, monkeypatch: MonkeyPatch) -> None:
        """Collection from servers already running may name an instance the command's own config lacks, such as
        one composed when those servers were started, so resolving the config does not check the name."""
        argv = ["eval", "run", "--no-serve", "--benchmark", "gpqa", "--model-type", "vllm_model"]
        resolved = self._resolve(monkeypatch, *argv, "--agent", "gpqa_mcqa_hermes_agent")
        assert resolved.agent_name == "gpqa_mcqa_hermes_agent"

    @pytest.mark.parametrize(
        "workload",
        [
            # The documented swap: the benchmark's own configs already load this provider.
            ["--benchmark", "gpqa", "--agent-type", "claude_code_agent/profiles/benchmark"],
        ],
    )
    def test_sandbox_naming_the_provider_the_workload_already_uses_changes_nothing(
        self, monkeypatch: MonkeyPatch, workload: list[str]
    ) -> None:
        monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused")
        argv = ["eval", "run", *workload, "--model-type", "vllm_model"]
        if "gpqa" in workload:
            argv += self._profile_overrides("gpqa_mcqa_claude_code_agent", "claude_code_agent")
        without = self._resolve(monkeypatch, *argv)
        selected = self._resolve(monkeypatch, *argv, "--sandbox", "opensandbox")
        assert OmegaConf.to_container(selected, resolve=False) == OmegaConf.to_container(without, resolve=False)

    def test_sandbox_replaces_the_provider_and_keeps_the_blocks_other_settings(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        tuning = tmp_path / "tuning.yaml"
        tuning.write_text("sandbox:\n  volume_sources:\n    data: /mnt/data\n  opensandbox:\n    create: {}\n")
        composed = "gpqa_mcqa_claude_code_agent"
        resolved = self._resolve(
            monkeypatch,
            *["eval", "run", "--benchmark", "gpqa", "--agent-type", self._PROFILE, "--sandbox", "docker"],
            *["--config", str(tuning), "--model-type", "vllm_model"],
            *self._profile_overrides(composed, "claude_code_agent"),
        )
        assert set(resolved.sandbox) == {"default_metadata", "volume_sources", "docker"}
        assert resolved.sandbox.volume_sources.data == "/mnt/data"

    def test_sandbox_keeps_a_config_files_settings_for_the_selected_provider(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """A config that tunes the selected provider does not make the block count as already using it: the
        profile's provider still goes, and the tuning wins over the provider's defaults."""
        tuning = tmp_path / "tuning.yaml"
        tuning.write_text("sandbox:\n  docker:\n    create:\n      use_init: false\n")
        resolved = self._resolve(
            monkeypatch,
            *["eval", "run", "--benchmark", "gpqa", "--agent-type", self._PROFILE, "--sandbox", "docker"],
            *["--config", str(tuning), "--model-type", "vllm_model"],
            *self._profile_overrides("gpqa_mcqa_claude_code_agent", "claude_code_agent"),
        )
        assert set(resolved.sandbox) - {"default_metadata"} == {"docker"}
        assert resolved.sandbox.docker.create.use_init is False
        assert resolved.sandbox.docker.create.keepalive_shell == "/bin/sh"

    def test_sandbox_replaces_a_provider_whose_settings_are_an_interpolation_into_another_file(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """The replaced provider's value is removed without resolving it against the one file that holds it."""
        (tmp_path / "a.yaml").write_text("my_opensandbox:\n  connection:\n    domain: example.invalid\n")
        (tmp_path / "b.yaml").write_text("sandbox:\n  opensandbox: ${my_opensandbox}\n")
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        resolved = self._resolve(
            monkeypatch,
            *["eval", "run", "--benchmark", "gpqa", "--agent-type", self._PROFILE, "--sandbox", "docker"],
            *["--config", str(tmp_path / "a.yaml"), "--config", str(tmp_path / "b.yaml")],
            *["--model-type", "vllm_model"],
            *self._profile_overrides("gpqa_mcqa_claude_code_agent", "claude_code_agent"),
        )
        assert set(resolved.sandbox) - {"default_metadata"} == {"docker"}
        (warning,) = [message for message in warnings if message.startswith("--sandbox selected")]
        assert warning.endswith("no longer apply: sandbox.opensandbox")

    def test_sandbox_keeps_an_interpolation_a_config_file_gives_for_the_selected_provider(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / "a.yaml").write_text("docker_init: false\n")
        (tmp_path / "b.yaml").write_text("sandbox:\n  docker:\n    create:\n      use_init: ${docker_init}\n")
        resolved = self._resolve(
            monkeypatch,
            *["eval", "run", "--benchmark", "gpqa", "--agent-type", self._PROFILE, "--sandbox", "docker"],
            *["--config", str(tmp_path / "a.yaml"), "--config", str(tmp_path / "b.yaml")],
            *["--model-type", "vllm_model"],
            *self._profile_overrides("gpqa_mcqa_claude_code_agent", "claude_code_agent"),
        )
        assert (
            OmegaConf.to_container(resolved.sandbox, resolve=False)["docker"]["create"]["use_init"] == "${docker_init}"
        )
        assert resolved.sandbox.docker.create.use_init is False

    def test_sandbox_reads_an_empty_value_for_the_selected_provider_as_no_settings(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        (tmp_path / "empty.yaml").write_text("sandbox:\n  docker:\n")
        resolved = self._resolve(
            monkeypatch,
            *["eval", "run", "--benchmark", "gpqa", "--agent-type", self._PROFILE, "--sandbox", "docker"],
            *["--config", str(tmp_path / "empty.yaml"), "--model-type", "vllm_model"],
            *self._profile_overrides("gpqa_mcqa_claude_code_agent", "claude_code_agent"),
        )
        assert resolved.sandbox.docker.create.keepalive_shell == "/bin/sh"

    def test_sandbox_drops_a_provider_the_registry_does_not_list(self, monkeypatch: MonkeyPatch) -> None:
        """Every key but the block's settings keys is a provider, as the sandbox layer reads the block."""
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        resolved = self._resolve(
            monkeypatch,
            *["eval", "run", "--benchmark", "gpqa", "--agent-type", self._PROFILE, "--sandbox", "docker"],
            *["--model-type", "vllm_model"],
            *self._profile_overrides("gpqa_mcqa_claude_code_agent", "claude_code_agent"),
            "++sandbox.my_runtime_provider.setting=1",
        )
        assert set(resolved.sandbox) - set(gc.SANDBOX_BLOCK_SETTINGS_KEYS) == {"docker"}
        (warning,) = [message for message in warnings if "--sandbox selected" in message]
        assert "sandbox.my_runtime_provider" in warning

    def test_sandbox_block_settings_keys_match_the_sandbox_layer(self) -> None:
        from nemo_gym.sandbox.config import SANDBOX_BLOCK_RESERVED_KEYS

        assert gc.SANDBOX_BLOCK_SETTINGS_KEYS == SANDBOX_BLOCK_RESERVED_KEYS

    def _resolve_profile(
        self, monkeypatch: MonkeyPatch, *extra: str, sandbox: str | None, dotenv: Path | None = None
    ) -> DictConfig:
        """Resolve gpqa with Claude Code's benchmark profile, extra config files or overrides, and `--sandbox`."""
        argv = ["eval", "run", "--benchmark", "gpqa", "--agent-type", self._PROFILE, "--model-type", "vllm_model"]
        argv += ["--sandbox", sandbox] if sandbox else []
        argv += [*extra, *self._profile_overrides("gpqa_mcqa_claude_code_agent", "claude_code_agent")]
        if dotenv is None:
            return self._resolve(monkeypatch, *argv)
        _, hydra_overrides = _dispatch_for(monkeypatch, argv)
        monkeypatch.setattr(sys, "argv", ["gym", *hydra_overrides])
        return gc.GlobalConfigDictParser().parse(
            gc.GlobalConfigDictParserConfig(
                initial_global_config_dict=DictConfig(
                    {
                        "policy_base_url": "https://example.invalid/v1",
                        "policy_api_key": "test-placeholder",
                        "policy_model_name": "test-model",
                        "anthropic_api_key": "test-placeholder",
                    }
                ),
                dotenv_path=dotenv,
                offline=True,
            )
        )

    @staticmethod
    def _providers(block: DictConfig) -> set[str]:
        return {str(key) for key in block} - set(gc.SANDBOX_BLOCK_SETTINGS_KEYS)

    @pytest.mark.parametrize("directive", ["_inherit_from", "_copy"])
    @pytest.mark.parametrize("provider", ["opensandbox", "docker"])
    def test_sandbox_keeps_the_settings_a_block_inherits(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, directive: str, provider: str
    ) -> None:
        """A block written with `_inherit_from` or `_copy` is read with what it inherits: its settings stay
        when the flag names the provider in use and when it switches provider."""
        monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused")
        shared = tmp_path / "shared.yaml"
        shared.write_text(
            "sandbox_defaults:\n  owner_concurrency:\n    starts: 2\n    stops: 4\n"
            f"  volume_sources:\n    data: /mnt/data\nsandbox:\n  {directive}: sandbox_defaults\n"
        )
        without = self._resolve_profile(monkeypatch, "--config", str(shared), sandbox=None)
        resolved = self._resolve_profile(monkeypatch, "--config", str(shared), sandbox=provider)
        for config in (without, resolved):
            assert OmegaConf.to_container(config.sandbox.owner_concurrency) == {"starts": 2, "stops": 4}
            assert OmegaConf.to_container(config.sandbox.volume_sources) == {"data": "/mnt/data"}
        assert self._providers(without.sandbox) == {"opensandbox"}
        assert self._providers(resolved.sandbox) == {provider}

    @pytest.mark.parametrize("directive", ["_inherit_from", "_copy"])
    def test_sandbox_keeps_the_tuning_a_block_inherits_for_the_selected_provider(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, directive: str
    ) -> None:
        """The provider's own config is only the defaults under what the block inherits."""
        shared = tmp_path / "shared.yaml"
        shared.write_text(
            "sandbox_defaults:\n  docker:\n    create:\n      use_init: false\n      start_timeout_s: 123\n"
            f"sandbox:\n  {directive}: sandbox_defaults\n"
        )
        resolved = self._resolve_profile(monkeypatch, "--config", str(shared), sandbox="docker")
        assert self._providers(resolved.sandbox) == {"docker"}
        assert resolved.sandbox.docker.create.use_init is False
        assert resolved.sandbox.docker.create.start_timeout_s == 123
        assert resolved.sandbox.docker.create.keepalive_shell == "/bin/sh"

    def test_sandbox_replaces_the_provider_of_a_block_that_is_an_alias_into_another_file(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """`sandbox: ${sandbox_defaults}` resolves in the merged config, not in the one file that holds it."""
        monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused")
        (tmp_path / "a.yaml").write_text(
            "sandbox_defaults:\n  volume_sources:\n    data: /mnt/data\n"
            "  opensandbox:\n    connection:\n      api_key: unused\n"
        )
        (tmp_path / "b.yaml").write_text("sandbox: ${sandbox_defaults}\n")
        files = ["--config", str(tmp_path / "a.yaml"), "--config", str(tmp_path / "b.yaml")]
        without = self._resolve_profile(monkeypatch, *files, sandbox=None)
        assert self._providers(without.sandbox) == {"opensandbox"}
        resolved = self._resolve_profile(monkeypatch, *files, sandbox="docker")
        assert self._providers(resolved.sandbox) == {"docker"}
        assert resolved.sandbox.docker.create.keepalive_shell == "/bin/sh"
        assert OmegaConf.to_container(resolved.sandbox.volume_sources) == {"data": "/mnt/data"}
        # The block the alias pointed to is another block of the workload and is left as written.
        assert self._providers(resolved.sandbox_defaults) == {"opensandbox"}

    def test_sandbox_holds_a_copy_of_the_block_to_the_selected_provider(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """A provider env.yaml configures reaches a copy of the block too; the agent that names the copy must
        still resolve exactly one provider, with its tuning."""
        from nemo_gym.sandbox.config import resolve_provider_config

        copy = tmp_path / "copy.yaml"
        copy.write_text("task_sandbox:\n  _copy: sandbox\n")
        dotenv = tmp_path / "env.yaml"
        dotenv.write_text(
            "sandbox:\n  opensandbox:\n    connection:\n      api_key: unused\n"
            "  docker:\n    create:\n      use_init: false\n"
        )
        agent = "++gpqa_mcqa_claude_code_agent.responses_api_agents.claude_code_agent.sandbox_provider=task_sandbox"
        resolved = self._resolve_profile(monkeypatch, "--config", str(copy), agent, sandbox="docker", dotenv=dotenv)
        assert self._providers(resolved.sandbox) == {"docker"}
        assert self._providers(resolved.task_sandbox) == {"docker"}
        named = resolved.gpqa_mcqa_claude_code_agent.responses_api_agents.claude_code_agent.sandbox_provider
        provider = resolve_provider_config(named, OmegaConf.to_container(resolved, resolve=True))
        assert set(provider) == {"docker"}
        assert resolved.task_sandbox.docker.create.use_init is False

    def test_sandbox_keeps_labels_given_as_an_interpolation(self, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
        dotenv = tmp_path / "env.yaml"
        dotenv.write_text("labels:\n  team: review\nsandbox:\n  default_metadata: ${labels}\n")
        resolved = self._resolve_profile(monkeypatch, sandbox="docker", dotenv=dotenv)
        assert self._providers(resolved.sandbox) == {"docker"}
        assert OmegaConf.to_container(resolved.sandbox.default_metadata, resolve=True) == {"team": "review"}

    @pytest.mark.parametrize("provider", ["opensandbox", "docker"])
    def test_sandbox_leaves_a_copy_that_runs_on_a_provider_of_its_own(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, provider: str
    ) -> None:
        """A copy that drops the provider it copied and names another is another block of the workload."""
        monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused")
        copy = tmp_path / "copy.yaml"
        copy.write_text(
            "judge_sandbox:\n  _copy: sandbox\n  _delete_key: opensandbox\n  local:\n    shell: /bin/zsh\n"
        )
        resolved = self._resolve_profile(monkeypatch, "--config", str(copy), sandbox=provider)
        assert self._providers(resolved.sandbox) == {provider}
        assert self._providers(resolved.judge_sandbox) == {"local"}
        assert resolved.judge_sandbox.local.shell == "/bin/zsh"

    @pytest.mark.parametrize(
        "block",
        [
            # The config files give the provider in use, with a setting of its own config taken out.
            "sandbox:\n  opensandbox:\n    _delete_key: attribution\n",
            "sandbox:\n  default_metadata: null\n",
            # The block is moved to another name.
            "task_sandbox:\n  _inherit_from: sandbox\n",
        ],
    )
    def test_sandbox_naming_the_provider_the_config_files_give_changes_nothing(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, block: str
    ) -> None:
        monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused")
        extra = tmp_path / "extra.yaml"
        extra.write_text(block)
        without = self._resolve_profile(monkeypatch, "--config", str(extra), sandbox=None)
        resolved = self._resolve_profile(monkeypatch, "--config", str(extra), sandbox="opensandbox")
        assert OmegaConf.to_container(resolved, resolve=False) == OmegaConf.to_container(without, resolve=False)

    @pytest.mark.parametrize(
        "moved", ["task_sandbox:\n  _inherit_from: sandbox\n", "task_sandbox: ${inherit_from:sandbox}\n"]
    )
    def test_sandbox_switches_the_provider_of_a_block_moved_to_another_name(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, moved: str
    ) -> None:
        """`_inherit_from` at the top level moves the block; the block under its new name is the one to hold."""
        extra = tmp_path / "moved.yaml"
        extra.write_text(moved)
        resolved = self._resolve_profile(monkeypatch, "--config", str(extra), sandbox="docker")
        assert "sandbox" not in resolved
        assert self._providers(resolved.task_sandbox) == {"docker"}
        assert resolved.task_sandbox.default_metadata["sandbox-api"] == "docker-cli"

    def test_sandbox_replaces_the_label_of_a_replaced_provider_when_the_selected_one_ships_in_a_search_root(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """The replaced provider's own label is looked up in every search root, not only beside the selected
        provider's config."""
        mine = tmp_path / "nemo_gym" / "sandbox" / "providers" / "mine" / "configs" / "mine.yaml"
        mine.parent.mkdir(parents=True)
        mine.write_text("sandbox:\n  default_metadata:\n    sandbox-api: mine\n  mine:\n    setting: 1\n")
        monkeypatch.setenv("NEMO_GYM_EXTRA_ROOTS", str(tmp_path))
        resolved = self._resolve_profile(monkeypatch, sandbox="mine")
        assert self._providers(resolved.sandbox) == {"mine"}
        assert resolved.sandbox.default_metadata["sandbox-api"] == "mine"

    def test_sandbox_replaces_the_replaced_providers_own_label_and_keeps_one_the_run_gives(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused")
        without = self._resolve_profile(monkeypatch, sandbox=None)
        own_label = without.sandbox.default_metadata["sandbox-api"]
        switched = self._resolve_profile(monkeypatch, sandbox="docker")
        assert switched.sandbox.default_metadata["sandbox-api"] not in (own_label, None)
        given = self._resolve_profile(monkeypatch, "++sandbox.default_metadata.sandbox-api=mine", sandbox="docker")
        assert given.sandbox.default_metadata["sandbox-api"] == "mine"

    def test_sandbox_says_when_the_block_is_not_a_mapping(self, monkeypatch: MonkeyPatch) -> None:
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        resolved = self._resolve_profile(monkeypatch, "++sandbox=not_a_block", sandbox="docker")
        assert resolved.sandbox == "not_a_block"
        assert [message for message in warnings if "not a mapping" in message]

    def test_sandbox_naming_the_provider_in_use_still_drops_another_one_set_on_the_command_line(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused")
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        resolved = self._resolve(
            monkeypatch,
            *["eval", "run", "--benchmark", "gpqa", "--agent-type", self._PROFILE, "--sandbox", "opensandbox"],
            *["--model-type", "vllm_model"],
            *self._profile_overrides("gpqa_mcqa_claude_code_agent", "claude_code_agent"),
            "++sandbox.docker.create.use_init=false",
        )
        assert set(resolved.sandbox) - {"default_metadata"} == {"opensandbox"}
        (warning,) = [message for message in warnings if "--sandbox selected" in message]
        assert "sandbox.docker" in warning

    def test_sandbox_without_a_target_selects_the_provider_config(self, monkeypatch: MonkeyPatch) -> None:
        _, overrides = _dispatch_for(monkeypatch, ["eval", "run", "--benchmark", "gpqa", "--sandbox", "docker"])
        (token,) = [override for override in overrides if override.startswith("+_selected_sandbox_config=")]
        assert token.endswith("nemo_gym/sandbox/providers/docker/configs/docker.yaml'")

    def test_sandbox_without_a_target_refuses_a_provider_that_does_not_exist(
        self, monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture
    ) -> None:
        monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: None)
        monkeypatch.setattr(
            sys, "argv", ["gym", "eval", "run", "--benchmark", "gpqa", "--sandbox", "no_such_provider"]
        )
        with pytest.raises(SystemExit):
            main()
        assert "No sandbox provider config found" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "command", [["env", "start"], ["env", "validate"], ["env", "prefetch"], ["env", "resolve"]]
    )
    def test_sandbox_resolves_the_same_config_on_commands_that_collect_no_rollouts(
        self, monkeypatch: MonkeyPatch, command: list[str]
    ) -> None:
        """Starting the servers and then collecting from them needs both commands to resolve one provider."""
        selection = ["--benchmark", "gpqa", "--agent-type", self._PROFILE, "--sandbox", "docker"]
        selection += [
            "--model-type",
            "vllm_model",
            *self._profile_overrides("gpqa_mcqa_claude_code_agent", "claude_code_agent"),
        ]
        resolved = self._resolve(monkeypatch, *command, *selection)
        assert set(resolved.sandbox) - {"default_metadata"} == {"docker"}
        assert OmegaConf.to_container(resolved.sandbox, resolve=False) == OmegaConf.to_container(
            self._resolve(monkeypatch, "eval", "run", *selection).sandbox, resolve=False
        )

    def test_sandbox_on_a_command_that_collects_no_rollouts_refuses_a_provider_that_does_not_exist(
        self, monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture
    ) -> None:
        monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: None)
        monkeypatch.setattr(
            sys, "argv", ["gym", "env", "start", "--benchmark", "gpqa", "--sandbox", "no_such_provider"]
        )
        with pytest.raises(SystemExit):
            main()
        assert "No sandbox provider config found" in capsys.readouterr().err

    def test_sandbox_is_ignored_with_no_serve(self, monkeypatch: MonkeyPatch) -> None:
        """The servers already running chose their provider, so the flag adds nothing to the run."""
        warnings: list[str] = []
        monkeypatch.setattr(cli_main.logger, "warning", lambda message, *args: warnings.append(message))
        argv = ["eval", "run", "--no-serve", "--benchmark", "gpqa"]
        _, with_flag = _dispatch_for(monkeypatch, [*argv, "--sandbox", "docker"])
        _, without = _dispatch_for(monkeypatch, argv)
        assert with_flag == without
        assert warnings == ["--sandbox is ignored with --no-serve: the servers already running chose their provider."]

    @pytest.mark.parametrize("selection", [[], ["--agent", "gpqa_mcqa_simple_agent"], ["--agent", "simple_agent"]])
    def test_sandbox_is_ignored_when_the_agent_selection_loads_no_sandbox_block(
        self, monkeypatch: MonkeyPatch, selection: list[str]
    ) -> None:
        """The benchmark runs as its configs wrote it, as when the flag was not read for such a run."""
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        argv = ["eval", "run", "--benchmark", "gpqa", "--model-type", "vllm_model", *selection]
        with_flag = self._resolve(monkeypatch, *argv, "--sandbox", "docker")
        ignored = [message for message in warnings if message.startswith("--sandbox is ignored")]
        assert len(ignored) == 1
        assert OmegaConf.to_container(with_flag, resolve=False) == OmegaConf.to_container(
            self._resolve(monkeypatch, *argv), resolve=False
        )

    @pytest.mark.parametrize(
        ("benchmark", "composed"),
        [
            ("hle/opencode", "hle_claude_code_agent"),
            ("apex_shortlist/pi", "apex_shortlist_claude_code_agent"),
        ],
    )
    def test_printed_override_reaches_an_agent_composed_from_an_inherited_one(
        self, monkeypatch: MonkeyPatch, benchmark: str, composed: str
    ) -> None:
        """A benchmark whose agent inherits its implementation composes under the name the missing-value error
        prints, and the override the error prints sets the value on that instance."""
        argv = ["eval", "run", "--benchmark", benchmark, "--agent-type", self._PROFILE, "--sandbox", "docker"]
        argv += ["--model-type", "vllm_model"]
        with pytest.raises(ConfigMissingValuesError) as error:
            self._resolve(monkeypatch, *argv)
        (printed,) = [line.strip() for line in str(error.value).splitlines() if line.startswith("  ++")]
        assert printed == f"++{composed}.responses_api_agents.claude_code_agent.sandbox_config.image=<value>"

        resolved = self._resolve(monkeypatch, *argv, printed.replace("<value>", "ubuntu:24.04"))
        agents = {agent.name: agent for agent in gc.GlobalConfigDictParser()._agent_instances(resolved)}
        assert agents[composed].agent_type == "claude_code_agent"
        assert agents[composed].server_config.sandbox_config.image == "ubuntu:24.04"
        # An environment server of the benchmark runs the composed instance.
        bound = {
            reference.name
            for instance in resolved.values()
            if isinstance(instance, DictConfig) and "environment_servers" in instance
            for server in instance.environment_servers.values()
            for reference in gc.environment_server_agent_refs(server)
        }
        assert composed in bound

    @pytest.mark.parametrize(
        ("benchmark", "harness", "reason"),
        [
            # The resources server names its provider in `sandbox_provider` ...
            ("swebench/pro/opencode", "claude_code_agent", "creates the task's sandbox and lends it to the agent"),
            # ... or lends through `sandbox_provider_ref`.
            (
                "terminal_bench_science/codex",
                "claude_code_agent",
                "terminal_bench_science_codex_resources_server creates the task's sandbox and lends it",
            ),
            ("critpt", "claude_code_agent", "reaches critpt_benchmark_agent through the agent's own /run"),
            ("biomnibench_da", "claude_code_agent", "the workload has none: its agent owns its environment"),
            ("gpqa", "droid_agent", "droid_agent ships no benchmark profile"),
            # Its environment servers order a multi-turn episode with a user simulator.
            ("bird_interact", "claude_code_agent", "ordered by bird_interact_a_interact (bird_interact)"),
        ],
    )
    def test_refusal_says_why_the_benchmark_profile_was_not_composed(
        self, monkeypatch: MonkeyPatch, benchmark: str, harness: str, reason: str
    ) -> None:
        for name in ("JUDGE_BASE_URL", "JUDGE_API_KEY", "JUDGE_MODEL", "OPENAI_API_KEY"):
            monkeypatch.setenv(name, "unused")
        argv = ["eval", "run", "--benchmark", benchmark, "--agent-type", harness, "--model-type", "vllm_model"]
        argv += [f"++user_model_{key}=unused" for key in ("base_url", "api_key", "name")]
        with pytest.raises(AgentCompositionError) as error:
            self._resolve(monkeypatch, *argv)
        message = str(error.value)
        assert message.startswith(f"--agent loaded {harness} ({harness}), but these tasks")
        assert reason in message
        assert "Did you mean" not in message

    @pytest.mark.parametrize(
        "selection",
        [
            # Names the `sandbox` block and loads no provider config.
            ["--resources-server", "code_gen"],
            ["--config", "resources_servers/critpt_custom_grader/configs/critpt_custom_grader.yaml"],
        ],
    )
    @pytest.mark.parametrize("provider", ["docker", "opensandbox"])
    def test_sandbox_selects_the_provider_for_a_resources_server_that_creates_sandboxes(
        self, monkeypatch: MonkeyPatch, selection: list[str], provider: str
    ) -> None:
        """No agent is selected: the resources server's own sandboxes start on the selected provider."""
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        argv = ["env", "validate", *selection, "--model-type", "vllm_model"]
        assert "sandbox" not in self._resolve(monkeypatch, *argv)
        resolved = self._resolve(monkeypatch, *argv, "--sandbox", provider)
        assert set(resolved.sandbox) - {"default_metadata"} == {provider}
        assert not [message for message in warnings if message.startswith("--sandbox")]

    def test_sandbox_leaves_a_block_of_another_name_on_the_provider_its_config_sets(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """A provider config binds the `sandbox` block, so a server that names another block is not switched."""
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        argv = ["env", "validate", "--config", "benchmarks/hle_diamond/sandbox_docker_local.yaml"]
        argv += ["--model-type", "vllm_model"]
        with_flag = self._resolve(monkeypatch, *argv, "--sandbox", "opensandbox")
        (warning,) = [message for message in warnings if message.startswith("--sandbox is ignored")]
        assert "`sandbox_docker` keep the provider their config sets" in warning
        assert OmegaConf.to_container(with_flag, resolve=False) == OmegaConf.to_container(
            self._resolve(monkeypatch, *argv), resolve=False
        )

    _CODE_GEN = ["env", "validate", "--resources-server", "code_gen", "--model-type", "vllm_model"]

    @pytest.mark.parametrize("directive", ["_copy", "_inherit_from"])
    def test_sandbox_keeps_what_a_resources_servers_block_inherits(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, directive: str
    ) -> None:
        """Naming the provider in use keeps its inherited tuning; switching keeps the common settings and
        leaves one provider."""
        monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused")
        shared = tmp_path / "shared.yaml"
        shared.write_text(
            "shared_sandbox:\n  default_metadata:\n    team: review\n"
            "  docker:\n    create:\n      use_init: false\n      start_timeout_s: 123\n"
            f"sandbox:\n  {directive}: shared_sandbox\n"
        )
        argv = [*self._CODE_GEN, "--config", str(shared)]
        for resolved in (self._resolve(monkeypatch, *argv), self._resolve(monkeypatch, *argv, "--sandbox", "docker")):
            assert self._providers(resolved.sandbox) == {"docker"}
            assert resolved.sandbox.docker.create.use_init is False
            assert resolved.sandbox.docker.create.start_timeout_s == 123
            assert resolved.sandbox.default_metadata.team == "review"
        switched = self._resolve(monkeypatch, *argv, "--sandbox", "opensandbox")
        assert self._providers(switched.sandbox) == {"opensandbox"}
        assert switched.sandbox.default_metadata.team == "review"

    def test_sandbox_replaces_the_provider_of_a_resources_servers_block_that_is_an_alias_into_another_file(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused")
        (tmp_path / "a.yaml").write_text(
            "shared_sandbox:\n  default_metadata:\n    team: review\n"
            "  opensandbox:\n    connection:\n      api_key: unused\n"
        )
        (tmp_path / "b.yaml").write_text("sandbox: ${shared_sandbox}\n")
        argv = [*self._CODE_GEN, "--config", str(tmp_path / "a.yaml"), "--config", str(tmp_path / "b.yaml")]
        assert self._providers(self._resolve(monkeypatch, *argv).sandbox) == {"opensandbox"}
        resolved = self._resolve(monkeypatch, *argv, "--sandbox", "docker")
        assert self._providers(resolved.sandbox) == {"docker"}
        assert resolved.sandbox.default_metadata.team == "review"

    def test_sandbox_reaches_a_block_that_is_an_alias_to_the_block_the_flag_supplies(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """`shared_sandbox: ${sandbox}` names a block that exists only once the flag supplies it; the
        diagnostics read it unresolved, and it is not reported as keeping another provider."""
        alias = tmp_path / "alias.yaml"
        alias.write_text("shared_sandbox: ${sandbox}\n")
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        resolved = self._resolve(monkeypatch, *self._CODE_GEN, "--config", str(alias), "--sandbox", "docker")
        assert self._providers(resolved.sandbox) == {"docker"}
        assert self._providers(resolved.shared_sandbox) == {"docker"}
        assert not [message for message in warnings if message.startswith("--sandbox")]

    def test_sandbox_reaches_a_server_that_names_the_block_as_an_interpolation(self, monkeypatch: MonkeyPatch) -> None:
        """`sandbox_provider: ${sandbox}` names the block as much as `sandbox_provider: sandbox` does."""
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        config = "responses_api_agents/harbor_agent/configs/harbor_agent_opensandbox.yaml"
        argv = ["env", "validate", "--config", config, "--model-type", "vllm_model", "--sandbox", "docker"]
        resolved = self._resolve(monkeypatch, *argv)
        assert self._providers(resolved.sandbox) == {"docker"}
        assert not [message for message in warnings if message.startswith("--sandbox is ignored")]

    def test_sandbox_reaches_a_server_that_names_an_alias_of_an_alias_of_the_block(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """Nothing names `sandbox` itself: the server names `second`, which is `first`, which is `sandbox`."""
        aliases = tmp_path / "aliases.yaml"
        aliases.write_text("second: ${first}\nfirst: ${sandbox}\n")
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        named = "++code_gen.resources_servers.code_gen.sandbox_provider=second"
        resolved = self._resolve(monkeypatch, *self._CODE_GEN, "--config", str(aliases), named, "--sandbox", "docker")
        assert self._providers(resolved.second) == {"docker"}
        assert not [message for message in warnings if message.startswith("--sandbox")]

    def test_sandbox_supplies_the_block_a_copy_is_written_from(self, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
        """No config defines `sandbox`, so the flag's block is in place before the copy is made."""
        monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused")
        copy = tmp_path / "copy.yaml"
        copy.write_text("task_sandbox:\n  _copy: sandbox\n")
        argv = [*self._CODE_GEN, "--config", str(copy), "--sandbox", "opensandbox"]
        resolved = self._resolve(monkeypatch, *argv)
        assert self._providers(resolved.sandbox) == {"opensandbox"}
        assert self._providers(resolved.task_sandbox) == {"opensandbox"}

    def test_sandbox_reaches_a_server_that_names_a_copy_of_an_alias_of_the_block(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """Copies and aliases chain in either order: the server names `task_sandbox`, a copy of `alias`."""
        chain = tmp_path / "chain.yaml"
        chain.write_text("task_sandbox:\n  _copy: alias\nalias: ${sandbox}\n")
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        named = "++code_gen.resources_servers.code_gen.sandbox_provider=task_sandbox"
        resolved = self._resolve(monkeypatch, *self._CODE_GEN, "--config", str(chain), named, "--sandbox", "docker")
        assert self._providers(resolved.task_sandbox) == {"docker"}
        assert not [message for message in warnings if message.startswith("--sandbox")]

    def test_sandbox_gives_the_provider_to_a_copy_of_a_block_that_held_settings_only(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        copy = tmp_path / "copy.yaml"
        copy.write_text("sandbox:\n  default_metadata:\n    team: x\ntask_sandbox:\n  _copy: sandbox\n")
        named = "++code_gen.resources_servers.code_gen.sandbox_provider=task_sandbox"
        resolved = self._resolve(monkeypatch, *self._CODE_GEN, "--config", str(copy), named, "--sandbox", "docker")
        assert self._providers(resolved.sandbox) == {"docker"}
        assert self._providers(resolved.task_sandbox) == {"docker"}
        assert resolved.task_sandbox.default_metadata.team == "x"

    def test_sandbox_is_ignored_when_an_oc_select_key_names_another_block(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        """The default of an `oc.select` names the block only while its key is unset."""
        select = tmp_path / "select.yaml"
        select.write_text("other:\n  local: {}\n")
        named = "++code_gen.resources_servers.code_gen.sandbox_provider=${oc.select:chosen_block,sandbox}"
        argv = [*self._CODE_GEN, "--config", str(select), named, "--sandbox", "docker"]
        assert self._providers(self._resolve(monkeypatch, *argv).sandbox) == {"docker"}
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        resolved = self._resolve(monkeypatch, *argv, "++chosen_block=other")
        assert "sandbox" not in resolved
        assert self._providers(resolved.other) == {"local"}
        (warning,) = [message for message in warnings if message.startswith("--sandbox is ignored")]
        assert "Sandboxes created from `other` keep the provider their config sets." in warning

    @pytest.mark.parametrize("command", [["env", "start"], ["env", "validate"], ["env", "prefetch"]])
    def test_env_commands_describe_the_sandbox_flag_for_servers_and_agents(
        self, monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture, command: list[str]
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["gym", *command, "--help"])
        with pytest.raises(SystemExit):
            main()
        help_text = " ".join(capsys.readouterr().out.split())
        assert "sandboxes that servers and agents create from the `sandbox` block" in help_text

    def test_named_sandbox_provider_blocks_reads_names_without_resolving(self) -> None:
        config = OmegaConf.create(
            {
                "a": {"resources_servers": {"x": {"sandbox_provider": "sandbox"}}},
                "b": {"responses_api_agents": {"y": {"sandbox_provider": "other", "gpu_sandbox_provider": "gpu"}}},
                "c": {"responses_api_agents": {"z": {"sandbox_provider": None}}},
                "e": {"resources_servers": {"v": {"sandbox_provider": "${aliased}"}}},
                "f": {"resources_servers": {"w": {"sandbox_provider": "${oc.select:override_key,selected_default}"}}},
                "g": {"resources_servers": {"u": {"sandbox_provider": "${oc.env:SOME_PROVIDER}"}}},
                "d": {"servers": [{"sandbox_provider": "${sandbox}"}, {"sandbox_provider": {"docker": {}}}]},
            }
        )
        assert gc.GlobalConfigDictParser._named_sandbox_provider_blocks(config) == {
            "sandbox",
            "other",
            "gpu",
            "aliased",
            "selected_default",
        }

    @pytest.mark.parametrize(
        ("setting", "expected"),
        [
            ("${ sandbox }", {"sandbox"}),
            ("${oc.select:chosen,'sandbox'}", {"sandbox"}),
            ("${oc.select:chosen, ${sandbox}}", {"sandbox"}),
            # The key is set, so its value names the block and the default does not.
            ("${oc.select:set_key,sandbox}", {"other"}),
            ("${oc.select:nested.key,sandbox}", {"nested_block"}),
            # A default that is not a name names no block.
            ("${oc.select:chosen,null}", set()),
            ("${oc.select:chosen,true}", set()),
            ("${oc.select:chosen,3}", set()),
        ],
    )
    def test_named_sandbox_provider_blocks_reads_an_oc_select_by_its_key_then_its_default(
        self, setting: str, expected: set[str]
    ) -> None:
        config = OmegaConf.create(
            {
                "set_key": "other",
                "nested": {"key": "nested_block"},
                "a": {"resources_servers": {"x": {"sandbox_provider": setting}}},
            }
        )
        assert gc.GlobalConfigDictParser._named_sandbox_provider_blocks(config) == expected

    def test_sandbox_says_what_to_set_for_a_server_that_names_the_block_only_by_default(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """The config layer cannot read a server class's defaults, so the warning names the setting to add, and
        adding it on the command line applies the flag."""
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        argv = ["env", "validate", "--resources-server", "officeqa", "--model-type", "vllm_model"]
        argv += ["+officeqa_pro_workspace_root=/tmp/workspace", "--sandbox", "docker"]
        assert "sandbox" not in self._resolve(monkeypatch, *argv)
        (warning,) = [message for message in warnings if message.startswith("--sandbox is ignored")]
        assert "set its `sandbox_provider: sandbox`" in warning
        named = "++officeqa_pro_resources_server.resources_servers.officeqa.sandbox_provider=sandbox"
        resolved = self._resolve(monkeypatch, *argv, named)
        assert set(resolved.sandbox) - set(gc.SANDBOX_BLOCK_SETTINGS_KEYS) == {"docker"}

    def test_sandbox_reports_a_second_provider_field_that_names_another_block(self, monkeypatch: MonkeyPatch) -> None:
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        monkeypatch.setenv("OPENSANDBOX_API_KEY", "unused")
        argv = ["env", "validate", "--config", "resources_servers/deepcad/configs/opencode.yaml"]
        argv += ["--model-type", "vllm_model", "+default_host=192.0.2.1", "--sandbox", "opensandbox"]
        resolved = self._resolve(monkeypatch, *argv)
        assert set(resolved.sandbox) - set(gc.SANDBOX_BLOCK_SETTINGS_KEYS) == {"opensandbox"}
        assert set(resolved.agent_sandbox) - set(gc.SANDBOX_BLOCK_SETTINGS_KEYS) == {"docker"}
        (kept,) = [message for message in warnings if message.startswith("--sandbox chooses the provider")]
        assert "`agent_sandbox` keep the provider their config sets" in kept
        (replaced,) = [message for message in warnings if message.startswith("--sandbox selected")]
        assert replaced.endswith("no longer apply: sandbox.docker")

    def test_sandbox_wins_over_another_provider_set_on_the_command_line(self, monkeypatch: MonkeyPatch) -> None:
        composed = "gpqa_mcqa_claude_code_agent"
        warnings: list[str] = []
        monkeypatch.setattr(gc.logger, "warning", lambda message, *args: warnings.append(message))
        resolved = self._resolve(
            monkeypatch,
            *["eval", "run", "--benchmark", "gpqa", "--agent-type", self._PROFILE, "--sandbox", "docker"],
            *["--model-type", "vllm_model"],
            *self._profile_overrides(composed, "claude_code_agent"),
            "++sandbox.opensandbox.connection.domain=example.invalid",
            "++sandbox.docker.create.use_init=false",
        )
        # One provider is left, so an agent can resolve the block; a setting for the selected provider is kept.
        assert set(resolved.sandbox) - {"default_metadata"} == {"docker"}
        assert resolved.sandbox.docker.create.use_init is False
        (warning,) = [message for message in warnings if "--sandbox selected" in message]
        assert "sandbox.opensandbox" in warning

    def test_printed_rebinding_runs_the_selected_agent(self, monkeypatch: MonkeyPatch) -> None:
        argv = ["eval", "run", "--benchmark", "swebench/pro/opencode", "--agent-type", "codex_agent"]
        argv += ["--model-type", "vllm_model", "--allow-unsupported-pairing"]
        with pytest.raises(AgentCompositionError) as error:
            self._resolve(monkeypatch, *argv)
        (rebinding,) = [line.strip() for line in str(error.value).splitlines() if line.startswith("  ++")]

        resolved = self._resolve(monkeypatch, *argv, rebinding)
        route = resolved.swebench_pro_opencode_single_agent_turn.environment_servers.single_agent_turn
        assert route.agent_server.name == "codex_agent"
        assert list(resolved.codex_agent.responses_api_agents) == ["codex_agent"]

    def test_agent_type_is_rejected_with_no_serve(self, monkeypatch: MonkeyPatch, capsys) -> None:
        monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: None)
        monkeypatch.setattr(sys, "argv", ["gym", "eval", "run", "--no-serve", "--agent-type", "hermes_agent"])

        with pytest.raises(SystemExit):
            cli_main.main()

        assert "cannot be combined with `--no-serve`" in capsys.readouterr().err

    def test_unknown_name_suggests_a_close_one(self, monkeypatch: MonkeyPatch, capsys) -> None:
        monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: None)
        monkeypatch.setattr(sys, "argv", ["gym", "env", "start", "--agent-type", "hermes_agnt"])
        with pytest.raises(SystemExit):
            main()
        assert "Did you mean `hermes_agent`?" in capsys.readouterr().err


class TestDidYouMean:
    """difflib-backed "did you mean?" hints for mistyped commands, flags, and component names (proposal UX 4)."""

    def test_helper_suggests_close_match(self) -> None:
        from nemo_gym.utils.text import did_you_mean

        assert did_you_mean("evl", ["list", "eval", "env"]) == " Did you mean `eval`?"

    def test_helper_silent_when_nothing_close(self) -> None:
        from nemo_gym.utils.text import did_you_mean

        assert did_you_mean("zzzzzz", ["list", "eval", "env"]) == ""

    def test_helper_does_not_suggest_exact_match(self) -> None:
        from nemo_gym.utils.text import did_you_mean

        assert did_you_mean("eval", ["list", "eval", "env"]) == ""

    def test_helper_suggests_next_close_match_after_excluding_exact(self) -> None:
        from nemo_gym.utils.text import did_you_mean

        assert did_you_mean("eval", ["eval", "eval2"]) == " Did you mean `eval2`?"

    def _isolate_roots(self, monkeypatch: MonkeyPatch, root: Path) -> None:
        monkeypatch.setattr("nemo_gym.PARENT_DIR", root)
        monkeypatch.setattr("nemo_gym.WORKING_DIR", root)
        monkeypatch.chdir(root)

    def _make_agents(self, root: Path) -> None:
        agents = root / "responses_api_agents"
        (agents / "foo" / "configs").mkdir(parents=True)  # folder exists, but no YAML configs
        (agents / "fooo" / "configs").mkdir(parents=True)
        (agents / "fooo" / "configs" / "fooo.yaml").write_text("{}\n")

    def test_existing_folder_without_configs_gets_no_hint(self, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
        # `foo/` exists but has no configs: report the missing config, don't suggest `fooo`.
        self._make_agents(tmp_path)
        self._isolate_roots(monkeypatch, tmp_path)

        with pytest.raises(ValueError) as exc_info:
            asset_config_path("agent-type", "foo")

        message = str(exc_info.value)
        assert "responses_api_agents/foo/configs/foo.yaml" in message
        assert "does not exist" in message
        assert "Did you mean" not in message

    def test_typo_in_folder_name_still_gets_hint(self, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
        self._make_agents(tmp_path)
        self._isolate_roots(monkeypatch, tmp_path)

        with pytest.raises(ValueError) as exc_info:
            asset_config_path("agent-type", "foooo")

        assert "Did you mean `fooo`?" in str(exc_info.value)

    def _run_expecting_exit(self, monkeypatch: MonkeyPatch, capsys, argv: list[str]) -> str:
        monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: None)
        monkeypatch.setattr(sys, "argv", ["gym", *argv])
        with pytest.raises(SystemExit):
            main()
        return capsys.readouterr().err

    def test_mistyped_group(self, monkeypatch: MonkeyPatch, capsys) -> None:
        err = self._run_expecting_exit(monkeypatch, capsys, ["evl"])
        assert "invalid choice: 'evl'" in err
        assert "Did you mean `eval`?" in err

    def test_mistyped_action(self, monkeypatch: MonkeyPatch, capsys) -> None:
        err = self._run_expecting_exit(monkeypatch, capsys, ["eval", "rnu"])
        assert "Did you mean `run`?" in err

    def test_mistyped_flag_choice(self, monkeypatch: MonkeyPatch, capsys) -> None:
        # --storage validates choices, so the parser-level hint kicks in.
        err = self._run_expecting_exit(monkeypatch, capsys, ["dataset", "upload", "--storage", "gitlb"])
        assert "Did you mean `gitlab`?" in err

    def test_misspelled_flag(self, monkeypatch: MonkeyPatch, capsys) -> None:
        err = self._run_expecting_exit(monkeypatch, capsys, ["eval", "run", "--benchmrk", "aalcr"])
        assert "unrecognized arguments: --benchmrk" in err
        assert "Did you mean `--benchmark`?" in err

    def test_misspelled_component_name(self, monkeypatch: MonkeyPatch, capsys) -> None:
        err = self._run_expecting_exit(monkeypatch, capsys, ["eval", "prepare", "--benchmark", "aalcrr"])
        assert "Did you mean `aalcr`?" in err

    def test_misspelled_component_flavor(self, monkeypatch: MonkeyPatch, capsys) -> None:
        err = self._run_expecting_exit(
            monkeypatch, capsys, ["eval", "run", "--resources-server", "math_with_judge/dapo17"]
        )
        assert "Did you mean `dapo17k`?" in err

    def test_benchmark_group_dir_suggests_a_nested_token(self, monkeypatch: MonkeyPatch, capsys) -> None:
        # `livecodebench` is a directory that only groups benchmarks (its configs are nested), so it is not
        # itself a valid `--benchmark` value. The hint must point at a real nested token, not circle back to
        # the bare directory name.
        err = self._run_expecting_exit(monkeypatch, capsys, ["eval", "run", "--benchmark", "livecodebench"])
        assert "Did you mean `livecodebench/" in err
        assert "Did you mean `livecodebench`?" not in err

    def test_benchmark_group_dir_with_flavor_configs_subdir(self, monkeypatch: MonkeyPatch, capsys) -> None:
        # tau2 keeps its benchmarks under `configs/`; the hint should surface one of those tokens.
        err = self._run_expecting_exit(monkeypatch, capsys, ["eval", "prepare", "--benchmark", "tau2"])
        assert "Did you mean `tau2/configs/" in err


class TestSearchDir:
    """--search-dir registers extra roots that the name->config selectors also search (REQ 5)."""

    def _make_user_benchmark(self, tmp_path, name: str = "mybench") -> None:
        bench_dir = tmp_path / "benchmarks" / name
        bench_dir.mkdir(parents=True)
        # A `type: benchmark` dataset so the config is discoverable as a real benchmark (the "did you mean"
        # suggestions enumerate real benchmark tokens); resolution itself only needs the file to exist.
        (bench_dir / "config.yaml").write_text("x:\n  datasets:\n  - type: benchmark\n")

    def test_resolves_component_from_user_dir(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        self._make_user_benchmark(tmp_path)
        _, overrides = _dispatch_for(
            monkeypatch, ["eval", "prepare", "--benchmark", "mybench", "--search-dir", str(tmp_path)]
        )
        # User-dir matches are returned rooted so Hydra can resolve them.
        assert overrides == [f"+config_paths=[{tmp_path / 'benchmarks' / 'mybench' / 'config.yaml'}]"]

    def test_builtin_resolves_when_search_dir_lacks_it(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        # A built-in still resolves under WORKING_DIR when a --search-dir is provided that does not shadow it.
        _, overrides = _dispatch_for(
            monkeypatch, ["eval", "prepare", "--benchmark", "gsm8k", "--search-dir", str(tmp_path)]
        )
        assert overrides == [f"+config_paths=[{WORKING_DIR / 'benchmarks/gsm8k/config.yaml'}]"]

    def test_collision_prefers_search_dir_and_warns(self, monkeypatch: MonkeyPatch, tmp_path, caplog) -> None:
        # A built-in name also present in a --search-dir resolves to the higher-priority --search-dir copy
        # (matching `gym list`'s earlier-root-wins rule), with a warning about the shadowed built-in.
        self._make_user_benchmark(tmp_path, name="gsm8k")  # gsm8k also exists under WORKING_DIR
        with caplog.at_level(logging.WARNING):
            _, overrides = _dispatch_for(
                monkeypatch, ["eval", "prepare", "--benchmark", "gsm8k", "--search-dir", str(tmp_path)]
            )
        assert overrides == [f"+config_paths=[{tmp_path / 'benchmarks' / 'gsm8k' / 'config.yaml'}]"]
        assert "matches multiple configs" in caplog.text
        assert str(WORKING_DIR / "benchmarks" / "gsm8k" / "config.yaml") in caplog.text

    def test_search_dir_alone_emits_nothing(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        # --search-dir is consumed by the selectors; on its own it is not a Hydra override.
        _, overrides = _dispatch_for(monkeypatch, ["eval", "prepare", "--search-dir", str(tmp_path)])
        assert overrides == []

    def test_did_you_mean_spans_user_dir(self, monkeypatch: MonkeyPatch, tmp_path, capsys) -> None:
        self._make_user_benchmark(tmp_path)
        monkeypatch.setattr(cli_main, "dispatch", lambda target, overrides: None)
        monkeypatch.setattr(
            sys, "argv", ["gym", "eval", "prepare", "--benchmark", "mybnch", "--search-dir", str(tmp_path)]
        )
        with pytest.raises(SystemExit):
            main()
        assert "Did you mean `mybench`?" in capsys.readouterr().err


class TestInstallRootResolution:
    """Built-in assets resolve from the Gym install root regardless of cwd (REQ C2/C5).

    In a wheel install PARENT_DIR is site-packages (where the asset trees are installed) while the
    user runs from an unrelated project dir, so WORKING_DIR/cwd is not the install root. The selector
    must still find built-ins under PARENT_DIR. Editable-from-repo keeps working because PARENT_DIR,
    WORKING_DIR, and cwd all coincide and dedupe to a single root.
    """

    def _make_resources_server(self, root, name: str = "foo") -> None:
        config_dir = root / "resources_servers" / name / "configs"
        config_dir.mkdir(parents=True)
        (config_dir / f"{name}.yaml").write_text("{}\n")

    def test_builtin_resolves_from_install_root_when_cwd_differs(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        install_root = tmp_path / "site-packages"
        user_cwd = tmp_path / "my-project"
        install_root.mkdir()
        user_cwd.mkdir()
        self._make_resources_server(install_root)  # built-in only under the install root
        monkeypatch.setattr("nemo_gym.PARENT_DIR", install_root)
        monkeypatch.setattr("nemo_gym.WORKING_DIR", user_cwd)
        monkeypatch.chdir(user_cwd)

        resolved = asset_config_path("resources-server", "foo")
        assert resolved == str(install_root / "resources_servers" / "foo" / "configs" / "foo.yaml")

    def test_user_cwd_asset_resolves_when_not_builtin(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        install_root = tmp_path / "site-packages"
        user_cwd = tmp_path / "my-project"
        install_root.mkdir()
        user_cwd.mkdir()
        self._make_resources_server(user_cwd, name="myenv")  # exists only in the user's project
        monkeypatch.setattr("nemo_gym.PARENT_DIR", install_root)
        monkeypatch.setattr("nemo_gym.WORKING_DIR", user_cwd)
        monkeypatch.chdir(user_cwd)

        resolved = asset_config_path("resources-server", "myenv")
        assert resolved == str(user_cwd / "resources_servers" / "myenv" / "configs" / "myenv.yaml")

    def test_same_name_in_install_root_and_cwd_prefers_cwd(self, monkeypatch: MonkeyPatch, tmp_path, caplog) -> None:
        # A user asset in cwd shadows a built-in of the same name (cwd outranks the install root), with a warning.
        install_root = tmp_path / "site-packages"
        user_cwd = tmp_path / "my-project"
        install_root.mkdir()
        user_cwd.mkdir()
        self._make_resources_server(install_root)
        self._make_resources_server(user_cwd)
        monkeypatch.setattr("nemo_gym.PARENT_DIR", install_root)
        monkeypatch.setattr("nemo_gym.WORKING_DIR", user_cwd)
        monkeypatch.chdir(user_cwd)

        with caplog.at_level(logging.WARNING):
            resolved = asset_config_path("resources-server", "foo")
        assert resolved == str(user_cwd / "resources_servers" / "foo" / "configs" / "foo.yaml")
        assert "matches multiple configs" in caplog.text

    def test_editable_layout_single_root_not_self_ambiguous(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        # Editable install: PARENT_DIR == WORKING_DIR == cwd. The same file found via all three roots
        # must dedupe to one match, not raise a spurious ambiguity error.
        repo_root = tmp_path / "Gym"
        repo_root.mkdir()
        self._make_resources_server(repo_root)
        monkeypatch.setattr("nemo_gym.PARENT_DIR", repo_root)
        monkeypatch.setattr("nemo_gym.WORKING_DIR", repo_root)
        monkeypatch.chdir(repo_root)

        resolved = asset_config_path("resources-server", "foo")
        assert resolved == str(repo_root / "resources_servers" / "foo" / "configs" / "foo.yaml")


class TestListEnvironmentsRouting:
    def test_list_environments_dispatches(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["list", "environments"])
        assert target == "nemo_gym.cli.env:list_environments"
        assert overrides == []

    def test_list_environments_json_dispatches(self, monkeypatch: MonkeyPatch) -> None:
        target, overrides = _dispatch_for(monkeypatch, ["list", "environments", "--json"])
        assert target == "nemo_gym.cli.env:list_environments"
        assert overrides == ["+json=true"]

    def test_list_benchmarks_unknown_name_uses_benchmark_noun(self, monkeypatch: MonkeyPatch, capsys) -> None:
        # One end-to-end smoke over the real router and catalog; the kind-scoping rules themselves are
        # asserted against a synthetic catalog in tests/unit_tests/cli/test_cli.py::TestListEnvironments.
        # Substring, not equality: rich wraps to the console width and colorizes when FORCE_COLOR is set.
        monkeypatch.setattr(sys, "argv", ["gym", "list", "benchmarks", "gsm8kk"])

        with pytest.raises(SystemExit) as error:
            main()

        assert error.value.code == 1
        assert "Unknown benchmark 'gsm8kk'" in " ".join(capsys.readouterr().out.split())

    @pytest.mark.parametrize("status", ["experimental", "no-manifest"])
    def test_catalog_filters_translate_to_reserved_keys(self, monkeypatch: MonkeyPatch, status: str) -> None:
        target, overrides = _dispatch_for(
            monkeypatch,
            [
                "list",
                "environments",
                "--domain",
                "math",
                "--kind",
                "benchmark",
                "--modality",
                "text",
                "--licensing",
                "Apache-2.0",
                "--status",
                status,
                "--lifecycle",
                "active",
            ],
        )
        assert target == "nemo_gym.cli.env:list_environments"
        assert set(overrides) == {
            "+domain=math",
            "+catalog_kind=benchmark",
            "+modality='text'",
            "+licensing='Apache-2.0'",
            f"+status={status}",
            "+lifecycle=active",
        }

    def test_catalog_status_is_closed(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["gym", "list", "environments", "--status", "unknown"])
        with pytest.raises(SystemExit):
            main()

    def test_search_dir_populates_extra_roots_env_during_command_then_restores(self, monkeypatch: MonkeyPatch) -> None:
        # `--search-dir` (repeatable) is folded into NEMO_GYM_EXTRA_ROOTS for the duration of the command (no
        # Hydra override) so the roots reach every resolver, then restored so main() leaves no global state.
        seen = {}

        def fake_dispatch(target: str, overrides: list[str]) -> None:
            seen["overrides"] = overrides
            seen["env"] = os.environ.get(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME)

        monkeypatch.setattr(cli_main, "dispatch", fake_dispatch)
        monkeypatch.setattr(sys, "argv", ["gym", "list", "environments", "--search-dir", "/a", "--search-dir", "/b"])
        main()

        assert seen["overrides"] == []
        assert seen["env"] == os.pathsep.join(["/a", "/b"])  # set while the command runs
        assert NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME not in os.environ  # restored (unset) after main()

    def test_search_dir_prepends_to_pre_existing_extra_roots_env(self, monkeypatch: MonkeyPatch) -> None:
        # --search-dir roots take priority over a pre-existing NEMO_GYM_EXTRA_ROOTS (both searched), then restore.
        monkeypatch.setenv(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME, "/pre")
        seen = {}

        def fake_dispatch(target: str, overrides: list[str]) -> None:
            seen["env"] = os.environ.get(NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME)

        monkeypatch.setattr(cli_main, "dispatch", fake_dispatch)
        monkeypatch.setattr(sys, "argv", ["gym", "list", "environments", "--search-dir", "/a", "--search-dir", "/b"])
        main()

        # --search-dir roots come first, existing extra roots after, so both stay searchable
        assert seen["env"] == os.pathsep.join(["/a", "/b", "/pre"])
        assert os.environ[NEMO_GYM_EXTRA_ROOTS_ENV_VAR_NAME] == "/pre"  # original restored after main()

    def test_name_positional_becomes_component_name_override(self, monkeypatch: MonkeyPatch) -> None:
        # `gym list <type> <name>` reaches the listing command as the reserved `component_name` config key,
        # switching it into inspect mode.
        target, overrides = _dispatch_for(monkeypatch, ["list", "environments", "calendar"])
        assert target == "nemo_gym.cli.env:list_environments"
        assert overrides == ["+component_name=calendar"]


@pytest.mark.parametrize("extra", [[], ["--no-serve"]])
def test_eval_run_restores_positional_override_before_config_merge(monkeypatch, extra):
    target, overrides = _dispatch_for(
        monkeypatch, ["eval", "run", "+config_paths=[a.yaml]", "--config", "b.yaml", *extra]
    )
    assert target.endswith("collect_rollouts" if extra else "e2e_rollout_collection")
    assert overrides == ["+config_paths=[b.yaml,a.yaml]"]


@pytest.mark.parametrize("serve", [False, True])
@pytest.mark.parametrize("deletion", ["~unused_server", "~unused_server@pkg", "~unused_group/option"])
def test_eval_run_restores_equals_free_hydra_deletions(monkeypatch, serve, deletion):
    target, overrides = _dispatch_for(
        monkeypatch,
        ["eval", "run", *([] if serve else ["--no-serve"]), deletion, "+limit=3", "~second_server"],
    )
    assert target.endswith("e2e_rollout_collection" if serve else "collect_rollouts")
    assert overrides == [deletion, "+limit=3", "~second_server"]


def test_eval_run_keeps_home_relative_target(monkeypatch):
    captured = []
    monkeypatch.setattr(cli_eval, "run_target", lambda args, overrides: captured.append(args.target))
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "run", "~/tasks", "--agent", "hermes_agent"])
    cli_main.main()
    assert captured == ["~/tasks"]


@pytest.mark.parametrize(
    "target", ["~", "~/tasks", "~harbor_test_user/tasks", "trial=1", "./trial=1", "../trial=1", "/missing/trial=1"]
)
def test_eval_run_ambiguous_folder_targets_take_precedence(tmp_path, monkeypatch, target):
    import pwd
    from types import SimpleNamespace

    home = tmp_path / "home"
    (home / "tasks").mkdir(parents=True)
    (tmp_path / "trial=1").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(home))
    real_getpwnam = pwd.getpwnam
    monkeypatch.setattr(
        pwd,
        "getpwnam",
        lambda name: SimpleNamespace(pw_dir=str(home)) if name == "harbor_test_user" else real_getpwnam(name),
    )
    captured = []
    monkeypatch.setattr(cli_eval, "run_target", lambda args, overrides: captured.append((args.target, overrides)))
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "run", target, "--agent", "hermes_agent", "+limit=3"])
    cli_main.main()
    assert captured == [(target, ["+agent_name=hermes_agent", "+limit=3"])]


@pytest.mark.parametrize("override", ["trial=1", "+folder=/tmp/tasks", "~unused_server=value"])
def test_eval_run_ambiguous_nonfolders_remain_overrides(tmp_path, monkeypatch, override):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "trial=1").write_text("a file, not a task folder")
    target, overrides = _dispatch_for(monkeypatch, ["eval", "run", override])
    assert target.endswith("e2e_rollout_collection")
    assert overrides == [override]


@pytest.mark.parametrize("serve", [False, True])
def test_eval_run_keeps_long_configuration_values(monkeypatch, serve):
    value = "x" * 300
    override = f"+policy_api_key={value}"
    target, overrides = _dispatch_for(
        monkeypatch, ["eval", "run", *([] if serve else ["--no-serve"]), override, "+limit=3"]
    )
    assert target.endswith("e2e_rollout_collection" if serve else "collect_rollouts")
    assert overrides == [override, "+limit=3"]
    assert OverridesParser.create().parse_override(overrides[0]).value() == value


@pytest.mark.parametrize("serve", [False, True])
@pytest.mark.parametrize("flag", ["--only-tasks", "--exclude-tasks"])
def test_eval_run_task_selection_flags_need_a_target(monkeypatch, capsys, serve, flag):
    """Register-only flags: without a TARGET nothing consumes them, so they are refused, not dropped."""
    monkeypatch.setattr(cli_main, "dispatch", lambda *args: pytest.fail("a dropped selection must not dispatch"))
    monkeypatch.setattr(
        sys, "argv", ["gym", "eval", "run", *([] if serve else ["--no-serve"]), flag, "alpha", "+limit=3"]
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "--only-tasks and --exclude-tasks apply to a task TARGET" in capsys.readouterr().err


def _resolve_eval_run(monkeypatch: MonkeyPatch, selectors: list[str]) -> DictConfig:
    """Resolve the config `gym eval run <selectors>` would run: the CLI's config_paths, in its order, then the parser."""
    _, overrides = _dispatch_for(monkeypatch, ["eval", "run", *selectors])
    (token,) = [o for o in overrides if o.startswith("+config_paths=[")]
    config_paths = token[len("+config_paths=[") : -1].split(",")
    initial = DictConfig(
        {
            "config_paths": config_paths,
            "policy_base_url": "https://example.test/v1",
            "policy_api_key": "test-key",  # pragma: allowlist secret
            "policy_model_name": "test-model",
        }
    )
    return gc.GlobalConfigDictParser().parse(
        gc.GlobalConfigDictParserConfig(
            initial_global_config_dict=initial, skip_load_from_cli=True, skip_load_from_dotenv=True, offline=True
        )
    )


class TestModelTypeKeepsBenchmarkPolicySettings:
    """`--model-type vllm_model` merges after the benchmark config, so it must not reset what the benchmark set."""

    POLICY_SETTINGS = {
        "extra_body": {"thinking_token_budget": 17408},
        "chat_template_kwargs": {"enable_thinking": True},
        "sampling_overrides": {"temperature": 0.6},
    }

    def test_benchmark_policy_settings_survive_the_model_type_config(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        bench_dir = tmp_path / "benchmarks" / "budget_probe"
        bench_dir.mkdir(parents=True)
        (bench_dir / "config.yaml").write_text(
            json.dumps({"policy_model": {"responses_api_models": {"vllm_model": self.POLICY_SETTINGS}}})
        )
        selectors = ["--search-dir", str(tmp_path), "--benchmark", "budget_probe", "--model-type", "vllm_model"]

        resolved = _resolve_eval_run(monkeypatch, selectors)

        # The model-type config is the later sibling, i.e. the one whose values would win.
        assert resolved["config_paths"][-1].endswith("responses_api_models/vllm_model/configs/vllm_model.yaml")
        vllm_model = resolved["policy_model"]["responses_api_models"]["vllm_model"]
        for key, value in self.POLICY_SETTINGS.items():
            assert vllm_model[key] == value, key
        assert vllm_model["entrypoint"] == "app.py"  # the model-type config still applied


@pytest.mark.parametrize("as_job_id", [False, True])
@pytest.mark.parametrize("json_output", [False, True])
def test_eval_status_reads_saved_progress(tmp_path, monkeypatch, capsys, as_job_id, json_output):
    from nemo_gym.orchestration import jobs

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    status = {
        "schema_version": "1",
        "members": {
            "a": {"completed_rollout_count": 2, "remaining_rollout_count": 1, "failures_by_class": {"judge_failed": 1}}
        },
    }
    (artifacts / "batch_status.json").write_text(json.dumps(status))
    target = str(artifacts)
    if as_job_id:
        monkeypatch.setattr(jobs, "local_index_dir", lambda: tmp_path)
        target = "gym-job-test"
        record = jobs.SubmissionRecord(
            gym_job_id=target,
            gym_version="test",
            submitted_at="now",
            run_dir=str(tmp_path),
            cluster="local",
            executor="local",
            submitted_by="test",
            benchmarks=[jobs.BenchmarkJob(benchmark="benchmark", job_dir=str(tmp_path), job_id="123")],
        )
        (tmp_path / f"{target}.json").write_text(record.dumps())
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "status", target, *(["--json"] if json_output else [])])
    cli_main.main()
    output = capsys.readouterr().out
    if json_output:
        assert list(json.loads(output).values()) == [{**status, "export": {}}]
    else:
        assert "2 completed, 1 remaining" in output
        assert '"judge_failed": 1' in output
        assert "export receipt: missing" in output


@pytest.mark.parametrize("json_output", [False, True])
def test_eval_status_reports_each_exporter_receipt_and_live_run_id(tmp_path, monkeypatch, capsys, json_output):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    status = {
        "schema_version": "1",
        "tracking": "enabled",
        "members": {"a": {"completed_rollout_count": 1, "remaining_rollout_count": 0, "failures_by_class": {}}},
    }
    (artifacts / "rollouts_batch_status.json").write_text(json.dumps(status))
    (artifacts / "rollouts_mlflow_export_done").write_text("")
    (artifacts / "rollouts_mlflow_run_id").write_text("run-123\n")
    (artifacts / "rollouts_wandb_run_id").write_text("w-7")
    # Another output's markers in the same directory belong to that output, not to this status, including an
    # output whose stem starts with this one.
    (artifacts / "other_mlflow_export_done").write_text("")
    (artifacts / "rollouts_x_mlflow_export_done").write_text("")
    (artifacts / "rollouts_x_wandb_run_id").write_text("x-9")
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "status", str(artifacts), *(["--json"] if json_output else [])])
    cli_main.main()
    output = capsys.readouterr().out
    expected = {"mlflow": {"receipt": True, "run_id": "run-123"}, "wandb": {"receipt": False, "run_id": "w-7"}}
    if json_output:
        [entry] = json.loads(output).values()
        assert entry["export"] == expected
    else:
        assert "export receipt: mlflow present (run id run-123), wandb missing (run id w-7)" in output


def _status_run_with_exports(tmp_path: Path, results: dict[str, object]) -> Path:
    """A job's benchmark directory: `artifacts/` with a status file, and `exports/` with each export's result."""
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    status = {
        "schema_version": "1",
        "tracking": "enabled",
        "members": {"a": {"completed_rollout_count": 1, "remaining_rollout_count": 0, "failures_by_class": {}}},
    }
    (artifacts / "rollouts_batch_status.json").write_text(json.dumps(status))
    exports = tmp_path / "exports"
    exports.mkdir()
    for name, payload in results.items():
        (exports / f"{name}.result.json").write_text(payload if isinstance(payload, str) else json.dumps(payload))
    return artifacts


@pytest.mark.parametrize("json_output", [False, True])
def test_eval_status_says_why_a_post_run_export_has_no_receipt(tmp_path, monkeypatch, capsys, json_output):
    artifacts = _status_run_with_exports(
        tmp_path,
        {
            "mlflow": {"state": "failed", "exit_code": 1, "error": "ConnectionError: tracking server unreachable"},
            "wandb": {"state": "running"},
            "atif": {"state": "success", "exit_code": 0, "error": None},
        },
    )
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "status", str(artifacts), *(["--json"] if json_output else [])])
    cli_main.main()
    output = capsys.readouterr().out

    if json_output:
        [entry] = json.loads(output).values()
        assert entry["export"]["mlflow"]["result"] == {
            "state": "failed",
            "error": "ConnectionError: tracking server unreachable",
        }
        assert entry["export"]["wandb"]["result"] == {"state": "running"}
        assert entry["export"]["atif"]["result"] == {"state": "success"}
    else:
        assert "export mlflow: failed: ConnectionError: tracking server unreachable" in output
        assert "export wandb: running" in output
        assert "export atif: success" in output
        # The receipt line is as it was, and a failed export is still missing its receipt.
        assert "export receipt: atif missing, mlflow missing, wandb missing" in output


def test_eval_status_survives_an_unreadable_export_result(tmp_path, monkeypatch, capsys):
    artifacts = _status_run_with_exports(tmp_path, {"mlflow": "{not json"})
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "status", str(artifacts)])
    cli_main.main()

    assert "export mlflow: unreadable" in capsys.readouterr().out


def test_eval_status_without_export_results_is_as_it_was(tmp_path, monkeypatch, capsys):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "rollouts_batch_status.json").write_text(
        json.dumps(
            {
                "schema_version": "1",
                "members": {
                    "a": {"completed_rollout_count": 1, "remaining_rollout_count": 0, "failures_by_class": {}}
                },
            }
        )
    )
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "status", str(artifacts)])
    cli_main.main()
    output = capsys.readouterr().out

    assert "export receipt: missing" in output
    assert re.search(r"^  export (?!receipt)", output, re.MULTILINE) is None


def test_eval_status_missing_artifact_is_actionable(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "status", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        cli_main.main()
    assert error.value.code == 2
    assert "No batch_status.json or Gym job record found" in capsys.readouterr().err


@pytest.mark.parametrize("json_output", [False, True])
def test_eval_lustre_stats_reads_the_stats_of_a_benchmark_dir(tmp_path, monkeypatch, capsys, json_output):
    stats = tmp_path / "logs" / "lustre-md-stats-5.tsv"
    stats.parent.mkdir()
    stats.write_text("start\t10\tn1\tMDT000b\tclose\t1\nend\t20\tn1\tMDT000b\tclose\t41\n")
    argv = ["gym", "eval", "lustre-stats", str(tmp_path), *(["--json"] if json_output else [])]
    monkeypatch.setattr(sys, "argv", argv)
    cli_main.main()
    output = capsys.readouterr().out
    if json_output:
        [total] = json.loads(output)[str(stats)]["intervals"]
        assert (total["interval"], total["requests"], total["requests_per_second"]) == ("total", 40, 4.0)
    else:
        assert "MDT000b 4.0/s" in output


@pytest.mark.parametrize(
    ("extra", "message"),
    [([], "Slurm compute sets lustre_md_stats: true"), (["+x=1"], "does not accept Hydra overrides")],
    ids=["no_stats", "override"],
)
def test_eval_lustre_stats_usage_errors(tmp_path, monkeypatch, capsys, extra, message):
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "lustre-stats", str(tmp_path), *extra])
    with pytest.raises(SystemExit) as error:
        cli_main.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_review_eval_status_lists_stem_files_and_expected_aggregation(tmp_path, monkeypatch, capsys):
    member = {
        "expected_rollout_count": 3,
        "completed_rollout_count": 2,
        "remaining_rollout_count": 1,
        "failures_by_class": {},
        "aggregation_status": "deferred",
    }
    for stem in ("math", "gsm8k"):
        (tmp_path / f"{stem}_batch_status.json").write_text(json.dumps({"members": {stem: member}}))
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "status", str(tmp_path)])
    cli_main.main()
    output = capsys.readouterr().out
    assert "math_batch_status.json" in output and "gsm8k_batch_status.json" in output
    assert "expected: 3" in output and "aggregation: deferred" in output


def test_review_eval_status_rejects_a_file_as_a_run_directory(tmp_path, monkeypatch, capsys):
    path = tmp_path / "rollouts.jsonl"
    path.write_text("")
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "status", str(path)])
    with pytest.raises(SystemExit):
        cli_main.main()
    assert "Run directory expected" in capsys.readouterr().err


def test_eval_status_prints_disabled_tracking_and_update_time(tmp_path, monkeypatch, capsys) -> None:
    status = {"tracking": "disabled", "reason": "ConfigError", "updated_at": "2026-10-16T12:34:56Z", "members": {}}
    (tmp_path / "run_batch_status.json").write_text(json.dumps(status))
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "status", str(tmp_path)])
    cli_main.main()
    output = capsys.readouterr().out
    assert "tracking: disabled" in output
    assert "ConfigError" in output
    assert "2026-10-16T12:34:56Z" in output


class TestEvalResubmitFractionFlagsHelp:
    def test_the_fraction_flags_are_described_as_reported_not_as_gates(
        self, monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture
    ) -> None:
        # Only evaluation health decides the gate; the help must not promise that these flags change the verdict.
        with pytest.raises(SystemExit):
            _dispatch_for(monkeypatch, ["eval", "resubmit", "--help"])
        help_text = " ".join(capsys.readouterr().out.split())

        assert "response gate passes" not in help_text
        assert "trial gate fails" not in help_text
        assert help_text.count("reported under criteria with applied: false") == 2
        assert "reported in warnings; it does not change the verdict" in help_text
