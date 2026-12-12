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
import math
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Optional
from unittest.mock import MagicMock, call

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE
from mlflow.utils.validation import (
    MAX_ENTITY_KEY_LENGTH,
    MAX_PARAM_VAL_LENGTH,
    MAX_PARAMS_TAGS_PER_BATCH,
    _validate_metric_name,
)
from omegaconf import DictConfig, OmegaConf
from pytest import MonkeyPatch

import nemo_gym.artifacts.exporters as exporters_module
import nemo_gym.artifacts.exporters.mlflow as mlflow_module
import nemo_gym.artifacts.exporters.wandb as wandb_module
from nemo_gym.artifacts.exporters import (
    export_metrics,
    export_rollouts,
    get_exporters,
    setup_exporters,
    teardown_exporters,
)
from nemo_gym.artifacts.exporters.base import BaseExporter
from nemo_gym.artifacts.exporters.mlflow import MLflowExporter, _flatten_config, _sanitize_key
from nemo_gym.artifacts.exporters.wandb import WandbExporter
from nemo_gym.artifacts.rollout_rows import NG_FAILURE_CLASS_KEY, NG_NO_PERSIST_KEY
from nemo_gym.config.config_types import ExporterConfig, MLFlowConfig, WANDBConfig
from nemo_gym.config.secret_utils import recursively_hide_secrets
from nemo_gym.utils import json_codec


class RecordingConfig(ExporterConfig):
    recording_enabled: bool = False

    @property
    def is_available(self) -> bool:
        return self.recording_enabled


class RecordingExporter(BaseExporter):
    """In-memory backend that records every call, so fan-out and masking are observable."""

    name: ClassVar[str] = "recording"
    fail_on_setup: ClassVar[bool] = False

    def __init__(self, global_config_dict: DictConfig) -> None:
        super().__init__(global_config_dict)
        self.configs: list[DictConfig] = []
        self.metrics: list[tuple[dict[str, Any], Optional[int]]] = []
        self.rollouts: list[list[dict[str, Any]]] = []
        self.torn_down = False

    def setup(self) -> None:
        if self.fail_on_setup:
            raise RuntimeError("backend unreachable")

    def teardown(self) -> None:
        self.torn_down = True

    def _log_config(self, config_dict: DictConfig) -> None:
        self.configs.append(config_dict)

    def _log_metrics(self, metrics: dict[str, Any], step: Optional[int] = None) -> None:
        self.metrics.append((metrics, step))

    def _log_rollouts(self, rollouts: list[dict[str, Any]]) -> None:
        self.rollouts.append(rollouts)


@pytest.fixture(autouse=True)
def _clean_registry() -> Any:
    teardown_exporters()
    yield
    teardown_exporters()


@pytest.fixture
def wandb_config() -> DictConfig:
    return DictConfig(
        {
            "recording_enabled": True,
            "results_dir": "/tmp/results",
            "wandb_project": "proj",
            "wandb_name": "run",
            "wandb_api_key": "secret-key",  # pragma: allowlist secret
        }
    )


@pytest.fixture
def mlflow_config() -> DictConfig:
    return DictConfig(
        {
            "mlflow_tracking_uri": "https://tracking.example",
            "mlflow_tracking_token": "secret-token",  # pragma: allowlist secret
            "mlflow_experiment_name": "gym",
            "mlflow_run_name": "run",
        }
    )


def _register_recording(monkeypatch: MonkeyPatch) -> MagicMock:
    """Point the registry at RecordingExporter and hand back the (spied) lazy loader."""
    loader = MagicMock(return_value=RecordingExporter)
    monkeypatch.setattr(
        exporters_module, "EXPORTER_REGISTRY", {"recording": (RecordingConfig, "recording", "recording")}
    )
    monkeypatch.setattr(exporters_module, "_load_exporter_class", loader)
    return loader


def _open_mlflow_exporter(monkeypatch: MonkeyPatch, config: DictConfig) -> tuple[MLflowExporter, MagicMock]:
    client = MagicMock()
    client.get_experiment_by_name.return_value = MagicMock(experiment_id="exp-1")
    client.create_run.return_value = MagicMock(info=MagicMock(run_id="run-1"))
    client.get_run.return_value.info.lifecycle_stage = "active"
    monkeypatch.setattr(mlflow_module, "MlflowClient", MagicMock(return_value=client))
    exporter = MLflowExporter(config)
    exporter.setup()
    return exporter, client


class FakeMlflowClient:
    """An in-memory tracking server that, like MLflow's, refuses to change a logged param."""

    def __init__(self) -> None:
        self.params: dict[str, str] = {}
        self.tags: dict[str, str] = {}
        self.artifacts: dict[str, Any] = {}
        self.logged_param_batches: list[list[str]] = []

    def get_experiment_by_name(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(experiment_id="exp-1")

    def create_run(self, experiment_id: str, run_name: str, tags: Optional[dict[str, str]]) -> SimpleNamespace:
        return SimpleNamespace(info=SimpleNamespace(run_id="run-1"))

    def update_run(self, run_id: str, status: str) -> None:
        pass

    def set_terminated(self, run_id: str, status: str) -> None:
        pass

    def get_run(self, run_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            info=SimpleNamespace(lifecycle_stage="active", status="FINISHED"),
            data=SimpleNamespace(params=dict(self.params), tags=dict(self.tags)),
        )

    def set_tag(self, run_id: str, key: str, value: str) -> None:
        self.tags[key] = value

    def log_dict(self, run_id: str, dictionary: dict[str, Any], artifact_file: str) -> None:
        self.artifacts[artifact_file] = deepcopy(dictionary)

    def log_batch(self, run_id: str, params: tuple = (), synchronous: bool | None = None) -> None:
        for param in params:
            if self.params.get(param.key, param.value) != param.value:
                raise MlflowException(
                    f"Changing param values is not allowed. Param with key='{param.key}' was already logged",
                    error_code=INVALID_PARAMETER_VALUE,
                )
        self.params.update({param.key: param.value for param in params})
        self.logged_param_batches.append([param.key for param in params])


def _segment_config(mlflow_config: DictConfig, tmp_path: Path, *, host: str, port: int) -> DictConfig:
    config = deepcopy(mlflow_config)
    config["output_jsonl_fpath"] = str(tmp_path / "rollouts.jsonl")
    config["resume_from_cache"] = True
    config["policy_model"] = {"vllm_model": {"host": host, "port": port, "model": "qwen"}}
    config["seed"] = 7
    return config


def _run_segment(monkeypatch: MonkeyPatch, client: FakeMlflowClient, config: DictConfig) -> None:
    """One job of an eval: open the exporter, log the config through the guarded call sites use, close."""
    monkeypatch.setattr(mlflow_module, "MlflowClient", MagicMock(return_value=client))
    with MLflowExporter(config) as exporter:
        exporter.export_config()


class TestRegistry:
    def test_setup_skips_backends_that_are_not_configured(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        loader = _register_recording(monkeypatch)
        wandb_config["recording_enabled"] = False

        assert setup_exporters(wandb_config) == []
        assert get_exporters() == []
        # The point of keying availability off the config model: an unconfigured backend's module
        # (and its tracking SDK) is never imported.
        loader.assert_not_called()

    def test_setup_opens_configured_backend_and_logs_config(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        _register_recording(monkeypatch)

        opened = setup_exporters(wandb_config)

        assert len(opened) == 1
        assert get_exporters() == opened
        assert len(opened[0].configs) == 1

    def test_exported_config_masks_secrets_but_exporter_keeps_the_live_key(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        _register_recording(monkeypatch)

        exporter = setup_exporters(wandb_config)[0]

        assert exporter.configs[0]["wandb_api_key"] == "****"
        # The masking must not have mutated the config the exporter authenticates with.
        assert wandb_config["wandb_api_key"] == "secret-key"  # pragma: allowlist secret

    def test_exported_config_masks_every_value_of_a_secrets_mapping(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        """The Harbor server's `secrets` are keyed by environment variable name: one without a secret-shaped
        substring (`JUDGE_AUTH`) must still never reach a tracking backend."""
        _register_recording(monkeypatch)
        canary = "sk-FAKE-CANARY"  # pragma: allowlist secret
        wandb_config["harbor_environment_server"] = {
            "environment_servers": {"harbor": {"secrets": {"JUDGE_AUTH": canary, "JUDGE_API_KEY": canary}}}
        }

        exporter = setup_exporters(wandb_config)[0]

        logged = exporter.configs[0]["harbor_environment_server"]["environment_servers"]["harbor"]["secrets"]
        assert dict(logged) == {"JUDGE_AUTH": "****", "JUDGE_API_KEY": "****"}
        live = wandb_config["harbor_environment_server"]["environment_servers"]["harbor"]["secrets"]
        assert live["JUDGE_AUTH"] == canary

    def test_setup_failure_is_skipped_rather_than_raised(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        _register_recording(monkeypatch)
        monkeypatch.setattr(RecordingExporter, "fail_on_setup", True)

        assert setup_exporters(wandb_config) == []
        assert get_exporters() == []

    def test_missing_sdk_is_skipped_with_an_actionable_install_hint(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(
            exporters_module, "EXPORTER_REGISTRY", {"recording": (RecordingConfig, "recording", "recording")}
        )
        monkeypatch.setattr(
            exporters_module,
            "_load_exporter_class",
            MagicMock(side_effect=ImportError("No module named 'recording_sdk'")),
        )

        with caplog.at_level("WARNING"):
            assert setup_exporters(wandb_config) == []

        assert get_exporters() == []
        assert "pip install nemo-gym[recording]" in caplog.text

    def test_setup_replaces_previously_opened_exporters(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        _register_recording(monkeypatch)
        first = setup_exporters(wandb_config)[0]

        second = setup_exporters(wandb_config)[0]

        assert first is not second
        assert first.torn_down
        assert get_exporters() == [second]

    def test_module_level_helpers_fan_out_to_exporter(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        _register_recording(monkeypatch)
        exporter = setup_exporters(wandb_config)[0]

        export_metrics({"reward": 1.0}, step=7)
        export_rollouts([{"reward": 1.0}])

        assert exporter.metrics == [({"reward": 1.0}, 7)]
        assert exporter.rollouts == [[{"reward": 1.0}]]

    def test_helpers_are_noops_when_no_backend_is_configured(self) -> None:
        export_metrics({"reward": 1.0})
        export_rollouts([{"reward": 1.0}])

        assert get_exporters() == []

    def test_teardown_closes_exporters_and_empties_the_registry(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        _register_recording(monkeypatch)
        exporter = setup_exporters(wandb_config)[0]

        teardown_exporters()

        assert exporter.torn_down
        assert get_exporters() == []


class TestGuard:
    def test_backend_exception_does_not_propagate(self, monkeypatch: MonkeyPatch, wandb_config: DictConfig) -> None:
        _register_recording(monkeypatch)
        exporter = setup_exporters(wandb_config)[0]
        monkeypatch.setattr(
            exporter, "_log_metrics", MagicMock(side_effect=RuntimeError("tracking server is down")), raising=False
        )

        export_metrics({"reward": 1.0})

        assert exporter.metrics == []
        assert get_exporters() == [exporter]

    def test_a_failing_backend_does_not_block_the_others(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        _register_recording(monkeypatch)
        failing = RecordingExporter(wandb_config)
        monkeypatch.setattr(failing, "_log_metrics", MagicMock(side_effect=RuntimeError("down")), raising=False)
        healthy = RecordingExporter(wandb_config)
        monkeypatch.setattr(exporters_module, "_EXPORTERS", [failing, healthy])

        export_metrics({"reward": 1.0})

        assert healthy.metrics == [({"reward": 1.0}, None)]


class TestWandbConfigAvailability:
    def test_requires_project_name_and_key(self) -> None:
        assert not WANDBConfig(wandb_project="proj").is_available
        assert not WANDBConfig(wandb_project="proj", wandb_name="run").is_available
        assert WANDBConfig(
            wandb_project="proj",
            wandb_name="run",
            wandb_api_key="k",  # pragma: allowlist secret
        ).is_available

    def test_a_masked_key_does_not_count_as_configured(self) -> None:
        assert not WANDBConfig(wandb_project="proj", wandb_name="run", wandb_api_key="****").is_available

    def test_a_config_masked_for_display_is_not_available(self, wandb_config: DictConfig) -> None:
        # `gym env resolve` masks the live config before setting up exporters, so masking must switch the
        # exporter off through the key alone and leave the run's name readable.
        recursively_hide_secrets(wandb_config)
        masked = WANDBConfig.model_validate(wandb_config)

        assert (masked.wandb_project, masked.wandb_name) == ("proj", "run")
        assert not masked.is_available


class TestWandbExporter:
    def test_setup_initializes_a_run_under_the_results_dir(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        init = MagicMock(return_value=MagicMock())
        monkeypatch.setattr(wandb_module.wandb, "init", init)
        monkeypatch.delenv("WANDB_API_KEY", raising=False)

        exporter = WandbExporter(wandb_config)
        exporter.setup()

        init.assert_called_once_with(project="proj", name="run", dir=str(Path("/tmp/results") / "wandb"))
        assert wandb_module.environ["WANDB_API_KEY"] == "secret-key"  # pragma: allowlist secret

    @pytest.mark.parametrize(
        "resumes",
        [
            {"resume_from_cache": True},
            {"resubmit": True, "resume_from_cache": True},
            {"judge_failed_only": True, "append": True, "resume_from_cache": False},
        ],
        ids=["resume", "normalized resubmit", "append recovery"],
    )
    def test_a_resumed_run_resumes_the_wandb_run_recorded_next_to_its_output(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig, tmp_path, resumes: dict
    ) -> None:
        """A resubmit continues its output, so it continues the tracking run too."""
        wandb_config["output_jsonl_fpath"] = str(tmp_path / "rollouts.jsonl")
        for key, value in resumes.items():
            wandb_config[key] = value
        init = MagicMock(return_value=MagicMock(id="run-1"))
        monkeypatch.setattr(wandb_module.wandb, "init", init)
        monkeypatch.delenv("WANDB_API_KEY", raising=False)

        WandbExporter(wandb_config).setup()
        WandbExporter(wandb_config).setup()

        assert (tmp_path / "rollouts_wandb_run_id").read_text() == "run-1"
        first, second = init.call_args_list
        assert "id" not in first.kwargs
        assert (second.kwargs["id"], second.kwargs["resume"]) == ("run-1", "allow")

    @pytest.mark.parametrize("fresh", [{}, {"judge_failed_only": True}], ids=["fresh run", "fresh recovery"])
    def test_a_fresh_run_into_the_same_output_starts_a_new_wandb_run(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig, tmp_path, fresh: dict
    ) -> None:
        wandb_config["output_jsonl_fpath"] = str(tmp_path / "rollouts.jsonl")
        for key, value in fresh.items():
            wandb_config[key] = value
        (tmp_path / "rollouts_wandb_run_id").write_text("old-run")
        init = MagicMock(return_value=MagicMock(id="new-run"))
        monkeypatch.setattr(wandb_module.wandb, "init", init)
        monkeypatch.delenv("WANDB_API_KEY", raising=False)

        WandbExporter(wandb_config).setup()

        assert "id" not in init.call_args.kwargs
        assert (tmp_path / "rollouts_wandb_run_id").read_text() == "new-run"

    def test_a_resume_that_starts_over_tracks_a_new_wandb_run(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig, tmp_path
    ) -> None:
        wandb_config["output_jsonl_fpath"] = str(tmp_path / "rollouts.jsonl")
        wandb_config["resume_from_cache"] = True
        (tmp_path / "rollouts_wandb_run_id").write_text("old-run")
        old, new = MagicMock(id="old-run"), MagicMock(id="new-run")
        init = MagicMock(side_effect=[old, new])
        monkeypatch.setattr(wandb_module.wandb, "init", init)
        monkeypatch.delenv("WANDB_API_KEY", raising=False)

        exporter = WandbExporter(wandb_config)
        exporter.setup()
        exporter.start_over()

        reopen, fresh = init.call_args_list
        assert reopen.kwargs["id"] == "old-run" and "id" not in fresh.kwargs
        old.finish.assert_called_once_with()
        new.config.update.assert_called_once()
        assert (exporter.run, exporter.reopened) == (new, False)
        assert (tmp_path / "rollouts_wandb_run_id").read_text() == "new-run"

    def test_a_resume_that_starts_over_opens_a_new_wandb_run_when_finishing_the_old_one_fails(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig, tmp_path, caplog
    ) -> None:
        wandb_config["output_jsonl_fpath"] = str(tmp_path / "rollouts.jsonl")
        wandb_config["resume_from_cache"] = True
        (tmp_path / "rollouts_wandb_run_id").write_text("old-run")
        old, new = MagicMock(id="old-run"), MagicMock(id="new-run")
        old.finish.side_effect = RuntimeError("service unavailable")
        monkeypatch.setattr(wandb_module.wandb, "init", MagicMock(side_effect=[old, new]))
        monkeypatch.delenv("WANDB_API_KEY", raising=False)

        exporter = WandbExporter(wandb_config)
        exporter.setup()
        exporter.start_over()

        assert "could not restore the reopened run" in caplog.text
        assert (exporter.run, exporter.reopened) == (new, False)
        new.config.update.assert_called_once()
        assert (tmp_path / "rollouts_wandb_run_id").read_text() == "new-run"

    def test_logging_before_setup_raises(self, wandb_config: DictConfig) -> None:
        with pytest.raises(RuntimeError, match="not open"):
            WandbExporter(wandb_config)._log_metrics({"reward": 1.0})

    def test_rollouts_are_logged_as_one_json_blob_per_row(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        run = MagicMock()
        monkeypatch.setattr(wandb_module.wandb, "init", MagicMock(return_value=run))
        exporter = WandbExporter(wandb_config)
        exporter.setup()

        exporter._log_rollouts([{"reward": 1.0}, {"reward": 0.0}])

        (payload,) = run.log.call_args.args
        table = payload["Rollouts"]
        assert table.columns == ["Rollout"]
        assert [json_codec.loads(row) for (row,) in table.data] == [{"reward": 1.0}, {"reward": 0.0}]

    def test_metrics_pass_the_step_through(self, monkeypatch: MonkeyPatch, wandb_config: DictConfig) -> None:
        run = MagicMock()
        monkeypatch.setattr(wandb_module.wandb, "init", MagicMock(return_value=run))
        exporter = WandbExporter(wandb_config)
        exporter.setup()

        exporter._log_metrics({"reward": 1.0}, step=3)

        run.log.assert_called_once_with({"reward": 1.0}, step=3, commit=True)

    def test_teardown_finishes_the_run_and_is_idempotent(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        run = MagicMock()
        monkeypatch.setattr(wandb_module.wandb, "init", MagicMock(return_value=run))
        exporter = WandbExporter(wandb_config)
        exporter.setup()

        exporter.teardown()
        exporter.teardown()

        run.finish.assert_called_once_with()
        assert exporter.run is None

    def test_teardown_without_setup_is_a_noop(self, monkeypatch: MonkeyPatch, wandb_config: DictConfig) -> None:
        init = MagicMock()
        monkeypatch.setattr(wandb_module.wandb, "init", init)
        exporter = WandbExporter(wandb_config)

        exporter.teardown()

        init.assert_not_called()
        assert exporter.run is None


class TestFlattenConfig:
    def test_nested_dicts_become_dotted_keys(self) -> None:
        assert list(_flatten_config({"a": {"b": {"c": 1}}})) == [("a.b.c", 1)]

    def test_lists_are_indexed(self) -> None:
        assert list(_flatten_config({"a": [1, {"b": 2}]})) == [("a[0]", 1), ("a[1].b", 2)]

    def test_empty_containers_yield_nothing(self) -> None:
        assert list(_flatten_config({"a": {}, "b": []})) == []


class TestSanitizeKey:
    def test_health_preflight_uses_the_installed_sdk_key_limit(self) -> None:
        from nemo_gym.artifacts.exporters.metrics import _canonical_mlflow_key

        raw = "health/" + "x" * (MAX_ENTITY_KEY_LENGTH + 10) + "/passed"
        assert len(_canonical_mlflow_key(raw)) == MAX_ENTITY_KEY_LENGTH
        assert _canonical_mlflow_key(raw) == _sanitize_key(raw)

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("simple_agent/mean/reward", "simple_agent/mean/reward"),
            ("a b:c-d.e/f", "a b:c-d.e/f"),
            ("gpqa_simple_agent/pass@1/accuracy", "gpqa_simple_agent/pass_at_1/accuracy"),
            ("weird[0]", "weird_0_"),
            ("/leading", "leading"),
            ("trailing/", "trailing"),
            ("a//b", "a/b"),
            ("a/../b", "a/__/b"),
            ("...x", "___x"),
        ],
    )
    def test_rewrites_only_what_mlflow_rejects(self, raw: str, expected: str) -> None:
        assert _sanitize_key(raw) == expected

    @pytest.mark.parametrize("raw", ["", "/", "//"])
    def test_names_with_nothing_left_are_dropped(self, raw: str) -> None:
        assert _sanitize_key(raw) is None

    def test_over_long_names_keep_both_ends(self) -> None:
        raw = "gpqa/" + "z" * (MAX_ENTITY_KEY_LENGTH + 10) + "/mean/reward"

        sanitized = _sanitize_key(raw)

        assert len(sanitized) == MAX_ENTITY_KEY_LENGTH
        assert sanitized.startswith("gpqa/")
        assert sanitized.endswith("/mean/reward")

    def test_a_name_lengthened_past_the_limit_is_elided_not_dropped(self) -> None:
        # `@` becomes `_at_`, so a name at the limit overflows it.
        sanitized = _sanitize_key("a" * (MAX_ENTITY_KEY_LENGTH - 2) + "@1")

        assert len(sanitized) == MAX_ENTITY_KEY_LENGTH
        assert sanitized.endswith("_at_1")

    @pytest.mark.parametrize("raw", ["pass@1", "a//b", "/x/", "...", "a/../b", "x" * 400, "%^&*"])
    def test_every_sanitized_name_is_accepted_by_mlflow(self, raw: str) -> None:
        _validate_metric_name(_sanitize_key(raw))


class TestMLflowConfigAvailability:
    def test_requires_uri_experiment_and_run_name(self, mlflow_config: DictConfig) -> None:
        assert MLFlowConfig.model_validate(mlflow_config).is_available

    def test_the_token_is_optional(self, mlflow_config: DictConfig) -> None:
        without_token = MLFlowConfig.model_validate({**mlflow_config, "mlflow_tracking_token": None})

        assert without_token.is_available

    def test_registry_only_credentials_are_not_enough(self) -> None:
        # The GitLab model registry shares this model but needs only the URI and token, so those
        # two alone must not switch the exporter on.
        wandb_config = MLFlowConfig(
            mlflow_tracking_uri="https://gitlab",
            mlflow_tracking_token="t",  # pragma: allowlist secret
        )

        assert not wandb_config.is_available

    def test_a_masked_token_does_not_count_as_configured(self, mlflow_config: DictConfig) -> None:
        masked = MLFlowConfig.model_validate({**mlflow_config, "mlflow_tracking_token": "****"})

        assert not masked.is_available

    def test_a_config_masked_for_display_is_not_available(self, mlflow_config: DictConfig) -> None:
        recursively_hide_secrets(mlflow_config)
        masked = MLFlowConfig.model_validate(mlflow_config)

        assert masked.mlflow_tracking_uri == "https://tracking.example"
        assert (masked.mlflow_experiment_name, masked.mlflow_run_name) == ("gym", "run")
        assert not masked.is_available


class TestMLflowExporter:
    def test_setup_creates_a_run_in_the_named_experiment(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig
    ) -> None:
        monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)

        exporter, client = _open_mlflow_exporter(monkeypatch, mlflow_config)

        mlflow_module.MlflowClient.assert_called_once_with(tracking_uri="https://tracking.example")
        client.create_experiment.assert_not_called()
        client.create_run.assert_called_once_with("exp-1", run_name="run", tags=None)
        assert exporter.run_id == "run-1"
        assert mlflow_module.environ["MLFLOW_TRACKING_TOKEN"] == "secret-token"  # pragma: allowlist secret

    def test_a_resumed_run_reopens_the_mlflow_run_recorded_next_to_its_output(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig, tmp_path
    ) -> None:
        mlflow_config["output_jsonl_fpath"] = str(tmp_path / "rollouts.jsonl")
        mlflow_config["resume_from_cache"] = True

        first, _ = _open_mlflow_exporter(monkeypatch, mlflow_config)
        second, client = _open_mlflow_exporter(monkeypatch, mlflow_config)

        assert (tmp_path / "rollouts_mlflow_run_id").read_text() == "run-1"
        assert (first.run_id, second.run_id) == ("run-1", "run-1")
        client.create_run.assert_not_called()
        client.update_run.assert_called_once_with("run-1", status="RUNNING")

    def test_each_reopen_counts_one_more_resume(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig, tmp_path
    ) -> None:
        mlflow_config["output_jsonl_fpath"] = str(tmp_path / "rollouts.jsonl")
        mlflow_config["resume_from_cache"] = True
        first, created = _open_mlflow_exporter(monkeypatch, mlflow_config)
        created.set_tag.assert_not_called()

        client = MagicMock()
        client.get_run.return_value = MagicMock(info=MagicMock(lifecycle_stage="active"), data=MagicMock(tags={}))
        monkeypatch.setattr(mlflow_module, "MlflowClient", MagicMock(return_value=client))
        MLflowExporter(mlflow_config).setup()
        client.get_run.return_value = MagicMock(
            info=MagicMock(lifecycle_stage="active"), data=MagicMock(tags={"gym_resume_count": "1"})
        )
        MLflowExporter(mlflow_config).setup()

        assert client.set_tag.call_args_list == [
            call("run-1", "gym_resume_count", "1"),
            call("run-1", "gym_resume_count", "2"),
        ]

    def test_setup_without_a_token_leaves_the_env_var_unset(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig
    ) -> None:
        monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)
        mlflow_config["mlflow_tracking_token"] = None

        _open_mlflow_exporter(monkeypatch, mlflow_config)

        assert "MLFLOW_TRACKING_TOKEN" not in mlflow_module.environ

    def test_setup_creates_the_experiment_when_it_does_not_exist(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig
    ) -> None:
        client = MagicMock()
        client.get_experiment_by_name.return_value = None
        client.create_experiment.return_value = "exp-new"
        client.create_run.return_value = MagicMock(info=MagicMock(run_id="run-1"))
        monkeypatch.setattr(mlflow_module, "MlflowClient", MagicMock(return_value=client))

        MLflowExporter(mlflow_config).setup()

        client.create_experiment.assert_called_once_with("gym")
        client.create_run.assert_called_once_with("exp-new", run_name="run", tags=None)

    def test_setup_passes_run_tags_and_description_as_one_tag_dict(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig
    ) -> None:
        mlflow_config["mlflow_run_tags"] = {"model": "m", "benchmark": "b"}
        mlflow_config["mlflow_run_description"] = "m on b"

        _, client = _open_mlflow_exporter(monkeypatch, mlflow_config)

        # create_run only accepts a dict; the description is MLflow's mlflow.note.content tag.
        client.create_run.assert_called_once_with(
            "exp-1", run_name="run", tags={"model": "m", "benchmark": "b", "mlflow.note.content": "m on b"}
        )

    def test_logging_before_setup_raises(self, mlflow_config: DictConfig) -> None:
        with pytest.raises(RuntimeError, match="not open"):
            MLflowExporter(mlflow_config)._log_metrics({"reward": 1.0})

    def test_config_is_logged_as_an_artifact_and_flattened_params(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig
    ) -> None:
        exporter, client = _open_mlflow_exporter(monkeypatch, mlflow_config)

        exporter._log_config(DictConfig({"policy": {"model_name": "qwen"}, "seed": 7}))

        client.log_dict.assert_called_once_with(
            "run-1", {"policy": {"model_name": "qwen"}, "seed": 7}, "global_config.json"
        )
        params = client.log_batch.call_args.kwargs["params"]
        assert {(param.key, param.value) for param in params} == {("policy.model_name", "qwen"), ("seed", "7")}

    def test_over_long_param_values_are_truncated(self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig) -> None:
        exporter, client = _open_mlflow_exporter(monkeypatch, mlflow_config)

        exporter._log_config(DictConfig({"prompt": "x" * (MAX_PARAM_VAL_LENGTH + 100)}))

        (param,) = client.log_batch.call_args.kwargs["params"]
        assert param.value == "x" * MAX_PARAM_VAL_LENGTH

    def test_params_are_batched_within_the_mlflow_limit(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig
    ) -> None:
        exporter, client = _open_mlflow_exporter(monkeypatch, mlflow_config)
        wide = {f"k{index}": index for index in range(MAX_PARAMS_TAGS_PER_BATCH + 5)}

        exporter._log_config(DictConfig(wide))

        batch_sizes = [len(call.kwargs["params"]) for call in client.log_batch.call_args_list]
        assert batch_sizes == [MAX_PARAMS_TAGS_PER_BATCH, 5]

    def test_metrics_are_split_into_numeric_metrics_and_string_tags(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig
    ) -> None:
        exporter, client = _open_mlflow_exporter(monkeypatch, mlflow_config)

        exporter._log_metrics({"reward": 0.5, "passed": True, "agent": "openhands", "missing": None}, step=4)

        metrics = client.log_batch.call_args_list[0].kwargs["metrics"]
        assert {(metric.key, metric.value, metric.step) for metric in metrics} == {
            ("reward", 0.5, 4),
            ("passed", 1.0, 4),
        }
        tags = client.log_batch.call_args_list[1].kwargs["tags"]
        assert [(tag.key, tag.value) for tag in tags] == [("agent", "openhands")]
        assert "missing" not in {metric.key for metric in metrics} | {tag.key for tag in tags}

    def test_non_finite_metrics_are_logged(self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig) -> None:
        exporter, client = _open_mlflow_exporter(monkeypatch, mlflow_config)

        exporter._log_metrics({"reward": 1.0, "std": float("nan"), "drift": float("inf")})

        metrics = {metric.key: metric.value for metric in client.log_batch.call_args_list[0].kwargs["metrics"]}
        assert metrics["reward"] == 1.0
        assert math.isnan(metrics["std"])
        assert math.isinf(metrics["drift"])

    def test_step_defaults_to_zero(self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig) -> None:
        exporter, client = _open_mlflow_exporter(monkeypatch, mlflow_config)

        exporter._log_metrics({"reward": 1.0})

        (metric,) = client.log_batch.call_args.kwargs["metrics"]
        assert metric.step == 0

    def test_rollouts_are_logged_as_one_json_blob_per_row(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig
    ) -> None:
        exporter, client = _open_mlflow_exporter(monkeypatch, mlflow_config)

        exporter._log_rollouts([{"reward": 1.0}, {"reward": 0.0}])

        kwargs = client.log_table.call_args.kwargs
        assert [json_codec.loads(row) for row in kwargs["data"]["Rollout"]] == [{"reward": 1.0}, {"reward": 0.0}]
        # log_table rejects any other extension.
        assert kwargs["artifact_file"].endswith(".json")

    def test_teardown_terminates_the_run_and_is_idempotent(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig
    ) -> None:
        exporter, client = _open_mlflow_exporter(monkeypatch, mlflow_config)

        exporter.teardown()
        exporter.teardown()

        client.set_terminated.assert_called_once_with("run-1", status="FINISHED")
        assert exporter.run_id is None

    def test_teardown_closes_a_run_whose_evaluation_failed_as_failed(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig
    ) -> None:
        exporter, client = _open_mlflow_exporter(monkeypatch, mlflow_config)

        exporters_module.mark_run_failed()
        exporter.teardown()

        client.set_terminated.assert_called_once_with("run-1", status="FAILED")

    def _open_wandb_exporter(self, monkeypatch: MonkeyPatch, wandb_config: DictConfig) -> tuple:
        run = MagicMock()
        monkeypatch.setattr(wandb_module.wandb, "init", MagicMock(return_value=run))
        monkeypatch.delenv("WANDB_API_KEY", raising=False)
        exporter = WandbExporter(wandb_config)
        exporter.setup()
        return exporter, run

    def test_wandb_teardown_finishes_a_run_that_went_well_as_it_always_did(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        exporter, run = self._open_wandb_exporter(monkeypatch, wandb_config)

        exporter.teardown()

        run.finish.assert_called_once_with()

    def test_wandb_teardown_closes_a_run_whose_evaluation_failed_as_failed(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        exporter, run = self._open_wandb_exporter(monkeypatch, wandb_config)

        exporters_module.mark_run_failed()
        exporter.teardown()

        run.finish.assert_called_once_with(exit_code=1)

    def test_wandb_teardown_closes_a_run_whose_delivery_failed_as_failed(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        exporter, run = self._open_wandb_exporter(monkeypatch, wandb_config)

        exporter._delivery_failed = True  # `_guard` sets this when a log call fails; TestGuard covers that
        exporter.teardown()

        run.finish.assert_called_once_with(exit_code=1)

    def test_opening_exporters_clears_an_earlier_failure(
        self, monkeypatch: MonkeyPatch, wandb_config: DictConfig
    ) -> None:
        _register_recording(monkeypatch)
        wandb_config["recording_enabled"] = False
        exporters_module.mark_run_failed()

        setup_exporters(wandb_config)

        assert not exporters_module.run_failed()

    def test_teardown_without_setup_is_a_noop(self, mlflow_config: DictConfig) -> None:
        MLflowExporter(mlflow_config).teardown()


class TestMLflowResumedRunConfig:
    FIRST_PARAMS: ClassVar[dict[str, str]] = {
        "policy_model.vllm_model.host": "node-a",
        "policy_model.vllm_model.port": "8000",
        "policy_model.vllm_model.model": "qwen",
        "seed": "7",
    }

    def test_a_first_segment_logs_its_config_and_every_param(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig, tmp_path: Path
    ) -> None:
        client = FakeMlflowClient()
        first = _segment_config(mlflow_config, tmp_path, host="node-a", port=8000)

        _run_segment(monkeypatch, client, first)

        assert list(client.artifacts) == ["global_config.json"]
        assert client.artifacts["global_config.json"]["policy_model"]["vllm_model"]["host"] == "node-a"
        assert self.FIRST_PARAMS.items() <= client.params.items()

    def test_a_resumed_segment_with_a_moved_server_logs_no_error_or_warning(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = FakeMlflowClient()
        _run_segment(monkeypatch, client, _segment_config(mlflow_config, tmp_path, host="node-a", port=8000))

        with caplog.at_level("WARNING"):
            _run_segment(monkeypatch, client, _segment_config(mlflow_config, tmp_path, host="node-b", port=9000))

        assert [record for record in caplog.records if record.levelname in ("WARNING", "ERROR")] == []

    def test_a_resumed_segment_records_its_changed_config_in_an_artifact_of_its_own(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig, tmp_path: Path
    ) -> None:
        client = FakeMlflowClient()
        _run_segment(monkeypatch, client, _segment_config(mlflow_config, tmp_path, host="node-a", port=8000))

        _run_segment(monkeypatch, client, _segment_config(mlflow_config, tmp_path, host="node-b", port=9000))

        (segment_file,) = [path for path in client.artifacts if path.startswith("config/segment_")]
        assert segment_file.endswith(".json")
        assert client.artifacts[segment_file]["policy_model"]["vllm_model"] == {
            "host": "node-b",
            "port": 9000,
            "model": "qwen",
        }
        # The first segment's record is kept, not overwritten.
        assert client.artifacts["global_config.json"]["policy_model"]["vllm_model"]["host"] == "node-a"
        assert self.FIRST_PARAMS.items() <= client.params.items()

    def test_each_resumed_segment_gets_its_own_config_artifact(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig, tmp_path: Path
    ) -> None:
        client = FakeMlflowClient()
        _run_segment(monkeypatch, client, _segment_config(mlflow_config, tmp_path, host="node-a", port=8000))

        _run_segment(monkeypatch, client, _segment_config(mlflow_config, tmp_path, host="node-b", port=9000))
        _run_segment(monkeypatch, client, _segment_config(mlflow_config, tmp_path, host="node-c", port=9100))

        hosts = sorted(
            config["policy_model"]["vllm_model"]["host"]
            for path, config in client.artifacts.items()
            if path.startswith("config/segment_")
        )
        assert hosts == ["node-b", "node-c"]

    def test_a_resumed_segment_logs_only_params_that_are_not_logged_yet(
        self, monkeypatch: MonkeyPatch, mlflow_config: DictConfig, tmp_path: Path
    ) -> None:
        client = FakeMlflowClient()
        _run_segment(monkeypatch, client, _segment_config(mlflow_config, tmp_path, host="node-a", port=8000))
        first_segment_batches = len(client.logged_param_batches)
        second = _segment_config(mlflow_config, tmp_path, host="node-b", port=9000)
        second["num_repeats"] = 4

        _run_segment(monkeypatch, client, second)

        resumed_keys = [key for batch in client.logged_param_batches[first_segment_batches:] for key in batch]
        assert resumed_keys == ["num_repeats"]
        assert client.params["num_repeats"] == "4"


@pytest.fixture
def mlflow_store(tmp_path: Path, monkeypatch: MonkeyPatch, mlflow_config: DictConfig) -> DictConfig:
    """A run writing `tmp_path / "rollouts.jsonl"` that resumes its output, tracked in a real local MLflow store."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    config = deepcopy(mlflow_config)
    config["mlflow_tracking_uri"] = f"file://{tmp_path / 'mlruns'}"
    config["mlflow_tracking_token"] = None
    config["output_jsonl_fpath"] = str(tmp_path / "rollouts.jsonl")
    config["resume_from_cache"] = True
    return config


def _rollout(task: int) -> dict[str, Any]:
    return {"_ng_task_index": task, "_ng_rollout_index": 0, "reward": 1.0}


def _failed_attempt(task: int) -> dict[str, Any]:
    return {"_ng_task_index": task, "_ng_rollout_index": 0, NG_FAILURE_CLASS_KEY: "agent_run_error"}


def _table(client: Any, run_id: str) -> list[dict[str, Any]]:
    table = json_codec.loads(Path(client.download_artifacts(run_id, "rollouts.json")).read_bytes())
    return [json_codec.loads(row[table["columns"].index("Rollout")]) for row in table["data"]]


class TestMLflowReopenAgainstARealStore:
    """The real MLflow client: `log_table` appends to an existing table, and a deleted run cannot be reopened."""

    @pytest.mark.parametrize(
        "resumes",
        [
            {"resume_from_cache": True},
            {"resubmit": True, "resume_from_cache": True},
            {"judge_failed_only": True, "append": True, "resume_from_cache": False},
        ],
        ids=["resume", "normalized resubmit", "append recovery"],
    )
    def test_a_resumed_run_logs_each_landed_rollout_once(self, mlflow_store: DictConfig, resumes: dict) -> None:
        first = MLflowExporter(mlflow_store)
        first.setup()
        first_run = first.run_id
        first.export_rollouts([_rollout(0), _rollout(1), _failed_attempt(2)])
        first.teardown()
        for key, value in resumes.items():
            mlflow_store[key] = value

        # A resumed job is handed every rollout that landed in its output, the earlier ones too, and its own
        # attempts: task 2 lands after its failed attempt, and task 3 fails.
        second = MLflowExporter(mlflow_store)
        second.setup()
        second.export_rollouts([_rollout(0), _rollout(1), _rollout(2), _failed_attempt(3)])
        table = json_codec.loads(Path(second.client.download_artifacts(second.run_id, "rollouts.json")).read_bytes())
        second_run = second.run_id
        second.teardown()

        assert second_run == first_run

        rows = [json_codec.loads(row[table["columns"].index("Rollout")]) for row in table["data"]]
        assert [(row["_ng_task_index"], NG_FAILURE_CLASS_KEY in row) for row in rows] == [
            (0, False),
            (1, False),
            (2, True),
            (2, False),
            (3, True),
        ]

    @pytest.mark.parametrize("fresh", [{}, {"judge_failed_only": True}], ids=["fresh run", "fresh recovery"])
    def test_a_fresh_run_into_the_same_output_starts_a_new_run(self, mlflow_store: DictConfig, fresh: dict) -> None:
        first = MLflowExporter(mlflow_store)
        first.setup()
        first_run = first.run_id
        first.teardown()

        mlflow_store["resume_from_cache"] = False
        for key, value in fresh.items():
            mlflow_store[key] = value
        fresh = MLflowExporter(mlflow_store)
        fresh.setup()
        fresh_run = fresh.run_id
        fresh.teardown()

        assert fresh_run != first_run
        assert Path(mlflow_store["output_jsonl_fpath"]).with_name("rollouts_mlflow_run_id").read_text() == fresh_run

    @pytest.mark.parametrize("failure_class", ["absent", None], ids=["no failure class", "null failure class"])
    def test_a_no_persist_attempt_does_not_hide_the_rollout_that_lands(
        self, mlflow_store: DictConfig, failure_class: Optional[str]
    ) -> None:
        """Collection writes a no-persist attempt nowhere but still uploads it, so it is no landed rollout."""
        attempt = {"_ng_task_index": 2, "_ng_rollout_index": 0, NG_NO_PERSIST_KEY: True, "reward": 0.0}
        if failure_class is None:
            attempt[NG_FAILURE_CLASS_KEY] = None
        first = MLflowExporter(mlflow_store)
        first.setup()
        first.export_rollouts([_rollout(0), attempt])
        first.teardown()

        second = MLflowExporter(mlflow_store)
        second.setup()
        second.export_rollouts([_rollout(0), _rollout(2)])
        rows = _table(second.client, second.run_id)
        second.teardown()

        assert [(row["_ng_task_index"], NG_NO_PERSIST_KEY in row) for row in rows] == [
            (0, False),
            (2, True),
            (2, False),
        ]

    def test_a_resume_that_starts_over_tracks_a_new_run_and_leaves_the_old_one(self, mlflow_store: DictConfig) -> None:
        first = MLflowExporter(mlflow_store)
        first.setup()
        old_run = first.run_id
        first.export_rollouts([_rollout(0)])
        first.teardown()

        # Collection finds nothing to resume and starts the output anew, where task 0 now scores 0.
        second = MLflowExporter(mlflow_store)
        second.setup()
        assert second.run_id == old_run
        second.start_over()
        second.export_rollouts([{**_rollout(0), "reward": 0.0}])
        client, new_run = second.client, second.run_id
        second.teardown()

        assert new_run != old_run
        assert Path(mlflow_store["output_jsonl_fpath"]).with_name("rollouts_mlflow_run_id").read_text() == new_run
        assert [row["reward"] for row in _table(client, new_run)] == [0.0]
        assert [row["reward"] for row in _table(client, old_run)] == [1.0]
        old = client.get_run(old_run)
        assert (old.info.status, old.data.tags.get("gym_resume_count")) == ("FINISHED", None)
        assert client.get_run(new_run).data.params["output_jsonl_fpath"] == mlflow_store["output_jsonl_fpath"]

    @pytest.mark.parametrize("failing", ["delete_tag", "set_tag"])
    def test_a_resume_that_starts_over_leaves_the_old_run_when_restoring_it_fails(
        self, mlflow_store: DictConfig, monkeypatch: MonkeyPatch, caplog, failing: str
    ) -> None:
        """Restoring the old run is best effort: the fresh rollouts and metrics reach only the new run."""
        first = MLflowExporter(mlflow_store)
        first.setup()
        old_run = first.run_id
        first.export_rollouts([_rollout(0)])
        first.teardown()
        if failing == "set_tag":
            # A run reopened before has a resume count, which starting over sets back with `set_tag`.
            reopened = MLflowExporter(mlflow_store)
            reopened.setup()
            reopened.teardown()

        second = MLflowExporter(mlflow_store)
        second.setup()
        monkeypatch.setattr(second.client, failing, MagicMock(side_effect=MlflowException("tracking server refused")))
        second.start_over()
        second.export_rollouts([{**_rollout(0), "reward": 0.0}])
        second.export_metrics({"reward": 0.0})
        client, new_run = second.client, second.run_id
        second.teardown()

        assert new_run != old_run
        assert "could not restore the reopened run" in caplog.text
        assert Path(mlflow_store["output_jsonl_fpath"]).with_name("rollouts_mlflow_run_id").read_text() == new_run
        assert [row["reward"] for row in _table(client, new_run)] == [0.0]
        assert [row["reward"] for row in _table(client, old_run)] == [1.0]
        assert (
            "reward" in client.get_run(new_run).data.metrics,
            "reward" in client.get_run(old_run).data.metrics,
        ) == (
            True,
            False,
        )

    def test_a_deleted_run_is_replaced_by_a_new_one(self, mlflow_store: DictConfig) -> None:
        first = MLflowExporter(mlflow_store)
        first.setup()
        deleted = first.run_id
        first.teardown()
        mlflow_module.MlflowClient(tracking_uri=mlflow_store["mlflow_tracking_uri"]).delete_run(deleted)

        resumed = MLflowExporter(mlflow_store)
        resumed.setup()
        resumed.export_rollouts([_rollout(0)])
        replacement = resumed.run_id
        resumed.teardown()

        assert replacement != deleted
        assert Path(mlflow_store["output_jsonl_fpath"]).with_name("rollouts_mlflow_run_id").read_text() == replacement

    def test_a_failed_session_closes_failed_before_its_resume_reopens_and_finishes(
        self, monkeypatch: MonkeyPatch, mlflow_store: DictConfig
    ) -> None:
        store = mlflow_module.MlflowClient(tracking_uri=mlflow_store["mlflow_tracking_uri"])
        closed: list[str] = []
        close = MLflowExporter.teardown

        def recording_teardown(exporter: MLflowExporter) -> None:
            run_id = exporter.run_id
            close(exporter)
            if run_id is not None:
                closed.append(store.get_run(run_id).info.status)

        monkeypatch.setattr(MLflowExporter, "teardown", recording_teardown)
        (failed,) = setup_exporters(mlflow_store)
        run_id = failed.run_id
        exporters_module.mark_run_failed()

        # Opening the exporters again, as a resume does, first closes the failed session, then clears the flag.
        (resumed,) = setup_exporters(mlflow_store)
        assert closed == ["FAILED"]
        assert (resumed.run_id, resumed.reopened) == (run_id, True)
        assert store.get_run(run_id).info.status == "RUNNING"

        teardown_exporters()
        assert closed == ["FAILED", "FINISHED"]


_CLI_OUTCOMES = [
    ("success", True),
    ("success", False),
    ("failure", True),
    ("failure", False),
    ("partial_retryable", True),
    ("partial_retryable", False),
    ("partial_exhausted", True),
    ("partial_exhausted", False),
    ("interrupt", True),
    ("sigterm", True),
    ("sigterm", False),
]


@pytest.mark.parametrize("serve", [True, False], ids=["serve", "no-serve"])
@pytest.mark.parametrize(
    ("outcome", "require_complete"), _CLI_OUTCOMES, ids=[f"{o}-require_complete={r}" for o, r in _CLI_OUTCOMES]
)
def test_cli_collection_failure_status(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    mlflow_store: DictConfig,
    serve: bool,
    outcome: str,
    require_complete: bool,
) -> None:
    import asyncio
    import json
    import os
    import signal

    import nemo_gym.artifacts.resolved_config as resolved_config
    import nemo_gym.cli.eval as cli
    import nemo_gym.telemetry.setup as telemetry
    from nemo_gym.rollouts.rollout_collection import RolloutCollectionHelper
    from nemo_gym.rollouts.rollout_records import coverage_path_for

    output = tmp_path / "output.jsonl"
    prepared = tmp_path / "output" / "preprocessed_datasets" / "train.jsonl"
    prepared.parent.mkdir(parents=True)
    prepared.write_text("{}\n")
    input_path = tmp_path / "input.jsonl"
    input_path.write_text("{}\n")
    config = OmegaConf.create(
        {
            "output_jsonl_fpath": str(output),
            "split": "train",
            "reuse_existing_data_preparation": True,
            "require_complete": require_complete,
            "disable_aggregation": True,
            "disable_health_check": True,
        }
    )
    if not serve:
        config["input_jsonl_fpath"] = str(input_path)

    # Exercise the CLI failure-to-exporter wiring without starting servers or telemetry; the run is tracked in a
    # real local MLflow store, opened as config resolution opens it.
    monkeypatch.setattr(cli, "get_global_config_dict", lambda: config)
    monkeypatch.setattr(cli, "ServerSupervisor", MagicMock())
    monkeypatch.setattr(cli.GlobalConfigDictParser, "filter_for_server_instance_configs", lambda *args, **kwargs: {})
    monkeypatch.setattr(cli, "_validate_split_datasets_declared", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "_terminated", False)
    monkeypatch.setattr(resolved_config, "write_resolved_config", lambda *args, **kwargs: None)
    for name in ("configure_telemetry_env", "init_telemetry", "shutdown_telemetry"):
        monkeypatch.setattr(telemetry, name, lambda *args, **kwargs: None)
    (exporter,) = setup_exporters(mlflow_store)
    run_id = exporter.run_id

    async def collect(_self, _config):
        if outcome.startswith("partial_"):
            # The collector returns, but its saved coverage still makes the CLI reject an incomplete run.
            coverage_path_for(output).write_text(
                json.dumps(
                    {
                        "complete": False,
                        "expected": 2,
                        "successful": 1,
                        "retryable": int(outcome == "partial_retryable"),
                        "progress_outcomes_recorded": 1,
                    }
                )
            )
        if outcome == "failure":
            raise RuntimeError("EVAL FAILED: 0/1 rollouts completed")
        if outcome == "interrupt":
            raise KeyboardInterrupt
        if outcome == "sigterm":
            # A real SIGTERM, as Slurm sends at scancel or the time limit; the CLI's handler interrupts this wait.
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.sleep(30)

    monkeypatch.setattr(RolloutCollectionHelper, "run_from_config", collect)
    command = cli.e2e_rollout_collection if serve else cli.collect_rollouts
    previous_handler = signal.getsignal(signal.SIGTERM)
    try:
        if outcome == "success" or (outcome.startswith("partial_") and not require_complete):
            command()
        elif outcome == "sigterm":
            with pytest.raises(SystemExit) as stopped:
                command()
            assert stopped.value.code == 143
        elif outcome.startswith("partial_"):
            with pytest.raises(SystemExit) as incomplete:
                command()
            assert incomplete.value.code == (75 if outcome == "partial_retryable" else 76)
        elif outcome == "failure" or (serve and require_complete):
            with pytest.raises(RuntimeError):
                command()
        else:
            with pytest.raises(KeyboardInterrupt):
                command()
    finally:
        signal.signal(signal.SIGTERM, previous_handler)

    teardown_exporters()  # what the atexit hook does when the process exits
    status = mlflow_module.MlflowClient(tracking_uri=mlflow_store["mlflow_tracking_uri"]).get_run(run_id).info.status
    tolerated_partial = outcome.startswith("partial_") and not require_complete
    assert status == ("FINISHED" if outcome == "success" or tolerated_partial else "FAILED")


@pytest.mark.parametrize("missing", [True, False])
def test_saved_mlflow_run_lookup_only_treats_missing_resource_as_inactive(monkeypatch, mlflow_config, missing):
    from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, RESOURCE_DOES_NOT_EXIST

    exporter, client = _open_mlflow_exporter(monkeypatch, mlflow_config)
    client.reset_mock()
    error = MlflowException("lookup failed", error_code=RESOURCE_DOES_NOT_EXIST if missing else INTERNAL_ERROR)
    client.get_run.side_effect = error
    if missing:
        assert exporter._is_active("saved") is False
    else:
        with pytest.raises(MlflowException) as raised:
            exporter._is_active("saved")
        assert raised.value is error
    client.get_run.assert_called_once_with("saved")
    client.create_run.assert_not_called()
    client.update_run.assert_not_called()


def test_mlflow_experiment_creation_race_uses_the_winning_experiment(monkeypatch, mlflow_config):
    exporter, client = _open_mlflow_exporter(monkeypatch, mlflow_config)
    client.reset_mock()
    client.get_experiment_by_name.side_effect = [None, SimpleNamespace(experiment_id="winner")]
    client.create_experiment.side_effect = MlflowException("already exists")
    assert exporter._experiment_id("shared") == "winner"
    assert client.get_experiment_by_name.call_args_list == [call("shared"), call("shared")]
    client.create_experiment.assert_called_once_with("shared")
    client.create_run.assert_not_called()
