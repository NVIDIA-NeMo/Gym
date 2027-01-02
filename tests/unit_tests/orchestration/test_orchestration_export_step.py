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
import sys
from pathlib import Path
from typing import Any

import pytest
from omegaconf import DictConfig, OmegaConf
from pytest import MonkeyPatch

import nemo_gym.orchestration.export_step as runner
from nemo_gym.artifacts.exporters.base import ExportResult, ExportState
from nemo_gym.artifacts.exporters.mlflow_config import MLflowExportConfig
from nemo_gym.artifacts.exporters.wandb_config import WandbExportConfig
from nemo_gym.artifacts.run_artifacts import RunArtifacts
from nemo_gym.config.config_types import ConfigError, RunExportConfig
from tests.unit_tests.artifacts.test_export_receipt import ReceiptBackend, _run


class FakeExporter:
    publishes_aggregate = True
    instances: list["FakeExporter"] = []
    outcome: Any = ExportResult.succeeded(run_id="r-1")
    seen_during_export: Any = None
    # The mean reward in the run's aggregate metrics at each export: what the destination was sent.
    sent: list[float] = []

    def __init__(self, global_config_dict: DictConfig) -> None:
        self.result_fpath = (
            Path(global_config_dict["result_json_fpath"]) if "result_json_fpath" in global_config_dict else None
        )
        FakeExporter.instances.append(self)

    @classmethod
    def from_global_config(cls, global_config_dict: DictConfig) -> "FakeExporter":
        return cls(global_config_dict)

    def export(self, artifacts: RunArtifacts) -> ExportResult:
        if self.result_fpath is not None:
            FakeExporter.seen_during_export = json.loads(self.result_fpath.read_text())
        if artifacts.aggregate_metrics_json_fpath.is_file():
            [entry] = json.loads(artifacts.aggregate_metrics_json_fpath.read_text())
            FakeExporter.sent.append(entry["agent_metrics"]["mean/reward"])
        if isinstance(FakeExporter.outcome, Exception):
            raise FakeExporter.outcome
        return FakeExporter.outcome


@pytest.fixture(autouse=True)
def fake_exporter(monkeypatch: MonkeyPatch) -> None:
    FakeExporter.instances = []
    FakeExporter.outcome = ExportResult.succeeded(run_id="r-1")
    FakeExporter.seen_during_export = None
    FakeExporter.sent = []
    monkeypatch.setattr(runner, "load_run_exporter_class", lambda name: FakeExporter)


def _config(tmp_path: Path, *, with_result_file: bool = True) -> DictConfig:
    settings: dict[str, Any] = {"rollouts_jsonl_fpath": str(tmp_path / "rollouts.jsonl")}
    if with_result_file:
        settings["result_json_fpath"] = str(tmp_path / "exports" / "fake.result.json")
    return OmegaConf.create(settings)


def _result(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "exports" / "fake.result.json").read_text())


def _save_metrics(tmp_path: Path, reward: float) -> None:
    """Write the aggregate metrics beside the rollouts, as collection, a repair or `gym eval aggregate` does."""
    entry = {"agent_ref": {"name": "agent"}, "agent_metrics": {"mean/reward": reward}}
    (tmp_path / "rollouts_aggregate_metrics.json").write_text(json.dumps([entry]))


def test_the_result_reads_running_during_the_export_and_the_outcome_afterwards(tmp_path: Path) -> None:
    result = runner.run_export("fake", _config(tmp_path))

    assert result.state is ExportState.SUCCEEDED
    assert FakeExporter.seen_during_export == {"state": "running"}
    assert _result(tmp_path) == {
        "state": "succeeded",
        "exit_code": 0,
        "error": None,
        "detail": {"run_id": "r-1"},
        "aggregate_metrics_digest": None,
    }


def test_a_failed_export_is_recorded_with_its_exit_code_and_error(tmp_path: Path) -> None:
    FakeExporter.outcome = ExportResult.failed("quota exceeded", exit_code=4, stage="decode")

    result = runner.run_export("fake", _config(tmp_path))

    assert result.state is ExportState.FAILED
    assert _result(tmp_path) == {
        "state": "failed",
        "exit_code": 4,
        "error": "quota exceeded",
        "detail": {"stage": "decode"},
        "aggregate_metrics_digest": None,
    }


def _incomplete_strict_run(tmp_path: Path, monkeypatch: MonkeyPatch, saved: str = "true") -> None:
    coverage = {"settled": 2, "expected": 3, "intentionally_omitted": 0}
    store = type("Store", (), {"coverage": lambda self: coverage})()
    monkeypatch.setattr("nemo_gym.rollouts.rollout_store.RolloutStore.read", lambda output, import_legacy=True: store)
    (tmp_path / "rollouts_resolved_config.yaml").write_text(f"require_complete: {saved}\n")


@pytest.mark.parametrize("saved", ["true", '"true"'], ids=["bool", "quoted"])
def test_an_incomplete_strict_run_is_refused_and_recorded_as_failed(
    tmp_path: Path, monkeypatch: MonkeyPatch, saved: str
) -> None:
    """Collection reads a quoted "true" as strict, so the export step does too."""
    _incomplete_strict_run(tmp_path, monkeypatch, saved)

    result = runner.run_export("fake", _config(tmp_path))

    assert result.state is ExportState.FAILED and "2/3 rollouts settled" in result.error
    assert _result(tmp_path)["state"] == "failed"
    assert FakeExporter.seen_during_export is None  # the exporter never ran


def test_an_exporter_that_does_not_publish_the_aggregate_exports_an_incomplete_strict_run(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Trajectory exports such as ATIF carry no score, and failed runs are the ones worth inspecting."""
    _incomplete_strict_run(tmp_path, monkeypatch)
    monkeypatch.setattr(FakeExporter, "publishes_aggregate", False)

    assert runner.run_export("fake", _config(tmp_path)).state is ExportState.SUCCEEDED


@pytest.mark.parametrize("previous", ["succeeded", "skipped"])
def test_an_export_that_already_succeeded_is_not_repeated_and_its_result_is_kept(
    tmp_path: Path, previous: str
) -> None:
    """A result an older Gym wrote does not say which metrics it exported, so it stays finished."""
    _save_metrics(tmp_path, 0.5)
    result_fpath = tmp_path / "exports" / "fake.result.json"
    result_fpath.parent.mkdir()
    result_fpath.write_text(json.dumps({"state": previous, "detail": {"run_id": "earlier"}}))

    result = runner.run_export("fake", _config(tmp_path))

    assert result.state is ExportState.SKIPPED
    assert result.detail == {"reason": "a previous attempt already finished this export", "previous_state": previous}
    assert FakeExporter.instances == []
    assert json.loads(result_fpath.read_text())["detail"] == {"run_id": "earlier"}


@pytest.mark.parametrize(
    "outcome", [ExportResult.succeeded(), ExportResult.skipped(reason="duplicate")], ids=["succeeded", "skipped"]
)
def test_a_finished_export_is_repeated_only_when_the_metrics_changed(tmp_path: Path, outcome: ExportResult) -> None:
    FakeExporter.outcome = outcome
    _save_metrics(tmp_path, 0.5)
    first, unchanged = (runner.run_export("fake", _config(tmp_path)) for _ in range(2))
    assert (first, unchanged.detail["previous_state"]) == (outcome, outcome.state.value)
    assert FakeExporter.sent == [0.5]

    _save_metrics(tmp_path, 0.75)  # The run was repaired.
    repaired, unchanged = (runner.run_export("fake", _config(tmp_path)) for _ in range(2))
    assert (repaired, unchanged.detail["previous_state"]) == (outcome, outcome.state.value)
    assert FakeExporter.sent == [0.5, 0.75]


def test_a_rewritten_metrics_file_with_the_same_metrics_does_not_repeat_the_export(tmp_path: Path) -> None:
    """An MLflow export adds a health snapshot and formats the file anew; an aggregation can order the keys anew."""
    _save_metrics(tmp_path, 0.5)
    runner.run_export("fake", _config(tmp_path))

    metrics_fpath = tmp_path / "rollouts_aggregate_metrics.json"
    [entry] = json.loads(metrics_fpath.read_text())
    rewritten = {"_ng_run_health_metrics": {"metrics": {"health/trial/known": 1}}, **dict(reversed(entry.items()))}
    metrics_fpath.write_text(json.dumps([rewritten], indent=2))

    assert runner.run_export("fake", _config(tmp_path)).state is ExportState.SKIPPED
    assert FakeExporter.sent == [0.5]


@pytest.mark.parametrize(
    "content",
    [
        None,
        "[{",
        "[" * 100_000,
        '[{"agent_metrics": {"mean/reward": 0.75}, "_ng_run_health_metrics": {"metrics": {"health/x": NaN}}}]',
        "{}",
        '["mean/reward"]',
    ],
    ids=["missing", "cut-off", "nested-too-deeply", "not-a-number", "not-a-list", "not-a-list-of-objects"],
)
def test_a_finished_export_stays_finished_while_the_metrics_cannot_be_read(
    tmp_path: Path, content: str | None
) -> None:
    """There is nothing to export then, and the earlier result still says what the destination holds."""
    _save_metrics(tmp_path, 0.5)
    runner.run_export("fake", _config(tmp_path))
    exported = _result(tmp_path)
    metrics_fpath = tmp_path / "rollouts_aggregate_metrics.json"
    metrics_fpath.unlink() if content is None else metrics_fpath.write_text(content)

    assert runner.run_export("fake", _config(tmp_path)).state is ExportState.SKIPPED

    assert _result(tmp_path) == exported
    assert FakeExporter.sent == [0.5]


def test_an_export_whose_metrics_could_not_be_read_beforehand_is_not_repeated(tmp_path: Path) -> None:
    """The result then says nothing about the exported metrics, which must not cost a second, identical export."""
    assert runner.run_export("fake", _config(tmp_path)).state is ExportState.SUCCEEDED

    _save_metrics(tmp_path, 0.5)  # The file system shows the file again.

    assert runner.run_export("fake", _config(tmp_path)).state is ExportState.SKIPPED
    assert len(FakeExporter.instances) == 1


def test_an_exporter_that_does_not_publish_the_metrics_is_not_repeated_for_them(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setattr(FakeExporter, "publishes_aggregate", False)
    _save_metrics(tmp_path, 0.5)
    runner.run_export("fake", _config(tmp_path))

    _save_metrics(tmp_path, 0.75)

    assert runner.run_export("fake", _config(tmp_path)).state is ExportState.SKIPPED
    assert len(FakeExporter.instances) == 1


def test_metrics_that_change_during_an_export_are_exported_by_the_next_attempt(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    export = FakeExporter.export

    def export_while_the_run_is_repaired(self: FakeExporter, artifacts: RunArtifacts) -> ExportResult:
        result = export(self, artifacts)
        _save_metrics(tmp_path, 0.75)
        return result

    monkeypatch.setattr(FakeExporter, "export", export_while_the_run_is_repaired)
    _save_metrics(tmp_path, 0.5)

    states = [runner.run_export("fake", _config(tmp_path)).state for _ in range(3)]

    assert states == [ExportState.SUCCEEDED, ExportState.SUCCEEDED, ExportState.SKIPPED]
    assert FakeExporter.sent == [0.5, 0.75]


def test_a_tracking_backend_refuses_a_repaired_run_until_its_receipt_is_removed(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """The result must not stay `succeeded` while the backend holds the scores from before the repair."""
    artifacts = _run(tmp_path)
    receipt = artifacts.export_done_fpath("mlflow")
    config = OmegaConf.create(
        {
            "rollouts_jsonl_fpath": str(artifacts.rollouts_jsonl_fpath),
            "result_json_fpath": str(tmp_path / "exports" / "mlflow.result.json"),
        }
    )
    # The backend's tests change these on the class.
    monkeypatch.setattr(ReceiptBackend, "fail_on", None)
    monkeypatch.setattr(ReceiptBackend, "on_metrics", None)
    monkeypatch.setattr(runner, "load_run_exporter_class", lambda name: ReceiptBackend)
    assert runner.run_export("mlflow", config).state is ExportState.SUCCEEDED
    _save_metrics(receipt.parent, 0.75)

    runner.run_export("mlflow", config)

    refused = json.loads((tmp_path / "exports" / "mlflow.result.json").read_text())
    assert refused["state"] == "failed"
    assert f"{receipt} does not match" in refused["error"] and "Remove it" in refused["error"]
    receipt.unlink()
    assert runner.run_export("mlflow", config).state is ExportState.SUCCEEDED


def test_a_failed_repeat_is_retried(tmp_path: Path) -> None:
    _save_metrics(tmp_path, 0.5)
    runner.run_export("fake", _config(tmp_path))
    _save_metrics(tmp_path, 0.75)
    FakeExporter.outcome = ExportResult.failed("quota exceeded")
    assert runner.run_export("fake", _config(tmp_path)).state is ExportState.FAILED

    FakeExporter.outcome = ExportResult.succeeded()

    assert runner.run_export("fake", _config(tmp_path)).state is ExportState.SUCCEEDED
    assert FakeExporter.sent == [0.5, 0.75, 0.75]


@pytest.mark.parametrize(
    "previous",
    ['{"state": "failed"}', '{"state": "running"}', "not json", "[]", "[" * 100_000],
    ids=["failed", "running", "not-json", "not-an-object", "nested-too-deeply"],
)
def test_a_failed_interrupted_or_unreadable_earlier_result_is_retried(tmp_path: Path, previous: str) -> None:
    result_fpath = tmp_path / "exports" / "fake.result.json"
    result_fpath.parent.mkdir()
    result_fpath.write_text(previous)

    result = runner.run_export("fake", _config(tmp_path))

    assert result.state is ExportState.SUCCEEDED
    assert _result(tmp_path)["state"] == "succeeded"


def test_a_crash_inside_the_export_is_recorded_as_failed_and_still_raised(tmp_path: Path) -> None:
    FakeExporter.outcome = RuntimeError("backend exploded")

    with pytest.raises(RuntimeError, match="backend exploded"):
        runner.run_export("fake", _config(tmp_path))

    assert _result(tmp_path)["state"] == "failed"
    assert _result(tmp_path)["error"] == "RuntimeError: backend exploded"


def test_a_bad_exporter_is_recorded_as_failed_and_still_raised(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    def unknown(name: str) -> type:
        raise ConfigError(f"Unknown exporter {name!r}.")

    monkeypatch.setattr(runner, "load_run_exporter_class", unknown)

    with pytest.raises(ConfigError, match="Unknown exporter 'nope'"):
        runner.run_export("nope", _config(tmp_path))

    assert _result(tmp_path)["state"] == "failed"


def test_without_a_result_file_nothing_is_written_and_nothing_is_skipped(tmp_path: Path) -> None:
    result = runner.run_export("fake", _config(tmp_path, with_result_file=False))

    assert result.state is ExportState.SUCCEEDED
    assert not (tmp_path / "exports").exists()


def test_the_result_is_written_atomically_leaving_no_temporary_file(tmp_path: Path) -> None:
    runner.run_export("fake", _config(tmp_path))

    assert [p.name for p in (tmp_path / "exports").iterdir()] == ["fake.result.json"]


def test_the_rollouts_path_is_required(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="rollouts_jsonl_fpath"):
        runner.run_export("fake", OmegaConf.create({"result_json_fpath": str(tmp_path / "r.json")}))


@pytest.mark.parametrize(
    ("settings", "named"),
    [
        ({}, "rollouts_jsonl_fpath"),
        ({"rollouts_jsonl_fpath": 5}, "rollouts_jsonl_fpath"),
        ({"rollouts_jsonl_fpath": "${nowhere}"}, "nowhere"),
    ],
    ids=["missing", "not-a-path", "unresolved"],
)
def test_an_unusable_rollouts_path_is_recorded_as_a_failed_result_and_still_raised(
    tmp_path: Path, settings: dict[str, Any], named: str
) -> None:
    result_fpath = tmp_path / "exports" / "fake.result.json"

    with pytest.raises(Exception, match=named):
        runner.run_export("fake", OmegaConf.create({"result_json_fpath": str(result_fpath), **settings}))

    recorded = json.loads(result_fpath.read_text())
    assert recorded["state"] == "failed"
    assert recorded["exit_code"] != 0
    assert named in recorded["error"]
    assert FakeExporter.instances == []


def test_a_succeeded_result_is_kept_even_when_the_settings_are_incomplete(tmp_path: Path) -> None:
    result_fpath = tmp_path / "exports" / "fake.result.json"
    result_fpath.parent.mkdir()
    result_fpath.write_text(json.dumps({"state": "succeeded"}))

    result = runner.run_export("fake", OmegaConf.create({"result_json_fpath": str(result_fpath)}))

    assert result.state is ExportState.SKIPPED
    assert json.loads(result_fpath.read_text()) == {"state": "succeeded"}
    assert FakeExporter.instances == []


@pytest.mark.parametrize("model", [RunExportConfig, MLflowExportConfig, WandbExportConfig])
def test_the_result_file_is_a_setting_of_the_step_not_of_the_exporters_and_does_not_upset_them(
    model: type[RunExportConfig],
) -> None:
    assert "result_json_fpath" not in model.model_fields

    model.model_validate({"rollouts_jsonl_fpath": "rollouts.jsonl", "result_json_fpath": "exports/x.result.json"})


def _run_main(monkeypatch: MonkeyPatch, argv: list[str], outcome: ExportResult) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    def fake_global_config(**kwargs: Any) -> DictConfig:
        seen["argv"], seen["skip_exporters"] = (
            list(sys.argv),
            kwargs["global_config_dict_parser_config"].skip_exporters,
        )
        return OmegaConf.create({"rollouts_jsonl_fpath": "rollouts.jsonl"})

    def fake_run_export(name: str, global_config_dict: DictConfig) -> ExportResult:
        seen["name"] = name
        return outcome

    monkeypatch.setattr("nemo_gym.config.global_config.get_global_config_dict", fake_global_config)
    monkeypatch.setattr(runner, "run_export", fake_run_export)
    monkeypatch.setattr(sys, "argv", ["export_step", *argv])
    return seen


def test_the_step_takes_the_exporter_name_apart_from_the_overrides_and_prints_the_outcome(
    monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    seen = _run_main(
        monkeypatch, ["fake", "+label=x", "+tags=[a]"], ExportResult.succeeded(run_id="r-1", uploaded_rollouts=True)
    )

    runner.main()

    assert seen["name"] == "fake"
    assert seen["argv"] == ["export_step", "+label=x", "+tags=[a]"]
    assert seen["skip_exporters"] is True
    assert capsys.readouterr().out.splitlines() == [
        "Export fake: succeeded",
        "  run_id: r-1",
        "  uploaded_rollouts: True",
    ]


def test_a_failed_step_exits_with_the_exit_code_of_the_result_and_names_the_error(
    monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _run_main(monkeypatch, ["fake"], ExportResult.failed("quota exceeded", exit_code=4))

    with pytest.raises(SystemExit) as exit_info:
        runner.main()

    assert exit_info.value.code == 4
    assert "Error: quota exceeded" in capsys.readouterr().err


def test_the_step_without_an_exporter_name_says_how_to_call_it(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["export_step"])

    with pytest.raises(SystemExit, match="usage: python3 -m nemo_gym.orchestration.export_step"):
        runner.main()
