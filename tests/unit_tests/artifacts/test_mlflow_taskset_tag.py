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
"""Every MLflow run is tagged `nemo.gym.taskset` with the tasksets its results record, so that other systems that read
MLflow runs can match a run by Gym's catalog names."""

import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import orjson
import pytest
import yaml
from mlflow import MlflowClient
from mlflow.utils.validation import MAX_TAG_VAL_LENGTH
from omegaconf import DictConfig, OmegaConf
from pytest import MonkeyPatch

import nemo_gym.artifacts.exporters.mlflow as mlflow_module
from nemo_gym.artifacts.exporters.base import ExportResult, ExportState
from nemo_gym.artifacts.exporters.mlflow import MLflowExporter
from nemo_gym.artifacts.run_artifacts import RunArtifacts


TASKSET_TAG = "nemo.gym.taskset"
MLFLOW = {"mlflow_tracking_uri": "https://tracking.example", "mlflow_experiment_name": "gym", "mlflow_run_name": "run"}


def _row(task: int, taskset: str | None, **extra: Any) -> dict[str, Any]:
    row = {"_ng_task_index": task, "_ng_rollout_index": 0, "reward": 1.0, **extra}
    if taskset is not None:
        row["_ng_taskset"] = taskset
    return row


def _mock_client(monkeypatch: MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.get_experiment_by_name.return_value = MagicMock(experiment_id="exp-1")
    client.create_run.return_value = MagicMock(info=MagicMock(run_id="run-1"))
    monkeypatch.setattr(mlflow_module, "MlflowClient", MagicMock(return_value=client))
    return client


def _open_live(monkeypatch: MonkeyPatch, **config: Any) -> tuple[MLflowExporter, MagicMock]:
    client = _mock_client(monkeypatch)
    exporter = MLflowExporter(DictConfig({**MLFLOW, **config}))
    exporter.setup()
    return exporter, client


def _batched_tags(client: MagicMock) -> dict[str, str]:
    return {tag.key: tag.value for batch in client.log_batch.call_args_list for tag in batch.kwargs.get("tags", ())}


def _saved_run(
    tmp_path: Path, rows: list[dict[str, Any]], *, upload_rollouts: bool = True, trailing: bytes = b""
) -> RunArtifacts:
    """A finished run on disk: its rollouts (then `trailing`), its saved config and an aggregate newer than the
    rollouts."""
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows) + trailing)
    artifacts = RunArtifacts(rollouts)
    artifacts.resolved_config_yaml_fpath.write_text(yaml.safe_dump({"upload_rollouts": upload_rollouts}))
    aggregate = [{"agent_ref": {"name": "agent"}, "agent_metrics": {"mean/reward": 1.0}, "key_metrics": {}}]
    artifacts.aggregate_metrics_json_fpath.write_bytes(orjson.dumps(aggregate))
    stamp = rollouts.stat().st_mtime + 10
    os.utime(artifacts.aggregate_metrics_json_fpath, (stamp, stamp))
    return artifacts


def _export(artifacts: RunArtifacts, **config: Any) -> ExportResult:
    """`gym eval export mlflow` of the run, with the export command's own settings."""
    settings = OmegaConf.create({**MLFLOW, **config, "rollouts_jsonl_fpath": str(artifacts.rollouts_jsonl_fpath)})
    return MLflowExporter.from_global_config(settings).export(artifacts)


class TestLiveRun:
    def test_a_run_is_tagged_with_the_taskset_its_rollouts_record(self, monkeypatch: MonkeyPatch) -> None:
        exporter, client = _open_live(monkeypatch)

        exporter._log_rollouts([_row(0, "gpqa/diamond"), _row(1, "gpqa/diamond")])

        assert _batched_tags(client) == {TASKSET_TAG: "gpqa/diamond"}

    def test_several_tasksets_are_listed_once_each_in_sorted_order_with_their_labels(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        exporter, client = _open_live(monkeypatch)

        exporter._log_rollouts(
            [
                _row(0, "swebench/verified:opencode"),
                _row(1, "gpqa/diamond"),
                _row(2, "gpqa/diamond"),
                _row(3, "aime25"),
            ]
        )

        assert _batched_tags(client) == {TASKSET_TAG: "aime25,gpqa/diamond,swebench/verified:opencode"}

    def test_a_run_whose_results_record_no_taskset_gets_no_tag(self, monkeypatch: MonkeyPatch) -> None:
        exporter, client = _open_live(monkeypatch)

        exporter._log_rollouts([_row(0, None), _row(1, None, _ng_taskset=None), _row(2, None, _ng_taskset="")])

        assert TASKSET_TAG not in _batched_tags(client)
        client.log_table.assert_called_once()

    def test_rows_without_a_taskset_do_not_hide_the_ones_that_record_it(self, monkeypatch: MonkeyPatch) -> None:
        exporter, client = _open_live(monkeypatch)

        exporter._log_rollouts([_row(0, None), _row(1, "gpqa/diamond")])

        assert _batched_tags(client) == {TASKSET_TAG: "gpqa/diamond"}

    def test_the_tag_set_in_mlflow_run_tags_is_kept(self, monkeypatch: MonkeyPatch) -> None:
        exporter, client = _open_live(monkeypatch, mlflow_run_tags={TASKSET_TAG: "my-suite"})

        exporter._log_rollouts([_row(0, "gpqa/diamond")])

        assert client.create_run.call_args.kwargs["tags"] == {TASKSET_TAG: "my-suite"}
        assert TASKSET_TAG not in _batched_tags(client)


class TestTagValueLimit:
    def test_an_over_long_list_keeps_whole_names_in_order_and_ends_with_an_elision(
        self, monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        tasksets = [f"suite/benchmark_{index:04d}" for index in range(1000)]
        exporter, client = _open_live(monkeypatch)

        exporter._log_rollouts([_row(index, taskset) for index, taskset in enumerate(reversed(tasksets))])

        value = _batched_tags(client)[TASKSET_TAG]
        *listed, last = value.split(",")
        assert len(value) <= MAX_TAG_VAL_LENGTH
        assert last == "..."
        # The longest sorted prefix that fits: every name whole, and the next one would not have fit.
        assert listed == tasksets[: len(listed)]
        assert len(",".join([*tasksets[: len(listed) + 1], "..."])) > MAX_TAG_VAL_LENGTH
        assert f"names {len(listed)} of the run's 1000 tasksets" in caplog.text

    def test_a_list_that_fits_exactly_is_not_cut(self, monkeypatch: MonkeyPatch) -> None:
        taskset = "x" * MAX_TAG_VAL_LENGTH
        exporter, client = _open_live(monkeypatch)

        exporter._log_rollouts([_row(0, taskset)])

        assert _batched_tags(client) == {TASKSET_TAG: taskset}


class TestPostRunExport:
    @pytest.mark.parametrize("upload_rollouts", [True, False], ids=["with-rollouts", "metadata-only"])
    def test_the_run_is_created_with_the_tasksets_its_saved_rollouts_record(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, upload_rollouts: bool
    ) -> None:
        # A drained row stands for a task that never started; a live run never uploads it, so it names no taskset.
        rows = [_row(0, "hle"), _row(1, "gpqa/diamond"), _row(2, "never_started", _ng_dispatch_drained=True)]
        artifacts = _saved_run(tmp_path, rows, upload_rollouts=upload_rollouts)
        client = _mock_client(monkeypatch)

        result = _export(artifacts)

        assert result.state is ExportState.SUCCEEDED
        client.create_run.assert_called_once_with("exp-1", run_name="run", tags={TASKSET_TAG: "gpqa/diamond,hle"})
        # Set once, when the run is created, not again with the rollouts.
        assert TASKSET_TAG not in _batched_tags(client)
        assert client.log_table.called is upload_rollouts

    def test_a_run_whose_rollouts_file_is_gone_is_exported_without_the_tag(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        artifacts = _saved_run(tmp_path, [_row(0, "gpqa/diamond")], upload_rollouts=False)
        artifacts.rollouts_jsonl_fpath.unlink()
        client = _mock_client(monkeypatch)

        result = _export(artifacts)

        assert result.state is ExportState.SUCCEEDED
        client.create_run.assert_called_once_with("exp-1", run_name="run", tags=None)

    def test_an_unreadable_line_leaves_a_metadata_only_export_untagged_and_done(
        self, monkeypatch: MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        # The row before the bad line records a taskset: the tag is left off, never cut to the rows read so far.
        artifacts = _saved_run(tmp_path, [_row(0, "gpqa/diamond")], upload_rollouts=False, trailing=b"{not json\n")
        client = _mock_client(monkeypatch)

        result = _export(artifacts)

        assert result.state is ExportState.SUCCEEDED
        client.create_run.assert_called_once_with("exp-1", run_name="run", tags=None)
        client.set_terminated.assert_called_once_with("run-1", status="FINISHED")
        assert f"sets no {TASKSET_TAG} tag" in caplog.text
        assert artifacts.export_done_fpath("mlflow").is_file()

    def test_an_unreadable_line_still_fails_an_export_that_uploads_the_rollouts(
        self, monkeypatch: MonkeyPatch, tmp_path: Path
    ) -> None:
        artifacts = _saved_run(tmp_path, [_row(0, "gpqa/diamond")], trailing=b"{not json\n")
        client = _mock_client(monkeypatch)

        result = _export(artifacts)

        assert result.state is ExportState.FAILED
        client.create_run.assert_not_called()
        assert not artifacts.export_done_fpath("mlflow").exists()

    def test_the_tag_set_in_mlflow_run_tags_is_kept(self, monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
        artifacts = _saved_run(tmp_path, [_row(0, "gpqa/diamond")])
        client = _mock_client(monkeypatch)

        _export(artifacts, mlflow_run_tags={TASKSET_TAG: "my-suite", "team": "eval"})

        assert client.create_run.call_args.kwargs["tags"] == {TASKSET_TAG: "my-suite", "team": "eval"}
        assert TASKSET_TAG not in _batched_tags(client)


@pytest.fixture
def file_store(tmp_path: Path, monkeypatch: MonkeyPatch) -> dict[str, Any]:
    """Settings for a real local MLflow store, for a run writing `tmp_path / "out" / "rollouts.jsonl"`."""
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    output = tmp_path / "out" / "rollouts.jsonl"
    output.parent.mkdir()
    return {**MLFLOW, "mlflow_tracking_uri": f"file://{tmp_path / 'mlruns'}", "output_jsonl_fpath": str(output)}


class TestAgainstARealStore:
    """The real MLflow client and store: the tag is stored on the run and a search by it finds the run."""

    def test_live_resumed_and_post_run_exports_tag_the_same_tasksets(self, file_store: dict[str, Any]) -> None:
        rows = [_row(0, "gpqa/diamond"), _row(1, "swebench/verified:opencode")]
        first = MLflowExporter(DictConfig({**file_store, "resume_from_cache": True}))
        first.setup()
        live_run = first.run_id
        first.export_rollouts(rows[:1])
        first.teardown()
        # The resumed job is handed every rollout that landed in the output, the first job's too.
        resumed = MLflowExporter(DictConfig({**file_store, "resume_from_cache": True}))
        resumed.setup()
        assert (resumed.reopened, resumed.run_id) == (True, live_run)
        resumed.export_rollouts(rows)
        resumed.teardown()
        artifacts = _saved_run(Path(file_store["output_jsonl_fpath"]).parent, rows)

        result = _export(artifacts, **file_store)

        client = MlflowClient(tracking_uri=file_store["mlflow_tracking_uri"])
        post_run = result.detail["run_id"]
        expected = "gpqa/diamond,swebench/verified:opencode"
        assert post_run != live_run
        assert client.get_run(live_run).data.tags[TASKSET_TAG] == expected
        assert client.get_run(post_run).data.tags[TASKSET_TAG] == expected
        experiment = client.get_experiment_by_name("gym").experiment_id
        found = client.search_runs([experiment], filter_string=f"tags.`{TASKSET_TAG}` = '{expected}'")
        assert {run.info.run_id for run in found} == {live_run, post_run}

    def test_an_over_long_list_is_stored_as_written(self, file_store: dict[str, Any]) -> None:
        tasksets = [f"suite/benchmark_{index:04d}" for index in range(1000)]
        artifacts = _saved_run(
            Path(file_store["output_jsonl_fpath"]).parent,
            [_row(index, taskset) for index, taskset in enumerate(tasksets)],
            upload_rollouts=False,
        )

        result = _export(artifacts, **file_store)

        stored = MlflowClient(tracking_uri=file_store["mlflow_tracking_uri"]).get_run(result.detail["run_id"])
        value = stored.data.tags[TASKSET_TAG]
        assert value.endswith(",...") and value.split(",")[:-1] == tasksets[: value.count(",")]
