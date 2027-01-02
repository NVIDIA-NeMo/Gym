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
import os
import shlex
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf
from pytest import MonkeyPatch

import nemo_gym.artifacts.exporters._evalrdl_worker as _evalrdl_worker
import nemo_gym.artifacts.exporters.isolated as isolated
from nemo_gym.artifacts.exporters import load_run_exporter_class
from nemo_gym.artifacts.exporters.base import ExportState
from nemo_gym.artifacts.exporters.evalrdl import EvalRDLExportConfig, EvalRDLExporter
from nemo_gym.artifacts.exporters.isolated import ensure_exporter_environment
from nemo_gym.artifacts.run_artifacts import RunArtifacts
from nemo_gym.orchestration.executors.utils import flatten_export_args
from nemo_gym.orchestration.exports import export_run_settings


# A stand-in for the `evalrdl` SDK with the same names and signatures, driven by environment variables. The worker
# runs as a real subprocess against it, so the harness, the payload and the result protocol are all exercised.
FAKE_SDK = """
import json
import os
from pathlib import Path


class RdlError(Exception):
    pass


class ClientTooOld(RdlError):
    pass


class AuthError(RdlError):
    def __init__(self, message, reason):
        super().__init__(message)
        self.reason = reason


class IntakeRefused(RdlError):
    def __init__(self, reason, stage, upload_token):
        super().__init__(reason)
        self.reason, self.stage, self.upload_token = reason, stage, upload_token


class UploadResult:
    def __init__(self, state):
        self.upload_token = "tok-1"
        self.state = state
        self.run_id = "run-9"
        self.benchmark = "gpqa"
        self.n_rollouts = 2
        self.needs_binding = os.environ.get("FAKE_EVALRDL_NEEDS_BINDING") == "1"


class _Uploads:
    def __init__(self, url):
        self.url = url

    def upload(self, path, *, label=None, meta=None, tags=(), parallel=4, resume=None, wait=True, timeout=1800,
               on_progress=None):
        staged = Path(path)
        Path(os.environ["FAKE_EVALRDL_LOG"]).write_text(json.dumps({
            "path": str(staged), "url": self.url, "label": label, "meta": meta, "tags": list(tags), "parallel": parallel, "wait": wait,
            "timeout": timeout, "files": sorted(p.name for p in staged.iterdir()),
            "symlinks": [p.name for p in staged.iterdir() if p.is_symlink()],
            "tree": {str(p.relative_to(staged)): p.stat().st_ino for p in staged.rglob("*") if p.is_file()},
        }))
        mode = os.environ["FAKE_EVALRDL_MODE"]
        if mode == "refused":
            raise IntakeRefused("no gym markers", "decode", "tok-1")
        if mode == "rdl_error":
            raise RdlError("service unavailable")
        if mode == "too_old":
            raise ClientTooOld("client 0.0.1 is older than 0.0.300; run: pip install -U evalrdl")
        if mode == "anonymous":
            raise AuthError("no token was found", "anonymous")
        if not wait:
            return [UploadResult("accepted")]
        if mode == "two_results":
            return [UploadResult("committed"), UploadResult("committed")]
        return [UploadResult(mode)]


class Client:
    def __init__(self, url=None, token=None, **kwargs):
        self.uploads = _Uploads(url)


def upload_plan(path, label=None):
    return [{"label": label or Path(path).name, "dir": str(path), "files": [], "unreadable": [], "bytes": 0}]
"""


@pytest.fixture
def fake_sdk(tmp_path: Path, monkeypatch: MonkeyPatch) -> dict[str, Any]:
    """Run the exporter's worker for real against the fake SDK, without building a virtual environment."""
    sdk_root = tmp_path / "fake_sdk"
    (sdk_root / "evalrdl" / "sdk").mkdir(parents=True)
    (sdk_root / "evalrdl" / "__init__.py").write_text("")
    (sdk_root / "evalrdl" / "sdk" / "__init__.py").write_text("")
    (sdk_root / "evalrdl" / "sdk" / "api.py").write_text(textwrap.dedent(FAKE_SDK))
    log = tmp_path / "sdk_call.json"
    requested: list[tuple[str, ...]] = []

    def fake_environment(venv_root: Path, name: str, requirements: tuple[str, ...]) -> Path:
        requested.append(requirements)
        return Path(sys.executable)

    monkeypatch.setattr(isolated, "ensure_exporter_environment", fake_environment)
    monkeypatch.setattr(
        isolated,
        "_worker_environment",
        lambda python: {**os.environ, "PYTHONPATH": str(sdk_root), "FAKE_EVALRDL_LOG": str(log)},
    )
    monkeypatch.setenv("FAKE_EVALRDL_MODE", "committed")
    return {"log": log, "requested": requested}


def _make_run(tmp_path: Path) -> RunArtifacts:
    rollouts = tmp_path / "gpqa_rollouts.jsonl"
    rollouts.write_text('{"reward": 1.0}\n')
    artifacts = RunArtifacts(rollouts)
    artifacts.aggregate_metrics_json_fpath.write_text("[]")
    artifacts.resolved_config_yaml_fpath.write_text("model: m\n")
    artifacts.failures_jsonl_fpath.write_text("")
    artifacts.materialized_inputs_jsonl_fpath.write_text('{"x": 1}\n')
    stamp = rollouts.stat().st_mtime + 10
    os.utime(artifacts.aggregate_metrics_json_fpath, (stamp, stamp))
    return artifacts


def _exporter(artifacts: RunArtifacts, tmp_path: Path, **settings: Any) -> EvalRDLExporter:
    config = {
        "rollouts_jsonl_fpath": str(artifacts.rollouts_jsonl_fpath),
        "uv_venv_dir": str(tmp_path / "v"),
        **settings,
    }
    return EvalRDLExporter.from_global_config(OmegaConf.create(config))


def _sdk_call(fake_sdk: dict[str, Any]) -> dict[str, Any]:
    return json.loads(fake_sdk["log"].read_text())


class TestConfig:
    def test_defaults(self) -> None:
        config = EvalRDLExportConfig(rollouts_jsonl_fpath=Path("r.jsonl"))

        assert (config.label, config.tags, config.meta, config.url) == (None, [], {}, None)
        assert (config.parallel, config.wait, config.timeout, config.requirement) == (
            4,
            True,
            1800,
            "evalrdl>=0.0.241",
        )

    def test_command_line_containers_become_plain_python(self) -> None:
        overrides = OmegaConf.from_dotlist(["rollouts_jsonl_fpath=r.jsonl", "meta.k=v", "meta.n=3"])
        overrides.tags = ["a", "b"]

        config = EvalRDLExportConfig.model_validate(overrides)

        assert config.tags == ["a", "b"] and type(config.tags) is list
        assert config.meta == {"k": "v", "n": 3} and type(config.meta) is dict
        json.dumps({"tags": config.tags, "meta": config.meta})

    def test_nested_meta_becomes_dotted_annotation_keys(self) -> None:
        overrides = OmegaConf.from_dotlist(
            [
                "rollouts_jsonl_fpath=r.jsonl",
                "meta.model.version=v1",
                "meta.model.name=the-best-model-ever",
                "meta.settings.reasoning.effort=high",
            ]
        )

        config = EvalRDLExportConfig.model_validate(overrides)

        assert config.meta == {
            "model.version": "v1",
            "model.name": "the-best-model-ever",
            "settings.reasoning.effort": "high",
        }

    def test_meta_a_submit_renders_as_overrides_reaches_the_exporter_as_dotted_keys(self) -> None:
        arguments = flatten_export_args(
            {
                "meta": {
                    "model": {"version": "v1", "name": "the-best-model-ever"},
                    "settings": {"reasoning": {"effort": "high"}},
                }
            }
        )
        dotlist = [shlex.split(argument)[0].removeprefix("+") for argument in arguments]

        config = EvalRDLExportConfig.model_validate(OmegaConf.from_dotlist(["rollouts_jsonl_fpath=r.jsonl", *dotlist]))

        assert config.meta == {
            "model.version": "v1",
            "model.name": "the-best-model-ever",
            "settings.reasoning.effort": "high",
        }

    def test_a_dotted_key_and_its_nested_form_are_refused_as_one_annotation_set_twice(self) -> None:
        with pytest.raises(ValueError, match="model.version"):
            EvalRDLExportConfig(
                rollouts_jsonl_fpath=Path("r.jsonl"), meta={"model": {"version": "v1"}, "model.version": "v2"}
            )

    @pytest.mark.parametrize("settings", [{"parallel": 0}, {"timeout": 0}])
    def test_nonpositive_numbers_are_rejected(self, settings: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            EvalRDLExportConfig(rollouts_jsonl_fpath=Path("r.jsonl"), **settings)

    def test_is_a_registered_exporter_that_installs_the_configured_requirement(self, tmp_path: Path) -> None:
        assert load_run_exporter_class("evalrdl") is EvalRDLExporter
        artifacts = _make_run(tmp_path)

        assert _exporter(artifacts, tmp_path).required_packages() == ("evalrdl>=0.0.241",)
        assert _exporter(artifacts, tmp_path, requirement="evalrdl==1.2.3").required_packages() == ("evalrdl==1.2.3",)


class TestRunDirectory:
    def test_the_directory_the_rollouts_are_in_is_uploaded_as_it_is(
        self, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        artifacts = _make_run(tmp_path)
        (tmp_path / "quality_summary.json").write_text("{}")
        (tmp_path / "model-calls").mkdir()
        (tmp_path / "model-calls" / "0-0.capture.jsonl").write_text("{}")
        before = sorted(p.name for p in tmp_path.iterdir())

        _exporter(artifacts, tmp_path).export(artifacts)

        call = _sdk_call(fake_sdk)
        assert call["path"] == str(tmp_path.resolve())
        assert call["files"] == before
        assert {"quality_summary.json", "model-calls", "gpqa_rollouts_resolved_config.yaml"} <= set(call["files"])
        assert sorted(p.name for p in tmp_path.iterdir() if p.name != fake_sdk["log"].name) == before

    def test_a_run_dir_above_the_rollouts_directory_is_uploaded_instead(
        self, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        artifacts_dir = tmp_path / "artifacts"
        artifacts_dir.mkdir()
        artifacts = _make_run(artifacts_dir)
        (tmp_path / "eval.exit").write_text("0")

        _exporter(artifacts, tmp_path, run_dir=str(tmp_path)).export(artifacts)

        call = _sdk_call(fake_sdk)
        assert call["path"] == str(tmp_path.resolve())
        assert {"artifacts", "eval.exit"} <= set(call["files"])

    def test_an_artifacts_directory_outside_a_submitted_job_does_not_upload_its_parent(
        self, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        artifacts_dir = tmp_path / "project" / "artifacts"
        artifacts_dir.mkdir(parents=True)
        artifacts = _make_run(artifacts_dir)
        (tmp_path / "project" / "unrelated.txt").write_text("not part of the run")

        _exporter(artifacts, tmp_path).export(artifacts)

        assert _sdk_call(fake_sdk)["path"] == str(artifacts_dir)

    def test_a_run_dir_that_does_not_hold_the_rollouts_is_refused(self, tmp_path: Path) -> None:
        artifacts = _make_run(tmp_path)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()

        result = _exporter(artifacts, tmp_path, run_dir=str(elsewhere)).export(artifacts)

        assert result.state == "failed"
        assert "does not contain the rollouts file" in result.error

    def test_a_relative_rollouts_path_is_uploaded_by_its_absolute_directory(
        self, tmp_path: Path, fake_sdk: dict[str, Any], monkeypatch: MonkeyPatch
    ) -> None:
        _make_run(tmp_path)
        monkeypatch.chdir(tmp_path)
        relative = RunArtifacts(Path("gpqa_rollouts.jsonl"))

        _exporter(relative, tmp_path).export(relative)

        assert _sdk_call(fake_sdk)["path"] == str(tmp_path.resolve())

    def test_a_symlinked_rollouts_file_is_uploaded_from_the_directory_it_is_linked_in(
        self, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        target = tmp_path / "elsewhere"
        target.mkdir()
        real = _make_run(target)
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        link = run_dir / "gpqa_rollouts.jsonl"
        link.symlink_to(real.rollouts_jsonl_fpath)
        for sidecar in ("aggregate_metrics_json_fpath", "resolved_config_yaml_fpath"):
            getattr(RunArtifacts(link), sidecar).write_bytes(getattr(real, sidecar).read_bytes())
        linked = RunArtifacts(link)
        stamp = real.rollouts_jsonl_fpath.stat().st_mtime + 10
        os.utime(linked.aggregate_metrics_json_fpath, (stamp, stamp))

        _exporter(linked, tmp_path).export(linked)

        assert _sdk_call(fake_sdk)["path"] == str(run_dir.resolve())

    def test_the_run_directory_is_uploaded_as_it_is(self, tmp_path: Path, fake_sdk: dict[str, Any]) -> None:
        # The archive keeps a link as a link and a server cannot follow it, so nothing in the upload is a symlink.
        artifacts = _make_run(tmp_path)
        (tmp_path / "gpqa_rollouts_manifest.json").write_text("{}")
        (tmp_path / "gpqa_rollouts_manifest.identity.json").write_text("{}")
        (tmp_path / "model-calls").mkdir()
        (tmp_path / "model-calls" / "0-0.capture.jsonl").write_text("{}")
        expected = sorted(p.name for p in tmp_path.iterdir())

        assert _exporter(artifacts, tmp_path).export(artifacts).state is ExportState.SUCCEEDED

        call = _sdk_call(fake_sdk)
        assert call["path"] == str(tmp_path)
        assert call["files"] == expected

    def test_a_run_dir_above_the_rollouts_is_uploaded_as_it_is(self, tmp_path: Path, fake_sdk: dict[str, Any]) -> None:
        run_dir, artifacts_dir = tmp_path / "bench", tmp_path / "bench" / "artifacts"
        artifacts_dir.mkdir(parents=True)
        artifacts = _make_run(artifacts_dir)
        (artifacts_dir / "gpqa_rollouts_manifest.identity.json").write_text("{}")
        (run_dir / "eval.exit").write_text("0")

        result = _exporter(artifacts, tmp_path, run_dir=str(run_dir)).export(artifacts)

        assert result.state is ExportState.SUCCEEDED
        assert _sdk_call(fake_sdk)["path"] == str(run_dir)

    @pytest.mark.parametrize("other", ["math_rollouts.jsonl", "rollouts.jsonl"])
    def test_a_directory_holding_another_runs_rollouts_is_refused_before_any_environment_is_built(
        self, tmp_path: Path, fake_sdk: dict[str, Any], other: str
    ) -> None:
        artifacts = _make_run(tmp_path)
        (tmp_path / other).write_text("{}\n")

        result = _exporter(artifacts, tmp_path).export(artifacts)

        assert result.state is ExportState.FAILED
        assert f"also holds {other}" in result.error and "directory of its own" in result.error
        assert fake_sdk["requested"] == []
        assert not fake_sdk["log"].exists()

    def test_the_runs_own_sidecars_are_not_another_runs_rollouts(
        self, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        artifacts = _make_run(tmp_path)

        assert _exporter(artifacts, tmp_path).export(artifacts).state is ExportState.SUCCEEDED

    @pytest.mark.parametrize(("wait", "expected"), [(True, 1800 + 3600), (False, 3600)])
    def test_the_worker_may_run_for_the_upload_allowance_plus_the_wait_for_a_verdict(
        self, tmp_path: Path, wait: bool, expected: float
    ) -> None:
        artifacts = _make_run(tmp_path)

        assert _exporter(artifacts, tmp_path, wait=wait).worker_timeout_s({}) == expected

    @pytest.mark.parametrize(
        ("remove", "message"),
        [
            ("aggregate_metrics_json_fpath", "Aggregate metrics not found"),
            ("resolved_config_yaml_fpath", "Saved run config not found"),
            ("rollouts_jsonl_fpath", "Rollouts file not found"),
        ],
    )
    def test_a_run_missing_what_the_reader_needs_fails_before_any_environment_is_built(
        self, tmp_path: Path, fake_sdk: dict[str, Any], remove: str, message: str
    ) -> None:
        artifacts = _make_run(tmp_path)
        getattr(artifacts, remove).unlink()

        result = _exporter(artifacts, tmp_path).export(artifacts)

        assert result.state is ExportState.FAILED
        assert message in result.error
        assert fake_sdk["requested"] == []
        assert not fake_sdk["log"].exists()

    def test_an_aggregate_file_with_a_failed_agent_is_refused_before_any_environment_is_built(
        self, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        artifacts = _make_run(tmp_path)
        artifacts.aggregate_metrics_json_fpath.write_text('[{"agent_ref": {"name": "bad"}, "aggregation_error": {}}]')

        result = _exporter(artifacts, tmp_path).export(artifacts)

        assert result.state is ExportState.FAILED
        assert "Aggregation failed for agents: bad" in result.error
        assert fake_sdk["requested"] == []


class TestUpload:
    def test_every_setting_reaches_the_sdk(self, tmp_path: Path, fake_sdk: dict[str, Any]) -> None:
        artifacts = _make_run(tmp_path)

        _exporter(
            artifacts,
            tmp_path,
            label="nightly",
            tags=["a", "b"],
            meta={"k": "v"},
            parallel=2,
            wait=False,
            timeout=60,
            url="stg",
        ).export(artifacts)

        call = _sdk_call(fake_sdk)
        assert {key: call[key] for key in ("url", "label", "tags", "meta", "parallel", "wait", "timeout")} == {
            "url": "stg",
            "label": "nightly",
            "tags": ["a", "b"],
            "meta": {"k": "v"},
            "parallel": 2,
            "wait": False,
            "timeout": 60,
        }

    def test_dotted_annotation_keys_reach_the_sdk(self, tmp_path: Path, fake_sdk: dict[str, Any]) -> None:
        artifacts = _make_run(tmp_path)

        _exporter(
            artifacts,
            tmp_path,
            meta={
                "model": {"version": "v1", "name": "the-best-model-ever"},
                "settings": {"reasoning": {"effort": "high"}},
            },
        ).export(artifacts)

        assert _sdk_call(fake_sdk)["meta"] == {
            "model.version": "v1",
            "model.name": "the-best-model-ever",
            "settings.reasoning.effort": "high",
        }

    def test_unset_settings_leave_the_sdk_to_its_own_defaults(self, tmp_path: Path, fake_sdk: dict[str, Any]) -> None:
        artifacts = _make_run(tmp_path)

        _exporter(artifacts, tmp_path).export(artifacts)

        call = _sdk_call(fake_sdk)
        assert (call["url"], call["label"], call["meta"], call["tags"]) == (None, None, None, [])
        assert (call["parallel"], call["wait"], call["timeout"]) == (4, True, 1800)
        assert fake_sdk["requested"] == [("evalrdl>=0.0.241",)]

    @pytest.mark.parametrize(
        ("mode", "state", "exit_code"),
        [
            ("committed", ExportState.SUCCEEDED, 0),
            ("deduped", ExportState.SKIPPED, 0),
            ("accepted", ExportState.FAILED, 3),
            ("refused", ExportState.FAILED, 4),
            ("rdl_error", ExportState.FAILED, 1),
            ("two_results", ExportState.FAILED, 1),
        ],
    )
    def test_each_upload_state_maps_to_a_result_and_exit_code(
        self, tmp_path: Path, fake_sdk: dict[str, Any], monkeypatch: MonkeyPatch, mode: str, state, exit_code: int
    ) -> None:
        monkeypatch.setenv("FAKE_EVALRDL_MODE", mode)
        artifacts = _make_run(tmp_path)

        result = _exporter(artifacts, tmp_path).export(artifacts)

        assert (result.state, result.exit_code) == (state, exit_code)

    @pytest.mark.parametrize("planned", [["/run/a", "/run/b"], ["/run/a"]], ids=["split", "nested"])
    def test_a_directory_the_sdk_would_not_upload_whole_is_refused_before_anything_is_sent(
        self, monkeypatch: MonkeyPatch, planned: list[str]
    ) -> None:
        api = ModuleType("evalrdl.sdk.api")
        api.RdlError = api.IntakeRefused = Exception
        api.Client = Mock()
        api.upload_plan = lambda path, label=None: [{"dir": d} for d in planned]
        monkeypatch.setitem(sys.modules, "evalrdl", ModuleType("evalrdl"))
        monkeypatch.setitem(sys.modules, "evalrdl.sdk", ModuleType("evalrdl.sdk"))
        monkeypatch.setitem(sys.modules, "evalrdl.sdk.api", api)

        result = _evalrdl_worker.run({"run_dir": "/run"})

        assert (result["state"], result["exit_code"]) == ("failed", 1)
        assert result["detail"]["upload_dirs"] == planned
        api.Client.assert_not_called()

    def test_a_committed_upload_reports_the_run_it_created(self, tmp_path: Path, fake_sdk: dict[str, Any]) -> None:
        artifacts = _make_run(tmp_path)

        result = _exporter(artifacts, tmp_path).export(artifacts)

        assert result.detail == {
            "evalrdl_state": "committed",
            "upload_token": "tok-1",
            "run_id": "run-9",
            "benchmark": "gpqa",
            "n_rollouts": 2,
            "needs_binding": False,
        }

    def test_a_refusal_names_the_stage_and_reason(
        self, tmp_path: Path, fake_sdk: dict[str, Any], monkeypatch: MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_EVALRDL_MODE", "refused")
        artifacts = _make_run(tmp_path)

        result = _exporter(artifacts, tmp_path).export(artifacts)

        assert result.error == "EvalRDL refused the upload at stage 'decode': no gym markers"
        assert (result.detail["evalrdl_state"], result.detail["stage"]) == ("refused", "decode")

    def test_without_waiting_an_accepted_upload_is_the_expected_outcome(
        self, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        artifacts = _make_run(tmp_path)

        result = _exporter(artifacts, tmp_path, wait=False).export(artifacts)

        assert result.state is ExportState.SUCCEEDED, result.error
        assert result.detail["upload_token"] == "tok-1"

    def test_a_committed_upload_that_needs_binding_says_so(
        self, tmp_path: Path, fake_sdk: dict[str, Any], monkeypatch: MonkeyPatch, capfd: pytest.CaptureFixture
    ) -> None:
        monkeypatch.setenv("FAKE_EVALRDL_NEEDS_BINDING", "1")
        artifacts = _make_run(tmp_path)

        result = _exporter(artifacts, tmp_path).export(artifacts)

        assert result.state is ExportState.SUCCEEDED
        assert "needs_binding=true (upload token tok-1)" in capfd.readouterr().err

    def test_a_client_that_is_too_old_names_the_environment_to_rebuild(
        self, tmp_path: Path, fake_sdk: dict[str, Any], monkeypatch: MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_EVALRDL_MODE", "too_old")
        artifacts = _make_run(tmp_path)

        result = _exporter(artifacts, tmp_path).export(artifacts)

        assert result.state is ExportState.FAILED
        assert result.error.startswith(
            "ClientTooOld: client 0.0.1 is older than 0.0.300; run: pip install -U evalrdl."
        )
        assert "delete that directory to rebuild it" in result.error and "+requirement=evalrdl==" in result.error

    def test_a_missing_token_names_the_environment_variables(
        self, tmp_path: Path, fake_sdk: dict[str, Any], monkeypatch: MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_EVALRDL_MODE", "anonymous")
        artifacts = _make_run(tmp_path)

        result = _exporter(artifacts, tmp_path).export(artifacts)

        assert "Set EVALRDL_TOKEN (or GITLAB_TOKEN or GITLAB_PRIVATE_TOKEN)" in result.error

    def test_an_accepted_upload_points_at_its_token(
        self, tmp_path: Path, fake_sdk: dict[str, Any], monkeypatch: MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_EVALRDL_MODE", "accepted")
        artifacts = _make_run(tmp_path)

        result = _exporter(artifacts, tmp_path).export(artifacts)

        assert "no verdict before the timeout" in result.error
        assert result.detail["upload_token"] == "tok-1"


BATCH_SCRIPT = "#!/bin/bash\n#SBATCH --job-name=gpqa\ngym eval run\n"
# What a submitted job's directory uploads, beside `artifacts/`. The last ones are files real jobs have there.
JOB_FILES = {
    "otel/traces.jsonl",
    "model-calls/0-0.capture.jsonl",
    "exports/atif/0-0.json",
    "logs/driver-7.log",
    "eval.exit",
    ".gym_job_chain",
    "job-allocations.jsonl",
    "submission-resolved-config.yaml",
    "harbor-jobs/task-1/run.sh",
}
# Slurm scripts: the job's, a reverify job's, one a repin replaced, and an operator's copies.
JOB_SCRIPTS = {
    "job.sh",
    "reverify-1a2b.sh",
    "job.sh.pre-repin-2026",
    "job.sh.bak",
    "startup-hardening/spooled",
}


@pytest.fixture
def job(tmp_path: Path) -> RunArtifacts:
    """A finished benchmark of a submitted job, with its Slurm scripts."""
    bench_dir = tmp_path / "gym-job-x" / "gpqa"
    (bench_dir / "artifacts").mkdir(parents=True)
    (bench_dir.parent / "gym-job.json").write_text("{}")
    for name in JOB_FILES | JOB_SCRIPTS:
        (bench_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (bench_dir / name).write_text(
            BATCH_SCRIPT if name in JOB_SCRIPTS else "#!/bin/bash\necho a script of a task\n"
        )
    return _make_run(bench_dir / "artifacts")


class TestSubmittedJob:
    """A submitted job's Slurm scripts are owner-only, so everything in its directory but those is uploaded."""

    @staticmethod
    def _uploaded(fake_sdk: dict[str, Any]) -> set[str]:
        return {name for name in _sdk_call(fake_sdk)["tree"] if not name.startswith("artifacts/")}

    def test_a_manual_export_uploads_the_job_without_its_scripts(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        assert _exporter(job, tmp_path).export(job).state is ExportState.SUCCEEDED

        assert self._uploaded(fake_sdk) == JOB_FILES
        call = _sdk_call(fake_sdk)
        assert "artifacts/gpqa_rollouts.jsonl" in call["tree"]
        # The SDK labels a run without a label after its directory.
        assert Path(call["path"]).name == "gpqa"
        assert call["symlinks"] == []

    @pytest.mark.parametrize("manifest", [True, False])
    def test_the_export_in_the_job_uploads_the_job_without_its_scripts(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any], manifest: bool
    ) -> None:
        bench_dir = job.artifacts_dir.parent
        if not manifest:
            # Writing the manifest can fail after the job was queued.
            (bench_dir.parent / "gym-job.json").unlink()
        settings = export_run_settings(
            "evalrdl", {}, benchmark_name="gpqa", gym_job_id="gym-job-x", bench_dir=bench_dir
        )
        assert settings["run_dir"] == str(bench_dir)

        assert _exporter(job, tmp_path, run_dir=settings["run_dir"]).export(job).state is ExportState.SUCCEEDED

        assert self._uploaded(fake_sdk) == JOB_FILES

    def test_no_uploaded_file_is_a_copy_of_the_job_script(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        workdir = tmp_path / "work"
        workdir.mkdir()

        exporter = _exporter(job, tmp_path)  # Its staged files are removed with it.
        payload = exporter.build_payload(job, workdir)

        files = [path for path in Path(payload["run_dir"]).rglob("*") if path.is_file()]
        assert files and not [path for path in files if path.read_text() == BATCH_SCRIPT]

    def test_a_rollouts_path_that_is_not_normalized_uploads_no_script(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        bench_dir = job.artifacts_dir.parent
        roundabout = RunArtifacts(bench_dir / "logs" / ".." / "artifacts" / job.rollouts_jsonl_fpath.name)

        _exporter(roundabout, tmp_path, run_dir=str(bench_dir)).export(roundabout)

        assert self._uploaded(fake_sdk) == JOB_FILES

    def test_files_are_hard_linked_and_the_job_directory_is_left_as_it_was(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        bench_dir = job.artifacts_dir.parent
        before = {path: path.stat().st_mtime_ns for path in bench_dir.rglob("*") if path.is_file()}

        _exporter(job, tmp_path).export(job)

        traces = "otel/traces.jsonl"
        assert _sdk_call(fake_sdk)["tree"][traces] == (bench_dir / traces).stat().st_ino
        assert {path: path.stat().st_mtime_ns for path in bench_dir.rglob("*") if path.is_file()} == before
        assert not list(bench_dir.glob(".gym-export-*"))

    @pytest.mark.skipif(os.geteuid() == 0, reason="root ignores the modes")
    def test_a_read_only_results_directory_keeps_its_modes(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        # Removing the staged files must not go through the read-only modes: they are the run's own files.
        directory = job.artifacts_dir / "workspace"
        directory.mkdir()
        (directory / "answer.txt").write_text("42")
        (directory / "answer.txt").chmod(0o444)
        directory.chmod(0o555)
        try:
            assert _exporter(job, tmp_path).export(job).state is ExportState.SUCCEEDED

            assert "artifacts/workspace/answer.txt" in _sdk_call(fake_sdk)["tree"]
            assert [oct(path.stat().st_mode & 0o777) for path in (directory, directory / "answer.txt")] == [
                "0o555",
                "0o444",
            ]
            assert not list(job.artifacts_dir.parent.glob(".gym-export-*"))
        finally:
            directory.chmod(0o755)

    def test_links_stay_links_and_special_files_are_left_out(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        # A link is uploaded as a link, so one to the job script does not carry its content.
        logs = job.artifacts_dir.parent / "logs"
        (logs / "script").symlink_to("../job.sh")
        os.mkfifo(logs / "pipe")
        workdir = tmp_path / "work"
        workdir.mkdir()

        exporter = _exporter(job, tmp_path)  # Its staged files are removed with it.
        staged = Path(exporter.build_payload(job, workdir)["run_dir"])

        assert os.readlink(staged / "logs" / "script") == "../job.sh"
        assert not (staged / "logs" / "script").exists()
        assert not os.path.lexists(staged / "logs" / "pipe")

    @pytest.mark.parametrize("rollouts_dir", ["reverification/1a2b", "."])
    def test_scripts_are_left_out_wherever_the_rollouts_are(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any], rollouts_dir: str
    ) -> None:
        # A reverify job writes its rollouts beside `artifacts/`, not in it.
        bench_dir = job.artifacts_dir.parent
        (bench_dir / rollouts_dir).mkdir(parents=True, exist_ok=True)
        other = _make_run(bench_dir / rollouts_dir)

        _exporter(other, tmp_path, run_dir=str(bench_dir)).export(other)

        assert not JOB_SCRIPTS & set(_sdk_call(fake_sdk)["tree"])

    def test_a_copied_job_without_its_script_or_manifest_leaves_out_the_other_scripts(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        bench_dir = job.artifacts_dir.parent
        (bench_dir / "job.sh").unlink()
        (bench_dir.parent / "gym-job.json").unlink()

        _exporter(job, tmp_path, run_dir=str(bench_dir)).export(job)

        assert self._uploaded(fake_sdk) == JOB_FILES

    @pytest.mark.parametrize("name", ["artifacts", "model-calls"])
    def test_a_benchmark_named_like_an_output_directory_uploads_no_script(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any], name: str
    ) -> None:
        bench_dir = job.artifacts_dir.parent.rename(job.artifacts_dir.parent.with_name(name))
        renamed = RunArtifacts(bench_dir / "artifacts" / job.rollouts_jsonl_fpath.name)

        _exporter(renamed, tmp_path).export(renamed)

        assert self._uploaded(fake_sdk) == JOB_FILES

    def test_a_manifest_alone_still_protects_script_copies(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        bench_dir = job.artifacts_dir.parent
        (bench_dir / "job.sh").unlink()
        removed = {"logs/driver-7.log", ".gym_job_chain", "job-allocations.jsonl"}
        for name in removed:
            (bench_dir / name).unlink()
        (bench_dir / "logs").rmdir()

        assert _exporter(job, tmp_path).export(job).state is ExportState.SUCCEEDED

        assert self._uploaded(fake_sdk) == JOB_FILES - removed

    def test_a_run_dir_above_the_benchmark_cannot_upload_the_submission(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        submission = job.artifacts_dir.parent.parent
        (submission / "resolved-config.yaml").write_text("private submission settings")

        result = _exporter(job, tmp_path, run_dir=str(submission)).export(job)

        assert result.state is ExportState.FAILED
        assert not fake_sdk["log"].exists()

    @pytest.mark.parametrize("missing", [".gym_job_chain", "job-allocations.jsonl"])
    def test_a_copied_job_with_only_a_nested_script_uploads_no_script(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any], missing: str
    ) -> None:
        bench_dir = job.artifacts_dir.parent
        (bench_dir.parent / "gym-job.json").unlink()
        (bench_dir / missing).unlink()
        for name in JOB_SCRIPTS - {"startup-hardening/spooled"}:
            (bench_dir / name).unlink()
        (bench_dir / "old" / "artifacts").mkdir(parents=True)
        (bench_dir / "old" / "artifacts" / "job.sh").write_text(BATCH_SCRIPT)

        _exporter(job, tmp_path, run_dir=str(bench_dir)).export(job)

        assert self._uploaded(fake_sdk) == JOB_FILES - {missing}

    @pytest.mark.parametrize("name", ["answer.sh", "job.sh", "task-1/submit.sh"])
    def test_a_local_run_keeps_the_scripts_its_tasks_produced(
        self, tmp_path: Path, fake_sdk: dict[str, Any], name: str
    ) -> None:
        results = tmp_path / "results"
        (results / name).parent.mkdir(parents=True)
        (results / name).write_text(BATCH_SCRIPT)
        artifacts = _make_run(results)

        _exporter(artifacts, tmp_path).export(artifacts)

        call = _sdk_call(fake_sdk)
        assert call["path"] == str(results)
        assert name in call["tree"]

    @pytest.mark.parametrize("rollouts_dir", [".", "artifacts"])
    @pytest.mark.parametrize("scripts", [("answer.sh",), ("answer.sh", "job.sh")])
    def test_local_artifacts_and_logs_do_not_hide_task_scripts(
        self, tmp_path: Path, fake_sdk: dict[str, Any], rollouts_dir: str, scripts: tuple[str, ...]
    ) -> None:
        results = tmp_path / "results"
        (results / "artifacts").mkdir(parents=True)
        (results / "logs").mkdir()
        for name in scripts:
            (results / name).write_text(BATCH_SCRIPT)
        artifacts = _make_run(results / rollouts_dir)

        override = str(results) if rollouts_dir == "artifacts" else None
        result = _exporter(artifacts, tmp_path, run_dir=override).export(artifacts)

        assert result.state is ExportState.SUCCEEDED
        assert _sdk_call(fake_sdk)["path"] == str(results)
        assert set(scripts) <= _sdk_call(fake_sdk)["tree"].keys()

    def test_a_local_job_script_does_not_expand_the_default_upload(
        self, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        (tmp_path / "logs").mkdir()
        (tmp_path / "artifacts").mkdir()
        (tmp_path / "job.sh").write_text(BATCH_SCRIPT)
        (tmp_path / "unrelated.txt").write_text("outside the run")
        artifacts = _make_run(tmp_path / "artifacts")

        result = _exporter(artifacts, tmp_path).export(artifacts)

        assert result.state is ExportState.SUCCEEDED
        assert _sdk_call(fake_sdk)["path"] == str(artifacts.artifacts_dir)
        assert "unrelated.txt" not in _sdk_call(fake_sdk)["tree"]

    @pytest.mark.parametrize("script", ["job.sh", "logs/spooled"])
    def test_a_gym_script_without_a_manifest_stays_out_of_the_upload(
        self, tmp_path: Path, fake_sdk: dict[str, Any], script: str
    ) -> None:
        results = tmp_path / "copy"
        (results / "artifacts").mkdir(parents=True)
        (results / "logs").mkdir()
        (results / script).write_text(
            "#!/bin/bash\n#SBATCH --job-name=gym-gpqa\n#SBATCH --account=test\n#SBATCH --chdir=/run/gpqa\n"
        )
        (results / "logs/driver.log").write_text("log")
        if script != "job.sh":
            (results / "answer.sh").write_text(BATCH_SCRIPT)
        artifacts = _make_run(results / "artifacts")

        override = None if script == "job.sh" else str(results)
        result = _exporter(artifacts, tmp_path, run_dir=override).export(artifacts)

        assert result.state is ExportState.SUCCEEDED
        tree = _sdk_call(fake_sdk)["tree"]
        assert script not in tree
        assert "logs/driver.log" in tree
        if script != "job.sh":
            assert "answer.sh" in tree

    def test_a_directory_without_scripts_is_uploaded_itself(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        # Not a copy of it: the SDK resumes an interrupted upload by its path.
        (job.artifacts_dir / "answer.sh").write_text(BATCH_SCRIPT)

        _exporter(job, tmp_path, run_dir=str(job.artifacts_dir)).export(job)

        assert _sdk_call(fake_sdk)["path"] == str(job.artifacts_dir)

    def test_a_script_a_task_produced_is_part_of_the_results(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        (job.artifacts_dir / "answer.sh").write_text("#!/bin/bash\n#SBATCH --nodes=1\n")

        _exporter(job, tmp_path).export(job)

        assert "artifacts/answer.sh" in _sdk_call(fake_sdk)["tree"]

    def test_an_export_ended_at_the_time_limit_removes_its_working_directory(
        self, job: RunArtifacts, tmp_path: Path
    ) -> None:
        bench_dir, uploading = job.artifacts_dir.parent, tmp_path / "uploading"
        worker = tmp_path / "worker.py"
        worker.write_text(
            f"import pathlib, time\ndef run(payload):\n    pathlib.Path({str(uploading)!r}).touch()\n    time.sleep(60)\n"
        )
        step = f"""
import sys
from pathlib import Path
import nemo_gym.artifacts.exporters.isolated as isolated
from nemo_gym.artifacts.exporters.evalrdl import EvalRDLExporter
from nemo_gym.orchestration import export_step
isolated.ensure_exporter_environment = lambda *args: Path(sys.executable)
EvalRDLExporter.worker_fpath = Path({str(worker)!r})
export_step.main()
"""
        result = bench_dir / "exports" / "evalrdl.result.json"
        settings = {
            "rollouts_jsonl_fpath": job.rollouts_jsonl_fpath,
            "result_json_fpath": result,
            "run_dir": bench_dir,
            "uv_venv_dir": tmp_path / "v",
        }
        arguments = [f"+{key}={value}" for key, value in settings.items()]
        process = subprocess.Popen([sys.executable, "-c", step, "evalrdl", *arguments], cwd=tmp_path)
        try:
            deadline = time.monotonic() + 60
            while not uploading.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.1)
            assert list(bench_dir.glob(".gym-export-*"))
            process.terminate()
            assert process.wait(timeout=30) == 128 + signal.SIGTERM
        finally:
            process.kill()

        assert not list(bench_dir.glob(".gym-export-*"))
        assert json.loads(result.read_text()) == {"state": "running"}
        assert {name for name in JOB_FILES if not (bench_dir / name).is_file()} == set()

    def test_what_a_killed_export_left_behind_is_not_uploaded(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any]
    ) -> None:
        stale = job.artifacts_dir.parent / ".gym-export-evalrdl-abc" / "run" / "gpqa"
        stale.mkdir(parents=True)
        (stale / "rollouts.jsonl").write_text("{}")

        _exporter(job, tmp_path).export(job)

        assert self._uploaded(fake_sdk) == JOB_FILES

    def test_files_that_cannot_be_linked_are_copied(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any], monkeypatch: MonkeyPatch
    ) -> None:
        def refuse(*args: Any, **kwargs: Any) -> None:
            raise PermissionError("not the owner")

        monkeypatch.setattr("nemo_gym.artifacts.exporters.evalrdl.os.link", refuse)

        assert _exporter(job, tmp_path).export(job).state is ExportState.SUCCEEDED

        assert self._uploaded(fake_sdk) == JOB_FILES

    @pytest.mark.skipif(os.geteuid() == 0, reason="root can read and write everything")
    def test_another_accounts_read_only_job_is_uploaded_without_what_it_cannot_read(
        self, job: RunArtifacts, tmp_path: Path, fake_sdk: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        bench_dir = job.artifacts_dir.parent
        (bench_dir / "logs" / "driver-7.log").chmod(0)
        for name in JOB_SCRIPTS - {"startup-hardening/spooled"}:
            (bench_dir / name).chmod(0)
        bench_dir.chmod(0o555)
        try:
            assert _exporter(job, tmp_path).export(job).state is ExportState.SUCCEEDED
        finally:
            bench_dir.chmod(0o755)

        assert self._uploaded(fake_sdk) == JOB_FILES - {"logs/driver-7.log"}
        assert str(bench_dir / "logs" / "driver-7.log") in caplog.text

    def test_files_that_cannot_be_collected_fail_the_export(
        self, job: RunArtifacts, tmp_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        def full(*args: Any, **kwargs: Any) -> None:
            raise OSError("No space left on device")

        monkeypatch.setattr("nemo_gym.artifacts.exporters.evalrdl.os.link", full)
        monkeypatch.setattr("nemo_gym.artifacts.exporters.evalrdl.shutil.copy2", full)

        result = _exporter(job, tmp_path).export(job)

        assert result.state is ExportState.FAILED
        assert "Could not collect the files" in result.error and "No space left" in result.error


@pytest.mark.with_evalrdl_sdk
def test_the_real_sdk_still_has_the_interface_the_worker_calls(tmp_path: Path) -> None:
    """Installs the real SDK into the exporter environment and checks the names and arguments the worker uses.

    It uploads nothing and needs no token. The package index that serves the SDK comes from your own uv
    configuration (for example `UV_EXTRA_INDEX_URL`), never from this repository. Run it with
    `pytest --with_evalrdl_sdk`.
    """
    python = ensure_exporter_environment(
        tmp_path, "evalrdl", (EvalRDLExportConfig.model_fields["requirement"].default,)
    )
    check = """
import inspect
from pathlib import Path
from evalrdl.sdk.api import Client, IntakeRefused, RdlError, upload_plan
upload = inspect.signature(Client(url="stg", token=False).uploads.upload)
wanted = {"label", "tags", "meta", "parallel", "wait", "timeout"}
missing = wanted - set(upload.parameters)
assert not missing, f"upload() no longer takes {missing}"
assert issubclass(IntakeRefused, RdlError)
assert [unit["dir"] for unit in upload_plan(".")] == [str(Path(".").resolve())]
"""
    completed = subprocess.run([str(python), "-c", check], capture_output=True, text=True, check=False, cwd=tmp_path)

    assert completed.returncode == 0, completed.stderr
