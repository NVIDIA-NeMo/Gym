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
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from pytest import MonkeyPatch

from nemo_gym.orchestration.api import SubmitConfig
from nemo_gym.orchestration.executors.base import BaseExecutor
from nemo_gym.orchestration.jobs import (
    MANIFEST_NAME,
    RESOLVED_CONFIG_NAME,
    SCHEMA_VERSION,
    BenchmarkInfo,
    BenchmarkJob,
    Failure,
    FailureCategory,
    JobInfo,
    JobRef,
    JobState,
    JobStatus,
    LogSource,
    ObservedStatus,
    SubmissionRecord,
    SubmissionStatus,
    benchmark_artifact_dirs,
    deferred_references_in_record,
    deferred_references_in_submit_config,
    list_submissions,
    local_index_dir,
    mask_record_credentials,
    masked_record_paths,
    new_gym_job_id,
    restore_record_credentials,
)


NOW = datetime(2026, 9, 9, 10, 2, 3, tzinfo=timezone.utc)


def _record(**overrides) -> SubmissionRecord:
    defaults = dict(
        gym_job_id="gym-job-20260909T100203Z-abc123",
        gym_version="0.6.0",
        submitted_at="2026-09-09T10:02:03Z",
        run_dir="/jobs/gym-job-20260909T100203Z-abc123",
        cluster="cluster",
        executor="slurm",
        hostname="login-01",
        submitted_by="wprazuch",
        benchmarks=[
            BenchmarkJob(
                benchmark="gsm8k",
                job_id="12345",
                job_dir="/jobs/gym-job-20260909T100203Z-abc123/gsm8k",
            )
        ],
    )
    return SubmissionRecord(**{**defaults, **overrides})


def _submit_config(tmp_path) -> SubmitConfig:
    return SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {"hsg": {"type": "slurm", "account": "my-account", "hostname": None}},
            "driver": {"container": "gym:latest", "benchmarks": {"gsm8k": {}}},
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )


def test_record_round_trips_through_json():
    record = _record()
    restored = SubmissionRecord.load(json.loads(record.model_dump_json()))
    assert restored == record


def test_record_defaults_to_current_schema_version():
    assert _record().schema_version == SCHEMA_VERSION


def test_load_record_accepts_an_older_record_after_an_upgrade():
    """The upgrade path: a record written by an older Gym must stay readable.

    Simulated the way it really happens -- the payload predates a field, so the
    key is simply absent and the model's default fills it. Refusing this is what
    would strand every job already on disk the moment nemo-gym is upgraded.
    """
    payload = json.loads(_record().dumps())
    payload["schema_version"] = SCHEMA_VERSION - 1
    payload.pop("hostname")

    record = SubmissionRecord.load(payload)

    assert record.schema_version == SCHEMA_VERSION - 1
    assert record.hostname is None


def test_load_record_rejects_a_payload_with_no_version():
    payload = json.loads(_record().dumps())
    del payload["schema_version"]
    with pytest.raises(ValueError, match="no usable schema_version"):
        SubmissionRecord.load(payload)


def test_load_record_refuses_a_newer_schema_version():
    payload = json.loads(_record().model_dump_json())
    payload["schema_version"] = SCHEMA_VERSION + 1
    with pytest.raises(ValueError, match="written by a newer nemo-gym"):
        SubmissionRecord.load(payload)


def test_gym_job_id_embeds_the_utc_timestamp():
    assert new_gym_job_id(NOW).startswith("gym-job-20260909T100203Z-")


def test_gym_job_ids_minted_in_the_same_second_differ():
    assert new_gym_job_id(NOW) != new_gym_job_id(NOW)


def test_local_index_dir_honours_xdg_cache_home(tmp_path, monkeypatch: MonkeyPatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert local_index_dir() == tmp_path / "nemo-gym" / "jobs"


def test_local_index_dir_falls_back_to_home_cache(tmp_path, monkeypatch: MonkeyPatch):
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert local_index_dir() == tmp_path / ".cache" / "nemo-gym" / "jobs"


def test_write_local_index_writes_the_record(tmp_path, monkeypatch: MonkeyPatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    record = _record()

    path = record.write_local_index()

    assert path == tmp_path / "nemo-gym" / "jobs" / f"{record.gym_job_id}.json"
    assert SubmissionRecord.load(json.loads(path.read_text())) == record


def test_write_local_index_returns_none_when_it_cannot_write(tmp_path, monkeypatch: MonkeyPatch, capsys):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    def boom(*_args, **_kwargs):
        raise OSError("read-only file system")

    monkeypatch.setattr(Path, "mkdir", boom)

    assert _record().write_local_index() is None
    assert "read-only file system" in capsys.readouterr().err


def test_write_local_index_writes_exactly_what_dumps_produces(tmp_path, monkeypatch: MonkeyPatch):
    # The local index and the remote manifest must be byte-identical; both go
    # through dumps(), and this is what holds that true.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    record = _record()

    path = record.write_local_index()

    assert path.read_text() == record.dumps()


def test_executor_metadata_carries_whatever_an_executor_needs():
    """The record cannot grow a field per executor, so anything one needs that
    the shared fields cannot express goes here -- a k8s namespace, say. It round
    trips like any other field and defaults to empty for executors with nothing
    to add."""
    assert _record().executor_metadata == {}

    record = _record()
    record.executor_metadata = {"namespace": "frontier-eval", "context": "prod"}

    assert SubmissionRecord.load(json.loads(record.dumps())).executor_metadata == {
        "namespace": "frontier-eval",
        "context": "prod",
    }


def test_persist_writes_the_local_index_even_when_the_manifest_fails(tmp_path, monkeypatch: MonkeyPatch):
    """The ordering is the whole point of persist() living in the base class.

    The index is written before the manifest precisely so that a failed manifest
    write still leaves a parseable record behind -- the by-hand recovery the
    error message asks for has to have something to recover from.
    """
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    class _Executor(BaseExecutor):
        def run(self, config, *, dry_run: bool = False):  # pragma: no cover - unused
            raise NotImplementedError

        def resubmit(self, record, benchmark):  # pragma: no cover - unused
            raise NotImplementedError

    def _explode(path, text, **_):
        raise OSError("remote is read-only")

    record = _record()
    with pytest.raises(RuntimeError, match="Record these by hand"):
        _Executor().persist(record, _submit_config(tmp_path), _explode)

    index = tmp_path / "nemo-gym" / "jobs" / f"{record.gym_job_id}.json"
    assert SubmissionRecord.load(json.loads(index.read_text())) == record


def test_persist_names_the_queued_jobs_when_the_manifest_fails(tmp_path, monkeypatch: MonkeyPatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    class _Executor(BaseExecutor):
        def run(self, config, *, dry_run: bool = False):  # pragma: no cover - unused
            raise NotImplementedError

        def resubmit(self, record, benchmark):  # pragma: no cover - unused
            raise NotImplementedError

    record = _record()
    with pytest.raises(RuntimeError, match=r"Already queued: .*gsm8k=12345"):
        _Executor().persist(
            record, _submit_config(tmp_path), lambda path, text, **_: (_ for _ in ()).throw(OSError("nope"))
        )


def test_persist_writes_the_resolved_config_next_to_the_manifest(tmp_path, monkeypatch: MonkeyPatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    class _Executor(BaseExecutor):
        def run(self, config, *, dry_run: bool = False):  # pragma: no cover - unused
            raise NotImplementedError

        def resubmit(self, record, benchmark):  # pragma: no cover - unused
            raise NotImplementedError

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    record = _record(run_dir=str(run_dir))
    written: dict[Path, str] = {}

    _Executor().persist(record, _submit_config(tmp_path), lambda path, text, **_: written.__setitem__(path, text))

    resolved = yaml.safe_load(written[run_dir / RESOLVED_CONFIG_NAME])
    assert resolved["job"]["output_path"] == str(tmp_path / "jobs")


def test_jobs_module_is_executor_agnostic():
    """`jobs.py` must not drag any executor into a reader's import path.

    A reader that only wants to parse a record -- EFB's collect, `gym eval
    status` -- should not end up importing Slurm, SSH and the sbatch templates.
    Checked in a SUBPROCESS on purpose: this test module imports executors
    itself, so asserting against the already-loaded sys.modules here would pass
    no matter what jobs.py does.
    """
    probe = (
        "import sys;"
        "import nemo_gym.orchestration.jobs;"
        "leaked = sorted(m for m in sys.modules if 'orchestration.executors' in m);"
        "print(','.join(leaked))"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)

    assert result.stdout.strip() == "", f"jobs.py pulled in executor modules: {result.stdout.strip()}"


def test_submission_record_executor_is_not_closed_over_todays_executors():
    """A future k8s or local executor must be able to write a record without
    editing this schema, so `executor` is an open str rather than an enum of the
    executors that exist today."""
    record = SubmissionRecord(
        gym_job_id="gym-job-20260101T000000Z-abc123",
        gym_version="0.0.0",
        submitted_at="2026-01-01T00:00:00Z",
        run_dir="/runs/gym-job-20260101T000000Z-abc123",
        cluster="some-cluster",
        executor="kubernetes",
        submitted_by="someone",
        benchmarks=[],
    )
    assert record.executor == "kubernetes"
    assert SubmissionRecord.load(json.loads(record.dumps())) == record


def test_a_record_written_before_gym_commit_still_loads():
    """Added with a default, as the module docstring requires of a same-version change."""
    old = json.loads(_record().dumps())
    del old["gym_commit"]

    record = SubmissionRecord.load(old)

    assert record.gym_commit is None
    assert record.schema_version == SCHEMA_VERSION


def test_legacy_record_environment_remains_unknown():
    record = _record()
    assert record.environment is None
    assert "environment" not in json.loads(record.dumps())
    restored = SubmissionRecord.load(json.loads(record.dumps()))
    assert restored.environment is None


def test_submission_environment_records_names_not_values_and_preserves_updates(tmp_path, monkeypatch):
    from nemo_gym.orchestration.jobs import SubmissionEnvironment

    monkeypatch.setenv("SOURCE_KEY", "private-test-value")
    raw = _submit_config(tmp_path).model_dump(mode="json")
    raw["driver"]["env"] = {
        "DEST_KEY": "host:SOURCE_KEY",
        "RUNTIME_ONLY": "runtime:WORKER_KEY",
        "LITERAL": "lit:host:NOT_A_REFERENCE",
    }
    config = SubmitConfig.model_validate(raw)
    observation = BaseExecutor.submission_environment(
        config, required_env=["FORWARDED_KEY"], forwarded_env=["FORWARDED_KEY", "FORWARDED_KEY"]
    )
    assert observation.required_env == ["FORWARDED_KEY", "SOURCE_KEY"]
    assert observation.forwarded_env == ["FORWARDED_KEY"]
    assert observation.telemetry.enabled is True  # actual resolved config default, not a legacy inference
    assert observation.telemetry.token_env == "OTEL_TOKEN"
    assert "private-test-value" not in observation.model_dump_json()
    assert "NOT_A_REFERENCE" not in observation.model_dump_json() and "WORKER_KEY" not in observation.model_dump_json()
    record = _record(environment=observation)
    updated = record.with_benchmark(record.benchmarks[0].model_copy(update={"job_id": "new-job"}))
    assert SubmissionRecord.load(json.loads(updated.dumps())).environment == observation
    for bad in (
        {"required_env": ["BAD=VALUE"], "forwarded_env": [], "telemetry": observation.telemetry},
        {"required_env": [], "forwarded_env": [], "telemetry": {"token_env": "TOKEN"}},
        {"required_env": [], "forwarded_env": [], "telemetry": observation.telemetry, "values": {"TOKEN": "x"}},
    ):
        with pytest.raises(ValueError):
            SubmissionEnvironment.model_validate(bad)


def test_persist_record_keeps_initial_environment_observation(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    observation = BaseExecutor.submission_environment(_submit_config(tmp_path), required_env=[], forwarded_env=[])
    record = _record(environment=observation, run_dir=str(tmp_path / "run"))

    class Executor(BaseExecutor):
        def run(self, config, *, dry_run=False):
            raise NotImplementedError

        def resubmit(self, record, benchmark):
            raise NotImplementedError

    written = {}
    updated = record.with_benchmark(record.benchmarks[0].model_copy(update={"job_id": "successor"}))
    Executor().persist_record(updated, lambda path, text: written.__setitem__(path, text))
    assert SubmissionRecord.load(json.loads(next(iter(written.values())))).environment == observation
    index = tmp_path / "cache/nemo-gym/jobs" / (record.gym_job_id + ".json")
    assert SubmissionRecord.load(json.loads(index.read_text())).environment == observation


def test_submission_environment_includes_nested_service_host_references(tmp_path, monkeypatch):
    for name in ("ROUTER_KEY", "PREFILL_KEY", "DECODE_KEY"):
        monkeypatch.setenv(name, "private-nested-test-value")
    raw = _submit_config(tmp_path).model_dump(mode="json")
    raw["services"] = {
        "policy": {
            "type": "vllm_pd",
            "container": "test/image",
            "model": "test/model",
            "env": {"API_KEY": "host:ROUTER_KEY"},
            "prefill": {"env": {"API_KEY": "host:PREFILL_KEY"}},
            "decode": {"env": {"API_KEY": "host:DECODE_KEY"}},
        }
    }
    raw["compute"]["hsg"]["node_pools"] = {
        name: {"partition": "test", "gpus_per_node": 1} for name in ("prefill", "decode")
    }
    for name in ("prefill", "decode"):
        raw["services"]["policy"][name]["node_pool"] = name
    config = SubmitConfig.model_validate(raw)
    observation = BaseExecutor.submission_environment(config, required_env=[], forwarded_env=[])
    assert observation.required_env == ["DECODE_KEY", "PREFILL_KEY", "ROUTER_KEY"]
    assert observation.forwarded_env == []
    assert "private-nested-test-value" not in observation.model_dump_json()


def test_benchmark_artifact_dirs_resolves_a_job_id_and_a_run_directory(tmp_path: Path, monkeypatch: MonkeyPatch):
    monkeypatch.setattr("nemo_gym.orchestration.jobs.local_index_dir", lambda: tmp_path)
    record = _record()
    (tmp_path / f"{record.gym_job_id}.json").write_text(record.dumps())
    expected = {"gsm8k": Path("/jobs/gym-job-20260909T100203Z-abc123/gsm8k/artifacts")}

    assert benchmark_artifact_dirs(record.gym_job_id) == expected

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / MANIFEST_NAME).write_text(record.dumps())
    assert benchmark_artifact_dirs(str(run_dir)) == expected


def test_benchmark_artifact_dirs_is_none_without_a_record(tmp_path: Path, monkeypatch: MonkeyPatch):
    monkeypatch.setattr("nemo_gym.orchestration.jobs.local_index_dir", lambda: tmp_path)
    (tmp_path / "run").mkdir()

    assert benchmark_artifact_dirs("gym-job-unknown") is None
    assert benchmark_artifact_dirs(str(tmp_path / "run")) is None


# --- Log sources and the status types ------------------------------------------------------------------------


def _with_log_sources(record: SubmissionRecord) -> SubmissionRecord:
    sources = [
        LogSource(name="driver", kind="driver", location="logs/driver-{job_id}.log"),
        LogSource(name="vllm", kind="service", instance="node-1", location="logs/vllm-{job_id}.log"),
    ]
    benchmarks = [b.model_copy(update={"log_sources": sources}) for b in record.benchmarks]
    return record.model_copy(update={"benchmarks": benchmarks})


def test_log_sources_survive_the_manifest_bytes():
    record = _with_log_sources(_record())

    restored = SubmissionRecord.load(json.loads(record.dumps()))

    assert restored == record
    assert restored.benchmarks[0].log_sources[1].instance == "node-1"


def test_a_record_written_before_log_sources_existed_still_loads_with_none():
    payload = json.loads(_with_log_sources(_record()).dumps())
    for benchmark in payload["benchmarks"]:
        del benchmark["log_sources"]

    restored = SubmissionRecord.load(payload)

    assert restored.schema_version == SCHEMA_VERSION
    assert [b.log_sources for b in restored.benchmarks] == [[]]
    assert restored.benchmarks[0].job_id == "12345"


def test_a_log_source_is_either_the_driver_or_a_service():
    with pytest.raises(ValueError):
        LogSource(name="x", kind="sidecar", location="logs/x-{job_id}.log")


def test_a_log_source_is_not_split_by_instance_unless_it_says_so():
    assert LogSource(name="vllm", kind="service", location="logs/vllm-{job_id}.log").instance is None


def test_a_job_ref_is_keyed_by_the_submission_and_the_benchmark():
    record = _record()

    ref = JobRef(record, record.benchmarks[0])

    assert ref.key == ("gym-job-20260909T100203Z-abc123", "gsm8k")


def test_a_submission_status_survives_json_with_enum_keyed_counts():
    status = SubmissionStatus(
        record=_record(),
        jobs=[
            JobStatus(
                benchmark="gsm8k",
                state=JobState.FAILED,
                job_id="12346",
                detail="FAILED",
                exit_code=1,
                failure=Failure(
                    category=FailureCategory.INCOMPLETE,
                    message="Chain stopped at the walltime cap",
                    source="job directory",
                    logs="gym job logs gym-job-x gsm8k --tail 100",
                ),
            )
        ],
        state=JobState.FAILED,
        counts={JobState.FAILED: 1},
    )

    restored = SubmissionStatus.model_validate_json(status.model_dump_json())

    assert restored == status
    assert restored.counts[JobState.FAILED] == 1
    assert restored.jobs[0].failure.category is FailureCategory.INCOMPLETE


def test_observed_statuses_do_not_share_their_state_files():
    first = ObservedStatus(state=JobState.RUNNING)
    first.files[".gym_chain_incomplete"] = "stopped"

    assert ObservedStatus(state=JobState.RUNNING).files == {}


def _log_source() -> LogSource:
    return LogSource(name="driver", kind="driver", location="logs/driver-{job_id}.log")


def test_a_job_info_says_why_the_config_is_missing_and_survives_json():
    info = JobInfo(
        record=_with_log_sources(_record()),
        benchmarks=[
            BenchmarkInfo(
                benchmark="gsm8k",
                job_dir="/jobs/x/gsm8k",
                job_ids=["12345", "12400"],
                log_sources=[_log_source()],
            )
        ],
        config_unavailable="the run directory is not readable",
    )

    restored = JobInfo.model_validate_json(info.model_dump_json())

    assert restored == info
    assert restored.config is None
    assert restored.benchmarks[0].job_ids == ["12345", "12400"]


def test_observed_statuses_do_not_share_their_job_ids():
    first = ObservedStatus(state=JobState.RUNNING)
    first.job_ids.append("12345")

    assert ObservedStatus(state=JobState.RUNNING).job_ids == []


# --- The local index -----------------------------------------------------------------------------------------


@pytest.fixture
def index(tmp_path: Path, monkeypatch: MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return local_index_dir()


def _indexed(gym_job_id: str, submitted_at: str) -> SubmissionRecord:
    record = _record(gym_job_id=gym_job_id, submitted_at=submitted_at)
    record.write_local_index()
    return record


def test_the_index_lists_the_newest_submissions_first_and_at_most_the_limit(index):
    for gym_job_id, submitted_at in [
        ("b", "2026-10-02T00:00:00Z"),
        ("c", "2026-10-03T00:00:00Z"),
        ("a", "2026-10-01T00:00:00Z"),
    ]:
        _indexed(gym_job_id, submitted_at)

    assert [r.gym_job_id for r in list_submissions()] == ["c", "b", "a"]
    assert [r.gym_job_id for r in list_submissions(limit=2)] == ["c", "b"]


def test_a_machine_that_never_submitted_has_an_empty_index(index):
    assert not index.exists()
    assert list_submissions() == []


def test_a_file_that_is_not_a_readable_record_is_skipped_with_a_warning_and_the_rest_still_list(index, caplog):
    _indexed("good", "2026-10-01T00:00:00Z")
    (index / "broken.json").write_text("{not json")
    (index / "from-the-future.json").write_text(json.dumps({**json.loads(_record().dumps()), "schema_version": 99}))

    with caplog.at_level(logging.WARNING, logger="nemo_gym.orchestration.jobs"):
        listed = list_submissions()

    assert [r.gym_job_id for r in listed] == ["good"]
    assert "broken.json" in caplog.text and "from-the-future.json" in caplog.text


@pytest.mark.parametrize("payload", ["[]", "null", '"not a record"', "123"])
def test_valid_json_that_is_not_a_record_is_skipped_with_a_warning(index, caplog, payload):
    _indexed("good", "2026-10-01T00:00:00Z")
    (index / "odd.json").write_text(payload)

    with caplog.at_level(logging.WARNING, logger="nemo_gym.orchestration.jobs"):
        assert [r.gym_job_id for r in list_submissions()] == ["good"]
        assert [r.gym_job_id for r in list_submissions(limit=1)] == ["good"]

    assert "odd.json" in caplog.text


def test_persist_includes_safe_submission_provenance(tmp_path, monkeypatch):
    from nemo_gym.orchestration import jobs
    from nemo_gym.package_info import __version__

    class _Executor(BaseExecutor):
        def run(self, config, *, dry_run: bool = False):
            raise NotImplementedError

        def resubmit(self, record, benchmark):
            raise NotImplementedError

    monkeypatch.setattr(jobs, "local_index_dir", lambda: tmp_path / "index")
    config = _submit_config(tmp_path)
    config.driver.benchmarks["gsm8k"].run.update({"policy_model_name": "policy", "policy_api_key": "secret"})
    record = _record()
    written = {}
    _Executor().persist(record, config, lambda path, text, **_: written.__setitem__(path, text))
    loaded = jobs.SubmissionRecord.load(json.loads(written[Path(record.run_dir) / jobs.MANIFEST_NAME]))
    assert loaded.provenance["gym_version"] == __version__
    assert loaded.provenance["materialized_inputs_sha256"] is None
    assert loaded.provenance["models"] == {"driver.benchmarks.gsm8k.run": {"policy_model_name": "policy"}}
    assert "secret" not in json.dumps(loaded.provenance)
    # The resolved config is stored once, beside the manifest, not again inside the record.
    assert "resolved_config" not in loaded.provenance
    assert (
        json.loads((tmp_path / "index" / f"{record.gym_job_id}.json").read_text())["provenance"] == loaded.provenance
    )


def test_old_submission_record_defaults_provenance() -> None:
    payload = _record().model_dump(exclude={"provenance"})
    assert SubmissionRecord.load(payload).provenance == {}


def test_review_provenance_error_does_not_lose_a_queued_submission(tmp_path, monkeypatch, caplog):
    from nemo_gym.orchestration import jobs

    class Executor(BaseExecutor):
        def run(self, config, *, dry_run=False):
            raise NotImplementedError

        def resubmit(self, record, benchmark):
            raise NotImplementedError

    def broken(*args, **kwargs):
        raise ValueError("secret")

    monkeypatch.setattr("nemo_gym.rollouts.provenance.build_provenance", broken)
    monkeypatch.setattr(jobs, "local_index_dir", lambda: tmp_path / "index")
    record = _record()
    written = {}
    Executor().persist(record, _submit_config(tmp_path), lambda path, text, **_: written.__setitem__(path, text))
    assert json.loads((tmp_path / "index" / f"{record.gym_job_id}.json").read_text())["provenance"] == {}
    assert json.loads(written[Path(record.run_dir) / jobs.MANIFEST_NAME])["provenance"] == {}
    assert "ValueError" in caplog.text
    assert "secret" not in caplog.text


def test_masking_a_record_keeps_names_readable_and_masks_inside_secret_mappings():
    harbor = {"environment_servers": {"harbor": {"secrets": {"JUDGE_AUTH": "judge-value"}}}}
    record = {
        "services": {"api_key_proxy": {"env": {"MODE": "lit:fast"}}},
        "compute": {
            "token": {"account": "acct", "walltime": "04:00:00", "node_pools": {"secret": {"partition": "p"}}}
        },
        "driver": {
            "env": {"HF_TOKEN": "lit:hf-value", "INFERENCE_API_KEY": "host:INFERENCE_API_KEY"},
            "benchmarks": {
                "secret_qa": {
                    "run": {
                        "judge.api_keys": ["sk-value", "${oc.env:JUDGE_API_KEY}"],
                        "harbor_environment_server": harbor,
                        "search.tool_access": {"cookies": {"sid": "cookie-value", "empty": ""}},
                    },
                    "export": {"cookie_store": {"path": "/out"}},
                    "reverify": {"token_check": {"config": ["judge.yaml"]}},
                }
            },
        },
        "job": {"export": {"secret_sink": {"path": "/out"}}},
    }

    masked, secrets = mask_record_credentials(
        record, frozenset({("driver", "benchmarks", "secret_qa", "run", "judge.api_keys", 1)})
    )

    for kept in ("services", "compute", "job"):
        assert masked[kept] == record[kept]
    assert masked["driver"]["env"] == {"HF_TOKEN": "****", "INFERENCE_API_KEY": "host:INFERENCE_API_KEY"}
    bench = masked["driver"]["benchmarks"]["secret_qa"]
    assert bench["export"] == {"cookie_store": {"path": "/out"}}
    assert bench["reverify"] == {"token_check": {"config": ["judge.yaml"]}}
    assert bench["run"] == {
        "judge.api_keys": ["****", "${oc.env:JUDGE_API_KEY}"],
        "harbor_environment_server": {"environment_servers": {"harbor": {"secrets": {"JUDGE_AUTH": "****"}}}},
        "search.tool_access": {"cookies": {"sid": "****", "empty": ""}},
    }
    assert record["driver"]["env"]["HF_TOKEN"] == "lit:hf-value"
    assert len(masked_record_paths(masked)) == len(secrets) == 4

    assert restore_record_credentials(masked, secrets) == []
    assert masked == record


def test_a_reference_stays_readable_only_where_its_source_says_so():
    run = ("driver", "benchmarks", "b", "run")
    record = {
        "services": {"pd": {"prefill": {"env": {"HF_TOKEN": "runtime:HF_TOKEN", "DB_PASSWORD": "lit:a${b}c"}}}},
        "driver": {
            "env": {"DB_PASSWORD": "lit:synthetic${DOLLARS}password", "JUDGE_API_KEY": "host:JUDGE_API_KEY"},
            "benchmarks": {
                "b": {
                    "run": {
                        "judge.api_key": "${oc.env:JUDGE_API_KEY}",
                        "judge.other_api_key": "${judge.api_key}",
                        "judge.host_resolved_api_key": "${DOLLARS}",
                        "judge.decoded_api_key": "${oc.decode:synthetic-password}",
                        "judge.default_api_key": "${oc.env:JUDGE_API_KEY,sk-default}",
                        "judge.header_api_key": "Bearer ${oc.env:JUDGE_API_KEY}",
                        "judge.prefixed_api_key": "host:not-a-reference-here",
                    }
                }
            },
        },
    }
    # Marked as the CLI marks escaped values; only `${oc.env:NAME}` names a source without holding anything.
    deferred = frozenset(
        (*run, key)
        for key in (
            "judge.api_key",
            "judge.other_api_key",
            "judge.decoded_api_key",
            "judge.default_api_key",
            "judge.header_api_key",
        )
    )

    masked, secrets = mask_record_credentials(record, deferred)

    assert masked["services"]["pd"]["prefill"]["env"] == {"HF_TOKEN": "runtime:HF_TOKEN", "DB_PASSWORD": "****"}
    assert masked["driver"]["env"] == {"DB_PASSWORD": "****", "JUDGE_API_KEY": "host:JUDGE_API_KEY"}
    assert masked["driver"]["benchmarks"]["b"]["run"] == {
        "judge.api_key": "${oc.env:JUDGE_API_KEY}",
        "judge.other_api_key": "****",
        "judge.host_resolved_api_key": "****",
        "judge.decoded_api_key": "****",
        "judge.default_api_key": "****",
        "judge.header_api_key": "****",
        "judge.prefixed_api_key": "****",
    }
    assert deferred_references_in_record(masked) == {(*run, "judge.api_key")}
    assert mask_record_credentials(record)[0]["driver"]["benchmarks"]["b"]["run"]["judge.api_key"] == "****"
    assert restore_record_credentials(masked, secrets) == []
    assert masked == record


def test_a_deferred_reference_is_one_the_submit_config_escaped():
    raw = {
        "driver": {
            "env": {"JUDGE_API_KEY": "lit:\\${oc.env:X}"},
            "benchmarks": {
                "b": {
                    "run": {
                        "judge.api_key": "\\${oc.env:JUDGE_API_KEY}",
                        "judge.host_api_key": "${oc.env:JUDGE_API_KEY}",
                        "judge.default_api_key": "\\${oc.env:JUDGE_API_KEY,sk-default}",
                        "judge.url": "\\${oc.env:JUDGE_URL}",
                        "judge.decoded_api_key": "\\${oc.decode:synthetic-password}",
                        "judge.node_api_key": "\\${judge.api_key}",
                    }
                }
            },
        }
    }

    assert deferred_references_in_submit_config(raw) == {("driver", "benchmarks", "b", "run", "judge.api_key")}


def test_a_dotted_override_key_is_masked_like_its_nested_form():
    run = {
        "tool_access.token": "dotted-value",
        "tool_access": {"token": "nested-value"},
        "judge.max_tokens": 1024,
        "judge.model": "model",
    }

    masked, secrets = mask_record_credentials({"driver": {"benchmarks": {"b": {"run": run}}}})

    assert masked["driver"]["benchmarks"]["b"]["run"] == {
        "tool_access.token": "****",
        "tool_access": {"token": "****"},
        "judge.max_tokens": 1024,
        "judge.model": "model",
    }
    assert [secret["value"] for secret in secrets] == ["dotted-value", "nested-value"]


@pytest.mark.parametrize(
    "private",
    [
        None,
        {"not": "a list"},
        [],
        [{"path": ["driver", "env", "HF_TOKEN"], "value": None}],
        [{"path": ["driver", "env", "HF_TOKEN"], "value": ""}],
        [{"path": ["driver", "env", "HF_TOKEN"], "value": "****"}],
        [{"path": ["driver", "env", "HF_TOKEN"]}],
    ],
)
def test_restoring_a_record_refuses_a_missing_or_empty_value_and_changes_nothing(private):
    record = {"driver": {"env": {"HF_TOKEN": "****", "OTHER_TOKEN": "****"}}}
    entries = [{"path": ["driver", "env", "OTHER_TOKEN"], "value": "lit:other"}, *(private or [])]
    if isinstance(private, dict):
        entries = private

    missing = restore_record_credentials(record, entries)

    assert ["driver", "env", "HF_TOKEN"] in missing
    assert record == {"driver": {"env": {"HF_TOKEN": "****", "OTHER_TOKEN": "****"}}}
