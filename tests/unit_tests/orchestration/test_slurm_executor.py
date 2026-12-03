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
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from nemo_gym.orchestration.api import HOST_ENV_REFS, SubmitConfig
from nemo_gym.orchestration.executors.connection import LocalConnection
from nemo_gym.orchestration.executors.slurm import SlurmExecutor
from nemo_gym.orchestration.executors.slurm import chain as slurm_chain
from nemo_gym.orchestration.executors.slurm import executor as slurm_executor
from nemo_gym.orchestration.executors.slurm import judge_job as slurm_judge_job
from nemo_gym.orchestration.executors.slurm import scheduler as slurm_scheduler
from nemo_gym.orchestration.executors.slurm.executor import _validate_mounts
from nemo_gym.orchestration.executors.slurm.scheduler import (
    _parse_sbatch_results,
    _sbatch_command,
)
from nemo_gym.orchestration.jobs import (
    MANIFEST_NAME,
    RESOLVED_CONFIG_NAME,
    RESOLVED_CONFIG_SECRETS_NAME,
    SubmissionRecord,
)


def test_sbatch_command_captures_the_status_of_sbatch_not_the_pipeline():
    command = _sbatch_command("gsm8k", Path("/jobs/run/gsm8k/job.sh"))
    # rc must be captured immediately after sbatch; taking $? after a pipe
    # would report tr's status and call every failure a success.
    assert "rc=$?" in command
    assert command.index("rc=$?") < command.index("tr ")
    assert "sbatch --parsable /jobs/run/gsm8k/job.sh" in command
    assert "__GYM_JOB:gsm8k:$rc:$out" in command


@pytest.mark.parametrize("name", ["has space", "has:colon", "has$dollar", "", "a;b"])
def test_sbatch_command_rejects_a_benchmark_name_that_would_break_the_marker(name):
    with pytest.raises(ValueError, match="benchmark name"):
        _sbatch_command(name, Path("/jobs/run/job.sh"))


@pytest.mark.parametrize("name", ["gsm8k", "gpqa-no-tools", "tau2.airline", "aime_24"])
def test_sbatch_command_accepts_ordinary_benchmark_names(name):
    assert f"__GYM_JOB:{name}:$rc:$out" in _sbatch_command(name, Path("/jobs/run/job.sh"))


def test_parse_sbatch_results_reads_a_successful_submission():
    assert _parse_sbatch_results("__GYM_JOB:gsm8k:0:12345 ") == {"gsm8k": ("12345", None)}


def test_parse_sbatch_results_drops_the_federation_cluster_suffix():
    assert _parse_sbatch_results("__GYM_JOB:gsm8k:0:12345;hsg ") == {"gsm8k": ("12345", None)}


def test_parse_sbatch_results_ignores_unrelated_output():
    output = "Loading modules\n__GYM_JOB:gsm8k:0:12345 \nsome trailing chatter"
    assert _parse_sbatch_results(output) == {"gsm8k": ("12345", None)}


def test_parse_sbatch_results_records_a_failure_with_its_message():
    output = "__GYM_JOB:gsm8k:1:sbatch: error: Invalid account 'nope' "
    assert _parse_sbatch_results(output) == {"gsm8k": (None, "sbatch: error: Invalid account 'nope'")}


def test_parse_sbatch_results_falls_back_to_the_exit_code_when_sbatch_said_nothing():
    assert _parse_sbatch_results("__GYM_JOB:gsm8k:1: ") == {"gsm8k": (None, "sbatch exited 1")}


def test_parse_sbatch_results_treats_a_silent_success_as_a_failure():
    # Exit 0 with no output at all is not a job id; recording it as a "success"
    # with job_id="" would slip past `SubmissionRecord.failed` (which only
    # checks `job_id is None`).
    job_id, error = _parse_sbatch_results("__GYM_JOB:gsm8k:0: ")["gsm8k"]
    assert job_id is None
    assert error is not None


def test_parse_sbatch_results_treats_a_non_numeric_success_payload_as_a_failure():
    # A warning on a successful sbatch (job_submit plugin notices, QOS/ntasks
    # adjustments) merges onto the same line via 2>&1. If it doesn't end in
    # something that looks like a job id, there is no id to trust.
    output = "__GYM_JOB:gsm8k:0:sbatch: Warning: blah "
    assert _parse_sbatch_results(output) == {"gsm8k": (None, "sbatch: Warning: blah")}


def test_parse_sbatch_results_takes_the_trailing_id_off_a_warning_line():
    # The actual C1 regression: a successful sbatch that also warns must not
    # let the warning text end up in job_id.
    output = "__GYM_JOB:gsm8k:0:sbatch: Warning: can't honor --ntasks-per-node 12345 "
    assert _parse_sbatch_results(output) == {"gsm8k": ("12345", None)}


def test_a_failure_mid_list_does_not_shift_the_benchmarks_after_it():
    # The regression test for the positional-zip bug: bench_b fails, and bench_c
    # must still get its own job id rather than inheriting the next one along.
    output = "\n".join(
        [
            "__GYM_JOB:bench_a:0:111 ",
            "__GYM_JOB:bench_b:1:sbatch: error: Invalid account ",
            "__GYM_JOB:bench_c:0:333 ",
        ]
    )

    results = _parse_sbatch_results(output)

    assert results["bench_a"] == ("111", None)
    assert results["bench_b"][0] is None
    assert results["bench_c"] == ("333", None)


def _submit_config(tmp_path, benchmarks):
    return SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {"hsg": {"type": "slurm", "account": "my-account", "hostname": None}},
            "driver": {"container": "gym:latest", "benchmarks": {name: {} for name in benchmarks}},
            "job": {"output_path": str(tmp_path / "jobs")},
            "otel": {"enabled": False},
        }
    )


class _FakeConnection(LocalConnection):
    """A local connection whose `run` answers as a scheduler would."""

    def __init__(self, replies):
        self._replies = replies
        self.commands = []

    def run(self, commands):
        self.commands.append(commands)
        return self._replies.pop(0)


def _install(monkeypatch, conn):
    monkeypatch.setattr(slurm_chain, "get_connection", lambda hostname: conn)
    monkeypatch.setattr(slurm_judge_job, "get_connection", lambda hostname: conn)
    monkeypatch.setattr(slurm_executor, "get_connection", lambda hostname: conn)
    monkeypatch.setattr(slurm_executor, "_validate_mounts", lambda config, connection: None)


def test_run_returns_a_record_naming_every_benchmark(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 \n__GYM_JOB:bench_b:0:222 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    record = SlurmExecutor().run(_submit_config(tmp_path, ["bench_a", "bench_b"]))

    assert record is not None
    assert [(b.benchmark, b.job_id) for b in record.benchmarks] == [("bench_a", "111"), ("bench_b", "222")]
    assert record.cluster == "hsg"
    assert record.executor == "slurm"
    assert record.hostname is None
    assert record.run_dir.endswith(record.gym_job_id)
    assert record.benchmarks[0].job_dir == f"{record.run_dir}/bench_a"


def test_run_writes_the_manifest_into_the_run_dir(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    record = SlurmExecutor().run(_submit_config(tmp_path, ["bench_a"]))

    manifest = Path(record.run_dir) / MANIFEST_NAME
    assert SubmissionRecord.load(json.loads(manifest.read_text())) == record


def test_run_writes_the_resolved_config_into_the_run_dir(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    record = SlurmExecutor().run(_submit_config(tmp_path, ["bench_a"]))

    resolved = yaml.safe_load((Path(record.run_dir) / RESOLVED_CONFIG_NAME).read_text())
    assert resolved["job"]["output_path"] == str(tmp_path / "jobs")
    assert list(resolved["driver"]["benchmarks"]) == ["bench_a"]


def test_run_writes_the_local_index(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    record = SlurmExecutor().run(_submit_config(tmp_path, ["bench_a"]))

    index = tmp_path / "cache" / "nemo-gym" / "jobs" / f"{record.gym_job_id}.json"
    assert SubmissionRecord.load(json.loads(index.read_text())) == record


def test_run_dir_is_readable_by_other_users_but_secrets_are_not(tmp_path, monkeypatch):
    # Staging happens in a 0700 temp dir and the copy keeps modes, so without an explicit
    # chmod every run dir lands private to the submitter. job.sh holds the resolved secrets;
    # the resolved config holds only `host:` references, so it is written like the manifest.
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    record = SlurmExecutor().run(_submit_config(tmp_path, ["bench_a"]))

    run_dir = Path(record.run_dir)
    assert oct(run_dir.stat().st_mode & 0o777) == oct(0o755)
    assert oct((run_dir / "bench_a" / "job.sh").stat().st_mode & 0o777) == oct(0o600)
    manifest_mode = (run_dir / MANIFEST_NAME).stat().st_mode & 0o777
    assert oct((run_dir / RESOLVED_CONFIG_NAME).stat().st_mode & 0o777) == oct(manifest_mode)


# Made-up values with the shape of real keys.
_LITERAL_KEY = "sk-" + "a1B2" * 6
_HOST_KEY = "host-" + "c3D4" * 6
# A literal password that holds `${`, as an `${oc.env:...}` resolved at submit can leave it.
_DOLLAR_PASSWORD = "synthetic${DOLLARS}password"
# A host value resolved at submit that reads like a reference.
_DOLLAR_PASSWORD_REFERENCE = "${DOLLARS}"


def _config_with_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("GYM_TEST_HOST_KEY", _HOST_KEY)
    config = SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {"hsg": {"type": "slurm", "account": "my-account", "hostname": None}},
            "driver": {
                "container": "gym:latest",
                "env": {
                    "JUDGE_API_KEY": f"lit:{_LITERAL_KEY}",
                    "INFERENCE_API_KEY": "host:GYM_TEST_HOST_KEY",
                    "DB_PASSWORD": f"lit:{_DOLLAR_PASSWORD}",
                },
                "benchmarks": {
                    "bench_a": {
                        "run": {
                            "judge.api_key": _LITERAL_KEY,
                            "judge.fallback_api_keys": [_LITERAL_KEY],
                            "judge.token_api_key": "${oc.env:JUDGE_API_KEY}",
                            "judge.backup_api_key": f"${{oc.env:BACKUP_API_KEY,{_LITERAL_KEY}}}",
                            "judge.host_resolved_api_key": _DOLLAR_PASSWORD_REFERENCE,
                            "judge.max_tokens": 1024,
                            "harbor_environment_server": {
                                "environment_servers": {"harbor": {"secrets": {"JUDGE_AUTH": _LITERAL_KEY}}}
                            },
                            "search.tool_access": {"cookies": {"sid": _LITERAL_KEY}},
                            "search.tool_access.token": _LITERAL_KEY,
                        }
                    }
                },
            },
            "job": {"output_path": str(tmp_path / "jobs")},
            "otel": {"enabled": False},
        }
    )
    # As `gym eval submit` marks a reference the submit config escaped.
    config._deferred_references = frozenset({("driver", "benchmarks", "bench_a", "run", "judge.token_api_key")})
    return config


def test_the_resolved_config_masks_a_literal_credential_and_keeps_references(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    record = SlurmExecutor().run(_config_with_credentials(tmp_path, monkeypatch))

    run_dir = Path(record.run_dir)
    text = (run_dir / RESOLVED_CONFIG_NAME).read_text()
    assert _LITERAL_KEY not in text and _HOST_KEY not in text and "DOLLARS" not in text
    resolved = yaml.safe_load(text)
    assert resolved["driver"]["env"] == {
        "JUDGE_API_KEY": "****",
        "INFERENCE_API_KEY": "host:GYM_TEST_HOST_KEY",
        "DB_PASSWORD": "****",
    }
    run = resolved["driver"]["benchmarks"]["bench_a"]["run"]
    assert run["judge.api_key"] == "****"
    assert run["judge.fallback_api_keys"] == ["****"]
    assert run["judge.token_api_key"] == "${oc.env:JUDGE_API_KEY}"
    assert run["judge.backup_api_key"] == "****"
    assert run["judge.host_resolved_api_key"] == "****"
    assert run["judge.max_tokens"] == 1024
    assert run["harbor_environment_server"]["environment_servers"]["harbor"]["secrets"] == {"JUDGE_AUTH": "****"}
    assert run["search.tool_access"] == {"cookies": {"sid": "****"}}
    assert run["search.tool_access.token"] == "****"
    secrets = run_dir / RESOLVED_CONFIG_SECRETS_NAME
    assert oct(secrets.stat().st_mode & 0o777) == oct(0o600)
    assert _LITERAL_KEY in secrets.read_text()


def test_a_resubmit_reads_back_the_literal_credentials_the_record_masks(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    config = _config_with_credentials(tmp_path, monkeypatch)

    record = SlurmExecutor().run(config)
    saved = SlurmExecutor._saved_config(LocalConnection(), Path(record.run_dir))

    assert saved.model_dump() == config.model_dump()
    assert saved.driver.benchmarks["bench_a"].run["judge.api_key"] == _LITERAL_KEY
    assert saved.driver.env["DB_PASSWORD"] == _DOLLAR_PASSWORD
    assert saved.driver.benchmarks["bench_a"].run["judge.host_resolved_api_key"] == _DOLLAR_PASSWORD_REFERENCE
    assert saved._deferred_references == config._deferred_references


@pytest.mark.parametrize("sidecar", ["missing", "partial"])
def test_a_dispatch_read_refuses_credentials_the_private_file_does_not_supply(tmp_path, monkeypatch, sidecar):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    run_dir = Path(SlurmExecutor().run(_config_with_credentials(tmp_path, monkeypatch)).run_dir)
    secrets = run_dir / RESOLVED_CONFIG_SECRETS_NAME
    if sidecar == "missing":
        secrets.unlink()
    else:
        secrets.write_text(yaml.safe_dump(yaml.safe_load(secrets.read_text())[:1]))

    with pytest.raises(RuntimeError, match=RESOLVED_CONFIG_SECRETS_NAME) as refused:
        SlurmExecutor._saved_config(LocalConnection(), run_dir)

    assert _LITERAL_KEY not in str(refused.value)
    assert "****" in json.dumps(
        SlurmExecutor._saved_config(LocalConnection(), run_dir, credentials=False).model_dump()
    )


@pytest.mark.parametrize("value", [None, ""])
def test_a_dispatch_read_refuses_an_empty_private_value(tmp_path, monkeypatch, value):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    run_dir = Path(SlurmExecutor().run(_config_with_credentials(tmp_path, monkeypatch)).run_dir)
    secrets = run_dir / RESOLVED_CONFIG_SECRETS_NAME
    entries = yaml.safe_load(secrets.read_text())
    entries[-1]["value"] = value
    secrets.write_text(yaml.safe_dump(entries))

    with pytest.raises(RuntimeError, match=f"{RESOLVED_CONFIG_SECRETS_NAME} does not supply 1 credential") as refused:
        SlurmExecutor._saved_config(LocalConnection(), run_dir)

    assert _LITERAL_KEY not in str(refused.value)


def test_a_malformed_private_file_is_reported_without_its_contents(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    run_dir = Path(SlurmExecutor().run(_config_with_credentials(tmp_path, monkeypatch)).run_dir)
    secrets = run_dir / RESOLVED_CONFIG_SECRETS_NAME
    secrets.write_text(f"- path: [driver, env, JUDGE_API_KEY]\n  value: 'lit:{_LITERAL_KEY}\n")

    with pytest.raises(RuntimeError, match=f"{RESOLVED_CONFIG_SECRETS_NAME} is not valid YAML") as refused:
        SlurmExecutor._saved_config(LocalConnection(), run_dir)

    assert _LITERAL_KEY not in str(refused.value)
    assert refused.value.__cause__ is None and refused.value.__context__ is None


def test_inspection_reads_the_shared_record_without_the_private_file(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    run_dir = Path(SlurmExecutor().run(_config_with_credentials(tmp_path, monkeypatch)).run_dir)
    (run_dir / RESOLVED_CONFIG_SECRETS_NAME).chmod(0)

    config = SlurmExecutor._saved_config(LocalConnection(), run_dir, credentials=False)

    assert config.driver.benchmarks["bench_a"].run["judge.api_key"] == "****"


def test_a_record_written_before_masking_still_resubmits(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    config = _config_with_credentials(tmp_path, monkeypatch)
    run_dir = Path(SlurmExecutor().run(config).run_dir)
    (run_dir / RESOLVED_CONFIG_SECRETS_NAME).unlink()
    (run_dir / RESOLVED_CONFIG_NAME).write_text(
        yaml.safe_dump(config.model_dump(mode="json", context={HOST_ENV_REFS: True}), sort_keys=False)
    )

    assert SlurmExecutor._saved_config(LocalConnection(), run_dir).model_dump() == config.model_dump()


def test_a_config_without_literal_credentials_writes_no_secrets_file(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    record = SlurmExecutor().run(_submit_config(tmp_path, ["bench_a"]))

    assert not (Path(record.run_dir) / RESOLVED_CONFIG_SECRETS_NAME).exists()


def test_run_records_a_failed_benchmark_without_disturbing_the_others(tmp_path, monkeypatch):
    conn = _FakeConnection(
        ["__GYM_JOB:bench_a:0:111 \n__GYM_JOB:bench_b:1:sbatch: error: bad account \n__GYM_JOB:bench_c:0:333 "]
    )
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    record = SlurmExecutor().run(_submit_config(tmp_path, ["bench_a", "bench_b", "bench_c"]))

    by_name = {b.benchmark: b for b in record.benchmarks}
    assert by_name["bench_a"].job_id == "111"
    assert by_name["bench_b"].job_id is None
    assert "bad account" in by_name["bench_b"].error
    assert by_name["bench_c"].job_id == "333"
    assert [b.benchmark for b in record.failed] == ["bench_b"]


def test_run_records_a_benchmark_the_scheduler_never_answered_for(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    record = SlurmExecutor().run(_submit_config(tmp_path, ["bench_a", "bench_b"]))

    by_name = {b.benchmark: b for b in record.benchmarks}
    assert by_name["bench_b"].job_id is None
    assert "no result" in by_name["bench_b"].error


def test_two_runs_in_the_same_second_get_different_run_dirs(tmp_path, monkeypatch):
    frozen = datetime(2026, 9, 9, 10, 2, 3, tzinfo=timezone.utc)
    monkeypatch.setattr(slurm_chain, "utc_now", lambda: frozen)
    monkeypatch.setattr(slurm_judge_job, "utc_now", lambda: frozen)
    monkeypatch.setattr(slurm_executor, "utc_now", lambda: frozen)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    run_dirs = []
    for _ in range(2):
        conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
        _install(monkeypatch, conn)
        run_dirs.append(SlurmExecutor().run(_submit_config(tmp_path, ["bench_a"])).run_dir)

    assert run_dirs[0] != run_dirs[1]


def test_a_failed_manifest_write_fails_the_submit_and_names_queued_jobs(tmp_path, monkeypatch):
    class _NoWrite(_FakeConnection):
        def write_text(self, remote, content, **_):
            raise RuntimeError("permission denied")

    conn = _NoWrite(["__GYM_JOB:bench_a:0:111 \n__GYM_JOB:bench_b:0:222 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    with pytest.raises(RuntimeError) as error:
        SlurmExecutor().run(_submit_config(tmp_path, ["bench_a", "bench_b"]))

    # The jobs are already queued; an error that does not say so strands them.
    message = str(error.value)
    assert "111" in message and "222" in message
    assert "permission denied" in message


def test_submitting_locally_runs_the_real_sbatch_command(tmp_path, monkeypatch):
    # The one test that exercises the generated bash end to end, over a real
    # LocalConnection. A command string that only a mocked `run` accepts would
    # pass every other test in this file and still break every local submit.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    sbatch = fake_bin / "sbatch"
    sbatch.write_text("#!/bin/bash\necho 4242\n")
    sbatch.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(slurm_executor, "_validate_mounts", lambda config, connection: None)

    record = SlurmExecutor().run(_submit_config(tmp_path, ["bench_a"]))

    assert record.benchmarks[0].job_id == "4242"
    assert (Path(record.run_dir) / MANIFEST_NAME).exists()


def test_submitting_locally_records_a_failing_sbatch(tmp_path, monkeypatch):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    sbatch = fake_bin / "sbatch"
    sbatch.write_text("#!/bin/bash\necho 'sbatch: error: Invalid account' >&2\nexit 1\n")
    sbatch.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(slurm_executor, "_validate_mounts", lambda config, connection: None)

    record = SlurmExecutor().run(_submit_config(tmp_path, ["bench_a"]))

    assert record.benchmarks[0].job_id is None
    assert "Invalid account" in record.benchmarks[0].error


def test_submitting_locally_does_not_let_a_warning_become_the_job_id(tmp_path, monkeypatch):
    # The end-to-end regression test for C1: a real bash pipeline, not a mocked
    # `conn.run`, proves the generated command's own `2>&1` merge can't leak a
    # warning on a successful sbatch into job_id.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    sbatch = fake_bin / "sbatch"
    sbatch.write_text('#!/bin/bash\necho "sbatch: Warning: can\'t honor --ntasks-per-node" >&2\necho 12345\n')
    sbatch.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(slurm_executor, "_validate_mounts", lambda config, connection: None)

    record = SlurmExecutor().run(_submit_config(tmp_path, ["bench_a"]))

    assert record.benchmarks[0].job_id == "12345"
    assert record.benchmarks[0].error is None


def test_submitting_locally_keeps_a_multiline_error_on_one_marker_line(tmp_path, monkeypatch):
    # Real-bash coverage for the `tr` flattening: a two-line sbatch error must
    # still arrive whole in `error`, not truncated to whichever line survives.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    sbatch = fake_bin / "sbatch"
    sbatch.write_text(
        "#!/bin/bash\n"
        "echo 'sbatch: error: Invalid account' >&2\n"
        "echo 'sbatch: error: try again with a valid account' >&2\n"
        "exit 1\n"
    )
    sbatch.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(slurm_executor, "_validate_mounts", lambda config, connection: None)

    record = SlurmExecutor().run(_submit_config(tmp_path, ["bench_a"]))

    assert record.benchmarks[0].job_id is None
    assert "Invalid account" in record.benchmarks[0].error
    assert "try again with a valid account" in record.benchmarks[0].error


def test_dry_run_rejects_a_benchmark_name_that_would_break_the_marker(tmp_path):
    # Bad names must fail before staging/copying even happens, and a dry run
    # must not silently print a script listing for a benchmark that could
    # never actually be submitted.
    with pytest.raises(ValueError, match="benchmark name"):
        SlurmExecutor().run(_submit_config(tmp_path, ["bad name"]), dry_run=True)


def test_dry_run_returns_no_record(tmp_path, monkeypatch, capsys):
    record = SlurmExecutor().run(_submit_config(tmp_path, ["bench_a"]), dry_run=True)

    assert record is None
    assert "[dry-run]" in capsys.readouterr().out


def _config_with_driver_mounts(tmp_path, mounts):
    return SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {"hsg": {"type": "slurm", "account": "my-account", "hostname": None}},
            "driver": {"container": "gym:latest", "benchmarks": {"bench_a": {}}, "mounts": mounts},
            "job": {"output_path": str(tmp_path / "jobs")},
        }
    )


class TestValidateMounts:
    """Both connections pipe commands to bash, so mount validation runs one
    shell program either way. These go through a real `LocalConnection`: with
    the old `isinstance` branch the local path never touched the shell, so the
    check that actually runs in production was untested."""

    def test_a_present_mount_src_passes(self, tmp_path):
        src = tmp_path / "data"
        src.mkdir()

        _validate_mounts(_config_with_driver_mounts(tmp_path, [f"{src}:/data"]), LocalConnection())

    def test_a_missing_mount_src_is_named(self, tmp_path):
        src = tmp_path / "absent"

        with pytest.raises(ValueError) as error:
            _validate_mounts(_config_with_driver_mounts(tmp_path, [f"{src}:/data"]), LocalConnection())

        assert str(src) in str(error.value)
        assert "driver" in str(error.value)

    def test_no_mounts_asks_the_connection_nothing(self, tmp_path):
        class _Explodes(LocalConnection):
            def run(self, commands):
                raise AssertionError("no mounts, so there is nothing to check")

        _validate_mounts(_config_with_driver_mounts(tmp_path, []), _Explodes())


def test_a_missing_gym_install_ref_fails_before_anything_is_copied_or_queued(tmp_path, monkeypatch):
    conn = _FakeConnection([])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    def reject(config):
        raise ValueError("ref not found")

    monkeypatch.setattr(slurm_chain, "validate_gym_install_ref", reject)
    monkeypatch.setattr(slurm_judge_job, "validate_gym_install_ref", reject)
    monkeypatch.setattr(slurm_executor, "validate_gym_install_ref", reject)

    with pytest.raises(ValueError, match="ref not found"):
        SlurmExecutor().run(_submit_config(tmp_path, ["bench_a"]))

    assert conn.commands == []


def test_runtime_credentials_reach_remote_sbatch_without_being_persisted(tmp_path, monkeypatch):
    import subprocess

    secret = "test secret with ' quotes and $(false)"
    monkeypatch.setenv("SUBMIT_JUDGE_KEY", secret)
    monkeypatch.setenv("UNREFERENCED_SECRET", "must stay local")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    config = _submit_config(tmp_path, ["bench_a"])
    config.driver.env = {"JUDGE_KEY": "runtime:SUBMIT_JUDGE_KEY"}
    config.compute["hsg"].forward_env = ["SUBMIT_JUDGE_KEY"]
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)

    record = SlurmExecutor().run(config)

    commands = conn.commands[0]
    exports = [command for command in commands if command.startswith("export ")]
    probe = subprocess.run(
        ["bash", "-s"],
        input="\n".join(exports + ['printf %s "$SUBMIT_JUDGE_KEY"']),
        text=True,
        capture_output=True,
        check=True,
        env={},
    )
    assert probe.stdout == secret
    assert "UNREFERENCED_SECRET" not in "\n".join(commands)
    for path in Path(record.run_dir).rglob("*"):
        if path.is_file():
            assert secret not in path.read_text()


def test_runtime_variable_is_not_implicitly_forwarded(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    config = _submit_config(tmp_path, ["bench_a"])
    config.driver.env = {"CUDA_VISIBLE_DEVICES": "runtime:CUDA_VISIBLE_DEVICES"}
    assert slurm_scheduler._submission_env_exports(config.compute["hsg"]) == []


def test_missing_forwarded_variable_fails_before_submission(tmp_path, monkeypatch):
    monkeypatch.delenv("MISSING_JUDGE_KEY", raising=False)
    config = _submit_config(tmp_path, ["bench_a"])
    config.compute["hsg"].forward_env = ["MISSING_JUDGE_KEY"]
    with pytest.raises(ValueError, match="MISSING_JUDGE_KEY"):
        SlurmExecutor().run(config)


@pytest.mark.parametrize("name", ["BAD;false", "X=Y", "", "1NAME"])
def test_forwarded_variable_name_is_validated(tmp_path, name):
    raw = _submit_config(tmp_path, ["bench_a"]).model_dump()
    raw["compute"]["hsg"]["forward_env"] = [name]
    with pytest.raises(ValueError, match="Invalid forward_env"):
        SubmitConfig.model_validate(raw)


@pytest.mark.parametrize(
    "enabled,remote,token_present", [(False, True, True), (True, False, True), (True, True, False), (True, True, True)]
)
def test_submission_environment_matches_actual_exports(tmp_path, monkeypatch, enabled, remote, token_present):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("FORWARDED_KEY", "forwarded-test-value")
    if token_present:
        monkeypatch.setenv("TEST_TELEMETRY_KEY", "telemetry-test-value")
    else:
        monkeypatch.delenv("TEST_TELEMETRY_KEY", raising=False)
    config = _submit_config(tmp_path, ["bench_a"])
    config.compute["hsg"].forward_env = ["FORWARDED_KEY"]
    config.otel.enabled = enabled
    config.otel.remote_export = remote
    config.otel.token_env = "TEST_TELEMETRY_KEY"
    config.otel.endpoint = "https://example.test/telemetry"
    config.otel.service_name = "test"
    config.otel.gym_telemetry = False
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    record = SlurmExecutor().run(config)
    observation = record.environment
    assert observation.required_env == ["FORWARDED_KEY"]
    expected = ["FORWARDED_KEY"] + (["TEST_TELEMETRY_KEY"] if enabled and remote and token_present else [])
    assert observation.forwarded_env == expected
    actual_export_names = [
        command.removeprefix("export ").split("=", 1)[0]
        for command in conn.commands[0]
        if command.startswith("export ")
    ]
    assert sorted(set(actual_export_names)) == expected
    assert observation.telemetry.enabled is enabled
    assert observation.telemetry.remote_export is (remote and (not enabled or token_present))
    assert observation.telemetry.token_env == "TEST_TELEMETRY_KEY"
    manifest = Path(record.run_dir) / MANIFEST_NAME
    stored = SubmissionRecord.load(json.loads(manifest.read_text()))
    assert stored.environment == observation
    assert "forwarded-test-value" not in record.dumps() and "telemetry-test-value" not in record.dumps()


def _config_with_a_service(tmp_path, benchmarks):
    config = _submit_config(tmp_path, benchmarks).model_dump(mode="json")
    config["services"] = {"policy": {"type": "vllm", "container": "img", "model": "/ckpt", "port": 8000}}
    return SubmitConfig.model_validate(config)


def test_run_records_the_planned_log_sources_of_every_benchmark(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 \n__GYM_JOB:bench_b:0:222 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    record = SlurmExecutor().run(_config_with_a_service(tmp_path, ["bench_a", "bench_b"]))

    expected = [
        ("driver", "driver", "logs/driver-{job_id}.log"),
        ("policy", "service", "logs/policy-{job_id}.log"),
    ]
    for benchmark in record.benchmarks:
        assert [(s.name, s.kind, s.location) for s in benchmark.log_sources] == expected


def test_a_benchmark_that_failed_to_enqueue_still_records_its_planned_log_sources(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 \n__GYM_JOB:bench_b:1:sbatch: error: bad account "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    record = SlurmExecutor().run(_config_with_a_service(tmp_path, ["bench_a", "bench_b"]))

    by_name = {b.benchmark: b for b in record.benchmarks}
    assert by_name["bench_b"].job_id is None
    assert by_name["bench_b"].log_sources == by_name["bench_a"].log_sources
    assert [s.name for s in by_name["bench_b"].log_sources] == ["driver", "policy"]


def test_the_planned_log_sources_reach_the_manifest_and_the_local_index(tmp_path, monkeypatch):
    conn = _FakeConnection(["__GYM_JOB:bench_a:0:111 "])
    _install(monkeypatch, conn)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    record = SlurmExecutor().run(_config_with_a_service(tmp_path, ["bench_a"]))

    manifest = SubmissionRecord.load(json.loads((Path(record.run_dir) / MANIFEST_NAME).read_text()))
    index = SubmissionRecord.load(
        json.loads((tmp_path / "cache" / "nemo-gym" / "jobs" / f"{record.gym_job_id}.json").read_text())
    )
    assert [s.name for s in manifest.benchmarks[0].log_sources] == ["driver", "policy"]
    assert [s.name for s in index.benchmarks[0].log_sources] == ["driver", "policy"]
