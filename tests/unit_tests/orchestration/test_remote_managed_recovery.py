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
"""Remote transport boundary checks; actual Store selection uses persisted fixtures."""

import pytest

from nemo_gym.eval.recovery.evidence import select_managed_evidence
from nemo_gym.orchestration.api import ResumeConfig, SubmitConfig
from nemo_gym.orchestration.executors.slurm.reader import _remote_managed_evidence
from tests.helpers.recovery_store_runs import collect_isolated, save_store_run
from tests.unit_tests.orchestration.test_managed_recovery_selection import decide, saved_bytes
from tests.unit_tests.rollouts.test_rollout_recovery import runner_config as runner_config


class ProjectionConnection:
    """Explicit transport stub: production selector runs on real files, bootstrap is separately tested."""

    def __init__(self, output):
        self.output = output
        self.commands = None

    def run(self, commands):
        self.commands = commands
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


def config(ref="a" * 40):
    return SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {"cluster": {"type": "slurm", "account": "test"}},
            "driver": {
                "gym_install": {"repo": "https://example.test/gym.git", "ref": ref},
                "benchmarks": {"task": {"resumable": True}},
            },
            "job": {"output_path": "/tmp"},
        }
    )


@pytest.mark.parametrize(
    "case,expected",
    [
        ("healthy", "noop"),
        ("wrong", "noop"),
        ("final_zero", "noop"),
        ("infra", "resubmit"),
        ("judge", "reverify"),
        ("prior_reservation", "stop"),
        ("unknown_kill", "stop"),
        ("exhausted", "stop"),
        ("duplicate_history", "noop"),
    ],
)
def test_remote_projection_retains_actual_store_selection(tmp_path, case, expected):
    save_store_run(tmp_path, case)
    before = saved_bytes(tmp_path)
    raw = collect_isolated(tmp_path)
    selected = select_managed_evidence(raw, tmp_path)
    # This tests the response validation boundary, not a real SSH/bootstrap operation.
    conn = ProjectionConnection("installer output\n__GYM_MANAGED:" + selected.model_dump_json())
    result = _remote_managed_evidence(conn, raw, tmp_path, config())
    assert decide(result).action.value == expected
    assert result.managed_selection == selected.managed_selection
    assert result.source_job_identity == raw.source_job_identity
    assert saved_bytes(tmp_path) == before
    assert "synthetic saved answer" not in "\n".join(conn.commands)
    command = "\n".join(conn.commands)
    # The login host sizes the bound from the rollout files (floor 900 s, 100 s per GB, ceiling 14400 s).
    assert 'timeout --kill-after=10s "${_gym_bound}s"' in command
    assert "_gym_bound=$(( (900 + _gym_bytes * 100 / 1073741824) * 1 ))" in command
    assert "prepare" not in command
    assert "a" * 40 in command
    assert "rm -rf" in command


@pytest.mark.parametrize(
    "mutation", ["snapshot", "budget", "score", "identity", "malformed", "duplicate", "bootstrap"]
)
def test_remote_projection_cannot_replace_collection_evidence(tmp_path, mutation):
    save_store_run(tmp_path, "infra")
    raw = collect_isolated(tmp_path)
    selected = select_managed_evidence(raw, tmp_path)
    if mutation == "snapshot":
        selected.source_digests = {}
    elif mutation == "budget":
        selected.infra_retries_used = 0
    elif mutation == "score":
        selected.score = 1
    elif mutation == "identity":
        selected.source_job_identity = ("/different", 1, 2)
    output = "__GYM_MANAGED:" + selected.model_dump_json()
    if mutation == "malformed":
        output = "__GYM_MANAGED:{}"
    elif mutation == "duplicate":
        output += "\n" + output
    elif mutation == "bootstrap":
        output = RuntimeError("runtime unavailable")
    conn = ProjectionConnection(output)
    result = _remote_managed_evidence(conn, raw, tmp_path, config())
    assert result.managed_selection is None
    # A transport that could not start the reader read nothing: no verdict, so nothing is decided.
    assert decide(result).action.value == ("unknown" if mutation == "bootstrap" else "stop")
    assert result.source_digests == raw.source_digests


def test_the_remote_reader_reports_the_admissions_a_killed_rejudge_pass_left(tmp_path):
    # A re-judge pass killed after admitting its judge failure leaves an admission without an outcome. The Store reader
    # reports it, and the remote bridge keeps it, so remote recovery re-judges the saved answer as local recovery does.
    from tests.unit_tests.eval.test_rejudge_saved_judge_failures import _admitted_by_a_dead_pass

    job, _, identity = _admitted_by_a_dead_pass(tmp_path)
    raw = collect_isolated(job)
    selected = select_managed_evidence(raw, job)
    assert selected.unresolved_rejudgments == [identity]

    conn = ProjectionConnection("__GYM_MANAGED:" + selected.model_dump_json())
    result = _remote_managed_evidence(conn, raw, job, config())

    assert result.managed_reader_error is None
    assert result.unresolved_rejudgments == [identity]
    assert decide(result).action.value == decide(selected).action.value == "reverify"


def test_unpinned_remote_runtime_is_not_installed(tmp_path):
    save_store_run(tmp_path, "healthy")
    conn = ProjectionConnection(AssertionError("must not connect"))
    result = _remote_managed_evidence(conn, collect_isolated(tmp_path), tmp_path, config("main"))
    assert result.managed_selection is None
    assert conn.commands is None


def test_collector_binds_the_exact_directory_not_only_identical_contents(tmp_path):
    save_store_run(tmp_path, "healthy")
    raw = collect_isolated(tmp_path)
    stat = tmp_path.stat()
    assert raw.source_job_identity == (str(tmp_path.resolve()), stat.st_dev, stat.st_ino)


def test_unbound_remote_directory_is_not_installed(tmp_path):
    save_store_run(tmp_path, "healthy")
    raw = collect_isolated(tmp_path)
    raw.source_job_identity = None
    conn = ProjectionConnection(AssertionError("must not connect"))
    result = _remote_managed_evidence(conn, raw, tmp_path, config())
    assert result.managed_selection is None
    assert conn.commands is None


@pytest.mark.parametrize("changed_at", ["remote_selection", "collection"])
def test_remote_executor_refuses_changed_saved_budget(tmp_path, monkeypatch, changed_at):
    from nemo_gym.orchestration.executors import slurm
    from nemo_gym.orchestration.executors.slurm import chain as slurm_chain
    from nemo_gym.orchestration.executors.slurm import executor as slurm_executor
    from nemo_gym.orchestration.executors.slurm import judge_job as slurm_judge_job
    from nemo_gym.orchestration.executors.slurm import reader as slurm_reader
    from nemo_gym.orchestration.jobs import BenchmarkJob, SubmissionRecord

    save_store_run(tmp_path, "infra")
    raw = collect_isolated(tmp_path)
    selected = select_managed_evidence(raw, tmp_path)

    class Transport:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def run(self, commands):
            assert len(commands) == 1 and "python3 -c" in commands[0]
            return raw.model_dump_json()

    saved = config()
    changed = saved.model_copy(deep=True)
    changed.driver.benchmarks["task"].resumable = ResumeConfig(max_retries=0)
    # Reads: before collection, right after collection, after remote selection.
    reads = iter([saved, changed] if changed_at == "collection" else [saved, saved, changed])
    monkeypatch.setattr(slurm_chain, "get_connection", lambda _: Transport())
    monkeypatch.setattr(slurm_judge_job, "get_connection", lambda _: Transport())
    monkeypatch.setattr(slurm_executor, "get_connection", lambda _: Transport())
    monkeypatch.setattr(slurm_reader, "_remote_managed_evidence", lambda *_: selected)
    monkeypatch.setattr(slurm_chain, "_remote_managed_evidence", lambda *_: selected)
    monkeypatch.setattr(slurm.SlurmExecutor, "_saved_config", staticmethod(lambda *_: next(reads)))
    record = SubmissionRecord(
        gym_job_id="synthetic",
        gym_version="test",
        submitted_at="2026-01-01T00:00:00Z",
        run_dir=str(tmp_path),
        cluster="test",
        executor="slurm",
        submitted_by="test",
        hostname="remote.test",
        benchmarks=[BenchmarkJob(benchmark="task", job_dir=str(tmp_path))],
    )
    if changed_at == "collection":
        with pytest.raises(RuntimeError, match="changed while collecting recovery evidence"):
            slurm.SlurmExecutor().recovery_evidence(record, "task")
        return
    decision, evidence = slurm.SlurmExecutor().recovery_evidence(record, "task")
    assert decision.action.value == "stop"
    assert evidence.managed_selection is None
    assert "config changed" in evidence.managed_reader_error


def test_large_projection_streams_outside_installer_argv(tmp_path, monkeypatch):
    import shlex

    from nemo_gym.orchestration.executors.connection import LocalConnection
    from nemo_gym.orchestration.executors.slurm import executor as slurm_executor
    from nemo_gym.orchestration.executors.slurm import reader as slurm_reader

    save_store_run(tmp_path, "healthy")
    raw = collect_isolated(tmp_path)
    raw.results[0]["synthetic_projection_padding"] = "x" * (2 * 1024 * 1024)

    # Only replace bootstrap and Store selection here: execute the actual outer transport in a real shell.
    # Full Store/installed-source behavior is exercised separately; this isolates the OS argv boundary.
    def installed_stub(**kwargs):
        assert kwargs["command"].endswith(" <&3")
        code = "import json,sys; d=json.load(sys.stdin); print('__GYM_MANAGED:'+json.dumps(d))"
        return "bash -c " + shlex.quote("python3 -c " + shlex.quote(code) + " <&3")

    monkeypatch.setattr(slurm_reader, "render_driver_entrypoint", installed_stub)
    monkeypatch.setattr(slurm_executor, "render_driver_entrypoint", installed_stub)
    result = _remote_managed_evidence(LocalConnection(), raw, tmp_path, config())
    assert result.managed_reader_error is None
    assert result.results == raw.results
    assert result.source_job_identity == raw.source_job_identity


def test_the_remote_reader_installs_the_mlflow_client_with_the_pinned_gym(tmp_path):
    # The reader reads the exported run's status from the tracking server: without the client that read fails and
    # MLflow delivery stays unverified, while the worker that exported the run had it.
    save_store_run(tmp_path, "healthy")
    raw = collect_isolated(tmp_path)
    selected = select_managed_evidence(raw, tmp_path)
    conn = ProjectionConnection("__GYM_MANAGED:" + selected.model_dump_json())

    _remote_managed_evidence(conn, raw, tmp_path, config())

    script = "\n".join(conn.commands)
    assert '_gym_sync_extras="$(_gym_declared_extras --extra mlflow --extra ray)"' in script
    assert 'UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV" uv sync --locked $_gym_sync_extras' in script
