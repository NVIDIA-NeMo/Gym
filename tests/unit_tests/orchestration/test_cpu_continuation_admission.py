# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persisted rollout evidence and real admission; only scheduler/container transport is simulated."""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nemo_gym.eval.recovery import admission
from nemo_gym.eval.recovery.continuation import continuation_admission
from nemo_gym.eval.recovery.markers import CHAIN_ACCOUNTING_ENV, REQUEUE_RECONCILE_STATE
from nemo_gym.orchestration.api import CpuAdmissionConfig, ResumeConfig, SubmitConfig
from nemo_gym.orchestration.executors.slurm.cpu_admission import cpu_admission_prologue
from nemo_gym.orchestration.executors.slurm.script import build_sbatch_script
from nemo_gym.rollouts.rollout_store import RolloutStore
from tests.helpers.recovery_store_runs import save_store_run
from tests.unit_tests.orchestration.test_requeued_chain_sentinel import _TERMINAL, _requeued_chain
from tests.unit_tests.orchestration.test_resume_script import _run_prologue, _scancel_calls
from tests.unit_tests.rollouts.test_rollout_recovery import runner_config as runner_config


def _saved_run(job: Path, monkeypatch, case: str = "missing") -> Path:
    monkeypatch.setenv("SLURM_JOB_ID", "100")
    output = save_store_run(job, case, n=2)
    (job / "job.sh").write_text("#!/bin/bash\necho saved\n")
    (job / "resolved-config.yaml").write_text("{}\n")
    (job / ".gym_job_chain").write_text("100\n")
    (job / ".gym_accumulated_walltime").write_text("60\n")
    (job / ".gym_infra_retries").write_text("0\n")
    return output


@pytest.mark.parametrize("case", ["missing", "infra", "exhausted", "judge", "healthy", "prior_reservation"])
@pytest.mark.parametrize("state,exit_code", [("FAILED", "1:0"), ("FAILED", "75:0"), ("TIMEOUT", "0:0")])
def test_prepared_and_full_admission_choose_the_same_work(tmp_path, monkeypatch, case, state, exit_code):
    _saved_run(tmp_path, monkeypatch, case)
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "artifacts").glob("*") if p.is_file()}
    expected = continuation_admission(str(tmp_path), 3, 86400, exit_code, "100", state)
    admission.prepare_continuation(str(tmp_path), "100")
    monkeypatch.setattr(RolloutStore, "read", lambda *a, **k: pytest.fail("GPU admission parsed the Store"))
    actual = continuation_admission(str(tmp_path), 3, 86400, exit_code, "100", state, prepared_evidence=True)
    assert actual == expected
    for path, digest in before.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert (tmp_path / ".gym_accumulated_walltime").read_text() == "60\n"
    assert (tmp_path / ".gym_infra_retries").read_text() == "0\n"


@pytest.mark.parametrize(
    "budget,value,expected", [(".gym_infra_retries", "3", "stop"), (".gym_accumulated_walltime", "86400", "stop")]
)
def test_gpu_decision_uses_budget_changed_after_cpu_preparation(tmp_path, monkeypatch, budget, value, expected):
    _saved_run(tmp_path, monkeypatch, "infra")
    admission.prepare_continuation(str(tmp_path), "100")
    (tmp_path / budget).write_text(value)
    assert continuation_admission(str(tmp_path), 3, 86400, "1:0", "100", prepared_evidence=True) == expected
    assert (tmp_path / budget).read_text() == value


@pytest.mark.parametrize(
    "name", ["artifacts/rollouts.jsonl", "job.sh", "resolved-config.yaml", "artifacts/rollouts_attempt_extension"]
)
def test_changed_sources_do_not_reuse_prepared_selection(tmp_path, monkeypatch, name):
    output = _saved_run(tmp_path, monkeypatch)
    admission.prepare_continuation(str(tmp_path), "100")
    path = tmp_path / name
    if path.exists():
        stat = path.stat()
        data = path.read_bytes()
        # Same size and restored mtime are insufficient: full bytes still have to agree.
        path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    else:
        path.write_text("1")
    with pytest.raises(ValueError, match="source changed"):
        admission.read_prepared_continuation(tmp_path, "100")
    assert output.exists()


def test_wrong_predecessor_directory_runtime_and_operator_lock_are_rejected(tmp_path, monkeypatch):
    _saved_run(tmp_path, monkeypatch)
    admission.prepare_continuation(str(tmp_path), "100")
    with pytest.raises(FileNotFoundError):
        admission.read_prepared_continuation(tmp_path, "101")
    other = tmp_path.parent / (tmp_path.name + "-copy")
    shutil.copytree(tmp_path, other)
    with pytest.raises(ValueError, match="directory or installed runtime"):
        admission.read_prepared_continuation(other, "100")
    with monkeypatch.context() as patch:
        patch.setattr(admission, "_runtime_digest", lambda: "different")
        with pytest.raises(ValueError, match="installed runtime"):
            admission.read_prepared_continuation(tmp_path, "100")
    (tmp_path / ".gym_resubmit.lock").touch()
    with pytest.raises(ValueError, match="resubmit lock"):
        admission.read_prepared_continuation(tmp_path, "100")


@pytest.mark.parametrize(
    "case,state,expected,budget,value",
    [
        ("missing", "TIMEOUT", "segment", ".gym_accumulated_walltime", "86400"),
        ("infra", "FAILED", "retry", ".gym_accumulated_walltime", "86400"),
        ("infra", "FAILED", "retry", ".gym_infra_retries", "3"),
    ],
)
def test_another_client_device_number_keeps_verified_work_and_fresh_budgets(
    tmp_path, monkeypatch, case, state, expected, budget, value
):
    _saved_run(tmp_path, monkeypatch, case)
    admission.prepare_continuation(str(tmp_path), "100")
    original_stat = Path.stat

    def other_client_stat(path, *args, **kwargs):
        info = original_stat(path, *args, **kwargs)
        if path == tmp_path:
            fields = {name: getattr(info, name) for name in dir(info) if name.startswith("st_")}
            fields["st_dev"] += 1000
            return SimpleNamespace(**fields)
        return info

    monkeypatch.setattr(Path, "stat", other_client_stat)
    assert continuation_admission(str(tmp_path), 3, 86400, "1:0", "100", state, prepared_evidence=True) == expected
    (tmp_path / budget).write_text(value)
    assert continuation_admission(str(tmp_path), 3, 86400, "1:0", "100", state, prepared_evidence=True) == "stop"


def test_replacing_the_run_directory_at_the_same_path_cannot_reuse_evidence(tmp_path, monkeypatch):
    _saved_run(tmp_path, monkeypatch)
    admission.prepare_continuation(str(tmp_path), "100")
    moved = tmp_path.with_name(tmp_path.name + "-original")
    tmp_path.rename(moved)
    shutil.copytree(moved, tmp_path)
    with pytest.raises(ValueError, match="directory or installed runtime"):
        admission.read_prepared_continuation(tmp_path, "100")


def test_cpu_memory_must_be_selected_explicitly():
    with pytest.raises(ValueError, match="memory"):
        ResumeConfig.model_validate({"cpu_admission": {"partition": "cpu", "qos": "cpu-normal"}})


@pytest.mark.parametrize("memory", [None, "", "0", "0G", "UNLIMITED"])
def test_cpu_memory_rejects_unspecified_or_unbounded_requests(memory):
    with pytest.raises(ValueError, match="memory"):
        CpuAdmissionConfig(partition="cpu", qos="cpu-normal", memory=memory)


def test_local_directory_change_during_gpu_admission_is_still_rejected(tmp_path, monkeypatch):
    _saved_run(tmp_path, monkeypatch)
    admission.prepare_continuation(str(tmp_path), "100")
    original_collect, original_stat = admission._collect, Path.stat
    changed = False

    def after_collect(*args, **kwargs):
        nonlocal changed
        fresh = original_collect(*args, **kwargs)
        changed = True
        return fresh

    def changed_directory_stat(path, *args, **kwargs):
        info = original_stat(path, *args, **kwargs)
        if path == tmp_path and changed:
            fields = {name: getattr(info, name) for name in dir(info) if name.startswith("st_")}
            fields["st_dev"] += 1000
            return SimpleNamespace(**fields)
        return info

    monkeypatch.setattr(admission, "_collect", after_collect)
    monkeypatch.setattr(Path, "stat", changed_directory_stat)
    with pytest.raises(ValueError, match="directory changed during GPU admission"):
        admission.read_prepared_continuation(tmp_path, "100")


def test_old_client_local_identity_format_is_not_reused(tmp_path, monkeypatch):
    _saved_run(tmp_path, monkeypatch)
    admission.prepare_continuation(str(tmp_path), "100")
    target = tmp_path / ".gym_continuation_evidence.100.json"
    saved = json.loads(target.read_text())
    info = tmp_path.stat()
    saved.update(version=1, job_identity=[str(tmp_path.resolve()), info.st_dev, info.st_ino])
    target.write_text(json.dumps(saved))
    monkeypatch.setattr(admission, "_collect", lambda *a, **k: pytest.fail("incompatible evidence triggered a scan"))
    assert continuation_admission(str(tmp_path), 3, 86400, "1:0", "100", prepared_evidence=True) == "stop"


def test_missing_preparation_stops_without_gpu_full_scan(tmp_path, monkeypatch):
    _saved_run(tmp_path, monkeypatch)
    monkeypatch.setattr(admission, "_collect", lambda *a, **k: pytest.fail("missing handoff fell back to full read"))
    assert continuation_admission(str(tmp_path), 3, 86400, "1:0", "100", prepared_evidence=True) == "stop"


def test_second_cpu_job_does_not_overwrite_prepared_evidence(tmp_path, monkeypatch):
    _saved_run(tmp_path, monkeypatch)
    admission.prepare_continuation(str(tmp_path), "100")
    target = tmp_path / ".gym_continuation_evidence.100.json"
    before = target.read_bytes()
    with pytest.raises(FileExistsError):
        admission.prepare_continuation(str(tmp_path), "100")
    assert target.read_bytes() == before
    assert target.stat().st_mode & 0o777 == 0o600


def test_cpu_preparation_waits_outside_gpu_chain(tmp_path):
    cpu = cpu_admission_prologue(
        CpuAdmissionConfig(partition="cpu", qos="cpu-normal", memory="32G"),
        account="test",
        job_dir=tmp_path,
        command="true",
    )
    result = _run_prologue(
        tmp_path, ResumeConfig(), None, cpu_admission=cpu, admission_command="false", sentinel_id="1001"
    )
    assert "REACHED_WORK" in result.stdout, result.stdout + result.stderr
    calls = (tmp_path / "sbatch_calls").read_text().splitlines()
    assert len(calls) == 3
    assert "--dependency=afternotok:200" in calls[0] and ".gym_admission.200.sh" in calls[0]
    assert "--dependency=afterok:997" in calls[1] and "job.sh" in calls[1]
    assert "--dependency=afterok:997,afterany:999" in calls[2]
    # The CPU allocation is not a work allocation and has not reset or charged any retry or rollout attempt.
    assert (tmp_path / ".gym_job_chain").read_text().strip() == "200"
    assert not (tmp_path / ".gym_infra_retries").exists()
    script = (tmp_path / ".gym_admission.200.sh").read_text()
    assert '#SBATCH --partition="cpu"' in script
    assert '#SBATCH --gres="none"' in script
    assert "#SBATCH --reservation" not in script


def test_unconfigured_resume_retains_saved_config_shape():
    assert "cpu_admission" not in ResumeConfig().model_dump()


@pytest.mark.parametrize("walltime", ["UNLIMITED", "00:00:00", "0-00:00:00"])
def test_cpu_preparation_requires_a_finite_positive_time_limit(walltime):
    with pytest.raises(ValueError):
        CpuAdmissionConfig(partition="cpu", qos="cpu-normal", memory="32G", walltime=walltime)


def test_config_change_during_cpu_collection_refuses_preparation(tmp_path, monkeypatch):
    _saved_run(tmp_path, monkeypatch)
    original = admission._collect

    def collect(job, **kwargs):
        evidence = original(job, **kwargs)
        (job / "resolved-config.yaml").write_text("changed: true\n")
        return evidence

    monkeypatch.setattr(admission, "_collect", collect)
    with pytest.raises(ValueError, match="sources changed during CPU"):
        admission.prepare_continuation(str(tmp_path), "100")
    assert not (tmp_path / ".gym_continuation_evidence.100.json").exists()


def test_gpu_verifies_two_byte_passes_without_parsing_outcomes(tmp_path, monkeypatch):
    output = _saved_run(tmp_path, monkeypatch)
    admission.prepare_continuation(str(tmp_path), "100")
    original = Path.open
    reads = []

    def opened(path, *args, **kwargs):
        if path == output:
            reads.append(args)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    admission.read_prepared_continuation(tmp_path, "100")
    assert reads == [("rb",), ("rb",)]
    # Run the real isolated collector with a tripwire on every outcome-body open. Accounting must not touch one.
    tripwire = (
        "import builtins, os\noriginal_open = builtins.open\n"
        "def guarded_open(path, *args, **kwargs):\n"
        "    if isinstance(path, (str, bytes, os.PathLike)) and os.path.basename(path) in "
        "('rollouts.jsonl', 'rollouts_failures.jsonl', 'rollouts_materialized_inputs.jsonl'):\n"
        "        raise SystemExit('accounting opened outcome history')\n"
        "    return original_open(path, *args, **kwargs)\n"
        "builtins.open = guarded_open\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            tripwire + admission.COLLECT_SCRIPT,
            str(tmp_path),
            "[]",
            "{}",
            "--admission-accounting",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["accounting_snapshot"] is not None


def test_outcome_change_during_accounting_is_rejected(tmp_path, monkeypatch):
    output = _saved_run(tmp_path, monkeypatch)
    admission.prepare_continuation(str(tmp_path), "100")
    original = admission._collect

    def collect(job, **kwargs):
        evidence = original(job, **kwargs)
        with output.open("a") as file:
            file.write("\n")
        return evidence

    monkeypatch.setattr(admission, "_collect", collect)
    with pytest.raises(ValueError, match="sources changed during accounting"):
        admission.read_prepared_continuation(tmp_path, "100")


def test_requeued_chain_keeps_fresh_terminal_accounting_with_prepared_evidence(tmp_path, monkeypatch):
    _requeued_chain(tmp_path, _TERMINAL, chain="100\n")
    (tmp_path / "job.sh").write_text("#!/bin/bash\n")
    (tmp_path / "resolved-config.yaml").write_text("{}\n")
    admission.prepare_continuation(str(tmp_path), "100")
    (tmp_path / ".gym_job_chain").write_text("100\n777\n")
    monkeypatch.setenv(CHAIN_ACCOUNTING_ENV, _TERMINAL)
    expected = continuation_admission(str(tmp_path), 3, 57600, "1:0", "100", REQUEUE_RECONCILE_STATE)
    assert expected == "retry"
    monkeypatch.setattr(RolloutStore, "read", lambda *a, **k: pytest.fail("requeue parsed the Store on GPUs"))
    assert (
        continuation_admission(str(tmp_path), 3, 57600, "1:0", "100", REQUEUE_RECONCILE_STATE, prepared_evidence=True)
        == expected
    )


def test_incomplete_source_binding_cannot_authorize_work(tmp_path, monkeypatch):
    _saved_run(tmp_path, monkeypatch)
    admission.prepare_continuation(str(tmp_path), "100")
    target = tmp_path / ".gym_continuation_evidence.100.json"
    value = json.loads(target.read_text())
    del value["source_digests"]["artifacts/rollouts.jsonl"]
    target.write_text(json.dumps(value))
    assert continuation_admission(str(tmp_path), 3, 86400, "1:0", "100", prepared_evidence=True) == "stop"


def test_no_eligible_work_cancels_cpu_successor_and_sentinel(tmp_path):
    cpu = cpu_admission_prologue(
        CpuAdmissionConfig(partition="cpu", qos="cpu-normal", memory="32G"),
        account="test",
        job_dir=tmp_path,
        command="true",
    )
    result = _run_prologue(tmp_path, ResumeConfig(), None, cpu_admission=cpu, driver="(exit 76)", sentinel_id="998")
    assert result.returncode == 76, result.stdout + result.stderr
    assert _scancel_calls(tmp_path) == ["998", "997", "999"]


@pytest.mark.parametrize("lost_reply", [False, True])
def test_cpu_submission_failure_never_queues_gpu_and_preserves_unknown_claim(tmp_path, lost_reply):
    cpu = cpu_admission_prologue(
        CpuAdmissionConfig(partition="cpu", qos="cpu-normal", memory="32G"),
        account="test",
        job_dir=tmp_path,
        command="true",
    )
    result = _run_prologue(
        tmp_path,
        ResumeConfig(),
        None,
        cpu_admission=cpu,
        sbatch_fails=not lost_reply,
        sbatch_loses_reply=lost_reply,
    )
    assert "REACHED_WORK" in result.stdout, result.stdout + result.stderr
    assert len((tmp_path / "sbatch_calls").read_text().splitlines()) == 1
    assert (tmp_path / ".gym_followup_queued.200").read_text() == ""
    assert "unknown" in (tmp_path / ".gym_chain_incomplete").read_text().lower()
    # A requeued parent cannot mistake the pending CPU allocation for a GPU successor.
    again = _run_prologue(
        tmp_path, ResumeConfig(), None, cpu_admission=cpu, restart_count="1", admission_command="false"
    )
    assert "REACHED_WORK" not in again.stdout
    assert len((tmp_path / "sbatch_calls").read_text().splitlines()) == 1


def test_nested_submission_discards_allocation_overrides_only(tmp_path):
    cpu = cpu_admission_prologue(
        CpuAdmissionConfig(partition="cpu", qos="cpu-normal", memory="32G"),
        account="test",
        job_dir=tmp_path,
        command="true",
    )
    script = tmp_path / "check.sh"
    script.write_text(
        'OUTPUT_DIR="$PWD"\n'
        + cpu
        + '\nsbatch() { printf "%s|%s|%s|%s|%s" "${SLURM_TRES_PER_TASK-unset}" '
        + '"${SBATCH_GRES-unset}" "${SRUN_CPUS_PER_TASK-unset}" "$SLURM_CONF" "$APPLICATION_SETTING"; }\n'
        + "_gym_admission_sbatch --version\n"
    )
    env = dict(
        os.environ,
        SLURM_JOB_ID="200",
        SLURM_TRES_PER_TASK="cpu=4",
        SBATCH_GRES="gpu:8",
        SRUN_CPUS_PER_TASK="4",
        SLURM_CONF="/configured/slurm.conf",
        APPLICATION_SETTING="kept",
    )
    result = subprocess.run(["bash", str(script)], cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    assert result.stdout == "unset|unset|unset|/configured/slurm.conf|kept"


def test_gpu_submission_refusal_does_not_duplicate_the_claimed_cpu_job(tmp_path):
    cpu = cpu_admission_prologue(
        CpuAdmissionConfig(partition="cpu", qos="cpu-normal", memory="32G"),
        account="test",
        job_dir=tmp_path,
        command="true",
    )
    script = 'OUTPUT_DIR="$PWD"; SLURM_JOB_ID=200; _this_script="$PWD/job.sh"\n' + cpu
    script += """
sbatch() {
    echo "$*" >> "$OUTPUT_DIR/submissions"
    if [[ "$*" == *".gym_admission."* ]]; then echo "Submitted batch job 997";
    else echo "sbatch: error: Invalid account" >&2; return 1; fi
}
_gym_submit_followup
_gym_submit_followup
"""
    result = subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1
    assert "already claimed" in result.stdout
    assert (tmp_path / ".gym_admission_queued.200").read_text() == "997\n"
    assert len((tmp_path / "submissions").read_text().splitlines()) == 2


def test_generated_cpu_and_gpu_commands_execute_same_installed_reader(tmp_path, monkeypatch):
    _saved_run(tmp_path, monkeypatch)
    config = SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {"cluster": {"type": "slurm", "account": "work-account"}},
            "driver": {
                "container": "installed-gym:test",
                "benchmarks": {
                    "task": {
                        "resumable": {
                            "cpu_admission": {
                                "partition": "cpu",
                                "qos": "cpu-normal",
                                "account": "read-account",
                                "memory": "32G",
                            }
                        }
                    }
                },
            },
            "job": {"output_path": str(tmp_path.parent)},
        }
    )
    script = build_sbatch_script(config, "task", config.driver.benchmarks["task"], config.compute["cluster"], tmp_path)
    (tmp_path / "job.sh").write_text(script)
    bin_dir = tmp_path / "transport"
    bin_dir.mkdir()
    stub = bin_dir / "srun"
    stub.write_text(
        '#!/bin/bash\necho "$*" >> "$TRANSPORT_LOG"\nwhile [[ $1 == --* ]]; do shift; done\n'
        + "export PATH="
        + shlex.quote(str(Path(sys.executable).parent))
        + ":$PATH\n"
        + "export PYTHONPATH="
        + shlex.quote(str(Path(__file__).resolve().parents[3]))
        + '\nexec "$@"\n'
    )
    stub.chmod(0o755)
    # Materialize the CPU script through the real prologue, faking only Slurm transport.
    start = script.index("# CPU admission is outside")
    end = script.index('_gym_sentinel_for="', start)
    helpers = script[start:end]
    bootstrap = 'OUTPUT_DIR="$PWD"\n' + helpers + "\n_gym_submit_followup\n"
    (tmp_path / "bootstrap.sh").write_text(bootstrap)
    (tmp_path / ".gym_followup_queued.100").write_text("999")
    for name, body in {"sbatch": 'echo "Submitted batch job 999"', "sacct": "echo TIMEOUT"}.items():
        path = bin_dir / name
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{bin_dir}:{os.environ['PATH']}",
        SLURM_JOB_ID="100",
        TRANSPORT_LOG=str(tmp_path / "transport.log"),
    )
    subprocess.run(
        ["bash", str(tmp_path / "bootstrap.sh")], cwd=tmp_path, env=env, capture_output=True, text=True, check=True
    )
    prepared = subprocess.run(
        ["bash", str(tmp_path / ".gym_admission.100.sh"), "100"], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert prepared.returncode == 0, prepared.stdout + prepared.stderr
    assert (tmp_path / ".gym_continuation_evidence.100.json").exists()
    assert "--account=read-account" in (tmp_path / "transport.log").read_text()
    start = script.index("_gym_admission_output=$(") + len("_gym_admission_output=$(")
    command = script[start : script.index(") || _gym_stop_incomplete", start)]
    result = subprocess.run(
        ["bash", "-c", "_prev_state=TIMEOUT; _prev_slurm_job_id=100; _gym_exit_code=0:0; " + command],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "__GYM_CONTINUATION:segment" in result.stdout
    assert "--account=work-account" in (tmp_path / "transport.log").read_text()
