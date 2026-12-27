# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from nemo_gym.eval.recovery.decision import (
    RecoveryAction,
    RecoveryDecision,
)
from nemo_gym.eval.recovery.evidence import CollectedEvidence
from nemo_gym.orchestration.api import SubmitConfig
from nemo_gym.orchestration.executors import slurm as sm
from nemo_gym.orchestration.executors.connection import LocalConnection
from nemo_gym.orchestration.executors.private_environment import private_directory
from nemo_gym.orchestration.executors.slurm import chain as slurm_chain
from nemo_gym.orchestration.executors.slurm import executor as slurm_executor
from nemo_gym.orchestration.executors.slurm import judge_job as slurm_judge_job
from nemo_gym.orchestration.executors.slurm import scheduler as slurm_scheduler
from tests.unit_tests.orchestration.test_eval_resubmit import _seed_private_environment
from tests.unit_tests.orchestration.test_slurm_judge_only_job import _rendered_gym_commands, _unrecognized_flags


@pytest.fixture
def login_umask():
    """The usual login umask: what the run's other artifacts are created under, and what sbatch hands to the job."""
    import os

    previous = os.umask(0o022)
    yield 0o022
    os.umask(previous)


@pytest.mark.parametrize(
    "case", ["ok", "large", "first_allocation", "exhausted", "unknown", "incomplete", "stale", "live", "lock"]
)
def test_cpu_rejudge_existing_accounting(tmp_path, monkeypatch, case, login_umask):
    from nemo_gym.eval.recovery.markers import NO_ELIGIBLE_RETRY_REASON

    large = case == "large"
    # A judge failure in the chain's first allocation: no infra retry ran, so .gym_infra_retries was never written,
    # and the job ended its own chain with nothing eligible for another attempt.
    first_allocation = case == "first_allocation"
    if large or first_allocation:
        case = "ok"
    job = tmp_path / "run" / "judge"
    (job / "artifacts").mkdir(parents=True)
    (job / "logs").mkdir()
    cfg = SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {
                "test": {
                    "type": "slurm",
                    "account": "test",
                    "forward_env": ["REJUDGE_API_KEY"],
                    "walltime": "00:05:00",
                    "node_pools": {"cpu": {"partition": "cpu", "gpus_per_node": 0}},
                }
            },
            "driver": {
                "gym_install": {"ref": "a" * 40},
                "benchmarks": {
                    "judge": {
                        "prepare": {"config_paths": ["fixture.yaml"]},
                        # A collection limit counts tasks; the queued re-judge must not inherit it.
                        "run": {"config_paths": ["fixture.yaml"], "limit": 1},
                        "resumable": {"max_retries": 1, "max_walltime": "00:10:00"},
                    }
                },
            },
            "job": {"output_path": str(tmp_path)},
            "otel": {
                "token_env": "REJUDGE_OTEL_TOKEN",
                "endpoint": "https://otel.example",
                "service_name": "rejudge",
            },
        }
    )
    (job.parent / "resolved_config.yaml").write_text("fixture: true\n")
    # Real source/accounting files; the only process-level fakes are the scheduler executables.
    (job / "artifacts/rollouts.jsonl").write_text("fixture\n")
    files = {".gym_job_chain": "10\n", ".gym_infra_retries": "0\n", ".gym_accumulated_walltime": "60\n"}
    if first_allocation:
        del files[".gym_infra_retries"]
        files[".gym_chain_incomplete"] = NO_ELIGIBLE_RETRY_REASON + "\n"
    elif case == "incomplete":
        # Any other marker line, here a continuation that ended before its guard, still refuses.
        files[".gym_chain_incomplete"] = "Continuation 10 started; follow-up not yet queued\n"
    for n, v in files.items():
        (job / n).write_text(v)
    if large:
        with (job / "artifacts/rollouts.jsonl").open("wb") as artifact:
            artifact.truncate(64 * 1024 * 1024)

    def digest(path):
        if not path.exists():
            return None
        with path.open("rb") as artifact:
            return hashlib.file_digest(artifact, "sha256").hexdigest()

    accounting = (".gym_job_chain", ".gym_infra_retries", ".gym_accumulated_walltime", ".gym_chain_incomplete")
    snapshot = {n: digest(job / n) for n in accounting}
    snapshot["resume_config"] = cfg.driver.benchmarks["judge"].resume_config.model_dump_json()
    evidence = CollectedEvidence(
        materialized=[],
        results=[],
        failures=[],
        infra_retries_used=None if first_allocation else 0,
        infra_retries_state="absent" if first_allocation else "ok",
        job_chain=["10"],
        chain_incomplete=".gym_chain_incomplete" in files,
        chain_ended_itself=first_allocation,
        accounted_walltime_s=600 if case == "exhausted" else None if case == "unknown" else 60,
        accounting_snapshot=snapshot,
        source_digests={"rollouts.jsonl": digest(job / "artifacts/rollouts.jsonl")},
    )
    if case == "stale":
        (job / "artifacts/rollouts.jsonl").write_text("changed\n")
    bins = tmp_path / "bin"
    bins.mkdir()
    for name, body in {
        "squeue": ("echo 10" if case == "live" else "true"),
        "sbatch": f"echo call >> {tmp_path}/calls; umask > {tmp_path}/sbatch_umask; env > {tmp_path}/scheduler-env; echo 11",
    }.items():
        f = bins / name
        f.write_text("#!/bin/bash\n" + body + "\n")
        f.chmod(0o755)
    if large:
        # Run the generated admission script normally, rejecting a whole-artifact read in its Python child.
        python = bins / "python3"
        python.write_text(
            f"#!{sys.executable}\n"
            "import sys\nfrom pathlib import Path\n"
            "original = Path.read_bytes\n"
            "def bounded_read(path):\n"
            " if path.name == 'rollouts.jsonl': raise AssertionError('whole rollout read forbidden')\n"
            " return original(path)\n"
            "Path.read_bytes = bounded_read\n"
            "assert sys.argv[1] == '-c'\n"
            "code = sys.argv[2]; sys.argv = ['-c', *sys.argv[3:]]\n"
            "exec(compile(code, '<admission>', 'exec'))\n"
        )
        python.chmod(0o755)

    import os

    monkeypatch.setenv("PATH", str(bins) + ":" + os.environ["PATH"])
    credentials = {"REJUDGE_API_KEY": "new rejudge's key", "REJUDGE_OTEL_TOKEN": "new rejudge telemetry"}
    for name in credentials:
        monkeypatch.setenv(name, "old-value")
    private_before = _seed_private_environment(job, cfg)
    for name, value in credentials.items():
        monkeypatch.setenv(name, value)
    if case == "lock":
        (job / slurm_scheduler._RESUBMIT_LOCK).touch()

    class Conn(LocalConnection):
        def run(self, commands):
            # Config file name is Gym's own constant, made here from the same fixture.
            return subprocess.check_output(["bash", "-c", "\n".join(commands)], text=True, stderr=subprocess.STDOUT)

    record = SimpleNamespace(
        cluster="test",
        hostname=None,
        run_dir=str(job.parent),
        benchmark_job=lambda _: SimpleNamespace(
            job_dir=str(job), model_copy=lambda **kw: SimpleNamespace(job_dir=str(job), job_id=kw["update"]["job_id"])
        ),
        with_benchmark=lambda _: None,
    )
    (job.parent / slurm_chain.RESOLVED_CONFIG_NAME).write_text("fixture: true\n")
    monkeypatch.setattr(slurm_chain, "get_connection", lambda _: Conn())
    monkeypatch.setattr(slurm_judge_job, "get_connection", lambda _: Conn())
    monkeypatch.setattr(slurm_executor, "get_connection", lambda _: Conn())
    monkeypatch.setattr(slurm_chain, "installed_gym_commit", lambda: "a" * 40)
    monkeypatch.setattr(slurm_judge_job, "installed_gym_commit", lambda: "a" * 40)
    monkeypatch.setattr(slurm_executor, "installed_gym_commit", lambda: "a" * 40)
    monkeypatch.setattr(sm.SlurmExecutor, "_saved_config", staticmethod(lambda *a: cfg))
    decision = RecoveryDecision(
        action=RecoveryAction.REVERIFY,
        reason="judge only",
        expected=1,
        counts={"judge_recoverable": 1},
        identities={},
        evidence=[],
    )
    monkeypatch.setattr(sm.SlurmExecutor, "recovery_evidence", lambda *a: (decision, evidence))
    monkeypatch.setattr(sm.SlurmExecutor, "persist_record", lambda *a: None)
    if case in ("stale", "live", "lock"):
        with pytest.raises(subprocess.CalledProcessError):
            sm.SlurmExecutor().reverify_judge_failures(record, "judge", decision)
    else:
        out = sm.SlurmExecutor().reverify_judge_failures(record, "judge", decision)
        assert out.ok is (case == "ok")
        if case == "ok":
            # The queued script's `gym eval reverify` parses with the real CLI (a renamed flag would exit 2 there).
            (script,) = job.glob("reverify-*.sh")
            commands = _rendered_gym_commands(script.read_text())
            assert commands and all(_unrecognized_flags(words) == [] for words in commands), commands
            # Model-call capture as a submitted run's job.sh renders it, in the re-judge's own folder.
            [words] = [words for words in commands if words[:3] == ["gym", "eval", "reverify"]]
            assert "+observability_enabled=True" in words, words
            [capture] = [word for word in words if word.startswith("+model_call_capture_dir=")]
            assert "/reverification/" in capture and capture.endswith("/model-calls"), capture
            assert not [word for word in words if word.lstrip("+").startswith("limit=")], words
            # A receipt beside the re-judge's output: the job recomputes the run's metrics and quality summary.
            output = words[words.index("--output") + 1]
            receipt = words[words.index("--settle-receipt") + 1]
            assert receipt == output.rsplit("/", 1)[0] + "/receipt.json", (output, receipt)
    private_after = (private_directory(job) / "environment.json").read_bytes()
    if case != "ok":
        assert private_after == private_before
    else:
        assert private_after != private_before
        payload = json.loads(private_after)
        assert {name: payload["forwarded"][name] for name in credentials} == credentials
        assert payload["roles"]["collector"]["REJUDGE_OTEL_TOKEN"] == "runtime:REJUDGE_OTEL_TOKEN"
        scheduler_env = (tmp_path / "scheduler-env").read_text()
        assert all(name not in scheduler_env for name in credentials)
        assert all(value not in scheduler_env for value in credentials.values())
    assert (tmp_path / "calls").exists() is (case == "ok")

    assert (job / ".gym_infra_retries").exists() is not first_allocation
    if not first_allocation:
        assert (job / ".gym_infra_retries").read_text() == "0\n"
    if case == "ok":
        assert (job / ".gym_job_chain").read_text() == "10\n11\n"
        assert float((job / ".gym_accumulated_walltime").read_text()) == 60
        script = next(job.glob("reverify-*.sh")).read_text()
        assert "gym eval reverify" in script and "--settle-into-source" in script
        # A resources server can read a prepared file when it starts, so the job prepares as the run did.
        assert script.index("gym eval prepare") < script.index("gym eval reverify")
        assert "--withdraw-unresolved-admissions" in script  # dispatched only with no allocation of the run live
        assert "gym eval run" not in script and "afternotok" not in script
        assert '#SBATCH --time="00:05:00"' in script
        # Only the staged driver script is owner-only; the job inherits the caller's umask, so what it creates (the
        # reverification folder and its files) stays readable to the run's other readers.
        (script_path,) = job.glob("reverify-*.sh")
        assert script_path.stat().st_mode & 0o777 == 0o600
        assert (tmp_path / "sbatch_umask").read_text().strip() == "0022"
