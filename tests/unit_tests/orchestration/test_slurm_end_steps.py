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

"""A job cut after its last rollout, and the follow-up that finishes the end steps: whole job scripts, run in turn."""

import contextlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from nemo_gym.artifacts.exporters.base import ExportResult
from nemo_gym.orchestration.api import SubmitConfig
from nemo_gym.orchestration.executors.slurm.resume_script import INCOMPLETE_MARKER_NAME
from nemo_gym.orchestration.executors.slurm.script import build_sbatch_script
from nemo_gym.orchestration.export_step import _result_payload, _write_json_atomically
from tests.unit_tests.orchestration.test_resume_script import (
    _FAKE_SACCT,
    _FAKE_SCANCEL,
    _FAKE_SCONTROL,
    _FAKE_SQUEUE,
    _MLFLOW_CONFIG,
    _finished_run,
)


pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash not installed")

_POLICY = {"type": "vllm", "container": "vllm:latest", "model": "org/model"}
_JUDGE = {"type": "vllm", "container": "vllm:latest", "model": "org/judge", "port": 8100}
_TIERS = {"prefill": {"node_pool": "prefill"}, "decode": {"node_pool": "decode"}}
_TIER_POOL = {"partition": "batch", "nodes": 1, "ntasks_per_node": 1, "gpus_per_node": 1}
_OPEN = "The run is complete, but these end steps are open: "
_FINISH = "Finish them with gym eval resubmit, without --recover."
# `--recover` makes only the exports.
_OPEN_EXPORT = f"{_OPEN}export atif. Finish them with gym eval resubmit, with or without --recover."

# Each fake step appends its name to `calls`. The one named by FAKE_CUT_AT kills the job there, as the time limit does.
_RECORD = """#!/bin/bash
step() { echo "$1" >> "$FAKE_LOG_DIR/calls"; [[ "$1" != "${FAKE_CUT_AT:-}" ]] || kill -KILL 0; }
"""
_FAKES = {
    "sacct": _FAKE_SACCT,
    "scancel": _FAKE_SCANCEL,
    "scontrol": _FAKE_SCONTROL,
    "squeue": _FAKE_SQUEUE,
    # The follow-up of job N is N + 100, and that follow-up's sentinel N + 101.
    "sbatch": """#!/bin/bash
if [[ -n "${FAKE_SBATCH_REFUSES:-}" ]]; then echo "sbatch: error: QOSMaxSubmitJobPerUserLimit" >&2; exit 1; fi
echo "Submitted batch job $((SLURM_JOB_ID + 100 ${GYM_FOLLOWUP_SENTINEL:++ 1}))"
""",
    "sleep": "#!/bin/bash\nexec /bin/sleep 0.05\n",
    # A health check passes only once this job has started a service.
    "curl": """#!/bin/bash\ngrep -qs "^service " "$FAKE_LOG_DIR/calls"\n""",
    # The driver step runs its own entrypoint, without the container; a service only stays up.
    "srun": _RECORD
    + """options="$*"
case "$options" in
    *--output=logs/driver-*) while [[ "$1" == --* ]]; do shift; done; exec "$@" ;;
    *--output=logs/*) log=${options#*--output=logs/}; step "service ${log%%-$SLURM_JOB_ID.*}"; exec /bin/sleep 600 ;;
    *) echo "unexpected step: $options"; exit 1 ;;
esac
""",
    "gym": _RECORD
    + """case "$1 $2" in
    "eval prepare") step "eval prepare" ;;
    "eval run")
        # Opening the run's Store records the job in the coverage report.
        report=$NEMO_GYM_BENCH_DIR/artifacts/rollouts_coverage.json
        sed 's/"allocation_id": [^,]*/"allocation_id": "'"$SLURM_JOB_ID"'"/' "$report" > "$report.tmp"
        mv "$report.tmp" "$report"
        echo "$*" > "$FAKE_LOG_DIR/eval_run"; step "eval run" ;;
    "eval reverify")
        options="$*"; output=${options#*--output }; output=${output%% *}; name=${output##*/rollouts_}; resume=""
        failures=${output%.jsonl}_failures.jsonl
        if [[ "$options" == *" --resume" ]]; then resume=" --resume"
        elif [[ -e "$output" || -e "$failures" ]]; then echo "Output file already exists"; exit 1; fi
        if [[ -n "${FAKE_REVERIFY_FAILURE_KIND:-}" ]]; then
            step "reverify ${name%.jsonl}$resume"; echo "$FAKE_REVERIFY_FAILURE_KIND" > "$GYM_DRIVER_FAILURE_FILE"; exit 1
        fi
        # A judgment that fails goes to the failures file, and the command still exits 0.
        : >> "$output"; : >> "$failures"
        if [[ -n "${FAKE_JUDGE_FAILS:-}" ]]; then echo '{"_ng_failure_class": "judge_failed"}' >> "$failures"
        else echo '{"reward": 0.0}' >> "$output"; fi
        step "reverify ${name%.jsonl}$resume" ;;
esac
""",
    # `python3 -m nemo_gym.orchestration.export_step NAME ...`, with the result file the export step keeps. The job
    # script's own `python3 -c` is real.
    "python3": _RECORD
    + f"""[[ "$1" != -c ]] || exec {shlex.quote(sys.executable)} "$@"\n"""
    + """for arg in "$@"; do case "$arg" in +result_json_fpath=*) result=${arg#*=} ;; esac; done
echo '{"state": "running"}' > "$result"
step "export $3"
echo '{"state": "succeeded"}' > "$result"
""",
}


@pytest.fixture
def bench(tmp_path, monkeypatch, request) -> Path:
    """The job directory of a submitted benchmark whose two rollouts are both final, with the fake tools beside it.

    The run configures no MLflow export, unless a test gives other settings of `_finished_run`.
    """
    bench = tmp_path / "run" / "b"
    _finished_run(bench, monkeypatch, **getattr(request, "param", {"config": "num_repeats: 1\n", "receipt": None}))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in _FAKES.items():
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    return bench


def _submit(bench: Path, *, judge: bool = False, tiers: bool = False, **benchmark) -> None:
    """Write the benchmark's job.sh, by default with one reverify step and one export.

    `judge` serves a judge too, and `tiers` splits the policy into a prefill and a decode tier.
    """
    policy, compute = _POLICY, {"type": "slurm", "account": "acct"}
    if tiers:
        policy = {**_POLICY, "type": "vllm_pd", **_TIERS}
        compute["node_pools"] = dict.fromkeys(_TIERS, _TIER_POOL)
    config = SubmitConfig.model_validate(
        {
            "services": {"policy": policy, **({"judge": _JUDGE} if judge else {})},
            "compute": {"cluster": compute},
            "driver": {
                "container": "gym:latest",
                "policy_model": "policy",
                "benchmarks": {
                    "b": {
                        "run": {},
                        "resumable": True,
                        "reverify": {"second_pass": {"config": ["judge.yaml"]}},
                        "export": {"atif": {"agent_version": "1"}},
                        **benchmark,
                    }
                },
            },
            "job": {"output_path": str(bench.parent.parent)},
            "otel": {"enabled": False},
        }
    )
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["cluster"], bench)
    (bench / "job.sh").write_text(script)


def _run_job(
    bench: Path, job_id: str, *, after: str | None = None, state: str = "TIMEOUT", cut_at: str = "", **extra_env: str
) -> tuple[subprocess.CompletedProcess, list[str]]:
    """Run job.sh as job `job_id`, the follow-up of job `after` that ended in `state`: its result, and the steps it ran.

    `cut_at` names the step in which the time limit ends the job.
    """
    log_dir = bench / f"fake-{job_id}"
    log_dir.mkdir()
    env = {
        "PATH": f"{bench.parent.parent / 'bin'}:/usr/bin:/bin",
        "SLURM_JOB_ID": job_id,
        "FAKE_LOG_DIR": str(log_dir),
        "FAKE_STATE": state,
        "FAKE_ELAPSED": "14400",
        "FAKE_CUT_AT": cut_at,
        **extra_env,
    }
    # A file, not a pipe: a service still running when the script exits would hold a pipe open.
    with (log_dir / "job.out").open("w") as out:
        process = subprocess.Popen(
            ["bash", "job.sh", *([after] if after else [])],
            stdout=out,
            stderr=subprocess.STDOUT,
            cwd=bench,
            env=env,
            start_new_session=True,
        )
        try:
            returncode = process.wait(timeout=60)
        finally:
            # Slurm stops the steps a job leaves running; here they are killed with the job's group.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
    calls = log_dir / "calls"
    steps = calls.read_text().splitlines() if calls.exists() else []
    return subprocess.CompletedProcess(["job.sh"], returncode, (log_dir / "job.out").read_text()), steps


def _export_state(bench: Path, name: str = "atif") -> str:
    return json.loads((bench / "exports" / f"{name}.result.json").read_text())["state"]


def _stop(bench: Path) -> str:
    return (bench / INCOMPLETE_MARKER_NAME).read_text().strip()


def test_a_follow_up_finishes_the_export_the_time_limit_cut(bench):
    _submit(bench)
    cut, steps = _run_job(bench, "100", cut_at="export atif")
    assert steps == ["service policy", "eval run", "reverify second_pass", "export atif"], cut.stdout
    assert cut.returncode == -signal.SIGKILL and _export_state(bench) == "running"

    follow_up, steps = _run_job(bench, "200", after="100")

    # Only the step that was cut runs: no rollout, no model server, and no second reverify pass.
    assert steps == ["export atif"], follow_up.stdout
    assert follow_up.returncode == 0 and _export_state(bench) == "succeeded"
    assert "job 200 runs none and finishes the open end steps: export atif." in follow_up.stdout
    assert not (bench / INCOMPLETE_MARKER_NAME).exists()


def test_a_follow_up_does_nothing_when_every_end_step_has_a_good_result(bench):
    _submit(bench)
    _run_job(bench, "100")

    follow_up, steps = _run_job(bench, "200", after="100")

    assert steps == [] and follow_up.returncode == 0, follow_up.stdout
    assert "job 200 ends the chain with nothing to recover." in follow_up.stdout


def test_a_failed_export_is_open_and_a_skipped_one_is_not(bench):
    _submit(bench, reverify={}, export={"atif": {"agent_version": "1"}, "wandb": {"wandb_project": "p"}})
    _run_job(bench, "100", cut_at="export wandb")
    # The result files as the export step writes them. A state inside an export's own detail is not its result.
    for name, result in {
        "atif": ExportResult.failed("refused", state="succeeded"),
        "wandb": ExportResult.skipped(reason="nothing to export"),
    }.items():
        _write_json_atomically(bench / "exports" / f"{name}.result.json", _result_payload(result))

    follow_up, _ = _run_job(bench, "200", after="100")

    assert "finishes the open end steps: export atif." in follow_up.stdout


def test_a_forced_reverify_step_that_succeeded_is_not_open(bench):
    _submit(bench)
    _run_job(bench, "100", cut_at="export atif")
    # `gym eval reverify` prefixes the name of its output when `force` overrides a server's reverify mode.
    output = bench / "artifacts" / "rollouts_second_pass.jsonl"
    output.rename(output.with_name(f"unsafe_{output.name}"))

    follow_up, steps = _run_job(bench, "200", after="100")

    assert steps == ["export atif"], follow_up.stdout


def test_a_follow_up_resumes_the_reverify_step_the_time_limit_cut(bench):
    _submit(bench)
    _run_job(bench, "100", cut_at="reverify second_pass")

    follow_up, steps = _run_job(bench, "200", after="100")

    # The judge is not served by this job, so no service starts.
    assert steps == ["reverify second_pass --resume", "export atif"], follow_up.stdout
    assert "finishes the open end steps: reverify second_pass, export atif." in follow_up.stdout


def test_a_reverify_step_with_failed_judgments_is_open(bench):
    _submit(bench)
    _run_job(bench, "100", cut_at="export atif", FAKE_JUDGE_FAILS="1")

    follow_up, steps = _run_job(bench, "200", after="100")

    assert steps == ["reverify second_pass --resume", "export atif"], follow_up.stdout


def test_a_reverify_step_that_failed_does_not_stop_the_follow_up(bench):
    # Its judge's servers did not start in time. For an evaluation this failure kind stops the chain.
    _submit(bench)
    _run_job(bench, "100", cut_at="export atif", FAKE_REVERIFY_FAILURE_KIND="server_spinup_timeout")

    follow_up, steps = _run_job(bench, "200", after="100")

    assert steps == ["reverify second_pass", "export atif"], follow_up.stdout
    assert follow_up.returncode == 0 and _export_state(bench) == "succeeded"


@pytest.mark.parametrize(
    ("cut_at", "steps"),
    [("export atif", []), ("reverify second_pass", ["eval prepare", "reverify second_pass --resume"])],
)
def test_a_follow_up_prepares_the_data_only_for_an_open_reverify_step(bench, cut_at, steps):
    _submit(bench, prepare={"config_paths": "x.yaml"})
    _, first = _run_job(bench, "100", cut_at=cut_at)
    assert "eval prepare" in first

    follow_up, ran = _run_job(bench, "200", after="100")

    assert ran == [*steps, "export atif"], follow_up.stdout


@pytest.mark.parametrize(
    ("cut_at", "overrides", "services"),
    [
        ("reverify second_pass", {}, ["judge"]),
        ("reverify second_pass", {"judge_base_url": "http://localhost:8000/v1"}, ["judge", "policy"]),
        ("reverify second_pass", {"judge_port": 8000}, ["judge", "policy"]),
        ("export atif", {}, []),
    ],
    ids=["reverify-step", "judged-by-the-policy", "judged-by-the-policy-port", "export"],
)
def test_a_follow_up_starts_only_the_services_an_open_end_step_can_use(bench, cut_at, overrides, services):
    _submit(bench, judge=True, reverify={"second_pass": {"config": ["judge.yaml"], "overrides": overrides}})
    _run_job(bench, "100", cut_at=cut_at)

    follow_up, steps = _run_job(bench, "200", after="100")

    assert sorted(step for step in steps if step.startswith("service ")) == [f"service {name}" for name in services]
    assert follow_up.returncode == 0 and _export_state(bench) == "succeeded", follow_up.stdout


def test_a_follow_up_starts_no_tier_of_the_policy_for_a_reverify_step(bench):
    _submit(bench, tiers=True)
    _, first = _run_job(bench, "100", cut_at="reverify second_pass")
    assert {"service policy", "service policy-prefill", "service policy-decode"} < set(first)

    follow_up, steps = _run_job(bench, "200", after="100")

    assert steps == ["reverify second_pass --resume", "export atif"], follow_up.stdout


def test_a_follow_up_finishes_an_evaluation_cut_after_its_last_rollout(bench):
    _submit(bench)
    _run_job(bench, "100", cut_at="eval run")

    follow_up, steps = _run_job(bench, "200", after="100")

    # Only `gym eval run`, with its services, writes the scores; it resumes, so it repeats no rollout.
    assert steps == ["service policy", "eval run", "reverify second_pass", "export atif"], follow_up.stdout
    assert (
        "finishes the open end steps: evaluation (scores, health report, MLflow export), reverify second_pass, "
        "export atif." in follow_up.stdout
    )


def test_a_run_without_any_export_still_finishes_its_evaluation(bench):
    # "No export is open" must not pass for "the evaluation finished".
    _submit(bench, export={})
    _run_job(bench, "100", cut_at="eval run")

    follow_up, steps = _run_job(bench, "200", after="100")

    assert steps == ["service policy", "eval run", "reverify second_pass"], follow_up.stdout


def test_a_later_follow_up_finds_the_evaluation_an_earlier_one_finished(bench):
    _submit(bench)
    _run_job(bench, "100", cut_at="eval run")
    _run_job(bench, "200", after="100", cut_at="export atif")

    follow_up, steps = _run_job(bench, "300", after="200")

    assert steps == ["export atif"], follow_up.stdout


def test_an_earlier_jobs_success_does_not_cover_a_resubmission_that_was_cut(bench):
    # The resubmission opened the Store again, so the scores of the first job may be out of date.
    _submit(bench)
    _run_job(bench, "100")
    _run_job(bench, "500", cut_at="eval run", GYM_RESUBMIT="1")

    follow_up, _ = _run_job(bench, "600", after="500")

    assert "finishes the open end steps: evaluation (scores, health report, MLflow export)." in follow_up.stdout


@pytest.mark.parametrize("recorded", [{}, {"allocation_id": None}], ids=["older-gym", "no-job-id"])
def test_a_report_that_does_not_name_its_job_is_the_previous_jobs(bench, recorded):
    _submit(bench)
    _run_job(bench, "100", cut_at="export atif")
    report = bench / "artifacts" / "rollouts_coverage.json"
    coverage = json.loads(report.read_text())
    del coverage["allocation_id"]
    report.write_text(json.dumps({**coverage, **recorded}, indent=2))

    follow_up, steps = _run_job(bench, "200", after="100")

    assert steps == ["export atif"], follow_up.stdout


def test_finishing_the_evaluation_never_starts_it_fresh(bench):
    # A fresh start deletes the rollouts, so the follow-up resumes them whatever the submit config says.
    _submit(bench, run={"resume_from_cache": False})
    _run_job(bench, "100", cut_at="eval run")

    _run_job(bench, "200", after="100")

    assert (bench / "fake-200" / "eval_run").read_text().split()[-1] == "++resume_from_cache=True"


@pytest.mark.parametrize(
    "bench",
    [{"receipt": "current"}, {"receipt": "current", "config": f"{_MLFLOW_CONFIG}mlflow_tracking_required: false\n"}],
    indirect=True,
    ids=["export-required", "export-optional"],
)
def test_a_current_mlflow_receipt_says_the_evaluation_finished(bench):
    # The limit hit between the receipt and the success marker. Running the evaluation again would rewrite the scores
    # the receipt binds, and the receipt is never replaced.
    _submit(bench)
    _run_job(bench, "100", cut_at="eval run")

    follow_up, steps = _run_job(bench, "200", after="100")

    assert steps == ["reverify second_pass", "export atif"], follow_up.stdout
    assert follow_up.returncode == 0 and "job 200 ends the chain with nothing to recover." in follow_up.stdout


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        ("CANCELLED by 1000", "Previous job 100 was cancelled."),
        ("FAILED", "Previous job 100 ended FAILED without an infrastructure cause."),
        ("OUT_OF_MEMORY", "Previous job 100 ended OUT_OF_MEMORY without an infrastructure cause."),
        # Not recorded as unknown accounting: that refuses the resubmission the stop asks for.
        ("RUNNING", "Previous job state is unknown or nonterminal; refusing to resume."),
    ],
)
def test_a_job_that_stops_the_chain_names_the_open_end_steps(bench, state, reason):
    _submit(bench)
    _run_job(bench, "100", cut_at="export atif")

    follow_up, steps = _run_job(bench, "200", after="100", state=state)

    assert steps == [] and follow_up.returncode == 1, follow_up.stdout
    assert _stop(bench) == f"{reason} {_OPEN_EXPORT}"
    # Every rollout is final, so nothing may say that rollouts are missing or open.
    assert "rollouts missing" not in follow_up.stdout and "Run incomplete" not in follow_up.stdout


@pytest.mark.parametrize(
    ("cut_at", "kind", "open_note"),
    [
        (
            "eval run",
            "server_spinup_timeout",
            f"{_OPEN}evaluation (scores, health report, MLflow export), export atif. {_FINISH}",
        ),
        ("export atif", "driver_install_failed", _OPEN_EXPORT),
    ],
)
def test_a_driver_that_failed_before_the_end_steps_stops_the_chain(bench, cut_at, kind, open_note):
    _submit(bench, reverify={})
    _run_job(bench, "100", cut_at=cut_at)
    (bench / ".gym_driver_failure.100").write_text(f"{kind}\n")

    follow_up, steps = _run_job(bench, "200", after="100", state="FAILED")

    assert steps == [] and follow_up.returncode == 1, follow_up.stdout
    assert _stop(bench).startswith(f"Previous job 100 ended FAILED: {kind}: ")
    assert _stop(bench).endswith(f". {open_note}")


def test_a_refused_follow_up_names_the_open_end_steps(bench):
    # Nothing continues the chain when the time limit cuts this job too.
    _submit(bench)
    _run_job(bench, "100", cut_at="export atif")

    follow_up, _ = _run_job(bench, "200", after="100", cut_at="export atif", FAKE_SBATCH_REFUSES="1")

    assert _stop(bench).startswith("follow_up_submission_refused: ") and _stop(bench).endswith(_OPEN_EXPORT)
    assert "continue with gym eval resubmit --recover" not in follow_up.stdout


def test_a_resubmission_finishes_the_end_steps_a_stop_named(bench):
    # Running the evaluation again would change the saved config its MLflow receipt binds.
    _submit(bench)
    _run_job(bench, "100", cut_at="export atif")
    _run_job(bench, "200", after="100", state="CANCELLED")
    assert _stop(bench).endswith(_OPEN_EXPORT)

    resubmitted, steps = _run_job(bench, "500", GYM_RESUBMIT="1")

    assert steps == ["export atif"] and resubmitted.returncode == 0, resubmitted.stdout
    assert _export_state(bench) == "succeeded" and not (bench / INCOMPLETE_MARKER_NAME).exists()


def test_a_resubmission_finishes_the_evaluation_a_stop_named(bench):
    # It answers the stop, so it only resumes: failed rollouts get no new attempts.
    _submit(bench)
    _run_job(bench, "100", cut_at="eval run")
    _run_job(bench, "200", after="100", state="CANCELLED")

    resubmitted, steps = _run_job(bench, "500", GYM_RESUBMIT="1")

    assert steps == ["service policy", "eval run", "reverify second_pass", "export atif"], resubmitted.stdout
    command = (bench / "fake-500" / "eval_run").read_text()
    assert "++resume_from_cache=True" in command and "++resubmit=True" not in command


def test_any_other_resubmission_runs_the_evaluation_again(bench):
    # It gives failed rollouts a fresh attempt budget, also when the operator wants a repeated export with it.
    _submit(bench)
    _run_job(bench, "100")
    (bench / "exports" / "atif.result.json").unlink()

    resubmitted, steps = _run_job(bench, "500", GYM_RESUBMIT="1")

    assert steps == ["service policy", "eval run", "export atif"], resubmitted.stdout
    assert "++resubmit=True" in (bench / "fake-500" / "eval_run").read_text()


def test_end_steps_that_never_finish_spend_the_infra_retries(bench):
    _submit(bench, resumable={"max_retries": 1})
    _run_job(bench, "100", cut_at="export atif")
    # The first follow-up is a planned segment. Each later one repeats a segment that finished nothing.
    for job, previous in (("200", "100"), ("300", "200")):
        follow_up, steps = _run_job(bench, job, after=previous, cut_at="export atif")
        assert steps == ["export atif"], follow_up.stdout

    follow_up, steps = _run_job(bench, "400", after="300")

    assert steps == [] and follow_up.returncode == 1, follow_up.stdout
    assert _stop(bench) == f"Infra retry limit (1) reached. Stopping. {_OPEN_EXPORT}"


@pytest.mark.parametrize(
    ("max_walltime", "reason"),
    [
        ("04:00:00", "Accumulated walltime (14400s) reached max_walltime cap (04:00:00 = 14400s)."),
        ("04:00:30", "Less than one minute remains in the walltime budget (14400s of 14430s)."),
    ],
)
def test_a_spent_walltime_budget_names_the_open_end_steps(bench, max_walltime, reason):
    _submit(bench, resumable={"max_walltime": max_walltime})
    _run_job(bench, "100", cut_at="export atif")

    follow_up, steps = _run_job(bench, "200", after="100")

    assert steps == [] and follow_up.returncode == 1, follow_up.stdout
    assert _stop(bench) == f"{reason} {_OPEN_EXPORT}"


def test_a_sentinel_finishes_the_end_steps_when_the_follow_up_died_before_its_prologue(bench):
    _submit(bench)
    _run_job(bench, "100", cut_at="export atif")

    sentinel, steps = _run_job(
        bench, "201", after="100", GYM_FOLLOWUP_SENTINEL="200", FAKE_FOLLOWUP="200", FAKE_FOLLOWUP_ELAPSED="14"
    )

    assert steps == ["export atif"] and sentinel.returncode == 0, sentinel.stdout
    assert "Infra retry 1/3..." in sentinel.stdout


def test_a_sentinel_of_a_cancelled_follow_up_names_the_open_end_steps(bench):
    _submit(bench)
    _run_job(bench, "100", cut_at="reverify second_pass")

    sentinel, steps = _run_job(
        bench, "201", after="100", GYM_FOLLOWUP_SENTINEL="200", FAKE_FOLLOWUP="200", FAKE_FOLLOWUP_ELAPSED="0"
    )

    assert steps == [] and sentinel.returncode == 0, sentinel.stdout
    assert _stop(bench).endswith(f"the chain stopped. {_OPEN}reverify second_pass, export atif. {_FINISH}")
