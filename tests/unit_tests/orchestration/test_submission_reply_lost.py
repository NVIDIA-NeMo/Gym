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
"""A submission whose reply never arrives: Slurm holds the job, so Gym must still be able to find and cancel it.

The scheduler is a set of stand-ins for sbatch, squeue, sacct and scancel on PATH that share one queue file. The
submit, status and cancel paths run for real over a local connection.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from nemo_gym.cli.main import main
from nemo_gym.orchestration import submit as api
from nemo_gym.orchestration.api import SubmitConfig
from nemo_gym.orchestration.executors.connection import LocalConnection
from nemo_gym.orchestration.executors.slurm import executor as slurm_executor
from nemo_gym.orchestration.executors.slurm.scheduler import _sbatch_command
from nemo_gym.orchestration.jobs import (
    FailureCategory,
    JobState,
    SubmissionRecord,
    load_submission_record,
    restore_index_entry,
)


pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash needed")

# One "id|state|workdir" line per job.
_TOOLS = {
    "sbatch": """#!/bin/bash
[ -z "$REFUSE" ] || { echo "sbatch: error: Batch job submission failed: $REFUSE" >&2; exit 1; }
[ -z "$ON_SBATCH" ] || eval "$ON_SBATCH"
[ -z "$ODD_ANSWER" ] || { echo "$ODD_ANSWER"; exit 0; }
id=$((4200 + $(wc -l < "$QUEUE") + 1))
cat "$(dirname "$(dirname "${@: -1}")")/gym-job.json" > "$QUEUE.seen" 2>/dev/null
echo "$id|RUNNING|$(sed -n 's/^#SBATCH --chdir=//p' "${@: -1}")" >> "$QUEUE"
echo "$id"
""",
    "squeue": """#!/bin/bash
grep '|RUNNING|' "$QUEUE" || true
""",
    "sacct": """#!/bin/bash
while IFS='|' read -r id state _; do case ",$2," in *",$id,"*) echo "$id|$state|0:0" ;; esac; done < "$QUEUE"
""",
    "scancel": """#!/bin/bash
for id; do sed -i "s/^$id|RUNNING/$id|CANCELLED/" "$QUEUE"; done
""",
}


class LosesTheReply(LocalConnection):
    """Nobody reads what a submission's commands print, as when the submitter was killed or its connection dropped."""

    def run(self, commands: list[str]) -> str:
        if not any("sbatch --parsable" in command for command in commands):
            return super().run(commands)
        shell = subprocess.Popen(["bash", "-s"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        shell.stdout.close()
        shell.stdin.write("\n".join(commands))
        shell.stdin.close()
        shell.wait(timeout=30)
        raise RuntimeError("Command failed (ssh commands on login) with exit code 255: Connection closed")


@pytest.fixture
def cluster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir, queue = tmp_path / "bin", tmp_path / "queue"
    bin_dir.mkdir()
    queue.write_text("")
    for name, script in _TOOLS.items():
        (bin_dir / name).write_text(script)
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("QUEUE", str(queue))
    monkeypatch.setattr("nemo_gym.orchestration.jobs.local_index_dir", lambda: tmp_path / "index")
    return queue


def _config(tmp_path: Path, *benchmarks: str) -> SubmitConfig:
    return SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {"cluster": {"type": "slurm", "account": "a", "hostname": None}},
            "driver": {"container": "gym:latest", "benchmarks": {name: {} for name in benchmarks}},
            "job": {"output_path": str(tmp_path / "jobs")},
            "otel": {"enabled": False},
        }
    )


def _lose_the_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(slurm_executor, "get_connection", lambda hostname: LosesTheReply())


def _submit_and_lose_the_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *names: str) -> str:
    """Submit with a connection that drops, restore the connection, and return the submission's id."""
    with monkeypatch.context() as dropped:
        _lose_the_reply(dropped)
        with pytest.raises(RuntimeError):
            api.submit(_config(tmp_path, *names))
    (run_dir,) = (tmp_path / "jobs").iterdir()
    return run_dir.name


def _finish(queue: Path) -> None:
    queue.write_text(queue.read_text().replace("|RUNNING|", "|COMPLETED|"))


def test_a_job_whose_reply_was_lost_is_found_and_cancelled(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym_job_id = _submit_and_lose_the_reply(tmp_path, monkeypatch, "gsm8k")
    assert "4201|RUNNING" in cluster.read_text()

    (before,) = api.status([gym_job_id])
    assert [(job.state, job.job_id) for job in before.jobs] == [(JobState.RUNNING, "4201")]

    after = api.cancel(gym_job_id, "gsm8k")
    assert after.state is JobState.CANCELLED
    assert "4201|CANCELLED" in cluster.read_text()


def test_a_job_that_finished_before_anyone_looked_is_still_found(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym_job_id = _submit_and_lose_the_reply(tmp_path, monkeypatch, "gsm8k")
    _finish(cluster)

    (found,) = api.status([gym_job_id])

    assert [(job.state, job.job_id) for job in found.jobs] == [(JobState.SUCCEEDED, "4201")]


@pytest.mark.parametrize(
    "tool, script", [("sacct", ""), ("sacct", "echo down; exit 1"), ("squeue", "echo down; exit 1")]
)
def test_a_job_keeps_its_id_while_slurm_cannot_say_how_it_ended(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch, tool: str, script: str
) -> None:
    gym_job_id = _submit_and_lose_the_reply(tmp_path, monkeypatch, "gsm8k")
    _finish(cluster)
    (tmp_path / "bin" / tool).write_text(f"#!/bin/bash\n{script}\n")

    (found,) = api.status([gym_job_id])

    assert [(job.state, job.job_id) for job in found.jobs] == [(JobState.UNKNOWN, "4201")]


def test_another_machine_can_restore_the_submission_from_its_run_directory(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym_job_id = _submit_and_lose_the_reply(tmp_path, monkeypatch, "gsm8k")
    shutil.rmtree(tmp_path / "index", ignore_errors=True)
    run_dir = tmp_path / "jobs" / gym_job_id

    restore_index_entry(gym_job_id, run_dir)

    (found,) = api.status([gym_job_id])
    assert found.jobs[0].job_id == "4201"
    saved = SubmitConfig.model_validate(yaml.safe_load((run_dir / "resolved-config.yaml").read_text()))
    assert list(saved.driver.benchmarks) == ["gsm8k"]


def test_a_reply_lost_between_two_benchmarks_separates_the_queued_one_from_the_unknown_one(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym_job_id = _submit_and_lose_the_reply(tmp_path, monkeypatch, "gsm8k", "aime")

    (found,) = api.status([gym_job_id])

    # Nobody can say that the second one was refused, only that Slurm does not have it.
    assert {job.benchmark: job.state for job in found.jobs} == {"gsm8k": JobState.RUNNING, "aime": JobState.UNKNOWN}


def test_the_error_names_the_submission_and_warns_against_submitting_again(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _lose_the_reply(monkeypatch)

    with pytest.raises(RuntimeError) as lost:
        api.submit(_config(tmp_path, "gsm8k"))

    (run_dir,) = (tmp_path / "jobs").iterdir()
    assert f"gym job status {run_dir.name}" in str(lost.value)
    assert str(run_dir) in str(lost.value)
    assert "Connection closed" in str(lost.value)


def test_sweep_can_reconcile_a_job_after_losing_the_slurm_reply(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, "gsm8k").model_dump(mode="json", exclude_unset=True)
    (tmp_path / "submit.yaml").write_text(yaml.safe_dump(config))
    manifest = tmp_path / "sweep.yaml"
    manifest.write_text("cells:\n  baseline: {config: submit.yaml}\n")
    monkeypatch.setattr(sys, "argv", ["gym", "eval", "sweep", "--config", str(manifest)])
    with monkeypatch.context() as dropped:
        _lose_the_reply(dropped)
        with pytest.raises(SystemExit) as error:
            main()

    assert error.value.code == 1
    (journal,) = tmp_path.glob("sweep-*.jsonl")
    receipt = json.loads(journal.read_text().splitlines()[-1])
    assert (receipt["cell"], receipt["status"]) == ("baseline", "unknown")
    (found,) = api.status([receipt["gym_job_id"]])
    assert [(job.state, job.job_id) for job in found.jobs] == [(JobState.RUNNING, "4201")]


def test_the_record_is_complete_before_slurm_is_asked(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = api.submit(_config(tmp_path, "gsm8k"))

    seen = json.loads(Path(f"{cluster}.seen").read_text())
    final = json.loads(record.dumps())
    assert (seen["gym_job_id"], seen["run_dir"]) == (final["gym_job_id"], final["run_dir"])
    assert [(job["job_id"], job["error"]) for job in seen["benchmarks"]] == [(None, None)]
    assert SubmissionRecord.load(seen).failed == []
    # Where the job writes is known by then too.
    assert seen["benchmarks"][0]["artifacts_dir"] == final["benchmarks"][0]["artifacts_dir"] is not None


def test_nothing_is_queued_when_the_record_cannot_be_written(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class CannotWrite(LocalConnection):
        def write_text(self, *args, **kwargs) -> None:
            raise RuntimeError("disk quota exceeded")

    monkeypatch.setattr(slurm_executor, "get_connection", lambda hostname: CannotWrite())

    with pytest.raises(RuntimeError, match="disk quota exceeded"):
        api.submit(_config(tmp_path, "gsm8k"))

    assert cluster.read_text() == ""
    assert not list((tmp_path / "index").glob("*"))


def test_a_confirmed_submission_ends_with_the_same_record_as_before(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = api.submit(_config(tmp_path, "gsm8k", "aime"))

    assert [(job.job_id, job.error) for job in record.benchmarks] == [("4201", None), ("4202", None)]
    assert load_submission_record(record.gym_job_id) == record
    assert (Path(record.run_dir) / "gym-job.json").read_text() == record.dumps()


def test_a_refused_submission_is_still_reported_as_failed(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REFUSE", "Invalid account")

    record = api.submit(_config(tmp_path, "gsm8k"))

    assert "Invalid account" in record.benchmarks[0].error
    (found,) = api.status([record.gym_job_id])
    assert found.jobs[0].state is JobState.FAILED


def test_a_refusal_whose_reply_was_lost_is_reported_with_slurms_own_error(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REFUSE", "Invalid account")
    gym_job_id = _submit_and_lose_the_reply(tmp_path, monkeypatch, "gsm8k")

    (found,) = api.status([gym_job_id])

    assert found.jobs[0].state is JobState.FAILED
    # Nothing was queued, so there is no job to blame and no log to read.
    assert found.jobs[0].failure.category is FailureCategory.ENQUEUE
    assert "Invalid account" in found.jobs[0].failure.message
    assert found.jobs[0].failure.logs is None


@pytest.mark.parametrize(
    "variable, answer",
    [
        ("REFUSE", "Socket timed out on send/recv operation"),
        ("REFUSE", "Transport endpoint is not connected"),
        ("ODD_ANSWER", "4201 and then a warning"),
    ],
)
def test_an_answer_that_does_not_settle_it_is_shown_but_never_called_a_failure(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch, variable: str, answer: str
) -> None:
    # Slurm can queue a job and still report a timeout, so only the queue or accounting may say how it went.
    monkeypatch.setenv(variable, answer)
    gym_job_id = _submit_and_lose_the_reply(tmp_path, monkeypatch, "gsm8k")

    (found,) = api.status([gym_job_id])

    assert found.jobs[0].state is JobState.UNKNOWN
    assert answer in found.jobs[0].detail


def test_a_timeout_gym_did_read_is_not_called_a_failure_either(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REFUSE", "Socket timed out on send/recv operation")
    record = api.submit(_config(tmp_path, "gsm8k"))
    assert "Socket timed out" in record.benchmarks[0].error

    (found,) = api.status([record.gym_job_id])

    assert found.jobs[0].state is JobState.UNKNOWN
    assert "Socket timed out" in found.jobs[0].detail


def test_cancelling_when_slurm_has_no_job_yet_is_not_reported_as_done(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REFUSE", "Socket timed out on send/recv operation")
    gym_job_id = _submit_and_lose_the_reply(tmp_path, monkeypatch, "gsm8k")

    with pytest.raises(RuntimeError, match="no queued or running job"):
        api.cancel(gym_job_id, "gsm8k")


def test_cancelling_a_job_that_just_finished_is_not_an_error(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym_job_id = _submit_and_lose_the_reply(tmp_path, monkeypatch, "gsm8k")
    terminate = slurm_executor.SlurmExecutor.terminate

    def finishes_first(self, record, job) -> None:
        _finish(cluster)
        terminate(self, record, job)

    monkeypatch.setattr(slurm_executor.SlurmExecutor, "terminate", finishes_first)

    assert api.cancel(gym_job_id, "gsm8k").state is JobState.SUCCEEDED


def test_a_refusal_that_only_mentions_a_socket_is_still_a_failure(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sbatch = tmp_path / "bin" / "sbatch"
    sbatch.write_text("#!/bin/bash\necho 'sbatch: error: Unable to open file /jobs/websocket/job.sh' >&2; exit 1\n")
    record = api.submit(_config(tmp_path, "gsm8k"))

    (found,) = api.status([record.gym_job_id])

    assert found.jobs[0].state is JobState.FAILED


@pytest.mark.parametrize("reason", ["Invalid account", "Socket timed out on send/recv operation"])
def test_a_warning_before_the_refusal_does_not_decide_whether_it_is_safe_to_retry(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    sbatch = tmp_path / "bin" / "sbatch"
    sbatch.write_text(sbatch.read_text().replace("#!/bin/bash\n", "#!/bin/bash\necho 'warning: /jobs/socket' >&2\n"))
    monkeypatch.setenv("REFUSE", reason)
    record = api.submit(_config(tmp_path, "gsm8k"))
    (found,) = api.status([record.gym_job_id])
    with pytest.raises(RuntimeError, match=reason):
        api.resubmit(record.gym_job_id, "gsm8k")

    monkeypatch.delenv("REFUSE")
    if reason == "Invalid account":
        assert found.jobs[0].state is JobState.FAILED
        assert api.resubmit(record.gym_job_id, "gsm8k").job_id == "4201"
    else:
        assert found.jobs[0].state is JobState.UNKNOWN
        with pytest.raises(RuntimeError, match="accounting is unknown"):
            api.resubmit(record.gym_job_id, "gsm8k")
        assert cluster.read_text() == ""


@pytest.mark.parametrize("reply", ["echo '4201 and then a warning'", "kill -KILL $$", "echo '4201;'"])
def test_an_unusable_answer_is_unknown_even_when_the_submitter_received_it(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    (tmp_path / "bin" / "sbatch").write_text(f"#!/bin/bash\n{reply}\n")
    record = api.submit(_config(tmp_path, "gsm8k"))

    (found,) = api.status([record.gym_job_id])

    assert (found.jobs[0].state, found.jobs[0].job_id) == (JobState.UNKNOWN, None)


def test_resubmit_is_excluded_as_soon_as_the_record_is_visible(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class BeforeSubmit(LocalConnection):
        def run(self, commands: list[str]) -> str:
            if any("sbatch --parsable" in command for command in commands):
                (run_dir,) = (tmp_path / "jobs").iterdir()
                with pytest.raises(RuntimeError, match="still waits for sbatch"):
                    api.resubmit(run_dir.name, "gsm8k")
            return super().run(commands)

    monkeypatch.setattr(slurm_executor, "get_connection", lambda hostname: BeforeSubmit())
    api.submit(_config(tmp_path, "gsm8k"))

    assert len(cluster.read_text().splitlines()) == 1


def test_a_resubmit_cannot_queue_a_second_job_while_slurm_is_still_being_asked(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The submission can be found before its job is queued, and the queue is empty until sbatch is done."""
    asked, go_on, refused = tmp_path / "asked", tmp_path / "go_on", []
    monkeypatch.setenv("ON_SBATCH", f"touch {asked}; for _ in {{1..300}}; do [ -e {go_on} ] && break; sleep 0.1; done")

    def resubmit_meanwhile() -> None:
        for _ in range(300):
            if asked.exists():
                break
            time.sleep(0.1)
        try:
            (run_dir,) = (tmp_path / "jobs").iterdir()
            # The job may start before sbatch answers, and it stops itself when it finds the resubmit lock.
            refused.append(not (run_dir / "second" / ".gym_resubmit.lock").exists())
            for name in ("first", "second"):
                with pytest.raises(RuntimeError, match="still waits for sbatch to answer"):
                    api.resubmit(run_dir.name, name)
                refused.append(name)
        finally:
            go_on.touch()

    with ThreadPoolExecutor(1) as pool:
        meanwhile = pool.submit(resubmit_meanwhile)
        record = api.submit(_config(tmp_path, "first", "second"))
        meanwhile.result()

    assert refused == [True, "first", "second"]
    assert [job.job_id for job in record.benchmarks] == ["4201", "4202"]
    assert len(cluster.read_text().splitlines()) == 2
    assert not list((tmp_path / "jobs").glob("*/*/.gym_submitting"))


def test_a_lost_reply_does_not_block_a_later_resubmit(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submit_and_lose_the_reply(tmp_path, monkeypatch, "first", "second")

    assert not list((tmp_path / "jobs").glob("*/*/.gym_submitting"))


def test_the_submission_is_named_before_slurm_is_asked(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A killed or interrupted command has no later chance to say which submission may have queued jobs."""

    class Interrupted(LocalConnection):
        def run(self, commands: list[str]) -> str:
            if any("sbatch --parsable" in command for command in commands):
                raise KeyboardInterrupt
            return super().run(commands)

    monkeypatch.setattr(slurm_executor, "get_connection", lambda hostname: Interrupted())
    with pytest.raises(KeyboardInterrupt):
        api.submit(_config(tmp_path, "gsm8k"))

    (run_dir,) = (tmp_path / "jobs").iterdir()
    assert run_dir.name in capfd.readouterr().err


def test_the_cluster_name_a_federated_slurm_adds_is_not_part_of_the_job_id(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sbatch = tmp_path / "bin" / "sbatch"
    sbatch.write_text(sbatch.read_text().replace('echo "$id"\n', 'echo "$id;cluster-a"\n'))
    gym_job_id = _submit_and_lose_the_reply(tmp_path, monkeypatch, "gsm8k")
    _finish(cluster)

    (found,) = api.status([gym_job_id])

    assert [(job.state, job.job_id) for job in found.jobs] == [(JobState.SUCCEEDED, "4201")]


def test_a_long_answer_keeps_its_job_id(tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sbatch = tmp_path / "bin" / "sbatch"
    sbatch.write_text(sbatch.read_text().replace('echo "$id"\n', 'printf "warning %.0s" {1..2000}; echo "$id"\n'))
    gym_job_id = _submit_and_lose_the_reply(tmp_path, monkeypatch, "gsm8k")
    _finish(cluster)

    (found,) = api.status([gym_job_id])

    assert [(job.state, job.job_id) for job in found.jobs] == [(JobState.SUCCEEDED, "4201")]


def test_a_saved_refusal_does_not_hide_a_job_queued_later(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REFUSE", "Invalid account")
    gym_job_id = _submit_and_lose_the_reply(tmp_path, monkeypatch, "gsm8k")
    monkeypatch.delenv("REFUSE")
    subprocess.run(["sbatch", str(tmp_path / "jobs" / gym_job_id / "gsm8k" / "job.sh")], check=True)

    (found,) = api.status([gym_job_id])

    assert [(job.state, job.job_id) for job in found.jobs] == [(JobState.RUNNING, "4201")]


def test_a_resubmit_adds_its_answer_to_the_earlier_ones(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REFUSE", "Invalid account")
    gym_job_id = _submit_and_lose_the_reply(tmp_path, monkeypatch, "gsm8k")
    monkeypatch.delenv("REFUSE")
    script = tmp_path / "jobs" / gym_job_id / "gsm8k" / "job.sh"
    LocalConnection().run([_sbatch_command("gsm8k", script, keep_answer=True)])
    _finish(cluster)

    (after_accepted,) = api.status([gym_job_id])
    monkeypatch.setenv("REFUSE", "Invalid account")
    LocalConnection().run([_sbatch_command("gsm8k", script, keep_answer=True)])
    (after_refused,) = api.status([gym_job_id])

    for found in (after_accepted, after_refused):
        assert [(job.state, job.job_id) for job in found.jobs] == [(JobState.SUCCEEDED, "4201")]


def test_a_recorded_refusal_does_not_describe_a_job_queued_later(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REFUSE", "Invalid qos")
    record = api.submit(_config(tmp_path, "gsm8k"))
    monkeypatch.delenv("REFUSE")
    # The resubmit's reply is lost, so the record keeps the refusal and only the cluster has the new id.
    script = Path(record.run_dir) / "gsm8k" / "job.sh"
    LocalConnection().run([_sbatch_command("gsm8k", script, keep_answer=True)])
    _finish(cluster)
    (tmp_path / "bin" / "sacct").write_text("#!/bin/bash\n")

    (found,) = api.status([record.gym_job_id])

    assert [(job.state, job.job_id) for job in found.jobs] == [(JobState.UNKNOWN, "4201")]


@pytest.mark.parametrize("lost_reply", [False, True])
def test_a_resubmitted_job_with_a_lower_id_is_the_newest(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch, lost_reply: bool
) -> None:
    """Slurm's ids start over at some point, so the highest one need not be the newest job."""
    record = api.submit(_config(tmp_path, "gsm8k"))
    cluster.write_text(cluster.read_text().replace("|RUNNING|", "|FAILED|"))
    sbatch = tmp_path / "bin" / "sbatch"
    sbatch.write_text(sbatch.read_text().replace("id=$((4200 +", "id=$((15 +"))

    job_dir = Path(record.run_dir) / "gsm8k"
    (job_dir / ".gym_job_chain").write_text("4201\n")
    if lost_reply:
        # Only the scheduler has the new answer. The index and manifest still name 4201.
        LocalConnection().run([_sbatch_command("gsm8k", job_dir / "job.sh", keep_answer=True)])
    else:
        assert api.resubmit(record.gym_job_id, "gsm8k").job_id == "17"
    _finish(cluster)

    (found,) = api.status([record.gym_job_id])

    assert [(job.state, job.job_id) for job in found.jobs] == [(JobState.SUCCEEDED, "17")]


@pytest.mark.parametrize("lost_reply", [True, False])
def test_status_and_logs_find_the_resubmit_when_the_record_and_saved_answers_disagree(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch, lost_reply: bool
) -> None:
    record = api.submit(_config(tmp_path, "gsm8k"))
    job = record.benchmark_job("gsm8k")
    job_dir = Path(job.job_dir)
    cluster.write_text(cluster.read_text().replace("|RUNNING|", "|FAILED|"))
    answers = job_dir / ".gym_submitted_job"
    if lost_reply:
        # A run created before answers were saved. Only the cluster knows about the resubmit.
        answers.unlink()
        LocalConnection().run([_sbatch_command("gsm8k", job_dir / "job.sh", keep_answer=True)])
        (job_dir / ".gym_job_chain").write_text("4202\n")
    else:
        # The submitter got the new id, but the cluster could not save the new answer.
        first = answers.read_text()
        api.resubmit(record.gym_job_id, "gsm8k")
        answers.write_text(first)
    _finish(cluster)
    for job_id in ("4201", "4202"):
        (job_dir / job.log_sources[0].location.format(job_id=job_id)).write_text(f"driver {job_id}\n")

    (found,) = api.status([record.gym_job_id])

    assert [(job.state, job.job_id) for job in found.jobs] == [(JobState.SUCCEEDED, "4202")]
    assert list(api.logs(record.gym_job_id, "gsm8k")) == ["driver 4202"]


@pytest.mark.parametrize("prior_chain", ["", "4201\n", "4201\n4203\n"], ids=["new-chain", "rollover", "follow-up"])
def test_status_and_logs_follow_the_resubmit_when_its_answer_cannot_be_saved(
    tmp_path: Path, cluster: Path, prior_chain: str
) -> None:
    record = api.submit(_config(tmp_path, "gsm8k"))
    job = record.benchmark_job("gsm8k")
    job_dir = Path(job.job_dir)
    cluster.write_text(cluster.read_text().replace("|RUNNING|", "|FAILED|"))
    chain = job_dir / ".gym_job_chain"
    if prior_chain:
        chain.write_text(prior_chain)
        sbatch = tmp_path / "bin" / "sbatch"
        sbatch.write_text(sbatch.read_text().replace("id=$((4200 +", "id=$((15 +"))

    # A directory makes the append fail even as root. Restore the earlier answers for the next reader.
    answers = job_dir / ".gym_submitted_job"
    saved = answers.rename(job_dir / "earlier")
    answers.mkdir()
    resubmitted = api.resubmit(record.gym_job_id, "gsm8k")
    answers.rmdir()
    saved.rename(answers)
    if not prior_chain:
        chain.write_text("4202\n")
        _finish(cluster)
        expected_id, expected_state = "4202", JobState.SUCCEEDED
    else:
        cluster.write_text(cluster.read_text().replace("|RUNNING|", "|CANCELLED|"))
        expected_id, expected_state = "17", JobState.CANCELLED
    assert resubmitted.job_id == expected_id
    for job_id in ("4201", expected_id):
        (job_dir / job.log_sources[0].location.format(job_id=job_id)).write_text(f"driver {job_id}\n")

    (found,) = api.status([record.gym_job_id])

    assert [(job.state, job.job_id) for job in found.jobs] == [(expected_state, expected_id)]
    assert list(api.logs(record.gym_job_id, "gsm8k")) == [f"driver {expected_id}"]


@pytest.mark.parametrize("lost_reply", [False, True], ids=["two-failed-writes", "lost-reply-then-failed-write"])
def test_status_and_logs_use_the_last_of_two_resubmits_cancelled_before_starting(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch, lost_reply: bool
) -> None:
    record = api.submit(_config(tmp_path, "gsm8k"))
    job = record.benchmark_job("gsm8k")
    job_dir = Path(job.job_dir)
    cluster.write_text(cluster.read_text().replace("|RUNNING|", "|FAILED|"))
    answers = job_dir / ".gym_submitted_job"
    if lost_reply:
        # Only the cluster has the first resubmit's id. Its answer is readable until the next sbatch.
        LocalConnection().run([_sbatch_command("gsm8k", job_dir / "job.sh", keep_answer=True)])
        monkeypatch.setenv("ON_SBATCH", "mv .gym_submitted_job earlier && mkdir .gym_submitted_job")
    else:
        # Both appends fail. Only the record links the second resubmit back to the original job.
        answers.rename(job_dir / "earlier")
        answers.mkdir()
        assert api.resubmit(record.gym_job_id, "gsm8k").job_id == "4202"
    cluster.write_text(cluster.read_text().replace("|RUNNING|", "|CANCELLED|"))
    assert api.resubmit(record.gym_job_id, "gsm8k").job_id == "4203"
    cluster.write_text(cluster.read_text().replace("|RUNNING|", "|CANCELLED|"))
    answers.rmdir()
    (job_dir / "earlier").rename(answers)
    for job_id in ("4201", "4202", "4203"):
        (job_dir / job.log_sources[0].location.format(job_id=job_id)).write_text(f"driver {job_id}\n")

    (found,) = api.status([record.gym_job_id])

    assert [(job.state, job.job_id) for job in found.jobs] == [(JobState.CANCELLED, "4203")]
    assert list(api.logs(record.gym_job_id, "gsm8k")) == ["driver 4203"]


def test_a_short_index_update_does_not_strand_a_queued_job(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    resource = pytest.importorskip("resource")
    write_index = SubmissionRecord.write_local_index

    def disk_fills_up(record: SubmissionRecord) -> Path | None:
        if not record.benchmarks[0].job_id:
            return write_index(record)
        limits = resource.getrlimit(resource.RLIMIT_FSIZE)
        handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (4, limits[1]))
            assert write_index(record) is None
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, limits)
            signal.signal(signal.SIGXFSZ, handler)

    monkeypatch.setattr(SubmissionRecord, "write_local_index", disk_fills_up)
    record = api.submit(_config(tmp_path, "gsm8k"))
    assert "Could not write the local job index" in capsys.readouterr().err
    (found,) = api.status([record.gym_job_id])

    assert [(job.state, job.job_id) for job in found.jobs] == [(JobState.RUNNING, "4201")]


def test_a_job_id_only_the_local_index_has_is_used(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class DiskFillsUp(LocalConnection):
        """Once the job is queued, nothing more can be written to the run directory."""

        queued = False

        def run(self, commands: list[str]) -> str:
            output = super().run(commands)
            for answer in (tmp_path / "jobs").glob("*/*/.gym_submitted_job"):
                self.queued = True
                answer.unlink()
            return output

        def write_text(self, *args, **kwargs) -> None:
            if self.queued:
                raise RuntimeError("disk quota exceeded")
            super().write_text(*args, **kwargs)

    with monkeypatch.context() as full:
        full.setattr(slurm_executor, "get_connection", lambda hostname, conn=DiskFillsUp(): conn)
        with pytest.raises(RuntimeError, match="gsm8k=4201"):
            api.submit(_config(tmp_path, "gsm8k"))
    _finish(cluster)
    (run_dir,) = (tmp_path / "jobs").iterdir()

    (found,) = api.status([run_dir.name])

    assert [(job.state, job.job_id) for job in found.jobs] == [(JobState.SUCCEEDED, "4201")]


def test_a_connection_dropped_while_sending_the_submission_queues_nothing(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts = []

    class Records(LocalConnection):
        def run(self, commands: list[str]) -> str:
            if any("sbatch --parsable" in command for command in commands):
                scripts.append("\n".join(commands))
                return ""
            return super().run(commands)

    monkeypatch.setattr(slurm_executor, "get_connection", lambda hostname: Records())
    record = api.submit(_config(tmp_path, "gsm8k"))
    before = sorted(Path(record.run_dir).rglob("*"))

    for arrived in range(0, len(scripts[0].rstrip()), 5):
        subprocess.run(["bash", "-s"], input=scripts[0][:arrived], text=True, capture_output=True)
        assert cluster.read_text() == "", scripts[0][:arrived]
    assert sorted(Path(record.run_dir).rglob("*")) == before
    subprocess.run(["bash", "-s"], input=scripts[0], text=True, check=True, capture_output=True)
    assert "4201|RUNNING" in cluster.read_text()


@pytest.mark.parametrize("cluster_umask, config_mode", [(0o077, 0o600), (0o022, 0o644)])
def test_the_cluster_decides_who_can_read_the_saved_config(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch, cluster_umask: int, config_mode: int
) -> None:
    class OnTheCluster(LosesTheReply):
        """The far end has its own umask, while a copied file keeps the mode it had on the submitter."""

        def _there(self, act, *args, **kwargs):
            submitter_umask = os.umask(cluster_umask)
            try:
                return act(*args, **kwargs)
            finally:
                os.umask(submitter_umask)

        def run(self, commands):
            return self._there(super().run, commands)

        def write_text(self, *args, **kwargs):
            return self._there(super().write_text, *args, **kwargs)

    monkeypatch.setattr(slurm_executor, "get_connection", lambda hostname: OnTheCluster())
    submitter_umask = os.umask(0o022 if cluster_umask == 0o077 else 0o077)
    try:
        with pytest.raises(RuntimeError):
            api.submit(_config(tmp_path, "gsm8k"))
    finally:
        os.umask(submitter_umask)

    (run_dir,) = (tmp_path / "jobs").iterdir()
    assert (run_dir / "resolved-config.yaml").stat().st_mode & 0o777 == config_mode
    assert (run_dir / "gym-job.json").stat().st_mode & 0o777 == 0o644


def test_a_job_id_that_cannot_be_saved_does_not_fail_the_submission(
    tmp_path: Path, cluster: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A directory where the file belongs makes the write fail, whoever runs the test.
    sbatch = tmp_path / "bin" / "sbatch"
    sbatch.write_text(sbatch.read_text() + 'mkdir "$(dirname "${@: -1}")/.gym_submitted_job"\n')

    record = api.submit(_config(tmp_path, "gsm8k"))

    assert [(job.job_id, job.error) for job in record.benchmarks] == [("4201", None)]
