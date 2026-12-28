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

"""`compute.env_file`: every job of a run re-reads the forwarded variables from a file on the cluster."""

import contextlib
import json
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from nemo_gym.orchestration.api import SlurmComputeConfig, SubmitConfig
from nemo_gym.orchestration.executors.connection import LocalConnection
from nemo_gym.orchestration.executors.private_environment import (
    forwarded_names,
    private_directory,
    stage_commands,
    task_command,
)
from nemo_gym.orchestration.executors.slurm.chain import _walltime_config
from nemo_gym.orchestration.executors.slurm.executor import SlurmExecutor, _validate_env_file
from nemo_gym.orchestration.executors.slurm.judge_profile import (
    judge_execution_profile,
    judge_job_config,
    served_judge_profile,
)
from nemo_gym.orchestration.executors.slurm.script import (
    _render_env_file_read,
    build_sbatch_script,
    task_environments,
)
from tests.unit_tests.orchestration.test_judge_execution_profile import model_served, served_judge
from tests.unit_tests.orchestration.test_slurm_executor import _FakeConnection, _install


needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="bash not installed")


def _read(tmp_path: Path, content: str | None, inherited: dict[str, str] | None = None) -> tuple[dict[str, str], str]:
    """Run the re-read block over an env file holding `content` (None: no file) in a shell that has `inherited`.

    Returns the variables that matter afterwards, `<unset>` for an unset one, and what the block printed.
    """
    env_file = tmp_path / "keys.env"
    if content is not None:
        env_file.write_text(content)
    compute = SlurmComputeConfig(
        type="slurm", account="acct", forward_env=["JUDGE_API_KEY", "HF_TOKEN"], env_file=str(env_file)
    )
    report = 'for name in JUDGE_API_KEY HF_TOKEN OTHER_KEY; do echo "$name=${!name-<unset>}"; done'
    result = subprocess.run(
        ["bash", "-c", f"{_render_env_file_read(compute)}\n{report}"],
        env={"PATH": "/usr/bin:/bin", **(inherited or {})},
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    *printed, judge, hf, other = result.stdout.splitlines()
    values = dict(line.split("=", 1) for line in (judge, hf, other))
    return values, "\n".join(printed)


@needs_bash
@pytest.mark.parametrize(
    "content",
    [
        "JUDGE_API_KEY=key-b\n",
        "export JUDGE_API_KEY=key-b\n",
        '  JUDGE_API_KEY= "key-b"\n',
        "JUDGE_API_KEY='key-b'  \n",
        "JUDGE_API_KEY=key-a\nJUDGE_API_KEY=key-b\n",
        "JUDGE_API_KEY=key-b\r\n",
        "# JUDGE_API_KEY=key-a\n\nJUDGE_API_KEY=key-b",
    ],
    ids=["plain", "export", "double-quoted", "single-quoted", "last-wins", "crlf", "comment-and-no-final-newline"],
)
def test_the_file_value_replaces_the_one_the_job_was_submitted_with(tmp_path, content):
    values, printed = _read(tmp_path, content, {"JUDGE_API_KEY": "key-a"})

    assert values["JUDGE_API_KEY"] == "key-b"
    assert printed == f"Re-read from {tmp_path / 'keys.env'}: JUDGE_API_KEY"


@needs_bash
def test_only_forwarded_names_are_read_and_a_name_the_file_lacks_keeps_its_value(tmp_path):
    values, _ = _read(tmp_path, "OTHER_KEY=x\nJUDGE_API_KEY=key-b\n", {"HF_TOKEN": "hf-a"})

    assert values == {"JUDGE_API_KEY": "key-b", "HF_TOKEN": "hf-a", "OTHER_KEY": "<unset>"}


@needs_bash
def test_a_file_that_sets_none_of_the_forwarded_names_is_a_warning(tmp_path):
    # Lines a dotenv reader skips: a space before `=`, another case, a name that is not forwarded.
    values, printed = _read(tmp_path, "JUDGE_API_KEY = b\njudge_api_key=b\nOTHER_KEY=b\n", {"JUDGE_API_KEY": "key-a"})

    assert values["JUDGE_API_KEY"] == "key-a"
    assert printed.startswith(f"WARNING: {tmp_path / 'keys.env'} sets none of the forwarded variables;")


@needs_bash
def test_the_reader_never_logs_the_values_of_its_own_names(tmp_path):
    names = (
        "_gym_env_file",
        "_gym_env_line",
        "_gym_env_name",
        "_gym_env_value",
        "_gym_env_read",
        "_gym_env_nocase",
        "_gym_env_trace",
    )
    values, printed = _read(tmp_path, "JUDGE_API_KEY=key-b\n", {name: "CANARY" for name in names})

    assert values["JUDGE_API_KEY"] == "key-b"
    assert "CANARY" not in printed


@needs_bash
def test_the_file_is_read_as_data_and_never_run(tmp_path):
    values, _ = _read(tmp_path, "JUDGE_API_KEY=$(touch ran)`touch ran`\n")

    assert values["JUDGE_API_KEY"] == "$(touch ran)`touch ran`"
    assert not (tmp_path / "ran").exists()


def _run_reader_after(
    tmp_path: Path, options: str, content: str, forward_env: list[str], after: str
) -> subprocess.CompletedProcess[str]:
    """Run the re-read block in a shell that turned on `options` first, as a job inheriting them does, then `after`."""
    env_file = tmp_path / "keys.env"
    env_file.write_text(content)
    compute = SlurmComputeConfig(type="slurm", account="acct", forward_env=forward_env, env_file=str(env_file))
    return subprocess.run(
        ["bash", "-c", f"{options}\n{_render_env_file_read(compute)}\n{after}"],
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )


@needs_bash
def test_an_inherited_nocasematch_widens_no_name_and_is_kept(tmp_path):
    # Matched to `random`, a `RANDOM` line would run its payload: Bash 5 evaluates what is assigned to RANDOM.
    content = f"RANDOM=x[$(touch {tmp_path / 'ran'})]\njudge_api_key=wrong\nJUDGE_API_KEY=key-b\n"
    after = 'echo "random=${random-<unset>} JUDGE_API_KEY=$JUDGE_API_KEY"; shopt -q nocasematch && echo nocasematch-on'

    result = _run_reader_after(tmp_path, "shopt -s nocasematch", content, ["random", "JUDGE_API_KEY"], after)

    assert not (tmp_path / "ran").exists()
    assert result.stdout.splitlines() == [
        f"Re-read from {tmp_path / 'keys.env'}: JUDGE_API_KEY",
        "random=<unset> JUDGE_API_KEY=key-b",
        "nocasematch-on",
    ]


@needs_bash
def test_an_inherited_xtrace_prints_no_value_from_the_file_and_is_kept(tmp_path):
    content = "OTHER_KEY=CANARY\nJUDGE_API_KEY=key-b\n"
    after = "echo reader-done >&2\nprintenv JUDGE_API_KEY"

    result = _run_reader_after(tmp_path, "set -x", content, ["JUDGE_API_KEY"], after)

    reader_trace = result.stderr.split("reader-done")[0]
    assert "CANARY" not in reader_trace and "key-b" not in reader_trace
    assert "+ echo reader-done" in result.stderr
    assert result.stdout.splitlines() == [f"Re-read from {tmp_path / 'keys.env'}: JUDGE_API_KEY", "key-b"]


@needs_bash
@pytest.mark.parametrize("unreadable", ["missing", "directory"])
def test_a_job_that_cannot_read_the_file_keeps_its_submitted_values_and_says_so(tmp_path, unreadable):
    if unreadable == "directory":
        (tmp_path / "keys.env").mkdir()

    values, printed = _read(tmp_path, None, {"JUDGE_API_KEY": "key-a"})

    assert values["JUDGE_API_KEY"] == "key-a"
    assert printed.startswith(f"WARNING: cannot read {tmp_path / 'keys.env'};")


def _config(tmp_path: Path, env_file: Path | None) -> SubmitConfig:
    compute = {"type": "slurm", "account": "acct", "forward_env": ["INFERENCE_API_KEY"]}
    return SubmitConfig.model_validate(
        {
            "services": {},
            "compute": {"cluster": {**compute, **({"env_file": str(env_file)} if env_file else {})}},
            "driver": {
                "container": "gym:latest",
                # As a judge key reaches a benchmark: read from the job's environment when the driver step starts.
                "env": {"JUDGE_API_KEY": "runtime:INFERENCE_API_KEY"},
                "benchmarks": {"b": {"resumable": {"max_retries": 2}}},
            },
            "job": {"output_path": str(tmp_path)},
            "otel": {"enabled": False},
        }
    )


def _stage_task_environments(config: SubmitConfig, benchmark_dir: Path) -> None:
    LocalConnection().run(
        stage_commands(config, task_environments(config, "b", config.compute["cluster"], benchmark_dir), benchmark_dir)
    )


# Execute the rendered task loader for the driver; the other step is the continuation reader.
_FAKE_SRUN = """#!/bin/bash
printf '%s\\n' "${INFERENCE_API_KEY-<unset>}" >> "$FAKE_STATE/scheduler_keys"
printf '%s\\n' "$*" >> "$FAKE_STATE/scheduler_argv"
env >> "$FAKE_STATE/scheduler_environment"
case "$*" in
    *logs/driver-*)
        while [[ $1 == --* ]]; do shift; done
        exec "$@"
        ;;
    *) echo __GYM_CONTINUATION:segment ;;
esac
"""
# A queued job inherits the submitting batch shell, which must no longer contain refreshed keys.
_FAKE_SBATCH = """#!/bin/bash
echo "${INFERENCE_API_KEY-<unset>}" >> "$FAKE_STATE/handed_keys"
printf '%s\\n' "$*" >> "$FAKE_STATE/scheduler_argv"
env >> "$FAKE_STATE/scheduler_environment"
echo "Submitted batch job $((SLURM_JOB_ID + 1))"
"""
# The previous segment used up its allocation, as a segment of a long run does.
_FAKE_SACCT = """#!/bin/bash
case "$*" in
    *State,ElapsedRaw*) echo "TIMEOUT|60" ;;
    *ExitCode*) echo "0:0" ;;
esac
"""


def _run_segment(tmp_path: Path, script: str, job_id: str, key: str, previous: str | None) -> None:
    """Run job.sh as chain segment `job_id`, started with INFERENCE_API_KEY=`key` after segment `previous`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    fakes = {
        "srun": _FAKE_SRUN,
        "sbatch": _FAKE_SBATCH,
        "sacct": _FAKE_SACCT,
        "gym": '#!/bin/bash\necho "$SLURM_JOB_ID $JUDGE_API_KEY" >> "$FAKE_STATE/driver_keys"; exit 1\n',
        "squeue": "#!/bin/bash\nexit 0\n",
        "scontrol": '#!/bin/bash\necho "JobId=$SLURM_JOB_ID TimeLimit=04:00:00"\n',
        "scancel": "#!/bin/bash\nexit 0\n",
        "sleep": "#!/bin/bash\nexit 0\n",
    }
    for name, body in fakes.items():
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    (tmp_path / "job.sh").write_text(script)
    env = {
        "PATH": f"{bin_dir}:{Path(sys.executable).parent}:/usr/bin:/bin",
        "SLURM_JOB_ID": job_id,
        "FAKE_STATE": str(tmp_path),
    }
    with (tmp_path / f"job-{job_id}.out").open("w") as out:
        process = subprocess.Popen(
            ["bash", "job.sh", *([previous] if previous else [])],
            stdout=out,
            stderr=subprocess.STDOUT,
            cwd=tmp_path,
            env={**env, "INFERENCE_API_KEY": key},
            start_new_session=True,
        )
        try:
            process.wait(timeout=60)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)


@needs_bash
def test_a_key_rotated_after_submit_reaches_the_next_job_of_the_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / "keys.env"
    config = _config(tmp_path, env_file)
    monkeypatch.setenv("INFERENCE_API_KEY", "key-a")
    _stage_task_environments(config, tmp_path)
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["cluster"], tmp_path)
    (tmp_path / "logs").mkdir()
    # The first segment wrote the task inventory, so a timed-out segment is continued.
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "rollouts_materialized_inputs.jsonl").touch()

    # Submitted with key-a, the job waited in the queue while the key was rotated to key-b.
    env_file.write_text("INFERENCE_API_KEY=key-b\n")
    _run_segment(tmp_path, script, "1", "key-a", None)
    handed = (tmp_path / "handed_keys").read_text().split()
    # Then key-c replaced key-b while segment 1 ran; segment 2 starts with the environment segment 1 handed it.
    env_file.write_text("INFERENCE_API_KEY=key-c\n")
    _run_segment(tmp_path, script, "2", handed[0], "1")

    assert handed[0] == "<unset>"
    assert (tmp_path / "driver_keys").read_text().splitlines() == ["1 key-b", "2 key-c"]
    assert set((tmp_path / "scheduler_keys").read_text().splitlines()) == {"<unset>"}
    for value in ("key-a", "key-b", "key-c"):
        assert value not in script
        assert value not in (tmp_path / "scheduler_argv").read_text()
        assert value not in (tmp_path / "scheduler_environment").read_text()
        assert value not in (tmp_path / "job-1.out").read_text()
        assert value not in (tmp_path / "job-2.out").read_text()


@needs_bash
def test_a_job_rendered_again_from_the_saved_record_still_re_reads_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A resubmit that changes the run (a repin, a walltime raise) and a judge-only job render from the saved record.
    env_file = tmp_path / "keys.env"
    env_file.write_text("INFERENCE_API_KEY=key-a\n")
    monkeypatch.setenv("INFERENCE_API_KEY", "key-a")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    # The connection answers the env_file check, then sbatch.
    _install(monkeypatch, _FakeConnection(["__GYM_JOB:b:0:1 "]))
    record = SlurmExecutor().run(_config(tmp_path / "jobs", env_file))

    saved = SlurmExecutor._saved_config(LocalConnection(), Path(record.run_dir))
    job_dir = Path(record.benchmarks[0].job_dir)
    # The scheduler fixture answers submission without executing its staging commands.
    _stage_task_environments(saved, job_dir)
    script = build_sbatch_script(saved, "b", saved.driver.benchmarks["b"], saved.compute["cluster"], job_dir)
    (job_dir / "logs").mkdir(exist_ok=True)
    env_file.write_text("INFERENCE_API_KEY=key-b\n")
    _run_segment(job_dir, script, "2", "key-a", None)

    assert saved.compute["cluster"].env_file == str(env_file)
    assert (job_dir / "driver_keys").read_text().splitlines() == ["2 key-b"]


@needs_bash
def test_without_an_env_file_the_job_keeps_the_key_it_was_submitted_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, None)
    monkeypatch.setenv("INFERENCE_API_KEY", "key-a")
    _stage_task_environments(config, tmp_path)
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["cluster"], tmp_path)
    (tmp_path / "logs").mkdir()

    _run_segment(tmp_path, script, "1", "key-a", None)

    assert "Re-read forwarded variables" not in script
    assert (tmp_path / "driver_keys").read_text().splitlines() == ["1 key-a"]


def test_the_read_comes_after_the_directives_and_before_the_chain(tmp_path):
    # sbatch stops reading #SBATCH lines at the first command, so the block must follow every directive.
    config = _config(tmp_path, tmp_path / "keys.env")
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], config.compute["cluster"], tmp_path)
    lines = script.splitlines()

    read = lines.index("# --- Re-read forwarded variables from compute.env_file ---")
    last_directive = max(i for i, line in enumerate(lines) if line.startswith("#SBATCH"))
    assert last_directive < read < lines.index("# --- Auto-resume chain ---")


@pytest.mark.parametrize("profile", ["cpu", "served"])
def test_a_judge_only_job_reads_the_file_too(tmp_path, profile):
    saved = model_served(tmp_path) if profile == "cpu" else served_judge(tmp_path)
    compute = saved.compute["cluster"].model_copy(
        update={"forward_env": ["INFERENCE_API_KEY"], "env_file": "/shared/keys.env"}
    )
    saved = saved.model_copy(update={"compute": {"cluster": compute}})
    limit = {"max_time_s": None}
    if profile == "cpu":
        judge = judge_execution_profile(saved, "cluster", "cpu", "--judge-partition", limit)
    else:
        judge = served_judge_profile(saved, "cluster", limit)

    job = judge_job_config(saved, "cluster", "bench", judge, "gym eval reverify")
    script = build_sbatch_script(job, "bench", job.driver.benchmarks["bench"], job.compute["cluster"], tmp_path)

    assert "_gym_env_file=/shared/keys.env" in script


def test_a_walltime_raise_renders_the_read_again(tmp_path):
    config = _config(tmp_path, tmp_path / "keys.env")

    raised = _walltime_config(config, "cluster", "b", "48:00:00")
    script = build_sbatch_script(raised, "b", raised.driver.benchmarks["b"], raised.compute["cluster"], tmp_path)

    assert f"_gym_env_file={tmp_path / 'keys.env'}" in script


@needs_bash
class TestSubmitCheck:
    """The submit checks the file on the cluster, through the connection the run is submitted over."""

    def test_a_readable_file_passes(self, tmp_path):
        env_file = tmp_path / "keys.env"
        env_file.write_text("INFERENCE_API_KEY=key-a\n")

        _validate_env_file(_config(tmp_path, env_file).compute["cluster"], LocalConnection())

    @pytest.mark.parametrize("unreadable", ["missing", "directory"])
    def test_an_unreadable_file_fails_the_submit_and_is_named(self, tmp_path, unreadable):
        env_file = tmp_path / "keys.env"
        if unreadable == "directory":
            env_file.mkdir()

        with pytest.raises(ValueError, match="not a readable file on the cluster") as error:
            _validate_env_file(_config(tmp_path, env_file).compute["cluster"], LocalConnection())

        assert str(env_file) in str(error.value)

    def test_no_env_file_asks_the_connection_nothing(self, tmp_path):
        class _Explodes(LocalConnection):
            def run(self, commands):
                raise AssertionError("no env_file, so there is nothing to check")

        _validate_env_file(_config(tmp_path, None).compute["cluster"], _Explodes())


def _stage_refresh_roles(config: SubmitConfig, benchmark_dir: Path, roles: dict[str, dict[str, str]]) -> None:
    LocalConnection().run(stage_commands(config, roles, benchmark_dir))


def _refresh_allocation(config: SubmitConfig, benchmark_dir: Path, job_id: str) -> subprocess.CompletedProcess[str]:
    compute = config.compute["cluster"]
    script = _render_env_file_read(compute, private_directory(benchmark_dir), forwarded=forwarded_names(config))
    result = subprocess.run(
        ["bash", "-c", script + '\nprintf "batch-key=%s\\n" "${INFERENCE_API_KEY-<unset>}"'],
        env={"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", "SLURM_JOB_ID": job_id},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        cwd=benchmark_dir,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "batch-key=<unset>"
    return result


def _launch_refreshed_role(
    benchmark_dir: Path,
    role: str,
    environment: dict[str, str],
    job_id: str,
    *,
    runtime: dict[str, str] | None = None,
    command: str | None = None,
) -> subprocess.CompletedProcess[str]:
    names = ["INFERENCE_API_KEY", "HF_TOKEN", *environment]
    read = "import json, os; print(json.dumps({name: os.environ.get(name) for name in " + repr(names) + "}))"
    loader, prefix = task_command(
        command or shlex.join([sys.executable, "-c", read]),
        directory=private_directory(benchmark_dir),
        role=role,
        environment=environment,
    )
    return subprocess.run(
        ["bash", "-c", prefix + loader],
        env={
            "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin",
            "SLURM_JOB_ID": job_id,
            **(runtime or {}),
        },
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        cwd=benchmark_dir,
    )


@needs_bash
@pytest.mark.parametrize("role", ["driver", "service:policy", "collector"])
@pytest.mark.parametrize("literal", [False, True])
def test_private_refresh_overrides_staged_credentials_before_aliases_and_role_literals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, literal: bool
) -> None:
    env_file = tmp_path / "keys.env"
    env_file.write_text("INFERENCE_API_KEY=allocation-key\n")
    config = _config(tmp_path, env_file)
    config.driver.container_env = ["INFERENCE_API_KEY"]
    monkeypatch.setenv("INFERENCE_API_KEY", "submitted-key")
    environment = {"TOKEN_ALIAS": "runtime:INFERENCE_API_KEY"}
    if literal:
        environment["INFERENCE_API_KEY"] = "role-key"
    _stage_refresh_roles(config, tmp_path, {role: environment})

    refresh = _refresh_allocation(config, tmp_path, "41")
    launched = _launch_refreshed_role(tmp_path, role, environment, "41", runtime={"INFERENCE_API_KEY": "image-key"})

    assert launched.returncode == 0, launched.stderr
    values = json.loads(launched.stdout)
    assert values["INFERENCE_API_KEY"] == ("role-key" if literal else "allocation-key")
    assert values["TOKEN_ALIAS"] == "allocation-key"
    payload = json.loads((private_directory(tmp_path) / "environment.json").read_text())
    assert payload["forwarded"]["INFERENCE_API_KEY"] == "submitted-key"
    assert payload["driver_forwarded"]["INFERENCE_API_KEY"] == "submitted-key"
    snapshot = private_directory(tmp_path) / "environment-41.json"
    assert json.loads(snapshot.read_text()) == {"INFERENCE_API_KEY": "allocation-key"}
    assert stat.S_IMODE(snapshot.stat().st_mode) == 0o600
    for value in ("submitted-key", "allocation-key", "role-key", "image-key"):
        assert value not in refresh.stdout + refresh.stderr


@needs_bash
@pytest.mark.parametrize("role", ["driver", "service:policy", "collector"])
@pytest.mark.parametrize(
    ("content", "expected", "warning"),
    [
        (None, "submitted-key", "WARNING: cannot read"),
        ("directory", "submitted-key", "WARNING: cannot read"),
        ("OTHER_KEY=ignored\n", "submitted-key", "sets none of the forwarded variables"),
        ("HF_TOKEN=rotated-hf\n", "submitted-key", None),
        ("INFERENCE_API_KEY=\n", "", None),
    ],
    ids=["missing", "read-failure", "no-matching-name", "omitted-name", "empty-value"],
)
def test_private_refresh_keeps_staged_values_unless_the_file_assigns_the_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    content: str | None,
    expected: str,
    warning: str | None,
) -> None:
    env_file = tmp_path / "keys.env"
    if content == "directory":
        env_file.mkdir()
    elif content is not None:
        env_file.write_text(content)
    config = _config(tmp_path, env_file)
    config.compute["cluster"].forward_env.append("HF_TOKEN")
    monkeypatch.setenv("INFERENCE_API_KEY", "submitted-key")
    monkeypatch.setenv("HF_TOKEN", "submitted-hf")
    environment = {"TOKEN_ALIAS": "runtime:INFERENCE_API_KEY"}
    _stage_refresh_roles(config, tmp_path, {role: environment})

    refresh = _refresh_allocation(config, tmp_path, "42")
    launched = _launch_refreshed_role(tmp_path, role, environment, "42")

    assert launched.returncode == 0, launched.stderr
    assert json.loads(launched.stdout) == {
        "INFERENCE_API_KEY": expected,
        "TOKEN_ALIAS": expected,
        "HF_TOKEN": "rotated-hf" if content == "HF_TOKEN=rotated-hf\n" else "submitted-hf",
    }
    if warning is not None:
        assert warning in refresh.stdout
    else:
        assert "WARNING:" not in refresh.stdout
    for value in ("submitted-key", "submitted-hf", "rotated-hf", "ignored"):
        assert value not in refresh.stdout + refresh.stderr


@needs_bash
def test_private_refresh_snapshots_are_isolated_to_the_current_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / "keys.env"
    config = _config(tmp_path, env_file)
    monkeypatch.setenv("INFERENCE_API_KEY", "submitted-key")
    environment = {"TOKEN_ALIAS": "runtime:INFERENCE_API_KEY"}
    _stage_refresh_roles(config, tmp_path, {"driver": environment})

    for job_id, value in (("101", "first-allocation-key"), ("102", "second-allocation-key")):
        env_file.write_text(f"INFERENCE_API_KEY={value}\n")
        _refresh_allocation(config, tmp_path, job_id)
    # Re-read the first allocation after the second has refreshed the same run's private directory.
    for job_id, value in (("101", "first-allocation-key"), ("102", "second-allocation-key")):
        launched = _launch_refreshed_role(tmp_path, "driver", environment, job_id)
        assert launched.returncode == 0, launched.stderr
        assert json.loads(launched.stdout)["TOKEN_ALIAS"] == value
        snapshot = private_directory(tmp_path) / f"environment-{job_id}.json"
        assert json.loads(snapshot.read_text()) == {"INFERENCE_API_KEY": value}
        assert stat.S_IMODE(snapshot.stat().st_mode) == 0o600

    missing = _launch_refreshed_role(tmp_path, "driver", environment, "103")
    assert missing.returncode != 0
    assert "environment-103.json" in missing.stderr
    assert missing.stdout == ""


@needs_bash
@pytest.mark.parametrize("role", ["driver", "service:policy", "collector"])
@pytest.mark.parametrize(
    "damage", ["missing", "symlink", "group-readable", "directory", "invalid-json", "unknown-name"]
)
def test_private_refresh_refuses_missing_or_unsafe_current_snapshots_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, damage: str
) -> None:
    env_file = tmp_path / "keys.env"
    env_file.write_text("INFERENCE_API_KEY=allocation-key\n")
    config = _config(tmp_path, env_file)
    monkeypatch.setenv("INFERENCE_API_KEY", "submitted-key")
    _stage_refresh_roles(config, tmp_path, {role: {}})
    _refresh_allocation(config, tmp_path, "51")
    directory = private_directory(tmp_path)
    snapshot = directory / "environment-52.json"
    if damage == "symlink":
        snapshot.symlink_to(directory / "environment-51.json")
    elif damage == "directory":
        snapshot.mkdir(mode=0o700)
    elif damage != "missing":
        payload = {"OTHER_KEY": "untrusted-key"} if damage == "unknown-name" else {"INFERENCE_API_KEY": "unsafe-key"}
        snapshot.write_text("not-json" if damage == "invalid-json" else json.dumps(payload))
        snapshot.chmod(0o640 if damage == "group-readable" else 0o600)
    marker = tmp_path / "workload-started"
    launched = _launch_refreshed_role(tmp_path, role, {}, "52", command=shlex.join(["touch", str(marker)]))

    assert launched.returncode != 0
    assert not marker.exists()
    assert launched.stdout == ""
    for value in ("submitted-key", "allocation-key", "untrusted-key", "unsafe-key"):
        assert value not in launched.stderr


@needs_bash
@pytest.mark.parametrize("mixed", [False, True], ids=["protected-only", "mixed-forward-list"])
def test_rendered_private_refresh_filters_protected_task_placement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mixed: bool
) -> None:
    context = {
        "CUDA_VISIBLE_DEVICES": "3,4",
        "RANK": "7",
        "SLURM_JOB_ID": "61",
        "GYM_POOL_WORKERS_NODES": "node7",
        "GYM_RAY_ADDRESS_POLICY": "node7:6379",
        "GYM_PREVIOUS_JOB_ID": "60",
    }
    env_file = tmp_path / "keys.env"
    env_file.write_text("".join(f"{name}=file-placement\n" for name in context) + "INFERENCE_API_KEY=allocation-key\n")
    config = _config(tmp_path, env_file)
    compute = config.compute["cluster"]
    compute.forward_env = [*context, *(["INFERENCE_API_KEY"] if mixed else [])]
    monkeypatch.setenv("INFERENCE_API_KEY", "submitted-key")
    for name in context:
        monkeypatch.setenv(name, "caller-placement")
    environment = {f"COPY_{name}": f"runtime:{name}" for name in context}
    _stage_refresh_roles(config, tmp_path, {"driver": environment})
    script = build_sbatch_script(config, "b", config.driver.benchmarks["b"], compute, tmp_path)
    start = script.index("# --- Re-read forwarded variables from compute.env_file ---")
    end = script.index("# --- Auto-resume chain ---", start)
    result = subprocess.run(
        ["bash", "-c", script[start:end]],
        env={"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin", **context},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    snapshot = json.loads((private_directory(tmp_path) / "environment-61.json").read_text())
    assert snapshot == ({"INFERENCE_API_KEY": "allocation-key"} if mixed else {})
    launched = _launch_refreshed_role(tmp_path, "driver", environment, "61", runtime=context)
    assert launched.returncode == 0, launched.stderr
    values = json.loads(launched.stdout)
    for name, value in context.items():
        assert values[f"COPY_{name}"] == value
    assert "file-placement" not in script + result.stdout + result.stderr
    assert "caller-placement" not in script + result.stdout + result.stderr
