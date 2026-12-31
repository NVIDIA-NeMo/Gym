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

"""``SlurmExecutor``: render a run's job scripts, submit them with sbatch and record the submission.

Its recovery of a run's chain (``chain``) and its judge-only jobs (``judge_job``) are mixed in.
"""

import getpass
import re
import shlex
import sys
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import yaml

from nemo_gym import __version__
from nemo_gym.artifacts.run_files import ARTIFACTS_DIRNAME, JOB_SCRIPT_FILENAME
from nemo_gym.eval.recovery.evidence import (
    CollectedEvidence,
)
from nemo_gym.orchestration.api import (
    SAVED_CONFIG,
    SlurmComputeConfig,
    SubmitConfig,
    VllmPDServiceConfig,
)
from nemo_gym.orchestration.executors.base import BaseExecutor, UnsupportedOperationError
from nemo_gym.orchestration.executors.capabilities import Inspectable, LogReadable, Resubmittable, Terminable
from nemo_gym.orchestration.executors.connection import (
    Connection,
    get_connection,
)
from nemo_gym.orchestration.executors.git_ref import validate_gym_install_ref
from nemo_gym.orchestration.executors.otel import (
    COLLECTOR_CONFIG_NAME,
    COLLECTOR_DIR,
    otel_active,
    render_collector_config,
    resolve_token,
    validate_destination,
    validate_gym_telemetry,
)
from nemo_gym.orchestration.executors.script_templates import render_driver_entrypoint
from nemo_gym.orchestration.executors.slurm.chain import (
    ChainRecovery,
)
from nemo_gym.orchestration.executors.slurm.judge_job import (
    JudgeJobs,
)
from nemo_gym.orchestration.executors.slurm.resume_script import SUBMITTING_NAME
from nemo_gym.orchestration.executors.slurm.scheduler import (
    _RESUBMIT_LOCK,
    _UNCONFIRMED,
    _VALID_BENCHMARK_NAME,
    _chain_live_check,
    _parse_sbatch_results,
    _submission_env_exports,
    _submission_exports,
    _submit_commands,
)
from nemo_gym.orchestration.executors.slurm.script import (
    _resolve_env,
    build_sbatch_script,
    planned_directories,
    planned_log_sources,
)
from nemo_gym.orchestration.executors.slurm_control import parse_terminate_output, render_terminate_script
from nemo_gym.orchestration.executors.slurm_logs import parse_log_output, render_read_log_script
from nemo_gym.orchestration.executors.slurm_status import (
    parse_read_files_output,
    parse_status_output,
    render_read_files_script,
    render_status_script,
)
from nemo_gym.orchestration.jobs import (
    LOGS_DIRNAME,
    MANIFEST_NAME,
    RESOLVED_CONFIG_NAME,
    BenchmarkJob,
    JobKey,
    JobRef,
    LogSource,
    ObservedStatus,
    SubmissionRecord,
    new_gym_job_id,
    utc_now,
    utc_timestamp,
)
from nemo_gym.utils.gym_commit import installed_gym_commit


# How long a recovery's post-run MLflow export may take on the login host, its Gym install included.
_EXPORT_TIMEOUT_S = 3600


def _validate_benchmark_names(benchmarks: list[str]) -> None:
    """Fail before anything is staged or copied.

    `_sbatch_command` raises this same check, but only once submission is
    already underway — after staging, connecting, mount validation and the
    rsync. Checking here first means a bad name fails before any of that, and
    fails on `--dry-run` too, instead of the dry run printing a clean script
    listing for a benchmark that could never actually be submitted.
    """
    bad = [name for name in benchmarks if not _VALID_BENCHMARK_NAME.match(name)]
    if bad:
        raise ValueError(
            f"Invalid benchmark name(s) {', '.join(map(repr, bad))}: names must match "
            f"{_VALID_BENCHMARK_NAME.pattern} so they can be reported back from the submit script."
        )


def _validate_mounts(config: SubmitConfig, conn: Connection) -> None:
    entries = [("driver", m) for m in config.driver.mounts]
    for name, service in config.services.items():
        entries += [(f"services.{name}", m) for m in service.mounts]
        if isinstance(service, VllmPDServiceConfig):
            for tier in ("prefill", "decode"):
                entries += [(f"services.{name}.{tier}", m) for m in getattr(service, tier).mounts]
    srcs_by_label = [(label, mount.split(":")[0]) for label, mount in entries]
    if not srcs_by_label:
        return

    # Both connections pipe commands to bash, so one shell program checks the
    # mounts wherever the submit is going -- and the local path exercises the
    # same code the SSH path runs.
    checks = [f'test -e {shlex.quote(src)} || echo "__GYM_MISSING:{src}"' for _, src in srcs_by_label]
    output = conn.run(checks)
    missing = {line[len("__GYM_MISSING:") :] for line in output.splitlines() if line.startswith("__GYM_MISSING:")}

    if missing:
        bad = [(label, src) for label, src in srcs_by_label if src in missing]
        details = "\n".join(f"  {label}: {src!r}" for label, src in bad)
        raise ValueError(f"Mount src paths do not exist:\n{details}")


def _write_run_record(conn: Connection, remote: Path, content: str, **kwargs: bool) -> None:
    """Write a run record, keeping the manifest readable by others whatever the submitter's umask is."""
    conn.write_text(remote, content, readable=remote.name == MANIFEST_NAME, **kwargs)


def _validate_env_file(compute: SlurmComputeConfig, conn: Connection) -> None:
    # Each job reads the file when it starts and keeps its submitted values when it cannot, so a wrong path fails here.
    if compute.env_file is None:
        return
    path = shlex.quote(compute.env_file)
    check = f"test -f {path} && test -r {path} || echo __GYM_UNREADABLE_ENV_FILE"
    if "__GYM_UNREADABLE_ENV_FILE" in conn.run([check]):
        raise ValueError(f"compute env_file is not a readable file on the cluster: {compute.env_file!r}")


class SlurmExecutor(ChainRecovery, JudgeJobs, BaseExecutor, Resubmittable, Terminable, LogReadable, Inspectable):
    """Slurm executor for Pyxis-enabled clusters (https://github.com/NVIDIA/pyxis).

    Every service and the driver are launched via `srun --container-image` so they
    run inside the container specified in their config. Health checks run as plain
    bash inside the sbatch script (no container needed — they just poll HTTP).
    """

    supports_resumable = True
    name = "slurm"

    def run(self, config: SubmitConfig, *, dry_run: bool = False) -> SubmissionRecord | None:
        compute = next(iter(config.compute.values()))
        cluster = next(iter(config.compute))
        submission_env = _submission_env_exports(compute) if not dry_run else []
        benchmark_names = list(config.driver.benchmarks)
        _validate_benchmark_names(benchmark_names)
        # The remote lookup overlaps the other validation, staging, the SSH connect and the mount
        # check; it is joined before anything is copied or queued, so a bad ref still fails first.
        pool = ThreadPoolExecutor(max_workers=1)
        ref_check = pool.submit(validate_gym_install_ref, config)
        pool.shutdown(wait=False)
        token = None
        if otel_active(config):
            token = resolve_token(config)
            validate_destination(config)
            validate_gym_telemetry(config)
        now = utc_now()
        gym_job_id = new_gym_job_id(now)
        remote_run_dir = Path(config.job.output_path) / gym_job_id

        if dry_run:
            ref_check.result()
            self._dry_run(config, compute, remote_run_dir)
            return None

        record = self._pending_record(
            cluster,
            compute,
            gym_job_id,
            now,
            remote_run_dir,
            benchmark_names,
            planned_log_sources(config, compute),
            config,
        )
        record.environment = self.submission_environment(
            config,
            required_env=compute.forward_env,
            forwarded_env=[*compute.forward_env, *([config.otel.token_env] if token is not None else [])],
        )
        with tempfile.TemporaryDirectory(prefix="gym-submit-") as staging_str:
            staging = self._stage(config, compute, remote_run_dir, Path(staging_str))
            with get_connection(compute.hostname) as conn:
                _validate_mounts(config, conn)
                _validate_env_file(compute, conn)
                ref_check.result()
                conn.copy(staging, remote_run_dir)
                token_export = [f"export {config.otel.token_env}={shlex.quote(token)}"] if token is not None else []
                # Both copies of the record exist before the first sbatch: from here on, a job may be queued whatever
                # happens to this process or its connection.
                write_record = partial(_write_run_record, conn)
                self.persist_pending(record, config, write_record)
                submits = _submit_commands(
                    {name: remote_run_dir / name / JOB_SCRIPT_FILENAME for name in benchmark_names}
                )
                # Said now, because a command killed while Slurm is asked cannot say it later.
                print(f"Submitting {gym_job_id}; its record is in {remote_run_dir}", file=sys.stderr)
                try:
                    output = conn.run([*submission_env, *token_export, *submits])
                except Exception as error:
                    raise RuntimeError(
                        f"Slurm's reply to submission {gym_job_id} was lost, so its jobs may be queued or running. "
                        f"Before submitting again, check `gym job status {gym_job_id}` and cancel what you do not "
                        f"need. Its record is in {remote_run_dir}. Cause: {error}"
                    ) from error
                record = self._with_sbatch_results(record, output)
                # Inside the connection, because that is the transport the write
                # needs and reopening one would cost a second connection per
                # submit. Ordering and failure handling live in the base class.
                self.persist_submitted(record, write_record)

        return record

    def export_tracking(
        self,
        record: SubmissionRecord,
        benchmark: str,
        evidence: CollectedEvidence | None,
        *,
        post_run: str | None = None,
    ) -> dict[str, Any]:
        """Run a configured export or finalize live MLflow tracking on the login host.

        The export runs where the remote Store reader runs, with the run's saved pinned Gym install (and its MLflow
        extra) in a temporary checkout: it only reads the saved artifacts and talks to the tracking server, so it needs
        no allocation. It takes the benchmark's saved `mlflow_*` and `upload_rollouts` run settings, and its
        credentials as the driver did: the submission's forwarded environment and the driver's env. Gym's export takes
        the run lock, prepares the health metrics and writes the receipt bound to the artifact digests, and skips a run
        that already has one. The resubmit lock is held and no job of the chain may be live meanwhile.
        """
        from nemo_gym.orchestration.executors.utils import flatten_export_args, flatten_run_args
        from nemo_gym.orchestration.exports import (
            RESULT_JSON_FPATH_KEY,
            effective_exports,
            export_install_extras,
            export_run_settings,
            pending_exports,
        )

        name = post_run or "mlflow"

        def failed(error: str) -> dict[str, Any]:
            return {"exporter": name, "host": "login", "state": "failed", "error": error}

        job_dir = Path(record.benchmark_job(benchmark).job_dir)
        try:
            with get_connection(record.hostname) as conn:
                config = self._saved_config(conn, self._config_dir(conn, record, benchmark))
                install = config.driver.gym_install
                if install is None or re.fullmatch(r"[0-9a-fA-F]{40}", install.ref) is None:
                    return failed("the post-run export requires the run's saved immutable Gym ref")
                if post_run is not None:
                    exports = effective_exports(config, benchmark)
                    if name not in exports:
                        return failed(f"{name} is no longer configured for {benchmark}")
                    settings = export_run_settings(
                        name, exports[name], benchmark_name=benchmark, gym_job_id=record.gym_job_id, bench_dir=job_dir
                    )
                    command = " ".join(
                        ["python3 -m nemo_gym.orchestration.export_step", shlex.quote(name)]
                        + flatten_export_args(settings)
                    )
                    extras = export_install_extras([name])
                else:
                    run = config.driver.benchmarks[benchmark].run
                    settings = {k: v for k, v in run.items() if k.startswith("mlflow_") or k == "upload_rollouts"}
                    rollouts = job_dir / "artifacts" / "rollouts.jsonl"
                    command = " ".join(
                        ["gym eval export mlflow", shlex.quote(f"+rollouts_jsonl_fpath={rollouts}")]
                        + flatten_run_args(settings)
                    )
                    extras = ("mlflow",)
                entrypoint = render_driver_entrypoint(
                    repo=install.repo,
                    ref=install.ref,
                    prepare_cmd=None,
                    command=command,
                    extras=extras,
                    cleanup=True,
                )
                chain = evidence.job_chain if evidence is not None else []
                commands = _submission_exports(config) + [
                    'fail() { echo "Error: $*" >&2; exit 1; }',
                    f"cd {shlex.quote(str(job_dir))} || fail 'job directory unavailable'",
                    f"(set -o noclobber; : > {_RESUBMIT_LOCK}) 2>/dev/null || fail 'another recovery holds the lock'",
                    f"trap 'rm -f {_RESUBMIT_LOCK}' EXIT",
                    *(_chain_live_check(chain, "a job of the chain is still live") if chain else []),
                    "unset VIRTUAL_ENV UV_PYTHON PYTHONPATH PYTHONHOME",
                    f"_gym_out=$({_resolve_env(config.driver.env)}timeout --kill-after=10s {_EXPORT_TIMEOUT_S}s "
                    f"{entrypoint} 2>&1); _gym_rc=$?",
                    "printf '%s\n' \"$_gym_out\" | tail -n 40",
                    'echo "__GYM_EXPORT_RC:$_gym_rc"',
                ]
                output = conn.run(commands)
                # A run can be pinned back to a Gym from before the metrics digest, whose step skips every finished
                # result, changed metrics or not.
                outdated = (
                    post_run is not None
                    and f"Export {name}: skipped" in output.splitlines()
                    and name in pending_exports(conn, job_dir, [name])
                )
        except (RuntimeError, OSError, ValueError) as error:
            return failed(str(error))
        state = re.findall(rf"^Export {re.escape(name)}: (\w+)$", output, re.MULTILINE)
        run_id = re.findall(r"^  run_id: (\S+)$", output, re.MULTILINE)
        rc = re.findall(r"^__GYM_EXPORT_RC:(\d+)$", output, re.MULTILINE)
        result = {"exporter": name, "host": "login", "state": state[-1] if state else "failed"}
        if run_id:
            result["run_id"] = run_id[-1]
        if result["state"] not in ("succeeded", "skipped") or rc != ["0"]:
            tail = [line for line in output.splitlines() if not line.startswith("__GYM_EXPORT_RC:")][-5:]
            result |= {"state": "failed", "error": f"exit code {rc[-1] if rc else 'unknown'}: " + " | ".join(tail)}
        elif outdated:
            error = (
                f"the run's pinned Gym {install.ref} skipped it because of an earlier result; "
                f"remove {settings[RESULT_JSON_FPATH_KEY]} and recover again"
            )
            result |= {"state": "failed", "error": error}
        return result

    def installed_commit(self) -> str | None:
        """The Gym commit this launcher runs; the same value the judge-only job and a repin are checked against."""
        return installed_gym_commit()

    def gym_pin(self, record: SubmissionRecord, *, benchmark: str | None = None) -> str | None:
        """The full Gym commit the run's saved config pins its driver to; None when there is none or it is unreadable."""
        try:
            with get_connection(record.hostname) as conn:
                install = self._saved_config(conn, self._config_dir(conn, record, benchmark)).driver.gym_install
        except (OSError, RuntimeError, ValueError):
            return None
        ref = install.ref if install is not None else None
        return ref if ref is not None and re.fullmatch(r"[0-9a-f]{40}", ref) else None

    def connection_key(self, record: SubmissionRecord) -> str:
        return record.hostname or "local"

    def query_states(self, refs: list[JobRef]) -> dict[JobKey, ObservedStatus]:
        """One script on one connection: a single squeue, a single sacct and each job directory's state files."""
        if not refs:
            return {}
        with get_connection(refs[0].record.hostname) as conn:
            output = conn.run(render_status_script(refs))
        return parse_status_output(output, refs)

    def read_run_files(self, record: SubmissionRecord, paths: list[Path]) -> dict[Path, str | None]:
        with get_connection(record.hostname) as conn:
            output = conn.run(render_read_files_script(paths))
        return parse_read_files_output(output, paths)

    def terminate(self, record: SubmissionRecord, job: BenchmarkJob) -> None:
        """Cancel everything of `job` that is queued or running, the pending jobs first, in one script."""
        with get_connection(record.hostname) as conn:
            output = conn.run(render_terminate_script(job))
        stopped, errors = parse_terminate_output(output)
        if errors:
            raise RuntimeError(f"Could not stop {job.benchmark}: {'; '.join(errors)}")
        ref = JobRef(record, job)
        if not stopped and job.job_id is None and not self.query_states([ref])[ref.key].job_ids:
            raise RuntimeError(
                f"Slurm has no queued or running job of {job.benchmark}, so nothing was stopped. If its submission was "
                "interrupted, Slurm may still queue it: check its status again."
            )

    def stream_logs(
        self, record: SubmissionRecord, job: BenchmarkJob, *, source: LogSource, tail: int | None, follow: bool
    ) -> Iterator[str]:
        """The lines of `source`, read in one call; the location is relative to the job directory."""
        if follow:
            raise UnsupportedOperationError("slurm executor cannot follow a log yet; use --tail N")
        if tail is not None and tail < 0:
            raise ValueError(f"--tail must be 0 or more, got {tail}.")
        path = Path(job.job_dir) / source.location
        with get_connection(record.hostname) as conn:
            output = conn.run(render_read_log_script(path, tail))
        return iter(parse_log_output(output, path))

    @staticmethod
    def _config_dir(conn: Connection, record: SubmissionRecord, benchmark: str | None) -> Path:
        """Use the benchmark's own config after its first independent recovery."""
        if benchmark is not None and len(record.benchmarks) > 1:
            job_dir = Path(record.benchmark_job(benchmark).job_dir)
            path = shlex.quote(str(job_dir / RESOLVED_CONFIG_NAME))
            if conn.run([f"if test -e {path}; then echo present; fi"]).strip() == "present":
                return job_dir
        return Path(record.run_dir)

    @staticmethod
    def _saved_config(conn: Connection, run_dir: Path) -> SubmitConfig:
        """The resolved config saved for this run when it was submitted, so a resubmit repeats what submit did."""
        resolved = run_dir / RESOLVED_CONFIG_NAME
        text = conn.run([f"cat {shlex.quote(str(resolved))}"])
        return SubmitConfig.model_validate(yaml.safe_load(text), context={SAVED_CONFIG: True})

    def _pending_record(
        self,
        cluster: str,
        compute: SlurmComputeConfig,
        gym_job_id: str,
        now: datetime,
        remote_run_dir: Path,
        benchmark_names: list[str],
        log_sources: list[LogSource],
        config: SubmitConfig,
    ) -> SubmissionRecord:
        """The submission before Slurm is asked: its jobs have neither an id nor an error yet."""
        benchmarks = [
            BenchmarkJob(
                benchmark=name,
                job_dir=str(remote_run_dir / name),
                log_sources=log_sources,
                **planned_directories(config, name, remote_run_dir / name),
            )
            for name in benchmark_names
        ]
        return SubmissionRecord(
            gym_job_id=gym_job_id,
            gym_version=__version__,
            gym_commit=installed_gym_commit(),
            submitted_at=utc_timestamp(now),
            run_dir=str(remote_run_dir),
            cluster=cluster,
            executor=self.name,
            hostname=compute.hostname,
            submitted_by=getpass.getuser(),
            benchmarks=benchmarks,
        )

    @staticmethod
    def _with_sbatch_results(record: SubmissionRecord, output: str) -> SubmissionRecord:
        results = _parse_sbatch_results(output)
        benchmarks = []
        for job in record.benchmarks:
            # The connection may have dropped after Slurm accepted the job but before its marker arrived.
            job_id, error = results.get(job.benchmark, (None, _UNCONFIRMED + "no result for this benchmark"))
            benchmarks.append(job.model_copy(update={"job_id": job_id, "error": error}))
        return record.model_copy(update={"benchmarks": benchmarks})

    def _dry_run(self, config: SubmitConfig, compute: SlurmComputeConfig, remote_run_dir: Path) -> None:
        print(f"[dry-run] remote run dir: {remote_run_dir}")
        for name, benchmark in config.driver.benchmarks.items():
            script = build_sbatch_script(config, name, benchmark, compute, remote_run_dir / name)
            print(f"\n{'=' * 60}")
            print(f"[dry-run] sbatch script for benchmark: {name}")
            print(f"{'=' * 60}")
            print(script)
            if otel_active(config):
                print(f"\n{'=' * 60}")
                print(f"[dry-run] {COLLECTOR_DIR}/{COLLECTOR_CONFIG_NAME} for benchmark: {name}")
                print(f"{'=' * 60}")
                print(render_collector_config(config, name, remote_run_dir / name))

    def _stage(self, config: SubmitConfig, compute: SlurmComputeConfig, remote_run_dir: Path, staging: Path) -> Path:
        # rsync -a copies these modes to the cluster. The temp dir is created 0700, which would
        # hide the run from other users; job.sh holds resolved secrets, so it stays owner-only.
        staging.chmod(0o755)
        for name, benchmark in config.driver.benchmarks.items():
            bench_dir = staging / name
            bench_dir.mkdir()
            # A resubmit can see the pending record before the remote submit shell even starts.
            (bench_dir / SUBMITTING_NAME).touch()
            (bench_dir / LOGS_DIRNAME).mkdir()
            (bench_dir / ARTIFACTS_DIRNAME).mkdir()
            # The caller's umask may be 077; these folders must stay readable like the run dir.
            for directory in (bench_dir, bench_dir / LOGS_DIRNAME, bench_dir / ARTIFACTS_DIRNAME):
                directory.chmod(0o755)
            script = build_sbatch_script(config, name, benchmark, compute, remote_run_dir / name)
            job_script = bench_dir / JOB_SCRIPT_FILENAME
            job_script.write_text(script)
            job_script.chmod(0o600)
            if otel_active(config):
                (bench_dir / COLLECTOR_DIR).mkdir()
                (bench_dir / COLLECTOR_DIR).chmod(0o755)
                (bench_dir / COLLECTOR_DIR / COLLECTOR_CONFIG_NAME).write_text(
                    render_collector_config(config, name, remote_run_dir / name)
                )
        return staging
