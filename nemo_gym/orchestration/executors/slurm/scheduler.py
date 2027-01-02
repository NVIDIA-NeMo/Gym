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

"""The Slurm commands the executor's parts share: sbatch and its reply, partition limits, live checks."""

import os
import re
import shlex
from pathlib import Path
from typing import Any

from nemo_gym.eval.recovery.decision import (
    LIVE_JOB_STATES,
)
from nemo_gym.orchestration.api import (
    SlurmComputeConfig,
    SubmitConfig,
)
from nemo_gym.orchestration.executors.connection import (
    Connection,
)
from nemo_gym.orchestration.executors.otel import (
    resolve_token,
    validate_destination,
)
from nemo_gym.orchestration.executors.slurm.resume_script import (
    JOB_CHAIN_NAME,
    RESUBMIT_LOCK_NAME,
    SUBMITTED_JOB_NAME,
    SUBMITTING_NAME,
    _walltime_to_seconds,
)


def _slurm_time_limit_seconds(text: str) -> int | None:
    """A partition time limit as sinfo prints it (``%l``) in seconds; None for ``UNLIMITED`` or ``infinite``.

    Takes Slurm's duration spellings (``MM``, ``MM:SS``, ``HH:MM:SS``, ``D-HH``, ``D-HH:MM``, ``D-HH:MM:SS``) and
    raises ValueError for anything else, such as ``n/a``.
    """
    value = text.strip()
    if value.upper() in ("UNLIMITED", "INFINITE"):
        return None
    return _walltime_to_seconds(value)


def _slurm_duration(seconds: int) -> str:
    """``seconds`` as a Slurm time limit, ``HH:MM:SS``."""
    return f"{seconds // 3600:02}:{seconds % 3600 // 60:02}:{seconds % 60:02}"


def _partition_time_limit(conn: Connection, compute: SlurmComputeConfig) -> dict[str, Any]:
    """The partition a job of ``compute`` queues on and its MaxTime, read with sinfo over ``conn``.

    The partitions are the node pools' ones, else ``extra_args.partition`` (a list ``a,b`` allowed), else the
    cluster's default one. Every one must be listed, and the lowest limit applies: ``partition`` names it,
    ``max_time`` is sinfo's text and ``max_time_s`` its seconds (None when unlimited); ``error`` says why they are
    unknown.
    """
    pools = sorted({pool.partition for pool in compute.node_pools.values()})
    partition = ",".join(pools) if pools else compute.extra_args.get("partition")
    limit: dict[str, Any] = {"partition": partition, "max_time": None, "max_time_s": None, "error": None}
    try:
        if partition is not None:
            names = str(partition).split(",")
            rows = [
                line.split()
                for line in conn.run([f"sinfo -h -p {shlex.quote(str(partition))} -o '%P %l'"]).splitlines()
            ]
            listed = {row[0].rstrip("*"): row[1] for row in rows if len(row) == 2}
            missing = [name for name in names if name not in listed]
            if missing:
                raise ValueError(f"sinfo lists no partition {', '.join(missing)}")
            parsed = [(_slurm_time_limit_seconds(listed[name]), listed[name], name) for name in names]
        else:
            rows = [line.split() for line in conn.run(["sinfo -h -o '%P %l'"]).splitlines()]
            default = [row for row in rows if len(row) == 2 and row[0].endswith("*")]
            if not default:
                raise ValueError("sinfo names no default partition")
            name, text = default[0][0].rstrip("*"), default[0][1]
            parsed = [(_slurm_time_limit_seconds(text), text, name)]
    except (RuntimeError, OSError, ValueError) as error:
        return limit | {"error": str(error).strip().splitlines()[-1] if str(error).strip() else type(error).__name__}
    bounded = [item for item in parsed if item[0] is not None]
    seconds, text, name = min(bounded) if bounded else (None, parsed[0][1], parsed[0][2])
    limit |= {"partition": name, "max_time": text, "max_time_s": seconds}
    return _bound_by_qos(conn, compute, limit)


def _bound_by_qos(conn: Connection, compute: SlurmComputeConfig, limit: dict[str, Any]) -> dict[str, Any]:
    """``limit`` lowered to the MaxWall of the job's QoS (``extra_args.qos``) when that is shorter: a QoS with
    DenyOnLimit refuses a longer job at sbatch even though the partition allows it. ``qos`` names the QoS whose
    MaxWall applies, else None; a QoS that sacctmgr cannot read leaves the partition's limit."""
    limit = limit | {"qos": None}
    if not (qos := compute.extra_args.get("qos")):
        return limit
    try:
        answer = conn.run([f"sacctmgr -n -P show qos {shlex.quote(str(qos))} format=MaxWall"]).strip()
        seconds = _slurm_time_limit_seconds(answer.splitlines()[0]) if answer else None
    except (RuntimeError, OSError, ValueError, IndexError):
        return limit
    if seconds is not None and (limit["max_time_s"] is None or seconds < limit["max_time_s"]):
        return limit | {"max_time": answer.splitlines()[0], "max_time_s": seconds, "qos": str(qos)}
    return limit


# Each sbatch reports its own result on a line that names its benchmark, so a
# failure cannot shift the benchmarks after it onto the wrong job ids.
_MARKER = "__GYM_JOB:"

# Benchmark names are interpolated into the marker line, so they must not carry
# its delimiter or anything the shell would act on.
_VALID_BENCHMARK_NAME = re.compile(r"^[A-Za-z0-9._-]+$")

# Real `sbatch --parsable` output is a bare "<id>" or a federated "<id>;<cluster>".
# stderr is merged onto the same line (see `_sbatch_command`), and a *successful*
# sbatch can still print a warning (job_submit plugin notices, QOS/ntasks
# adjustments are routine on production Slurm) — so only the payload's last
# whitespace-delimited token is checked against this, not the whole line.
_JOB_ID_RE = re.compile(r"^\d+(;\S+)?$")

# The same phrase introduces both refusals and transport errors. Only text after it describes the failure.
# Keep this expression compatible with Python and grep -E in the resubmit shell.
_SBATCH_FAILURE = "Batch job submission failed"
_SBATCH_TRANSPORT_ERROR = (
    _SBATCH_FAILURE + ".*(timed out|unable to contact|socket|zero bytes|connection|not connected|broken pipe)"
)
_UNCONFIRMED = "sbatch did not confirm submission: "

# Held by `gym eval resubmit` from its scheduler check to its sbatch, so two resubmits cannot both queue a job.
_RESUBMIT_LOCK = RESUBMIT_LOCK_NAME

# Status and resubmit must agree on the last accepted id, even after a later refusal. Parse the last
# word before the optional cluster suffix in bash, since status may cover hundreds of job directories.
_READ_SBATCH_ANSWERS = (
    "_gym_read_answers() {",
    '  submitted=""; answer=""; after=""',
    '  while IFS= read -r _line || [ -n "$_line" ]; do',
    '    _previous=""',
    '    if [[ $_line =~ ^after=([0-9]+)" " ]]; then _previous=${BASH_REMATCH[1]}; _line=${_line#* }; fi',
    "    answer=$_line",
    "    [[ $_line == *:0 ]] || continue",
    '    _id=${_line%:0}; _id=${_id%"${_id##*[![:space:]]}"}; _id=${_id##*[[:space:]]}',
    "    if [[ $_id =~ ^([0-9]+)(\\;[^[:space:]]+)?$ ]]; then",
    '      submitted="$submitted,${BASH_REMATCH[1]}"; after=$_previous',
    "    fi",
    f'  done 2>/dev/null < "$1/{SUBMITTED_JOB_NAME}" || true',
    "}",
)


def _chain_live_check(chain: list[str], live_error: str) -> list[str]:
    """Shell lines that fail unless the scheduler confirms that no job of `chain` waits or runs.

    Slurm drops a finished job from the controller after MinJobAge, and `squeue -j` then exits 1 with "Invalid job
    id specified" once it knows none of the ids. That is no answer about the jobs, so sacct, which keeps finished
    jobs, decides: a job whose latest incarnation (highest Restarts; sacct -D lists every requeue) is in one of the
    `LIVE_JOB_STATES` is live, and one it does not know is not. Any other squeue failure, or a failing sacct, leaves
    the scheduler unknown.
    """
    ids = shlex.quote(",".join(chain))
    live_states = "|".join(sorted(LIVE_JOB_STATES))
    return [
        f"if _gym_queue=$(squeue --all --noheader -j {ids} --format=%A 2>&1); then "
        "live=$(printf '%s\n' \"$_gym_queue\" | grep -E '^[0-9]' || true); "
        "elif printf '%s' \"$_gym_queue\" | grep -q 'Invalid job id specified'; then "
        f"_gym_accounting=$(sacct -D -n -P -X -j {ids} --format=JobIDRaw,State,Restarts) || fail 'scheduler unknown'; "
        "live=$(printf '%s\n' \"$_gym_accounting\" | awk -F'|' "
        '\'NF >= 2 {split($2, s, " "); state = s[1]; sub(/[+]$/, "", state); '
        "if (!($1 in restarts) || $3 + 0 >= restarts[$1]) {restarts[$1] = $3 + 0; latest[$1] = state}} "
        f"END {{for (id in latest) if (latest[id] ~ /^({live_states})$/) print id}}'); "
        "else fail 'scheduler unknown'; fi",
        f'[ -z "$live" ] || fail "{live_error}"',
    ]


def _sbatch_command(benchmark: str, script: Path, *, keep_answer: bool = False) -> str:
    """One `sbatch` that reports its own benchmark, exit status and output.

    `rc` is captured immediately: `$?` after the `tr` pipeline would be *tr's*
    status, which is zero however badly sbatch failed. `tr` flattens sbatch's
    multi-line error messages so the whole result stays on one marker line.

    `keep_answer` also adds the output and exit status to a file beside the script, for a submitter that is gone before
    it reads the marker. They are saved first: with nobody reading, printing the marker ends the shell. The job may be
    queued by then, so a failed write is ignored.
    """
    if not _VALID_BENCHMARK_NAME.match(benchmark):
        raise ValueError(
            f"Invalid benchmark name {benchmark!r}: names must match {_VALID_BENCHMARK_NAME.pattern} "
            "so they can be reported back from the submit script."
        )
    before = save = ""
    if keep_answer:
        # A job may start before sbatch returns. Capture the last started job before asking, so a later
        # reader can place even an unstarted submission relative to the chain, across job id rollover.
        chain = shlex.quote(str(script.with_name(JOB_CHAIN_NAME)))
        kept = shlex.quote(str(script.with_name(SUBMITTED_JOB_NAME)))
        before = f'previous=""; if [ -s {chain} ]; then previous=$(tail -n 1 {chain}) || previous=""; fi; '
        save = f'echo "${{previous:+after=$previous }}$out:$rc" 2>/dev/null >> {kept} || true; '
    return (
        before
        # A job that inherits PWD keeps the symlinked path, while the first job of the run resolved it.
        + f"out=$(env -u PWD sbatch --parsable {shlex.quote(str(script))} 2>&1); rc=$?; "
        "out=$(echo \"$out\" | tr '\\n' ' '); " + save + f'echo "{_MARKER}{benchmark}:$rc:$out"'
    )


def _submit_commands(scripts: dict[str, Path]) -> list[str]:
    """One `sbatch` per benchmark, with a marker in each job directory until its `sbatch` has answered.

    The markers arrive with the scripts, before the record is visible. A job may start before `sbatch` answers,
    so only resubmit checks them. The exit trap also clears the markers of benchmarks the shell never reached.

    In braces, bash reads every line before it runs one: a connection dropped while sending queues nothing, instead of
    queueing a job whose answer is not kept.
    """
    markers = [shlex.quote(str(script.with_name(SUBMITTING_NAME))) for script in scripts.values()]
    lines = ["{", f"trap {shlex.quote('rm -f ' + ' '.join(markers))} EXIT"]
    for (benchmark, script), marker in zip(scripts.items(), markers, strict=True):
        lines += [_sbatch_command(benchmark, script, keep_answer=True), f"rm -f {marker} || true"]
    return [*lines, "}"]


def _parse_sbatch_results(output: str) -> dict[str, tuple[str | None, str | None]]:
    """Benchmark name to `(job_id, error)`, exactly one of which is set."""
    results: dict[str, tuple[str | None, str | None]] = {}
    for line in output.splitlines():
        if not line.startswith(_MARKER):
            continue
        benchmark, _, rest = line[len(_MARKER) :].partition(":")
        status, _, payload = rest.partition(":")
        payload = payload.strip()
        if status == "0":
            tokens = payload.split()
            candidate = tokens[-1] if tokens else ""
            if _JOB_ID_RE.match(candidate):
                # A federated sbatch answers "jobid;cluster"; the ledger wants the id.
                results[benchmark] = (candidate.split(";")[0], None)
            else:
                # Exit 0 with no usable id is no evidence that the job was refused.
                results[benchmark] = (None, _UNCONFIRMED + (payload or "exit 0 with no output"))
        elif not status.isdigit() or int(status) >= 128:
            # A signal may have killed sbatch after the controller accepted the job.
            results[benchmark] = (None, _UNCONFIRMED + (payload or f"sbatch exited {status}"))
        else:
            results[benchmark] = (None, payload or f"sbatch exited {status}")
    return results


def is_sbatch_unanswered(output: str) -> bool:
    """Whether a recorded error leaves open the possibility that Slurm queued the job."""
    return output.startswith(_UNCONFIRMED) or re.search(_SBATCH_TRANSPORT_ERROR, output, re.IGNORECASE) is not None


def is_sbatch_refusal(status: str, output: str) -> bool:
    """Whether sbatch said that it queued nothing, rather than that it could not find out."""
    if not status.isdecimal() or not 0 < int(status) < 128:
        return False
    return _SBATCH_FAILURE in output and not is_sbatch_unanswered(output)


def _sbatch_refusal_check() -> str:
    """Test the same refusal under the resubmit lock, before checking that the queue is empty."""
    return (
        f'[[ $rc -gt 0 && $rc -lt 128 && $out == *"{_SBATCH_FAILURE}"* ]] '
        f'&& ! grep -qiE {shlex.quote(_SBATCH_TRANSPORT_ERROR)} <<< "$out"'
    )


def _submission_env_exports(compute: SlurmComputeConfig) -> list[str]:
    """Forward explicitly selected values over SSH stdin, never into artifacts."""
    missing = [name for name in compute.forward_env if name not in os.environ]
    if missing:
        raise ValueError(f"compute.forward_env variables are unset: {', '.join(missing)}")
    return [f"export {name}={shlex.quote(os.environ[name])}" for name in sorted(set(compute.forward_env))]


def _submission_exports(config: SubmitConfig) -> list[str]:
    """What `run()` exports ahead of sbatch: the forwarded values, then the telemetry token when it is on."""
    exports = _submission_env_exports(next(iter(config.compute.values())))
    token = resolve_token(config)
    validate_destination(config)
    if token is not None:
        exports.append(f"export {config.otel.token_env}={shlex.quote(token)}")
    return exports
