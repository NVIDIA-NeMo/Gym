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

"""How the Slurm executor looks at the jobs it queued.

One script per host asks Slurm about every job directory of every record at once: a single `squeue` for
the whole batch, a single `sacct` over every job id any of them has had, and the state files each job
directory holds. The cost grows with the number of hosts, not with the number of submissions. Jobs are
found by where they run, not by the recorded id, so a job started by hand, a resumed one, or one
resubmitted from another machine is still seen.
"""

import base64
import re
import shlex
from collections.abc import Iterable
from pathlib import Path

from nemo_gym.orchestration.executors.slurm.resume_script import JOB_CHAIN_NAME, SUBMITTED_JOB_NAME
from nemo_gym.orchestration.executors.slurm.scheduler import is_sbatch_refusal, is_sbatch_unanswered
from nemo_gym.orchestration.jobs import CHAIN_INCOMPLETE_FILE, EVAL_EXIT_FILE, JobKey, JobRef, JobState, ObservedStatus


# Every line of the script's output that carries an answer starts with this, so a warning from a shell
# profile or from Slurm cannot be mistaken for one.
_MARK = "__GYM_STATE"
_SEP = ":"

# What an answer line is about: `<_MARK><_SEP><kind><_SEP><payload>`.
_KIND_SQUEUE_ERROR = "squeue-error"
_KIND_ACCT_ERROR = "acct-error"
_KIND_CHAIN = "chain"
_KIND_ANSWER = "answer"
_KIND_ACTIVE = "active"
_KIND_FILE = "file"
_KIND_ACCT = "acct"

# Read at most this much of a state file; they hold a short reason or an exit code.
_STATE_FILE_BYTES = 4096

# The state files read from each job directory, in the order they are asked for.
STATE_FILES = (CHAIN_INCOMPLETE_FILE, EVAL_EXIT_FILE)

_PENDING_STATES = {"PENDING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "RESV_DEL_HOLD"}
_ACTIVE_STATES = {"RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "RESIZING", "SIGNALING", "STAGE_OUT", "STOPPED"}
_FAILED_STATES = {
    "FAILED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
    "REVOKED",
    "SPECIAL_EXIT",
}


def render_status_script(refs: Iterable[JobRef]) -> list[str]:
    """The commands that report the state of every job in `refs`, on one connection."""
    lines = [
        "set +e",
        "squeue_out=$(squeue --me --all --noheader --format='%i|%T|%Z' 2>&1); squeue_rc=$?",
        f'if [ "$squeue_rc" -ne 0 ]; then echo "{_MARK}{_SEP}{_KIND_SQUEUE_ERROR}{_SEP}$(echo "$squeue_out" | tr "\\n" " ")"; squeue_out=""; fi',
        'ids=""',
        # Accepted ids in submission order and the newest answer. The id is the last word,
        # before the cluster name a federated sbatch adds. In plain bash, because a status can cover hundreds of jobs
        # and each program started per job adds up.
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
        f'  done 2>/dev/null < "$dir/{SUBMITTED_JOB_NAME}"',
        "}",
    ]
    for index, ref in enumerate(refs):
        tag = f"r{index}"
        # Only digits reach the sacct id list: the recorded id is data from a file on disk.
        recorded = ref.job.job_id if ref.job.job_id and ref.job.job_id.isdigit() else ""
        lines += [
            f"dir={shlex.quote(ref.job.job_dir)}",
            f'chain=$(tr "\\n" "," < "$dir/{JOB_CHAIN_NAME}" 2>/dev/null)',
            "_gym_read_answers",
            # Only the newest answer can say why there is no job, and its end holds the error and the exit status.
            f'if [ -n "$answer" ] && [ -z "$submitted" ]; then echo "{_MARK}{_SEP}{_KIND_ANSWER}{_SEP}{tag}:'
            f'$(printf "%s" "$answer" | tail -c {_STATE_FILE_BYTES} | base64 | tr -d "\\n")"; fi',
            f'echo "{_MARK}{_SEP}{_KIND_CHAIN}{_SEP}{tag}:$chain:$submitted:$after"',
            f'ids="$ids,$chain,$submitted,{recorded}"',
            # squeue's %Z is the --chdir path as given while the directory here may be the resolved one,
            # so the two are compared as the same file (-ef), never as strings.
            'while IFS="|" read -r _id _state _cwd; do',
            f'  if [ -n "$_cwd" ] && [ "$_cwd" -ef "$dir" ]; then echo "{_MARK}{_SEP}{_KIND_ACTIVE}{_SEP}{tag}:$_id|$_state"; fi',
            'done <<< "$squeue_out"',
            f"for _f in {' '.join(STATE_FILES)}; do",
            f'  if [ -f "$dir/$_f" ] && _encoded=$(set -o pipefail; head -c {_STATE_FILE_BYTES} "$dir/$_f" 2>/dev/null'
            ' | base64 | tr -d "\\n"); then',
            f'    echo "{_MARK}{_SEP}{_KIND_FILE}{_SEP}{tag}:$_f:$_encoded"',
            "  fi",
            "done",
        ]
    lines += [
        'ids=$(echo "$ids" | tr "," "\\n" | grep -E "^[0-9]+$" | sort -un | paste -sd, -)',
        'if [ -n "$ids" ]; then',
        '  acct=$(sacct -j "$ids" -X -P -n -o JobID,State,ExitCode 2>&1); acct_rc=$?',
        f'  if [ "$acct_rc" -eq 0 ]; then echo "$acct" | sed "s/^/{_MARK}{_SEP}{_KIND_ACCT}{_SEP}/";'
        f' else echo "{_MARK}{_SEP}{_KIND_ACCT_ERROR}{_SEP}$(echo "$acct" | tr "\\n" " ")"; fi',
        "fi",
        "true",
    ]
    return lines


def parse_status_output(output: str, refs: list[JobRef]) -> dict[JobKey, ObservedStatus]:
    """What `render_status_script` reported, as one `ObservedStatus` per job in `refs`."""
    chains: dict[str, list[str]] = {}
    submissions: dict[str, list[str]] = {}
    predecessors: dict[str, str] = {}
    answers: dict[str, str] = {}
    active: dict[str, list[tuple[str, str]]] = {}
    files: dict[str, dict[str, str]] = {}
    accounting: dict[str, tuple[str, int | None]] = {}
    squeue_error = acct_error = None

    for line in output.splitlines():
        if not line.startswith(f"{_MARK}{_SEP}"):
            continue
        kind, _, rest = line[len(_MARK) + len(_SEP) :].partition(_SEP)
        if kind == _KIND_SQUEUE_ERROR:
            squeue_error = rest.strip()
        elif kind == _KIND_ACCT_ERROR:
            acct_error = rest.strip()
        elif kind == _KIND_CHAIN:
            tag, _, ids = rest.partition(":")
            started, _, rest = ids.partition(":")
            submitted, _, predecessors[tag] = rest.partition(":")
            chains[tag] = [job_id for job_id in started.split(",") if job_id.isdigit()]
            submissions[tag] = [job_id for job_id in submitted.split(",") if job_id.isdigit()]
        elif kind == _KIND_ANSWER:
            tag, _, encoded = rest.partition(":")
            answers[tag] = base64.b64decode(encoded).decode("utf-8", errors="replace").strip()
        elif kind == _KIND_ACTIVE:
            tag, _, job = rest.partition(":")
            job_id, _, state = job.partition("|")
            active.setdefault(tag, []).append((job_id, state.strip()))
        elif kind == _KIND_FILE:
            tag, _, rest = rest.partition(":")
            name, _, encoded = rest.partition(":")
            files.setdefault(tag, {})[name] = base64.b64decode(encoded).decode("utf-8", errors="replace")
        elif kind == _KIND_ACCT:
            job_id, _, rest = rest.partition("|")
            state, _, exit_code = rest.partition("|")
            if job_id.isdigit():
                accounting[job_id] = (state.strip(), _exit_status(exit_code))

    return {
        ref.key: _observe(
            ref,
            chain=chains.get(f"r{index}", []),
            submitted=submissions.get(f"r{index}", []),
            after=predecessors.get(f"r{index}"),
            answer=answers.get(f"r{index}"),
            active=active.get(f"r{index}", []),
            files=files.get(f"r{index}", {}),
            accounting=accounting,
            squeue_error=squeue_error,
            acct_error=acct_error,
        )
        for index, ref in enumerate(refs)
    }


def render_read_files_script(paths: Iterable[Path]) -> list[str]:
    """The commands that print each readable file of `paths`, encoded so a file cannot break the output."""
    lines = ["set +e"]
    for index, path in enumerate(paths):
        quoted = shlex.quote(str(path))
        lines.append(
            f'if [ -f {quoted} ] && [ -r {quoted} ]; then echo "{_MARK}{_SEP}{_KIND_FILE}{_SEP}{index}:$(base64 < {quoted} | tr -d "\\n")"; fi'
        )
    lines.append("true")
    return lines


def parse_read_files_output(output: str, paths: list[Path]) -> dict[Path, str | None]:
    """The contents `render_read_files_script` printed, `None` for a file it did not find."""
    contents: dict[Path, str | None] = {path: None for path in paths}
    for line in output.splitlines():
        if not line.startswith(f"{_MARK}{_SEP}{_KIND_FILE}{_SEP}"):
            continue
        index, _, encoded = line[len(f"{_MARK}{_SEP}{_KIND_FILE}{_SEP}") :].partition(":")
        if index.isdigit() and int(index) < len(paths):
            contents[paths[int(index)]] = base64.b64decode(encoded).decode("utf-8", errors="replace")
    return contents


def _observe(
    ref: JobRef,
    *,
    chain: list[str],
    submitted: list[str],
    after: str | None,
    answer: str | None,
    active: list[tuple[str, str]],
    files: dict[str, str],
    accounting: dict[str, tuple[str, int | None]],
    squeue_error: str | None,
    acct_error: str | None,
) -> ObservedStatus:
    # The chain records starts in order. An answer outside it is newer only if it followed the last
    # start. Otherwise a missing answer (or a manual start) has left the saved answers behind.
    job_ids = list(dict.fromkeys(chain))
    if submitted and submitted[-1] not in job_ids:
        if not chain or after == chain[-1]:
            job_ids.append(submitted[-1])
        else:
            job_ids.insert(0, submitted[-1])
    recorded = ref.job.job_id
    if recorded and recorded.isdigit() and recorded not in job_ids:
        # A resubmit can reach the manifest without reaching the answers. Use its predecessor, since
        # Slurm ids wrap. Conversely a lost reply can leave the manifest at an earlier submission.
        previous = ref.job.resubmitted_after
        newer = not job_ids or (job_ids[-1] in previous and recorded not in submitted)
        if job_ids and not submitted and not previous:
            # Runs predating both saved answers and predecessor ids have only the original numeric ordering.
            newer = int(recorded) > int(job_ids[-1])
        if newer:
            job_ids.append(recorded)
        else:
            job_ids.insert(0, recorded)
    job_ids.extend(job_id for job_id, _ in active if job_id not in job_ids)
    common = {"job_ids": job_ids, "files": files}
    # With an unknown state too: an id that only the saved answers have is shown nowhere else.
    newest = job_ids[-1] if job_ids else None

    running = [job_id for job_id, state in active if state not in _PENDING_STATES]
    if running or active:
        job_id = max(running or [job_id for job_id, _ in active], key=int)
        state = JobState.RUNNING if running else JobState.QUEUED
        native = next(native for found, native in active if found == job_id)
        return ObservedStatus(state=state, detail=native, job_id=job_id, **common)

    if squeue_error:
        # A failed queue query cannot show that no newer job is active, so an old completion proves nothing.
        return ObservedStatus(state=JobState.UNKNOWN, detail=f"squeue failed: {squeue_error}", job_id=newest, **common)

    # Nothing of this run is queued or running, so its newest job says how it ended; an older job's outcome
    # is never borrowed, because accounting can lag behind the newest one.
    for job_id in job_ids[-1:]:
        if job_id in accounting:
            native, exit_status = accounting[job_id]
            state = state_from_sacct(native)
            reason = f"The Slurm job ended as {native}." if state is JobState.FAILED else None
            return ObservedStatus(
                state=state, detail=native, exit_code=exit_status, reason=reason, job_id=job_id, **common
            )

    if acct_error:
        return ObservedStatus(state=JobState.UNKNOWN, detail=f"sacct failed: {acct_error}", job_id=newest, **common)
    said = None
    # A job with an id was queued after whatever the record says went wrong, so the old error does not describe it.
    if ref.job.job_id is None and ref.job.error and not job_ids:
        if not is_sbatch_unanswered(ref.job.error):
            return ObservedStatus(state=JobState.FAILED, detail=ref.job.error, **common)
        said = ref.job.error
    elif answer and not job_ids:
        # No job of this directory has an id, and the submitter never read why.
        output, _, status = answer.rpartition(":")
        if is_sbatch_refusal(status, output):
            return ObservedStatus(state=JobState.FAILED, detail=output.strip(), **common)
        said = output.strip() or f"exit status {status} and no output"
    if said:
        return ObservedStatus(
            state=JobState.UNKNOWN, detail=f"sbatch did not say whether it queued the job: {said}", **common
        )
    return ObservedStatus(state=JobState.UNKNOWN, detail="Slurm has no record of this job", job_id=newest, **common)


def state_from_sacct(native: str) -> JobState:
    """Slurm's own state name as a `JobState`; a name this does not know is `UNKNOWN`."""
    name = native.split()[0].rstrip("+") if native.strip() else ""
    if name == "COMPLETED":
        return JobState.SUCCEEDED
    if name.startswith("CANCELLED"):
        return JobState.CANCELLED
    if name in _PENDING_STATES:
        return JobState.QUEUED
    if name in _ACTIVE_STATES:
        return JobState.RUNNING
    if name in _FAILED_STATES:
        return JobState.FAILED
    return JobState.UNKNOWN


def _exit_status(text: str) -> int | None:
    """The exit code of sacct's `code:signal` pair."""
    match = re.match(r"\s*(\d+):\d+\s*$", text)
    return int(match.group(1)) if match else None
