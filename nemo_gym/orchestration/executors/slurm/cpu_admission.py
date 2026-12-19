# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render a CPU-only predecessor of an automatic GPU continuation."""

import base64
import shlex
from pathlib import Path

from nemo_gym.orchestration.api import CpuAdmissionConfig


def cpu_admission_prologue(config: CpuAdmissionConfig, *, account: str, job_dir: Path, command: str) -> str:
    """Shell helpers for an explicitly configured CPU admission job; no cluster defaults are inferred."""

    # Quote each complete directive value independently; never inherit the GPU job's node pools or reservation.
    def value(text: str) -> str:
        if any(c in text for c in "\r\n\0"):
            raise ValueError("CPU admission directives cannot contain newlines or NUL")
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'

    directives = {
        "job-name": "gym-" + job_dir.name + "-admission",
        "account": config.account or account,
        "partition": config.partition,
        "qos": config.qos,
        "time": config.walltime,
        "chdir": str(job_dir),
        "nodes": "1",
        "ntasks": "1",
        "cpus-per-task": str(config.cpus),
        "mem": config.memory,
        "gres": "none",
        "output": "logs/admission-%j.out",
        "error": "logs/admission-%j.err",
    }
    if config.constraint:
        directives["constraint"] = config.constraint
    script = "#!/bin/bash\n" + "\n".join(f"#SBATCH --{k}={value(v)}" for k, v in directives.items())
    script += "\nset -euo pipefail\n_prev_slurm_job_id=${1:?missing predecessor}\n"
    script += """case "$_prev_slurm_job_id" in ''|*[!0-9]*) exit 1;; esac
# A cancelled parent, lost GPU submission or concurrent operator recovery does not justify a heavy read.
[[ ! -e .gym_resubmit.lock ]]
[[ "$(tail -n 1 .gym_job_chain)" == "$_prev_slurm_job_id" ]]
_next=$(cat ".gym_followup_queued.$_prev_slurm_job_id")
[[ "$_next" =~ ^[0-9]+$ ]]
_state=$(sacct -X -P -n -j "$_prev_slurm_job_id" --format=State)
case "$_state" in FAILED|TIMEOUT|PREEMPTED|NODE_FAIL|BOOT_FAIL) ;; *) exit 1;; esac
"""
    script += command + "\n"
    encoded = base64.b64encode(script.encode()).decode()
    return f"""
# CPU admission is outside the GPU allocation chain: it does not debit/reset rollout or infrastructure retries.
_gym_cpu_admission_file="$OUTPUT_DIR/.gym_admission_queued.$SLURM_JOB_ID"
_gym_followup_dependency="afterok:CPU_ADMISSION_UNKNOWN"
if [[ -e "$_gym_cpu_admission_file" ]]; then
    _gym_cpu_admission_id=$(cat "$_gym_cpu_admission_file")
    [[ "$_gym_cpu_admission_id" =~ ^[0-9]+$ ]] || _gym_stop_accounting_unknown "CPU admission identity is unknown."
    _gym_followup_dependency="afterok:$_gym_cpu_admission_id"
fi
# Cross-allocation submissions must not forward the submitting allocation's task/GPU overrides.
_gym_admission_sbatch() (
    for _name in ${{!SLURM_@}} ${{!SBATCH_@}} ${{!SRUN_@}}; do
        case "$_name" in SLURM_CONF|SLURM_CONF_SERVER) ;; *) unset "$_name" ;; esac
    done
    unset TMPDIR
    sbatch "$@"
)
_gym_submit_followup() {{
    local _cpu_output _cpu_id _script="$OUTPUT_DIR/.gym_admission.$SLURM_JOB_ID.sh"
    if [[ -e "$_gym_cpu_admission_file" ]]; then
        echo "CPU admission is already claimed; reconcile its job before submitting another continuation."
        return 1
    fi
    (umask 077; printf %s {shlex.quote(encoded)} | base64 --decode > "$_script") || return 1
    if ! _cpu_output=$(_gym_admission_sbatch --dependency=afternotok:$SLURM_JOB_ID --kill-on-invalid-dep=yes "$_script" "$SLURM_JOB_ID" 2>&1); then
        printf '%s\\n' "$_cpu_output"; return 1
    fi
    _cpu_id="${{_cpu_output##* }}"
    [[ "$_cpu_id" =~ ^[0-9]+$ ]] || {{ printf '%s\\n' "$_cpu_output"; return 1; }}
    echo "$_cpu_id" > "$_gym_cpu_admission_file" || return 1
    _gym_admission_sbatch --dependency=afterok:$_cpu_id --kill-on-invalid-dep=yes "$_this_script" "$SLURM_JOB_ID"
}}
_gym_sentinel_dependency() {{
    local _cpu_id
    _cpu_id=$(cat "$_gym_cpu_admission_file") || return 1
    [[ "$_cpu_id" =~ ^[0-9]+$ ]] || return 1
    printf 'afterok:%s,afterany:%s' "$_cpu_id" "$1"
}}
"""
