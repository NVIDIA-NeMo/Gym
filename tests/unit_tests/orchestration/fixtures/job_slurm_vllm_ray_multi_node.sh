#!/bin/bash
#SBATCH --job-name=gym-gpqa
#SBATCH --account=myaccount
#SBATCH --time=01:00:00
#SBATCH --chdir=/jobs/gpqa
#SBATCH --partition=batch
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8

# Plan (node indexes of the allocation):
#   pool compute: nodes 0-1
#   vllm_model: nodes 0-1  gpus all  ports port=8000 data_parallel_rpc_port=13345
#   driver: nodes 0
#   otel_collector: nodes 0

# --- Auto-resume chain ---
OUTPUT_DIR="$PWD"
_this_script="$OUTPUT_DIR/job.sh"
_prev_slurm_job_id="${1:-}"
_walltime_file="$OUTPUT_DIR/.gym_accumulated_walltime"
_retry_file="$OUTPUT_DIR/.gym_infra_retries"
_incomplete_file="$OUTPUT_DIR/.gym_chain_incomplete"

# The chain only stops here after a job that did not finish the run: a finished run's job COMPLETEs,
# and its follow-up never starts. So the stop exits non-zero, and sacct does not read the run as done.
_gym_stop_incomplete() {
    if ! grep -q '^GYM_ACCOUNTING_UNKNOWN:' "$_incomplete_file" 2>/dev/null; then
        echo "$1" > "$_incomplete_file"
    fi
    echo "$1"
    # The run's standing in one line: how many rollouts have no final result, from the Store's coverage report
    # (its ``open`` count), so the stop never reads as a finished run.
    local _open _expected _report="$OUTPUT_DIR/artifacts/rollouts_coverage.json"
    _open=$(_gym_report_value open "$_report")
    _expected=$(_gym_report_value expected "$_report")
    if [[ "$_open" =~ ^[0-9]+$ && "$_expected" =~ ^[0-9]+$ ]]; then
        echo "Run incomplete: $_open of $_expected rollouts open (no final result); see $_report."
    else
        echo "Run incomplete: the open rollout count is unknown (no readable coverage report at $_report)."
    fi
    _gym_record_own_allocation
    exit 1
}

# The marker keeps the reason alone (readers match it); the log line also names the operator's next step.
_gym_stop_accounting_unknown() {
    echo "GYM_ACCOUNTING_UNKNOWN: $1" > "$_incomplete_file"
    _gym_stop_incomplete "$1 Reconcile the queue and the job chain, then continue with gym eval resubmit --recover --max-walltime HH:MM:SS --walltime-reason TEXT, adding --extend-retries N when the retries are spent."
}

# A run that is complete and exported needs no further segment, whatever the scheduler says about the last one: a
# segment can finish its last rollout and its export seconds before its walltime and still end TIMEOUT.
_gym_artifacts="$OUTPUT_DIR/artifacts"
# A top-level scalar of a Store report: atomic_write_json writes two-space indented JSON, so a nested key never matches.
_gym_report_value() {
    grep -m 1 '^  "'"$1"'": ' "$2" 2>/dev/null | cut -d: -f2- | tr -d ' ,"'
}
# Collection's coverage report says complete only when every rollout of the inventory has a saved result or a settled
# final zero. The Store writes it from the rows it has already appended, removes it when a run starts fresh and rewrites
# it whenever it opens, so it must name this run (the manifest's run_id) and its inventory (one line per rollout).
_gym_run_complete() {
    local _report="$_gym_artifacts/rollouts_coverage.json" _expected _inventory _run
    [[ "$(_gym_report_value complete "$_report")" == true ]] || return 1
    _expected=$(_gym_report_value expected "$_report")
    [[ "$_expected" =~ ^[0-9]{1,15}$ ]] || return 1
    _inventory=$(wc -l < "$_gym_artifacts/rollouts_materialized_inputs.jsonl" 2>/dev/null) || return 1
    [[ "$_inventory" =~ ^[0-9]{1,15}$ ]] && (( 10#$_expected == 10#$_inventory )) || return 1
    _run=$(_gym_report_value run_id "$_report")
    [[ "$_run" =~ ^[0-9a-f]{32}$ && "$_run" == "$(_gym_report_value run_id "$_gym_artifacts/rollouts_manifest.json")" ]] || return 1
    _gym_complete_rollouts=$((10#$_expected))
}
# The saved config asks for an MLflow export unless it sets mlflow_tracking_required to false or leaves one of the three
# MLflow names an exporter needs unset. An unreadable config, or an interpolated value, still asks for one.
_gym_export_required() {
    local _config="$_gym_artifacts/rollouts_resolved_config.yaml" _key _value
    [[ -r "$_config" ]] || return 0
    if grep -qxE 'mlflow_tracking_required:[[:space:]]*false' "$_config" 2>/dev/null; then
        _gym_export_note="it exports nothing by design (mlflow_tracking_required is false)"
        return 1
    fi
    for _key in mlflow_tracking_uri mlflow_experiment_name mlflow_run_name; do
        _value=$(grep -m 1 "^$_key:" "$_config" 2>/dev/null)
        _value=${_value#*:}
        _value=${_value//[[:space:]]/}
        case "$_value" in
            ''|null|'~'|"''"|'""')
                _gym_export_note="it configures no MLflow export ($_key is unset)"
                return 1 ;;
        esac
    done
    return 0
}
# The export receipt is current only when every file it binds still has the digest it records.
_gym_receipt_current() {
    local _receipt _pair _re _have
    _receipt=$(cat "$_gym_artifacts/rollouts_mlflow_export_done" 2>/dev/null) || return 1
    for _pair in rollouts_jsonl_fpath:rollouts.jsonl resolved_config_yaml_fpath:rollouts_resolved_config.yaml aggregate_metrics_json_fpath:rollouts_aggregate_metrics.json failures_jsonl_fpath:rollouts_failures.jsonl materialized_inputs_jsonl_fpath:rollouts_materialized_inputs.jsonl; do
        _re='"'"${_pair%%:*}"'":"([0-9a-f]{64})"'
        [[ "$_receipt" =~ $_re ]] || return 1
        _have=$(sha256sum < "$_gym_artifacts/${_pair#*:}" 2>/dev/null) || return 1
        [[ "${_have%% *}" == "${BASH_REMATCH[1]}" ]] || return 1
    done
    _gym_export_note="its MLflow export receipt is current"
}
# Ends the chain of a complete run before any retry or budget decision. A deliberate stop already in the marker says
# why the chain ended and stays; only a missing marker or a provisional line gives way to the run's completion.
_gym_end_if_complete() {
    [[ ! -s "$_incomplete_file" ]] || grep -q '^Continuation ' "$_incomplete_file" 2>/dev/null || return 0
    _gym_run_complete || return 0
    if _gym_export_required && ! _gym_receipt_current; then
        _gym_stop_incomplete "run_complete_export_receipt_missing: the run is complete, but its MLflow export receipt (artifacts/rollouts_mlflow_export_done) for the saved artifacts is missing; the chain does not export the run; continue with gym eval resubmit --recover"
    fi
    rm -f "$_incomplete_file"
    echo "Run complete: the Store covers all $_gym_complete_rollouts expected rollouts and $_gym_export_note; job ${SLURM_JOB_ID:-} ends the chain with nothing to recover."
    _gym_record_own_allocation
    exit 0
}

# A Slurm requeue stops the requeued allocation and then its follow-up on the requeue marker: inside the job, the
# elapsed time of the earlier incarnation is unknown. The follow-up's sentinel starts after both have ended. Once every
# incarnation of the chain has a terminal record, it reconciles the chain's walltime from them through the installed
# continuation reader, as gym eval resubmit --recover does, and when the budget allows it queues the recovery the same
# way: under the resubmit lock, with the reconciled note written over the marker before sbatch, so no later sentinel
# or operator queues it again. Otherwise the chain stays stopped on the marker, exactly as before. The sentinel runs no
# work, so it stays out of the chain.
_gym_chain_settled() {
    awk -F'|' -v chain="$1" '
        BEGIN { n = split(chain, ids, ","); for (i = 1; i <= n; i++) want[ids[i]] = 1 }
        NF != 4 || !($1 in want) || $3 !~ /^[0-9]+$/ || $4 !~ /^[0-9]+$/ { bad = 1; next }
        {
            split($2, words, " "); state = words[1]; sub(/[+]$/, "", state)
            # REQUEUED is what sacct keeps for an incarnation that a later one followed: it has ended. It is terminal
            # only then (checked below); the last incarnation still REQUEUED waits to run again.
            if (state == "REQUEUED") requeued_at[$1, $4 + 0] = 1
            else if (state !~ /^(COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|BOOT_FAIL|DEADLINE|PREEMPTED)$/) bad = 1
            rows[$1]++; seen[$1, $4 + 0]++
            if (($4 + 0) > last[$1]) last[$1] = $4 + 0
        }
        END {
            if (bad) exit 1
            for (key in requeued_at) {
                split(key, part, SUBSEP)
                if (part[2] + 0 >= last[part[1]]) exit 1
            }
            for (id in want) {
                if (!(id in rows)) exit 1
                for (r = 0; r < rows[id]; r++) if (seen[id, r] != 1) exit 1
                if (rows[id] > 1) requeued = 1
            }
            exit requeued ? 0 : 1
        }' <<< "$2"
}
_gym_requeue_stop() {
    echo "Requeued chain: $1; sentinel ${SLURM_JOB_ID:-} leaves the chain stopped. Continue with gym eval resubmit --recover."
    _gym_record_own_allocation
    exit 0
}
_gym_requeue_unlock() {
    rm -f "$OUTPUT_DIR/.gym_resubmit.lock"
    _gym_requeue_stop "$1"
}
_gym_reconcile_requeue() {
    local _ids _waited=0 _output _total _reason _old _pending _id _deps _cwd _claim _claimed _out _queued
    _ids=$(paste -sd, "$OUTPUT_DIR/.gym_job_chain" 2>/dev/null) || _ids=""
    [[ "$_ids" =~ ^[0-9]+(,[0-9]+)*$ ]] || _gym_requeue_stop "the recorded chain is unreadable"
    _gym_requeue_poll() {
        _gym_requeue_rows=$(sacct -D -n -P -X -j "$_ids" --format=JobIDRaw,State,ElapsedRaw,Restarts 2>/dev/null) || _gym_requeue_rows=""
    }
    _gym_requeue_poll
    until _gym_chain_settled "$_ids" "$_gym_requeue_rows"; do
        (( _waited < 300 )) ||             _gym_requeue_stop "its terminal scheduler records did not settle within 300s"
        sleep 30
        _waited=$((_waited + 30))
        _gym_requeue_poll
    done
    # The installed reader decides as a recovery would, on the saved rows and the reconciled budget.
    _prev_state=REQUEUED
    _gym_exit_code=""
    export GYM_CHAIN_ACCOUNTING="$_gym_requeue_rows"
    _output=$(env NEMO_GYM_OTEL_ENABLED=1 NEMO_GYM_OTEL_RUN_ID=jobs NEMO_GYM_OTEL_SPAN_GROUPS=default,verify NEMO_GYM_OTEL_LOGS_ENABLED=1 OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf NEMO_GYM_BENCH_DIR=/jobs/gpqa GYM_PREVIOUS_STATE="$_prev_state" GYM_PREVIOUS_JOB_ID="$_prev_slurm_job_id" GYM_PREVIOUS_EXIT_CODE="$_gym_exit_code" srun --overlap --nodes=1 --ntasks=1 --no-container-mount-home --container-mounts=/jobs/gpqa:/jobs/gpqa --account=myaccount --container-image=python:3.13 bash -c '
    set -euo pipefail
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    GYM_SRC="$(mktemp -d /tmp/gym-install-XXXXXX)"
    (command -v git >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq git))
git clone --filter=blob:none --no-checkout https://github.com/NVIDIA-NeMo/gym "$GYM_SRC/gym"
cd "$GYM_SRC/gym"
git checkout main
    uv venv --seed .venv
    source .venv/bin/activate
    _gym_declared_extras() { python -c '"'"'import sys, tomllib
declared = set(tomllib.load(open("pyproject.toml", "rb")).get("project", {}).get("optional-dependencies", {}))
requested = sys.argv[2::2]
print(*(f"--extra {name}" for name in requested if name in declared))
for name in requested:
    if name not in declared:
        print(f"gym: the checkout defines no {name!r} extra, installing without it", file=sys.stderr)
'"'"' "$@"; }
    _gym_sync_extras="$(_gym_declared_extras --extra ray)"
    UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV" uv sync --locked $_gym_sync_extras
    python -c '"'"'import importlib, importlib.util, sys; admission = ('"'"'"'"'"'"'"'"'nemo_gym.eval.recovery.continuation'"'"'"'"'"'"'"'"' if importlib.util.find_spec('"'"'"'"'"'"'"'"'nemo_gym.eval'"'"'"'"'"'"'"'"') and importlib.util.find_spec('"'"'"'"'"'"'"'"'nemo_gym.eval.recovery'"'"'"'"'"'"'"'"') else '"'"'"'"'"'"'"'"'nemo_gym.orchestration.recovery'"'"'"'"'"'"'"'"'); continuation_admission = importlib.import_module(admission).continuation_admission; print('"'"'"'"'"'"'"'"'__GYM_CONTINUATION:'"'"'"'"'"'"'"'"' + continuation_admission(sys.argv[1], int(sys.argv[2]), None if sys.argv[3] == '"'"'"'"'"'"'"'"'None'"'"'"'"'"'"'"'"' else float(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]))'"'"' /jobs/gpqa 3 None "$GYM_PREVIOUS_EXIT_CODE" "$GYM_PREVIOUS_JOB_ID" "$GYM_PREVIOUS_STATE"
') || _output=""
    unset GYM_CHAIN_ACCOUNTING
    _reason=$(printf '%s
' "$_output" | grep -m 1 '^__GYM_CONTINUATION_REASON:' || true)
    _reason=${_reason#__GYM_CONTINUATION_REASON:}
    _total=$(printf '%s
' "$_output" | grep -m 1 '^__GYM_ACCOUNTED_WALLTIME:' || true)
    _total=${_total#__GYM_ACCOUNTED_WALLTIME:}
    if ! printf '%s
' "$_output" | grep -qx '__GYM_CONTINUATION:retry' || [[ ! "$_total" =~ ^[0-9]{1,15}$ ]]; then
        _gym_requeue_stop "${_reason:-the installed reader did not reconcile it}"
    fi
    echo "Requeued chain reconciled: $_reason"
    # The resubmit lock, as gym eval resubmit takes it; one that is held belongs to someone else and stays.
    (set -C; : > "$OUTPUT_DIR/.gym_resubmit.lock") 2>/dev/null || _gym_requeue_stop "another resubmit holds the lock"
    grep -qxF -- "GYM_ACCOUNTING_UNKNOWN: Requeued allocation elapsed time is unknown; recover only after complete terminal accounting." "$_incomplete_file" 2>/dev/null ||         _gym_requeue_unlock "the requeue marker changed: another recovery already handled it"
    _pending=$(squeue --me --all --noheader --format='%i|%E|%Z' 2>/dev/null) || _gym_requeue_unlock "squeue failed"
    while IFS='|' read -r _id _deps _cwd; do
        [[ -n "$_cwd" && "$_cwd" -ef "$OUTPUT_DIR" && "$_id" != "${SLURM_JOB_ID:-}" ]] || continue
        _gym_requeue_unlock "job $_id of this run is still pending or running"
    done <<< "$_pending"
    for _claim in "$OUTPUT_DIR"/.gym_followup_queued.*; do
        [[ -e "$_claim" ]] || continue
        _claimed=$(cat "$_claim" 2>/dev/null) || _claimed=""
        [[ "$_claimed" =~ ^[0-9]+$ ]] || _gym_requeue_unlock "a follow-up submission identity is unknown"
    done
    # Terminal accounting of the complete recorded chain, never less than what is stored.
    _old=0
    if [[ -e "$_walltime_file" ]]; then _old=$(cat "$_walltime_file") || _gym_requeue_unlock "the stored walltime is unreadable"; fi
    [[ "$_old" =~ ^[0-9]{1,15}$ ]] || _gym_requeue_unlock "the stored walltime is malformed"
    (( 10#$_total >= 10#$_old )) || _total=$((10#$_old))
    { echo "$((10#$_total))" > "$_walltime_file.tmp" && mv -f "$_walltime_file.tmp" "$_walltime_file"; } ||         _gym_requeue_unlock "cannot preserve the accounted walltime"
    echo "Requeued allocation accounting was reconciled from terminal scheduler records; recovery resubmitted." > "$_incomplete_file" || _gym_requeue_unlock "cannot record the reconciled accounting"
    _queued=""
    if _out=$(GYM_RESUBMIT=1 GYM_RESUBMIT_KEEP_BUDGET=1 sbatch "$_this_script" 2>&1); then
        _queued="${_out##* }"
    fi
    if [[ "$_queued" =~ ^[0-9]+$ ]]; then
        echo "Requeued chain: sentinel ${SLURM_JOB_ID:-} queued recovery $_queued; the walltime spent is ${_total}s."
    else
        echo "GYM_ACCOUNTING_UNKNOWN: Resubmit acknowledgement was not confirmed." > "$_incomplete_file"
        echo "WARNING: the recovery submission may have succeeded without an observed reply: $_out"
    fi
    rm -f "$OUTPUT_DIR/.gym_resubmit.lock"
    _gym_record_own_allocation
    exit 0
}

# Every job of the run the job dir names (the chain, each claimed follow-up and each queued sentinel), and $1.
_gym_run_job_ids() {
    { cat "$OUTPUT_DIR/.gym_job_chain" "$OUTPUT_DIR"/.gym_followup_queued.* "$OUTPUT_DIR"/.gym_followup_sentinel.* 2>/dev/null
       echo "${1:-}"; } | grep -xE '[0-9]{1,15}' | sort -u | paste -sd, -
}
# A command cut off after $1 seconds, where coreutils timeout exists.
_gym_bounded() {
    if command -v timeout >/dev/null 2>&1; then timeout "$@"; else shift; "$@"; fi
}
# Appends to job-allocations.jsonl one row per allocation incarnation (job id, restarts) of those jobs that has ended
# and has no row yet; with $1, also the running incarnation of that job, once (ended false). Best-effort: the queries
# end within the budget, and accounting that does not answer records nothing (a later job records what is missing).
# The read, deduplication and append hold a lock, so jobs that run at once never write the same row twice.
_gym_record_allocations() {
    local _ids _rows="" _new _left _sacct_try _try _deadline=$((SECONDS + 30))
    local _file="$OUTPUT_DIR/job-allocations.jsonl" _lock="$OUTPUT_DIR/.gym_job_allocations.lock"
    _ids=$(_gym_run_job_ids "${1:-}")
    [[ -n "$_ids" ]] || return 0
    for _sacct_try in 1 2 3 4 5 6; do
        _left=$((_deadline - SECONDS))
        (( _left > 0 )) || break
        _rows=$(SLURM_TIME_FORMAT=%s _gym_bounded "$_left" sacct -D -X -P -n -j "$_ids" --format=JobIDRaw,State,Start,End,ElapsedRaw,NNodes,NodeList,AllocTRES,Restarts 2>/dev/null) &&             [[ -n "$_rows" ]] && break
        _rows=""
        (( _deadline - SECONDS > 5 )) || break
        sleep 5
    done
    if [[ -z "$_rows" ]]; then
        echo "WARNING: scheduler accounting of jobs $_ids is unavailable; job-allocations.jsonl records none of them now."
        return 0
    fi
    # Up to about 15 s; the jitter keeps writers that wait together from waking together.
    for _try in {1..50}; do
        find "$_lock" -mmin +1 -exec rm -f {} + 2>/dev/null
        (set -C; : > "$_lock") 2>/dev/null && break
        _try=""
        sleep "0.$((RANDOM % 5 + 1))"
    done
    if [[ -z "$_try" ]]; then
        echo "WARNING: .gym_job_allocations.lock stayed held; job-allocations.jsonl records none of jobs $_ids now."
        return 0
    fi
    _new=$(awk -F'|' -v want="$_ids" -v self="${1:-}" -v file="$_file" -v q='"'         -v at="$(date -u +%Y-%m-%dT%H:%M:%SZ)" '
        function text(s) { gsub("[^][A-Za-z0-9_.,=:/+()* -]", "", s); return q s q }
        function number(s) { return s ~ /^[0-9]+$/ ? s + 0 : "null" }
        BEGIN {
            n = split(want, ids, ","); for (i = 1; i <= n; i++) wanted[ids[i]] = 1
            while ((getline line < file) > 0) {
                if (!match(line, q "job_id" q ":" q "[0-9]+" q)) continue
                id = substr(line, RSTART + 10, RLENGTH - 11)
                if (!match(line, q "restarts" q ":[0-9]+")) continue
                seen[id, substr(line, RSTART + 11) + 0, index(line, q "ended" q ":true") > 0] = 1
            }
        }
        NF != 9 || !($1 in wanted) || $5 !~ /^[0-9]+$/ || $6 !~ /^[0-9]+$/ || $9 !~ /^[0-9]+$/ { next }
        {
            ended = $4 ~ /^[0-9]+$/
            if ((!ended && $1 != self) || seen[$1, $9 + 0, ended]) next
            seen[$1, $9 + 0, ended] = 1
            split($2, words, " "); state = words[1]; sub(/[+]$/, "", state)
            gpus = "null"; k = split($8, tres, ",")
            for (i = 1; i <= k; i++) if (tres[i] ~ "^gres/gpu=[0-9]+$") gpus = substr(tres[i], 10) + 0
            print "{" q "alloc_tres" q ":" text($8) "," q "elapsed_s" q ":" ($5 + 0) "," q "end_epoch_s" q ":" number($4)                 "," q "ended" q ":" (ended ? "true" : "false") "," q "gpus" q ":" gpus "," q "job_id" q ":" q $1 q                 "," q "node_list" q ":" text($7) "," q "nodes" q ":" ($6 + 0) "," q "recorded_at" q ":" q at q                 "," q "restarts" q ":" ($9 + 0) "," q "source" q ":" q "sacct" q "," q "start_epoch_s" q ":" number($3)                 "," q "state" q ":" text(state) "}"
        }' <<< "$_rows")
    [[ -z "$_new" ]] || printf '%s\n' "$_new" >> "$_file" || echo "WARNING: cannot append to job-allocations.jsonl."
    rm -f "$_lock"
    return 0
}
# Before a job ends with nothing after it to record it: its own allocation as of now, once.
_gym_record_own_allocation() {
    [[ -z "${_gym_own_allocation_recorded:-}" && "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]] || return 0
    _gym_own_allocation_recorded=1
    _gym_record_allocations "$SLURM_JOB_ID"
}

# The previous job queues a sentinel next to its follow-up F (afterany:F). F records itself in the chain before
# anything else, so a sentinel only acts when F started and ended unrecorded: F died before its prologue ran.
# The variable is read once and unset, so the follow-up and sentinel queued below are ordinary hops.
_gym_sentinel_for="${GYM_FOLLOWUP_SENTINEL:-}"
unset GYM_FOLLOWUP_SENTINEL
_gym_sentinel_takeover=""
_gym_sentinel_debit=0
_gym_sentinel_recorded=""
if [[ -n "$_gym_sentinel_for" ]]; then
    if grep -qxF -- "$_gym_sentinel_for" "$OUTPUT_DIR/.gym_job_chain" 2>/dev/null; then
        # The follow-up recorded itself and stopped on a requeue marker: reconcile the requeued chain (see above).
        if grep -qxF -- "GYM_ACCOUNTING_UNKNOWN: Requeued allocation elapsed time is unknown; recover only after complete terminal accounting." "$_incomplete_file" 2>/dev/null; then
            _gym_reconcile_requeue
        fi
        # A follow-up that recorded itself died before its guard only when it made no follow-up claim and its own
        # provisional line is still the marker: a deliberate stop replaced that line with its reason.
        if [[ -e "$OUTPUT_DIR/.gym_followup_queued.$_gym_sentinel_for" ]] ||             ! grep -qF -- "Continuation $_gym_sentinel_for started" "$_incomplete_file" 2>/dev/null; then
            echo "Follow-up $_gym_sentinel_for recorded itself in the chain; sentinel ${SLURM_JOB_ID:-} has nothing to do."
            _gym_record_own_allocation
            exit 0
        fi
        _gym_sentinel_recorded=1
    fi
    # The follow-up did not get to ask whether the run is complete: ask before taking its place.
    _gym_end_if_complete
    _gym_sentinel_elapsed=""
    for _sacct_try in 1 2 3 4 5 6; do
        _gym_sentinel_elapsed=$(sacct -X -P -n -j "$_gym_sentinel_for" --format=ElapsedRaw 2>/dev/null) || _gym_sentinel_elapsed=""
        [[ "$_gym_sentinel_elapsed" =~ ^[0-9]{1,15}$ ]] && break
        sleep 10
    done
    [[ "$_gym_sentinel_elapsed" =~ ^[0-9]{1,15}$ ]] ||         _gym_stop_accounting_unknown "Follow-up $_gym_sentinel_for accounting is unknown; its sentinel cannot tell whether it ran."
    if [[ -z "$_gym_sentinel_recorded" ]] && (( 10#$_gym_sentinel_elapsed == 0 )); then
        # Slurm cancels the afternotok follow-up of a segment that COMPLETED: the run finished, and nothing is recorded.
        _gym_parent_state=$(sacct -X -P -n -j "$_prev_slurm_job_id" --format=State 2>/dev/null | head -n 1)
        _gym_parent_state=${_gym_parent_state%% *}
        _gym_parent_state=${_gym_parent_state%+}
        if [[ "$_gym_parent_state" == COMPLETED ]]; then
            echo "Follow-up $_gym_sentinel_for never started: job $_prev_slurm_job_id completed, so Slurm cancelled it; sentinel ${SLURM_JOB_ID:-} leaves the chain as it is."
            _gym_record_own_allocation
            exit 0
        fi
        _gym_cancel_note="Follow-up $_gym_sentinel_for was cancelled before it started (job $_prev_slurm_job_id ended ${_gym_parent_state:-in an unknown state}); the chain stopped. Continue with gym eval resubmit --recover."
        # A deliberate stop already says why the chain ended: only a missing marker or a provisional line is replaced.
        if [[ ! -s "$_incomplete_file" ]] || grep -q '^Continuation ' "$_incomplete_file" 2>/dev/null; then
            echo "$_gym_cancel_note" > "$_incomplete_file"
        fi
        echo "Follow-up $_gym_sentinel_for never started (it was cancelled); sentinel ${SLURM_JOB_ID:-} leaves the chain as it is."
        echo "$_gym_cancel_note"
        _gym_record_own_allocation
        exit 0
    fi
    if [[ -n "$_gym_sentinel_recorded" ]]; then
        echo "Follow-up $_gym_sentinel_for ended after ${_gym_sentinel_elapsed}s, after it recorded itself and before it queued its follow-up; sentinel ${SLURM_JOB_ID:-} continues the chain in its place."
    else
        echo "Follow-up $_gym_sentinel_for ended after ${_gym_sentinel_elapsed}s before it recorded itself; sentinel ${SLURM_JOB_ID:-} continues the chain in its place."
    fi
    _gym_sentinel_takeover=1
    # The dead follow-up is spent history: record it before this allocation (unless it recorded itself), so a reader
    # rebuilds the chain from disk, and debit its elapsed time once, with the parent's below. Nothing else names it as
    # a predecessor.
    [[ -n "$_gym_sentinel_recorded" ]] || echo "$_gym_sentinel_for" >> "$OUTPUT_DIR/.gym_job_chain" ||         _gym_stop_accounting_unknown "Cannot record the dead follow-up."
    _gym_sentinel_debit=$((10#$_gym_sentinel_elapsed))
fi

# --- Durable allocation accounting v1 ---
# Every started allocation is spent history, including one that stops in a guard below.
# Keep it before any reset or accounting query; a later reader must account for this allocation too.
_gym_existing_chain=""
if [[ -e "$OUTPUT_DIR/.gym_job_chain" ]]; then
    _gym_existing_chain=$(cat "$OUTPUT_DIR/.gym_job_chain") || _gym_stop_accounting_unknown "Recorded allocation history is unreadable."
fi
[[ "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]] || _gym_stop_accounting_unknown "Current allocation identity is unknown."
if ! grep -qxF "$SLURM_JOB_ID" "$OUTPUT_DIR/.gym_job_chain" 2>/dev/null; then
    echo "$SLURM_JOB_ID" >> "$OUTPUT_DIR/.gym_job_chain" || _gym_stop_accounting_unknown "Cannot record the allocation."
fi
# Until this job has queued its follow-up, the marker says so. A stop below replaces the line with its reason; the
# line goes once the follow-up is claimed or the run turns out complete. If the job dies in between (a node failure
# seconds in), the line stays, so the job dir and recovery say what happened, and this job's sentinel takes over.
_gym_provisional="Continuation $SLURM_JOB_ID started and had not queued its follow-up; if this line remains, it ended before its guard and nothing continued the chain: continue with gym eval resubmit --recover."
if ! grep -q '^GYM_ACCOUNTING_UNKNOWN:' "$_incomplete_file" 2>/dev/null; then
    echo "$_gym_provisional" > "$_incomplete_file" || _gym_stop_accounting_unknown "Cannot record the continuation."
fi
_gym_clear_provisional() {
    if grep -qxF -- "$_gym_provisional" "$_incomplete_file" 2>/dev/null; then rm -f "$_incomplete_file"; fi
    return 0
}
# A manually submitted worker can start before sbatch returns to its caller. The existing submission
# lock keeps it from resetting counters until the caller has either confirmed the reply or recorded uncertainty.
for _gym_submit_wait in {1..30}; do
    [[ -e "$OUTPUT_DIR/.gym_resubmit.lock" ]] || break
    sleep 1
done
[[ ! -e "$OUTPUT_DIR/.gym_resubmit.lock" ]] ||     _gym_stop_accounting_unknown "Submission acknowledgement is still unresolved."
if grep -q '^GYM_ACCOUNTING_UNKNOWN:' "$_incomplete_file" 2>/dev/null; then
    _gym_stop_incomplete "Allocation accounting remains unknown; reconcile the complete queue and terminal chain, then continue with gym eval resubmit --recover --max-walltime HH:MM:SS --walltime-reason TEXT, adding --extend-retries N when the retries are spent."
fi
# An unresolved earlier claim can name a job whose sbatch reply was lost. Its absence from squeue
# does not prove that it never ran. The current allocation's own claim is checked below.
for _claim in "$OUTPUT_DIR"/.gym_followup_queued.*; do
    [[ -e "$_claim" ]] || continue
    [[ "$_claim" == "$OUTPUT_DIR/.gym_followup_queued.$SLURM_JOB_ID" ]] && continue
    _claimed_id=$(cat "$_claim" 2>/dev/null) || _gym_stop_accounting_unknown "A predecessor follow-up claim is unreadable."
    [[ "$_claimed_id" =~ ^[0-9]+$ ]] || _gym_stop_accounting_unknown "A predecessor follow-up submission is unobserved."
done
if [[ -n "$_gym_existing_chain" && -z "$_prev_slurm_job_id" && "${GYM_RESUBMIT:-}" != 1 ]]; then
    [[ "${_gym_existing_chain##*$'
'}" == "$SLURM_JOB_ID" ]] ||         _gym_stop_accounting_unknown "A manual follower has no predecessor accounting."
fi

# A Slurm requeue restarts the same job id and may restart its allocation clock. The persisted counters
# do not identify elapsed time of that prior incarnation. Stop before resets/accounting/work instead of
# charging the predecessor twice or granting an unaccounted allocation.
_gym_restart_count="${SLURM_RESTART_COUNT:-0}"
[[ "$_gym_restart_count" =~ ^[0-9]{1,15}$ ]] || _gym_stop_accounting_unknown "Slurm restart accounting is unknown."
if (( 10#$_gym_restart_count > 0 )); then
    _gym_stop_accounting_unknown "Requeued allocation elapsed time is unknown; recover only after complete terminal accounting."
fi
# A follow-up first asks whether the run is already complete, before the previous job's state decides anything.
[[ -z "$_prev_slurm_job_id" ]] || _gym_end_if_complete

# A job queued by `gym eval resubmit` starts a fresh retry count and a fresh walltime budget. One queued by
# `--recover` keeps both, so a stopped chain points to `--recover`, which carries the budgets over. The variables
# are read once and unset, so the follow-up queued below (which inherits this environment) is an ordinary hop.
_gym_resubmit="${GYM_RESUBMIT:-}"
_gym_keep_budget="${GYM_RESUBMIT_KEEP_BUDGET:-}"
unset GYM_RESUBMIT GYM_RESUBMIT_KEEP_BUDGET

# --- Bounded resume budgets v1 ---
# --- Scheduler-cause retry admission v1 ---
# Counters are data, never shell arithmetic expressions. An absent counter denotes a fresh chain.
_gym_accumulated=0
_retries=0
if [[ -e "$_walltime_file" ]]; then
    _gym_accumulated=$(cat "$_walltime_file") || _gym_stop_accounting_unknown "Cannot read stored walltime."
fi
if [[ -e "$_retry_file" ]]; then
    _retries=$(cat "$_retry_file") || _gym_stop_accounting_unknown "Cannot read stored retries."
fi
[[ "$_gym_accumulated" =~ ^[0-9]{1,15}$ ]] || _gym_stop_accounting_unknown "Stored walltime is unknown or malformed."
[[ "$_retries" =~ ^[0-9]{1,15}$ ]] || _gym_stop_accounting_unknown "Stored retries are unknown or malformed."
_gym_accumulated=$((10#$_gym_accumulated))
_retries=$((10#$_retries))
# --- Recorded retry extension v1 ---
# The configured cap plus any extension an explicit recovery recorded; never a reset of the spent count.
_gym_max_retries=3
if [[ -e "$OUTPUT_DIR/.gym_infra_retry_extension" ]]; then
    _gym_extension=$(cat "$OUTPUT_DIR/.gym_infra_retry_extension") || _gym_stop_accounting_unknown "Cannot read the recorded retry extension."
    [[ "$_gym_extension" =~ ^[0-9]{1,6}$ ]] || _gym_stop_accounting_unknown "The recorded retry extension is malformed."
    _gym_max_retries=$(( 3 + 10#$_gym_extension ))
fi
# An explicit reset is permitted only after the old counters are readable and known.
if [[ "$_gym_resubmit" == 1 && "$_gym_keep_budget" != 1 ]]; then
    rm -f "$_retry_file" "$_walltime_file"
    _gym_accumulated=0
    _retries=0
fi
_gym_needs_retry=0
_gym_stop_reason=""
_gym_fresh_restart=""

if [[ "$_prev_slurm_job_id" != "" ]]; then
    _accounting=""
    for _sacct_try in 1 2 3 4 5 6; do
        if _accounting=$(sacct -X -P -n -j "$_prev_slurm_job_id" --format=State,ElapsedRaw); then
            [[ -n "$_accounting" && "$_accounting" != "|"* ]] && break
        else
            _accounting=""
        fi
        sleep 10
    done
    [[ "$_accounting" != *$'
'* ]] || _gym_stop_accounting_unknown "Previous job accounting has multiple rows."
    IFS='|' read -r _prev_state _prev_elapsed _extra <<< "$_accounting"
    _prev_state=${_prev_state%% *}
    _prev_state=${_prev_state%+}
    case "$_prev_state" in
        COMPLETED)
            _gym_clear_provisional
            echo "Previous job $_prev_slurm_job_id completed successfully. Exiting."
            _gym_record_own_allocation
            exit 0 ;;
        CANCELLED)
            _gym_stop_incomplete "Previous job $_prev_slurm_job_id was cancelled. Chain stopped with rollouts missing; continue with gym eval resubmit --recover, which carries the retry and walltime budgets over." ;;
        TIMEOUT)
            # Scheduler allocation timeout continues the planned segments. This is not a model timeout.
            ;;
        PREEMPTED|NODE_FAIL|BOOT_FAIL)
            # The scheduler names the infrastructure cause: the node was taken, died, or never booted.
            _gym_needs_retry=1 ;;
        FAILED|OUT_OF_MEMORY|DEADLINE)
            # These states do not establish a retryable infrastructure cause. A FAILED exit code can come
            # from invalid configuration, an OOM may be workload-dependent, and a deadline has passed.
            # Stop after the elapsed time is counted below; a typed recovery goes through "gym eval resubmit --recover".
            _gym_stop_reason="Previous job $_prev_slurm_job_id ended $_prev_state without an infrastructure cause. Chain stopped with rollouts missing; it does not retry." ;;
        *)
            _gym_stop_accounting_unknown "Previous job state is unknown or nonterminal; refusing to resume." ;;
    esac
    [[ -z "$_extra" && "$_prev_elapsed" =~ ^[0-9]{1,15}$ ]] ||         _gym_stop_accounting_unknown "Previous job elapsed accounting is unknown or malformed."
    # The previous job is debited exactly once. Before the counter changes, the value it had before that debit is kept
    # beside it, named by the previous job. A follow-up can write the counter and then die; the sentinel that takes
    # its place has the same previous job, so it starts again from the kept value instead of debiting that job twice.
    _gym_before_debit="$OUTPUT_DIR/.gym_walltime_before.$_prev_slurm_job_id"
    if [[ -e "$_gym_before_debit" ]]; then
        _gym_accumulated=$(cat "$_gym_before_debit") || _gym_stop_accounting_unknown "Cannot read the walltime before the previous job's debit."
        [[ "$_gym_accumulated" =~ ^[0-9]{1,15}$ ]] || _gym_stop_accounting_unknown "The walltime before the previous job's debit is malformed."
        _gym_accumulated=$((10#$_gym_accumulated))
    else
        { echo "$_gym_accumulated" > "$_gym_before_debit.tmp" && mv -f "$_gym_before_debit.tmp" "$_gym_before_debit"; } ||             _gym_stop_incomplete "Cannot preserve elapsed walltime."
    fi
    _gym_accumulated=$((_gym_accumulated + 10#$_prev_elapsed + _gym_sentinel_debit))
    echo "$_gym_accumulated" > "$_walltime_file" || _gym_stop_incomplete "Cannot preserve elapsed walltime."
    # A driver that failed before collection ran anything left its kind; the next segment would fail the same way.
    _gym_failure_kind=""
    _gym_failure_file="$OUTPUT_DIR/.gym_driver_failure.$_prev_slurm_job_id"
    [[ ! -e "$_gym_failure_file" ]] || _gym_failure_kind=$(head -n 1 "$_gym_failure_file") || _gym_failure_kind=""
    case "$_gym_failure_kind" in
        server_spinup_timeout)
            _gym_stop_incomplete "Previous job $_prev_slurm_job_id ended $_prev_state: server_spinup_timeout: the Gym servers did not become ready within server_spinup_timeout_seconds; the chain does not retry it; raise the limit with gym eval resubmit --recover --server-spinup-timeout-seconds N --spinup-timeout-reason TEXT" ;;
        driver_install_failed)
            # The install ran before Gym, so its output is all the driver log holds.
            _gym_driver_log="$OUTPUT_DIR/logs/driver-$_prev_slurm_job_id.log"
            _gym_install_error=$(grep -m 1 -iE 'error|fatal' "$_gym_driver_log" 2>/dev/null || tail -n 1 "$_gym_driver_log" 2>/dev/null)
            _gym_install_error=$(printf '%s' "$_gym_install_error" | tr -d '\000-\037')
            [[ -n "$_gym_install_error" ]] || _gym_install_error="the install printed nothing"
            _gym_stop_incomplete "Previous job $_prev_slurm_job_id ended $_prev_state: driver_install_failed: ${_gym_install_error:0:200}; the chain does not retry it; see logs/driver-$_prev_slurm_job_id.log" ;;
        collection_resume_refused)
            _gym_stop_incomplete "Previous job $_prev_slurm_job_id ended $_prev_state: collection_resume_refused: the saved rollouts do not verify against this run's inputs and configuration; the chain does not retry it; start a fresh run or set allow_unsafe_resume=true" ;;
        provider_credentials_rejected)
            _gym_stop_incomplete "Previous job $_prev_slurm_job_id ended $_prev_state: provider_credentials_rejected: the provider refused the credentials; the chain does not retry it; fix the credentials, then continue with gym eval resubmit --recover" ;;
        environment_prepare_failed)
            _gym_stop_incomplete "Previous job $_prev_slurm_job_id ended $_prev_state: environment_prepare_failed: EVAL STOPPED: data preparation failed; the chain does not retry it; fix the benchmark's preparation, then continue with gym eval resubmit --recover" ;;
        provider_quota_exhausted)
            _gym_stop_incomplete "Previous job $_prev_slurm_job_id ended $_prev_state: provider_quota_exhausted: the grading provider's quota is exhausted; the chain does not retry it; after the reset continue with gym eval resubmit --recover (re-judges the saved answers, no model calls)" ;;
        environment_protocol_violation)
            _gym_stop_incomplete "Previous job $_prev_slurm_job_id ended $_prev_state: environment_protocol_violation: an environment server answered with a reply the collector cannot use; the chain does not retry it; fix the server or the benchmark pairing, then gym eval submit again" ;;
        server_start_failed)
            # A server that did not start (its port taken, for instance) before the run saved anything: there is
            # nothing to resume, and the failure is the infrastructure's, so the segment starts the run again fresh,
            # once, as an infra retry. A run with saved rollouts keeps the saved-evidence path below.
            if [[ "$_prev_state" == FAILED && ! -e "$OUTPUT_DIR/artifacts/rollouts_manifest.json" ]]; then
                _gym_run_dir="${OUTPUT_DIR%/*}"
                if [[ -e "$OUTPUT_DIR/.gym_fresh_restart.$_prev_slurm_job_id" ]] || (( _retries >= _gym_max_retries )); then
                    _gym_stop_incomplete "Previous job $_prev_slurm_job_id ended $_prev_state: server_start_failed on job $_prev_slurm_job_id before any rollout was saved; fresh restart exhausted; resubmit fresh: gym eval resubmit ${_gym_run_dir##*/} ${OUTPUT_DIR##*/}"
                fi
                _gym_stop_reason=""
                _gym_needs_retry=1
                _gym_fresh_restart=1
                echo "Previous job $_prev_slurm_job_id ended $_prev_state: server_start_failed before any rollout was saved; restarting the run fresh as an infra retry."
            fi ;;
    esac
    # A segment that timed out before Gym wrote the task inventory saved nothing to resume, and the next one would
    # repeat the same startup under the same walltime: the chain ends and names the fresh restart instead.
    if [[ "$_prev_state" == TIMEOUT && ! -e "$OUTPUT_DIR/artifacts/rollouts_materialized_inputs.jsonl" ]]; then
        _gym_run_dir="${OUTPUT_DIR%/*}"
        _gym_stop_incomplete "Previous job $_prev_slurm_job_id ended TIMEOUT: the segment ended before the task inventory was written; nothing can be resumed; fresh restart: gym eval resubmit ${_gym_run_dir##*/} ${OUTPUT_DIR##*/} --recover --max-walltime HH:MM:SS --walltime-reason TEXT"
    fi
elif [[ "$_gym_resubmit" == 1 && "$_gym_keep_budget" == 1 ]]; then
    # Recovery is another allocation, not a fresh allowance. A plain manual resubmit reset above is explicit.
    _gym_needs_retry=1
fi

if [[ "$_gym_needs_retry" == 1 && $_retries -ge $_gym_max_retries ]]; then
    _gym_stop_incomplete "Infra retry limit ($_gym_max_retries) reached. Stopping."
fi

if [[ -n "$_gym_stop_reason" || ( -n "$_prev_slurm_job_id" && -e "$OUTPUT_DIR/artifacts/rollouts_manifest.json" ) ]]; then
    if [[ "$_prev_state" == FAILED || "$_prev_state" == TIMEOUT || "$_prev_state" == PREEMPTED || "$_prev_state" == NODE_FAIL || "$_prev_state" == BOOT_FAIL ]]; then
        _gym_exit_code=$(sacct -X -P -n -j "$_prev_slurm_job_id" --format=ExitCode) ||             _gym_stop_accounting_unknown "Previous exit accounting is unknown."
        [[ "$_gym_exit_code" =~ ^[0-9]+:[0-9]+$ ]] || _gym_stop_accounting_unknown "Previous exit accounting is malformed."
        # --- Installed-runtime continuation admission v1 ---
        # The installer's stderr goes to a file while it runs; on failure its first error or fatal line joins
        # the stop text. Either way the whole stderr is copied to the job log through the saved descriptor.
        _gym_admission_err=$(mktemp 2>/dev/null) || _gym_admission_err=/dev/null
        _gym_admission_error() {
            cat "$_gym_admission_err" >&9 2>/dev/null
            local _gym_error
            _gym_error=$(grep -m 1 -iE 'error|fatal' "$_gym_admission_err" 2>/dev/null || tail -n 1 "$_gym_admission_err" 2>/dev/null)
            _gym_error=$(printf '%s' "$_gym_error" | tr -d '\000-\037')
            [[ -z "$_gym_error" ]] || printf ': %s' "${_gym_error:0:200}"
            printf '; the chain does not retry it'
        }
        exec 9>&2 2>"$_gym_admission_err"
        _gym_admission_output=$(env NEMO_GYM_OTEL_ENABLED=1 NEMO_GYM_OTEL_RUN_ID=jobs NEMO_GYM_OTEL_SPAN_GROUPS=default,verify NEMO_GYM_OTEL_LOGS_ENABLED=1 OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf NEMO_GYM_BENCH_DIR=/jobs/gpqa GYM_PREVIOUS_STATE="$_prev_state" GYM_PREVIOUS_JOB_ID="$_prev_slurm_job_id" GYM_PREVIOUS_EXIT_CODE="$_gym_exit_code" srun --overlap --nodes=1 --ntasks=1 --no-container-mount-home --container-mounts=/jobs/gpqa:/jobs/gpqa --account=myaccount --container-image=python:3.13 bash -c '
    set -euo pipefail
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    GYM_SRC="$(mktemp -d /tmp/gym-install-XXXXXX)"
    (command -v git >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq git))
git clone --filter=blob:none --no-checkout https://github.com/NVIDIA-NeMo/gym "$GYM_SRC/gym"
cd "$GYM_SRC/gym"
git checkout main
    uv venv --seed .venv
    source .venv/bin/activate
    _gym_declared_extras() { python -c '"'"'import sys, tomllib
declared = set(tomllib.load(open("pyproject.toml", "rb")).get("project", {}).get("optional-dependencies", {}))
requested = sys.argv[2::2]
print(*(f"--extra {name}" for name in requested if name in declared))
for name in requested:
    if name not in declared:
        print(f"gym: the checkout defines no {name!r} extra, installing without it", file=sys.stderr)
'"'"' "$@"; }
    _gym_sync_extras="$(_gym_declared_extras --extra ray)"
    UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV" uv sync --locked $_gym_sync_extras
    python -c '"'"'import importlib, importlib.util, sys; admission = ('"'"'"'"'"'"'"'"'nemo_gym.eval.recovery.continuation'"'"'"'"'"'"'"'"' if importlib.util.find_spec('"'"'"'"'"'"'"'"'nemo_gym.eval'"'"'"'"'"'"'"'"') and importlib.util.find_spec('"'"'"'"'"'"'"'"'nemo_gym.eval.recovery'"'"'"'"'"'"'"'"') else '"'"'"'"'"'"'"'"'nemo_gym.orchestration.recovery'"'"'"'"'"'"'"'"'); continuation_admission = importlib.import_module(admission).continuation_admission; print('"'"'"'"'"'"'"'"'__GYM_CONTINUATION:'"'"'"'"'"'"'"'"' + continuation_admission(sys.argv[1], int(sys.argv[2]), None if sys.argv[3] == '"'"'"'"'"'"'"'"'None'"'"'"'"'"'"'"'"' else float(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]))'"'"' /jobs/gpqa 3 None "$GYM_PREVIOUS_EXIT_CODE" "$GYM_PREVIOUS_JOB_ID" "$GYM_PREVIOUS_STATE"
') || _gym_stop_incomplete "Installed recovery runtime failed$(_gym_admission_error)"
        exec 2>&9 9>&-
        cat "$_gym_admission_err" >&2 2>/dev/null
        [[ "$_gym_admission_err" == /dev/null ]] || rm -f -- "$_gym_admission_err"
        _gym_admission=$(printf '%s
' "$_gym_admission_output" | grep '^__GYM_CONTINUATION:' || true)
        # The installed reader's own decision, when it gives one, replaces the scheduler-state guess above.
        _gym_admission_reason=$(printf '%s
' "$_gym_admission_output" | grep -m 1 '^__GYM_CONTINUATION_REASON:' || true)
        _gym_admission_reason=${_gym_admission_reason#__GYM_CONTINUATION_REASON:}
        case "$_gym_admission" in
            __GYM_CONTINUATION:segment|__GYM_CONTINUATION:retry)
                [[ "$_gym_admission" == __GYM_CONTINUATION:retry ]] && _gym_needs_retry=1 || _gym_needs_retry=0
                [[ -z "$_gym_admission_reason" ]] || echo "Saved recovery evidence: $_gym_admission_reason" ;;
            # The installed reader could not run: no verdict on the saved artifacts, which an inspection reads again.
            __GYM_CONTINUATION:unknown)
                _gym_stop_incomplete "Saved recovery evidence was not read; ${_gym_admission_reason} (previous job $_prev_slurm_job_id ended $_prev_state)" ;;
            *) _gym_stop_incomplete "Saved recovery evidence has no eligible retries; ${_gym_admission_reason:-$_gym_stop_reason}${_gym_admission_reason:+ (previous job $_prev_slurm_job_id ended $_prev_state)}" ;;
        esac
    else
        _gym_stop_incomplete "$_gym_stop_reason"
    fi
fi
# The rows the Store counts as progress (RolloutStore.record_outcome): every saved result, and every recorded failure
# but an interruption (kill_shaped, not sent, refused at admission) that is neither terminal nor an omission. Only
# newline-terminated lines count: the Store drops a cut tail and terminates a whole one, so the count never shrinks.
_gym_progress_rows() {
    local _results="$OUTPUT_DIR/artifacts/rollouts.jsonl" _failures="$OUTPUT_DIR/artifacts/rollouts_failures.jsonl"
    local _rows=0 _lines
    if [[ -e "$_results" ]]; then
        _lines=$(wc -l < "$_results") || return 1
        _rows=$((_rows + _lines))
    fi
    if [[ -e "$_failures" ]]; then
        _lines=$(wc -l < "$_failures") || return 1
        _lines=$(head -n "$_lines" "$_failures" | awk -v q='"' '
            index($0, q "_ng_failure_terminal" q ":true") || index($0, q "_ng_omitted" q ":") { n++; next }
            index($0, q "_ng_failure_class" q ":" q "kill_shaped" q) { next }
            index($0, q "delivery" q ":" q "not_sent" q) || index($0, q "stage" q ":" q "admission" q) { next }
            { n++ }
            END { print n + 0 }') || return 1
        _rows=$((_rows + _lines))
    fi
    echo "$_rows"
}
# A resumed segment that timed out without saving a rollout spent its walltime on setup (or on one rollout longer
# than what was left): the next segment would do the same. The previous segment recorded the Store's progress rows
# when it started; only an unchanged count stops, and a missing or unreadable record continues. Nothing here depends
# on the Store's coverage report, which a segment killed at its walltime may not have flushed. It runs after
# admission, so a stop the saved evidence explains (unknown reservations, no retries) keeps its own reason.
if [[ "$_prev_state" == TIMEOUT && -n "$_prev_slurm_job_id" ]]; then
    _gym_rows_then=$(head -n 1 "$OUTPUT_DIR/.gym_rows_at_start.$_prev_slurm_job_id" 2>/dev/null) || _gym_rows_then=""
    if [[ "$_gym_rows_then" =~ ^[0-9]+$ ]] && _gym_rows_now=$(_gym_progress_rows) &&         (( _gym_rows_now == 10#$_gym_rows_then )); then
        _gym_run_dir="${OUTPUT_DIR%/*}"
        _gym_stop_incomplete "Previous job $_prev_slurm_job_id ended TIMEOUT after $((10#$_prev_elapsed))s: the segment saved no rollout: its walltime is shorter than this run's setup (Gym install and server start-up) plus a rollout, so the next segment would repeat it; the chain does not retry it; raise the walltime: gym eval resubmit ${_gym_run_dir##*/} ${OUTPUT_DIR##*/} --recover --max-walltime HH:MM:SS --walltime-reason TEXT"
    fi
fi
# A resumed segment (a continuation or a recovery) records its own start for the next one. The first segment does not:
# its successor reuses the prepared data and the installed toolchain, so it is not the same segment again.
if [[ -n "$_prev_slurm_job_id" || "$_gym_resubmit" == 1 ]] && _gym_rows_now=$(_gym_progress_rows); then
    echo "$_gym_rows_now" > "$OUTPUT_DIR/.gym_rows_at_start.$SLURM_JOB_ID" || true
fi
# The infrastructure ended the follow-up this sentinel replaces, so the takeover is an infra retry: dying
# follow-ups spend the chain's retry budget and stop at its cap instead of continuing without end.
[[ -z "$_gym_sentinel_takeover" ]] || _gym_needs_retry=1
# Admission can identify a retry only after reading the authoritative saved outcomes.
if [[ "$_gym_needs_retry" == 1 && $_retries -ge $_gym_max_retries ]]; then
    _gym_stop_incomplete "Infra retry limit ($_gym_max_retries) reached. Stopping."
fi
if [[ "$_gym_needs_retry" == 1 ]]; then
    _retries=$((_retries + 1))
    echo "$_retries" > "$_retry_file" || _gym_stop_incomplete "Cannot preserve the spent retry."
    if [[ -n "$_gym_fresh_restart" ]]; then
        : > "$OUTPUT_DIR/.gym_fresh_restart.$SLURM_JOB_ID" || _gym_stop_incomplete "Cannot record the fresh restart."
    fi
    echo "Infra retry $_retries/$_gym_max_retries..."
fi

# This job continues the run, so an earlier stop no longer describes it: its provisional line replaced that stop when
# it recorded itself, and goes once the follow-up below is claimed.
# A requeued job keeps its job id and runs this script again. One follow-up per job id: the marker is a
# claim on it, taken with an O_EXCL create (bash noclobber, not mkdir: uutils coreutils 0.10.0's mkdir tells
# concurrent callers that both succeeded). A claim with no follow-up pending on this job was left by a shell
# that died before sbatch answered, or by an sbatch that failed. Absence from the queue is not proof it never ran.
_guard_marker="$OUTPUT_DIR/.gym_followup_queued.$SLURM_JOB_ID"
_gym_claim_followup() { (set -C; : > "$_guard_marker") 2>/dev/null; }
_gym_queue_followup=1
if ! _gym_claim_followup; then
    _gym_queue_followup=0
    # squeue's %E lists the dependencies, e.g. "afternotok:123(unfulfilled)", and %Z the job's working directory.
    # The follow-up runs in this job dir (--chdir), so a dependent job of another run does not count. %Z is the
    # --chdir path as given, while $PWD in the job can be the resolved one, so the two are compared with -ef
    # (same file), never as strings.
    # --all: without it squeue does not list jobs, ours included, in a hidden partition.
    if ! _pending=$(squeue --me --all --noheader --states=PENDING --format='%i|%E|%Z' 2>&1); then
        # Unknown is not none: a second follow-up would run the job dir twice, so keep the claim.
        _gym_stop_accounting_unknown "squeue failed; existing follow-up accounting is unknown."
    elif _followup=$(
            while IFS='|' read -r _id _deps _cwd; do
                [[ -n "$_cwd" && "$_cwd" -ef "$OUTPUT_DIR" ]] || continue
                if grep -qE "(^|[ ,])afternotok:$SLURM_JOB_ID([(,]|$)" <<< "$_deps"; then
                    echo "$_id"
                fi
            done <<< "$_pending"
        ) && [[ "$_followup" =~ ^[0-9]+$ ]]; then
        echo "$_followup" > "$_guard_marker" || _gym_stop_accounting_unknown "Cannot preserve the observed follow-up."
        echo "Auto-resume follow-up for job $SLURM_JOB_ID is already queued: $_followup (requeued job). Not queueing another."
        _gym_clear_provisional
    else
        _gym_stop_accounting_unknown "The existing follow-up claim has no unique observed pending job; it may already have run."
    fi
fi
# Whether sbatch's reply is the scheduler's definite refusal (an invalid request, a policy or limit it violates, a
# resource or dependency that is not available), with no sign that the request or its reply was lost on the way. Any
# other error leaves the submission's outcome unknown: the job may exist.
_gym_submission_refused() {
    [[ "$1" == *"sbatch: error:"* ]] || return 1
    grep -qiE 'invalid|violates|policy|limit|not available|dependency|qos|account' <<< "$1" || return 1
    ! grep -qiE 'timed out|time out|socket|unable to contact|connection|communication|zero bytes|try again|temporarily|broken pipe|not connected|unreachable|no route|resolve|standby|i/o error' <<< "$1"
}
if [[ $_gym_queue_followup == 1 ]]; then
    # kill-on-invalid-dep: without it, clusters lacking kill_invalid_depend keep the successor pending forever.
    if _next_output=$(sbatch --dependency=afternotok:$SLURM_JOB_ID --kill-on-invalid-dep=yes "$_this_script" $SLURM_JOB_ID 2>&1); then
        _next_id="${_next_output##* }"
        if [[ "$_next_id" =~ ^[0-9]+$ ]]; then
            echo "$_next_id" > "$_guard_marker" || _gym_stop_accounting_unknown "Cannot preserve the queued follow-up identity."
            _gym_clear_provisional
            echo "Auto-resume follow-up queued: $_next_id (afternotok:$SLURM_JOB_ID)"
            # Its sentinel continues the chain if the follow-up dies before its prologue records it (see the top).
            if _sentinel_output=$(GYM_FOLLOWUP_SENTINEL=$_next_id sbatch --dependency=afterany:$_next_id --kill-on-invalid-dep=yes "$_this_script" $SLURM_JOB_ID 2>&1); then
                _sentinel_id="${_sentinel_output##* }"
                if [[ "$_sentinel_id" =~ ^[0-9]+$ ]]; then
                    echo "$_sentinel_id" > "$OUTPUT_DIR/.gym_followup_sentinel.$SLURM_JOB_ID" || true
                fi
                echo "Follow-up sentinel queued: $_sentinel_id (afterany:$_next_id)"
            else
                echo "WARNING: Failed to queue the follow-up sentinel; a follow-up that dies before its prologue ends the chain."
            fi
        else
            echo "GYM_ACCOUNTING_UNKNOWN: Follow-up submission returned no unique job identity." > "$_incomplete_file"
        fi
    else
        _gym_submit_rc=$?
        if _gym_submission_refused "$_next_output"; then
            # An observed refusal queued nothing: the accounting is known, and the chain stops here without a requeue.
            # Its claim names no job, so it goes, or a later reader would take it for an unobserved follow-up.
            rm -f "$_guard_marker"
            _gym_refusal=$(grep -m 3 'sbatch: error:' <<< "$_next_output" | paste -sd ' ' - | cut -c1-300)
            echo "follow_up_submission_refused: sbatch exited $_gym_submit_rc: $_gym_refusal" > "$_incomplete_file"
            echo "WARNING: The scheduler refused the auto-resume follow-up (sbatch exited $_gym_submit_rc: $_gym_refusal). Automatic continuation is stopped; this allocation still runs. Once the scheduler accepts the job, continue with gym eval resubmit --recover."
        else
            # The current allocation can finish, but a successor must not erase this uncertainty or reset budgets.
            echo "GYM_ACCOUNTING_UNKNOWN: Follow-up submission may have succeeded without an observed reply." > "$_incomplete_file"
            echo "WARNING: Failed to submit auto-resume follow-up (sbatch exited $_gym_submit_rc: $(paste -sd ' ' - <<< "$_next_output" | cut -c1-300)). Inspect the complete queue and terminal accounting; automatic continuation is stopped."
        fi
    fi
fi
# With its follow-up queued, the job records the run's ended allocations; recording never delays the continuation.
_gym_record_allocations


# Resolve the head node IP for multi-node vLLM services (spanning nodes via Ray).
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)
head_node_hostname=${nodes_array[0]}
head_node_ip=$(getent hosts "$head_node_hostname" | awk '{print $1}')
export HEAD_NODE_IP="$head_node_ip"
export RAY_HEAD_NODE_IP="$head_node_ip:6379"
echo "Head node IP address: $HEAD_NODE_IP"
gym_nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
# Gym exports: the allocation's nodes, and the host and port of every component.
export GYM_NODE_0="${gym_nodes[0]}"
export GYM_NODE_1="${gym_nodes[1]}"
export GYM_SERVICE_VLLM_MODEL_HOST="${gym_nodes[0]}"
export GYM_SERVICE_VLLM_MODEL_PORT=8000
export GYM_OTEL_COLLECTOR_HOST="${gym_nodes[0]}"
echo "[gym] topology"
echo "[gym]   pool compute: nodes ${gym_nodes[0]} ${gym_nodes[1]}"
echo "[gym]   vllm_model: nodes ${gym_nodes[0]} ${gym_nodes[1]}  gpus all  ports port=8000 data_parallel_rpc_port=13345"
echo "[gym]   driver: nodes ${gym_nodes[0]}"
echo "[gym]   otel_collector: nodes ${gym_nodes[0]}"
export GYM_POOL_COMPUTE_NODES="$(IFS=,; echo "${gym_nodes[*]:0:2}")"

# Telemetry collector for this job, on ports of its own: another job on the node may hold the ports a fixed choice
# would take. A collector config from a launcher that predates the per-job ports listens on the fixed ones.
gym_otel_pick_ports() {
    if grep -qF -- '${env:GYM_OTEL_HEALTH_PORT}' /jobs/gpqa/otel/collector.yaml; then
        GYM_OTEL_PORT_BASE=$(bash -c 'slots=$(( (5599 - 4320 + 1) / 3 ))
used=
if [ -r /proc/net/tcp ]; then
    while read -r _ address _; do used="$used $((16#${address##*:}))"; done \
        < <(tail -q -n +2 /proc/net/tcp /proc/net/tcp6 2>/dev/null)
fi
for attempt in $(seq 0 49); do
    base=$(( 4320 + 3 * ((SLURM_JOB_ID + attempt) % slots) ))
    free=1
    for port in $base $((base + 1)) $((base + 2)); do
        case " 6379 8000 8265 9100 9400 13345 $1 $used " in *" $port "*) free=0; break ;; esac
        if [ ! -r /proc/net/tcp ] && (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then free=0; break; fi
    done
    if [ $free -eq 1 ]; then echo $base; exit 0; fi
done
exit 1' gym-otel-ports "$GYM_OTEL_TRIED") || GYM_OTEL_PORT_BASE=
        GYM_OTEL_OWNER="Gym telemetry collector of Slurm job $SLURM_JOB_ID"
    else
        GYM_OTEL_PORT_BASE=4317 GYM_OTEL_OWNER=
    fi
    if [ -z "$GYM_OTEL_PORT_BASE" ]; then
        echo "ERROR: no free telemetry collector ports in 4320-5599 on the collector's node." >&2
        exit 1
    fi
    export GYM_OTEL_GRPC_PORT=$GYM_OTEL_PORT_BASE GYM_OTEL_HTTP_PORT=$((GYM_OTEL_PORT_BASE + 1)) GYM_OTEL_HEALTH_PORT=$((GYM_OTEL_PORT_BASE + 2))
    export OTEL_EXPORTER_OTLP_ENDPOINT="http://localhost:$GYM_OTEL_HTTP_PORT"
    echo "Telemetry collector ports: OTLP gRPC $GYM_OTEL_GRPC_PORT, OTLP HTTP $GYM_OTEL_HTTP_PORT, health $GYM_OTEL_HEALTH_PORT"
}
# It counts as started once its health check answers with this job's id, so another job's collector on the same ports
# never passes for it. A start that cannot bind its ports is repeated on others, before any step that sends to them.
GYM_OTEL_TRIED=
for _start in $(seq 1 5); do
    gym_otel_pick_ports
    # service: otel_collector
    env OTEL_TOKEN=${OTEL_TOKEN} SLURM_JOB_ID=${SLURM_JOB_ID} GYM_NODE_1=${GYM_NODE_1} srun --overlap --nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1 --account=myaccount --output=logs/otel_collector-$SLURM_JOB_ID.log sh -c 'src=$(command -v otelcol-contrib) || { echo "OTel collector binary not found: "otelcol-contrib >&2; exit 127; }; dir=$(mktemp -d "/tmp/gym-otel-$SLURM_JOB_ID.XXXXXX") && cp "$src" "$dir"/otelcol-contrib || exit 1; export GYM_OTEL_LOCAL_DIR="$dir"; trap "kill -TERM \$pid 2>/dev/null" TERM INT; "$dir"/otelcol-contrib --config /jobs/gpqa/otel/collector.yaml & pid=$!; wait $pid; rc=$?; while kill -0 $pid 2>/dev/null; do wait $pid; rc=$?; done; trap "" TERM INT; for s in metrics traces logs; do if [ -e "$dir/$s.jsonl" ]; then cat "$dir/$s.jsonl" >> /jobs/gpqa/otel/"$s.jsonl" && rm -f "$dir/$s.jsonl"; fi; done; rm -f "$dir"/otelcol-contrib; rmdir "$dir" 2>/dev/null; exit $rc' &
    OTEL_COLLECTOR_PID=$!
    echo "Waiting for otel_collector at http://localhost:${GYM_OTEL_HEALTH_PORT}..."
    GYM_OTEL_STATE=timeout
    for _i in $(seq 1 300); do
        # Its own step first: another job's collector may answer on these ports while this one could not bind them.
        if ! kill -0 $OTEL_COLLECTOR_PID 2>/dev/null; then
            GYM_OTEL_STATE=exited
            break
        fi
        if GYM_OTEL_BODY=$(curl -sf "http://localhost:${GYM_OTEL_HEALTH_PORT}/" 2>/dev/null) \
            && { [ -z "$GYM_OTEL_OWNER" ] || [ "$GYM_OTEL_BODY" = "$GYM_OTEL_OWNER" ]; }; then
            GYM_OTEL_STATE=ready
            break
        fi
        sleep 1
    done
    if [ $GYM_OTEL_STATE != exited ] || [ -z "$GYM_OTEL_OWNER" ]; then break; fi
    echo "  otel_collector exited on ports $GYM_OTEL_PORT_BASE-$((GYM_OTEL_PORT_BASE + 2)). The end of its log:"
    tail -n 3 logs/otel_collector-$SLURM_JOB_ID.log 2>/dev/null | sed 's/^/    /'
    GYM_OTEL_TRIED="$GYM_OTEL_TRIED $GYM_OTEL_PORT_BASE"
done
case $GYM_OTEL_STATE in
ready) echo "  otel_collector ready." ;;
exited) echo "  otel_collector died during startup."; exit 1 ;;
*) echo "ERROR: otel_collector did not become healthy after 300 seconds."; exit 1 ;;
esac

# service: vllm_model
srun --overlap --nodes=2 --ntasks=2 --no-container-mount-home --container-mounts=/lustre/datasets:/data --container-image=vllm/vllm-openai:v0.9.0 --kill-on-bad-exit=1 --wait=1 --account=myaccount --output=logs/vllm_model-$SLURM_JOB_ID.log bash -lc '
    if [ "$SLURM_NODEID" = "0" ]; then
        vllm serve Qwen/Qwen2.5-72B-Instruct --port 8000 --tensor-parallel-size 2 --data-parallel-size 8 --data-parallel-size-local 4 --data-parallel-address "$HEAD_NODE_IP" --data-parallel-rpc-port 13345 --trust-remote-code
    else
        vllm serve Qwen/Qwen2.5-72B-Instruct --port 8000 --tensor-parallel-size 2 --data-parallel-size 8 --data-parallel-size-local 4 --data-parallel-address "$HEAD_NODE_IP" --data-parallel-rpc-port 13345 --trust-remote-code --headless --data-parallel-start-rank $(( SLURM_NODEID * 4 ))
    fi
' &
VLLM_MODEL_PID=$!

# Wait for vllm_model (try multiple health endpoints)
echo "Waiting for vllm_model at http://localhost:8000..."
VLLM_MODEL_READY=0
for _i in $(seq 1 240); do
    if curl -sf "http://localhost:8000/health" > /dev/null 2>&1; then
        echo "  vllm_model ready."
        VLLM_MODEL_READY=1
        break
    fi
    if [ -n "${VLLM_MODEL_PID:-}" ] && ! kill -0 $VLLM_MODEL_PID 2>/dev/null; then
        echo "  vllm_model died during startup."
        exit 1
    fi
    sleep 5
done
if [ $VLLM_MODEL_READY -eq 0 ]; then
    echo "ERROR: vllm_model did not become healthy after 240 attempts."
    exit 1
fi




GYM_CMD=(
    gym eval run
    +output_jsonl_fpath=/jobs/gpqa/artifacts/rollouts.jsonl
    --model-type openai_model
    +observability_enabled=True
    +split=benchmark
    '+config_paths=[benchmarks/gpqa/config.yaml]'
    +policy_model.responses_api_models.openai_model.openai_base_url=http://localhost:8000/v1
    +policy_model.responses_api_models.openai_model.openai_model=Qwen/Qwen2.5-72B-Instruct
    +policy_model.responses_api_models.openai_model.openai_api_key=dummy
    +policy_base_url=http://localhost:8000/v1
    +policy_model_name=Qwen/Qwen2.5-72B-Instruct
    +policy_api_key=dummy
    +model_call_capture_dir=/jobs/gpqa/model-calls
    +require_complete=True
    +resume_from_cache=True
)
if [ "${_gym_resubmit:-${GYM_RESUBMIT:-}}" = 1 ]; then if [ "${_gym_keep_budget:-${GYM_RESUBMIT_KEEP_BUDGET:-}}" = 1 ]; then GYM_CMD+=(++resume_from_cache=True); else GYM_CMD+=(++resubmit=True ++resume_from_cache=True); fi; fi
env NEMO_GYM_OTEL_ENABLED=1 NEMO_GYM_OTEL_RUN_ID=jobs NEMO_GYM_OTEL_SPAN_GROUPS=default,verify NEMO_GYM_OTEL_LOGS_ENABLED=1 OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf NEMO_GYM_BENCH_DIR=/jobs/gpqa GYM_DRIVER_FAILURE_FILE=/jobs/gpqa/.gym_driver_failure."$SLURM_JOB_ID" srun --overlap --no-container-mount-home --nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1 --container-mounts=/jobs/gpqa:/jobs/gpqa --account=myaccount --container-image=python:3.13 --output=logs/driver-$SLURM_JOB_ID.log bash -c '
    set -euo pipefail
    trap '"'"'_gym_rc=$?; if (( _gym_rc > 0 && _gym_rc <= 128 )) && [[ -n "${GYM_DRIVER_FAILURE_FILE:-}" ]]; then echo driver_install_failed > "$GYM_DRIVER_FAILURE_FILE"; fi'"'"' EXIT
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    GYM_SRC="$(mktemp -d /tmp/gym-install-XXXXXX)"
    (command -v git >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq git))
git clone --filter=blob:none --no-checkout https://github.com/NVIDIA-NeMo/gym "$GYM_SRC/gym"
cd "$GYM_SRC/gym"
git checkout main
    uv venv --seed .venv
    source .venv/bin/activate
    _gym_declared_extras() { python -c '"'"'import sys, tomllib
declared = set(tomllib.load(open("pyproject.toml", "rb")).get("project", {}).get("optional-dependencies", {}))
requested = sys.argv[2::2]
print(*(f"--extra {name}" for name in requested if name in declared))
for name in requested:
    if name not in declared:
        print(f"gym: the checkout defines no {name!r} extra, installing without it", file=sys.stderr)
'"'"' "$@"; }
    _gym_sync_extras="$(_gym_declared_extras --extra telemetry --extra ray)"
    UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV" uv sync --locked $_gym_sync_extras
    trap - EXIT
    exec "$@"
' -- "${GYM_CMD[@]}" &
_gym_driver_pid=$!
_gym_service_exited() {
    # A successful run tears its services down as the driver ends: if the driver is already gone, its status stands.
    # Once the evaluation has succeeded (a driver with exports writes the marker then), a service that is lost
    # costs nothing the exports need, so the driver is left to finish and its status stands.
    if [ -e "${GYM_EVAL_SUCCEEDED_MARKER:-}" ] || ! kill -0 "$_gym_driver_pid" 2>/dev/null; then
        wait "$_gym_driver_pid"
        return
    fi
    wait "$2"
    local status=$?
    echo "ERROR: service $1 exited (status $status) while the driver was running; stopping the driver."
    kill -TERM "$_gym_driver_pid" 2>/dev/null
    wait "$_gym_driver_pid"
    return 1
}
_gym_run_driver() {
    while kill -0 "$_gym_driver_pid" 2>/dev/null; do
        kill -0 $VLLM_MODEL_PID 2>/dev/null || { _gym_service_exited vllm_model $VLLM_MODEL_PID; return; }
        sleep 5
    done
    wait "$_gym_driver_pid"
}
_gym_run_driver
# --- A job that finishes the run ends its own chain ---
_gym_driver_rc=$?
_gym_end_own_chain() {
    local _rc=$1 _ended=run_complete _role _file _id _result _cancelled="" _kind="" _superseded=""
    # A failure kind the follow-up's prologue turns into its own stop and remedy (its guard): that job keeps its
    # follow-up. Any other kind, or none, gets no stop from the follow-up.
    _file="$OUTPUT_DIR/.gym_driver_failure.$SLURM_JOB_ID"
    [[ ! -e "$_file" ]] || _kind=$(head -n 1 "$_file" 2>/dev/null) || _kind=""
    case "$_kind" in
        server_spinup_timeout|driver_install_failed|collection_resume_refused|provider_credentials_rejected|environment_prepare_failed|provider_quota_exhausted|environment_protocol_violation)
            _kind=guarded ;;
    esac
    if [[ $_rc == 76 && "$_kind" != guarded ]]; then
        # Nothing is eligible for another attempt: the follow-up would start on a full allocation only to write this
        # stop and exit, so the job writes it and cancels what it queued. A deliberate stop already there stays.
        _ended=no_eligible_retry
        if [[ ! -s "$_incomplete_file" ]] || grep -q '^Continuation ' "$_incomplete_file" 2>/dev/null; then
            echo "No tasks are eligible for retry: the job ended its chain itself, with nothing queued after it; inspect terminal failures, omissions and exhausted budgets, then continue with gym eval resubmit --recover." > "$_incomplete_file"
            echo "No tasks are eligible for retry: the job ended its chain itself, with nothing queued after it; inspect terminal failures, omissions and exhausted budgets, then continue with gym eval resubmit --recover."
        fi
    # A job whose driver failed otherwise has its follow-up start, and that prologue decides; an incomplete run
    # continues.
    elif [[ $_rc != 0 ]] || ! _gym_run_complete; then
        # Its follow-up records it; with none queued (a refused or unobserved submission), nothing else would.
        _id=$(head -n 1 "$OUTPUT_DIR/.gym_followup_queued.$SLURM_JOB_ID" 2>/dev/null) || _id=""
        [[ "$_id" =~ ^[0-9]+$ ]] || _gym_record_own_allocation
        return $_rc
    # This job COMPLETEs: Slurm would cancel its afternotok follow-up, and the follow-up's sentinel would then start on
    # a full allocation only to write the record below and exit. A stop the chain recorded earlier (a refused
    # follow-up, unknown accounting, a cap) described a run with rollouts missing; the complete run supersedes it.
    else
        if [[ -s "$_incomplete_file" ]] && ! grep -q '^Continuation ' "$_incomplete_file" 2>/dev/null; then
            _superseded=$(head -n 1 "$_incomplete_file" 2>/dev/null | cut -c1-300)
        fi
        if _gym_export_required && ! _gym_receipt_current; then
            _ended=run_complete_export_receipt_missing
            echo "run_complete_export_receipt_missing: the run is complete, but its MLflow export receipt (artifacts/rollouts_mlflow_export_done) for the saved artifacts is missing; the chain does not export the run; continue with gym eval resubmit --recover" > "$_incomplete_file"
            echo "run_complete_export_receipt_missing: the run is complete, but its MLflow export receipt (artifacts/rollouts_mlflow_export_done) for the saved artifacts is missing; the chain does not export the run; continue with gym eval resubmit --recover"
        else
            rm -f "$_incomplete_file"
            echo "Run complete: the Store covers all $_gym_complete_rollouts expected rollouts and $_gym_export_note; job $SLURM_JOB_ID ends the chain with nothing to recover."
            if [[ -n "$_superseded" ]]; then
                _ended=run_complete_stop_superseded
                echo "The chain's earlier stop no longer applies: $_superseded"
            fi
        fi
    fi
    # The sentinel first: once its follow-up is gone, its afterany dependency is met and it could start.
    # A chain that ends with nothing eligible for retry is not complete.
    _why="the run is complete"
    [[ $_ended != no_eligible_retry ]] || _why="no task is eligible for another attempt"
    for _role in sentinel follow_up; do
        _file="$OUTPUT_DIR/.gym_followup_queued.$SLURM_JOB_ID"
        [[ $_role == follow_up ]] || _file="$OUTPUT_DIR/.gym_followup_sentinel.$SLURM_JOB_ID"
        _id=$(head -n 1 "$_file" 2>/dev/null) || _id=""
        [[ "$_id" =~ ^[0-9]{1,15}$ ]] || continue
        if scancel "$_id"; then
            _result=cancelled
            echo "Cancelled this chain's queued ${_role/_/-} $_id: $_why."
        else
            _result=scancel_failed
            echo "WARNING: could not cancel this chain's queued ${_role/_/-} $_id; if it starts, its prologue ends it."
        fi
        _cancelled+="${_cancelled:+,}\"$_role\":{\"job_id\":\"$_id\",\"result\":\"$_result\"}"
    done
    # Nothing follows this job to record it: it records its own allocation as of now, and any ended one still missing.
    _gym_record_own_allocation
    printf '{"at":"%s","cancelled":{%s},"ended":"%s","job_id":"%s"}\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        "$_cancelled" "$_ended" "$SLURM_JOB_ID" >> "$OUTPUT_DIR/chain-end-journal.jsonl" || \
        echo "WARNING: cannot journal the end of the chain in chain-end-journal.jsonl."
    return $_rc
}
_gym_end_own_chain "$_gym_driver_rc"
DRIVER_RC=$?
sleep 20
pkill -TERM -u "$USER" -f -- '^/tmp/gym\-otel\-'"$SLURM_JOB_ID"'\.[^/]+/otelcol\-contrib --config /jobs/gpqa/otel/collector\.yaml' || true
for _i in $(seq 1 120); do kill -0 $OTEL_COLLECTOR_PID 2>/dev/null || break; sleep 1; done
kill -TERM $OTEL_COLLECTOR_PID 2>/dev/null || true
exit $DRIVER_RC
