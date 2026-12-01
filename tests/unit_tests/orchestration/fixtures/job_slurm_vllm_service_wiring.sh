#!/bin/bash
#SBATCH --job-name=gym-aalcr
#SBATCH --account=myaccount
#SBATCH --time=01:00:00
#SBATCH --chdir=/jobs/aalcr
#SBATCH --partition=batch
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4

# Plan (node indexes of the allocation):
#   pool policy: nodes 0
#   pool judge: nodes 1
#   policy_model: nodes 0  gpus 0-3  ports port=8000
#   judge: nodes 1  gpus 0-3  ports port=8100
#   driver: nodes 0
#   otel_collector: nodes 0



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
export GYM_SERVICE_POLICY_MODEL_HOST="${gym_nodes[0]}"
export GYM_SERVICE_POLICY_MODEL_PORT=8000
export GYM_SERVICE_JUDGE_HOST="${gym_nodes[1]}"
export GYM_SERVICE_JUDGE_PORT=8100
export GYM_OTEL_COLLECTOR_HOST="${gym_nodes[0]}"
echo "[gym] topology"
echo "[gym]   pool policy: nodes ${gym_nodes[0]}"
echo "[gym]   pool judge: nodes ${gym_nodes[1]}"
echo "[gym]   policy_model: nodes ${gym_nodes[0]}  gpus 0-3  ports port=8000"
echo "[gym]   judge: nodes ${gym_nodes[1]}  gpus 0-3  ports port=8100"
echo "[gym]   driver: nodes ${gym_nodes[0]}"
echo "[gym]   otel_collector: nodes ${gym_nodes[0]}"
export GYM_POOL_POLICY_NODES="$(IFS=,; echo "${gym_nodes[*]:0:1}")"
export GYM_POOL_JUDGE_NODES="$(IFS=,; echo "${gym_nodes[*]:1:1}")"

# Telemetry collector for this job, on ports of its own: another job on the node may hold the ports a fixed choice
# would take. A collector config from a launcher that predates the per-job ports listens on the fixed ones.
gym_otel_pick_ports() {
    if grep -qF -- '${env:GYM_OTEL_HEALTH_PORT}' /jobs/aalcr/otel/collector.yaml; then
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
        case " 6379 8000 8100 8265 9100 9400 13345 $1 $used " in *" $port "*) free=0; break ;; esac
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
    env OTEL_TOKEN=${OTEL_TOKEN} SLURM_JOB_ID=${SLURM_JOB_ID} GYM_SERVICE_JUDGE_HOST=${GYM_SERVICE_JUDGE_HOST} GYM_NODE_1=${GYM_NODE_1} srun --overlap --nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1 --account=myaccount --output=logs/otel_collector-$SLURM_JOB_ID.log sh -c 'src=$(command -v otelcol-contrib) || { echo "OTel collector binary not found: "otelcol-contrib >&2; exit 127; }; dir=$(mktemp -d "/tmp/gym-otel-$SLURM_JOB_ID.XXXXXX") && cp "$src" "$dir"/otelcol-contrib || exit 1; export GYM_OTEL_LOCAL_DIR="$dir"; trap "kill -TERM \$pid 2>/dev/null" TERM INT; "$dir"/otelcol-contrib --config /jobs/aalcr/otel/collector.yaml & pid=$!; wait $pid; rc=$?; while kill -0 $pid 2>/dev/null; do wait $pid; rc=$?; done; trap "" TERM INT; for s in metrics traces logs; do if [ -e "$dir/$s.jsonl" ]; then cat "$dir/$s.jsonl" >> /jobs/aalcr/otel/"$s.jsonl" && rm -f "$dir/$s.jsonl"; fi; done; rm -f "$dir"/otelcol-contrib; rmdir "$dir" 2>/dev/null; exit $rc' &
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

# service: policy_model
srun --overlap --nodelist="${GYM_POOL_POLICY_NODES}" --nodes=1 --ntasks=1 --no-container-mount-home --container-image=vllm/vllm-openai:v0.26.0 --kill-on-bad-exit=1 --wait=1 --account=myaccount --output=logs/policy_model-$SLURM_JOB_ID.log vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000 --tensor-parallel-size 4 &
POLICY_MODEL_PID=$!

# service: judge
srun --overlap --nodelist="${GYM_POOL_JUDGE_NODES}" --nodes=1 --ntasks=1 --no-container-mount-home --container-image=vllm/vllm-openai:v0.26.0 --kill-on-bad-exit=1 --wait=1 --account=myaccount --output=logs/judge-$SLURM_JOB_ID.log vllm serve Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 --port 8100 --tensor-parallel-size 4 --served-model-name Qwen3-235B-A22B-Instruct-2507-FP8 &
JUDGE_PID=$!

# Wait for policy_model (try multiple health endpoints)
echo "Waiting for policy_model at http://localhost:8000..."
POLICY_MODEL_READY=0
for _i in $(seq 1 240); do
    if curl -sf "http://localhost:8000/health" > /dev/null 2>&1; then
        echo "  policy_model ready."
        POLICY_MODEL_READY=1
        break
    fi
    if [ -n "${POLICY_MODEL_PID:-}" ] && ! kill -0 $POLICY_MODEL_PID 2>/dev/null; then
        echo "  policy_model died during startup."
        exit 1
    fi
    sleep 5
done
if [ $POLICY_MODEL_READY -eq 0 ]; then
    echo "ERROR: policy_model did not become healthy after 240 attempts."
    exit 1
fi


# Wait for judge (try multiple health endpoints)
echo "Waiting for judge at http://${gym_nodes[1]}:8100..."
JUDGE_READY=0
for _i in $(seq 1 360); do
    if curl -sf "http://${gym_nodes[1]}:8100/health" > /dev/null 2>&1; then
        echo "  judge ready."
        JUDGE_READY=1
        break
    fi
    if [ -n "${JUDGE_PID:-}" ] && ! kill -0 $JUDGE_PID 2>/dev/null; then
        echo "  judge died during startup."
        exit 1
    fi
    sleep 5
done
if [ $JUDGE_READY -eq 0 ]; then
    echo "ERROR: judge did not become healthy after 360 attempts."
    exit 1
fi




GYM_CMD=(
    gym eval run
    +output_jsonl_fpath=/jobs/aalcr/artifacts/rollouts.jsonl
    --model-type openai_model
    +observability_enabled=True
    +split=benchmark
    '+config_paths=[benchmarks/aalcr/config.yaml]'
    '+policy_model.responses_api_models.openai_model.openai_base_url=http://${oc.env:GYM_SERVICE_POLICY_MODEL_HOST}:8000/v1'
    +policy_model.responses_api_models.openai_model.openai_model=Qwen/Qwen2.5-0.5B-Instruct
    +policy_model.responses_api_models.openai_model.openai_api_key=dummy
    '+Qwen3-235B-A22B-Instruct-2507-FP8.responses_api_models.vllm_model.base_url=http://${oc.env:GYM_SERVICE_JUDGE_HOST}:8100/v1'
    +Qwen3-235B-A22B-Instruct-2507-FP8.responses_api_models.vllm_model.model=Qwen3-235B-A22B-Instruct-2507-FP8
    +Qwen3-235B-A22B-Instruct-2507-FP8.responses_api_models.vllm_model.api_key=dummy
    +extra_grader.responses_api_models.openai_model.entrypoint=app.py
    +extra_grader.responses_api_models.openai_model.openai_base_url=https://grader.example.com/v1
    +extra_grader.responses_api_models.openai_model.openai_model=my-grader
    +extra_grader.responses_api_models.openai_model.openai_api_key=dummy
    +policy_base_url=http://localhost:8000/v1
    +policy_model_name=Qwen/Qwen2.5-0.5B-Instruct
    +policy_api_key=dummy
    +model_call_capture_dir=/jobs/aalcr/model-calls
    +require_complete=True
)
if [ "${_gym_resubmit:-${GYM_RESUBMIT:-}}" = 1 ]; then if [ "${_gym_keep_budget:-${GYM_RESUBMIT_KEEP_BUDGET:-}}" = 1 ]; then GYM_CMD+=(++resume_from_cache=True); else GYM_CMD+=(++resubmit=True ++resume_from_cache=True); fi; fi
env NEMO_GYM_OTEL_ENABLED=1 NEMO_GYM_OTEL_RUN_ID=jobs NEMO_GYM_OTEL_SPAN_GROUPS=default,verify NEMO_GYM_OTEL_LOGS_ENABLED=1 OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf GYM_SERVICE_JUDGE_HOST=${gym_nodes[1]} GYM_SERVICE_POLICY_MODEL_HOST=${gym_nodes[0]} NEMO_GYM_BENCH_DIR=/jobs/aalcr srun --overlap --no-container-mount-home --nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1 --container-mounts=/jobs/aalcr:/jobs/aalcr --account=myaccount --container-image=python:3.12 --output=logs/driver-$SLURM_JOB_ID.log bash -c '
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
    _gym_sync_extras="$(_gym_declared_extras --extra telemetry --extra ray)"
    UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV" uv sync --locked $_gym_sync_extras
    gym eval prepare '"'"'+config_paths=[benchmarks/aalcr/config.yaml]'"'"'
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
        kill -0 $POLICY_MODEL_PID 2>/dev/null || { _gym_service_exited policy_model $POLICY_MODEL_PID; return; }
        kill -0 $JUDGE_PID 2>/dev/null || { _gym_service_exited judge $JUDGE_PID; return; }
        sleep 5
    done
    wait "$_gym_driver_pid"
}
_gym_run_driver
DRIVER_RC=$?
sleep 20
pkill -TERM -u "$USER" -f -- '^/tmp/gym\-otel\-'"$SLURM_JOB_ID"'\.[^/]+/otelcol\-contrib --config /jobs/aalcr/otel/collector\.yaml' || true
for _i in $(seq 1 120); do kill -0 $OTEL_COLLECTOR_PID 2>/dev/null || break; sleep 1; done
kill -TERM $OTEL_COLLECTOR_PID 2>/dev/null || true
exit $DRIVER_RC
