#!/bin/bash
#SBATCH --job-name=gym-swebench_pro
#SBATCH --account=acct
#SBATCH --chdir=/jobs/swebench_pro
#SBATCH --partition=batch
#SBATCH --nodes=10
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4

# Plan (node indexes of the allocation):
#   pool prefill: nodes 0-3
#   pool decode: nodes 4-9
#   policy/prefill/0: nodes 0  gpus 0-3  ports port=8001 nixl_side_channel_port=5600
#   policy/prefill/1: nodes 1  gpus 0-3  ports port=8001 nixl_side_channel_port=5600
#   policy/prefill/2: nodes 2  gpus 0-3  ports port=8001 nixl_side_channel_port=5600
#   policy/prefill/3: nodes 3  gpus 0-3  ports port=8001 nixl_side_channel_port=5600
#   policy/decode/0: nodes 4  gpus 0-3  ports port=8002 nixl_side_channel_port=5601
#   policy/decode/1: nodes 5  gpus 0-3  ports port=8002 nixl_side_channel_port=5601
#   policy/decode/2: nodes 6  gpus 0-3  ports port=8002 nixl_side_channel_port=5601
#   policy/decode/3: nodes 7  gpus 0-3  ports port=8002 nixl_side_channel_port=5601
#   policy/decode/4: nodes 8  gpus 0-3  ports port=8002 nixl_side_channel_port=5601
#   policy/decode/5: nodes 9  gpus 0-3  ports port=8002 nixl_side_channel_port=5601
#   policy: nodes 0  ports port=8000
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
export GYM_NODE_2="${gym_nodes[2]}"
export GYM_NODE_3="${gym_nodes[3]}"
export GYM_NODE_4="${gym_nodes[4]}"
export GYM_NODE_5="${gym_nodes[5]}"
export GYM_NODE_6="${gym_nodes[6]}"
export GYM_NODE_7="${gym_nodes[7]}"
export GYM_NODE_8="${gym_nodes[8]}"
export GYM_NODE_9="${gym_nodes[9]}"
export GYM_SERVICE_POLICY_PREFILL_0_HOST="${gym_nodes[0]}"
export GYM_SERVICE_POLICY_PREFILL_0_PORT=8001
export GYM_SERVICE_POLICY_PREFILL_1_HOST="${gym_nodes[1]}"
export GYM_SERVICE_POLICY_PREFILL_1_PORT=8001
export GYM_SERVICE_POLICY_PREFILL_2_HOST="${gym_nodes[2]}"
export GYM_SERVICE_POLICY_PREFILL_2_PORT=8001
export GYM_SERVICE_POLICY_PREFILL_3_HOST="${gym_nodes[3]}"
export GYM_SERVICE_POLICY_PREFILL_3_PORT=8001
export GYM_SERVICE_POLICY_DECODE_0_HOST="${gym_nodes[4]}"
export GYM_SERVICE_POLICY_DECODE_0_PORT=8002
export GYM_SERVICE_POLICY_DECODE_1_HOST="${gym_nodes[5]}"
export GYM_SERVICE_POLICY_DECODE_1_PORT=8002
export GYM_SERVICE_POLICY_DECODE_2_HOST="${gym_nodes[6]}"
export GYM_SERVICE_POLICY_DECODE_2_PORT=8002
export GYM_SERVICE_POLICY_DECODE_3_HOST="${gym_nodes[7]}"
export GYM_SERVICE_POLICY_DECODE_3_PORT=8002
export GYM_SERVICE_POLICY_DECODE_4_HOST="${gym_nodes[8]}"
export GYM_SERVICE_POLICY_DECODE_4_PORT=8002
export GYM_SERVICE_POLICY_DECODE_5_HOST="${gym_nodes[9]}"
export GYM_SERVICE_POLICY_DECODE_5_PORT=8002
export GYM_SERVICE_POLICY_HOST="${gym_nodes[0]}"
export GYM_SERVICE_POLICY_PORT=8000
export GYM_OTEL_COLLECTOR_HOST="${gym_nodes[0]}"
echo "[gym] topology"
echo "[gym]   pool prefill: nodes ${gym_nodes[0]} ${gym_nodes[1]} ${gym_nodes[2]} ${gym_nodes[3]}"
echo "[gym]   pool decode: nodes ${gym_nodes[4]} ${gym_nodes[5]} ${gym_nodes[6]} ${gym_nodes[7]} ${gym_nodes[8]} ${gym_nodes[9]}"
echo "[gym]   policy/prefill/0: nodes ${gym_nodes[0]}  gpus 0-3  ports port=8001 nixl_side_channel_port=5600"
echo "[gym]   policy/prefill/1: nodes ${gym_nodes[1]}  gpus 0-3  ports port=8001 nixl_side_channel_port=5600"
echo "[gym]   policy/prefill/2: nodes ${gym_nodes[2]}  gpus 0-3  ports port=8001 nixl_side_channel_port=5600"
echo "[gym]   policy/prefill/3: nodes ${gym_nodes[3]}  gpus 0-3  ports port=8001 nixl_side_channel_port=5600"
echo "[gym]   policy/decode/0: nodes ${gym_nodes[4]}  gpus 0-3  ports port=8002 nixl_side_channel_port=5601"
echo "[gym]   policy/decode/1: nodes ${gym_nodes[5]}  gpus 0-3  ports port=8002 nixl_side_channel_port=5601"
echo "[gym]   policy/decode/2: nodes ${gym_nodes[6]}  gpus 0-3  ports port=8002 nixl_side_channel_port=5601"
echo "[gym]   policy/decode/3: nodes ${gym_nodes[7]}  gpus 0-3  ports port=8002 nixl_side_channel_port=5601"
echo "[gym]   policy/decode/4: nodes ${gym_nodes[8]}  gpus 0-3  ports port=8002 nixl_side_channel_port=5601"
echo "[gym]   policy/decode/5: nodes ${gym_nodes[9]}  gpus 0-3  ports port=8002 nixl_side_channel_port=5601"
echo "[gym]   policy: nodes ${gym_nodes[0]}  ports port=8000"
echo "[gym]   driver: nodes ${gym_nodes[0]}"
echo "[gym]   otel_collector: nodes ${gym_nodes[0]}"
export GYM_POOL_PREFILL_NODES="$(IFS=,; echo "${gym_nodes[*]:0:4}")"
export GYM_POOL_DECODE_NODES="$(IFS=,; echo "${gym_nodes[*]:4:6}")"

# Telemetry collector for this job, on ports of its own: another job on the node may hold the ports a fixed choice
# would take. A collector config from a launcher that predates the per-job ports listens on the fixed ones.
gym_otel_pick_ports() {
    if grep -qF -- '${env:GYM_OTEL_HEALTH_PORT}' /jobs/swebench_pro/otel/collector.yaml; then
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
        case " 5600 5601 6379 8000 8001 8002 8265 9100 9400 13345 13346 $1 $used " in *" $port "*) free=0; break ;; esac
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
    env OTEL_TOKEN=${OTEL_TOKEN} SLURM_JOB_ID=${SLURM_JOB_ID} GYM_SERVICE_POLICY_PREFILL_1_HOST=${GYM_SERVICE_POLICY_PREFILL_1_HOST} GYM_SERVICE_POLICY_PREFILL_2_HOST=${GYM_SERVICE_POLICY_PREFILL_2_HOST} GYM_SERVICE_POLICY_PREFILL_3_HOST=${GYM_SERVICE_POLICY_PREFILL_3_HOST} GYM_SERVICE_POLICY_DECODE_0_HOST=${GYM_SERVICE_POLICY_DECODE_0_HOST} GYM_SERVICE_POLICY_DECODE_1_HOST=${GYM_SERVICE_POLICY_DECODE_1_HOST} GYM_SERVICE_POLICY_DECODE_2_HOST=${GYM_SERVICE_POLICY_DECODE_2_HOST} GYM_SERVICE_POLICY_DECODE_3_HOST=${GYM_SERVICE_POLICY_DECODE_3_HOST} GYM_SERVICE_POLICY_DECODE_4_HOST=${GYM_SERVICE_POLICY_DECODE_4_HOST} GYM_SERVICE_POLICY_DECODE_5_HOST=${GYM_SERVICE_POLICY_DECODE_5_HOST} GYM_NODE_1=${GYM_NODE_1} GYM_NODE_2=${GYM_NODE_2} GYM_NODE_3=${GYM_NODE_3} GYM_NODE_4=${GYM_NODE_4} GYM_NODE_5=${GYM_NODE_5} GYM_NODE_6=${GYM_NODE_6} GYM_NODE_7=${GYM_NODE_7} GYM_NODE_8=${GYM_NODE_8} GYM_NODE_9=${GYM_NODE_9} srun --overlap --nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1 --account=acct --output=logs/otel_collector-$SLURM_JOB_ID.log sh -c 'src=$(command -v otelcol-contrib) || { echo "OTel collector binary not found: "otelcol-contrib >&2; exit 127; }; dir=$(mktemp -d "/tmp/gym-otel-$SLURM_JOB_ID.XXXXXX") && cp "$src" "$dir"/otelcol-contrib || exit 1; export GYM_OTEL_LOCAL_DIR="$dir"; trap "kill -TERM \$pid 2>/dev/null" TERM INT; "$dir"/otelcol-contrib --config /jobs/swebench_pro/otel/collector.yaml & pid=$!; wait $pid; rc=$?; while kill -0 $pid 2>/dev/null; do wait $pid; rc=$?; done; trap "" TERM INT; for s in metrics traces logs; do if [ -e "$dir/$s.jsonl" ]; then cat "$dir/$s.jsonl" >> /jobs/swebench_pro/otel/"$s.jsonl" && rm -f "$dir/$s.jsonl"; fi; done; rm -f "$dir"/otelcol-contrib; rmdir "$dir" 2>/dev/null; exit $rc' &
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

# service: policy-prefill-0
srun --overlap --nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1 --no-container-mount-home --container-image=vllm:img --kill-on-bad-exit=1 --wait=1 --account=acct --output=logs/policy-prefill-0-$SLURM_JOB_ID.log bash -c 'export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)
export VLLM_NIXL_SIDE_CHANNEL_PORT=5600
exec vllm serve /ckpt --port 8001 --tensor-parallel-size 4 --served-model-name super35 --max-model-len 131072 --kv-transfer-config '"'"'{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail"}'"'"'' &
POLICY_PREFILL_0_PID=$!

# service: policy-prefill-1
srun --overlap --nodelist="${gym_nodes[1]}" --nodes=1 --ntasks=1 --no-container-mount-home --container-image=vllm:img --kill-on-bad-exit=1 --wait=1 --account=acct --output=logs/policy-prefill-1-$SLURM_JOB_ID.log bash -c 'export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)
export VLLM_NIXL_SIDE_CHANNEL_PORT=5600
exec vllm serve /ckpt --port 8001 --tensor-parallel-size 4 --served-model-name super35 --max-model-len 131072 --kv-transfer-config '"'"'{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail"}'"'"'' &
POLICY_PREFILL_1_PID=$!

# service: policy-prefill-2
srun --overlap --nodelist="${gym_nodes[2]}" --nodes=1 --ntasks=1 --no-container-mount-home --container-image=vllm:img --kill-on-bad-exit=1 --wait=1 --account=acct --output=logs/policy-prefill-2-$SLURM_JOB_ID.log bash -c 'export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)
export VLLM_NIXL_SIDE_CHANNEL_PORT=5600
exec vllm serve /ckpt --port 8001 --tensor-parallel-size 4 --served-model-name super35 --max-model-len 131072 --kv-transfer-config '"'"'{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail"}'"'"'' &
POLICY_PREFILL_2_PID=$!

# service: policy-prefill-3
srun --overlap --nodelist="${gym_nodes[3]}" --nodes=1 --ntasks=1 --no-container-mount-home --container-image=vllm:img --kill-on-bad-exit=1 --wait=1 --account=acct --output=logs/policy-prefill-3-$SLURM_JOB_ID.log bash -c 'export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)
export VLLM_NIXL_SIDE_CHANNEL_PORT=5600
exec vllm serve /ckpt --port 8001 --tensor-parallel-size 4 --served-model-name super35 --max-model-len 131072 --kv-transfer-config '"'"'{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail"}'"'"'' &
POLICY_PREFILL_3_PID=$!

# service: policy-decode-0
env UCX_TLS=rc,cuda_copy srun --overlap --nodelist="${gym_nodes[4]}" --nodes=1 --ntasks=1 --no-container-mount-home --container-image=vllm:img --kill-on-bad-exit=1 --wait=1 --account=acct --output=logs/policy-decode-0-$SLURM_JOB_ID.log bash -c 'export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)
export VLLM_NIXL_SIDE_CHANNEL_PORT=5601
export NCCL_DEBUG=WARN
exec vllm serve /ckpt --port 8002 --tensor-parallel-size 4 --served-model-name super35 --kv-transfer-config '"'"'{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}'"'"'' &
POLICY_DECODE_0_PID=$!

# service: policy-decode-1
env UCX_TLS=rc,cuda_copy srun --overlap --nodelist="${gym_nodes[5]}" --nodes=1 --ntasks=1 --no-container-mount-home --container-image=vllm:img --kill-on-bad-exit=1 --wait=1 --account=acct --output=logs/policy-decode-1-$SLURM_JOB_ID.log bash -c 'export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)
export VLLM_NIXL_SIDE_CHANNEL_PORT=5601
export NCCL_DEBUG=WARN
exec vllm serve /ckpt --port 8002 --tensor-parallel-size 4 --served-model-name super35 --kv-transfer-config '"'"'{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}'"'"'' &
POLICY_DECODE_1_PID=$!

# service: policy-decode-2
env UCX_TLS=rc,cuda_copy srun --overlap --nodelist="${gym_nodes[6]}" --nodes=1 --ntasks=1 --no-container-mount-home --container-image=vllm:img --kill-on-bad-exit=1 --wait=1 --account=acct --output=logs/policy-decode-2-$SLURM_JOB_ID.log bash -c 'export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)
export VLLM_NIXL_SIDE_CHANNEL_PORT=5601
export NCCL_DEBUG=WARN
exec vllm serve /ckpt --port 8002 --tensor-parallel-size 4 --served-model-name super35 --kv-transfer-config '"'"'{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}'"'"'' &
POLICY_DECODE_2_PID=$!

# service: policy-decode-3
env UCX_TLS=rc,cuda_copy srun --overlap --nodelist="${gym_nodes[7]}" --nodes=1 --ntasks=1 --no-container-mount-home --container-image=vllm:img --kill-on-bad-exit=1 --wait=1 --account=acct --output=logs/policy-decode-3-$SLURM_JOB_ID.log bash -c 'export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)
export VLLM_NIXL_SIDE_CHANNEL_PORT=5601
export NCCL_DEBUG=WARN
exec vllm serve /ckpt --port 8002 --tensor-parallel-size 4 --served-model-name super35 --kv-transfer-config '"'"'{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}'"'"'' &
POLICY_DECODE_3_PID=$!

# service: policy-decode-4
env UCX_TLS=rc,cuda_copy srun --overlap --nodelist="${gym_nodes[8]}" --nodes=1 --ntasks=1 --no-container-mount-home --container-image=vllm:img --kill-on-bad-exit=1 --wait=1 --account=acct --output=logs/policy-decode-4-$SLURM_JOB_ID.log bash -c 'export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)
export VLLM_NIXL_SIDE_CHANNEL_PORT=5601
export NCCL_DEBUG=WARN
exec vllm serve /ckpt --port 8002 --tensor-parallel-size 4 --served-model-name super35 --kv-transfer-config '"'"'{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}'"'"'' &
POLICY_DECODE_4_PID=$!

# service: policy-decode-5
env UCX_TLS=rc,cuda_copy srun --overlap --nodelist="${gym_nodes[9]}" --nodes=1 --ntasks=1 --no-container-mount-home --container-image=vllm:img --kill-on-bad-exit=1 --wait=1 --account=acct --output=logs/policy-decode-5-$SLURM_JOB_ID.log bash -c 'export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)
export VLLM_NIXL_SIDE_CHANNEL_PORT=5601
export NCCL_DEBUG=WARN
exec vllm serve /ckpt --port 8002 --tensor-parallel-size 4 --served-model-name super35 --kv-transfer-config '"'"'{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}'"'"'' &
POLICY_DECODE_5_PID=$!

# service: policy
srun --overlap --nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1 --no-container-mount-home --container-image=vllm:img --kill-on-bad-exit=1 --wait=1 --account=acct --output=logs/policy-$SLURM_JOB_ID.log vllm-router --prefill-policy cache_aware --decode-policy cache_aware --vllm-pd-disaggregation --prefill "http://${gym_nodes[0]}:8001" --prefill "http://${gym_nodes[1]}:8001" --prefill "http://${gym_nodes[2]}:8001" --prefill "http://${gym_nodes[3]}:8001" --decode "http://${gym_nodes[4]}:8002" --decode "http://${gym_nodes[5]}:8002" --decode "http://${gym_nodes[6]}:8002" --decode "http://${gym_nodes[7]}:8002" --decode "http://${gym_nodes[8]}:8002" --decode "http://${gym_nodes[9]}:8002" --host 0.0.0.0 --port 8000 --intra-node-data-parallel-size 1 --request-timeout-secs 86400 --log-level error &
POLICY_PID=$!

# Wait for policy-prefill-0 (try multiple health endpoints)
echo "Waiting for policy-prefill-0 at http://localhost:8001..."
POLICY_PREFILL_0_READY=0
for _i in $(seq 1 12); do
    if curl -sf "http://localhost:8001/health" > /dev/null 2>&1; then
        echo "  policy-prefill-0 ready."
        POLICY_PREFILL_0_READY=1
        break
    fi
    if [ -n "${POLICY_PREFILL_0_PID:-}" ] && ! kill -0 $POLICY_PREFILL_0_PID 2>/dev/null; then
        echo "  policy-prefill-0 died during startup."
        exit 1
    fi
    sleep 5
done
if [ $POLICY_PREFILL_0_READY -eq 0 ]; then
    echo "ERROR: policy-prefill-0 did not become healthy after 12 attempts."
    exit 1
fi


# Wait for policy-prefill-1 (try multiple health endpoints)
echo "Waiting for policy-prefill-1 at http://${gym_nodes[1]}:8001..."
POLICY_PREFILL_1_READY=0
for _i in $(seq 1 12); do
    if curl -sf "http://${gym_nodes[1]}:8001/health" > /dev/null 2>&1; then
        echo "  policy-prefill-1 ready."
        POLICY_PREFILL_1_READY=1
        break
    fi
    if [ -n "${POLICY_PREFILL_1_PID:-}" ] && ! kill -0 $POLICY_PREFILL_1_PID 2>/dev/null; then
        echo "  policy-prefill-1 died during startup."
        exit 1
    fi
    sleep 5
done
if [ $POLICY_PREFILL_1_READY -eq 0 ]; then
    echo "ERROR: policy-prefill-1 did not become healthy after 12 attempts."
    exit 1
fi


# Wait for policy-prefill-2 (try multiple health endpoints)
echo "Waiting for policy-prefill-2 at http://${gym_nodes[2]}:8001..."
POLICY_PREFILL_2_READY=0
for _i in $(seq 1 12); do
    if curl -sf "http://${gym_nodes[2]}:8001/health" > /dev/null 2>&1; then
        echo "  policy-prefill-2 ready."
        POLICY_PREFILL_2_READY=1
        break
    fi
    if [ -n "${POLICY_PREFILL_2_PID:-}" ] && ! kill -0 $POLICY_PREFILL_2_PID 2>/dev/null; then
        echo "  policy-prefill-2 died during startup."
        exit 1
    fi
    sleep 5
done
if [ $POLICY_PREFILL_2_READY -eq 0 ]; then
    echo "ERROR: policy-prefill-2 did not become healthy after 12 attempts."
    exit 1
fi


# Wait for policy-prefill-3 (try multiple health endpoints)
echo "Waiting for policy-prefill-3 at http://${gym_nodes[3]}:8001..."
POLICY_PREFILL_3_READY=0
for _i in $(seq 1 12); do
    if curl -sf "http://${gym_nodes[3]}:8001/health" > /dev/null 2>&1; then
        echo "  policy-prefill-3 ready."
        POLICY_PREFILL_3_READY=1
        break
    fi
    if [ -n "${POLICY_PREFILL_3_PID:-}" ] && ! kill -0 $POLICY_PREFILL_3_PID 2>/dev/null; then
        echo "  policy-prefill-3 died during startup."
        exit 1
    fi
    sleep 5
done
if [ $POLICY_PREFILL_3_READY -eq 0 ]; then
    echo "ERROR: policy-prefill-3 did not become healthy after 12 attempts."
    exit 1
fi


# Wait for policy-decode-0 (try multiple health endpoints)
echo "Waiting for policy-decode-0 at http://${gym_nodes[4]}:8002..."
POLICY_DECODE_0_READY=0
for _i in $(seq 1 12); do
    if curl -sf "http://${gym_nodes[4]}:8002/health" > /dev/null 2>&1; then
        echo "  policy-decode-0 ready."
        POLICY_DECODE_0_READY=1
        break
    fi
    if [ -n "${POLICY_DECODE_0_PID:-}" ] && ! kill -0 $POLICY_DECODE_0_PID 2>/dev/null; then
        echo "  policy-decode-0 died during startup."
        exit 1
    fi
    sleep 5
done
if [ $POLICY_DECODE_0_READY -eq 0 ]; then
    echo "ERROR: policy-decode-0 did not become healthy after 12 attempts."
    exit 1
fi


# Wait for policy-decode-1 (try multiple health endpoints)
echo "Waiting for policy-decode-1 at http://${gym_nodes[5]}:8002..."
POLICY_DECODE_1_READY=0
for _i in $(seq 1 12); do
    if curl -sf "http://${gym_nodes[5]}:8002/health" > /dev/null 2>&1; then
        echo "  policy-decode-1 ready."
        POLICY_DECODE_1_READY=1
        break
    fi
    if [ -n "${POLICY_DECODE_1_PID:-}" ] && ! kill -0 $POLICY_DECODE_1_PID 2>/dev/null; then
        echo "  policy-decode-1 died during startup."
        exit 1
    fi
    sleep 5
done
if [ $POLICY_DECODE_1_READY -eq 0 ]; then
    echo "ERROR: policy-decode-1 did not become healthy after 12 attempts."
    exit 1
fi


# Wait for policy-decode-2 (try multiple health endpoints)
echo "Waiting for policy-decode-2 at http://${gym_nodes[6]}:8002..."
POLICY_DECODE_2_READY=0
for _i in $(seq 1 12); do
    if curl -sf "http://${gym_nodes[6]}:8002/health" > /dev/null 2>&1; then
        echo "  policy-decode-2 ready."
        POLICY_DECODE_2_READY=1
        break
    fi
    if [ -n "${POLICY_DECODE_2_PID:-}" ] && ! kill -0 $POLICY_DECODE_2_PID 2>/dev/null; then
        echo "  policy-decode-2 died during startup."
        exit 1
    fi
    sleep 5
done
if [ $POLICY_DECODE_2_READY -eq 0 ]; then
    echo "ERROR: policy-decode-2 did not become healthy after 12 attempts."
    exit 1
fi


# Wait for policy-decode-3 (try multiple health endpoints)
echo "Waiting for policy-decode-3 at http://${gym_nodes[7]}:8002..."
POLICY_DECODE_3_READY=0
for _i in $(seq 1 12); do
    if curl -sf "http://${gym_nodes[7]}:8002/health" > /dev/null 2>&1; then
        echo "  policy-decode-3 ready."
        POLICY_DECODE_3_READY=1
        break
    fi
    if [ -n "${POLICY_DECODE_3_PID:-}" ] && ! kill -0 $POLICY_DECODE_3_PID 2>/dev/null; then
        echo "  policy-decode-3 died during startup."
        exit 1
    fi
    sleep 5
done
if [ $POLICY_DECODE_3_READY -eq 0 ]; then
    echo "ERROR: policy-decode-3 did not become healthy after 12 attempts."
    exit 1
fi


# Wait for policy-decode-4 (try multiple health endpoints)
echo "Waiting for policy-decode-4 at http://${gym_nodes[8]}:8002..."
POLICY_DECODE_4_READY=0
for _i in $(seq 1 12); do
    if curl -sf "http://${gym_nodes[8]}:8002/health" > /dev/null 2>&1; then
        echo "  policy-decode-4 ready."
        POLICY_DECODE_4_READY=1
        break
    fi
    if [ -n "${POLICY_DECODE_4_PID:-}" ] && ! kill -0 $POLICY_DECODE_4_PID 2>/dev/null; then
        echo "  policy-decode-4 died during startup."
        exit 1
    fi
    sleep 5
done
if [ $POLICY_DECODE_4_READY -eq 0 ]; then
    echo "ERROR: policy-decode-4 did not become healthy after 12 attempts."
    exit 1
fi


# Wait for policy-decode-5 (try multiple health endpoints)
echo "Waiting for policy-decode-5 at http://${gym_nodes[9]}:8002..."
POLICY_DECODE_5_READY=0
for _i in $(seq 1 12); do
    if curl -sf "http://${gym_nodes[9]}:8002/health" > /dev/null 2>&1; then
        echo "  policy-decode-5 ready."
        POLICY_DECODE_5_READY=1
        break
    fi
    if [ -n "${POLICY_DECODE_5_PID:-}" ] && ! kill -0 $POLICY_DECODE_5_PID 2>/dev/null; then
        echo "  policy-decode-5 died during startup."
        exit 1
    fi
    sleep 5
done
if [ $POLICY_DECODE_5_READY -eq 0 ]; then
    echo "ERROR: policy-decode-5 did not become healthy after 12 attempts."
    exit 1
fi


# Wait for policy (try multiple health endpoints)
echo "Waiting for policy at http://localhost:8000..."
POLICY_READY=0
for _i in $(seq 1 12); do
    if curl -sf "http://localhost:8000/health" > /dev/null 2>&1; then
        echo "  policy ready."
        POLICY_READY=1
        break
    fi
    if [ -n "${POLICY_PID:-}" ] && ! kill -0 $POLICY_PID 2>/dev/null; then
        echo "  policy died during startup."
        exit 1
    fi
    sleep 5
done
if [ $POLICY_READY -eq 0 ]; then
    echo "ERROR: policy did not become healthy after 12 attempts."
    exit 1
fi




GYM_CMD=(
    gym eval run
    +output_jsonl_fpath=/jobs/swebench_pro/artifacts/rollouts.jsonl
    --model-type openai_model
    +observability_enabled=True
    +policy_model.responses_api_models.openai_model.openai_base_url=http://localhost:8000/v1
    +policy_model.responses_api_models.openai_model.openai_model=super35
    +policy_model.responses_api_models.openai_model.openai_api_key=dummy
    +policy_base_url=http://localhost:8000/v1
    +policy_model_name=super35
    +policy_api_key=dummy
    +model_call_capture_dir=/jobs/swebench_pro/model-calls
    +require_complete=True
)
if [ "${_gym_resubmit:-${GYM_RESUBMIT:-}}" = 1 ]; then if [ "${_gym_keep_budget:-${GYM_RESUBMIT_KEEP_BUDGET:-}}" = 1 ]; then GYM_CMD+=(++resume_from_cache=True); else GYM_CMD+=(++resubmit=True ++resume_from_cache=True); fi; fi
env NEMO_GYM_OTEL_ENABLED=1 NEMO_GYM_OTEL_RUN_ID=jobs NEMO_GYM_OTEL_SPAN_GROUPS=default,verify NEMO_GYM_OTEL_LOGS_ENABLED=1 OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf NEMO_GYM_BENCH_DIR=/jobs/swebench_pro srun --overlap --no-container-mount-home --nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1 --container-mounts=/jobs/swebench_pro:/jobs/swebench_pro --account=acct --container-image=img --output=logs/driver-$SLURM_JOB_ID.log "${GYM_CMD[@]}" &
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
        kill -0 $POLICY_PREFILL_0_PID 2>/dev/null || { _gym_service_exited policy-prefill-0 $POLICY_PREFILL_0_PID; return; }
        kill -0 $POLICY_PREFILL_1_PID 2>/dev/null || { _gym_service_exited policy-prefill-1 $POLICY_PREFILL_1_PID; return; }
        kill -0 $POLICY_PREFILL_2_PID 2>/dev/null || { _gym_service_exited policy-prefill-2 $POLICY_PREFILL_2_PID; return; }
        kill -0 $POLICY_PREFILL_3_PID 2>/dev/null || { _gym_service_exited policy-prefill-3 $POLICY_PREFILL_3_PID; return; }
        kill -0 $POLICY_DECODE_0_PID 2>/dev/null || { _gym_service_exited policy-decode-0 $POLICY_DECODE_0_PID; return; }
        kill -0 $POLICY_DECODE_1_PID 2>/dev/null || { _gym_service_exited policy-decode-1 $POLICY_DECODE_1_PID; return; }
        kill -0 $POLICY_DECODE_2_PID 2>/dev/null || { _gym_service_exited policy-decode-2 $POLICY_DECODE_2_PID; return; }
        kill -0 $POLICY_DECODE_3_PID 2>/dev/null || { _gym_service_exited policy-decode-3 $POLICY_DECODE_3_PID; return; }
        kill -0 $POLICY_DECODE_4_PID 2>/dev/null || { _gym_service_exited policy-decode-4 $POLICY_DECODE_4_PID; return; }
        kill -0 $POLICY_DECODE_5_PID 2>/dev/null || { _gym_service_exited policy-decode-5 $POLICY_DECODE_5_PID; return; }
        kill -0 $POLICY_PID 2>/dev/null || { _gym_service_exited policy $POLICY_PID; return; }
        sleep 5
    done
    wait "$_gym_driver_pid"
}
_gym_run_driver
DRIVER_RC=$?
sleep 20
pkill -TERM -u "$USER" -f -- '^/tmp/gym\-otel\-'"$SLURM_JOB_ID"'\.[^/]+/otelcol\-contrib --config /jobs/swebench_pro/otel/collector\.yaml' || true
for _i in $(seq 1 120); do kill -0 $OTEL_COLLECTOR_PID 2>/dev/null || break; sleep 1; done
kill -TERM $OTEL_COLLECTOR_PID 2>/dev/null || true
exit $DRIVER_RC
