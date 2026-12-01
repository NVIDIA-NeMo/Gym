#!/bin/bash
#SBATCH --job-name=gym-gpqa
#SBATCH --account=myaccount
#SBATCH --time=01:00:00
#SBATCH --chdir=/jobs/gpqa
#SBATCH --partition=batch
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8

# Plan (node indexes of the allocation):
#   pool compute: nodes 0-3
#   vllm_model: nodes 0-3  gpus all  ports port=8000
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
export GYM_SERVICE_VLLM_MODEL_HOST="${gym_nodes[0]}"
export GYM_SERVICE_VLLM_MODEL_PORT=8000
export GYM_OTEL_COLLECTOR_HOST="${gym_nodes[0]}"
echo "[gym] topology"
echo "[gym]   pool compute: nodes ${gym_nodes[0]} ${gym_nodes[1]} ${gym_nodes[2]} ${gym_nodes[3]}"
echo "[gym]   vllm_model: nodes ${gym_nodes[0]} ${gym_nodes[1]} ${gym_nodes[2]} ${gym_nodes[3]}  gpus all  ports port=8000"
echo "[gym]   driver: nodes ${gym_nodes[0]}"
echo "[gym]   otel_collector: nodes ${gym_nodes[0]}"
export GYM_POOL_COMPUTE_NODES="$(IFS=,; echo "${gym_nodes[*]:0:4}")"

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
    env OTEL_TOKEN=${OTEL_TOKEN} SLURM_JOB_ID=${SLURM_JOB_ID} GYM_NODE_1=${GYM_NODE_1} GYM_NODE_2=${GYM_NODE_2} GYM_NODE_3=${GYM_NODE_3} srun --overlap --nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1 --account=myaccount --output=logs/otel_collector-$SLURM_JOB_ID.log sh -c 'src=$(command -v otelcol-contrib) || { echo "OTel collector binary not found: "otelcol-contrib >&2; exit 127; }; dir=$(mktemp -d "/tmp/gym-otel-$SLURM_JOB_ID.XXXXXX") && cp "$src" "$dir"/otelcol-contrib || exit 1; export GYM_OTEL_LOCAL_DIR="$dir"; trap "kill -TERM \$pid 2>/dev/null" TERM INT; "$dir"/otelcol-contrib --config /jobs/gpqa/otel/collector.yaml & pid=$!; wait $pid; rc=$?; while kill -0 $pid 2>/dev/null; do wait $pid; rc=$?; done; trap "" TERM INT; for s in metrics traces logs; do if [ -e "$dir/$s.jsonl" ]; then cat "$dir/$s.jsonl" >> /jobs/gpqa/otel/"$s.jsonl" && rm -f "$dir/$s.jsonl"; fi; done; rm -f "$dir"/otelcol-contrib; rmdir "$dir" 2>/dev/null; exit $rc' &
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
srun --overlap --nodes=4 --ntasks=4 --no-container-mount-home --container-mounts=/lustre/datasets:/data --container-image=vllm/vllm-openai:v0.9.0 --kill-on-bad-exit=1 --wait=1 --account=myaccount --output=logs/vllm_model-$SLURM_JOB_ID.log bash -lc '
    export RAY_SYMMETRIC_RUN_CLUSTER_WAIT_TIMEOUT=600
    export RAY_SERVE_QUEUE_LENGTH_RESPONSE_DEADLINE_S=1.0
    export RAY_SERVE_PROXY_PREFER_LOCAL_NODE_ROUTING=0
    command -v ray >/dev/null 2>&1 || pip install -q "ray[default,serve]==2.59.0"
    head_ip=$(getent hosts "${GYM_SERVICE_VLLM_MODEL_HOST:-}" | cut -d" " -f1)
    if [ -n "$head_ip" ]; then export RAY_HEAD_NODE_IP="$head_ip:6379"; fi
    if [ "${SLURM_NODEID:-0}" != "0" ]; then
        echo "Waiting up to ${RAY_SYMMETRIC_RUN_CLUSTER_WAIT_TIMEOUT}s for the Ray head at $RAY_HEAD_NODE_IP..."
        deadline=$((SECONDS + RAY_SYMMETRIC_RUN_CLUSTER_WAIT_TIMEOUT))
        until (: >"/dev/tcp/${RAY_HEAD_NODE_IP%:*}/${RAY_HEAD_NODE_IP##*:}") 2>/dev/null; do
            if [ "$SECONDS" -ge "$deadline" ]; then
                echo "ERROR: timed out waiting for the Ray head at $RAY_HEAD_NODE_IP." >&2
                exit 1
            fi
            sleep 1
        done
    fi
    if ray symmetric-run --help >/dev/null 2>&1; then
        ray symmetric-run \
            --address "$RAY_HEAD_NODE_IP" \
            --min-nodes 4 \
            --num-cpus=${SLURM_CPUS_PER_TASK:-$SLURM_CPUS_ON_NODE} --num-gpus=${SLURM_GPUS_PER_TASK:-$SLURM_GPUS_ON_NODE} \
            -- bash -c "printf '"'"'%s'"'"' '"'"'IyBTUERYLUZpbGVDb3B5cmlnaHRUZXh0OiBDb3B5cmlnaHQgKGMpIDIwMjYgTlZJRElBIENPUlBPUkFUSU9OICYgQUZGSUxJQVRFUy4gQWxsIHJpZ2h0cyByZXNlcnZlZC4KIyBTUERYLUxpY2Vuc2UtSWRlbnRpZmllcjogQXBhY2hlLTIuMAojCiMgTGljZW5zZWQgdW5kZXIgdGhlIEFwYWNoZSBMaWNlbnNlLCBWZXJzaW9uIDIuMCAodGhlICJMaWNlbnNlIik7CiMgeW91IG1heSBub3QgdXNlIHRoaXMgZmlsZSBleGNlcHQgaW4gY29tcGxpYW5jZSB3aXRoIHRoZSBMaWNlbnNlLgojIFlvdSBtYXkgb2J0YWluIGEgY29weSBvZiB0aGUgTGljZW5zZSBhdAojCiMgaHR0cDovL3d3dy5hcGFjaGUub3JnL2xpY2Vuc2VzL0xJQ0VOU0UtMi4wCiMKIyBVbmxlc3MgcmVxdWlyZWQgYnkgYXBwbGljYWJsZSBsYXcgb3IgYWdyZWVkIHRvIGluIHdyaXRpbmcsIHNvZnR3YXJlCiMgZGlzdHJpYnV0ZWQgdW5kZXIgdGhlIExpY2Vuc2UgaXMgZGlzdHJpYnV0ZWQgb24gYW4gIkFTIElTIiBCQVNJUywKIyBXSVRIT1VUIFdBUlJBTlRJRVMgT1IgQ09ORElUSU9OUyBPRiBBTlkgS0lORCwgZWl0aGVyIGV4cHJlc3Mgb3IgaW1wbGllZC4KIyBTZWUgdGhlIExpY2Vuc2UgZm9yIHRoZSBzcGVjaWZpYyBsYW5ndWFnZSBnb3Zlcm5pbmcgcGVybWlzc2lvbnMgYW5kCiMgbGltaXRhdGlvbnMgdW5kZXIgdGhlIExpY2Vuc2UuCgoiIiJSYXkgU2VydmUgZ2F0ZXdheSB0aGF0IGxhdW5jaGVzIG11bHRpcGxlIHZMTE0gaW5zdGFuY2VzIGFuZCByb3V0ZXMgcmVxdWVzdHMgYWNyb3NzIHRoZW0uCgpTZWxlY3RlZCBhdXRvbWF0aWNhbGx5IChzZWUgYGFwaS5lZmZlY3RpdmVfcmF5X3NlcnZlYCkgd2hlbmV2ZXIgYW4gaW5zdGFuY2UncyBUUC9QUCBmb290cHJpbnQKd291bGQgbmVlZCB0byBzcGFuIG11bHRpcGxlIFNsdXJtIG5vZGVzLCBvciB2aWEgYHVzZV9yYXlfc2VydmU6IHRydWVgLiBKb2lucyB0aGUgUmF5IGNsdXN0ZXIKYWxyZWFkeSBib290c3RyYXBwZWQgYnkgdGhlIHNiYXRjaCBzY3JpcHQgYW5kIGRlZmluZXMgb25lIFJheSBTZXJ2ZSBkZXBsb3ltZW50IHdpdGgKYG51bWJlcl9vZl9pbnN0YW5jZXNgIHJlcGxpY2FzOyBlYWNoIHJlcGxpY2EgbGF1bmNoZXMgaXRzIG93biBgdmxsbSBzZXJ2ZQotLWRpc3RyaWJ1dGVkLWV4ZWN1dG9yLWJhY2tlbmQgcmF5YCBzdWJwcm9jZXNzIGFuZCBwcm94aWVzIHJlcXVlc3RzIHRvIGl0LiBSYXkgU2VydmUncyBvd24KYG1heF9yZXBsaWNhc19wZXJfbm9kZWAgYW5kIEhUVFAgcHJveHkgaGFuZGxlIG5vZGUgcGxhY2VtZW50IGFuZCByb3V0aW5nLCByZXBsYWNpbmcgd2hhdCB1c2VkIHRvCmJlIGhhbmQtcm9sbGVkIGhlcmUuIERlbGliZXJhdGVseSBub3QgdXNpbmcgYHJheS5zZXJ2ZS5sbG1gOiBpdCBjb25mbGljdHMgd2l0aCB2TExNJ3Mgb3duClJheURpc3RyaWJ1dGVkRXhlY3V0b3Igb3ZlciBuZXN0ZWQgcGxhY2VtZW50IGdyb3VwcyAocmF5LXByb2plY3QvcmF5IzU5MDY0KS4KIiIiCgppbXBvcnQgYXJncGFyc2UKaW1wb3J0IGxvZ2dpbmcKaW1wb3J0IG9zCmltcG9ydCBzaGxleAppbXBvcnQgc29ja2V0CmltcG9ydCBzdWJwcm9jZXNzCmltcG9ydCB0aW1lCmltcG9ydCB1cmxsaWIuZXJyb3IKaW1wb3J0IHVybGxpYi5yZXF1ZXN0CgppbXBvcnQgYWlvaHR0cAppbXBvcnQgcmF5CmZyb20gZmFzdGFwaSBpbXBvcnQgRmFzdEFQSSwgUmVxdWVzdCwgUmVzcG9uc2UKZnJvbSByYXkgaW1wb3J0IHNlcnZlCgoKbG9nZ2VyID0gbG9nZ2luZy5nZXRMb2dnZXIoX19uYW1lX18pCgpIRUFMVEhfUEFUSCA9ICIvaGVhbHRoIgpIRUFMVEhfUE9MTF9JTlRFUlZBTF9TID0gNS4wCkhFQUxUSF9USU1FT1VUX1MgPSA5MDAuMAojIEVhY2ggcmVwbGljYSBvbmx5IHByb3hpZXMgdG8gaXRzIG93biB2TExNLCB3aGljaCBiYXRjaGVzIGFuZCBxdWV1ZXMgaXRzZWxmLiBSYXkgU2VydmUncwojIGRlZmF1bHQgb2YgNSBpbi1mbGlnaHQgcmVxdWVzdHMgcGVyIHJlcGxpY2Egd291bGQgY2FwIGV2ZXJ5IGluc3RhbmNlIGF0IDUgY29uY3VycmVudCByZXF1ZXN0cy4KTUFYX09OR09JTkdfUkVRVUVTVFNfUEVSX0lOU1RBTkNFID0gNjU1MzYKIyBhaW9odHRwJ3MgZGVmYXVsdCAzMDAgcyB0b3RhbCB0aW1lb3V0IHdvdWxkIGN1dCBvZmYgbG9uZyBnZW5lcmF0aW9ucyB3aXRoIGEgNTAwOyB2TExNCiMgYm91bmRzIGVhY2ggcmVxdWVzdCBpdHNlbGYsIHNvIHRoZSBwcm94eSBhZGRzIG5vIGxpbWl0IG9mIGl0cyBvd24uClBST1hZX1RJTUVPVVQgPSBhaW9odHRwLkNsaWVudFRpbWVvdXQodG90YWw9Tm9uZSkKIyBUaGUgam9iJ3MgY29sbGVjdG9yIHBvcnQgdmFyaWFibGUsIGFzIGV4ZWN1dG9ycy9vdGVsLnB5IG5hbWVzIGl0OiB0aGlzIGZpbGUgcnVucyBpbiB0aGUgbW9kZWwgY29udGFpbmVyLCB3aXRob3V0IEd5bS4KQ09MTEVDVE9SX0hUVFBfUE9SVF9FTlYgPSAiR1lNX09URUxfSFRUUF9QT1JUIgoKCmRlZiBwYXJzZV9hcmdzKGFyZ3Y6IGxpc3Rbc3RyXSB8IE5vbmUgPSBOb25lKSAtPiBhcmdwYXJzZS5OYW1lc3BhY2U6CiAgICBwYXJzZXIgPSBhcmdwYXJzZS5Bcmd1bWVudFBhcnNlcihkZXNjcmlwdGlvbj1fX2RvY19fKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1tb2RlbCIsIHJlcXVpcmVkPVRydWUpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLXBvcnQiLCB0eXBlPWludCwgcmVxdWlyZWQ9VHJ1ZSwgaGVscD0iUG9ydCB0aGUgZ2F0ZXdheSBpdHNlbGYgbGlzdGVucyBvbi4iKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS10ZW5zb3ItcGFyYWxsZWwtc2l6ZSIsIHR5cGU9aW50LCBkZWZhdWx0PTEpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLXBpcGVsaW5lLXBhcmFsbGVsLXNpemUiLCB0eXBlPWludCwgZGVmYXVsdD0xKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1udW1iZXItb2YtaW5zdGFuY2VzIiwgdHlwZT1pbnQsIGRlZmF1bHQ9MSkKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoCiAgICAgICAgIi0tZ3B1cy1wZXItbm9kZSIsCiAgICAgICAgdHlwZT1pbnQsCiAgICAgICAgZGVmYXVsdD1Ob25lLAogICAgICAgIGhlbHA9IlVzZWQgdG8gY29tcHV0ZSBtYXhfcmVwbGljYXNfcGVyX25vZGU7IHdpdGhvdXQgaXQgU2VydmUgcGFja3MgcmVwbGljYXMgZnJlZWx5LiIsCiAgICApCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLXRydXN0LXJlbW90ZS1jb2RlIiwgYWN0aW9uPSJzdG9yZV90cnVlIikKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tc2VydmVkLW1vZGVsLW5hbWUiLCBkZWZhdWx0PU5vbmUpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLWV4dHJhLWFyZ3MiLCBkZWZhdWx0PSIiLCBoZWxwPSJSYXcgZXh0cmEgZmxhZ3MgYXBwZW5kZWQgdmVyYmF0aW0gdG8gYHZsbG0gc2VydmVgLiIpCiAgICBhcmdzID0gcGFyc2VyLnBhcnNlX2FyZ3MoYXJndikKICAgICMgVGhlIHRyYWNlcyBmbGFnIG5hbWVzIHRoZSBqb2IncyBjb2xsZWN0b3IgcG9ydCBhcyBhIHNoZWxsIHZhcmlhYmxlLCB3aGljaCByZWFjaGVzIHRoZSBnYXRld2F5IHVuZXhwYW5kZWQuIE9ubHkKICAgICMgdGhhdCB2YXJpYWJsZSBpcyByZXBsYWNlZCwgaGVyZSBpbiB0aGUgcHJvY2VzcyBqb2Iuc2ggc3RhcnRlZDogZXZlcnkgb3RoZXIgZmxhZyByZWFjaGVzIGB2bGxtIHNlcnZlYCBhcyB3cml0dGVuLgogICAgcG9ydCA9IG9zLmVudmlyb24uZ2V0KENPTExFQ1RPUl9IVFRQX1BPUlRfRU5WKQogICAgaWYgcG9ydDoKICAgICAgICBhcmdzLmV4dHJhX2FyZ3MgPSBhcmdzLmV4dHJhX2FyZ3MucmVwbGFjZShmIiR7e3tDT0xMRUNUT1JfSFRUUF9QT1JUX0VOVn19fSIsIHBvcnQpCiAgICByZXR1cm4gYXJncwoKCmRlZiBmcmVlX2xvY2FsX3BvcnQoKSAtPiBpbnQ6CiAgICAiIiJBbiBPUy1hc3NpZ25lZCBmcmVlIFRDUCBwb3J0IG9uIHRoaXMgbm9kZSwgc2luY2UgY29sb2NhdGVkIHJlcGxpY2FzIGNhbid0IHNoYXJlIGEgZml4ZWQgb25lLiIiIgogICAgd2l0aCBzb2NrZXQuc29ja2V0KHNvY2tldC5BRl9JTkVULCBzb2NrZXQuU09DS19TVFJFQU0pIGFzIHNvY2s6CiAgICAgICAgc29jay5iaW5kKCgiIiwgMCkpCiAgICAgICAgcmV0dXJuIHNvY2suZ2V0c29ja25hbWUoKVsxXQoKCmRlZiBtYXhfcmVwbGljYXNfcGVyX25vZGUoCiAgICB0ZW5zb3JfcGFyYWxsZWxfc2l6ZTogaW50LCBwaXBlbGluZV9wYXJhbGxlbF9zaXplOiBpbnQsIGdwdXNfcGVyX25vZGU6IGludCB8IE5vbmUKKSAtPiBpbnQgfCBOb25lOgogICAgIiIiSG93IG1hbnkgaW5zdGFuY2UgZHJpdmVycyBtYXkgc2hhcmUgb25lIHBoeXNpY2FsIG5vZGUncyBHUFUgY2FwYWNpdHk7IE5vbmUgaWYgdW5rbm93bi4iIiIKICAgIGlmIG5vdCBncHVzX3Blcl9ub2RlOgogICAgICAgIHJldHVybiBOb25lCiAgICB0cF9wcCA9IHRlbnNvcl9wYXJhbGxlbF9zaXplICogcGlwZWxpbmVfcGFyYWxsZWxfc2l6ZQogICAgcmV0dXJuIG1heCgxLCBncHVzX3Blcl9ub2RlIC8vIHRwX3BwKQoKCmRlZiBkZXBsb3ltZW50X29wdGlvbnMoYXJnczogYXJncGFyc2UuTmFtZXNwYWNlKSAtPiBkaWN0OgogICAgIiIiUmF5IFNlcnZlIG9wdGlvbnMgZm9yIHRoZSBWTExNSW5zdGFuY2UgZGVwbG95bWVudC4iIiIKICAgIHJldHVybiB7CiAgICAgICAgIm51bV9yZXBsaWNhcyI6IGFyZ3MubnVtYmVyX29mX2luc3RhbmNlcywKICAgICAgICAibWF4X3JlcGxpY2FzX3Blcl9ub2RlIjogbWF4X3JlcGxpY2FzX3Blcl9ub2RlKAogICAgICAgICAgICBhcmdzLnRlbnNvcl9wYXJhbGxlbF9zaXplLCBhcmdzLnBpcGVsaW5lX3BhcmFsbGVsX3NpemUsIGFyZ3MuZ3B1c19wZXJfbm9kZQogICAgICAgICksCiAgICAgICAgIm1heF9vbmdvaW5nX3JlcXVlc3RzIjogTUFYX09OR09JTkdfUkVRVUVTVFNfUEVSX0lOU1RBTkNFLAogICAgfQoKCmRlZiBidWlsZF9pbnN0YW5jZV9jb21tYW5kKAogICAgbW9kZWw6IHN0ciwKICAgIHRlbnNvcl9wYXJhbGxlbF9zaXplOiBpbnQsCiAgICBwaXBlbGluZV9wYXJhbGxlbF9zaXplOiBpbnQsCiAgICB0cnVzdF9yZW1vdGVfY29kZTogYm9vbCwKICAgIHBvcnQ6IGludCwKICAgIHNlcnZlZF9tb2RlbF9uYW1lOiBzdHIgfCBOb25lID0gTm9uZSwKICAgIGV4dHJhX2FyZ3M6IHN0ciA9ICIiLAopIC0+IGxpc3Rbc3RyXToKICAgICIiIlRoZSBgdmxsbSBzZXJ2ZWAgY29tbWFuZCBlYWNoIHJlcGxpY2EgcnVucyBmb3IgaXRzIG93biBpbnN0YW5jZS4iIiIKICAgIGNtZCA9IFsKICAgICAgICAidmxsbSIsCiAgICAgICAgInNlcnZlIiwKICAgICAgICBtb2RlbCwKICAgICAgICAiLS1wb3J0IiwKICAgICAgICBzdHIocG9ydCksCiAgICAgICAgIi0tdGVuc29yLXBhcmFsbGVsLXNpemUiLAogICAgICAgIHN0cih0ZW5zb3JfcGFyYWxsZWxfc2l6ZSksCiAgICAgICAgIi0tZGlzdHJpYnV0ZWQtZXhlY3V0b3ItYmFja2VuZCIsCiAgICAgICAgInJheSIsCiAgICBdCiAgICBpZiBzZXJ2ZWRfbW9kZWxfbmFtZToKICAgICAgICBjbWQgKz0gWyItLXNlcnZlZC1tb2RlbC1uYW1lIiwgc2VydmVkX21vZGVsX25hbWVdCiAgICBpZiBwaXBlbGluZV9wYXJhbGxlbF9zaXplID4gMToKICAgICAgICBjbWQgKz0gWyItLXBpcGVsaW5lLXBhcmFsbGVsLXNpemUiLCBzdHIocGlwZWxpbmVfcGFyYWxsZWxfc2l6ZSldCiAgICBpZiB0cnVzdF9yZW1vdGVfY29kZToKICAgICAgICBjbWQuYXBwZW5kKCItLXRydXN0LXJlbW90ZS1jb2RlIikKICAgIGlmIGV4dHJhX2FyZ3M6CiAgICAgICAgY21kICs9IHNobGV4LnNwbGl0KGV4dHJhX2FyZ3MpCiAgICByZXR1cm4gY21kCgoKYXBwID0gRmFzdEFQSSgpCgoKQHNlcnZlLmRlcGxveW1lbnQKQHNlcnZlLmluZ3Jlc3MoYXBwKQpjbGFzcyBWTExNSW5zdGFuY2U6CiAgICAiIiJPbmUgUmF5IFNlcnZlIHJlcGxpY2EgPSBvbmUgdkxMTSBpbnN0YW5jZSwgcHJveHlpbmcgZXZlcnkgcmVxdWVzdCB0byBpdHMgb3duIHN1YnByb2Nlc3MuIiIiCgogICAgZGVmIF9faW5pdF9fKAogICAgICAgIHNlbGYsCiAgICAgICAgbW9kZWw6IHN0ciwKICAgICAgICB0ZW5zb3JfcGFyYWxsZWxfc2l6ZTogaW50LAogICAgICAgIHBpcGVsaW5lX3BhcmFsbGVsX3NpemU6IGludCwKICAgICAgICB0cnVzdF9yZW1vdGVfY29kZTogYm9vbCwKICAgICAgICBzZXJ2ZWRfbW9kZWxfbmFtZTogc3RyIHwgTm9uZSA9IE5vbmUsCiAgICAgICAgZXh0cmFfYXJnczogc3RyID0gIiIsCiAgICApIC0+IE5vbmU6CiAgICAgICAgcG9ydCA9IGZyZWVfbG9jYWxfcG9ydCgpCiAgICAgICAgc2VsZi5fYmFzZV91cmwgPSBmImh0dHA6Ly9sb2NhbGhvc3Q6e3BvcnR9IgogICAgICAgIGNtZCA9IGJ1aWxkX2luc3RhbmNlX2NvbW1hbmQoCiAgICAgICAgICAgIG1vZGVsLCB0ZW5zb3JfcGFyYWxsZWxfc2l6ZSwgcGlwZWxpbmVfcGFyYWxsZWxfc2l6ZSwgdHJ1c3RfcmVtb3RlX2NvZGUsIHBvcnQsIHNlcnZlZF9tb2RlbF9uYW1lLCBleHRyYV9hcmdzCiAgICAgICAgKQogICAgICAgICMgUkFZX0FERFJFU1MgbWFrZXMgdkxMTSdzIG93biBSYXkgZXhlY3V0b3Igam9pbiB0aGlzIGNsdXN0ZXIgaW5zdGVhZCBvZiBzdGFydGluZyBpdHMgb3duLgogICAgICAgIGVudiA9IHsqKm9zLmVudmlyb24sICJSQVlfQUREUkVTUyI6IHJheS5nZXRfcnVudGltZV9jb250ZXh0KCkuZ2NzX2FkZHJlc3N9CiAgICAgICAgc2VsZi5fcHJvYyA9IHN1YnByb2Nlc3MuUG9wZW4oY21kLCBlbnY9ZW52KQogICAgICAgICMgbGltaXQ9MCBsaWZ0cyBhaW9odHRwJ3MgZGVmYXVsdCAxMDAtY29ubmVjdGlvbiBjYXA7IG1heF9vbmdvaW5nX3JlcXVlc3RzIGFscmVhZHkgYm91bmRzIGluLWZsaWdodCByZXF1ZXN0cy4KICAgICAgICBzZWxmLl9zZXNzaW9uID0gYWlvaHR0cC5DbGllbnRTZXNzaW9uKHRpbWVvdXQ9UFJPWFlfVElNRU9VVCwgY29ubmVjdG9yPWFpb2h0dHAuVENQQ29ubmVjdG9yKGxpbWl0PTApKQogICAgICAgIHNlbGYuX3dhaXRfdW50aWxfaGVhbHRoeSgpCgogICAgZGVmIF93YWl0X3VudGlsX2hlYWx0aHkoc2VsZikgLT4gTm9uZToKICAgICAgICAjIEJsb2NraW5nIGlzIGRlbGliZXJhdGU6IFNlcnZlIHdvbid0IHJvdXRlIHRyYWZmaWMgdG8gYSByZXBsaWNhIHVudGlsIF9faW5pdF9fIHJldHVybnMuCiAgICAgICAgZGVhZGxpbmUgPSB0aW1lLm1vbm90b25pYygpICsgSEVBTFRIX1RJTUVPVVRfUwogICAgICAgIHdoaWxlIFRydWU6CiAgICAgICAgICAgIGlmIHNlbGYuX3Byb2MucG9sbCgpIGlzIG5vdCBOb25lOgogICAgICAgICAgICAgICAgcmFpc2UgUnVudGltZUVycm9yKGYidkxMTSBpbnN0YW5jZSBleGl0ZWQgZWFybHkgd2l0aCBjb2RlIHtzZWxmLl9wcm9jLnJldHVybmNvZGV9IikKICAgICAgICAgICAgdHJ5OgogICAgICAgICAgICAgICAgd2l0aCB1cmxsaWIucmVxdWVzdC51cmxvcGVuKGYie3NlbGYuX2Jhc2VfdXJsfXtIRUFMVEhfUEFUSH0iLCB0aW1lb3V0PTUpIGFzIHJlc3A6CiAgICAgICAgICAgICAgICAgICAgaWYgcmVzcC5zdGF0dXMgPT0gMjAwOgogICAgICAgICAgICAgICAgICAgICAgICBsb2dnZXIuaW5mbygidkxMTSBpbnN0YW5jZSAoJXMpIGlzIGhlYWx0aHkuIiwgc2VsZi5fYmFzZV91cmwpCiAgICAgICAgICAgICAgICAgICAgICAgIHJldHVybgogICAgICAgICAgICBleGNlcHQgKHVybGxpYi5lcnJvci5VUkxFcnJvciwgVGltZW91dEVycm9yKToKICAgICAgICAgICAgICAgIHBhc3MKICAgICAgICAgICAgaWYgdGltZS5tb25vdG9uaWMoKSA+IGRlYWRsaW5lOgogICAgICAgICAgICAgICAgcmFpc2UgVGltZW91dEVycm9yKGYidkxMTSBpbnN0YW5jZSAoe3NlbGYuX2Jhc2VfdXJsfSkgZGlkIG5vdCBiZWNvbWUgaGVhbHRoeSBpbiB0aW1lIikKICAgICAgICAgICAgdGltZS5zbGVlcChIRUFMVEhfUE9MTF9JTlRFUlZBTF9TKQoKICAgIGRlZiBjaGVja19oZWFsdGgoc2VsZikgLT4gTm9uZToKICAgICAgICAjIFJhaXNpbmcgaGVyZSBtYXJrcyB0aGlzIHJlcGxpY2EgdW5oZWFsdGh5IGlmIHRoZSB2TExNIHN1YnByb2Nlc3MgaGFzIGRpZWQuCiAgICAgICAgaWYgc2VsZi5fcHJvYy5wb2xsKCkgaXMgbm90IE5vbmU6CiAgICAgICAgICAgIHJhaXNlIFJ1bnRpbWVFcnJvcihmInZMTE0gaW5zdGFuY2UgKHtzZWxmLl9iYXNlX3VybH0pIGV4aXRlZCB3aXRoIGNvZGUge3NlbGYuX3Byb2MucmV0dXJuY29kZX0iKQoKICAgIEBhcHAuZ2V0KEhFQUxUSF9QQVRIKQogICAgYXN5bmMgZGVmIGhlYWx0aChzZWxmKSAtPiBSZXNwb25zZToKICAgICAgICByZXR1cm4gUmVzcG9uc2Uoc3RhdHVzX2NvZGU9MjAwKQoKICAgIEBhcHAuYXBpX3JvdXRlKCIve3BhdGg6cGF0aH0iLCBtZXRob2RzPVsiR0VUIiwgIlBPU1QiXSkKICAgIGFzeW5jIGRlZiBwcm94eShzZWxmLCByZXF1ZXN0OiBSZXF1ZXN0LCBwYXRoOiBzdHIpIC0+IFJlc3BvbnNlOgogICAgICAgIGJvZHkgPSBhd2FpdCByZXF1ZXN0LmJvZHkoKQogICAgICAgIGZvcndhcmRfaGVhZGVycyA9IHtrOiB2IGZvciBrLCB2IGluIHJlcXVlc3QuaGVhZGVycy5pdGVtcygpIGlmIGsubG93ZXIoKSBub3QgaW4gKCJob3N0IiwgImNvbnRlbnQtbGVuZ3RoIil9CiAgICAgICAgYXN5bmMgd2l0aCBzZWxmLl9zZXNzaW9uLnJlcXVlc3QoCiAgICAgICAgICAgIHJlcXVlc3QubWV0aG9kLAogICAgICAgICAgICBmIntzZWxmLl9iYXNlX3VybH0ve3BhdGh9IiwKICAgICAgICAgICAgcGFyYW1zPXJlcXVlc3QucXVlcnlfcGFyYW1zLAogICAgICAgICAgICBkYXRhPWJvZHksCiAgICAgICAgICAgIGhlYWRlcnM9Zm9yd2FyZF9oZWFkZXJzLAogICAgICAgICkgYXMgcmVzcDoKICAgICAgICAgICAgY29udGVudCA9IGF3YWl0IHJlc3AucmVhZCgpCiAgICAgICAgICAgIHJlc3BvbnNlX2hlYWRlcnMgPSB7azogdiBmb3IgaywgdiBpbiByZXNwLmhlYWRlcnMuaXRlbXMoKSBpZiBrLmxvd2VyKCkgIT0gImNvbnRlbnQtbGVuZ3RoIn0KICAgICAgICAgICAgcmV0dXJuIFJlc3BvbnNlKGNvbnRlbnQ9Y29udGVudCwgc3RhdHVzX2NvZGU9cmVzcC5zdGF0dXMsIGhlYWRlcnM9cmVzcG9uc2VfaGVhZGVycykKCgpkZWYgbWFpbihhcmd2OiBsaXN0W3N0cl0gfCBOb25lID0gTm9uZSkgLT4gTm9uZToKICAgIGFyZ3MgPSBwYXJzZV9hcmdzKGFyZ3YpCgogICAgIyBDb3ZlcnMgdGhlIHNpbmdsZS1ub2RlIHBhdGg7IHRoZSBtdWx0aS1ub2RlIHBhdGggZXhwb3J0cyB0aGlzIGJlZm9yZSBgcmF5IHN0YXJ0YCBydW5zLgogICAgb3MuZW52aXJvbi5zZXRkZWZhdWx0KCJSQVlfU0VSVkVfUVVFVUVfTEVOR1RIX1JFU1BPTlNFX0RFQURMSU5FX1MiLCAiMS4wIikKICAgIG9zLmVudmlyb24uc2V0ZGVmYXVsdCgiUkFZX1NFUlZFX1BST1hZX1BSRUZFUl9MT0NBTF9OT0RFX1JPVVRJTkciLCAiMCIpCiAgICB0cnk6CiAgICAgICAgcmF5LmluaXQoYWRkcmVzcz0iYXV0byIpCiAgICBleGNlcHQgQ29ubmVjdGlvbkVycm9yOgogICAgICAgICMgTm8gZXhpc3RpbmcgY2x1c3RlciB0byBqb2luIC0gc3RhcnQgYSBsb2NhbCBvbmUuCiAgICAgICAgcmF5LmluaXQoKQoKICAgIGRlcGxveW1lbnQgPSBWTExNSW5zdGFuY2Uub3B0aW9ucygqKmRlcGxveW1lbnRfb3B0aW9ucyhhcmdzKSkuYmluZCgKICAgICAgICBtb2RlbD1hcmdzLm1vZGVsLAogICAgICAgIHRlbnNvcl9wYXJhbGxlbF9zaXplPWFyZ3MudGVuc29yX3BhcmFsbGVsX3NpemUsCiAgICAgICAgcGlwZWxpbmVfcGFyYWxsZWxfc2l6ZT1hcmdzLnBpcGVsaW5lX3BhcmFsbGVsX3NpemUsCiAgICAgICAgdHJ1c3RfcmVtb3RlX2NvZGU9YXJncy50cnVzdF9yZW1vdGVfY29kZSwKICAgICAgICBzZXJ2ZWRfbW9kZWxfbmFtZT1hcmdzLnNlcnZlZF9tb2RlbF9uYW1lLAogICAgICAgIGV4dHJhX2FyZ3M9YXJncy5leHRyYV9hcmdzLAogICAgKQogICAgc2VydmUuc3RhcnQoaHR0cF9vcHRpb25zPXsiaG9zdCI6ICIwLjAuMC4wIiwgInBvcnQiOiBhcmdzLnBvcnR9KQogICAgc2VydmUucnVuKGRlcGxveW1lbnQpCgogICAgbG9nZ2VyLmluZm8oCiAgICAgICAgIlJheSBTZXJ2ZSBnYXRld2F5IHJlYWR5IG9uIHBvcnQgJWQsIHJvdXRpbmcgYWNyb3NzICVkIGluc3RhbmNlKHMpLiIsIGFyZ3MucG9ydCwgYXJncy5udW1iZXJfb2ZfaW5zdGFuY2VzCiAgICApCiAgICB3aGlsZSBUcnVlOgogICAgICAgIHRpbWUuc2xlZXAoMzYwMCkKCgppZiBfX25hbWVfXyA9PSAiX19tYWluX18iOgogICAgbWFpbigpCg=='"'"' | base64 -d > ray_serve_gateway.py && pip install --quiet aiohttp && (command -v ray >/dev/null 2>&1 || pip install -q \"ray[default,serve]==2.59.0\") && python3 ray_serve_gateway.py --model Qwen/Qwen2.5-72B-Instruct --port 8000 --tensor-parallel-size 8 --pipeline-parallel-size 2 --number-of-instances 2 --gpus-per-node 8 --trust-remote-code"
    elif [ "$SLURM_NODEID" = "0" ]; then
        ray start --head --port=6379 --num-cpus=${SLURM_CPUS_PER_TASK:-$SLURM_CPUS_ON_NODE} --num-gpus=${SLURM_GPUS_PER_TASK:-$SLURM_GPUS_ON_NODE}
        bash -c "printf '"'"'%s'"'"' '"'"'IyBTUERYLUZpbGVDb3B5cmlnaHRUZXh0OiBDb3B5cmlnaHQgKGMpIDIwMjYgTlZJRElBIENPUlBPUkFUSU9OICYgQUZGSUxJQVRFUy4gQWxsIHJpZ2h0cyByZXNlcnZlZC4KIyBTUERYLUxpY2Vuc2UtSWRlbnRpZmllcjogQXBhY2hlLTIuMAojCiMgTGljZW5zZWQgdW5kZXIgdGhlIEFwYWNoZSBMaWNlbnNlLCBWZXJzaW9uIDIuMCAodGhlICJMaWNlbnNlIik7CiMgeW91IG1heSBub3QgdXNlIHRoaXMgZmlsZSBleGNlcHQgaW4gY29tcGxpYW5jZSB3aXRoIHRoZSBMaWNlbnNlLgojIFlvdSBtYXkgb2J0YWluIGEgY29weSBvZiB0aGUgTGljZW5zZSBhdAojCiMgaHR0cDovL3d3dy5hcGFjaGUub3JnL2xpY2Vuc2VzL0xJQ0VOU0UtMi4wCiMKIyBVbmxlc3MgcmVxdWlyZWQgYnkgYXBwbGljYWJsZSBsYXcgb3IgYWdyZWVkIHRvIGluIHdyaXRpbmcsIHNvZnR3YXJlCiMgZGlzdHJpYnV0ZWQgdW5kZXIgdGhlIExpY2Vuc2UgaXMgZGlzdHJpYnV0ZWQgb24gYW4gIkFTIElTIiBCQVNJUywKIyBXSVRIT1VUIFdBUlJBTlRJRVMgT1IgQ09ORElUSU9OUyBPRiBBTlkgS0lORCwgZWl0aGVyIGV4cHJlc3Mgb3IgaW1wbGllZC4KIyBTZWUgdGhlIExpY2Vuc2UgZm9yIHRoZSBzcGVjaWZpYyBsYW5ndWFnZSBnb3Zlcm5pbmcgcGVybWlzc2lvbnMgYW5kCiMgbGltaXRhdGlvbnMgdW5kZXIgdGhlIExpY2Vuc2UuCgoiIiJSYXkgU2VydmUgZ2F0ZXdheSB0aGF0IGxhdW5jaGVzIG11bHRpcGxlIHZMTE0gaW5zdGFuY2VzIGFuZCByb3V0ZXMgcmVxdWVzdHMgYWNyb3NzIHRoZW0uCgpTZWxlY3RlZCBhdXRvbWF0aWNhbGx5IChzZWUgYGFwaS5lZmZlY3RpdmVfcmF5X3NlcnZlYCkgd2hlbmV2ZXIgYW4gaW5zdGFuY2UncyBUUC9QUCBmb290cHJpbnQKd291bGQgbmVlZCB0byBzcGFuIG11bHRpcGxlIFNsdXJtIG5vZGVzLCBvciB2aWEgYHVzZV9yYXlfc2VydmU6IHRydWVgLiBKb2lucyB0aGUgUmF5IGNsdXN0ZXIKYWxyZWFkeSBib290c3RyYXBwZWQgYnkgdGhlIHNiYXRjaCBzY3JpcHQgYW5kIGRlZmluZXMgb25lIFJheSBTZXJ2ZSBkZXBsb3ltZW50IHdpdGgKYG51bWJlcl9vZl9pbnN0YW5jZXNgIHJlcGxpY2FzOyBlYWNoIHJlcGxpY2EgbGF1bmNoZXMgaXRzIG93biBgdmxsbSBzZXJ2ZQotLWRpc3RyaWJ1dGVkLWV4ZWN1dG9yLWJhY2tlbmQgcmF5YCBzdWJwcm9jZXNzIGFuZCBwcm94aWVzIHJlcXVlc3RzIHRvIGl0LiBSYXkgU2VydmUncyBvd24KYG1heF9yZXBsaWNhc19wZXJfbm9kZWAgYW5kIEhUVFAgcHJveHkgaGFuZGxlIG5vZGUgcGxhY2VtZW50IGFuZCByb3V0aW5nLCByZXBsYWNpbmcgd2hhdCB1c2VkIHRvCmJlIGhhbmQtcm9sbGVkIGhlcmUuIERlbGliZXJhdGVseSBub3QgdXNpbmcgYHJheS5zZXJ2ZS5sbG1gOiBpdCBjb25mbGljdHMgd2l0aCB2TExNJ3Mgb3duClJheURpc3RyaWJ1dGVkRXhlY3V0b3Igb3ZlciBuZXN0ZWQgcGxhY2VtZW50IGdyb3VwcyAocmF5LXByb2plY3QvcmF5IzU5MDY0KS4KIiIiCgppbXBvcnQgYXJncGFyc2UKaW1wb3J0IGxvZ2dpbmcKaW1wb3J0IG9zCmltcG9ydCBzaGxleAppbXBvcnQgc29ja2V0CmltcG9ydCBzdWJwcm9jZXNzCmltcG9ydCB0aW1lCmltcG9ydCB1cmxsaWIuZXJyb3IKaW1wb3J0IHVybGxpYi5yZXF1ZXN0CgppbXBvcnQgYWlvaHR0cAppbXBvcnQgcmF5CmZyb20gZmFzdGFwaSBpbXBvcnQgRmFzdEFQSSwgUmVxdWVzdCwgUmVzcG9uc2UKZnJvbSByYXkgaW1wb3J0IHNlcnZlCgoKbG9nZ2VyID0gbG9nZ2luZy5nZXRMb2dnZXIoX19uYW1lX18pCgpIRUFMVEhfUEFUSCA9ICIvaGVhbHRoIgpIRUFMVEhfUE9MTF9JTlRFUlZBTF9TID0gNS4wCkhFQUxUSF9USU1FT1VUX1MgPSA5MDAuMAojIEVhY2ggcmVwbGljYSBvbmx5IHByb3hpZXMgdG8gaXRzIG93biB2TExNLCB3aGljaCBiYXRjaGVzIGFuZCBxdWV1ZXMgaXRzZWxmLiBSYXkgU2VydmUncwojIGRlZmF1bHQgb2YgNSBpbi1mbGlnaHQgcmVxdWVzdHMgcGVyIHJlcGxpY2Egd291bGQgY2FwIGV2ZXJ5IGluc3RhbmNlIGF0IDUgY29uY3VycmVudCByZXF1ZXN0cy4KTUFYX09OR09JTkdfUkVRVUVTVFNfUEVSX0lOU1RBTkNFID0gNjU1MzYKIyBhaW9odHRwJ3MgZGVmYXVsdCAzMDAgcyB0b3RhbCB0aW1lb3V0IHdvdWxkIGN1dCBvZmYgbG9uZyBnZW5lcmF0aW9ucyB3aXRoIGEgNTAwOyB2TExNCiMgYm91bmRzIGVhY2ggcmVxdWVzdCBpdHNlbGYsIHNvIHRoZSBwcm94eSBhZGRzIG5vIGxpbWl0IG9mIGl0cyBvd24uClBST1hZX1RJTUVPVVQgPSBhaW9odHRwLkNsaWVudFRpbWVvdXQodG90YWw9Tm9uZSkKIyBUaGUgam9iJ3MgY29sbGVjdG9yIHBvcnQgdmFyaWFibGUsIGFzIGV4ZWN1dG9ycy9vdGVsLnB5IG5hbWVzIGl0OiB0aGlzIGZpbGUgcnVucyBpbiB0aGUgbW9kZWwgY29udGFpbmVyLCB3aXRob3V0IEd5bS4KQ09MTEVDVE9SX0hUVFBfUE9SVF9FTlYgPSAiR1lNX09URUxfSFRUUF9QT1JUIgoKCmRlZiBwYXJzZV9hcmdzKGFyZ3Y6IGxpc3Rbc3RyXSB8IE5vbmUgPSBOb25lKSAtPiBhcmdwYXJzZS5OYW1lc3BhY2U6CiAgICBwYXJzZXIgPSBhcmdwYXJzZS5Bcmd1bWVudFBhcnNlcihkZXNjcmlwdGlvbj1fX2RvY19fKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1tb2RlbCIsIHJlcXVpcmVkPVRydWUpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLXBvcnQiLCB0eXBlPWludCwgcmVxdWlyZWQ9VHJ1ZSwgaGVscD0iUG9ydCB0aGUgZ2F0ZXdheSBpdHNlbGYgbGlzdGVucyBvbi4iKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS10ZW5zb3ItcGFyYWxsZWwtc2l6ZSIsIHR5cGU9aW50LCBkZWZhdWx0PTEpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLXBpcGVsaW5lLXBhcmFsbGVsLXNpemUiLCB0eXBlPWludCwgZGVmYXVsdD0xKQogICAgcGFyc2VyLmFkZF9hcmd1bWVudCgiLS1udW1iZXItb2YtaW5zdGFuY2VzIiwgdHlwZT1pbnQsIGRlZmF1bHQ9MSkKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoCiAgICAgICAgIi0tZ3B1cy1wZXItbm9kZSIsCiAgICAgICAgdHlwZT1pbnQsCiAgICAgICAgZGVmYXVsdD1Ob25lLAogICAgICAgIGhlbHA9IlVzZWQgdG8gY29tcHV0ZSBtYXhfcmVwbGljYXNfcGVyX25vZGU7IHdpdGhvdXQgaXQgU2VydmUgcGFja3MgcmVwbGljYXMgZnJlZWx5LiIsCiAgICApCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLXRydXN0LXJlbW90ZS1jb2RlIiwgYWN0aW9uPSJzdG9yZV90cnVlIikKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tc2VydmVkLW1vZGVsLW5hbWUiLCBkZWZhdWx0PU5vbmUpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLWV4dHJhLWFyZ3MiLCBkZWZhdWx0PSIiLCBoZWxwPSJSYXcgZXh0cmEgZmxhZ3MgYXBwZW5kZWQgdmVyYmF0aW0gdG8gYHZsbG0gc2VydmVgLiIpCiAgICBhcmdzID0gcGFyc2VyLnBhcnNlX2FyZ3MoYXJndikKICAgICMgVGhlIHRyYWNlcyBmbGFnIG5hbWVzIHRoZSBqb2IncyBjb2xsZWN0b3IgcG9ydCBhcyBhIHNoZWxsIHZhcmlhYmxlLCB3aGljaCByZWFjaGVzIHRoZSBnYXRld2F5IHVuZXhwYW5kZWQuIE9ubHkKICAgICMgdGhhdCB2YXJpYWJsZSBpcyByZXBsYWNlZCwgaGVyZSBpbiB0aGUgcHJvY2VzcyBqb2Iuc2ggc3RhcnRlZDogZXZlcnkgb3RoZXIgZmxhZyByZWFjaGVzIGB2bGxtIHNlcnZlYCBhcyB3cml0dGVuLgogICAgcG9ydCA9IG9zLmVudmlyb24uZ2V0KENPTExFQ1RPUl9IVFRQX1BPUlRfRU5WKQogICAgaWYgcG9ydDoKICAgICAgICBhcmdzLmV4dHJhX2FyZ3MgPSBhcmdzLmV4dHJhX2FyZ3MucmVwbGFjZShmIiR7e3tDT0xMRUNUT1JfSFRUUF9QT1JUX0VOVn19fSIsIHBvcnQpCiAgICByZXR1cm4gYXJncwoKCmRlZiBmcmVlX2xvY2FsX3BvcnQoKSAtPiBpbnQ6CiAgICAiIiJBbiBPUy1hc3NpZ25lZCBmcmVlIFRDUCBwb3J0IG9uIHRoaXMgbm9kZSwgc2luY2UgY29sb2NhdGVkIHJlcGxpY2FzIGNhbid0IHNoYXJlIGEgZml4ZWQgb25lLiIiIgogICAgd2l0aCBzb2NrZXQuc29ja2V0KHNvY2tldC5BRl9JTkVULCBzb2NrZXQuU09DS19TVFJFQU0pIGFzIHNvY2s6CiAgICAgICAgc29jay5iaW5kKCgiIiwgMCkpCiAgICAgICAgcmV0dXJuIHNvY2suZ2V0c29ja25hbWUoKVsxXQoKCmRlZiBtYXhfcmVwbGljYXNfcGVyX25vZGUoCiAgICB0ZW5zb3JfcGFyYWxsZWxfc2l6ZTogaW50LCBwaXBlbGluZV9wYXJhbGxlbF9zaXplOiBpbnQsIGdwdXNfcGVyX25vZGU6IGludCB8IE5vbmUKKSAtPiBpbnQgfCBOb25lOgogICAgIiIiSG93IG1hbnkgaW5zdGFuY2UgZHJpdmVycyBtYXkgc2hhcmUgb25lIHBoeXNpY2FsIG5vZGUncyBHUFUgY2FwYWNpdHk7IE5vbmUgaWYgdW5rbm93bi4iIiIKICAgIGlmIG5vdCBncHVzX3Blcl9ub2RlOgogICAgICAgIHJldHVybiBOb25lCiAgICB0cF9wcCA9IHRlbnNvcl9wYXJhbGxlbF9zaXplICogcGlwZWxpbmVfcGFyYWxsZWxfc2l6ZQogICAgcmV0dXJuIG1heCgxLCBncHVzX3Blcl9ub2RlIC8vIHRwX3BwKQoKCmRlZiBkZXBsb3ltZW50X29wdGlvbnMoYXJnczogYXJncGFyc2UuTmFtZXNwYWNlKSAtPiBkaWN0OgogICAgIiIiUmF5IFNlcnZlIG9wdGlvbnMgZm9yIHRoZSBWTExNSW5zdGFuY2UgZGVwbG95bWVudC4iIiIKICAgIHJldHVybiB7CiAgICAgICAgIm51bV9yZXBsaWNhcyI6IGFyZ3MubnVtYmVyX29mX2luc3RhbmNlcywKICAgICAgICAibWF4X3JlcGxpY2FzX3Blcl9ub2RlIjogbWF4X3JlcGxpY2FzX3Blcl9ub2RlKAogICAgICAgICAgICBhcmdzLnRlbnNvcl9wYXJhbGxlbF9zaXplLCBhcmdzLnBpcGVsaW5lX3BhcmFsbGVsX3NpemUsIGFyZ3MuZ3B1c19wZXJfbm9kZQogICAgICAgICksCiAgICAgICAgIm1heF9vbmdvaW5nX3JlcXVlc3RzIjogTUFYX09OR09JTkdfUkVRVUVTVFNfUEVSX0lOU1RBTkNFLAogICAgfQoKCmRlZiBidWlsZF9pbnN0YW5jZV9jb21tYW5kKAogICAgbW9kZWw6IHN0ciwKICAgIHRlbnNvcl9wYXJhbGxlbF9zaXplOiBpbnQsCiAgICBwaXBlbGluZV9wYXJhbGxlbF9zaXplOiBpbnQsCiAgICB0cnVzdF9yZW1vdGVfY29kZTogYm9vbCwKICAgIHBvcnQ6IGludCwKICAgIHNlcnZlZF9tb2RlbF9uYW1lOiBzdHIgfCBOb25lID0gTm9uZSwKICAgIGV4dHJhX2FyZ3M6IHN0ciA9ICIiLAopIC0+IGxpc3Rbc3RyXToKICAgICIiIlRoZSBgdmxsbSBzZXJ2ZWAgY29tbWFuZCBlYWNoIHJlcGxpY2EgcnVucyBmb3IgaXRzIG93biBpbnN0YW5jZS4iIiIKICAgIGNtZCA9IFsKICAgICAgICAidmxsbSIsCiAgICAgICAgInNlcnZlIiwKICAgICAgICBtb2RlbCwKICAgICAgICAiLS1wb3J0IiwKICAgICAgICBzdHIocG9ydCksCiAgICAgICAgIi0tdGVuc29yLXBhcmFsbGVsLXNpemUiLAogICAgICAgIHN0cih0ZW5zb3JfcGFyYWxsZWxfc2l6ZSksCiAgICAgICAgIi0tZGlzdHJpYnV0ZWQtZXhlY3V0b3ItYmFja2VuZCIsCiAgICAgICAgInJheSIsCiAgICBdCiAgICBpZiBzZXJ2ZWRfbW9kZWxfbmFtZToKICAgICAgICBjbWQgKz0gWyItLXNlcnZlZC1tb2RlbC1uYW1lIiwgc2VydmVkX21vZGVsX25hbWVdCiAgICBpZiBwaXBlbGluZV9wYXJhbGxlbF9zaXplID4gMToKICAgICAgICBjbWQgKz0gWyItLXBpcGVsaW5lLXBhcmFsbGVsLXNpemUiLCBzdHIocGlwZWxpbmVfcGFyYWxsZWxfc2l6ZSldCiAgICBpZiB0cnVzdF9yZW1vdGVfY29kZToKICAgICAgICBjbWQuYXBwZW5kKCItLXRydXN0LXJlbW90ZS1jb2RlIikKICAgIGlmIGV4dHJhX2FyZ3M6CiAgICAgICAgY21kICs9IHNobGV4LnNwbGl0KGV4dHJhX2FyZ3MpCiAgICByZXR1cm4gY21kCgoKYXBwID0gRmFzdEFQSSgpCgoKQHNlcnZlLmRlcGxveW1lbnQKQHNlcnZlLmluZ3Jlc3MoYXBwKQpjbGFzcyBWTExNSW5zdGFuY2U6CiAgICAiIiJPbmUgUmF5IFNlcnZlIHJlcGxpY2EgPSBvbmUgdkxMTSBpbnN0YW5jZSwgcHJveHlpbmcgZXZlcnkgcmVxdWVzdCB0byBpdHMgb3duIHN1YnByb2Nlc3MuIiIiCgogICAgZGVmIF9faW5pdF9fKAogICAgICAgIHNlbGYsCiAgICAgICAgbW9kZWw6IHN0ciwKICAgICAgICB0ZW5zb3JfcGFyYWxsZWxfc2l6ZTogaW50LAogICAgICAgIHBpcGVsaW5lX3BhcmFsbGVsX3NpemU6IGludCwKICAgICAgICB0cnVzdF9yZW1vdGVfY29kZTogYm9vbCwKICAgICAgICBzZXJ2ZWRfbW9kZWxfbmFtZTogc3RyIHwgTm9uZSA9IE5vbmUsCiAgICAgICAgZXh0cmFfYXJnczogc3RyID0gIiIsCiAgICApIC0+IE5vbmU6CiAgICAgICAgcG9ydCA9IGZyZWVfbG9jYWxfcG9ydCgpCiAgICAgICAgc2VsZi5fYmFzZV91cmwgPSBmImh0dHA6Ly9sb2NhbGhvc3Q6e3BvcnR9IgogICAgICAgIGNtZCA9IGJ1aWxkX2luc3RhbmNlX2NvbW1hbmQoCiAgICAgICAgICAgIG1vZGVsLCB0ZW5zb3JfcGFyYWxsZWxfc2l6ZSwgcGlwZWxpbmVfcGFyYWxsZWxfc2l6ZSwgdHJ1c3RfcmVtb3RlX2NvZGUsIHBvcnQsIHNlcnZlZF9tb2RlbF9uYW1lLCBleHRyYV9hcmdzCiAgICAgICAgKQogICAgICAgICMgUkFZX0FERFJFU1MgbWFrZXMgdkxMTSdzIG93biBSYXkgZXhlY3V0b3Igam9pbiB0aGlzIGNsdXN0ZXIgaW5zdGVhZCBvZiBzdGFydGluZyBpdHMgb3duLgogICAgICAgIGVudiA9IHsqKm9zLmVudmlyb24sICJSQVlfQUREUkVTUyI6IHJheS5nZXRfcnVudGltZV9jb250ZXh0KCkuZ2NzX2FkZHJlc3N9CiAgICAgICAgc2VsZi5fcHJvYyA9IHN1YnByb2Nlc3MuUG9wZW4oY21kLCBlbnY9ZW52KQogICAgICAgICMgbGltaXQ9MCBsaWZ0cyBhaW9odHRwJ3MgZGVmYXVsdCAxMDAtY29ubmVjdGlvbiBjYXA7IG1heF9vbmdvaW5nX3JlcXVlc3RzIGFscmVhZHkgYm91bmRzIGluLWZsaWdodCByZXF1ZXN0cy4KICAgICAgICBzZWxmLl9zZXNzaW9uID0gYWlvaHR0cC5DbGllbnRTZXNzaW9uKHRpbWVvdXQ9UFJPWFlfVElNRU9VVCwgY29ubmVjdG9yPWFpb2h0dHAuVENQQ29ubmVjdG9yKGxpbWl0PTApKQogICAgICAgIHNlbGYuX3dhaXRfdW50aWxfaGVhbHRoeSgpCgogICAgZGVmIF93YWl0X3VudGlsX2hlYWx0aHkoc2VsZikgLT4gTm9uZToKICAgICAgICAjIEJsb2NraW5nIGlzIGRlbGliZXJhdGU6IFNlcnZlIHdvbid0IHJvdXRlIHRyYWZmaWMgdG8gYSByZXBsaWNhIHVudGlsIF9faW5pdF9fIHJldHVybnMuCiAgICAgICAgZGVhZGxpbmUgPSB0aW1lLm1vbm90b25pYygpICsgSEVBTFRIX1RJTUVPVVRfUwogICAgICAgIHdoaWxlIFRydWU6CiAgICAgICAgICAgIGlmIHNlbGYuX3Byb2MucG9sbCgpIGlzIG5vdCBOb25lOgogICAgICAgICAgICAgICAgcmFpc2UgUnVudGltZUVycm9yKGYidkxMTSBpbnN0YW5jZSBleGl0ZWQgZWFybHkgd2l0aCBjb2RlIHtzZWxmLl9wcm9jLnJldHVybmNvZGV9IikKICAgICAgICAgICAgdHJ5OgogICAgICAgICAgICAgICAgd2l0aCB1cmxsaWIucmVxdWVzdC51cmxvcGVuKGYie3NlbGYuX2Jhc2VfdXJsfXtIRUFMVEhfUEFUSH0iLCB0aW1lb3V0PTUpIGFzIHJlc3A6CiAgICAgICAgICAgICAgICAgICAgaWYgcmVzcC5zdGF0dXMgPT0gMjAwOgogICAgICAgICAgICAgICAgICAgICAgICBsb2dnZXIuaW5mbygidkxMTSBpbnN0YW5jZSAoJXMpIGlzIGhlYWx0aHkuIiwgc2VsZi5fYmFzZV91cmwpCiAgICAgICAgICAgICAgICAgICAgICAgIHJldHVybgogICAgICAgICAgICBleGNlcHQgKHVybGxpYi5lcnJvci5VUkxFcnJvciwgVGltZW91dEVycm9yKToKICAgICAgICAgICAgICAgIHBhc3MKICAgICAgICAgICAgaWYgdGltZS5tb25vdG9uaWMoKSA+IGRlYWRsaW5lOgogICAgICAgICAgICAgICAgcmFpc2UgVGltZW91dEVycm9yKGYidkxMTSBpbnN0YW5jZSAoe3NlbGYuX2Jhc2VfdXJsfSkgZGlkIG5vdCBiZWNvbWUgaGVhbHRoeSBpbiB0aW1lIikKICAgICAgICAgICAgdGltZS5zbGVlcChIRUFMVEhfUE9MTF9JTlRFUlZBTF9TKQoKICAgIGRlZiBjaGVja19oZWFsdGgoc2VsZikgLT4gTm9uZToKICAgICAgICAjIFJhaXNpbmcgaGVyZSBtYXJrcyB0aGlzIHJlcGxpY2EgdW5oZWFsdGh5IGlmIHRoZSB2TExNIHN1YnByb2Nlc3MgaGFzIGRpZWQuCiAgICAgICAgaWYgc2VsZi5fcHJvYy5wb2xsKCkgaXMgbm90IE5vbmU6CiAgICAgICAgICAgIHJhaXNlIFJ1bnRpbWVFcnJvcihmInZMTE0gaW5zdGFuY2UgKHtzZWxmLl9iYXNlX3VybH0pIGV4aXRlZCB3aXRoIGNvZGUge3NlbGYuX3Byb2MucmV0dXJuY29kZX0iKQoKICAgIEBhcHAuZ2V0KEhFQUxUSF9QQVRIKQogICAgYXN5bmMgZGVmIGhlYWx0aChzZWxmKSAtPiBSZXNwb25zZToKICAgICAgICByZXR1cm4gUmVzcG9uc2Uoc3RhdHVzX2NvZGU9MjAwKQoKICAgIEBhcHAuYXBpX3JvdXRlKCIve3BhdGg6cGF0aH0iLCBtZXRob2RzPVsiR0VUIiwgIlBPU1QiXSkKICAgIGFzeW5jIGRlZiBwcm94eShzZWxmLCByZXF1ZXN0OiBSZXF1ZXN0LCBwYXRoOiBzdHIpIC0+IFJlc3BvbnNlOgogICAgICAgIGJvZHkgPSBhd2FpdCByZXF1ZXN0LmJvZHkoKQogICAgICAgIGZvcndhcmRfaGVhZGVycyA9IHtrOiB2IGZvciBrLCB2IGluIHJlcXVlc3QuaGVhZGVycy5pdGVtcygpIGlmIGsubG93ZXIoKSBub3QgaW4gKCJob3N0IiwgImNvbnRlbnQtbGVuZ3RoIil9CiAgICAgICAgYXN5bmMgd2l0aCBzZWxmLl9zZXNzaW9uLnJlcXVlc3QoCiAgICAgICAgICAgIHJlcXVlc3QubWV0aG9kLAogICAgICAgICAgICBmIntzZWxmLl9iYXNlX3VybH0ve3BhdGh9IiwKICAgICAgICAgICAgcGFyYW1zPXJlcXVlc3QucXVlcnlfcGFyYW1zLAogICAgICAgICAgICBkYXRhPWJvZHksCiAgICAgICAgICAgIGhlYWRlcnM9Zm9yd2FyZF9oZWFkZXJzLAogICAgICAgICkgYXMgcmVzcDoKICAgICAgICAgICAgY29udGVudCA9IGF3YWl0IHJlc3AucmVhZCgpCiAgICAgICAgICAgIHJlc3BvbnNlX2hlYWRlcnMgPSB7azogdiBmb3IgaywgdiBpbiByZXNwLmhlYWRlcnMuaXRlbXMoKSBpZiBrLmxvd2VyKCkgIT0gImNvbnRlbnQtbGVuZ3RoIn0KICAgICAgICAgICAgcmV0dXJuIFJlc3BvbnNlKGNvbnRlbnQ9Y29udGVudCwgc3RhdHVzX2NvZGU9cmVzcC5zdGF0dXMsIGhlYWRlcnM9cmVzcG9uc2VfaGVhZGVycykKCgpkZWYgbWFpbihhcmd2OiBsaXN0W3N0cl0gfCBOb25lID0gTm9uZSkgLT4gTm9uZToKICAgIGFyZ3MgPSBwYXJzZV9hcmdzKGFyZ3YpCgogICAgIyBDb3ZlcnMgdGhlIHNpbmdsZS1ub2RlIHBhdGg7IHRoZSBtdWx0aS1ub2RlIHBhdGggZXhwb3J0cyB0aGlzIGJlZm9yZSBgcmF5IHN0YXJ0YCBydW5zLgogICAgb3MuZW52aXJvbi5zZXRkZWZhdWx0KCJSQVlfU0VSVkVfUVVFVUVfTEVOR1RIX1JFU1BPTlNFX0RFQURMSU5FX1MiLCAiMS4wIikKICAgIG9zLmVudmlyb24uc2V0ZGVmYXVsdCgiUkFZX1NFUlZFX1BST1hZX1BSRUZFUl9MT0NBTF9OT0RFX1JPVVRJTkciLCAiMCIpCiAgICB0cnk6CiAgICAgICAgcmF5LmluaXQoYWRkcmVzcz0iYXV0byIpCiAgICBleGNlcHQgQ29ubmVjdGlvbkVycm9yOgogICAgICAgICMgTm8gZXhpc3RpbmcgY2x1c3RlciB0byBqb2luIC0gc3RhcnQgYSBsb2NhbCBvbmUuCiAgICAgICAgcmF5LmluaXQoKQoKICAgIGRlcGxveW1lbnQgPSBWTExNSW5zdGFuY2Uub3B0aW9ucygqKmRlcGxveW1lbnRfb3B0aW9ucyhhcmdzKSkuYmluZCgKICAgICAgICBtb2RlbD1hcmdzLm1vZGVsLAogICAgICAgIHRlbnNvcl9wYXJhbGxlbF9zaXplPWFyZ3MudGVuc29yX3BhcmFsbGVsX3NpemUsCiAgICAgICAgcGlwZWxpbmVfcGFyYWxsZWxfc2l6ZT1hcmdzLnBpcGVsaW5lX3BhcmFsbGVsX3NpemUsCiAgICAgICAgdHJ1c3RfcmVtb3RlX2NvZGU9YXJncy50cnVzdF9yZW1vdGVfY29kZSwKICAgICAgICBzZXJ2ZWRfbW9kZWxfbmFtZT1hcmdzLnNlcnZlZF9tb2RlbF9uYW1lLAogICAgICAgIGV4dHJhX2FyZ3M9YXJncy5leHRyYV9hcmdzLAogICAgKQogICAgc2VydmUuc3RhcnQoaHR0cF9vcHRpb25zPXsiaG9zdCI6ICIwLjAuMC4wIiwgInBvcnQiOiBhcmdzLnBvcnR9KQogICAgc2VydmUucnVuKGRlcGxveW1lbnQpCgogICAgbG9nZ2VyLmluZm8oCiAgICAgICAgIlJheSBTZXJ2ZSBnYXRld2F5IHJlYWR5IG9uIHBvcnQgJWQsIHJvdXRpbmcgYWNyb3NzICVkIGluc3RhbmNlKHMpLiIsIGFyZ3MucG9ydCwgYXJncy5udW1iZXJfb2ZfaW5zdGFuY2VzCiAgICApCiAgICB3aGlsZSBUcnVlOgogICAgICAgIHRpbWUuc2xlZXAoMzYwMCkKCgppZiBfX25hbWVfXyA9PSAiX19tYWluX18iOgogICAgbWFpbigpCg=='"'"' | base64 -d > ray_serve_gateway.py && pip install --quiet aiohttp && (command -v ray >/dev/null 2>&1 || pip install -q \"ray[default,serve]==2.59.0\") && python3 ray_serve_gateway.py --model Qwen/Qwen2.5-72B-Instruct --port 8000 --tensor-parallel-size 8 --pipeline-parallel-size 2 --number-of-instances 2 --gpus-per-node 8 --trust-remote-code"
    else
        ray start --address="$RAY_HEAD_NODE_IP" --num-cpus=${SLURM_CPUS_PER_TASK:-$SLURM_CPUS_ON_NODE} --num-gpus=${SLURM_GPUS_PER_TASK:-$SLURM_GPUS_ON_NODE} --block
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
)
if [ "${_gym_resubmit:-${GYM_RESUBMIT:-}}" = 1 ]; then if [ "${_gym_keep_budget:-${GYM_RESUBMIT_KEEP_BUDGET:-}}" = 1 ]; then GYM_CMD+=(++resume_from_cache=True); else GYM_CMD+=(++resubmit=True ++resume_from_cache=True); fi; fi
env NEMO_GYM_OTEL_ENABLED=1 NEMO_GYM_OTEL_RUN_ID=jobs NEMO_GYM_OTEL_SPAN_GROUPS=default,verify NEMO_GYM_OTEL_LOGS_ENABLED=1 OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf NEMO_GYM_BENCH_DIR=/jobs/gpqa srun --overlap --no-container-mount-home --nodelist="${gym_nodes[0]}" --nodes=1 --ntasks=1 --container-mounts=/jobs/gpqa:/jobs/gpqa --account=myaccount --container-image=python:3.13 --output=logs/driver-$SLURM_JOB_ID.log bash -c '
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
DRIVER_RC=$?
sleep 20
pkill -TERM -u "$USER" -f -- '^/tmp/gym\-otel\-'"$SLURM_JOB_ID"'\.[^/]+/otelcol\-contrib --config /jobs/gpqa/otel/collector\.yaml' || true
for _i in $(seq 1 120); do kill -0 $OTEL_COLLECTOR_PID 2>/dev/null || break; sleep 1; done
kill -TERM $OTEL_COLLECTOR_PID 2>/dev/null || true
exit $DRIVER_RC
