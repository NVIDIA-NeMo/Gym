#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Prefill profiling (set here via environment or in VLLM_CONFIG):
# PROFILE_PREFILL=1 captures 20 worker steps, 300 seconds after router readiness.
# PREFILL_PROFILE_STEPS, PREFILL_PROFILE_DELAY_SECONDS (or manual), and
# PREFILL_PROFILE_DIR (default: results/nsys under SLURM_SUBMIT_DIR) override this.
# Decode profiling uses the same settings with a DECODE prefix (PROFILE_DECODE=1,
# DECODE_PROFILE_STEPS, ...). <ROLE>_PROFILE_MIN_RUNNING=N also waits, after the
# delay, until the server has N running requests, so the capture lands under load.
# <ROLE>_PROFILE_MODE=light swaps the detailed trace for a low-overhead one (CUDA API and
# NVTX only, whole CUDA graphs instead of their nodes) to time CPU-side launches.
# Detailed tracing adds overhead; use separate runs for throughput measurements.
# API-triggered captures exclude startup/graph construction. For those call sites,
# enable cuBLAS logging before launch or collect a separate startup trace.

# Mooncake disk offload is opt-in: ENABLE_MOONCAKE_DISK_OFFLOAD=1 also enables
# Mooncake unless ENABLE_MOONCAKE=0 was explicitly set (an error).
# Required only with disk offload: MOONCAKE_SSD_PATH=/absolute/node-local/ssd/dir.
# Per-node defaults: MOONCAKE_CPU_CACHE_GIB=600, MOONCAKE_DISK_QUOTA_GIB=512.
# One standalone owner per node replaces the embedded worker pools. SSD data is
# job-local and removed on orderly shutdown, and excluded from warmed images.
# SIGKILL/node failure may leave job directories. Without disk offload, Mooncake
# retains its embedded 150GB worker pools and needs no SSD mount or owner process.
# MOONCAKE_DEFAULT_KV_LEASE_TTL overrides either default: 180000 ms without disk
# offload, 30000 ms with it. Owner/master logs go to slurm-logs/%j-%x.log.
# MOONCAKE_EVICTION_HIGH_WATERMARK overrides the RAM eviction threshold (0 to 1):
# 0.9 without disk offload, 0.7 with it.
# MOONCAKE_CACHE_TRACE=1 enables hash-removal summaries and master INFO logs.
# Network defaults below match OCI-HSG. On other clusters, set MOONCAKE_DEVICE_NAMES
# to comma-separated RDMA device names; both the connector and SSD owner use it.
# MC_TE_FILTERS defaults to that same list. An explicitly empty list permits
# Mooncake device discovery. UCX_NET_DEVICES is separate (UCX also accepts device:port
# entries and "all"). UCX_TLS, UCX_RNDV_SCHEME, UCX_RNDV_THRESH, NCCL_CUMEM_ENABLE,
# NCCL_MNNVL_ENABLE, NCCL_NVLS_ENABLE, and WITH_NVIDIA_PEERMEM accept overrides too.

# Input arguments and validation
# PD (default): NUM_PREFILL_NODES=<P> NUM_DECODE_NODES=<D>
# Aggregated: VLLM_MODE=aggregated NUM_NODES=<replicas> (defaults to one)
# Two TP2 replicas per node: VLLM_MODE=aggregated VLLM_ENGINES_PER_NODE=2 NUM_NODES=1
# Four TP1 replicas per node: VLLM_MODE=aggregated VLLM_ENGINES_PER_NODE=4 NUM_NODES=1
# Aggregated DP groups: with one engine per node, --data-parallel-size 2 and
# --data-parallel-size-local 1 form independent two-node groups. NUM_NODES=4
# launches two groups, with one API on every node. Leave VLLM_AGGREGATED_MULTINODE=0
# (that option instead shards a single TP engine across all nodes).
# Disaggregated pools also support two TP2 replicas per node with VLLM_ENGINES_PER_NODE=2.
# Disaggregated TP1 pools: VLLM_ENGINES_PER_NODE=4 NUM_PREFILL_NODES=1 NUM_DECODE_NODES=1
# Multi-node decode with independent prefill: VLLM_DECODE_ENGINES_PER_NODE=1,
# NUM_DECODE_NODES=2 and VLLM_DECODE_ARGS+=(--data-parallel-size 8 --data-parallel-size-local 4).
# Each decode node serves its four local ranks; the launcher assigns the shared
# DP address/port and starting ranks automatically. Keep router intra-node DP at 1.
# Decode nodes form consecutive groups of DP size / local DP size nodes. For example,
# NUM_DECODE_NODES=6 with DP2/local DP1 launches three independent two-node groups.
# Prefill supports the same grouping independently: BF16 TP1/DP8/local DP4 with
# NUM_PREFILL_NODES=2 NUM_DECODE_NODES=8 forms one prefill and four decode groups.
# Use independent mode, one engine per node in each pool, and router intra-node DP=1.
# SAVE_WARMED_CONTAINER=/shared/images/warmed.sqsh runs startup only (omit eval args),
# collects all nodes' FlashInfer autotuning caches, compiled JIT modules, CuTe-DSL
# file caches, and vLLM startup plans inside one image, exports it, and exits.
# WARMUP_ALLOW_EMPTY_AUTOTUNE=1 permits kernels that do not emit tuning JSON;
# compiled caches/startup plans must still be present and pass export verification.
# No cache mount is used.
# Later runs with CONTAINER pointing to that image automatically load the baked
# caches. Keep the same GPU type and
# serving config; changed kernels/configs may need fresh tuning. Mounted model
# weights, GPU memory and CUDA graphs are not captured. Output must not already exist.
# Opt-in debug inventory: 0 disables all scans; 10 samples every ten seconds.
VLLM_CACHE_INVENTORY_INTERVAL="${VLLM_CACHE_INVENTORY_INTERVAL:-0}"
if [[ ! "$VLLM_CACHE_INVENTORY_INTERVAL" =~ ^(0|[1-9][0-9]{1,5})$ ]]; then
    echo "ERROR: VLLM_CACHE_INVENTORY_INTERVAL must be 0 or an integer from 10 to 999999." >&2
    exit 1
fi
VLLM_MODE="${VLLM_MODE:-pd}"
VLLM_ENGINES_PER_NODE="${VLLM_ENGINES_PER_NODE:-1}"
# PD pools can use independent TP1 prefill engines and a full-node decode engine.
VLLM_PREFILL_ENGINES_PER_NODE="${VLLM_PREFILL_ENGINES_PER_NODE:-$VLLM_ENGINES_PER_NODE}"
VLLM_DECODE_ENGINES_PER_NODE="${VLLM_DECODE_ENGINES_PER_NODE:-$VLLM_ENGINES_PER_NODE}"
case "$VLLM_MODE" in
    pd)
        NUM_PREFILL_NODES=${NUM_PREFILL_NODES:?Required in PD mode}
        NUM_DECODE_NODES=${NUM_DECODE_NODES:?Required in PD mode}
        NUM_NODES=$((NUM_PREFILL_NODES + NUM_DECODE_NODES))
        ;;
    aggregated)
        NUM_NODES=${NUM_NODES:-1}
        NUM_PREFILL_NODES=0
        NUM_DECODE_NODES=0
        ;;
    *)
        echo "VLLM_MODE must be pd or aggregated" >&2
        exit 1
        ;;
esac
for setting in VLLM_ENGINES_PER_NODE VLLM_PREFILL_ENGINES_PER_NODE VLLM_DECODE_ENGINES_PER_NODE; do
    case "${!setting}" in
        1 | 2 | 4) ;;
        *)
            echo "ERROR: $setting must be 1, 2, or 4." >&2
            exit 1
            ;;
    esac
done
if [[ "$VLLM_MODE" == aggregated ]]; then
    VLLM_PREFILL_ENGINES_PER_NODE=$VLLM_ENGINES_PER_NODE
    VLLM_DECODE_ENGINES_PER_NODE=$VLLM_ENGINES_PER_NODE
fi
MODEL=$MODEL
MODEL_NAME="${MODEL_NAME:-$MODEL}"
CONTAINER=$CONTAINER
MOUNTS=$MOUNTS
VLLM_CONFIG=$VLLM_CONFIG
SAVE_WARMED_CONTAINER="${SAVE_WARMED_CONTAINER:-}"
WARMUP_ALLOW_EMPTY_AUTOTUNE="${WARMUP_ALLOW_EMPTY_AUTOTUNE:-0}"
case "$WARMUP_ALLOW_EMPTY_AUTOTUNE" in
    0 | 1) ;;
    *)
        echo "ERROR: WARMUP_ALLOW_EMPTY_AUTOTUNE must be 0 or 1." >&2
        exit 1
        ;;
esac
warm_cache_helper=$(cat "$(dirname "${BASH_SOURCE[0]}")/save_warmed_vllm_container.py")
if [[ -n "$SAVE_WARMED_CONTAINER" ]]; then
    if (( $# > 0 )); then
        echo "ERROR: SAVE_WARMED_CONTAINER runs startup only; omit evaluation arguments." >&2
        exit 1
    fi
    mkdir -p "$(dirname "$SAVE_WARMED_CONTAINER")" slurm-logs
    SAVE_WARMED_CONTAINER="$(cd "$(dirname "$SAVE_WARMED_CONTAINER")" && pwd -P)/$(basename "$SAVE_WARMED_CONTAINER")"
fi
ENABLE_MOONCAKE_DISK_OFFLOAD=${ENABLE_MOONCAKE_DISK_OFFLOAD:-0}
case "$ENABLE_MOONCAKE_DISK_OFFLOAD" in
    0 | 1) ;;
    *)
        echo "ERROR: ENABLE_MOONCAKE_DISK_OFFLOAD must be 0 or 1." >&2
        exit 1
        ;;
esac
ENABLE_MOONCAKE=${ENABLE_MOONCAKE:-$ENABLE_MOONCAKE_DISK_OFFLOAD}
MOONCAKE_CACHE_TRACE=${MOONCAKE_CACHE_TRACE:-0}
case "$MOONCAKE_CACHE_TRACE" in
    0 | 1) ;;
    *)
        echo "ERROR: MOONCAKE_CACHE_TRACE must be 0 or 1." >&2
        exit 1
        ;;
esac
worker_mounts=$MOUNTS
mooncake_mode=embedded
mooncake_global_segment_size='"150GB"'
mooncake_enable_offload=false
mooncake_eviction_high_watermark=0.9
mooncake_minloglevel=${MOONCAKE_MINLOGLEVEL:-1}
mooncake_metric_reporting=false
mooncake_default_lease_ttl=180000
if (( ENABLE_MOONCAKE_DISK_OFFLOAD )); then
    if [[ "$ENABLE_MOONCAKE" != 1 ]]; then
        echo "ERROR: Disk offload requires ENABLE_MOONCAKE=1." >&2
        exit 1
    fi
    MOONCAKE_SSD_PATH=${MOONCAKE_SSD_PATH:?Set to an existing node-local SSD directory on every worker}
    # Pyxis mount specifications use commas/colons; constrain the path before it
    # is embedded in the generated batch script. Check its filesystem on the node.
    if [[ ! "$MOONCAKE_SSD_PATH" =~ ^/[a-zA-Z0-9_./-]+$ || "/$MOONCAKE_SSD_PATH/" == *"/../"* ]]; then
        echo "ERROR: MOONCAKE_SSD_PATH must be an absolute path without spaces, mount separators, or '..'." >&2
        exit 1
    fi
    MOONCAKE_CPU_CACHE_GIB=${MOONCAKE_CPU_CACHE_GIB:-600}
    MOONCAKE_DISK_QUOTA_GIB=${MOONCAKE_DISK_QUOTA_GIB:-512}
    for budget in "$MOONCAKE_CPU_CACHE_GIB" "$MOONCAKE_DISK_QUOTA_GIB"; do
        if [[ ! "$budget" =~ ^[1-9][0-9]{0,5}$ ]]; then
            echo "ERROR: Mooncake CPU/disk budgets must be positive integer GiB values (at most 999999)." >&2
            exit 1
        fi
    done
    worker_mounts="$MOUNTS"
    mooncake_mode=standalone-store
    mooncake_global_segment_size=0
    mooncake_enable_offload=true
    mooncake_eviction_high_watermark=0.7
    mooncake_minloglevel=0
    mooncake_metric_reporting=true
    mooncake_default_lease_ttl=30000
else
    # Values are expanded into the generated worker command even when disabled.
    MOONCAKE_SSD_PATH=""
    MOONCAKE_CPU_CACHE_GIB=0
    MOONCAKE_DISK_QUOTA_GIB=0
fi
mooncake_eviction_high_watermark=${MOONCAKE_EVICTION_HIGH_WATERMARK:-$mooncake_eviction_high_watermark}
if [[ ! "$mooncake_eviction_high_watermark" =~ ^(0([.][0-9]+)?|[.][0-9]+|1([.]0+)?)$ ]]; then
    echo "ERROR: MOONCAKE_EVICTION_HIGH_WATERMARK must be a decimal number from 0 to 1." >&2
    exit 1
fi
MOONCAKE_DEFAULT_KV_LEASE_TTL=${MOONCAKE_DEFAULT_KV_LEASE_TTL:-$mooncake_default_lease_ttl}
# Owner capacity is independent of the connector's smaller per-GET budget.
MOONCAKE_OWNER_RESTORE_BUFFER_BYTES=${MOONCAKE_OWNER_RESTORE_BUFFER_BYTES:-8589934592}
if [[ ! "$MOONCAKE_OWNER_RESTORE_BUFFER_BYTES" =~ ^[1-9][0-9]*$ ]] || \
    (( ${#MOONCAKE_OWNER_RESTORE_BUFFER_BYTES} > 18 )); then
    echo "ERROR: MOONCAKE_OWNER_RESTORE_BUFFER_BYTES must be a positive integer of at most 18 digits." >&2
    exit 1
fi
MOONCAKE_OFFLOAD_WRITE_WORKERS=${MOONCAKE_OFFLOAD_WRITE_WORKERS:-1}
if [[ ! "$MOONCAKE_OFFLOAD_WRITE_WORKERS" =~ ^[1-9][0-9]*$ ]] || \
    (( ${#MOONCAKE_OFFLOAD_WRITE_WORKERS} > 10 )) || \
    (( MOONCAKE_OFFLOAD_WRITE_WORKERS > 2147483647 )); then
    echo "ERROR: MOONCAKE_OFFLOAD_WRITE_WORKERS must be a positive 32-bit integer." >&2
    exit 1
fi
# Aggregated only: VLLM_AGGREGATED_MULTINODE=1 makes the NUM_NODES nodes form ONE
# multi-node engine (e.g. --tensor-parallel-size 16 across 4 GB200 nodes) for models
# too big for one node. Node 0 serves the API + router; the rest run --headless.
VLLM_AGGREGATED_MULTINODE="${VLLM_AGGREGATED_MULTINODE:-0}"
if [[ "$VLLM_AGGREGATED_MULTINODE" != 0 && "$VLLM_MODE" != aggregated ]]; then
    echo "VLLM_AGGREGATED_MULTINODE requires VLLM_MODE=aggregated" >&2
    exit 1
fi
if [[ "$VLLM_AGGREGATED_MULTINODE" != 0 && "${VLLM_ENGINES_PER_NODE:-1}" != 1 ]]; then
    echo "VLLM_AGGREGATED_MULTINODE requires VLLM_ENGINES_PER_NODE=1" >&2
    exit 1
fi
# Independent mode supports per-node replicas or separate DP/EP groups in each pool.
# Coupled mode forms one multi-node DP/EP engine spanning each entire pool.
VLLM_PD_DEPLOYMENT_MODE="${VLLM_PD_DEPLOYMENT_MODE:-independent}"
SLURM_COMMENT="${SLURM_COMMENT:-}"
OPENSANDBOX_DOMAIN="${OPENSANDBOX_DOMAIN:-}"
OPENSANDBOX_API_KEY="${OPENSANDBOX_API_KEY:-}"
OPENSANDBOX_PROTOCOL="${OPENSANDBOX_PROTOCOL:-http}"

case "$VLLM_PD_DEPLOYMENT_MODE" in
    independent | coupled)
        ;;
    *)
        echo "ERROR: VLLM_PD_DEPLOYMENT_MODE must be independent or coupled; got '$VLLM_PD_DEPLOYMENT_MODE'." >&2
        exit 1
        ;;
esac

if [[ "$VLLM_MODE" == aggregated && "$VLLM_PD_DEPLOYMENT_MODE" == coupled ]]; then
    echo "ERROR: VLLM_MODE=aggregated does not support VLLM_PD_DEPLOYMENT_MODE=coupled." >&2
    exit 1
fi
if (( VLLM_PREFILL_ENGINES_PER_NODE > 1 || VLLM_DECODE_ENGINES_PER_NODE > 1 )) && [[ "$VLLM_PD_DEPLOYMENT_MODE" == coupled ]]; then
    echo "ERROR: Multiple independent engines require VLLM_PD_DEPLOYMENT_MODE=independent." >&2
    exit 1
fi

EVAL_JOB_SCRIPT=${EVAL_JOB_SCRIPT:-}
if [[ -n "$EVAL_JOB_SCRIPT" ]]; then
    if [[ "$EVAL_JOB_SCRIPT" != /* || ! -r "$EVAL_JOB_SCRIPT" || $# != 0 || -n "$SAVE_WARMED_CONTAINER" ]]; then
        echo "ERROR: EVAL_JOB_SCRIPT requires a readable absolute path, no Gym arguments, and no warmup export." >&2
        exit 1
    fi
fi
should_run_eval=$(( $# > 0 || ${#EVAL_JOB_SCRIPT} > 0 ))
if (( should_run_eval )); then
    EXPERIMENT_NAME=$EXPERIMENT_NAME

    EXPORT_TO_CSV=${EXPORT_TO_CSV:-0}
    EXPORT_CSV_TO_MODEL_DIR=${EXPORT_CSV_TO_MODEL_DIR:-0}
else
    EXPERIMENT_NAME="${EXPERIMENT_NAME:-vllm_only}"

    EXPORT_TO_CSV=0
    EXPORT_CSV_TO_MODEL_DIR=0
fi

# Fixed vLLM Port configurations
PREFILL_VLLM_NIXL_SIDE_CHANNEL_PORT=5600
DECODE_VLLM_NIXL_SIDE_CHANNEL_PORT=5700

ROUTER_SERVER_PORT=8000
ROUTER_METRICS_PORT=29000
WORKER_SERVER_PORT=8001

PREFILL_DP_RPC_PORT=13345
DECODE_DP_RPC_PORT=13346

ROUTER_PREFILL_POLICY="${ROUTER_PREFILL_POLICY:-cache_aware}"
ROUTER_DECODE_POLICY="${ROUTER_DECODE_POLICY:-cache_aware}"
ROUTER_POLICY="${ROUTER_POLICY:-cache_aware}"
# Shared startup timeout for vLLM engines, router workers, and Gym endpoint readiness.
ROUTER_WORKER_STARTUP_TIMEOUT_SECONDS="${ROUTER_WORKER_STARTUP_TIMEOUT_SECONDS:-1800}"
VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-$ROUTER_WORKER_STARTUP_TIMEOUT_SECONDS}"
ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE="${ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE:-1}"
if (( VLLM_PREFILL_ENGINES_PER_NODE > 1 || VLLM_DECODE_ENGINES_PER_NODE > 1 )) && [[ "$ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE" != 1 ]]; then
    echo "ERROR: Multiple independent engines require ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE=1." >&2
    exit 1
fi
# Optional whitespace-separated flags, e.g. ROUTER_ARGS="--balance-abs-threshold 32 --balance-rel-threshold 1.1".

# The generated command is parsed by Bash again on the evaluation node.
# Preserve each argument, including Hydra dictionaries, as literal shell data.
eval_arguments=""
if (( should_run_eval )); then
    printf -v eval_arguments '%q ' "$@"
fi

# Produce one compact JSON object so external evaluation drivers can decode it from
# their runtime environment. Ordinary Gym evaluation uses the same target list.
# Keep arguments on one line: folding continuation newlines during launch can create literal space arguments.
inference_metrics_command=$(cat <<EOF
python3 - "$VLLM_MODE" "$VLLM_PD_DEPLOYMENT_MODE" "$VLLM_AGGREGATED_MULTINODE" "$NUM_PREFILL_NODES" "$VLLM_PREFILL_ENGINES_PER_NODE" "$VLLM_DECODE_ENGINES_PER_NODE" "$ENABLE_MOONCAKE" "$ENABLE_MOONCAKE_DISK_OFFLOAD" "$VLLM_CACHE_INVENTORY_INTERVAL" "\$ROUTER_NODE" "\${nodes[@]}" <<'PY'
import json
import sys

mode, deployment, multinode = sys.argv[1:4]
prefill_nodes, prefill_engines, decode_engines = map(int, sys.argv[4:7])
mooncake, disk_offload, inventory_interval = map(int, sys.argv[7:10])
router, *nodes = sys.argv[10:]
if not nodes:
    raise ValueError("Inference metrics requires at least one serving node")
endpoints = {}
for index, node in enumerate(nodes):
    has_api = (deployment != "coupled" or index in (0, prefill_nodes)) and (multinode == "0" or index == 0)
    if has_api:
        engines = prefill_engines
        replica = index * engines
        if mode == "pd" and index >= prefill_nodes:
            engines = decode_engines
            replica = prefill_nodes * prefill_engines + (index - prefill_nodes) * engines
        for engine in range(engines):
            endpoints[f"node{replica + engine}"] = f"http://{node}:{$WORKER_SERVER_PORT + engine}/metrics"
metrics = {
    "enabled": True,
    "endpoints": endpoints,
    "router_endpoints": {"main": f"http://{router}:$ROUTER_METRICS_PORT/metrics"},
}
if inventory_interval > 0:
    metrics.update(cache_inventory=True, cache_inventory_interval_s=inventory_interval)
if mooncake:
    metrics["mooncake_endpoint"] = f"http://{nodes[0]}:9003/metrics"
    if disk_offload:
        metrics["mooncake_client_endpoints"] = {f"ssd{i}": f"http://{node}:9300/metrics" for i, node in enumerate(nodes)}
print(json.dumps(metrics, separators=(",", ":")))
PY
EOF
)

eval_command=$(cat <<EOF
set -euo pipefail

# Activate environment in container and cd into Gym. The Gym path here may be mounted.
source /opt/Gym_venv/bin/activate
cd /opt/Gym

export NEMO_GYM_RUN_ID="\$SLURM_JOB_ID"
export NEMO_GYM_USER="\${NEMO_GYM_USER:-\$SLURM_JOB_USER}"

source "$VLLM_CONFIG"

# With --input / ++input_jsonl_fpath, prepare validates the file and skips
# dataset preparation; eval run then uses that file without collating a split.
gym eval prepare $eval_arguments +use_cached_prepared_benchmarks=true

experiment_name=$EXPERIMENT_NAME/slurm_job_id_\$SLURM_JOB_ID/date_\$(date +%Y%m%d_%H%M%S)
# export_to_csv.py derives <base>_aggregate_metrics.json from this, so the
# default timestamped name makes the aggregate unfindable to anything that
# did not watch the job run. Override it when results/ is already per-run.
rollouts_fpath=\${ROLLOUTS_FPATH:-results/\$experiment_name.jsonl}

# Scrape each API server directly; the router only exposes its own metrics.
gym_config_args=(
    --config benchmarks/nemotron_3.5_super/sandbox_utils.yaml
    --config benchmarks/nemotron_3.5_super/policy_model_override.yaml
)
inference_metrics_config="results/\$experiment_name/inference-metrics.yaml"
mkdir -p "\$(dirname "\$inference_metrics_config")"
read -r -a nodes <<< "\$ALL_NODES"
{
    printf '{"inference_metrics":'
$inference_metrics_command
    printf '}\n'
} > "\$inference_metrics_config"
gym_config_args+=(--config "\$inference_metrics_config")

# +uv_venv_dir=/opt/uv_venvs is from the container.
# +skip_venv_if_present=true will reuse the venvs baked into the container if possible.
# ++use_absolute_ip=true: Necessary for communication between harness in sandbox and Gym model servers
# ++upload_rollouts=false: Rollouts file is massive. We leave on the cluster.
# global_aiohttp_connector_limit_per_host: 16k concurrent requests should be enough. We can raise further if our inference is efficient enough to support.
# port_range_low, port_range_high: Move into ephemeral ports
# We add the sandbox_utils and policy_model_override yamls so users don't need to add them on every invocation
gym eval run \
    $eval_arguments \
    "\${gym_config_args[@]}" \
    +wandb_project=$USER-gym-eval \
    +wandb_name=\$experiment_name \
    +uv_venv_dir=/opt/uv_venvs \
    +nemo_gym_log_dir=results/\$experiment_name/logs \
    +skip_venv_if_present=true \
    ++output_jsonl_fpath=\$rollouts_fpath \
    ++overwrite_metrics_conflicts=true \
    ++split=benchmark \
    ++use_absolute_ip=true \
    ++reuse_existing_data_preparation=true \
    ++policy_base_url=http://\$(getent hosts "\$ROUTER_NODE" | awk 'NR == 1 {print \$1}'):$ROUTER_SERVER_PORT/v1 \
    ++policy_api_key=dummy_api_key \
    ++policy_model_name=$MODEL_NAME \
    ++upload_rollouts=false \
    ++global_aiohttp_connector_limit_per_host=16384 \
    ++port_range_low=63000 \
    ++port_range_high=64000 \
    "\${GYM_MODEL_PARAMS[@]}" \
    ++model_endpoint_readiness_timeout_seconds=$ROUTER_WORKER_STARTUP_TIMEOUT_SECONDS


if (( $EXPORT_TO_CSV )); then
    python benchmarks/nemotron_3.5_super/export_to_csv.py \
        --model-path $MODEL \
        --jsonl-fpath-base \$(realpath "\${rollouts_fpath%.jsonl}")

    if (( $EXPORT_CSV_TO_MODEL_DIR )); then
        cp "\${rollouts_fpath%.jsonl}_export.csv" $MODEL/export.csv
    fi
fi

EOF
)

vllm_command=$(cat <<EOF
#!/bin/bash

set -euo pipefail

# Generic vLLM environment variables.
export VLLM_USE_FASTOKENS=1
export VLLM_CACHE_INVENTORY_INTERVAL=$VLLM_CACHE_INVENTORY_INTERVAL
export VLLM_ENGINE_READY_TIMEOUT_S="$VLLM_ENGINE_READY_TIMEOUT_S"

# @bxyu-nvidia: This timeout keep_alive helps reduce connection reset errors between vllm-router and the prefill/decode instances.
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=180

# TODO @bxyu-nvidia: Unfortunately there's an accuracy issue with the rust frontend in vLLM 0.29.0, around 1-2% delta on SWE Verified.
# export VLLM_USE_RUST_FRONTEND=1

# NIXL needs CUDA transports for cross-node GPU KV transfer. Preserve explicit
# cluster overrides instead of forcing the HSG transport/device selection.
export UCX_TLS="\${UCX_TLS-rc_x,rc,dc_x,dc,cuda_copy,cuda_ipc}"
export UCX_RNDV_SCHEME="\${UCX_RNDV_SCHEME-get_zcopy}"
export UCX_RNDV_THRESH="\${UCX_RNDV_THRESH-0}"
export UCX_NET_DEVICES="\${UCX_NET_DEVICES-mlx5_0,mlx5_1,mlx5_3,mlx5_4}"

# Helpful NCCL env vars to set on modern clusters.
export NCCL_CUMEM_ENABLE="\${NCCL_CUMEM_ENABLE-1}"
export NCCL_MNNVL_ENABLE="\${NCCL_MNNVL_ENABLE-1}"
export NCCL_NVLS_ENABLE="\${NCCL_NVLS_ENABLE-1}"

export ENABLE_MOONCAKE=$ENABLE_MOONCAKE
export MOONCAKE_CACHE_TRACE=$MOONCAKE_CACHE_TRACE
export VLLM_ENGINES_PER_NODE=$VLLM_ENGINES_PER_NODE
source "$VLLM_CONFIG"
engines_per_node=$VLLM_PREFILL_ENGINES_PER_NODE
if [[ "$VLLM_MODE" == pd ]] && (( SLURM_PROCID >= $NUM_PREFILL_NODES )); then
    engines_per_node=$VLLM_DECODE_ENGINES_PER_NODE
fi

if [[ -f /opt/flashinfer-autotune-cache/warmed-manifest.json ]]; then
    python3 -c "\$warm_cache_helper" inspect
fi

baked_cache=/opt/flashinfer-autotune-cache
if [[ -n "$SAVE_WARMED_CONTAINER" || -f "\$baked_cache/.baked" ]]; then
    export VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR="\$baked_cache"
    mkdir -p "\$baked_cache"
    echo "Using image-local FlashInfer autotune cache: \$baked_cache on \$(hostname)"
fi
if [[ -n "$SAVE_WARMED_CONTAINER" || -f "\$baked_cache/.startup-plans-baked" ]]; then
    export VLLM_CACHE_ROOT=/opt/vllm-cache
    export VLLM_ENABLE_STARTUP_PLAN="\${VLLM_ENABLE_STARTUP_PLAN:-1}"
    echo "Using image-local vLLM startup plans: \$VLLM_CACHE_ROOT/startup_plan on \$(hostname)"
fi
if [[ -n "$SAVE_WARMED_CONTAINER" ]]; then
    PROFILE_PREFILL=0
    PROFILE_DECODE=0
    export VLLM_ENABLE_STARTUP_PLAN=1
    # Keep every worker's runtime JIT output inside its named container. The
    # export step collects these libraries from all nodes and installs them as AOT.
    export FLASHINFER_WORKSPACE_BASE=/opt/flashinfer-warmup-workspace
    touch "\$baked_cache/.warmup-start"
fi

# Custom images contain patched AOT kernels and their build-time smoke check.
# Do this once on every node before any prefill/decode/headless workers fork.
flashinfer_manifest=/opt/flashinfer-build.env
if [[ -f "\$flashinfer_manifest" ]]; then
    if ! grep -qx 'FLASHINFER_REPLAY_VERIFIED=1' "\$flashinfer_manifest"; then
        echo "ERROR: Rebuild this image with the updated custom_flashinfer_version.sh (unverified ReplaySSM kernels)." >&2
        exit 1
    fi
    # Retain the caller's cache root, but never reuse a different image build's
    # kernels under the unchanged public FlashInfer version (e.g. 0.7.0.post1).
    flashinfer_build_id=\$(sha256sum "\$flashinfer_manifest")
    flashinfer_build_id=\${flashinfer_build_id%% *}
    export FLASHINFER_WORKSPACE_BASE="\${FLASHINFER_WORKSPACE_BASE:-/tmp}/flashinfer-builds/\$flashinfer_build_id"
    mkdir -p "\$FLASHINFER_WORKSPACE_BASE"
    unset FLASHINFER_DISABLE_JIT
    echo "FlashInfer build=\$flashinfer_build_id workspace=\$FLASHINFER_WORKSPACE_BASE on \$(hostname)"
    FLASHINFER_DISABLE_JIT=1 python3 /opt/verify-flashinfer.py \\
        --verify /opt/flashinfer-warmup.env
elif [[ -f /opt/flashinfer-slim.json ]]; then
    # Slim images invalidate native modules instead of compiling them. A new
    # workspace namespace prevents mounted caches from supplying old binaries.
    flashinfer_build_id=\$(sha256sum /opt/flashinfer-slim.json)
    flashinfer_build_id=\${flashinfer_build_id%% *}
    export FLASHINFER_WORKSPACE_BASE="\${FLASHINFER_WORKSPACE_BASE:-/tmp}/flashinfer-builds/\$flashinfer_build_id"
    mkdir -p "\$FLASHINFER_WORKSPACE_BASE"
    unset FLASHINFER_DISABLE_JIT
    echo "FlashInfer slim build=\$flashinfer_build_id workspace=\$FLASHINFER_WORKSPACE_BASE on \$(hostname)"
fi

# Restore FlashInfer CuTe objects after resolving the image's workspace namespace.
# Each module retains its source/compiler metadata; changed kernels still rebuild.
if [[ -d "\$baked_cache/flashinfer_cute" ]]; then
    python3 -c "\$warm_cache_helper" restore
fi

# CuTe-DSL has its own cache, separate from the FlashInfer native module cache.
prims_cache=/opt/prims-cute-cache
if [[ -n "$SAVE_WARMED_CONTAINER" || -f "\$baked_cache/.cute-cache-baked" ]]; then
    # Set before workers import CuTe. Export/install merges this exact directory
    # across nodes, including Prims GEMMs compiled by either PD role.
    export CUTE_DSL_CACHE_DIR="\$prims_cache"
    export CUTE_DSL_DISABLE_FILE_CACHING=False
    mkdir -p "\$CUTE_DSL_CACHE_DIR"
    echo "Using image-local CuTe-DSL cache: \$CUTE_DSL_CACHE_DIR on \$(hostname)"
elif [[ -f "\$prims_cache/.warmed" && -f "\$flashinfer_manifest" ]] && \\
    grep -qx "FLASHINFER_SHA=\$(cat "\$prims_cache/.warmed")" "\$flashinfer_manifest"; then
    export CUTE_DSL_CACHE_DIR="\${CUTE_DSL_CACHE_DIR:-\$prims_cache}"
    export CUTE_DSL_DISABLE_FILE_CACHING="\${CUTE_DSL_DISABLE_FILE_CACHING:-False}"
    echo "Using Prims CuTe-DSL cache: \$CUTE_DSL_CACHE_DIR"
fi

# Increase the number of file descriptors to 65k
if [[ \$(ulimit -Hn) == "unlimited" ]] || [[ 65535 -lt \$(ulimit -Hn) ]]; then
  ulimit -Sn 65535
fi

this_node_hostname=\$(hostname)
read -r -a nodes <<< "\$ALL_NODES"

# Form independent DP groups within each pool using its model-configured sizes.
# Each node serves its local ranks; router endpoints, readiness, and metrics cover every node.
# Multiple independent engines deliberately replace the model's DP arguments,
# and coupled mode manages both tiers' ranks separately below.
configure_pd_group() {
    local role=\$1 pool_nodes=\$2 first_node=\$3 rpc_port=\$4 engines=\$5
    shift 5
    pd_distributed_args=()
    if (( engines != 1 )); then
        return
    fi
    local dp_size=1 dp_local="" dp_option="" arg
    local nodes_per_group node_index group_head start_rank
    local pool_setting=NUM_DECODE_NODES
    if [[ "\$role" == Prefill ]]; then
        pool_setting=NUM_PREFILL_NODES
    fi
    for arg in "\$@"; do
        if [[ -n "\$dp_option" ]]; then
            printf -v "\$dp_option" '%s' "\$arg"
            dp_option=""
            continue
        fi
        case "\$arg" in
            (--data-parallel-size|-dp) dp_option=dp_size ;;
            (--data-parallel-size=*|-dp=*) dp_size=\${arg#*=} ;;
            (--data-parallel-size-local|-dpl) dp_option=dp_local ;;
            (--data-parallel-size-local=*|-dpl=*) dp_local=\${arg#*=} ;;
        esac
    done
    dp_local=\${dp_local:-\$dp_size}
    if [[ -n "\$dp_option" || ! "\$dp_size" =~ ^[1-9][0-9]*$ || ! "\$dp_local" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: \$role DP sizes must be positive integers." >&2
        exit 1
    fi
    if (( dp_size < dp_local || dp_size % dp_local != 0 )); then
        echo "ERROR: \$role data-parallel-size must be a multiple of data-parallel-size-local." >&2
        exit 1
    fi
    if (( dp_size > dp_local )); then
        nodes_per_group=\$(( dp_size / dp_local ))
        if (( pool_nodes % nodes_per_group != 0 )); then
            echo "ERROR: \$pool_setting must be a multiple of the \$role DP group node count." >&2
            exit 1
        fi
        if [[ "$ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE" != 1 ]]; then
            echo "ERROR: Multi-node \$role DP requires ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE=1; vLLM balances local ranks." >&2
            exit 1
        fi
        if (( SLURM_PROCID >= first_node && SLURM_PROCID < first_node + pool_nodes )); then
            node_index=\$(( SLURM_PROCID - first_node ))
            group_head=\$(( first_node + node_index / nodes_per_group * nodes_per_group ))
            start_rank=\$(( node_index % nodes_per_group * dp_local ))
            pd_distributed_args=(
                --data-parallel-start-rank "\$start_rank"
                --data-parallel-address "\${nodes[group_head]}"
                --data-parallel-rpc-port "\$rpc_port"
            )
            echo "\$role DP group head=\${nodes[group_head]} start_rank=\$start_rank size=\$dp_size local_size=\$dp_local"
        fi
    fi
}
prefill_distributed_args=()
decode_distributed_args=()
if [[ "$VLLM_MODE" == pd && "$VLLM_PD_DEPLOYMENT_MODE" == independent ]]; then
    configure_pd_group Prefill $NUM_PREFILL_NODES 0 $PREFILL_DP_RPC_PORT $VLLM_PREFILL_ENGINES_PER_NODE \
        \${VLLM_COMMON_ARGS[@]+"\${VLLM_COMMON_ARGS[@]}"} \${VLLM_PREFILL_ARGS[@]+"\${VLLM_PREFILL_ARGS[@]}"}
    prefill_distributed_args=(\${pd_distributed_args[@]+"\${pd_distributed_args[@]}"})
    configure_pd_group Decode $NUM_DECODE_NODES $NUM_PREFILL_NODES $DECODE_DP_RPC_PORT $VLLM_DECODE_ENGINES_PER_NODE \
        \${VLLM_COMMON_ARGS[@]+"\${VLLM_COMMON_ARGS[@]}"} \${VLLM_DECODE_ARGS[@]+"\${VLLM_DECODE_ARGS[@]}"}
    decode_distributed_args=(\${pd_distributed_args[@]+"\${pd_distributed_args[@]}"})
fi

# Form independent aggregated DP groups from consecutive nodes. Each node serves
# its local ranks; the router, health checks, and metrics use every node's API.
aggregated_distributed_args=()
if [[ "$VLLM_MODE" == aggregated ]] && (( $VLLM_ENGINES_PER_NODE == 1 )); then
    aggregated_dp_size=1
    aggregated_dp_local=""
    aggregated_dp_option=""
    if declare -p VLLM_AGGREGATED_ARGS &>/dev/null; then
        dp_args=(\${VLLM_COMMON_ARGS[@]+"\${VLLM_COMMON_ARGS[@]}"} \${VLLM_AGGREGATED_ARGS[@]+"\${VLLM_AGGREGATED_ARGS[@]}"})
    else
        dp_args=(\${VLLM_COMMON_ARGS[@]+"\${VLLM_COMMON_ARGS[@]}"} \${VLLM_PREFILL_ARGS[@]+"\${VLLM_PREFILL_ARGS[@]}"})
    fi
    for arg in \${dp_args[@]+"\${dp_args[@]}"}; do
        if [[ -n "\$aggregated_dp_option" ]]; then
            printf -v "\$aggregated_dp_option" '%s' "\$arg"
            aggregated_dp_option=""
            continue
        fi
        case "\$arg" in
            (--data-parallel-size|-dp) aggregated_dp_option=aggregated_dp_size ;;
            (--data-parallel-size=*|-dp=*) aggregated_dp_size=\${arg#*=} ;;
            (--data-parallel-size-local|-dpl) aggregated_dp_option=aggregated_dp_local ;;
            (--data-parallel-size-local=*|-dpl=*) aggregated_dp_local=\${arg#*=} ;;
        esac
    done
    aggregated_dp_local=\${aggregated_dp_local:-\$aggregated_dp_size}
    if [[ -n "\$aggregated_dp_option" || ! "\$aggregated_dp_size" =~ ^[1-9][0-9]*$ || ! "\$aggregated_dp_local" =~ ^[1-9][0-9]*$ ]]; then
        echo 'ERROR: Aggregated DP sizes must be positive integers.' >&2
        exit 1
    fi
    if (( aggregated_dp_size < aggregated_dp_local || aggregated_dp_size % aggregated_dp_local != 0 )); then
        echo 'ERROR: Aggregated data-parallel-size must be a multiple of data-parallel-size-local.' >&2
        exit 1
    fi
    if (( aggregated_dp_size > aggregated_dp_local )); then
        if [[ "$VLLM_AGGREGATED_MULTINODE" != 0 ]]; then
            echo 'ERROR: Aggregated DP groups cannot be combined with VLLM_AGGREGATED_MULTINODE.' >&2
            exit 1
        fi
        dp_nodes_per_group=\$(( aggregated_dp_size / aggregated_dp_local ))
        if (( $NUM_NODES % dp_nodes_per_group != 0 )); then
            echo 'ERROR: NUM_NODES must be a multiple of the aggregated DP group node count.' >&2
            exit 1
        fi
        if [[ "$ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE" != 1 ]]; then
            echo 'ERROR: Aggregated DP groups require ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE=1; vLLM balances local ranks.' >&2
            exit 1
        fi
        dp_group_head=\$(( SLURM_PROCID / dp_nodes_per_group * dp_nodes_per_group ))
        aggregated_distributed_args=(
            --data-parallel-start-rank "\$(( SLURM_PROCID % dp_nodes_per_group * aggregated_dp_local ))"
            --data-parallel-address "\${nodes[dp_group_head]}"
            --data-parallel-rpc-port $PREFILL_DP_RPC_PORT
        )
        echo "Aggregated DP group head=\${nodes[dp_group_head]} start_rank=\$(( SLURM_PROCID % dp_nodes_per_group * aggregated_dp_local )) size=\$aggregated_dp_size local_size=\$aggregated_dp_local"
    fi
fi

# The model config can opt prefill into a short, API-triggered GPU trace.
# Keep profiler setup here so decode, evaluation, and aggregated workers are unaffected.
profiler_pid=""
trigger_pid=""
cleanup_prefill_profile() {
    if [[ -n "\$trigger_pid" ]]; then
        kill "\$trigger_pid" 2>/dev/null || true
        wait "\$trigger_pid" 2>/dev/null || true
        trigger_pid=""
    fi
    if [[ -n "\$profiler_pid" ]]; then
        kill "\$profiler_pid" 2>/dev/null || true
        wait "\$profiler_pid" 2>/dev/null || true
        profiler_pid=""
    fi
}

trigger_profile() {
    local url="http://\$this_node_hostname:\$profile_port"
    local router_url="http://\${nodes[0]}:$ROUTER_SERVER_PORT"
    local deadline=\$(( SECONDS + $ROUTER_WORKER_STARTUP_TIMEOUT_SECONDS ))
    # A prefill engine may become ready well before decode. Wait for the main
    # router to report healthy workers before starting the profiling delay.
    until curl --noproxy '*' --silent --fail --max-time 5 "\$router_url/health" >/dev/null; do
        if (( SECONDS >= deadline )); then
            echo "WARNING: Timed out waiting for \$router_url/health; no \$role profile captured." >&2
            return 1
        fi
        sleep 1
    done
    echo "\$role profiling: router \$router_url ready; capturing in \$profile_delay seconds." >&2
    # Short sleeps let teardown cancel the trigger without leaving a long-lived sleep process.
    deadline=\$(( SECONDS + 10#\$profile_delay ))
    while (( SECONDS < deadline )); do sleep 1; done
    if [[ -n "\$min_running" ]]; then
        # Wait for real load so the capture lands in the busy window, not on idle steps.
        echo "\$role profiling: waiting for at least \$min_running running requests on \$url." >&2
        deadline=\$(( SECONDS + 3600 ))
        until (( \$(curl --noproxy '*' --silent --max-time 5 "\$url/metrics" |
            awk '/^vllm:num_requests_running[{ ]/ {s += \$NF} END {printf "%d", s}') >= min_running )); do
            if (( SECONDS >= deadline )); then
                echo "WARNING: \$url never reached \$min_running running requests; no \$role profile captured." >&2
                return 1
            fi
            sleep 1
        done
    fi
    if curl --noproxy '*' --silent --show-error --fail --max-time 120 \
        -X POST "\$url/start_profile" >/dev/null; then
        echo "\$role profiling: capture started on \$url (worker-step limit: \$steps)." >&2
    else
        echo "WARNING: Could not start \$role profile on \$url; serving continues." >&2
        return 1
    fi
}

ensure_nsys() {
    if command -v nsys >/dev/null 2>&1; then return; fi
    if [[ \$(id -u) != 0 ]] || ! command -v apt-get >/dev/null 2>&1; then
        echo "ERROR: Installing Nsight Systems requires root inside an Ubuntu container; otherwise preinstall nsys in the image." >&2
        return 1
    fi
    local ID="" VERSION_ID="" arch
    source /etc/os-release
    if [[ "\$ID" != ubuntu ]]; then
        echo "ERROR: Automatic Nsight Systems installation supports Ubuntu; preinstall nsys for \$ID." >&2
        return 1
    fi
    arch=\$(dpkg --print-architecture)
    if [[ "\$arch" != arm64 && "\$arch" != amd64 ]]; then
        echo "ERROR: Unsupported Nsight Systems architecture: \$arch." >&2
        return 1
    fi
    echo "Profiling: installing Nsight Systems CLI for Ubuntu \$VERSION_ID / \$arch." >&2
    # NVIDIA's devtools repository provides both the Arm SBSA and x86 CLI.
    # Install only in this worker's container; existing nsys installations are reused.
    if ! (
        export DEBIAN_FRONTEND=noninteractive
        apt-get update &&
        apt-get install -y --no-install-recommends wget gnupg ca-certificates &&
        mkdir -p /usr/share/keyrings &&
        wget -qO- --timeout=30 --tries=3 \
            https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/7fa2af80.pub \
            | gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-devtools-keyring.gpg &&
        printf '%s\\n' "deb [signed-by=/usr/share/keyrings/nvidia-devtools-keyring.gpg] https://developer.download.nvidia.com/devtools/repos/ubuntu\${VERSION_ID//./}/\$arch/ /" \
            | tee /etc/apt/sources.list.d/nvidia-devtools.list >/dev/null &&
        apt-get update &&
        apt-get install -y --no-install-recommends nsight-systems-cli curl
    ); then
        echo "ERROR: Nsight Systems installation failed; check container write permissions and access to the Ubuntu/NVIDIA package repositories." >&2
        return 1
    fi
    hash -r
    if ! command -v nsys >/dev/null 2>&1; then
        echo "ERROR: Nsight Systems installation completed but nsys is still missing from PATH." >&2
        return 1
    fi
    nsys --version
}

serve_prefill() {
    if [[ -n "\${PREFILL_FLASHINFER_DUMP_DIR:-}" ]]; then
        export VLLM_FLASHINFER_DUMP_DIR="\$PREFILL_FLASHINFER_DUMP_DIR"
        # Validate vLLM's hook against the installed, unmodified FlashInfer.
        python -c 'import vllm; import flashinfer.api_logging as api; assert getattr(api, "_vllm_capture_installed", False), "vLLM FlashInfer capture hook missing"'
        # Graph replay/compiled fusion would hide Python API invocations.
        set -- "\$@" --enforce-eager
        echo "FlashInfer capture: first 10 calls per API per worker in real forwards >16384 tokens; eager prefill; output=\$VLLM_FLASHINFER_DUMP_DIR" >&2
    fi
    serve_profiled prefill "\$@"
}
serve_decode() { serve_profiled decode "\$@"; }

# Role-specific settings: PROFILE_<ROLE>, <ROLE>_PROFILE_STEPS, <ROLE>_PROFILE_DELAY_SECONDS,
# <ROLE>_PROFILE_DIR and <ROLE>_PROFILE_MIN_RUNNING, where ROLE is PREFILL or DECODE.
serve_profiled() {
    local role=\$1 profile_port=\$2
    shift 2
    local prefix=\${role^^}
    local enabled_var="PROFILE_\$prefix" steps_var="\${prefix}_PROFILE_STEPS"
    local delay_var="\${prefix}_PROFILE_DELAY_SECONDS" dir_var="\${prefix}_PROFILE_DIR"
    local running_var="\${prefix}_PROFILE_MIN_RUNNING"
    if [[ "\${!enabled_var:-0}" != 1 ]]; then
        vllm serve "\$@"
        return
    fi
    local steps="\${!steps_var:-20}"
    if [[ ! "\$steps" =~ ^[1-9][0-9]*\$ ]]; then
        echo "ERROR: \$steps_var must be a positive integer." >&2
        return 1
    fi
    local profile_delay="\${!delay_var:-300}"
    if [[ "\$profile_delay" != manual && ! "\$profile_delay" =~ ^[0-9]+\$ ]]; then
        echo "ERROR: \$delay_var must be a nonnegative integer or manual." >&2
        return 1
    fi
    local min_running="\${!running_var:-}"
    if [[ -n "\$min_running" && ! "\$min_running" =~ ^[1-9][0-9]*\$ ]]; then
        echo "ERROR: \$running_var must be a positive integer." >&2
        return 1
    fi
    local mode_var="\${prefix}_PROFILE_MODE"
    local -a trace_args
    case "\${!mode_var:-full}" in
        full)
            # Sample only this engine's GPU mask, including UUIDs and TP groups, so
            # concurrent profilers do not all collect counters from the same GPUs.
            trace_args=(--trace=cuda,nvtx,osrt,nccl,cublas,cublas-verbose
                --nccl-trace=all --pytorch=functions-trace-shapes
                --gpu-metrics-devices=cuda-visible
                --sample=process-tree --cpuctxsw=none
                --cudabacktrace=all --python-backtrace=cuda --python-sampling=true
                --cuda-graph-trace=node) ;;
        light)
            # Low overhead for timing CPU-side launches: no backtraces, sampling or per-node graph tracing.
            trace_args=(--trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=graph) ;;
        *)
            echo "ERROR: \$mode_var must be full or light." >&2
            return 1 ;;
    esac
    local api_worker=1 arg
    for arg in "\$@"; do
        if [[ "\$arg" == --headless ]]; then api_worker=0; fi
    done
    ensure_nsys || return 1
    if [[ "\$profile_delay" != manual ]] && (( api_worker )) && ! command -v curl >/dev/null 2>&1; then
        echo "ERROR: Automatic \$role profiling requires curl in the vLLM container." >&2
        return 1
    fi
    local profile_dir="\${!dir_var:-\${SLURM_SUBMIT_DIR:-\$PWD}/results/nsys}"
    mkdir -p "\$profile_dir"
    # Background coupled heads and independent engines own their profiler/trigger.
    # The parent shell owns router and Mooncake cleanup.
    if (( BASH_SUBSHELL > 0 )); then
        trap cleanup_prefill_profile EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM
    fi
    # Trace graph nodes and child TP workers. 'stop' ends collection without
    # shutting down the serving process; this captures one window per launch.
    VLLM_WORKER_MULTIPROC_METHOD=spawn nsys profile "\${trace_args[@]}" \
        --trace-fork-before-exec=true \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        --output "\$profile_dir/\$role-\$SLURM_JOB_ID-\$this_node_hostname-port\$profile_port-%p" \
        vllm serve "\$@" \
        --profiler-config "{\"profiler\":\"cuda\",\"max_iterations\":\$steps}" &
    profiler_pid=\$!
    # Coupled headless ranks are profiled through their tier's API head.
    if [[ "\$profile_delay" != manual ]] && (( api_worker )); then
        trigger_profile &
        trigger_pid=\$!
    fi
    local status=0
    wait "\$profiler_pid" || status=\$?
    profiler_pid=""
    cleanup_prefill_profile
    return "\$status"
}

mooncake_pid=""
mooncake_owner_pid=""
mooncake_disk_dir=""
cleanup_worker_services() {
    cleanup_prefill_profile
    if [[ -n "\$mooncake_owner_pid" ]]; then
        kill "\$mooncake_owner_pid" 2>/dev/null || true
        wait "\$mooncake_owner_pid" 2>/dev/null || true
        mooncake_owner_pid=""
    fi
    if [[ -n "\$mooncake_disk_dir" ]]; then
        rm -rf -- "\$mooncake_disk_dir"
        mooncake_disk_dir=""
    fi
    if [[ -n "\$mooncake_pid" ]]; then
        kill "\$mooncake_pid" 2>/dev/null || true
        wait "\$mooncake_pid" 2>/dev/null || true
    fi
}

# Cover setup failures and headless workers before serving-mode traps take over.
trap cleanup_worker_services EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if (( ENABLE_MOONCAKE )); then
    export MOONCAKE_DEVICE_NAMES="\${MOONCAKE_DEVICE_NAMES-mlx5_0,mlx5_1,mlx5_3,mlx5_4}"
    # An explicit empty value means discovery, not the HSG fallback. By default,
    # keep the transfer-engine filter in sync with the connector and owner.
    export MC_TE_FILTERS="\${MC_TE_FILTERS-\$MOONCAKE_DEVICE_NAMES}"
    if [[ ! "\$MOONCAKE_DEVICE_NAMES" =~ ^[a-zA-Z0-9_.,-]*$ ]]; then
        echo "ERROR: MOONCAKE_DEVICE_NAMES must be comma-separated RDMA device names, or empty for discovery." >&2
        exit 1
    fi
    export MOONCAKE_CONFIG_PATH="\${MOONCAKE_CONFIG_PATH:-/tmp/mooncake-\$SLURM_JOB_ID/config.json}"
    mkdir -p "\$(dirname "\$MOONCAKE_CONFIG_PATH")"
    cat > "\$MOONCAKE_CONFIG_PATH" <<MOONCAKE_CONFIG
{
  "mode": "$mooncake_mode",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "\${nodes[0]}:50051",
  "global_segment_size": $mooncake_global_segment_size,
  "local_buffer_size": "4GB",
  "protocol": "rdma",
  "device_name": "\$MOONCAKE_DEVICE_NAMES",
  "enable_offload": $mooncake_enable_offload
}
MOONCAKE_CONFIG

    # Use Mooncake and its native dependencies already installed in the image.
    mooncake_manifest=/opt/mooncake-build.env
    if [[ -f "\$mooncake_manifest" ]]; then
        echo "Using image-local Mooncake build:"
        cat "\$mooncake_manifest"
    fi
    python3 -c 'from mooncake.engine import TransferEngine; from mooncake.store import MooncakeDistributedStore'

    # @bxyu-nvidia: Need these for mooncake connector on GB200 https://github.com/vllm-project/vllm/blob/main/docs/features/mooncake_connector_usage.md#environment-variables
    export WITH_NVIDIA_PEERMEM="\${WITH_NVIDIA_PEERMEM-0}"

    if (( SLURM_PROCID == 0 )); then
        # Removal summaries use LOG(INFO), including without disk offload.
        mooncake_log_level=$mooncake_minloglevel
        if [[ "\${MOONCAKE_CACHE_TRACE:-0}" == 1 ]]; then
            mooncake_log_level=0
        fi
        echo "Starting mooncake_master on \${nodes[0]}"
        mooncake_master \
            -rpc_port=50051 \
            -enable_offload=$mooncake_enable_offload \
            -rpc_thread_num=4 \
            -metrics_port=9003 \
            -eviction_high_watermark_ratio=$mooncake_eviction_high_watermark \
            -eviction_ratio=0.1 \
            -minloglevel=\$mooncake_log_level \
            -enable_metric_reporting=$mooncake_metric_reporting \
            -default_kv_lease_ttl=$MOONCAKE_DEFAULT_KV_LEASE_TTL \
            -logtostderr &
        mooncake_pid=\$!
    fi

    mooncake_health_url="http://\${nodes[0]}:9003/health"
    mooncake_deadline=\$(( SECONDS + 120 ))
    echo "Waiting for Mooncake master at \$mooncake_health_url"
    until curl --fail --silent --noproxy '*' --connect-timeout 2 --max-time 5 \
        --output /dev/null "\$mooncake_health_url"; do
        if [[ -n "\$mooncake_pid" ]] && ! kill -0 "\$mooncake_pid" 2>/dev/null; then
            echo "mooncake_master exited during startup" >&2
            exit 1
        fi
        if (( SECONDS >= mooncake_deadline )); then
            echo "Timed out waiting for Mooncake master at \$mooncake_health_url" >&2
            exit 1
        fi
        sleep 1
    done
    echo "Mooncake master is ready"

    if (( $ENABLE_MOONCAKE_DISK_OFFLOAD )); then
        # Fail before allocating the owner pool if the bind mount is not disk-backed.
        disk_fs=\$(findmnt -n -T $MOONCAKE_SSD_PATH -o FSTYPE)
        if [[ "\$disk_fs" =~ ^(tmpfs|ramfs|overlay|nfs|nfs4|lustre)\$ ]]; then
            echo "ERROR: $MOONCAKE_SSD_PATH must be node-local disk storage; found \$disk_fs." >&2
            exit 1
        fi
        disk_quota_bytes=\$(($MOONCAKE_DISK_QUOTA_GIB * 1024 * 1024 * 1024))
        python3 - "\$disk_quota_bytes" <<'DISK_CHECK'
import shutil
import sys
free = shutil.disk_usage('$MOONCAKE_SSD_PATH').free
quota = int(sys.argv[1])
if quota > free:
    raise SystemExit(f'Mooncake SSD quota {quota} bytes exceeds free space {free}; lower MOONCAKE_DISK_QUOTA_GIB')
DISK_CHECK
        mooncake_disk_dir=\$(mktemp -d "$MOONCAKE_SSD_PATH/mooncake-\$SLURM_JOB_ID-\${SLURM_RESTART_COUNT:-0}.XXXXXX")
        export MOONCAKE_OFFLOAD_FILE_STORAGE_PATH="\$mooncake_disk_dir"
        export MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR=bucket_storage_backend
        # Drain pending SSD persistence promptly so RAM replicas become evictable.
        export MOONCAKE_OFFLOAD_HEARTBEAT_INTERVAL_SECONDS=1
        export MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru
        export MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE="\$disk_quota_bytes"
        export MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES="\$disk_quota_bytes"
        export MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES="\$disk_quota_bytes"
        # Shared owner capacity; retain the connector's 1280 MiB batch budget.
        export MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=$MOONCAKE_OWNER_RESTORE_BUFFER_BYTES
        export MOONCAKE_OFFLOAD_WRITE_WORKERS=$MOONCAKE_OFFLOAD_WRITE_WORKERS
        owner_ip=\$(python3 -c 'from vllm.utils.network_utils import get_ip; print(get_ip())')
        # The preferred segment is the TransferEngine address, NOT the client RPC port.
        export MOONCAKE_PREFERRED_SEGMENT="\$owner_ip:50053"
        echo "Starting Mooncake SSD owner on \$this_node_hostname: segment=\$MOONCAKE_PREFERRED_SEGMENT, CPU=$MOONCAKE_CPU_CACHE_GIB GiB, disk=\$mooncake_disk_dir, quota=\$disk_quota_bytes bytes, restore_buffer=$MOONCAKE_OWNER_RESTORE_BUFFER_BYTES bytes, write_workers=$MOONCAKE_OFFLOAD_WRITE_WORKERS"
        mooncake_client \\
            --host="\$MOONCAKE_PREFERRED_SEGMENT" \\
            --port=50052 \\
            --master_server_address="\${nodes[0]}:50051" \\
            --metadata_server=P2PHANDSHAKE \\
            --protocol=rdma \\
            --device_names="\$MOONCAKE_DEVICE_NAMES" \\
            --global_segment_size=$((MOONCAKE_CPU_CACHE_GIB * 1024 * 1024 * 1024)) \\
            --enable_offload=true \\
            --enable_http_server=true \\
            --http_port=9300 \\
            --threads=4 \\
            --logtostderr &
        mooncake_owner_pid=\$!
        # The client RPC server starts only after pool/SSD initialization succeeds.
        python3 - "\$owner_ip" "\$mooncake_owner_pid" <<'OWNER_READY'
import os
import socket
import sys
import time
host, pid = sys.argv[1], int(sys.argv[2])
deadline = time.monotonic() + 180
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        raise SystemExit('Mooncake SSD owner exited during startup; inspect its logs above')
    try:
        with socket.create_connection((host, 50052), timeout=1):
            break
    except OSError:
        time.sleep(1)
else:
    raise SystemExit('Mooncake SSD owner did not become ready within 180 seconds')
OWNER_READY
        kill -0 "\$mooncake_owner_pid"
        echo "Mooncake SSD owner is ready on \$this_node_hostname"
    fi
fi

router_common_args=(--log-level error --prometheus-host 0.0.0.0 --prometheus-port $ROUTER_METRICS_PORT)
read -r -a router_extra_args <<< $(printf '%q' "${ROUTER_ARGS:-}")
if (( \${#router_extra_args[@]} )); then
    router_common_args+=("\${router_extra_args[@]}")
fi

set_headless_args() {
    # Model configs tune API processes for serving ranks. Headless ranks
    # reject this option, whether supplied as two arguments or with '='.
    headless_args=()
    while (( \$# )); do
        if [[ "\$1" == --api-server-count ]]; then
            shift 2
        elif [[ "\$1" == --api-server-count=* ]]; then
            shift
        else
            headless_args+=("\$1")
            shift
        fi
    done
}

if [[ "$VLLM_MODE" == pd && "$VLLM_PD_DEPLOYMENT_MODE" == coupled ]]; then
    PREFILL_HEAD=\${nodes[0]}
    DECODE_HEAD=\${nodes[$NUM_PREFILL_NODES]}

    # A node can own multiple DP ranks (e.g. TP1/local DP4). Scale the tier
    # size and each node's starting rank rather than treating node IDs as ranks.
    if (( SLURM_PROCID < $NUM_PREFILL_NODES )); then
        coupled_role_args=(\${VLLM_PREFILL_ARGS[@]+"\${VLLM_PREFILL_ARGS[@]}"})
        coupled_nodes=$NUM_PREFILL_NODES
        coupled_node_rank=\$SLURM_PROCID
    else
        coupled_role_args=(\${VLLM_DECODE_ARGS[@]+"\${VLLM_DECODE_ARGS[@]}"})
        coupled_nodes=$NUM_DECODE_NODES
        coupled_node_rank=\$(( SLURM_PROCID - $NUM_PREFILL_NODES ))
    fi
    coupled_dp_local=1
    coupled_dp_pending=0
    for arg in \${VLLM_COMMON_ARGS[@]+"\${VLLM_COMMON_ARGS[@]}"} \${coupled_role_args[@]+"\${coupled_role_args[@]}"}; do
        if (( coupled_dp_pending )); then
            coupled_dp_local=\$arg
            coupled_dp_pending=0
            continue
        fi
        case "\$arg" in
            (--data-parallel-size-local|-dpl) coupled_dp_pending=1 ;;
            (--data-parallel-size-local=*|-dpl=*) coupled_dp_local=\${arg#*=} ;;
        esac
    done
    if (( coupled_dp_pending )) || [[ ! "\$coupled_dp_local" =~ ^[1-9][0-9]*$ ]]; then
        echo 'ERROR: Coupled data-parallel-size-local must be a positive integer.' >&2
        exit 1
    fi
    coupled_dp_size=\$(( coupled_nodes * coupled_dp_local ))
    coupled_dp_start_rank=\$(( coupled_node_rank * coupled_dp_local ))

    if (( SLURM_PROCID == 0 )); then
        # The first prefill rank owns its tier's API server. The remaining
        # prefill ranks run headless so expert parallelism spans the tier.
        VLLM_NIXL_SIDE_CHANNEL_HOST=\$this_node_hostname \
        VLLM_NIXL_SIDE_CHANNEL_PORT=$PREFILL_VLLM_NIXL_SIDE_CHANNEL_PORT \
        serve_prefill $WORKER_SERVER_PORT "$MODEL" --served-model-name "$MODEL_NAME" "\${VLLM_COMMON_ARGS[@]}" "\${VLLM_PREFILL_ARGS[@]}" \
            --host \$this_node_hostname \
            --port $WORKER_SERVER_PORT \
            --data-parallel-size \$coupled_dp_size \
            --data-parallel-size-local \$coupled_dp_local \
            --data-parallel-address \$PREFILL_HEAD \
            --data-parallel-rpc-port $PREFILL_DP_RPC_PORT \
            --api-server-count 1 \
            &
        prefill_pid=\$!
        coupled_pids=("\$prefill_pid")
        cleanup_coupled_head() {
            local status=\$?
            trap - EXIT INT TERM
            # Signal both local services without delaying failure propagation;
            # the enclosing srun tears down the remaining distributed workers.
            kill "\${coupled_pids[@]}" 2>/dev/null || true
            cleanup_worker_services
            exit "\$status"
        }
        trap cleanup_coupled_head EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM

        vllm-router \
            --prefill-policy $ROUTER_PREFILL_POLICY \
            --decode-policy $ROUTER_DECODE_POLICY \
            --vllm-pd-disaggregation \
            --prefill "http://\$PREFILL_HEAD:$WORKER_SERVER_PORT" \
            --decode "http://\$DECODE_HEAD:$WORKER_SERVER_PORT" \
            --host \$PREFILL_HEAD \
            --port $ROUTER_SERVER_PORT \
            --intra-node-data-parallel-size $ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE \
            --request-timeout-secs 86400 \
            --worker-startup-timeout-secs "$ROUTER_WORKER_STARTUP_TIMEOUT_SECONDS" \
            "\${router_common_args[@]}" &
        router_pid=\$!
        coupled_pids+=("\$router_pid")

        # Monitor both services after readiness. Polling also catches children that
        # exited before monitoring started, which wait -n can otherwise miss.
        while kill -0 "\$prefill_pid" 2>/dev/null && kill -0 "\$router_pid" 2>/dev/null; do
            sleep 1
        done
        failed_role=prefill
        failed_pid=\$prefill_pid
        if kill -0 "\$prefill_pid" 2>/dev/null; then
            failed_role=router
            failed_pid=\$router_pid
        fi
        failed_status=0
        wait "\$failed_pid" || failed_status=\$?
        # Neither service should exit by itself, even with a zero exit status.
        (( failed_status != 0 )) || failed_status=1
        echo "ERROR: \$failed_role process exited after startup (status=\$failed_status)." >&2
        exit "\$failed_status"
    elif (( SLURM_PROCID < $NUM_PREFILL_NODES )); then
        set_headless_args "\${VLLM_COMMON_ARGS[@]}" "\${VLLM_PREFILL_ARGS[@]}"
        VLLM_NIXL_SIDE_CHANNEL_HOST=\$this_node_hostname \
        VLLM_NIXL_SIDE_CHANNEL_PORT=$PREFILL_VLLM_NIXL_SIDE_CHANNEL_PORT \
        serve_prefill $WORKER_SERVER_PORT "$MODEL" --served-model-name "$MODEL_NAME" "\${headless_args[@]}" \
            --headless \
            --data-parallel-size \$coupled_dp_size \
            --data-parallel-size-local \$coupled_dp_local \
            --data-parallel-start-rank \$coupled_dp_start_rank \
            --data-parallel-address \$PREFILL_HEAD \
            --data-parallel-rpc-port $PREFILL_DP_RPC_PORT
    elif (( SLURM_PROCID == $NUM_PREFILL_NODES )); then
        # Decode mirrors prefill with one API rank and headless ranks across
        # the other decode nodes.
        VLLM_NIXL_SIDE_CHANNEL_HOST=\$this_node_hostname \
        VLLM_NIXL_SIDE_CHANNEL_PORT=$DECODE_VLLM_NIXL_SIDE_CHANNEL_PORT \
        serve_decode $WORKER_SERVER_PORT "$MODEL" --served-model-name "$MODEL_NAME" "\${VLLM_COMMON_ARGS[@]}" "\${VLLM_DECODE_ARGS[@]}" \
            --host \$this_node_hostname \
            --port $WORKER_SERVER_PORT \
            --data-parallel-size \$coupled_dp_size \
            --data-parallel-size-local \$coupled_dp_local \
            --data-parallel-address \$DECODE_HEAD \
            --data-parallel-rpc-port $DECODE_DP_RPC_PORT \
            --api-server-count 1
    else
        set_headless_args "\${VLLM_COMMON_ARGS[@]}" "\${VLLM_DECODE_ARGS[@]}"
        VLLM_NIXL_SIDE_CHANNEL_HOST=\$this_node_hostname \
        VLLM_NIXL_SIDE_CHANNEL_PORT=$DECODE_VLLM_NIXL_SIDE_CHANNEL_PORT \
        serve_decode $WORKER_SERVER_PORT "$MODEL" --served-model-name "$MODEL_NAME" "\${headless_args[@]}" \
            --headless \
            --data-parallel-size \$coupled_dp_size \
            --data-parallel-size-local \$coupled_dp_local \
            --data-parallel-start-rank \$coupled_dp_start_rank \
            --data-parallel-address \$DECODE_HEAD \
            --data-parallel-rpc-port $DECODE_DP_RPC_PORT
    fi
else
    router_pid=""
    worker_pids=()
    worker_rpc_dir=""

    cleanup_vllm() {
        local status=\$? child_pid
        local -a child_pids=()
        trap - EXIT INT TERM
        # A signal can arrive after a child starts but before its PID is recorded.
        # Bash's job table includes that child, as well as the router and Mooncake.
        while IFS= read -r child_pid; do
            child_pids+=("\$child_pid")
        done < <(jobs -p)
        if (( \${#child_pids[@]} )); then
            kill "\${child_pids[@]}" 2>/dev/null || true
            wait "\${child_pids[@]}" 2>/dev/null || true
        fi
        if [[ -n "\$worker_rpc_dir" ]]; then
            rm -rf -- "\$worker_rpc_dir"
        fi
        cleanup_worker_services
        exit "\$status"
    }
    trap cleanup_vllm EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM

    serve_independent_engines() {
        local nixl_base_port=\$1
        shift
        local arg skip_value engine_index worker_port service_pid failed_status gpu_start gpu_mask
        local tensor_parallel_size=\$(( 4 / engines_per_node ))
        local dwdp_config=""
        local -a per_engine_args
        local -a visible_gpus engine_args service_pids serve_command
        # Respect the allocation's GPU order, including UUID-based masks.
        IFS=',' read -r -a visible_gpus <<< "\${CUDA_VISIBLE_DEVICES-0,1,2,3}"
        if (( \${#visible_gpus[@]} < 4 )); then
            echo "ERROR: \$engines_per_node independent engines require at least four visible GPUs." >&2
            exit 1
        fi

        # Model configs may specify TP/PP/DP for a full-node replica. Replace
        # those settings in both CLI forms, retaining unrelated model tuning.
        engine_args=()
        skip_value=0
        for arg in "\$@"; do
            if [[ "\$skip_value" == 1 ]]; then
                skip_value=0
                continue
            fi
            if [[ "\$skip_value" == dwdp ]]; then
                dwdp_config=\$arg
                skip_value=0
                continue
            fi
            case "\$arg" in
                (--dwdp-config) skip_value=dwdp ;;
                (--dwdp-config=*) dwdp_config=\${arg#*=} ;;
                (--tensor-parallel-size|--pipeline-parallel-size|--data-parallel-size|--data-parallel-size-local|--api-server-count|-tp|-pp|-dp)
                    skip_value=1 ;;
                (--tensor-parallel-size=*|--pipeline-parallel-size=*|--data-parallel-size=*|--data-parallel-size-local=*|--api-server-count=*|-tp=*|-pp=*|-dp=*)
                    ;;
                (*) engine_args+=("\$arg") ;;
            esac
        done
        engine_args+=(--tensor-parallel-size "\$tensor_parallel_size" --pipeline-parallel-size 1
            --data-parallel-size 1 --data-parallel-size-local 1 --api-server-count 1)
        # Install once before concurrent engines can race on the package manager.
        if [[ "$VLLM_MODE" == pd ]] && { { [[ "\${PROFILE_PREFILL:-0}" == 1 ]] && (( SLURM_PROCID < $NUM_PREFILL_NODES )); } ||
            { [[ "\${PROFILE_DECODE:-0}" == 1 ]] && (( SLURM_PROCID >= $NUM_PREFILL_NODES )); }; }; then
            ensure_nsys || return 1
        fi
        # Independent DP=1 engines otherwise share Mooncake's rank-0 lookup socket.
        # Keep the path short for Unix sockets and unique across concurrent launches.
        worker_rpc_dir=\$(mktemp -d /tmp/vllm-rpc.XXXXXX)
        for (( engine_index = 0; engine_index < \$engines_per_node; engine_index++ )); do
            mkdir "\$worker_rpc_dir/\$engine_index"
            per_engine_args=()
            if [[ -n "\$dwdp_config" ]]; then
                # Each independent process owns a distinct shard in a same-host group.
                per_engine_args=(--dwdp-config "\$(python3 -c '
import json, sys
config = json.loads(sys.argv[1])
world_size = int(sys.argv[3])
if config.get("world_size", world_size) != world_size or world_size != 4:
    raise ValueError("DWDP requires four independent TP1 engines per node")
config.update(rank=int(sys.argv[2]), world_size=world_size)
print(json.dumps(config))
' "\$dwdp_config" "\$engine_index" "\$engines_per_node")")
            fi
            worker_port=\$(( $WORKER_SERVER_PORT + engine_index ))
            serve_command=(vllm serve)
            if [[ "$VLLM_MODE" == pd ]] && (( SLURM_PROCID < $NUM_PREFILL_NODES )); then
                serve_command=(serve_prefill "\$worker_port")
            elif [[ "$VLLM_MODE" == pd ]]; then
                serve_command=(serve_decode "\$worker_port")
            fi
            gpu_start=\$(( engine_index * tensor_parallel_size ))
            printf -v gpu_mask '%s,' "\${visible_gpus[@]:gpu_start:tensor_parallel_size}"
            gpu_mask=\${gpu_mask%,}
            echo "Starting TP\$tensor_parallel_size engine \$engine_index on GPUs \$gpu_mask, port \$worker_port"
            CUDA_VISIBLE_DEVICES="\$gpu_mask" \
            VLLM_RPC_BASE_PATH="\$worker_rpc_dir/\$engine_index" \
            VLLM_NIXL_SIDE_CHANNEL_HOST="\$this_node_hostname" \
            VLLM_NIXL_SIDE_CHANNEL_PORT=\$(( nixl_base_port + engine_index )) \
            "\${serve_command[@]}" "$MODEL" --served-model-name "$MODEL_NAME" "\${engine_args[@]}" \${per_engine_args[@]+"\${per_engine_args[@]}"} \
                --host "\$this_node_hostname" --port "\$worker_port" &
            worker_pids+=("\$!")
        done

        # Detect even an immediate successful exit, and stop all local peers.
        service_pids=("\${worker_pids[@]}")
        if [[ -n "\$router_pid" ]]; then
            service_pids+=("\$router_pid")
        fi
        while true; do
            for service_pid in "\${service_pids[@]}"; do
                if ! kill -0 "\$service_pid" 2>/dev/null; then
                    failed_status=0
                    wait "\$service_pid" || failed_status=\$?
                    (( failed_status != 0 )) || failed_status=1
                    echo "ERROR: Independent engine or router process \$service_pid exited (status=\$failed_status)." >&2
                    exit "\$failed_status"
                fi
            done
            sleep 1
        done
    }

    if (( SLURM_PROCID == 0 )); then

        # Set a super long request timeout since some reasoning requests may take a long time to generate.
        # Don't manually wait as vllm-router will wait for the URLs to come up
        # Set a longer worker startup timeout since some models e.g. DSv4 take > 10 mins to load.
        router_args=( \
            --host \$this_node_hostname \
            --port $ROUTER_SERVER_PORT \
            --intra-node-data-parallel-size $ROUTER_INTRA_NODE_DATA_PARALLEL_SIZE \
            --request-timeout-secs 86400 \
            --worker-startup-timeout-secs "$ROUTER_WORKER_STARTUP_TIMEOUT_SECONDS" \
            "\${router_common_args[@]}"
        )

        if [[ "$VLLM_MODE" == pd ]]; then
            router_args+=( \
                --prefill-policy $ROUTER_PREFILL_POLICY \
                --decode-policy $ROUTER_DECODE_POLICY \
                --vllm-pd-disaggregation
            )
            for (( i = 0; i < $NUM_PREFILL_NODES; i++ )); do
                for (( engine_index = 0; engine_index < $VLLM_PREFILL_ENGINES_PER_NODE; engine_index++ )); do
                    worker_port=\$(( $WORKER_SERVER_PORT + engine_index ))
                    router_args+=(--prefill "http://\${nodes[i]}:\$worker_port")
                done
            done
            for (( i = 0; i < $NUM_DECODE_NODES; i++ )); do
                node_idx=\$(( $NUM_PREFILL_NODES + i ))
                for (( engine_index = 0; engine_index < $VLLM_DECODE_ENGINES_PER_NODE; engine_index++ )); do
                    worker_port=\$(( $WORKER_SERVER_PORT + engine_index ))
                    router_args+=(--decode "http://\${nodes[node_idx]}:\$worker_port")
                done
            done
        else
            router_args+=(--policy $ROUTER_POLICY --worker-urls)
            if [[ "$VLLM_AGGREGATED_MULTINODE" != 0 ]]; then
                # One engine; only node 0 exposes an API server.
                router_args+=("http://\$this_node_hostname:$WORKER_SERVER_PORT")
            else
                for node in "\${nodes[@]}"; do
                    for (( engine_index = 0; engine_index < $VLLM_ENGINES_PER_NODE; engine_index++ )); do
                        worker_port=\$(( $WORKER_SERVER_PORT + engine_index ))
                        router_args+=("http://\$node:\$worker_port")
                    done
                done
            fi
        fi

        vllm-router "\${router_args[@]}" &

        router_pid=\$!

        sleep 5
        if ! kill -0 "\$router_pid" 2>/dev/null; then
            echo "vllm-router exited during startup" >&2
            exit 1
        fi
    fi

    if [[ "$VLLM_MODE" == aggregated ]]; then
        # Reuse prefill tuning by default. Configs can supply VLLM_AGGREGATED_ARGS
        # instead (including an empty array) for independent tuning.
        if declare -p VLLM_AGGREGATED_ARGS &>/dev/null; then
            worker_args=("\${VLLM_COMMON_ARGS[@]}" "\${VLLM_AGGREGATED_ARGS[@]}")
        else
            worker_args=("\${VLLM_COMMON_ARGS[@]}" "\${VLLM_PREFILL_ARGS[@]}")
        fi
        # Combined engines can use a store, but must not wait for a PD producer.
        # Keep the existing connector stripping when Mooncake is disabled.
        aggregated_args=()
        aggregated_kv_configs=()
        skip_value=0
        for arg in "\${worker_args[@]}"; do
            if (( skip_value )); then
                aggregated_kv_configs+=("\$arg")
                skip_value=0
                continue
            fi
            if [[ "\$arg" == --kv-transfer-config ]]; then
                skip_value=1
            elif [[ "\$arg" == --kv-transfer-config=* ]]; then
                aggregated_kv_configs+=("\${arg#*=}")
            else
                aggregated_args+=("\$arg")
            fi
        done
        if (( ENABLE_MOONCAKE )); then
            if (( skip_value || \${#aggregated_kv_configs[@]} != 1 )); then
                echo "ERROR: Aggregated Mooncake requires exactly one --kv-transfer-config for MooncakeStoreConnector with kv_role=kv_both." >&2
                exit 1
            fi
            python3 -c '
import json, sys
config = json.loads(sys.argv[1])
if not isinstance(config, dict) or config.get("kv_connector") != "MooncakeStoreConnector" or config.get("kv_role") != "kv_both":
    sys.exit("ERROR: Aggregated Mooncake requires MooncakeStoreConnector with kv_role=kv_both; PD handoff connectors are not supported.")
' "\${aggregated_kv_configs[0]}"
            aggregated_args+=(--kv-transfer-config "\${aggregated_kv_configs[0]}")
        fi
        if (( $VLLM_ENGINES_PER_NODE > 1 )); then
            serve_independent_engines $PREFILL_VLLM_NIXL_SIDE_CHANNEL_PORT "\${aggregated_args[@]}"
        else
            multinode_args=()
            if [[ "$VLLM_AGGREGATED_MULTINODE" != 0 ]]; then
                master_addr=\$(getent ahostsv4 "\${nodes[0]}" | awk 'NR == 1 {print \$1}')
                multinode_args=(--nnodes $NUM_NODES --node-rank \$SLURM_PROCID \
                    --master-addr "\$master_addr" --master-port ${AGGREGATED_MASTER_PORT:-29500})
                if (( SLURM_PROCID != 0 )); then
                    # Model configs set --api-server-count for the serving rank; headless ranks reject it.
                    set_headless_args "\${aggregated_args[@]}"
                    aggregated_args=("\${headless_args[@]}")
                    multinode_args+=(--headless)
                fi
            fi
            vllm serve "$MODEL" --served-model-name "$MODEL_NAME" "\${aggregated_args[@]}" \
                \${aggregated_distributed_args[@]+"\${aggregated_distributed_args[@]}"} \
                --host \$this_node_hostname \
                --port $WORKER_SERVER_PORT \
                \${multinode_args[@]+"\${multinode_args[@]}"}
        fi
    elif (( \$engines_per_node > 1 )); then
        if (( SLURM_PROCID < $NUM_PREFILL_NODES )); then
            serve_independent_engines $PREFILL_VLLM_NIXL_SIDE_CHANNEL_PORT \
                "\${VLLM_COMMON_ARGS[@]}" "\${VLLM_PREFILL_ARGS[@]}"
        else
            serve_independent_engines $DECODE_VLLM_NIXL_SIDE_CHANNEL_PORT \
                "\${VLLM_COMMON_ARGS[@]}" "\${VLLM_DECODE_ARGS[@]}"
        fi
    elif (( SLURM_PROCID < $NUM_PREFILL_NODES )); then
        # Prefill
        VLLM_NIXL_SIDE_CHANNEL_HOST=\$this_node_hostname \
        VLLM_NIXL_SIDE_CHANNEL_PORT=$PREFILL_VLLM_NIXL_SIDE_CHANNEL_PORT \
        serve_prefill $WORKER_SERVER_PORT "$MODEL" --served-model-name "$MODEL_NAME" "\${VLLM_COMMON_ARGS[@]}" "\${VLLM_PREFILL_ARGS[@]}" \
            \${prefill_distributed_args[@]+"\${prefill_distributed_args[@]}"} \
            --host \$this_node_hostname \
            --port $WORKER_SERVER_PORT
    else
        # Decode
        VLLM_NIXL_SIDE_CHANNEL_HOST=\$this_node_hostname \
        VLLM_NIXL_SIDE_CHANNEL_PORT=$DECODE_VLLM_NIXL_SIDE_CHANNEL_PORT \
        serve_decode $WORKER_SERVER_PORT "$MODEL" --served-model-name "$MODEL_NAME" "\${VLLM_COMMON_ARGS[@]}" "\${VLLM_DECODE_ARGS[@]}" \
            \${decode_distributed_args[@]+"\${decode_distributed_args[@]}"} \
            --host \$this_node_hostname \
            --port $WORKER_SERVER_PORT
    fi
fi
EOF
)

batch_command=$(cat <<EOF
set -euo pipefail

nodes=(\$(scontrol show hostnames "\$SLURM_JOB_NODELIST"))
# Pyxis ignores --container-image when a named container already exists.
# Scope names to a job attempt so a new warmed image is actually imported.
container_attempt="\$SLURM_JOB_ID-\${SLURM_RESTART_COUNT:-0}"
worker_container="vllm-\$container_attempt"
cache_export_dir=""
if [[ -n "$SAVE_WARMED_CONTAINER" ]]; then
    worker_container="vllm-warm-\$container_attempt"
    cache_export_dir=\$(mktemp -d "$(dirname "$SAVE_WARMED_CONTAINER")/.vllm-warm.XXXXXX")
fi
echo "Starting vLLM image $CONTAINER in container \$worker_container"

# Preserve configured network settings over image defaults such as UCX_TLS=tcp.
ALL_NODES="\${nodes[*]}" \
srun --nodes=$NUM_NODES --ntasks=$NUM_NODES --ntasks-per-node=1 --kill-on-bad-exit=1 \
    --container-image=$CONTAINER \
    --container-env=UCX_TLS,UCX_NET_DEVICES,UCX_RNDV_SCHEME,UCX_RNDV_THRESH,NCCL_CUMEM_ENABLE,NCCL_MNNVL_ENABLE,NCCL_NVLS_ENABLE,MOONCAKE_DEVICE_NAMES,MC_TE_FILTERS,WITH_NVIDIA_PEERMEM \
    --container-name="\$worker_container" \
    --container-writable \
    --container-mounts="$worker_mounts" \
    --container-workdir=\$SLURM_SUBMIT_DIR \
    --no-container-mount-home \
    bash -c '
        set -euo pipefail
        cd "\$SLURM_SUBMIT_DIR"
        exec "\$@"
    ' bash bash -c "\$vllm_command" &
server_step=\$!
cache_warmup_step=""
eval_step=""

cleanup_server() {
    job_status=\$?
    trap - EXIT INT TERM
    set +e
    if [[ -n "\$eval_step" ]]; then
        kill "\$eval_step" 2>/dev/null || true
        wait "\$eval_step" 2>/dev/null || true
    fi
    if [[ -n "\$cache_warmup_step" ]]; then
        kill "\$cache_warmup_step" 2>/dev/null || true
        wait "\$cache_warmup_step" 2>/dev/null || true
    fi
    if [[ -n "\$server_step" ]]; then
        kill "\$server_step" 2>/dev/null || true
        wait "\$server_step" 2>/dev/null || true
    fi
    if [[ -n "\$cache_export_dir" ]]; then
        rm -rf -- "\$cache_export_dir"
    fi
    exit "\$job_status"
}
trap cleanup_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ -n "$SAVE_WARMED_CONTAINER" ]]; then
    cache_urls=()
    for (( node_index = 0; node_index < \${#nodes[@]}; node_index++ )); do
        if [[ "$VLLM_MODE" == pd && "$VLLM_PD_DEPLOYMENT_MODE" == coupled ]] && \
            (( node_index != 0 && node_index != $NUM_PREFILL_NODES )); then
            continue
        fi
        # One multi-node engine: only node 0 serves the API, so only it is waited on. The caches of every node,
        # headless ranks included, are still dumped below.
        if [[ "$VLLM_AGGREGATED_MULTINODE" != 0 ]] && (( node_index != 0 )); then
            continue
        fi
        engines_per_node=$VLLM_PREFILL_ENGINES_PER_NODE
        if [[ "$VLLM_MODE" == pd ]] && (( node_index >= $NUM_PREFILL_NODES )); then
            engines_per_node=$VLLM_DECODE_ENGINES_PER_NODE
        fi
        for (( engine_index = 0; engine_index < \$engines_per_node; engine_index++ )); do
            cache_urls+=("http://\${nodes[node_index]}:\$(( $WORKER_SERVER_PORT + engine_index ))")
        done
    done
    python3 -c "\$warm_cache_helper" wait \
        --timeout "$ROUTER_WORKER_STARTUP_TIMEOUT_SECONDS" "\${cache_urls[@]}" &
    cache_warmup_step=\$!
    completed_pid=""
    completed_status=0
    wait -n -p completed_pid "\$server_step" "\$cache_warmup_step" || completed_status=\$?
    if [[ "\$completed_pid" == "\$server_step" ]]; then
        echo "ERROR: vLLM exited before cache warmup completed (status=\$completed_status)." >&2
        (( completed_status != 0 )) || completed_status=1
    fi
    (( completed_status == 0 )) || exit "\$completed_status"
    cache_warmup_step=""

    # Stop and reap the serving step before collecting caches. The named rootfs
    # retains the compiled files; collection must not attach to its live namespaces.
    echo "Stopping vLLM before collecting warmed caches"
    kill "\$server_step"
    wait "\$server_step" || true
    server_step=""

    # Start fresh namespaces over each retained rootfs and mount the shared export
    # directory explicitly. no_exec bypasses stale namespace PIDs reported by Enroot.
    # Include both PD roles and headless workers' compiled modules/startup plans.
    autotune_args=()
    if [[ "$WARMUP_ALLOW_EMPTY_AUTOTUNE" == 1 ]]; then
        autotune_args+=(--allow-empty-autotune)
    fi
    for (( node_index = 0; node_index < \${#nodes[@]}; node_index++ )); do
        dump_args=(--output "\$cache_export_dir/caches.tar" "\${autotune_args[@]}")
        if [[ "$VLLM_MODE" == pd && "$VLLM_PD_DEPLOYMENT_MODE" == coupled ]] && \
            (( node_index != 0 && node_index != $NUM_PREFILL_NODES )); then
            dump_args+=(--allow-empty)
        fi
        # A headless rank of one multi-node engine has compiled artifacts but may hold no autotuning JSON; node 0 must.
        if [[ "$VLLM_AGGREGATED_MULTINODE" != 0 ]] && (( node_index != 0 )); then
            dump_args+=(--allow-empty)
        fi
        srun --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=1 --gpus=0 \
            --nodelist="\${nodes[node_index]}" --container-name="\$worker_container:no_exec" \
            --container-writable --no-container-mount-home --container-workdir=/ \
            --container-mounts="\$cache_export_dir:\$cache_export_dir" \
            python3 -c "\$warm_cache_helper" dump "\${dump_args[@]}"
    done

    # A GPU is needed to verify that the installed modules load with JIT disabled.
    srun --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=1 --gpus=1 \
        --nodelist="\${nodes[0]}" --container-name="\$worker_container:no_exec" \
        --container-writable --no-container-mount-home --container-workdir=/ \
        --container-mounts="\$cache_export_dir:\$cache_export_dir" \
        --container-save="\$cache_export_dir/warmed.sqsh" \
        python3 -c "\$warm_cache_helper" install --input "\$cache_export_dir/caches.tar" "\${autotune_args[@]}"
    test -s "\$cache_export_dir/warmed.sqsh"
    # Verify the exported image in a fresh, unnamed container. Checking the
    # mutable warmup rootfs alone cannot prove the squashfs contains the caches.
    srun --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=1 --gpus=1 \
        --nodelist="\${nodes[0]}" --container-image="\$cache_export_dir/warmed.sqsh" \
        --no-container-mount-home --container-workdir=/ \
        python3 -c "\$warm_cache_helper" verify
    # Publish only a successful export; a concurrent job must not overwrite it.
    ln "\$cache_export_dir/warmed.sqsh" "$SAVE_WARMED_CONTAINER"
    echo "Saved warmed vLLM image: $SAVE_WARMED_CONTAINER"
    exit 0
fi

if (( $should_run_eval )); then
    # No need to wait for endpoint since Gym will wait for model endpoints to spin up before proceeding.

    # @bxyu-nvidia: Put the Gym servers on a separate node from the one running vllm-router.
    # This helps relieve so much network traffic on one node.
    if [[ -v 'nodes[1]' ]]; then
        EVAL_NODE=\${nodes[1]}
    else
        EVAL_NODE=\${nodes[0]}
    fi

    if [[ -n "\$EVAL_JOB_SCRIPT" ]]; then
        # The rendered evaluation script owns its srun, image, prepare and export commands.
        # Its #SBATCH directives are comments here; serving owns the allocation.
        ROUTER_NODE="\${nodes[0]}"
        GYM_SERVING_INFERENCE_METRICS=\$(
$inference_metrics_command
        )
        export GYM_SERVING_INFERENCE_METRICS
        export GYM_EVAL_NODE="\$EVAL_NODE"
        export GYM_SERVING_BASE_URL="http://\$(getent hosts "\${nodes[0]}" | awk 'NR == 1 {print \$1}'):$ROUTER_SERVER_PORT/v1"
        (
            cd "\$(dirname "\$EVAL_JOB_SCRIPT")"
            exec bash "\$EVAL_JOB_SCRIPT"
        ) > "\$(dirname "\$EVAL_JOB_SCRIPT")/logs/slurm-\$SLURM_JOB_ID.out" 2>&1 &
    else
        # @bxyu-nvidia: We need --cpus-per-task=SLURM_CPUS_ON_NODE, otherwise we run into a lot of ServerDisconnectedError and ConnectionResetByPeer errors from Gym servers and vLLM. Not sure what the correlation is
        ROUTER_NODE="\${nodes[0]}" \
        ALL_NODES="\${nodes[*]}" \
        srun --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=\$SLURM_CPUS_ON_NODE --nodelist="\$EVAL_NODE" --gpus=0 \
            --container-image=$CONTAINER \
            --container-name="eval-\$container_attempt" \
            --container-mounts=$MOUNTS \
            --container-workdir="\$SLURM_SUBMIT_DIR" \
            --no-container-mount-home \
            bash -c '
                set -euo pipefail
                cd "\$SLURM_SUBMIT_DIR"
                exec bash -c "\$eval_command"
            ' &
    fi
    eval_step=\$!

    completed_pid=""
    completed_status=0
    wait -n -p completed_pid "\$server_step" "\$eval_step" || completed_status=\$?

    if [[ "\$completed_pid" == "\$server_step" ]]; then
        if (( completed_status == 0 )); then
            completed_status=1
        fi
        echo "vLLM server step exited unexpectedly with status \$completed_status" >&2
        kill "\$eval_step" 2>/dev/null || true
        wait "\$eval_step" 2>/dev/null || true
        exit "\$completed_status"
    fi

    exit "\$completed_status"
fi

wait "\$server_step"
EOF
)

# --segment > 0 otherwise the engine will hang on the second or third engine step.
SEGMENT=${SEGMENT:-$NUM_NODES}

submit_dir=$(pwd -P)
# An exported connection is sent as arguments; otherwise env.yaml is read.
if [[ -n "$OPENSANDBOX_DOMAIN" ]]; then
    cleanup_connection=(--domain "$OPENSANDBOX_DOMAIN" --api-key "$OPENSANDBOX_API_KEY" --protocol "$OPENSANDBOX_PROTOCOL")
else
    cleanup_connection=(--connection-config "$submit_dir/env.yaml")
fi
cleanup_user=${NEMO_GYM_USER:-$USER}
mooncake_memory_arg=""
if (( ENABLE_MOONCAKE )); then
    mooncake_memory_arg="--mem=0"
fi
main_job_id=$(
    NEMO_GYM_USER="$cleanup_user" \
    vllm_command="$vllm_command" \
    eval_command="$eval_command" \
    EVAL_JOB_SCRIPT="$EVAL_JOB_SCRIPT" \
    batch_command="$batch_command" \
    warm_cache_helper="$warm_cache_helper" \
    sbatch \
        --parsable \
        --nodes=$NUM_NODES \
        --time="${SBATCH_TIMELIMIT:-04:00:00}" \
        --job-name=gym-$EXPERIMENT_NAME-$USER \
        --output=slurm-logs/%j-%x.log \
        --ntasks-per-node=1 \
        --comment="$SLURM_COMMENT" \
        --exclusive \
        ${mooncake_memory_arg:+"$mooncake_memory_arg"} \
        --segment=$SEGMENT \
        ${NODELIST:+--nodelist="$NODELIST"} \
        ${EXCLUDE_NODES:+--exclude="$EXCLUDE_NODES"} \
        --wrap 'exec bash -c "$batch_command"'
)
main_job_id=${main_job_id%%;*}

if (( should_run_eval )); then
    # @bxyu-nvidia: Don't run cleanup job in reservation
    unset SBATCH_RESERVATION
    # Run the cleanup with the Gym venv's interpreter when there is one: through its "#!/usr/bin/env python3" shebang
    # the script got the CPU node's system Python, which is too old for its type hints and lacks aiohttp/yaml, so every
    # cleanup job failed and sandboxes were never reaped.
    # GYM_PYTHON is the interpreter submit_batch.sh already runs its preflight with.
    cleanup_python="${GYM_PYTHON:-$submit_dir/.venv/bin/python}"
    if [ ! -x "$cleanup_python" ]; then
        echo "Warning: $cleanup_python is not executable; the cleanup job will use python3, which is probably" \
            "too old on the CPU node. Set GYM_PYTHON to the Gym venv's python." >&2
        cleanup_python=python3
    fi
    if ! cleanup_job_id=$(
        sbatch \
            --parsable \
            --dependency=afterany:"$main_job_id" \
            --partition="${SBATCH_CPU_PARTITION:-cpu}" \
            --qos="${SBATCH_CPU_QOS:-cpu-normal}" \
            --gres=none \
            --gpus-per-node=0 \
            --nodes=1 \
            --ntasks=1 \
            --cpus-per-task=1 \
            --mem=256M \
            --time=00:30:00 \
            --job-name="gym-cleanup-$main_job_id" \
            --output="$submit_dir/slurm-logs/%j-gym-cleanup-$main_job_id.log" \
            --wrap="$(printf '%q ' "$cleanup_python" "$submit_dir/nemo_gym/sandbox/providers/opensandbox/cleanup_sandboxes.py" \
                "${cleanup_connection[@]}" --run-id "$main_job_id" --user "$cleanup_user" --reap)"
    ); then
        echo "Submitted batch job $main_job_id"
        echo "Failed to submit the sandbox-cleanup job for batch job $main_job_id;" \
            "it is running and its sandboxes will need reaping by hand" >&2
        exit 0
    fi
    cleanup_job_id=${cleanup_job_id%%;*}
fi

echo "Submitted batch job $main_job_id"
if (( should_run_eval )); then
    echo "Submitted cleanup job $cleanup_job_id for batch job $main_job_id"
fi
