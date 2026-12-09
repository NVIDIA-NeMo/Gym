#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

source "$(dirname "${BASH_SOURCE[0]}")/nemotron_4_super_bf16-efb.sh"

# NIXL transfers recurrent and attention state using the hybrid cache manager.
# Keep EFB's runtime-selected block sizes, KV/SSM dtypes, and dense retention.
export VLLM_SSM_CONV_STATE_LAYOUT=DS
VLLM_COMMON_ARGS+=(--no-disable-hybrid-kv-cache-manager)

# Coupled PD uses one API per pool and headless workers on the other nodes.
# The launcher supplies each pool's DP size, address, and start ranks. Hybrid
# load balancing belongs to EFB's per-node APIs and must not carry over here.
VLLM_PREFILL_ARGS=()
for arg in "${VLLM_AGGREGATED_ARGS[@]}"; do
    if [[ "$arg" != --data-parallel-hybrid-lb ]]; then
        VLLM_PREFILL_ARGS+=("$arg")
    fi
done
VLLM_DECODE_ARGS=("${VLLM_PREFILL_ARGS[@]}")
unset VLLM_AGGREGATED_ARGS

VLLM_PREFILL_ARGS+=(
    --enable-prefill-batching-metrics
    --kv-transfer-config '{
        "kv_connector": "NixlConnector",
        "kv_role": "kv_producer",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {"kv_lease_duration": 180}
    }'
)
VLLM_DECODE_ARGS+=(
    --kv-transfer-config '{
        "kv_connector": "NixlConnector",
        "kv_role": "kv_consumer",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {"kv_lease_duration": 180}
    }'
)
