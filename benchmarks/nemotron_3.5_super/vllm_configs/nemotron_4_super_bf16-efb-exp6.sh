#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

source "$(dirname "${BASH_SOURCE[0]}")/nemotron_4_super_bf16-efb-exp5.sh"

# Each coupled pool has one API for both DP ranks. Replace the combined-engine
# Mooncake connector with NIXL handoff plus Mooncake caching for each role.
VLLM_PREFILL_ARGS=()
efb_exp6_skip_value=0
for arg in "${VLLM_AGGREGATED_ARGS[@]}"; do
    if (( efb_exp6_skip_value )); then
        efb_exp6_skip_value=0
        continue
    fi
    case "$arg" in
        --data-parallel-hybrid-lb) ;;
        --kv-transfer-config) efb_exp6_skip_value=1 ;;
        *) VLLM_PREFILL_ARGS+=("$arg") ;;
    esac
done
VLLM_DECODE_ARGS=("${VLLM_PREFILL_ARGS[@]}")
unset VLLM_AGGREGATED_ARGS efb_exp6_skip_value arg

VLLM_PREFILL_ARGS+=(
    --enable-prefill-batching-metrics
    --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "NixlConnector",
                    "kv_role": "kv_producer",
                    "kv_load_failure_policy": "fail",
                    "kv_connector_extra_config": {"kv_lease_duration": 180}
                },
                {
                    "kv_connector": "MooncakeStoreConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "load_async": true,
                        "lookup_async": true,
                        "lookup_newest_state": true
                    }
                }
            ]
        }
    }'
)

# Prefill owns the store lookup; decode receives its state through NIXL.
VLLM_DECODE_ARGS+=(
    --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "NixlConnector",
                    "kv_role": "kv_consumer",
                    "kv_load_failure_policy": "fail",
                    "kv_connector_extra_config": {"kv_lease_duration": 180}
                },
                {
                    "kv_connector": "MooncakeStoreConnector",
                    "kv_role": "kv_consumer",
                    "kv_connector_extra_config": {
                        "load_async": true,
                        "lookup_async": true,
                        "enable_lookup": false
                    }
                }
            ]
        }
    }'
)
