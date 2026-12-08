#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

source "$(dirname "${BASH_SOURCE[0]}")/nemotron_4_super_bf16-efb.sh"

# KV transfer requires the dimension-sequence convolution-state layout.
export VLLM_SSM_CONV_STATE_LAYOUT=DS

VLLM_COMMON_ARGS+=(
    --no-disable-hybrid-kv-cache-manager
    --mamba-cache-mode align
    --mamba-ssm-cache-dtype float32
    --enable-mamba-shared-prefix-checkpoint
    --block-size 128
    --prefix-match-unit 128
    # The EFB baseline already sets --prefix-cache-retention-interval None
    # for dense checkpoints; keep it, without enabling exp1's ReplaySSM.
)

# Combined engines read and write the store directly; there is no P->D handoff.
VLLM_AGGREGATED_ARGS+=(
    --kv-transfer-config '{
        "kv_connector": "MooncakeStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "load_async": true,
            "lookup_async": true,
            "lookup_newest_state": true
        }
    }'
)
