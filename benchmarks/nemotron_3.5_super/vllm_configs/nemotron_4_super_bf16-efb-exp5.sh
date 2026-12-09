#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Retain exp2's Mooncake connector, FP32 SSM state, shared-prefix checkpoints,
# 128-token blocks/prefix matching, and dense checkpoint retention.
source "$(dirname "${BASH_SOURCE[0]}")/nemotron_4_super_bf16-efb-exp2.sh"

export VLLM_USE_RUST_FRONTEND=1

# Rust uses its built-in Nemotron parsers. Replace EFB's forced linear backend
# and remove the Python plugins while preserving parser names and the template.
efb_exp5_args=()
efb_exp5_skip_value=0
for arg in "${VLLM_COMMON_ARGS[@]}"; do
    if (( efb_exp5_skip_value )); then
        efb_exp5_skip_value=0
        continue
    fi
    case "$arg" in
        --linear-backend|--tool-parser-plugin|--reasoning-parser-plugin)
            efb_exp5_skip_value=1
            ;;
        *) efb_exp5_args+=("$arg") ;;
    esac
done
VLLM_COMMON_ARGS=(
    "${efb_exp5_args[@]}"
    --linear-backend auto
    --moe-backend flashinfer_trtllm
    --kv-cache-dtype fp8
)
unset efb_exp5_args efb_exp5_skip_value arg
