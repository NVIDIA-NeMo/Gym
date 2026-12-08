#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

source "$(dirname "${BASH_SOURCE[0]}")/nemotron_4_super_bf16-efb.sh"

export VLLM_USE_RUST_FRONTEND=1

# Rust uses its built-in Nemotron parsers. Remove Python plugins and the forced
# linear backend while retaining the baseline's parser names and chat template.
efb_exp1_args=()
efb_exp1_skip_value=0
for arg in "${VLLM_COMMON_ARGS[@]}"; do
    if (( efb_exp1_skip_value )); then
        efb_exp1_skip_value=0
        continue
    fi
    case "$arg" in
        --linear-backend|--tool-parser-plugin|--reasoning-parser-plugin)
            efb_exp1_skip_value=1
            ;;
        *) efb_exp1_args+=("$arg") ;;
    esac
done
VLLM_COMMON_ARGS=(
    "${efb_exp1_args[@]}"
    --linear-backend auto
    --moe-backend flashinfer_trtllm
    --kv-cache-dtype fp8
    # GDP ReplaySSM requires FlashInfer and defaults to FP32 recurrent state.
    --mamba-backend flashinfer
    --use-replayssm
    --replayssm-buffer-len 16
)
unset efb_exp1_args efb_exp1_skip_value arg
