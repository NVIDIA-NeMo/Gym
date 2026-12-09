#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

source "$(dirname "${BASH_SOURCE[0]}")/nemotron_4_super_bf16-efb-exp6.sh"

export VLLM_MAMBA_EVICT_ON_DIRECT_DESCENDANT=1

# Keep exp6's BF16 experts, FP8 KV, Rust frontend and ordinary CAKE execution.
efb_exp7_args=()
efb_exp7_skip_value=0
for arg in "${VLLM_COMMON_ARGS[@]}"; do
    if (( efb_exp7_skip_value )); then
        efb_exp7_skip_value=0
        continue
    fi
    case "$arg" in
        --prefix-cache-retention-interval) efb_exp7_skip_value=1 ;;
        *) efb_exp7_args+=("$arg") ;;
    esac
done
VLLM_COMMON_ARGS=(
    "${efb_exp7_args[@]}"
    --gpu-memory-utilization 0.95
    --prefix-cache-retention-interval 0
)

# Each two-node pool runs TP1 x DP8 / EP8, with four DP ranks per node.
# Preserve each role's NIXL/Mooncake connector while replacing EFB's TP4 layout.
efb_exp7_role_args() {
    efb_exp7_args=()
    while (( $# )); do
        case "$1" in
            --tensor-parallel-size|--data-parallel-size|--data-parallel-size-local|--speculative-config|--compilation-config)
                shift 2 ;;
            *) efb_exp7_args+=("$1"); shift ;;
        esac
    done
    efb_exp7_args+=(
        --tensor-parallel-size 1
        --data-parallel-size 8
        --data-parallel-size-local 4
    )
}

efb_exp7_role_args "${VLLM_PREFILL_ARGS[@]}"
VLLM_PREFILL_ARGS=(
    "${efb_exp7_args[@]}"
    --max-num-seqs 256
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS},\"rejection_sample_method\":\"standard\",\"num_speculative_tokens_per_batch_size\":[[1,1024,0]]}"
    --compilation-config '{"mode":3,"cudagraph_mode":"NONE"}'
)

efb_exp7_role_args "${VLLM_DECODE_ARGS[@]}"
VLLM_DECODE_ARGS=(
    "${efb_exp7_args[@]}"
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS},\"rejection_sample_method\":\"standard\"}"
    --max-num-batched-tokens 2048
    --max-num-seqs 256
    # MTP7 verifies eight positions per request; capture multiples of eight.
    --compilation-config '{
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [
            8, 16, 24, 32, 40, 48, 56, 64,
            96, 128, 192, 256, 320, 384, 448, 512,
            640, 768, 896, 1024, 1152, 1280, 1408, 1536,
            1664, 1792, 1920, 2048
        ]
    }'
    --max-cudagraph-capture-size 2048
)
unset -f efb_exp7_role_args
unset efb_exp7_args efb_exp7_skip_value arg
