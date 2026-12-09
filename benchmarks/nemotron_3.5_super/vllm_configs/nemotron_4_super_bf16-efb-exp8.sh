#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

source "$(dirname "${BASH_SOURCE[0]}")/nemotron_4_super_bf16-efb-exp7.sh"

# Quantize the BF16 checkpoint's experts on load. Keep exp7's ordinary CAKE,
# FP8 KV, MTP7, cache retention, batching and CUDA graph settings.
# Select the MoE backend per role: Prims prefill and TRTLLM decode.
efb_exp8_args=()
efb_exp8_skip_value=0
for arg in "${VLLM_COMMON_ARGS[@]}"; do
    if (( efb_exp8_skip_value )); then
        efb_exp8_skip_value=0
        continue
    fi
    case "$arg" in
        --moe-backend) efb_exp8_skip_value=1 ;;
        *) efb_exp8_args+=("$arg") ;;
    esac
done
VLLM_COMMON_ARGS=(
    "${efb_exp8_args[@]}"
    --quantization nvfp4_per_token
    # DWDP needs layerwise loading to select resident expert shards.
    --model-loader-extra-config '{"enable_multithread_load":false}'
)

# DWDP shares weights among four independent TP1/DP1 engines on each prefill
# node. The launcher supplies ranks 0..3; this is not an EP prefill group.
efb_exp8_args=()
efb_exp8_skip_value=0
for arg in "${VLLM_PREFILL_ARGS[@]}"; do
    if (( efb_exp8_skip_value )); then
        efb_exp8_skip_value=0
        continue
    fi
    case "$arg" in
        --data-parallel-size|--data-parallel-size-local) efb_exp8_skip_value=1 ;;
        --enable-expert-parallel) ;;
        *) efb_exp8_args+=("$arg") ;;
    esac
done
VLLM_PREFILL_ARGS=(
    "${efb_exp8_args[@]}"
    --data-parallel-size 1
    --data-parallel-size-local 1
    --moe-backend flashinfer_prims
    --dwdp-config '{"world_size":4,"port":29590,"timeout_seconds":3600,"merge_free":true}'
)

# Decode keeps TP1 x DP8 / EP8 across two nodes, four DP ranks per node.
VLLM_DECODE_ARGS+=(--moe-backend flashinfer_trtllm)
unset efb_exp8_args efb_exp8_skip_value arg
