#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

source "$(dirname "${BASH_SOURCE[0]}")/nemotron_4_super_bf16-efb.sh"

export VLLM_USE_RUST_FRONTEND=1

# Rust uses its built-in Nemotron parsers; retain their names and chat template
# while removing the Python-only parser plugins.
efb_exp3_args=()
efb_exp3_skip_value=0
for arg in "${VLLM_COMMON_ARGS[@]}"; do
    if (( efb_exp3_skip_value )); then
        efb_exp3_skip_value=0
        continue
    fi
    case "$arg" in
        --tool-parser-plugin|--reasoning-parser-plugin)
            efb_exp3_skip_value=1
            ;;
        *) efb_exp3_args+=("$arg") ;;
    esac
done
VLLM_COMMON_ARGS=(
    "${efb_exp3_args[@]}"
    # GDP ReplaySSM requires FlashInfer and defaults to FP32 recurrent state.
    --mamba-backend flashinfer
    --use-replayssm
    --replayssm-buffer-len 16
)
unset efb_exp3_args efb_exp3_skip_value arg
