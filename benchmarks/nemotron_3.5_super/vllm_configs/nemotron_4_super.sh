#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Keep the Super 3.5 feature recipe, including MTP, DWDP, ReplaySSM and Mooncake.
source "$(dirname "${BASH_SOURCE[0]}")/nemotron_3.5_super.sh"

GYM_MODEL_PARAMS=(
    "++policy_model.responses_api_models.vllm_model.sampling_overrides.temperature=0.6"
    "++policy_model.responses_api_models.vllm_model.sampling_overrides.top_p=0.95"
    "++policy_model.responses_api_models.vllm_model.sampling_overrides.top_k=20"
    "++policy_model.responses_api_models.vllm_model.chat_template_kwargs.reasoning_effort=max"
)

# The ~811 GiB BF16 source checkpoint must be converted layerwise to NVFP4.
# The sequential safetensors iterator also honors DWDP's local expert IDs;
# the inherited 96-thread whole-shard iterator does not.
for nt4_arg_index in "${!VLLM_COMMON_ARGS[@]}"; do
    if [[ "${VLLM_COMMON_ARGS[$nt4_arg_index]}" == --model-loader-extra-config ]]; then
        VLLM_COMMON_ARGS[$((nt4_arg_index + 1))]='{"enable_multithread_load": false}'
    fi
done
unset nt4_arg_index
