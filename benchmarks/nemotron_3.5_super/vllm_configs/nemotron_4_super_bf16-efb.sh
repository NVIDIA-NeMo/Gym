#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# BF16 combined serving: TP4 per node, DP2/EP8 per two-node group.
# sbatch_external_vllm.sh assigns the group's address and each node's DP rank.
# Matches EFB's Nemotron 4 Super SFT step-30000 serving settings on our local builds.
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-7}"

GYM_MODEL_PARAMS=(
    "++policy_model.responses_api_models.vllm_model.sampling_overrides.temperature=1.0"
    "++policy_model.responses_api_models.vllm_model.sampling_overrides.top_p=0.95"
    "++policy_model.responses_api_models.vllm_model.chat_template_kwargs.reasoning_effort=max"
)

# Use the checkpoint's sparse-attention settings and Python parser plugins.
unset RAY_ADDRESS VLLM_SDSA_CONFIG
export VLLM_USE_RUST_FRONTEND=0
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=4294967296
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FASTOKENS=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/tmp/hf-home
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/tmp/nm4-super-vllm}"
export MAX_JOBS="${MAX_JOBS:-64}"

VLLM_COMMON_ARGS=(
    --trust-remote-code
    --dtype bfloat16
    --max-model-len 1048576
    --max-num-batched-tokens 16384
    --linear-backend flashinfer_cutedsl
    --enable-prefix-caching
    # None retains sliding-window/recurrent checkpoints densely.
    --prefix-cache-retention-interval None
    --chat-template "$MODEL/chat_template.jinja"
    --enable-auto-tool-choice
    --tool-call-parser nemotron4_tool
    --reasoning-parser nemotron4
    --tool-parser-plugin "$MODEL/nemotron4_tool_parser_plugin.py"
    --reasoning-parser-plugin "$MODEL/nemotron4_reasoning_parser.py"
    --limit-mm-per-prompt '{"image":64}'
)

# Leave MoE backend selection automatic, as in EFB's current recipe. In this
# branch flashinfer_cutedsl is a BF16 linear backend, not a BF16 MoE backend.
# KV dtype and recurrent-state execution also use the model/runtime defaults;
# there is no DWDP, on-load quantization, ReplaySSM, or external KV connector.
VLLM_AGGREGATED_ARGS=(
    --tensor-parallel-size 4
    --data-parallel-size 2
    --data-parallel-size-local 1
    --data-parallel-hybrid-lb
    --enable-expert-parallel
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS},\"rejection_sample_method\":\"standard\"}"
    --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,24,32,40,48,56,64,96,128,192,256,384,512,768,1024,1536,2048,3072,4096,6144,8192,12288,16384]}'
)
