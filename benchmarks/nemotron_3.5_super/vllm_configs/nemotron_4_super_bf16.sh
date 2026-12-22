#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# NT4 Super: BF16 experts, TP1 x DP8/EP8 TRTLLM prefill; configurable TP1 TRTLLM decode.
# BF16 expert placement follows W&B dailtbda (exp7, Slurm 2772856).
# Hidden-state-only ReplaySSM uses a 16-token buffer on both pools.
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-7}"
# Four local ranks per decode node: 8 spans two nodes; 16 spans four nodes.
# Independent mode repeats groups of this size across the decode pool.
VLLM_DECODE_DP_SIZE="${VLLM_DECODE_DP_SIZE:-8}"

# Preserve an attention override only with an explicit opt-in.
unset RAY_ADDRESS VLLM_AGGREGATED_ARGS
case "${SET_VLLM_SDSA_CONFIG:-false}" in
    1|true|True|TRUE) ;;
    *) unset VLLM_SDSA_CONFIG ;;
esac
export VLLM_USE_RUST_FRONTEND=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=4294967296
# GDP.pdf includes documents above 32 MiB of base64 and up to 192 pages.
# This bounds the HTTP body separately from decoded media and model context.
export VLLM_HTTP_MAX_REQUEST_BODY_BYTES="${VLLM_HTTP_MAX_REQUEST_BODY_BYTES:-268435456}"
VLLM_MAX_IMAGES_PER_PROMPT="${VLLM_MAX_IMAGES_PER_PROMPT:-256}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FASTOKENS=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/tmp/hf-home
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/tmp/nm4-super-vllm}"
export MAX_JOBS="${MAX_JOBS:-64}"
# NIXL transfers require the dimension-sequence convolution-state layout.
export VLLM_SSM_CONV_STATE_LAYOUT=DS
export VLLM_MAMBA_EVICT_ON_DIRECT_DESCENDANT=1

GYM_MODEL_PARAMS=(
    ++policy_model.responses_api_models.vllm_model.sampling_overrides.temperature=1.0
    ++policy_model.responses_api_models.vllm_model.sampling_overrides.top_p=0.95
    "++policy_model.responses_api_models.vllm_model.chat_template_kwargs.reasoning_effort=${REASONING_EFFORT:-max}"
)

# Keep checkpoint experts in BF16; KV cache remains FP8.
# Keep prefix-checkpoint retention at 0.
VLLM_COMMON_ARGS=(
    --trust-remote-code
    --dtype bfloat16
    --max-model-len 1048576
    --max-num-batched-tokens 16384
    --enable-prefix-caching
    --chat-template "$MODEL/chat_template.jinja"
    --enable-auto-tool-choice
    --tool-call-parser nemotron4_tool
    --reasoning-parser nemotron4
    --limit-mm-per-prompt "{\"image\":${VLLM_MAX_IMAGES_PER_PROMPT}}"
    # Match EFB's image resolution; 2072 covers 2048 rounded to the 28-pixel grid.
    --mm-processor-kwargs '{"size":{"longest_edge":2048}}'
    --hf-overrides '{"vision_config":{"image_size":2072}}'
    --no-disable-hybrid-kv-cache-manager
    --mamba-backend flashinfer
    --use-replayssm
    --replayssm-buffer-len 16
    --mamba-cache-mode align
    --mamba-ssm-cache-dtype float32
    --enable-mamba-shared-prefix-checkpoint
    --block-size 128
    --prefix-match-unit 128
    --linear-backend auto
    --kv-cache-dtype fp8
    --gpu-memory-utilization 0.92
    --prefix-cache-retention-interval 0
    --model-loader-extra-config '{"enable_multithread_load":false}'
)

# Prefill runs TP1 x DP8/EP8 across two nodes, with four DP ranks and one API per node.
# Keep MTP metadata but disable drafting for prefill batches of 1–1024 requests.
VLLM_PREFILL_ARGS=(
    --enable-expert-parallel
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
    --tensor-parallel-size 1
    --max-num-seqs 256
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS},\"rejection_sample_method\":\"standard\",\"num_speculative_tokens_per_batch_size\":[[1,1024,0]]}"
    --compilation-config '{"mode":3,"cudagraph_mode":"NONE"}'
    --data-parallel-size 8
    --data-parallel-size-local 4
    --moe-backend flashinfer_trtllm
)

# Four DP ranks per node, grouped by VLLM_DECODE_DP_SIZE. Prefill owns the Mooncake lookup.
# MTP7 verifies eight positions per request; decode graphs capture through 2048.
VLLM_DECODE_ARGS=(
    --enable-expert-parallel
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
    --tensor-parallel-size 1
    --data-parallel-size "$VLLM_DECODE_DP_SIZE"
    --data-parallel-size-local 4
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS},\"rejection_sample_method\":\"standard\"}"
    --max-num-batched-tokens 2048
    --max-num-seqs 256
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
    --moe-backend flashinfer_trtllm
)
