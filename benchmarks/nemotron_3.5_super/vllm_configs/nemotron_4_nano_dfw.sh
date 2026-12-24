#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# NT4 Nano on H100: online FP8 block-scaled experts and FlashInfer CUTLASS.
# One TP1 x DP8 / EP8 group per node; no DWDP. ReplaySSM uses an 8-token buffer.
# TODO: Enable NT4 clamped ReLU2 CUTLASS support before running this recipe.
# Requires vLLM's SM90 CAKE GDP prefill selection fix.
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-7}"
# Eight local ranks per node: DP8 stays on one node; DP16 spans two.
VLLM_PREFILL_DP_SIZE="${VLLM_PREFILL_DP_SIZE:-8}"
VLLM_DECODE_DP_SIZE="${VLLM_DECODE_DP_SIZE:-8}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-1048576}"

# Preserve an attention override only with an explicit opt-in.
unset RAY_ADDRESS VLLM_AGGREGATED_ARGS
case "${SET_VLLM_SDSA_CONFIG:-false}" in
    1|true|True|TRUE) ;;
    *) unset VLLM_SDSA_CONFIG ;;
esac
export VLLM_USE_RUST_FRONTEND=1
export VLLM_USE_V2_MODEL_RUNNER=1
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
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/tmp/nm4-nano-vllm}"
export MAX_JOBS="${MAX_JOBS:-64}"
# NIXL transfers require the dimension-sequence convolution-state layout.
export VLLM_SSM_CONV_STATE_LAYOUT=DS
export VLLM_MAMBA_EVICT_ON_DIRECT_DESCENDANT=1

GYM_MODEL_PARAMS=(
    ++policy_model.responses_api_models.vllm_model.sampling_overrides.temperature=1.0
    ++policy_model.responses_api_models.vllm_model.sampling_overrides.top_p=0.95
    "++policy_model.responses_api_models.vllm_model.chat_template_kwargs.reasoning_effort=${REASONING_EFFORT:-high}"
)

# Quantize experts on load; use the Super 3.5 H100 executor and loading settings.
# Keep prefix-checkpoint retention at 0.
VLLM_COMMON_ARGS=(
    --trust-remote-code
    --disable-uvicorn-access-log
    --distributed-executor-backend mp
    --data-parallel-backend mp
    --dtype bfloat16
    --max-model-len "$VLLM_MAX_MODEL_LEN"
    --enable-chunked-prefill
    --enable-prefix-caching
    --chat-template "$MODEL/chat_template.jinja"
    --enable-auto-tool-choice
    --tool-call-parser nemotron4_tool
    --reasoning-parser nemotron4
    --limit-mm-per-prompt "{\"image\":${VLLM_MAX_IMAGES_PER_PROMPT}}"
    --skip-mm-profiling
    --api-server-count 1
    --no-disable-hybrid-kv-cache-manager
    --mamba-backend flashinfer
    --use-replayssm
    --replayssm-buffer-len 8
    --mamba-cache-mode align
    --mamba-ssm-cache-dtype float32
    --enable-mamba-shared-prefix-checkpoint
    --block-size 128
    --prefix-match-unit 128
    --linear-backend auto
    --kv-cache-dtype fp8
    --gpu-memory-utilization 0.85
    --prefix-cache-retention-interval 0
    --quantization online
    --quantization-config '{"moe":"fp8_per_block"}'
    --moe-backend flashinfer_cutlass
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":96}'
)

# Each prefill group shards its experts across eight local DP ranks.
# Keep MTP metadata but disable drafting for prefill batches of 1–1024 requests.
VLLM_PREFILL_ARGS=(
    --enable-prefill-batching-metrics
    --max-num-batched-tokens 4096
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
    --max-num-seqs 64
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS},\"rejection_sample_method\":\"standard\",\"num_speculative_tokens_per_batch_size\":[[1,1024,0]]}"
    --compilation-config '{"mode":3,"cudagraph_mode":"NONE"}'
    --data-parallel-size "$VLLM_PREFILL_DP_SIZE"
    --data-parallel-size-local 8
    --enable-expert-parallel
)

# Eight DP ranks per node, grouped by VLLM_DECODE_DP_SIZE. Prefill owns the Mooncake lookup.
# MTP7 verifies eight positions per request; decode graphs capture through 512.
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
    --data-parallel-size-local 8
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS},\"rejection_sample_method\":\"standard\"}"
    --max-num-batched-tokens 512
    --max-num-seqs 64
    --compilation-config '{
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [
            8, 16, 24, 32, 40, 48, 56, 64,
            96, 128, 192, 256, 320, 384, 448, 512
        ]
    }'
    --max-cudagraph-capture-size 512
)
