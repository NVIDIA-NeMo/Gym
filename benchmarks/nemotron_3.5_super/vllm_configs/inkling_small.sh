#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Inkling's official vLLM recipe requires the V2 model runner and enables the
# FlashAttention CuTe DSL kernel cache to avoid recompiling kernels at startup.
# https://recipes.vllm.ai/thinkingmachines/Inkling-Small?hardware=gb200&strategy=single_node_tep&variant=bf16

export VLLM_USE_V2_MODEL_RUNNER=1
export FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1

GYM_MODEL_PARAMS=(
    "++policy_model.responses_api_models.vllm_model.chat_template_kwargs.reasoning_effort=max"
)

VLLM_COMMON_ARGS=(
    --trust-remote-code
    --disable-uvicorn-access-log
    --gpu-memory-utilization 0.9
    --distributed-executor-backend mp
    --data-parallel-backend mp
    --tokenizer-mode inkling
    --kernel-config.enable_flashinfer_autotune=False
    --enable-auto-tool-choice
    --tool-call-parser inkling
    --reasoning-parser inkling
    --enable-chunked-prefill
    --enable-prefix-caching
    --enable-expert-parallel
    --max-cudagraph-capture-size 256
    --speculative-config '{"method":"mtp","num_speculative_tokens":1}'
    --data-parallel-size-local 1
    --tensor-parallel-size 4
)

VLLM_PREFILL_ARGS=(
    --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
    --max-num-batched-tokens 16384
    --max-num-seqs 256
)

VLLM_DECODE_ARGS=(
    --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
    --max-num-batched-tokens 8192
    --max-num-seqs 256
)
