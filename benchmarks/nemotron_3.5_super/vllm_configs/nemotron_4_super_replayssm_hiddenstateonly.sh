#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

source "$(dirname "${BASH_SOURCE[0]}")/nemotron_4_super.sh"

# Enable ReplaySSM on both PD pools using the hidden-state-only build branches.
VLLM_COMMON_ARGS+=(
    --use-replayssm
    --replayssm-buffer-len 16
)
