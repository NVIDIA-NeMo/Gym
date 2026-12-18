#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install packages that are excluded from the NeMo-Gym container (codec-bearing
# packages, plus pycountry which vLLM's Mistral tokenizer import chain needs
# when serving VLMs such as Qwen3-VL).
#
# Run this before using VLM or audio/video benchmarks inside the container:
#
#   bash docker/install_excluded_deps.sh
#
# Safe to call multiple times — exits immediately if already installed.
# Versions are pinned to match the container's uv.lock. Update these pins
# manually when uv lock bumps them (e.g. after a vllm upgrade).
# --no-config bypasses the project's sys_platform=='never' overrides.
set -euo pipefail

if python -c "import cv2, PyNvVideoCodec, torchcodec, torchvision, torchaudio, pycountry" 2>/dev/null; then
    echo "[excluded-deps] Already installed, skipping."
    exit 0
fi

echo "[excluded-deps] Installing excluded packages..."
uv pip install --no-config \
    "opencv-python-headless==5.0.0.93" \
    "pynvvideocodec==2.0.4" \
    "torchcodec==0.16.0" \
    "torchvision==0.29.0" \
    "torchaudio==2.11.0" \
    "pycountry==26.2.16" \
    "torch==2.14.0"

echo "[excluded-deps] Done."
