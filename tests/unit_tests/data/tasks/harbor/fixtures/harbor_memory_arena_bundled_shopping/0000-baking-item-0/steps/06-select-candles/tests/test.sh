#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Stub for the loader test: the dataset's test.sh compares /app/selected_asin.txt with the expected product.
set -euo pipefail
mkdir -p /logs/verifier
test -s /app/selected_asin.txt && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt
