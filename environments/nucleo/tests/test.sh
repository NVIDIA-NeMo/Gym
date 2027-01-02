#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Score the agent's bundle with Nucleo's scorer: best-of-5 TM-score against the target's reference. The work is in
# score_bundle.py, which writes /logs/verifier/reward.json and exits 75 (a masked rollout) only when the verifier
# itself cannot grade. Its exit status is this script's.
set -u
exec python "$(dirname "${BASH_SOURCE[0]}")/score_bundle.py"
