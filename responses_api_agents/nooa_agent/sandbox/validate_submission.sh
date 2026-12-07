#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Structural check of a submission against the task's sample file (the checker is in
# vendor/scripts/shared next to this file).
# Runs inside the sandbox (no network) and never sees hidden labels.
set -euo pipefail

submission="${1:?Usage: validate_submission.sh SUBMISSION.csv}"
: "${DATA_DIR:?DATA_DIR is required}"
[[ -f "$submission" ]] || { echo "File $submission does not exist." >&2; exit 1; }
# NOOA_SANDBOX_DIR: also found when run as the image's /home/validate_submission.sh (bound over it).
here="${NOOA_SANDBOX_DIR:-$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")}"
exec "${NOOA_VALIDATOR_PYTHON:-/opt/conda/envs/agent/bin/python}" -I \
  "$here/vendor/scripts/shared/validate_kaggle_submission.py" \
  --data-dir "$DATA_DIR" --submission "$submission"
