#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -eu
cd -- "$(dirname -- "$0")"

# Gym stages each request in its own directory and supplies the pinned interpreter.
if [[ $# -eq 1 ]]; then
    exec "$1" -I sandbox_runner.py request.json result.json
fi

# Harbor stages the same files in /tests and runs test.sh without arguments.
logs=/logs/verifier
rm -f -- "$logs/reward.json" "$logs/reward.txt" "$logs/result.json"
python3 -I sandbox_runner.py request.json "$logs/result.json" || exit 75
python3 -I - "$logs" <<'PY'
import json
import sys
from pathlib import Path

logs = Path(sys.argv[1])
result = json.loads((logs / "result.json").read_text())
if result["outcome"] != "checked":
    sys.exit(75)  # Harbor's verifier-unavailable exit code.
(logs / "reward.json").write_text(json.dumps({"reward": result["value"]["reward"]}))
PY
