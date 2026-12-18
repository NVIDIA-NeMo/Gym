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
set -euo pipefail

mkdir -p /logs/verifier
cp /app/eval_answer.json /logs/verifier/eval_answer.json

python3 /tests/reference_grader.py \
    /tests/eval_config.json \
    /logs/verifier/eval_answer.json \
    > /logs/verifier/grading_result.json

python3 - <<'PY'
import json
from pathlib import Path

output_dir = Path("/logs/verifier")
result = json.loads((output_dir / "grading_result.json").read_text())
(output_dir / "reward.json").write_text(json.dumps({"reward": 1.0 if result["passed"] else 0.0}) + "\n")
PY
