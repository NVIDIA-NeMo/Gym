#!/usr/bin/env bash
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

set -u

# environment/tools/server.py appends one JSON line per get_greeting call.
calls=/logs/agent/hello-tools-calls.jsonl
mkdir -p /logs/verifier
echo "get_greeting calls:"
cat "$calls" 2>/dev/null || echo "none"

reward=0
# The agent must have called the tool for "NeMo Gym" and saved its greeting, with or without a final newline.
if grep -qxF '{"name": "NeMo Gym"}' "$calls" 2>/dev/null; then
  if printf 'Hello, NeMo Gym!' | cmp -s - /workspace/tool-greeting.txt ||
    printf 'Hello, NeMo Gym!\n' | cmp -s - /workspace/tool-greeting.txt; then
    reward=1
  fi
fi
printf '%s\n' "$reward" > /logs/verifier/reward.txt
