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
set -euo pipefail

mkdir -p /logs/artifacts
mkdir -p /logs/verifier

shopt -s nullglob
artifacts=(.harbor/artifacts/*)
if (( ${#artifacts[@]} )); then
    mv "${artifacts[@]}" /logs/artifacts
fi

if [[ -f /logs/artifacts/judge_error.json ]]; then
    printf '%s\n' '[ERROR] Judging failed; reward is unavailable. See /logs/artifacts/judge_error.json.' >&2
    exit 1
elif [[ -f /logs/artifacts/reward.json ]]; then
    mv /logs/artifacts/reward.json /logs/verifier
else
    printf '%s\n' '[WARNING] /logs/artifacts/reward.json was not found; using reward 0.' >&2
    printf '0\n' > /logs/verifier/reward.txt
fi
