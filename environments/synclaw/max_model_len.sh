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
#
# Print the context limit of the BioNeMo-SynClaw release pinned in resources_servers/synclaw/pyproject.toml,
# for serving the model with the same limit the agent falls back to:
#
#   vllm serve ... --max-model-len "$(bash environments/synclaw/max_model_len.sh)"
set -euo pipefail

pyproject="$(dirname "$0")/../../resources_servers/synclaw/pyproject.toml"
exec uv run --quiet --no-project --python 3.13 --with "$(grep -o 'synclaw @ [^"]*' "$pyproject")" \
    python -c 'from synclaw.rollout.policy import DEFAULT_MAX_MODEL_LEN; print(DEFAULT_MAX_MODEL_LEN)'
