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

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
E2E_DIR="${E2E_DIR:-$(mktemp -d "${RUNNER_TEMP:-/tmp}/nemo-gym-nooa-stateful.XXXXXX")}"
RESULTS_DIR="$E2E_DIR/results"
WORKSPACE_DIR="$E2E_DIR/workspace"
VENV_ROOT="$E2E_DIR/venvs"
HEAD_PORT="${HEAD_PORT:-11000}"
SERVER_TIMEOUT_SECS="${SERVER_TIMEOUT_SECS:-900}"
GYM_BIN="${GYM_BIN:-gym}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
POLICY_MODEL_TYPE="${POLICY_MODEL_TYPE:-vllm_model}"
GYM_PID=""


: "${POLICY_BASE_URL:?Set POLICY_BASE_URL to the real model endpoint}"
: "${POLICY_API_KEY:?Set POLICY_API_KEY for the real model endpoint}"
: "${POLICY_MODEL_NAME:?Set POLICY_MODEL_NAME to the served model name}"

: "${POLICY_CONTEXT_WINDOW:?Set POLICY_CONTEXT_WINDOW to the served context window in tokens}"
: "${POLICY_MAX_OUTPUT_TOKENS:?Set POLICY_MAX_OUTPUT_TOKENS to the model reply cap}"
: "${POLICY_TEMPERATURE:?Set POLICY_TEMPERATURE to the sampling temperature}"
: "${POLICY_TOP_P:?Set POLICY_TOP_P to the nucleus sampling probability}"
: "${POLICY_REASONING_EFFORT:?Set POLICY_REASONING_EFFORT to none or a supported reasoning effort}"
: "${POLICY_MEDIA_INPUTS:?Set POLICY_MEDIA_INPUTS to a Hydra list, such as [] or [image]}"

show_log_tail() {
  local log_path="$1"
  if [[ -f "$log_path" ]]; then
    echo "===== Last 200 lines of Gym log =====" >&2
    tail -n 200 "$log_path" >&2
  fi
}

stop_process() {
  local pid="$1"
  if [[ -z "$pid" ]] || ! kill -0 -- "-$pid" 2>/dev/null; then
    return
  fi
  # Gym launches server wrappers and log pipes; stop the whole owned session.
  kill -INT -- "-$pid" 2>/dev/null || true
  for _ in $(seq 1 10); do
    if ! kill -0 -- "-$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null || true
      return
    fi
    sleep 1
  done
  kill -KILL -- "-$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}

cleanup() {
  local exit_code=$?
  trap - EXIT
  stop_process "$GYM_PID"
  if [[ "$exit_code" -ne 0 ]]; then
    show_log_tail "$RESULTS_DIR/gym.log"
  fi
  exit "$exit_code"
}
trap cleanup EXIT

command -v "$GYM_BIN" >/dev/null || { echo "Gym executable is not available: $GYM_BIN" >&2; exit 1; }
command -v "$PYTHON_BIN" >/dev/null || { echo "Python executable is not available: $PYTHON_BIN" >&2; exit 1; }
[[ "$E2E_DIR" == /* && "$E2E_DIR" != "/" ]] || { echo "E2E_DIR must be an absolute non-root path" >&2; exit 2; }

mkdir -p "$RESULTS_DIR" "$WORKSPACE_DIR" "$VENV_ROOT"
# Materialized task rows carry their own sampling settings; the collector rejects
# sampling CLI overrides for already materialized inputs.
"$PYTHON_BIN" - \
  "$ROOT_DIR/resources_servers/example_session_state_mgmt/data/example_nooa_tasks.jsonl" \
  "$RESULTS_DIR/task-input.jsonl" <<'PYTHON'
import json
import sys
from pathlib import Path

with Path(sys.argv[1]).open() as source, Path(sys.argv[2]).open("w") as target:
    for line in source:
        if not line.strip():
            continue
        row = json.loads(line)
        row["task_input"]["responses_create_params"].update(temperature=0, max_output_tokens=2048)
        target.write(json.dumps(row) + "\n")
PYTHON
unset UV_RUN_RECURSION_DEPTH
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0

cd "$WORKSPACE_DIR"
"$PYTHON_BIN" -c \
  "import os, signal, sys; os.setsid(); signal.signal(signal.SIGINT, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])" \
  "$GYM_BIN" env start \
  --config "$ROOT_DIR/resources_servers/example_session_state_mgmt/configs/example_session_state_mgmt_nooa.yaml" \
  --model-type "$POLICY_MODEL_TYPE" \
  --model-url "$POLICY_BASE_URL" \
  --model-api-key "$POLICY_API_KEY" \
  --model "$POLICY_MODEL_NAME" \
  "++example_session_state_mgmt_nooa_agent.responses_api_agents.nooa_agent.context_window=$POLICY_CONTEXT_WINDOW" \
  "++example_session_state_mgmt_nooa_agent.responses_api_agents.nooa_agent.max_output_tokens=$POLICY_MAX_OUTPUT_TOKENS" \
  "++example_session_state_mgmt_nooa_agent.responses_api_agents.nooa_agent.temperature=$POLICY_TEMPERATURE" \
  "++example_session_state_mgmt_nooa_agent.responses_api_agents.nooa_agent.top_p=$POLICY_TOP_P" \
  "++example_session_state_mgmt_nooa_agent.responses_api_agents.nooa_agent.reasoning_effort=$POLICY_REASONING_EFFORT" \
  "++example_session_state_mgmt_nooa_agent.responses_api_agents.nooa_agent.media_inputs=$POLICY_MEDIA_INPUTS" \
  "++head_server.host=127.0.0.1" \
  "++head_server.port=$HEAD_PORT" \
  "++uv_venv_dir=$VENV_ROOT" \
  "++observability_enabled=true" \
  "++model_call_capture_dir=$RESULTS_DIR/model-call-capture" \
  "+nemo_gym_log_dir=$RESULTS_DIR/component-logs" \
  > "$RESULTS_DIR/gym.log" 2>&1 &
GYM_PID=$!

"$ROOT_DIR/scripts/wait_for_servers.sh" "$GYM_PID" "$HEAD_PORT" "$SERVER_TIMEOUT_SECS"

"$GYM_BIN" eval run \
  --no-serve \
  --agent example_session_state_mgmt_nooa_agent \
  --input "$RESULTS_DIR/task-input.jsonl" \
  --output "$RESULTS_DIR/rollouts.jsonl" \
  --limit 1 \
  --concurrency 1 \
  "++environment_server_routes.nooa-counter=example_session_state_mgmt_environment_server" \
  "++head_server.host=127.0.0.1" \
  "++head_server.port=$HEAD_PORT"

"$PYTHON_BIN" "$ROOT_DIR/responses_api_agents/nooa_agent/smoke/verify_stateful_rollout.py" \
  --rollouts "$RESULTS_DIR/rollouts.jsonl"

echo "NOOA stateful smoke passed; artifacts retained at $RESULTS_DIR"
