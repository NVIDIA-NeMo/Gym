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

"""Verify the real-model NOOA stateful smoke rollout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _arguments(item: dict[str, Any]) -> dict[str, Any]:
    arguments = item.get("arguments", {})
    return json.loads(arguments) if isinstance(arguments, str) else arguments


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", type=Path, required=True)
    args = parser.parse_args()

    with args.rollouts.open(encoding="utf-8") as rollouts_file:
        rollouts = [json.loads(line) for line in rollouts_file if line.strip()]

    assert len(rollouts) == 1, f"expected one rollout, found {len(rollouts)}"
    rollout = rollouts[0]
    response = rollout["response"]
    assert response["status"] == "completed", response.get("error")
    assert response["error"] is None
    assert response["usage"]["input_tokens"] > 0
    assert response["usage"]["output_tokens"] > 0
    assert rollout["reward"] == 1.0
    # Episode results contain the verifier response, not a copy of task seed metadata.

    resource_names = {"increment_counter", "get_counter_value"}
    calls = [item for item in response["output"] if item.get("type") == "function_call"]
    resource_calls = [(item["name"], _arguments(item)) for item in calls if item.get("name") in resource_names]
    assert resource_calls == [
        ("increment_counter", {"count": 1}),
        ("increment_counter", {"count": 2}),
        ("get_counter_value", {}),
    ]

    trajectory = rollout["ng_trajectory"]
    assert trajectory["turns"]
    assert trajectory["model_calls"]
    assert any(turn["model_calls"] for turn in trajectory["turns"])
    tool_calls = [call for call in trajectory["tool_calls"] if call["tool_name"] in resource_names]
    assert [call["tool_name"] for call in tool_calls] == [name for name, _ in resource_calls]
    assert all(call["status"] == "completed" for call in tool_calls)
    assert json.loads(tool_calls[-1]["output"]) == {"count": 6}

    observations = rollout["ng_agent_observations"]
    assert observations["source"] == "nooa"
    assert rollout["_ng_environment_server"] == "example_session_state_mgmt_environment_server"
    assert rollout["_ng_result_type"] == "single_agent_turn"
    assert rollout["_ng_task_id"] == {"taskset": "nooa-counter", "task_id": "counter-0"}


if __name__ == "__main__":
    main()
