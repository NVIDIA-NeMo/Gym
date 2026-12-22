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
"""Each rollout dispatch adds its tasks, rollouts, in-flight limit and servers to the process's gym_run event."""

import asyncio
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from nemo_gym.client.usage_telemetry import begin_run, record_library_run
from nemo_gym.config.global_config import TASK_INDEX_KEY_NAME
from nemo_gym.rollouts.rollout_collection import _note_usage_telemetry
from nemo_gym.telemetry.concurrency import MeteredSemaphore
from tests.helpers.usage_telemetry import capture_sent, isolate_usage_telemetry, run_events


DEPLOYMENT_CONFIG = OmegaConf.create(
    {
        "env": {"resources_servers": {"example_single_tool_call": {}}},
        "agent": {"responses_api_agents": {"my_agent": {}}},
        "policy_model": {"responses_api_models": {"vllm_model": {"model": "Qwen/Qwen3-8B"}}},
    }
)


def _rows(task_indices: list[int]) -> list[dict]:
    return [{TASK_INDEX_KEY_NAME: index} for index in task_indices]


def test_dispatches_add_up_across_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    isolate_usage_telemetry(monkeypatch, tmp_path)
    monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
    payloads, _ = capture_sent(monkeypatch)
    begin_run()

    # A trainer step: two tasks with four rollouts each, at most 16 in flight.
    _note_usage_telemetry(_rows([0, 0, 0, 0, 1, 1, 1, 1]), DEPLOYMENT_CONFIG, None, 16)
    # A later step through a configured semaphore, with rows that carry no task index (each is its own task).
    _note_usage_telemetry(
        [{}, {}, {}], DEPLOYMENT_CONFIG, MeteredSemaphore(4, component="rollout_driver", limit_name="rollouts"), None
    )
    _note_usage_telemetry(_rows([5]), DEPLOYMENT_CONFIG, asyncio.Semaphore(32), 8)
    record_library_run("success")

    [parameters] = run_events(payloads)
    assert (parameters["taskCount"], parameters["rolloutCount"], parameters["concurrency"]) == (6, 12, 16)
    assert parameters["resourcesServers"] == ["example_single_tool_call"]
    assert parameters["agentHarnesses"] == ["custom"]
    assert parameters["modelNames"] == ["Qwen/Qwen3-8B"]


def test_a_process_without_a_run_records_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A server process, or a library caller that never started a supervisor, dispatches without a run."""
    isolate_usage_telemetry(monkeypatch, tmp_path)
    monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "true")
    payloads, _ = capture_sent(monkeypatch)

    _note_usage_telemetry(_rows([0]), DEPLOYMENT_CONFIG, None, None)
    record_library_run("success")

    assert payloads == []
