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

from collections import defaultdict
from typing import Any

from pydantic import ConfigDict

from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyResponse
from resources_servers.collab_intel.task_data import TaskData


KEY_METRICS = (
    "collab_intel/score",
    "collab_intel/scored_rows",
    "collab_intel/alone_pass_rate",
    "collab_intel/unfinished",
)


class CollabIntelRunRequest(BaseRunRequest, TaskData):
    pass


class CollabIntelVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")


class CollabIntelMetrics:
    @staticmethod
    def _score(tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Upstream score: test pass rate per dimension over completed rows that passed alone, then the mean over
        dimensions, each weighted equally. A dimension with no such row is left out of the mean. Also the gate pass
        rate over finished rows and the count of unfinished rows, which the score leaves out."""
        by_dimension = defaultdict(list)
        rollouts = [r for task in tasks for r in task]
        for rollout in rollouts:
            if rollout.get("alone_pass") and not rollout.get("mask_sample") and rollout.get("test_pass") is not None:
                by_dimension[rollout["dimension"]].append(float(rollout["test_pass"]))
        rates = {d: sum(v) / len(v) for d, v in sorted(by_dimension.items())}
        metrics = {f"collab_intel/{d}": 100 * rate for d, rate in rates.items()}
        if rates:
            metrics["collab_intel/score"] = 100 * sum(rates.values()) / len(rates)
        metrics["collab_intel/scored_rows"] = sum(len(v) for v in by_dimension.values())
        finished = [bool(r.get("alone_pass")) for r in rollouts if not r.get("unfinished")]
        if finished:
            metrics["collab_intel/alone_pass_rate"] = 100 * sum(finished) / len(finished)
        metrics["collab_intel/unfinished"] = len(rollouts) - len(finished)
        return metrics

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        return self._score(tasks)

    def compute_repeat_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        return self._score(tasks)

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in agent_metrics.items() if k in KEY_METRICS}
