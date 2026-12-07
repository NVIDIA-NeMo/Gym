# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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


from collections.abc import Mapping
from typing import Any

from nemo_gym.config import TASK_INDEX_KEY_NAME, AggregateMetrics, AggregateMetricsRequest


def _rollout_category(rollout: Mapping[str, Any]) -> str | None:
    """The category a rollout names: its verify response's, else its task's ``verifier_metadata``."""
    if rollout.get("category"):
        return rollout["category"]
    metadata = rollout.get("verifier_metadata")
    categories = metadata.get("categories") if isinstance(metadata, Mapping) else None
    return categories[0] if categories else None


def _label_task_categories(rollouts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give every rollout its task's category, taken from any rollout of the task in this request.

    A rollout scored zero before it reached ``verify`` may name no category. Labelling the whole request before
    aggregation keeps it in its category both for the full run and for its repeat, which is aggregated alone.
    """
    categories: dict[Any, str] = {}
    for rollout in rollouts:
        category = _rollout_category(rollout)
        if category:
            categories.setdefault(rollout.get(TASK_INDEX_KEY_NAME, 0), category)
    labelled = []
    for rollout in rollouts:
        category = categories.get(rollout.get(TASK_INDEX_KEY_NAME, 0))
        labelled.append({**rollout, "category": category} if category and not rollout.get("category") else rollout)
    return labelled


def _category_reward_metrics(tasks: list[list[dict[str, Any]]]) -> dict[str, float]:
    """Mean reward of each CVDP category, as ``mean/<category>/reward`` (for example ``mean/cid003/reward``).

    The categories are the ones the rollouts carry, so each dataset reports its own.
    """
    rewards: dict[str, list[float]] = {}
    for task_rollouts in tasks:
        for rollout in task_rollouts:
            if rollout.get("category"):
                rewards.setdefault(rollout["category"], []).append(float(rollout.get("reward", 0.0)))
    return {f"mean/{category}/reward": sum(values) / len(values) for category, values in sorted(rewards.items())}


class CVDPMetrics:
    async def aggregate_metrics(self, body: AggregateMetricsRequest) -> AggregateMetrics:
        return await super().aggregate_metrics(
            AggregateMetricsRequest(verify_responses=_label_task_categories(body.verify_responses))
        )

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        return _category_reward_metrics(tasks)

    def compute_repeat_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        return _category_reward_metrics(tasks)
