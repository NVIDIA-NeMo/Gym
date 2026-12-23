# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from nemo_gym.config.global_config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME
from resources_servers.non_agentic_if.app import ResourcesConfig, ResourcesServer


@pytest.mark.asyncio
async def test_resources_server_reaggregates_saved_outcomes_without_running_tasks() -> None:
    app = ResourcesServer.model_construct(
        server_client=MagicMock(), config=ResourcesConfig.model_construct(name="test")
    ).setup_webserver()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        results = [
            {
                TASK_INDEX_KEY_NAME: index,
                ROLLOUT_INDEX_KEY_NAME: 0,
                "task_id": f"synthetic-{index}",
                "selected_count": 3,
                "reward": float(grade == "pass"),
                "mask_sample": grade is None,
                "grade": grade,
            }
            for index, grade in enumerate(("pass", "fail", None))
        ]
        response = await client.post("/aggregate_metrics", json={"verify_responses": results})
        response.raise_for_status()
        summary = response.json()
        assert summary["key_metrics"]["composite/complete_accuracy"] is None
        assert summary["agent_metrics"]["composite/accuracy_among_scored"] == 0.5
        assert summary["agent_metrics"]["count/unattempted"] == 568
        assert summary["agent_metrics"]["count/unscored"] == 1
        assert len(summary["group_level_metrics"]) == 2


@pytest.mark.asyncio
async def test_rejects_duplicate_tasks_instead_of_double_counting() -> None:
    app = ResourcesServer.model_construct(
        server_client=MagicMock(), config=ResourcesConfig.model_construct(name="test")
    ).setup_webserver()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        row = {"task_id": "duplicate", "selected_count": 2, "grade": "pass", "reward": 1, "mask_sample": False}
        response = await client.post("/aggregate_metrics", json={"verify_responses": [row, row]})
        assert response.status_code == 422
        assert response.json()["detail"] == "Expected one result per selected benchmark task"


@pytest.mark.asyncio
async def test_offline_verification():
    from nemo_gym.verification.verifier_fixture import exercise_verifier_fixture
    from resources_servers.non_agentic_if.app import VERIFIER_FIXTURE

    results = await exercise_verifier_fixture(VERIFIER_FIXTURE, reward_range=[0, 1], determinism="stochastic")
    assert len(results) == 3
