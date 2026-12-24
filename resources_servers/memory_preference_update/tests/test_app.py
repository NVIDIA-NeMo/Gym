# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from nemo_gym.client import ServerClient
from nemo_gym.verification import exercise_verifier_fixture

from ..app import VERIFIER_FIXTURE, MemoryResourcesConfig, MemoryResourcesServer


def test_verifier_fixture() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE,
            reward_range=(0.0, 1.0),
            higher_is_better=True,
            determinism="unknown",
        )
    )


def test_live_routes_isolate_memory_and_retry_verification() -> None:
    config = MemoryResourcesConfig(host="127.0.0.1", port=8080, entrypoint="app.py", name="memory")
    server = MemoryResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    app = server.setup_webserver()
    cases = map(json.loads, VERIFIER_FIXTURE.cases_path.read_text().splitlines())
    fixture = next(case["request"] for case in cases if case["name"] == "memory_preference_update 0 True solved")
    operations = fixture.pop("operations")
    seed = {"scenario": fixture["scenario"]}

    with TestClient(app) as client, TestClient(app) as other:
        assert client.post("/seed_session", json=seed).status_code == 200
        assert other.post("/seed_session", json=seed).status_code == 200
        for operation in operations:
            if operation == "next_event":
                observed = client.post("/next_event", json={})
            else:
                observed = client.post("/write_memory", json=operation)
            assert observed.status_code == 200
            assert "error" not in observed.json()

        assert client.post("/read_memory", json={}).json()["records"] == fixture["expected_memory"]
        assert other.post("/read_memory", json={}).json()["records"] == seed["scenario"]["initial_memory"]
        rejected = client.post("/write_memory", json={"key": "extra", "value": "overflow"})
        assert "error" in rejected.json()
        for _ in range(2):
            result = client.post("/verify", json=fixture)
            assert result.status_code == 200
            assert result.json()["reward"] == 1.0
        assert client.post("/read_memory", json={}).status_code == 404
        assert other.post("/verify", json=fixture).json()["reward"] == 0.0
