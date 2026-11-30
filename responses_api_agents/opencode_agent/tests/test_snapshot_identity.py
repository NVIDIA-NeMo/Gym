# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import sqlite3
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from nemo_gym.models.token_capture import FileLineageStore
from responses_api_agents.opencode_agent.snapshot import snapshot
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import seed, setup  # noqa: F401


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("conflict", [None, "id", "sessionID"])
def test_database_projection_supplies_only_row_owned_message_identity(setup, tmp_path, monkeypatch, conflict, capture):
    agent, sandbox = setup
    export = json.loads(sandbox.events)
    database = tmp_path / "opencode.db"
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE session (id TEXT, parent_id TEXT, time_created INTEGER);
            CREATE TABLE message (id TEXT, session_id TEXT, time_created INTEGER, data TEXT);
            CREATE TABLE part (id TEXT, message_id TEXT, time_created INTEGER, data TEXT);
            INSERT INTO session VALUES ('parent-session', NULL, 0);
        """)
        for index, message in enumerate(export["messages"]):
            info = dict(message["info"])
            identity = info.pop("id", f"message-{index}")
            info.pop("sessionID", None)
            if conflict and index == len(export["messages"]) - 1:
                info[conflict] = "foreign"
            db.execute("INSERT INTO message VALUES (?,?,?,?)", (identity, "parent-session", index, json.dumps(info)))
            for ordinal, part in enumerate(message["parts"]):
                db.execute(
                    "INSERT INTO part VALUES (?,?,?,?)", (f"part-{ordinal}", identity, ordinal, json.dumps(part))
                )
    snapshot(database, tmp_path, harness_session_id="parent-session", previous_message_ids=[])
    snapshot_export = json.loads((tmp_path / "export.json").read_text())
    for message in snapshot_export["messages"]:
        if conflict and message is snapshot_export["messages"][-1]:
            assert "id" not in message["info"] and "sessionID" not in message["info"]
            continue
        assert message["info"]["id"] == message["id"]
        assert message["info"]["sessionID"] == "parent-session"
    sandbox.events = json.dumps(snapshot_export)
    agent.server_client.global_config_dict = OmegaConf.merge(
        agent.server_client.global_config_dict,
        {
            "token_id_capture": {
                "enabled": capture,
                "all_agents": True,
                "external_staging": True,
                "rebuild_response": False,
            },
        },
    )
    from tests.unit_tests.agents.utils.test_terminal_response import Response, commit

    monkeypatch.setenv("NEMO_GYM_TOKEN_CAPTURE_CONTROL_TOKEN", "test")
    manifest = asyncio.run(
        commit(
            FileLineageStore(tmp_path / "ledger"),
            mode="fingerprint",
            kind="assistant",
            session_id="parent-session",
            assistant_id=snapshot_export["messages"][-1]["id"],
        )
    )
    agent.server_client.request = AsyncMock(return_value=Response(manifest))
    with TestClient(agent.setup_webserver()) as http:
        seeded = seed().model_copy(
            update={"episode_id": seed().episode_id.model_copy(update={"rollout_id": "rollout-1", "attempt": 0})}
        )
        http.post("/v1/agent_sessions", json=seeded.model_dump(mode="json")).raise_for_status()
        reply = http.post("/ng-rollout/rollout-1/v1/responses", json={"input": "task"})
        reply.raise_for_status()
    assert reply.json()["output"][-1]["content"][0]["text"] == "Fixed"
    assert reply.json().get("terminal_response_id") == ("served-root" if capture and not conflict else None)
    if conflict or not capture:
        agent.server_client.request.assert_not_awaited()
    else:
        assert agent.server_client.request.await_count == 1
        assert agent.server_client.request.await_args.kwargs["url_path"].endswith("/rollouts/rollout-1/manifest")
