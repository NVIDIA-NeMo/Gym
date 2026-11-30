# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sqlite3
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from responses_api_agents.opencode_agent.snapshot import snapshot
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import seed, setup  # noqa: F401


@pytest.mark.parametrize("conflict", [None, "id", "sessionID"])
def test_database_projection_supplies_only_row_owned_message_identity(setup, tmp_path, conflict):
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
    if conflict:
        with pytest.raises(ValueError, match="conflicts with its database row"):
            snapshot(database, tmp_path, harness_session_id="parent-session", previous_message_ids=[])
        assert not (tmp_path / "export.json").exists()
        return
    snapshot(database, tmp_path, harness_session_id="parent-session", previous_message_ids=[])
    snapshot_export = json.loads((tmp_path / "export.json").read_text())
    for message in snapshot_export["messages"]:
        assert message["info"]["id"] == message["id"]
        assert message["info"]["sessionID"] == "parent-session"
    sandbox.events = json.dumps(snapshot_export)
    agent.server_client.global_config_dict = OmegaConf.merge(
        agent.server_client.global_config_dict,
        {
            "token_id_capture": {
                "enabled": True,
                "all_agents": True,
                "external_staging": True,
                "rebuild_response": False,
            },
        },
    )
    lookup = AsyncMock(return_value="served-root")
    with patch("responses_api_agents.opencode_agent.app.captured_terminal_response_id", lookup):
        with TestClient(agent.setup_webserver()) as http:
            http.post("/v1/agent_sessions", json=seed().model_dump(mode="json")).raise_for_status()
            reply = http.post("/ng-rollout/opencode-smoke-a2/v1/responses", json={"input": "task"})
            reply.raise_for_status()
    assert reply.json()["terminal_response_id"] == "served-root"
    assert lookup.await_args.kwargs["invocation_id"] == "parent-session"
    assert lookup.await_args.kwargs["native_message_id"] == snapshot_export["messages"][-1]["id"]
