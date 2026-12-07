# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.agents import AgentContinuationRequirements
from responses_api_agents.opencode_agent.sandbox import OpenCodeSandboxSession
from responses_api_agents.opencode_agent.snapshot import NoRootSessionError
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import (
    active_sessions,
    close_body,
    seed,
    setup,  # noqa: F401
)


@pytest.mark.parametrize(
    "failure",
    ["snapshot", "no_root", "download", "json", "shape", "message", "parts", "usage", "finish"],
)
def test_single_turn_transcript_failures_are_best_effort(setup, monkeypatch, caplog, failure):
    agent, sandbox = setup
    if failure in {"snapshot", "no_root"}:
        error = NoRootSessionError("no session") if failure == "no_root" else RuntimeError("snapshot unavailable")
        monkeypatch.setattr(OpenCodeSandboxSession, "snapshot", AsyncMock(side_effect=error))
    elif failure == "download":
        download = sandbox.download

        async def read(source, destination):
            if source.endswith("/opencode.db"):
                raise OSError("database download failed")
            await download(source, destination)

        sandbox.download = read
    elif failure in {"json", "shape", "message"}:
        sandbox.events = {"json": "{broken", "shape": "[]", "message": '{"messages":[null]}'}[failure]
    else:
        export = json.loads(sandbox.events)
        if failure == "parts":
            export["messages"][-1]["parts"] = None
        elif failure == "usage":
            export["usage_messages"] = [None]
        else:
            export["messages"][-1]["info"]["finish"] = []
        sandbox.events = json.dumps(export)

    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        response = client.post("/ng-rollout/opencode-smoke-a2/v1/responses", json={"input": "Fix the code"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "incomplete"
        assert body["output"] == []
        assert body["usage"] is None
        assert body["error"] is None
        assert body["metrics"]["opencode_finished"] is False
        assert body["metadata"]["opencode_export_error"]
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        closed.raise_for_status()
        observations = closed.json()["agent_observations"]
        assert any(gap["code"] == "agent_artifact_unavailable" for gap in observations["gaps"])
        execution = next(record for record in observations["records"] if record["kind"] == "sandbox")
        assert execution["outcome"] == "completed"
        assert execution["exit_code"] == 0
    warning = next(record for record in caplog.records if "OpenCode transcript unavailable" in record.getMessage())
    assert "opencode-smoke-a2" in warning.getMessage()
    assert warning.exc_info is None
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


def test_missing_transcript_preserves_explicit_model_error_event(setup):
    agent, sandbox = setup
    sandbox.events = "{broken"
    download = sandbox.download

    async def read(source, destination):
        if source.endswith("/stdout.jsonl"):
            Path(destination).write_text(json.dumps({"type": "error", "error": {"message": "model unavailable"}}))
        else:
            await download(source, destination)

    sandbox.download = read
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        response = client.post("/ng-rollout/opencode-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == 502
        assert "model unavailable" in response.json()["detail"]
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).raise_for_status()


@pytest.mark.parametrize("mode", ["continuation", "checkpointed", "cancelled"])
async def test_required_capture_and_cancellation_still_propagate(setup, monkeypatch, tmp_path, mode):
    agent, sandbox = setup
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        state = active_sessions(agent)[created.json()["agent_session_id"]]
        if mode == "continuation":
            state.request.continuation = AgentContinuationRequirements()
        elif mode == "checkpointed":
            state.checkpointed = True
        error = asyncio.CancelledError if mode == "cancelled" else RuntimeError
        monkeypatch.setattr(OpenCodeSandboxSession, "snapshot", AsyncMock(side_effect=error("capture interrupted")))
        with pytest.raises(error, match="capture interrupted"):
            await state._collect_artifacts(tmp_path, timeout=10)
        assert state.transcript_error is None
        client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"])).raise_for_status()
