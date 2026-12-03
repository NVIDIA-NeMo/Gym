# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from fastapi.testclient import TestClient

from responses_api_agents.codex_agent.app import parse_exec_jsonl
from responses_api_agents.codex_agent.tests.test_sandbox_sessions import close_body, events, seed, setup  # noqa: F401


ADVISORY = (
    "Skill descriptions were shortened to fit the 2% skills context budget. "
    "Codex can still see every skill, but some descriptions are shorter. "
    "Disable unused skills or plugins to leave more room for the rest."
)


@pytest.mark.parametrize(
    "condition",
    [
        "completed",
        "in-turn",
        "unknown-error",
        "changed-text",
        "later-error",
        "failed-exit",
        "unknown-exit",
        "failed-turn",
        "missing-terminal",
        "timeout",
        "missing-start",
    ],
)
def test_skill_budget_notice_requires_exact_text_and_confirmed_session_success(setup, condition):
    agent, sandbox = setup
    notice = {"type": "item.completed", "item": {"id": "skill-warning", "type": "error", "message": ADVISORY}}
    transcript = [{"type": "turn.started"}, *(json.loads(line)[1] for line in events().splitlines())]
    transcript.insert(2 if condition == "in-turn" else 0, notice)
    if condition == "unknown-error":
        notice["item"]["message"] = "Unknown model call error"
    elif condition == "changed-text":
        notice["item"]["message"] += " Additional error."
    elif condition == "later-error":
        transcript.insert(
            -1, {"type": "item.completed", "item": {"type": "error", "message": "Unknown model call error"}}
        )
    elif condition == "failed-exit":
        sandbox.result["return_code"] = 1
    elif condition == "unknown-exit":
        sandbox.result["return_code"] = None
    elif condition == "failed-turn":
        transcript[-1] = {"type": "turn.failed", "error": {"message": "model error"}}
    elif condition == "missing-terminal":
        transcript.pop()
    elif condition == "timeout":
        sandbox.result["timed_out"] = True
    elif condition == "missing-start":
        transcript.remove({"type": "turn.started"})
    sandbox.events = "\n".join(json.dumps([float(index), event]) for index, event in enumerate(transcript))
    accepted = condition in ("completed", "in-turn")
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        response = client.post("/ng-rollout/codex-smoke-a2/v1/responses", json={"input": "task"})
        assert response.status_code == (200 if accepted else 502), response.text
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        closed.raise_for_status()
    advisories = [
        gap for gap in closed.json()["agent_observations"]["gaps"] if gap["code"] == "skill_context_budget_advisory"
    ]
    if accepted:
        body = response.json()
        assert body["status"] == "completed" and body["error"] is None
        assert body["output"][-1]["content"][0]["text"] == "Fixed"
        assert body["usage"]["total_tokens"] == 22
        assert [gap["detail"] for gap in advisories] == [ADVISORY]
    else:
        assert not advisories
        assert notice["item"]["message"] in response.json()["detail"]
        if condition == "later-error":
            assert "Unknown model call error" in response.json()["detail"]


def test_shared_parser_keeps_skill_notice_as_an_error():
    # Legacy /run uses this parser directly, without the session-only advisory guard.
    output, metadata = parse_exec_jsonl(
        json.dumps(
            {
                "type": "item.completed",
                "item": {"type": "error", "message": ADVISORY},
            }
        )
    )
    assert not output
    assert metadata["errors"] == [ADVISORY]
