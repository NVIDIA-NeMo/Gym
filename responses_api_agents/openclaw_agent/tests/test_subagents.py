# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sandbox sessions that offer OpenClaw sub-agents: the staged run, the collected session tree and its reporting."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from responses_api_agents.openclaw_agent import sandbox as openclaw_sandbox
from responses_api_agents.openclaw_agent.tests.test_sandbox import (  # noqa: F401
    close_body,
    events,
    keep_history_in_sqlite,
    seed,
    setup,
    staged,
)


CHILD_KEY = "agent:main:subagent:5f0c"
CHILD_ID = "child-session"


def message(role: str, **fields) -> dict:
    return {"type": "message", "message": {"role": role, **fields}}


def root_events(*, stop_reason: str = "stop") -> str:
    """A root session that starts one sub-agent, yields, and answers in the turn the sub-agent's result starts."""
    accepted = json.dumps({"status": "accepted", "childSessionKey": CHILD_KEY, "runId": "run-1"}, indent=2)
    return "\n".join(
        json.dumps(event)
        for event in [
            message("user", content="task"),
            message(
                "assistant",
                responseId="call-1",
                content=[
                    {"type": "toolCall", "id": "tool-1", "name": "sessions_spawn", "arguments": {"task": "PONG"}}
                ],
                usage={"input": 10, "output": 3, "cacheRead": 2},
                stopReason="toolUse",
            ),
            message("toolResult", toolCallId="tool-1", content=[{"type": "text", "text": accepted}]),
            message("user", content="[Subagent Context] Every subagent in this batch has now settled."),
            message(
                "assistant",
                responseId="call-2",
                content=[{"type": "text", "text": "The sub-agent said PONG"}],
                usage={"input": 5, "output": 2},
                stopReason=stop_reason,
            ),
        ]
    )


def child_events() -> str:
    return "\n".join(
        json.dumps(event)
        for event in [
            message("user", content="[Subagent Task] Reply with exactly the word PONG."),
            message(
                "assistant",
                responseId="child-call-1",
                content=[{"type": "text", "text": "PONG"}],
                usage={"input": 7, "output": 1},
                stopReason="stop",
            ),
        ]
    )


def export_session_tree(sandbox, *, tree_fails: bool = False, calls: list | None = None):
    """Answer the exporter as OpenClaw 2026.11.5's SQLite store would: every session, or the one asked for."""

    async def export(argv, **kwargs):
        if calls is not None:
            calls.append(argv)
        destination = argv[4]
        root_id = sandbox.directory.rsplit("/", 1)[-1]
        sessions = f"{destination}/main/sessions"
        if len(argv) == 6:
            sandbox.files[f"{sessions}/{argv[5]}.jsonl"] = sandbox.events
        elif tree_fails:
            return SimpleNamespace(error_type=None, return_code=1, stdout="", stderr="sdk import failed")
        else:
            sandbox.files[f"{sessions}/{root_id}.jsonl"] = sandbox.events
            sandbox.files[f"{sessions}/{CHILD_ID}.jsonl"] = child_events()
            sandbox.files[f"{sessions}/sessions.json"] = json.dumps(
                {
                    f"agent:main:explicit:{root_id}": {"sessionId": root_id, "sessionFile": f"{root_id}.jsonl"},
                    CHILD_KEY: {
                        "sessionId": CHILD_ID,
                        "sessionFile": f"{CHILD_ID}.jsonl",
                        "spawnedBy": f"agent:main:explicit:{root_id}",
                        "parentSessionKey": f"agent:main:explicit:{root_id}",
                    },
                }
            )
        return SimpleNamespace(error_type=None, return_code=0, stdout="", stderr="")

    keep_history_in_sqlite(sandbox, export)


def run_session(agent, *, prompt: str = "task"):
    """Seed a session, run one activation and close it; return the response and the close response."""
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
        created.raise_for_status()
        response = client.post("/ng-rollout/openclaw-smoke-a2/v1/responses", json={"input": prompt})
        closed = client.post("/v1/agent_sessions/close", json=close_body(created.json()["agent_session_id"]))
        closed.raise_for_status()
    return response, closed


def test_subagents_are_off_by_default_and_the_turn_runs_locally(setup):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    assert agent.config.subagents is False
    export_session_tree(sandbox)

    response, _ = run_session(agent)

    assert response.status_code == 200, response.text
    directory = sandbox.directory
    runtime = f"/tmp/nemo-gym-openclaw-node-24.22.3-{agent.config.openclaw_version}"
    payload = staged(sandbox)
    assert payload["command"][:5] == [
        f"{runtime}/node/bin/node",
        f"{runtime}/openclaw/node_modules/openclaw/openclaw.mjs",
        "agent",
        "--local",
        "--json",
    ]
    config = json.loads(sandbox.files[f"{directory}/home/.openclaw/openclaw.json"])
    assert config["tools"]["allow"] == ["read", "write", "edit", "exec", "process"]
    assert "gateway" not in config
    assert f"{directory}/run_gateway_turn.mjs" not in sandbox.files
    assert not any(path.endswith("/sessions.json") for path in sandbox.files)


def test_subagents_offer_the_tools_and_run_the_turn_through_a_gateway(setup):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    export_session_tree(sandbox)

    response, _ = run_session(agent)

    assert response.status_code == 200, response.text
    directory = sandbox.directory
    session_id = directory.rsplit("/", 1)[-1]
    runtime = f"/tmp/nemo-gym-openclaw-node-24.22.3-{agent.config.openclaw_version}"
    payload = staged(sandbox)
    # One supervised command, as without sub-agents: the script takes the launcher and the same agent arguments.
    assert payload["command"] == [
        f"{runtime}/node/bin/node",
        f"{directory}/run_gateway_turn.mjs",
        f"{runtime}/openclaw/node_modules/openclaw/openclaw.mjs",
        f"{directory}/home/.openclaw",
        session_id,
        "--agent",
        "main",
        "--session-id",
        session_id,
        "--thinking",
        "off",
        "--model",
        "nemo/test-model",
        "--message-file",
        f"{directory}/prompt.txt",
        "--timeout",
        "900",
    ]
    assert payload["env"]["OPENCLAW_STATE_DIR"] == f"{directory}/home/.openclaw"
    # The script sets the Gateway's port and token itself; neither is staged.
    assert not any(name.startswith("OPENCLAW_GATEWAY") for name in payload["env"])
    assert (
        sandbox.files[f"{directory}/run_gateway_turn.mjs"]
        == Path(openclaw_sandbox.__file__).with_name("run_gateway_turn.mjs").read_text()
    )
    config = json.loads(sandbox.files[f"{directory}/home/.openclaw/openclaw.json"])
    assert config["tools"]["allow"] == [
        "read",
        "write",
        "edit",
        "exec",
        "process",
        "sessions_spawn",
        "sessions_yield",
        "subagents",
    ]
    assert config["gateway"] == {"mode": "local", "bind": "loopback", "auth": {"mode": "token"}}
    # Sub-agents call the model through the same provider, so their calls carry the root session's ID.
    assert config["models"]["providers"]["nemo"]["headers"] == {"x-session-id": session_id}
    assert config["plugins"] == {"enabled": False}


def test_subagents_need_a_release_whose_gateway_was_checked(setup):
    agent, sandbox = setup
    agent.config.subagents = True
    assert agent.config.openclaw_version == "2026.6.11"
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=seed().model_dump(mode="json"))
    assert created.status_code == 422
    assert "subagents requires openclaw_version 2026.11.5 or later" in created.text
    sandbox.exec.assert_not_awaited()


def test_a_sub_agents_calls_and_transcript_are_reported_with_the_root_sessions_answer(setup):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    exports = []
    export_session_tree(sandbox, calls=exports)

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "completed"
    # The answer is the root session's last reply, written after the sub-agent's result arrived.
    assert body["output"][-1]["content"][0]["text"] == "The sub-agent said PONG"
    # Root calls (10 + 2 cached + 3, 5 + 2) and the sub-agent's call (7 + 1).
    assert body["usage"]["input_tokens"] == 24
    assert body["usage"]["output_tokens"] == 6
    assert body["usage"]["total_tokens"] == 30
    # One export of every session; the root is not exported a second time.
    assert [len(argv) for argv in exports] == [5]

    session_id = sandbox.directory.rsplit("/", 1)[-1]
    observations = closed.json()["agent_observations"]
    invocations = [record for record in observations["records"] if record["kind"] == "agent_invocation"]
    assert [record["invocation_id"] for record in invocations] == [session_id, CHILD_KEY]
    root, child = invocations
    assert root["parent_invocation_id"] is None
    assert root["status"] == "completed"
    assert [call["response_id"] for call in root["model_calls"]] == ["call-1", "call-2"]
    assert child["parent_invocation_id"] == session_id
    assert child["spawned_by_tool_call_id"] == "tool-1"
    assert [call["response_id"] for call in child["model_calls"]] == ["child-call-1"]
    assert child["conversation"][-1]["content"][0]["text"] == "PONG"
    codes = {gap["code"] for gap in observations["gaps"]}
    assert "subagent_spawn_tool_unavailable" not in codes
    assert "subagent_hierarchy_unavailable" not in codes
    assert "agent_transcript_unavailable" not in codes


def test_without_a_session_index_the_root_transcript_is_reported_with_a_hierarchy_gap(setup):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    exports = []
    export_session_tree(sandbox, tree_fails=True, calls=exports)

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "completed"
    assert body["output"][-1]["content"][0]["text"] == "The sub-agent said PONG"
    # Only the root session's calls are known.
    assert body["usage"]["total_tokens"] == 22
    assert [len(argv) for argv in exports] == [5, 6]
    observations = closed.json()["agent_observations"]
    assert [record["kind"] for record in observations["records"]].count("agent_invocation") == 1
    assert "subagent_hierarchy_unavailable" in {gap["code"] for gap in observations["gaps"]}


@pytest.mark.parametrize("subagents", [False, True])
def test_a_run_stopped_at_its_deadline_is_reported_the_same_with_and_without_subagents(setup, subagents):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = subagents
    # The supervisor stopped the run while the root session waited for its sub-agent: no result was printed.
    sandbox.result.update(timed_out=True, return_code=143)
    sandbox.stdout = ""
    sandbox.events = "\n".join(root_events().splitlines()[:3])
    export_session_tree(sandbox)

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "incomplete"
    assert body["error"] is None
    assert "ng_agent_outcome" not in body["metadata"]
    assert [item["type"] for item in body["output"]] == ["function_call", "function_call_output"]
    assert closed.json()["agent_observations"]["records"][0]["status"] == "incomplete"
