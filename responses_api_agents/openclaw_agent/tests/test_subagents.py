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


def export_session_tree(
    sandbox,
    *,
    tree_fails: bool = False,
    calls: list | None = None,
    children: dict[str, str] | None = None,
    unreached: frozenset[str] = frozenset(),
    root_unreadable: bool = False,
    child_transcript: str | None = None,
):
    """Answer the exporter as OpenClaw 2026.11.5's SQLite store would.

    ``--index`` writes the index of the root session and ``children`` (session key to session ID); session IDs
    write those sessions' transcripts. The exporter stops at its deadline before it writes an ``unreached`` one;
    with ``root_unreadable`` it reports that it could not read the root's, writes the others and fails.
    ``child_transcript`` replaces the transcript of every sub-agent.
    """
    children = {CHILD_KEY: CHILD_ID} if children is None else children

    async def export(argv, **kwargs):
        if calls is not None:
            calls.append(argv)
        destination, selection = argv[4], argv[5:]
        root_id = sandbox.directory.rsplit("/", 1)[-1]
        root_key = f"agent:main:explicit:{root_id}"
        sessions = f"{destination}/main/sessions"
        if selection == ["--index"]:
            if tree_fails:
                return SimpleNamespace(error_type=None, return_code=1, stdout="", stderr="sdk import failed")
            sandbox.files[f"{sessions}/sessions.json"] = json.dumps(
                {
                    root_key: {"sessionId": root_id, "sessionFile": f"{root_id}.jsonl"},
                    **{
                        key: {
                            "sessionId": session_id,
                            "sessionFile": f"{session_id}.jsonl",
                            "spawnedBy": root_key,
                            "parentSessionKey": root_key,
                        }
                        for key, session_id in children.items()
                    },
                }
            )
        failed = root_unreadable and root_id in selection
        for session_id in selection:
            if session_id in unreached:
                return SimpleNamespace(error_type=None, return_code=124, stdout="", stderr="export timed out")
            if session_id == root_id and failed:
                continue
            if session_id == root_id:
                sandbox.files[f"{sessions}/{session_id}.jsonl"] = sandbox.events
            elif session_id in children.values():
                sandbox.files[f"{sessions}/{session_id}.jsonl"] = child_transcript or child_events()
        stderr = f"Could not export OpenClaw session {root_id}\n" if failed else ""
        return SimpleNamespace(error_type=None, return_code=1 if failed else 0, stdout="", stderr=stderr)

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
    assert "modelPolicy" not in config["agents"]["defaults"]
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
    # `sessions_spawn` takes a `model` argument; OpenClaw refuses a model outside this list.
    assert config["agents"]["defaults"]["modelPolicy"] == {"allow": ["nemo/test-model"]}
    assert config["agents"]["defaults"]["model"] == {"primary": "nemo/test-model"}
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
    # The index of every session, then the transcripts of the root session and its sub-agent, root first.
    session_id = sandbox.directory.rsplit("/", 1)[-1]
    assert [argv[5:] for argv in exports] == [["--index"], [session_id, CHILD_ID]]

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
    session_id = sandbox.directory.rsplit("/", 1)[-1]
    assert [argv[5:] for argv in exports] == [["--index"], [session_id]]
    observations = closed.json()["agent_observations"]
    assert [record["kind"] for record in observations["records"]].count("agent_invocation") == 1
    assert "subagent_hierarchy_unavailable" in {gap["code"] for gap in observations["gaps"]}


def test_transcripts_are_selected_before_they_are_exported_and_completed_ones_survive_a_deadline(setup):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    limit = openclaw_sandbox._MAX_SUBAGENT_TRANSCRIPTS
    children = {CHILD_KEY: CHILD_ID, **{f"agent:main:subagent:{n}": f"child-{n}" for n in range(limit + 5)}}
    exports = []
    # The exporter reaches its deadline at the third transcript: the root's and the first sub-agent's are written.
    export_session_tree(sandbox, calls=exports, children=children, unreached=frozenset({"child-0"}))

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    session_id = sandbox.directory.rsplit("/", 1)[-1]
    # Only the root session and the bounded number of sub-agents are named to the exporter that reads transcripts.
    assert [argv[5:] for argv in exports] == [["--index"], [session_id, *list(children.values())[:limit]]]
    body = response.json()
    assert body["output"][-1]["content"][0]["text"] == "The sub-agent said PONG"
    # Root calls and the call of the one sub-agent whose transcript was exported before the deadline.
    assert body["usage"]["total_tokens"] == 30
    observations = closed.json()["agent_observations"]
    invocations = {
        record["invocation_id"]: record for record in observations["records"] if record["kind"] == "agent_invocation"
    }
    # Every session of the index keeps its invocation; only the exported ones have a conversation.
    assert set(invocations) == {session_id, *children}
    assert [call["response_id"] for call in invocations[CHILD_KEY]["model_calls"]] == ["child-call-1"]
    assert invocations["agent:main:subagent:0"]["conversation"] == []
    missing = {gap["invocation_id"] for gap in observations["gaps"] if gap["code"] == "agent_transcript_unavailable"}
    assert missing - {None} == set(children) - {CHILD_KEY}


def test_an_unreadable_root_transcript_keeps_the_index_and_the_sub_agents_transcripts(setup):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    exports = []
    export_session_tree(sandbox, calls=exports, root_unreadable=True)

    _, closed = run_session(agent)

    session_id = sandbox.directory.rsplit("/", 1)[-1]
    # The root transcript is asked for once more on its own after the export of the tree left it out.
    assert [argv[5:] for argv in exports] == [["--index"], [session_id, CHILD_ID], [session_id]]
    observations = closed.json()["agent_observations"]
    invocations = {
        record["invocation_id"]: record for record in observations["records"] if record["kind"] == "agent_invocation"
    }
    assert set(invocations) == {session_id, CHILD_KEY}
    child = invocations[CHILD_KEY]
    assert child["parent_invocation_id"] == session_id
    assert child["conversation"][-1]["content"][0]["text"] == "PONG"
    assert [call["response_id"] for call in child["model_calls"]] == ["child-call-1"]
    # One gap says that the root's transcript is missing, and names the root's invocation.
    missing = [gap["invocation_id"] for gap in observations["gaps"] if gap["code"] == "agent_transcript_unavailable"]
    assert missing == [invocations[session_id]["invocation_id"]]


@pytest.mark.parametrize(
    ("header", "expected_usage", "child_gaps"),
    [
        # The sub-agent's own call (7 + 1) and the root's summary (4 + 6 written to the cache + 2); the root call
        # the sub-agent copied (10 + 2 cached + 3) is among the calls the summary covers.
        ({"inheritedThrough": ["entry-1"]}, (17, 3, 20), set()),
        # A header that does not say which entries are copies: none of the sub-agent's calls is counted.
        (
            {"parentSession": "/sessions/root.jsonl"},
            (10, 2, 12),
            {"model_call_usage_unavailable", "subagent_copied_entries_unavailable"},
        ),
    ],
)
def test_an_unreadable_root_transcript_adds_the_root_usage_summary_to_the_sub_agents_measured_usage(
    setup, header, expected_usage, child_gaps
):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    root = [json.loads(line) for line in root_events().splitlines()]
    sandbox.events = root_events()
    # The supervisor stopped the run at its deadline, after the command's result was written.
    sandbox.result.update(timed_out=True, return_code=143)
    # The command's result reports the usage of the root session's calls only, cache writes apart from input.
    usage = {"input": 4, "output": 2, "cacheWrite": 6}
    sandbox.stdout = json.dumps({"payloads": [], "meta": {"agentMeta": {"usage": usage}}})
    # A forked sub-agent: its transcript starts with a copy of the root's entries up to its own spawn call.
    copied = [
        {**event, "id": f"entry-{n}", "parentId": f"entry-{n - 1}" if n else None} for n, event in enumerate(root[:2])
    ]
    own = [
        {**json.loads(line), "id": f"entry-{n}", "parentId": f"entry-{n - 1}"}
        for n, line in enumerate(child_events().splitlines(), start=2)
    ]
    header = {"type": "session", "id": CHILD_ID, **header}
    export_session_tree(
        sandbox,
        root_unreadable=True,
        child_transcript="\n".join(json.dumps(event) for event in [header, *copied, *own]),
    )

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    usage = response.json()["usage"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == expected_usage
    gaps = closed.json()["agent_observations"]["gaps"]
    assert ("model_call_usage_unavailable", "Only CLI envelope totals available") in {
        (gap["code"], gap["detail"]) for gap in gaps
    }
    assert {gap["code"] for gap in gaps if gap["invocation_id"] == CHILD_KEY} - {
        "subagent_spawn_tool_unavailable"
    } == (child_gaps)


def test_a_sub_agent_that_openclaw_removed_keeps_its_invocation(setup):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    # `sessions_spawn(cleanup="delete")`: the sub-agent's session left the store when it ended.
    export_session_tree(sandbox, children={})

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    session_id = sandbox.directory.rsplit("/", 1)[-1]
    observations = closed.json()["agent_observations"]
    root, child = [record for record in observations["records"] if record["kind"] == "agent_invocation"]
    assert root["invocation_id"] == session_id
    assert (child["invocation_id"], child["parent_invocation_id"]) == (CHILD_KEY, session_id)
    assert child["spawned_by_tool_call_id"] == "tool-1"
    assert child["conversation"] == [] and child["model_calls"] == []
    gaps = {gap["code"] for gap in observations["gaps"] if gap["invocation_id"] == CHILD_KEY}
    assert gaps == {
        "agent_transcript_unavailable",
        "model_call_usage_unavailable",
        "model_call_ownership_unavailable",
    }
    # The reported usage is the root session's calls alone, as the gap says.
    assert response.json()["usage"]["total_tokens"] == 22


@pytest.mark.parametrize(
    ("export", "invocations", "missing", "total_tokens"),
    [
        # Root calls (10 + 2 cached + 3, 5 + 2) and the sub-agent's call (7 + 1).
        pytest.param({}, ["root", CHILD_KEY], [], 30, id="index_and_transcripts"),
        pytest.param({"root_unreadable": True}, ["root", CHILD_KEY], ["root"], 8, id="root_missing"),
        pytest.param({"tree_fails": True}, ["root"], [], 22, id="index_missing"),
        pytest.param(
            {"tree_fails": True, "root_unreadable": True}, ["root"], ["root"], 0, id="index_and_root_missing"
        ),
        pytest.param(
            {"root_unreadable": True, "unreached": frozenset({CHILD_ID})},
            ["root", CHILD_KEY],
            ["root", CHILD_KEY],
            0,
            id="root_and_sub_agent_missing",
        ),
        pytest.param(
            {"unreached": frozenset({CHILD_ID})}, ["root", CHILD_KEY], [CHILD_KEY], 22, id="sub_agent_missing"
        ),
    ],
)
def test_each_missing_transcript_is_one_gap_that_names_its_invocation(
    setup, export, invocations, missing, total_tokens
):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    # The supervisor stopped the run at its deadline, so a run without its root transcript still has a response.
    sandbox.result.update(timed_out=True, return_code=143)
    export_session_tree(sandbox, **export)

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    assert response.json()["usage"]["total_tokens"] == total_tokens
    session_id = sandbox.directory.rsplit("/", 1)[-1]
    # The root invocation has the session's ID, not its key in OpenClaw's store.
    names = {"root": session_id, CHILD_KEY: CHILD_KEY}
    observations = closed.json()["agent_observations"]
    reported = [record["invocation_id"] for record in observations["records"] if record["kind"] == "agent_invocation"]
    assert reported == [names[name] for name in invocations]
    gaps = [gap["invocation_id"] for gap in observations["gaps"] if gap["code"] == "agent_transcript_unavailable"]
    assert gaps == [names[name] for name in missing]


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
    assert json.loads(body["metadata"]["ng_agent_outcome"]) == {"failure_kind": "agent_timeout"}
    assert [item["type"] for item in body["output"]] == ["function_call", "function_call_output"]
    assert closed.json()["agent_observations"]["records"][0]["status"] == "incomplete"
