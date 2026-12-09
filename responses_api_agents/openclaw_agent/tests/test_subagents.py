# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sandbox sessions that offer OpenClaw sub-agents: the staged run, the collected session tree and its reporting."""

import asyncio
import json
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from nemo_gym.models import CaptureStore
from responses_api_agents.openclaw_agent import app as openclaw_app
from responses_api_agents.openclaw_agent import observability as openclaw_observability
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


def child_events(response_id: str = "child-call-1", *, stop_reason: str = "stop") -> str:
    return "\n".join(
        json.dumps(event)
        for event in [
            message("user", content="[Subagent Task] Reply with exactly the word PONG."),
            message(
                "assistant",
                responseId=response_id,
                content=[{"type": "text", "text": "PONG"}],
                usage={"input": 7, "output": 1},
                stopReason=stop_reason,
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
    ``child_transcript`` replaces the transcript of every sub-agent; without it, the model call of a sub-agent
    other than ``CHILD_ID`` has the response ID ``<session ID>-call-1``.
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
                response_id = "child-call-1" if session_id == CHILD_ID else f"{session_id}-call-1"
                sandbox.files[f"{sessions}/{session_id}.jsonl"] = child_transcript or child_events(response_id)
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
    # The root's transcript first, then the index of every session, then the sub-agent's transcript.
    session_id = sandbox.directory.rsplit("/", 1)[-1]
    assert [argv[5:] for argv in exports] == [[session_id], ["--index"], [CHILD_ID]]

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


def test_without_a_session_index_the_root_transcript_reports_the_sub_agent_it_spawned(setup):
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
    assert [argv[5:] for argv in exports] == [[session_id], ["--index"]]
    observations = closed.json()["agent_observations"]
    # The root's transcript records the accepted spawn: the sub-agent keeps an invocation without a transcript.
    root, child = [record for record in observations["records"] if record["kind"] == "agent_invocation"]
    assert (root["invocation_id"], root["parent_invocation_id"]) == (session_id, None)
    assert [call["response_id"] for call in root["model_calls"]] == ["call-1", "call-2"]
    assert (child["invocation_id"], child["parent_invocation_id"]) == (CHILD_KEY, session_id)
    assert child["spawned_by_tool_call_id"] == "tool-1"
    assert child["conversation"] == [] and child["model_calls"] == []
    gaps = [(gap["code"], gap["invocation_id"]) for gap in observations["gaps"]]
    # The missing index is still reported, once.
    assert gaps.count(("subagent_hierarchy_unavailable", None)) == 1
    assert {code for code, invocation_id in gaps if invocation_id == CHILD_KEY} == {
        "agent_transcript_unavailable",
        "model_call_usage_unavailable",
        "model_call_ownership_unavailable",
    }


@pytest.mark.parametrize(
    ("root", "children"),
    [
        # A root that spawned nothing, and one whose spawn was refused: the root is the only invocation.
        pytest.param("plain", [], id="no_spawn"),
        pytest.param("refused", [], id="refused_spawn"),
        pytest.param("accepted", [CHILD_KEY], id="accepted_spawn"),
    ],
)
def test_without_a_session_index_only_an_accepted_spawn_reports_a_sub_agent(setup, root, children):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    if root == "accepted":
        sandbox.events = root_events()
    elif root == "refused":
        refused = json.dumps({"status": "forbidden", "childSessionKey": CHILD_KEY})
        lines = [json.loads(line) for line in root_events().splitlines()]
        lines[2]["message"]["content"] = [{"type": "text", "text": refused}]
        sandbox.events = "\n".join(json.dumps(line) for line in lines)
    export_session_tree(sandbox, tree_fails=True)

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    session_id = sandbox.directory.rsplit("/", 1)[-1]
    observations = closed.json()["agent_observations"]
    records = [record for record in observations["records"] if record["kind"] == "agent_invocation"]
    assert [record["invocation_id"] for record in records] == [session_id, *children]
    codes = [gap["code"] for gap in observations["gaps"]]
    assert codes.count("subagent_hierarchy_unavailable") == 1
    assert ("agent_transcript_unavailable" in codes) == bool(children)


def test_transcripts_are_selected_before_they_are_exported_and_completed_ones_survive_a_deadline(setup):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    limit = openclaw_sandbox._MAX_SUBAGENT_TRANSCRIPTS
    children = {CHILD_KEY: CHILD_ID, **{f"agent:main:subagent:{n}": f"child-{n}" for n in range(limit + 5)}}
    exports = []
    # The exporter reaches its deadline at the second sub-agent's transcript: the first one's is written.
    export_session_tree(sandbox, calls=exports, children=children, unreached=frozenset({"child-0"}))

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    session_id = sandbox.directory.rsplit("/", 1)[-1]
    # Only the bounded number of sub-agents is named to the exporter that reads their transcripts.
    assert [argv[5:] for argv in exports] == [[session_id], ["--index"], list(children.values())[:limit]]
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
    # The root transcript is asked for once, first; the index and the sub-agent's transcript are still read.
    assert [argv[5:] for argv in exports] == [[session_id], ["--index"], [CHILD_ID]]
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
        # Without the index, the root's transcript still names the sub-agent it spawned.
        pytest.param({"tree_fails": True}, ["root", CHILD_KEY], [CHILD_KEY], 22, id="index_missing"),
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


def slow_transcript_downloads(sandbox, session_ids) -> None:
    """Make the download of these sessions' exported transcripts outlast every deadline."""
    download = sandbox.download

    async def delayed(source, destination):
        if "/transcripts-" in source and PurePosixPath(source).stem in session_ids:
            await asyncio.sleep(60)
        await download(source, destination)

    sandbox.download = delayed


@pytest.mark.parametrize(
    ("slow", "read", "total_tokens"),
    [
        # Root calls (22) and one call (7 + 1) for each sub-agent whose transcript was read.
        pytest.param([], ["child-a", "child-b", "child-c"], 46, id="none_slow"),
        # Downloads run in the index's order: the ones after a slow download are not reached.
        pytest.param(["child-b"], ["child-a"], 30, id="second_slow"),
        pytest.param(["child-c"], ["child-a", "child-b"], 38, id="last_slow"),
        pytest.param(["child-a", "child-b", "child-c"], [], 22, id="all_slow"),
    ],
)
def test_a_slow_sub_agent_download_keeps_the_root_and_the_transcripts_already_read(setup, slow, read, total_tokens):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    children = {CHILD_KEY: "child-a", "agent:main:subagent:b": "child-b", "agent:main:subagent:c": "child-c"}
    export_session_tree(sandbox, children=children)
    slow_transcript_downloads(sandbox, slow)

    response, closed = run_session(agent)

    # The collection's one-second deadline is not reached: the root's answer and usage are kept.
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "completed"
    assert body["output"][-1]["content"][0]["text"] == "The sub-agent said PONG"
    assert body["usage"]["total_tokens"] == total_tokens
    session_id = sandbox.directory.rsplit("/", 1)[-1]
    observations = closed.json()["agent_observations"]
    invocations = {
        record["invocation_id"]: record for record in observations["records"] if record["kind"] == "agent_invocation"
    }
    # The index names every sub-agent, so each keeps its invocation; the ones not read have a gap instead of calls.
    assert set(invocations) == {session_id, *children}
    assert [call["response_id"] for call in invocations[session_id]["model_calls"]] == ["call-1", "call-2"]
    keys = {session: key for key, session in children.items()}
    assert {key for key in children if invocations[key]["model_calls"]} == {keys[session] for session in read}
    missing = [gap["invocation_id"] for gap in observations["gaps"] if gap["code"] == "agent_transcript_unavailable"]
    assert sorted(missing) == sorted(key for key, session in children.items() if session not in read)


def slow_read(sandbox, name: str) -> None:
    """Make one read outlast every deadline: the exporter run whose last argument is ``name``, or that file's download."""
    run, download = sandbox.exec.side_effect, sandbox.download

    async def slow_exec(command, **kwargs):
        if "export_sessions.mjs" in command and command.endswith(name):
            await asyncio.sleep(60)
        return await run(command, **kwargs)

    async def slow_download(source, destination):
        if source.endswith(f"/{name}"):
            await asyncio.sleep(60)
        await download(source, destination)

    sandbox.exec.side_effect, sandbox.download = slow_exec, slow_download


@pytest.mark.parametrize(
    ("subagents", "slow", "total_tokens", "gaps", "child_read"),
    [
        # Root calls (22) and the sub-agent's call (7 + 1).
        pytest.param(True, None, 30, set(), True, id="nothing_slow"),
        pytest.param(True, "--index", 22, {"subagent_hierarchy_unavailable"}, False, id="index_export_slow"),
        pytest.param(True, CHILD_ID, 22, set(), False, id="sub_agent_export_slow"),
        # The runtime's identity is read before the session index: the index is not read either.
        pytest.param(
            True,
            "runtime.json",
            22,
            {"runtime_info_unavailable", "subagent_hierarchy_unavailable"},
            False,
            id="runtime_info_slow",
        ),
        pytest.param(False, "runtime.json", 22, {"runtime_info_unavailable"}, False, id="runtime_info_slow_alone"),
    ],
)
def test_a_slow_read_after_the_root_result_keeps_the_answer_and_reports_what_was_not_read(
    setup, subagents, slow, total_tokens, gaps, child_read
):
    agent, sandbox = setup
    agent.config.subagents = subagents
    sandbox.events = root_events()
    if subagents:
        agent.config.openclaw_version = "2026.11.5"
        export_session_tree(sandbox)
    if slow:
        slow_read(sandbox, slow)

    response, closed = run_session(agent)

    # The collection's one-second deadline is not reached: the root's answer, status and usage are kept.
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "completed"
    assert body["output"][-1]["content"][0]["text"] == "The sub-agent said PONG"
    assert body["usage"]["total_tokens"] == total_tokens
    assert ("harness_hostname" in body["metadata"]) == (slow != "runtime.json")
    observations = closed.json()["agent_observations"]
    codes = {gap["code"] for gap in observations["gaps"]}
    assert codes & {"subagent_hierarchy_unavailable", "runtime_info_unavailable"} == gaps
    if subagents:
        # The root's transcript names the sub-agent it spawned, so the sub-agent keeps its invocation either way.
        child = next(record for record in observations["records"] if record.get("invocation_id") == CHILD_KEY)
        assert bool(child["model_calls"]) == child_read
        missing = [g["invocation_id"] for g in observations["gaps"] if g["code"] == "agent_transcript_unavailable"]
        assert missing == ([] if child_read else [CHILD_KEY])


@pytest.mark.parametrize(
    ("child", "status"),
    [
        pytest.param({"stop_reason": "stop"}, "completed", id="final_answer"),
        pytest.param({"stop_reason": "length"}, "incomplete", id="output_limit"),
        pytest.param({"stop_reason": "error"}, "failed", id="model_error"),
        # Its last model call started a tool: the transcript does not say how the sub-agent ended.
        pytest.param({"stop_reason": "toolUse"}, "unknown", id="not_terminal"),
        pytest.param(None, "unknown", id="transcript_missing"),
    ],
)
def test_a_sub_agents_status_is_what_its_last_own_model_call_establishes(setup, child, status):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    if child is None:
        export_session_tree(sandbox, unreached=frozenset({CHILD_ID}))
    else:
        export_session_tree(sandbox, child_transcript=child_events(**child))

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    # The root recovered from whatever its sub-agent did: the response and the root invocation are its own.
    assert response.json()["status"] == "completed"
    root, sub_agent = [
        record for record in closed.json()["agent_observations"]["records"] if record["kind"] == "agent_invocation"
    ]
    assert (root["status"], sub_agent["invocation_id"], sub_agent["status"]) == ("completed", CHILD_KEY, status)


POLICY = {"type": "responses_api_models", "name": "policy"}


def capture_calls(agent, sandbox, tmp_path, records: list) -> None:
    """Turn on model call capture and write ``records`` as the run's capture once the session's ID is known.

    A record is ``(response ID, input tokens, output tokens)``, with ``None`` for a count that capture lacks;
    ``None`` is a damaged record. Every call carries the root session's ID, as the calls of a session tree do.
    """
    capture_dir = tmp_path / "capture"
    agent.server_client.global_config_dict = OmegaConf.merge(
        agent.server_client.global_config_dict,
        {"observability_enabled": True, "model_call_capture_dir": str(capture_dir)},
    )
    wait_exit = sandbox.wait_exit

    async def with_capture():
        code = await wait_exit()
        store = CaptureStore(capture_dir)
        for index, record in enumerate(records):
            if record is None:
                with store.path_for("openclaw-smoke-a2").open("a") as file:
                    file.write("{damaged\n")
                continue
            response_id, tokens_in, tokens_out = record
            store.record(
                "openclaw-smoke-a2",
                {
                    "model_call_id": f"captured-{index}",
                    "client_session_id": sandbox.directory.rsplit("/", 1)[-1],
                    "model_ref": POLICY,
                    "dialect": "chat_completions",
                    "status_code": 200,
                    "request": {"messages": []},
                    "response": {
                        "id": response_id,
                        "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                        "usage": {
                            **({} if tokens_in is None else {"prompt_tokens": tokens_in}),
                            **({} if tokens_out is None else {"completion_tokens": tokens_out}),
                        },
                    },
                },
            )
        return code

    sandbox.wait_exit = with_capture


# The transcripts measure 30 tokens: root calls (10 + 2 cached + 3, 5 + 2) and the sub-agent's call (7 + 1).
ROOT_1, ROOT_2, CHILD_1 = ("call-1", 12, 3), ("call-2", 5, 2), ("child-call-1", 7, 1)


@pytest.mark.parametrize(
    ("records", "total_tokens", "capture_gap"),
    [
        # Capture holds every measured call, and one the transcripts do not name: its total (30 + 4) is reported.
        pytest.param([ROOT_1, ROOT_2, CHILD_1, ("auxiliary", 3, 1)], 34, None, id="complete"),
        pytest.param([ROOT_1], 30, "lacks 2 of the 3", id="partial"),
        pytest.param([ROOT_1, None, None], 30, "2 unreadable", id="partial_and_damaged"),
        pytest.param([ROOT_1, ROOT_2, CHILD_1, None], 30, "1 unreadable", id="damaged"),
        # Another call's record does not stand in for a measured call that capture lacks.
        pytest.param([ROOT_1, ROOT_2, ("auxiliary", 40, 1)], 30, "lacks 1 of the 3", id="other_call_instead"),
        # A captured call covers a measured call only with both of the counts it would replace.
        pytest.param([ROOT_1, ROOT_2, ("child-call-1", None, 1)], 30, "lacks 1 of the 3", id="input_count_missing"),
        pytest.param([None], 30, "1 unreadable", id="only_damaged"),
        pytest.param([], 30, None, id="absent"),
    ],
)
def test_capture_replaces_the_transcripts_usage_only_when_it_covers_every_measured_call(
    setup, tmp_path, records, total_tokens, capture_gap
):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    export_session_tree(sandbox)
    capture_calls(agent, sandbox, tmp_path, records)

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    assert response.json()["usage"]["total_tokens"] == total_tokens
    gaps = closed.json()["agent_observations"]["gaps"]
    details = [gap["detail"] for gap in gaps if gap["code"] == "model_call_capture_usage_unavailable"]
    if capture_gap is None:
        assert details == []
    else:
        assert len(details) == 1 and capture_gap in details[0]
    # The gap that says the transcripts' total leaves auxiliary calls out stays unless capture's total is used.
    assert ("auxiliary_model_usage_unavailable" in {gap["code"] for gap in gaps}) == (total_tokens == 30)


@pytest.mark.parametrize(
    ("records", "total_tokens", "capture_gap"),
    [
        pytest.param([("call-1", 12, 3), ("call-2", 5, 2)], 22, False, id="complete"),
        pytest.param([("call-1", 12, 3), None], 22, True, id="partial_and_damaged"),
        pytest.param([("call-2", 5, 2)], 22, True, id="partial"),
        pytest.param([("call-1", 12, 3), ("call-2", 5, None)], 22, True, id="output_count_missing"),
        pytest.param([None], 22, True, id="only_damaged"),
    ],
)
def test_partial_capture_keeps_the_transcript_usage_without_sub_agents(
    setup, tmp_path, records, total_tokens, capture_gap
):
    agent, sandbox = setup
    capture_calls(agent, sandbox, tmp_path, records)

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    # The transcript measures 22 tokens (10 + 2 cached + 3, 5 + 2).
    assert response.json()["usage"]["total_tokens"] == total_tokens
    codes = [gap["code"] for gap in closed.json()["agent_observations"]["gaps"]]
    assert ("model_call_capture_usage_unavailable" in codes) == capture_gap


def wrapper_result(stop_reason: str | None, *, text: str = "The sub-agent said PONG") -> str:
    """What run_gateway_turn.mjs prints: the final root message's text, and its stop reason when it read one."""
    meta = {"finalAssistantVisibleText": text, "agentMeta": {"usage": {"input": 4, "output": 2}}}
    if stop_reason is not None:
        meta["rootSessionStopReason"] = stop_reason
    return json.dumps({"payloads": [{"text": text, "mediaUrl": None}], "meta": meta})


@pytest.mark.parametrize(
    ("stop_reason", "status_code", "status"),
    [
        pytest.param("stop", 200, "completed", id="final_answer"),
        pytest.param("length", 200, "incomplete", id="output_limit"),
        # The root's last message only started a sub-agent or a tool: a later terminal result is still required.
        pytest.param("toolUse", 502, None, id="waiting"),
        # The wrapper could not read the final message: its text is the first reply's.
        pytest.param(None, 502, None, id="not_read"),
        pytest.param("error", 502, None, id="model_error"),
    ],
)
def test_an_unreadable_root_export_ends_the_run_as_the_final_root_message_the_wrapper_read(
    setup, stop_reason, status_code, status
):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    sandbox.stdout = wrapper_result(stop_reason)
    export_session_tree(sandbox, root_unreadable=True)

    response, closed = run_session(agent)

    assert response.status_code == status_code, response.text
    observations = closed.json()["agent_observations"]
    session_id = sandbox.directory.rsplit("/", 1)[-1]
    # The root's transcript stays reported as missing, whatever the wrapper read.
    missing = [gap["invocation_id"] for gap in observations["gaps"] if gap["code"] == "agent_transcript_unavailable"]
    assert missing == [session_id]
    if status is None:
        assert "OpenClaw produced no terminal assistant result" in response.text
        return
    body = response.json()
    assert body["status"] == status
    assert body["output"][-1]["content"][0]["text"] == "The sub-agent said PONG"
    assert observations["records"][0]["status"] == status
    # The sub-agent's call (7 + 1) and the root command's usage summary (4 + 2).
    assert body["usage"]["total_tokens"] == 14


@pytest.mark.parametrize(
    ("subagents", "return_code", "timed_out", "status_code"),
    [
        # Only the wrapper writes the stop reason: a run without sub-agents does not read it.
        pytest.param(False, 0, False, 502, id="without_sub_agents"),
        # A failed command stays failed, and a run stopped at its deadline stays incomplete.
        pytest.param(True, 1, False, 502, id="failed_exit"),
        pytest.param(True, 143, True, 200, id="deadline"),
    ],
)
def test_the_wrappers_stop_reason_does_not_change_a_run_that_did_not_exit_successfully_with_sub_agents(
    setup, subagents, return_code, timed_out, status_code
):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = subagents
    sandbox.events = root_events()
    sandbox.stdout = wrapper_result("stop")
    sandbox.stderr = "the command failed"
    sandbox.result.update(return_code=return_code, timed_out=timed_out)
    export_session_tree(sandbox, root_unreadable=True)

    response, _ = run_session(agent)

    assert response.status_code == status_code, response.text
    if timed_out:
        assert response.json()["status"] == "incomplete"
        assert json.loads(response.json()["metadata"]["ng_agent_outcome"]) == {"failure_kind": "agent_timeout"}


def test_a_turn_the_wrapper_ended_on_a_gateway_error_fails_and_is_not_an_agent_timeout(setup):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    # The root session was waiting for its sub-agent when the wrapper gave up on the Gateway and exited 1.
    sandbox.events = "\n".join(root_events().splitlines()[:3])
    sandbox.stdout = wrapper_result(None, text="I'll wait for its completion event.")
    sandbox.stderr = (
        "[run_gateway_turn] gateway.suspend.prepare failed: unknown method: gateway.suspend.prepare (INVALID_REQUEST)"
    )
    sandbox.result.update(return_code=1)
    export_session_tree(sandbox)

    response, closed = run_session(agent)

    assert response.status_code == 502, response.text
    assert "OpenClaw exited 1" in response.text and "gateway.suspend.prepare failed" in response.text
    assert "agent_timeout" not in response.text
    assert closed.json()["agent_observations"]["records"][0]["status"] == "failed"


def test_each_transcript_of_the_session_tree_is_parsed_once_off_the_event_loop(setup, monkeypatch):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    export_session_tree(sandbox)
    parse = openclaw_observability.parse_openclaw_session_events
    parsed = []

    def recording(text):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            parsed.append((text, "worker"))
        else:
            parsed.append((text, "event loop"))
        return parse(text)

    # The tree's resolver and the response each look the parser up in their own module.
    monkeypatch.setattr(openclaw_observability, "parse_openclaw_session_events", recording)
    monkeypatch.setattr(openclaw_app, "parse_openclaw_session_events", recording)

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    assert response.json()["output"][-1]["content"][0]["text"] == "The sub-agent said PONG"
    assert sorted(parsed) == sorted([(root_events(), "worker"), (child_events(), "worker")])
    records = closed.json()["agent_observations"]["records"]
    assert [record["invocation_id"] for record in records if record["kind"] == "agent_invocation"][1:] == [CHILD_KEY]
