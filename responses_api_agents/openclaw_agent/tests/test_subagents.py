# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sandbox sessions that offer OpenClaw sub-agents: the staged run, the collected session tree and its reporting."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from nemo_gym.core import FailureHeader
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
    fails: bool = False,
    calls: list | None = None,
    children: dict[str, str] | None = None,
    unexported: frozenset[str] = frozenset(),
    child_transcript: str | None = None,
    parents: dict[str, str] | None = None,
):
    """Answer the exporter as OpenClaw 2026.11.5's SQLite store would.

    For ``<root session ID> --tree`` it writes the index of the root session and ``children`` (session key to
    session ID) and their transcripts; the index lists an ``unexported`` session without a transcript, as it lists
    the sessions past the exporter's limit. For a session ID alone it writes that session's transcript. With
    ``fails`` it writes nothing and exits 1. ``child_transcript`` replaces the transcript of every sub-agent;
    without it, the model call of a sub-agent other than ``CHILD_ID`` has the response ID ``<session ID>-call-1``.
    ``parents`` names the session key that spawned a sub-agent, when that is not the root.
    """
    children = {CHILD_KEY: CHILD_ID} if children is None else children

    async def export(argv, **kwargs):
        if calls is not None:
            calls.append(argv[5:])
        if fails:
            return SimpleNamespace(error_type=None, return_code=1, stdout="", stderr="sdk import failed")
        sessions = f"{argv[4]}/main/sessions"
        root_id = sandbox.directory.rsplit("/", 1)[-1]
        root_key = f"agent:main:explicit:{root_id}"
        sandbox.files[f"{sessions}/{root_id}.jsonl"] = sandbox.events
        index = {root_key: {"sessionId": root_id, "sessionFile": f"{root_id}.jsonl"}}
        for key, session_id in children.items() if argv[5:] == [root_id, "--tree"] else ():
            parent = (parents or {}).get(key, root_key)
            index[key] = {"sessionId": session_id, "spawnedBy": parent, "parentSessionKey": parent}
            if session_id not in unexported:
                index[key]["sessionFile"] = f"{session_id}.jsonl"
                response_id = "child-call-1" if session_id == CHILD_ID else f"{session_id}-call-1"
                sandbox.files[f"{sessions}/{session_id}.jsonl"] = child_transcript or child_events(response_id)
        sandbox.files[f"{sessions}/sessions.json"] = json.dumps(index)
        return SimpleNamespace(error_type=None, return_code=0, stdout="", stderr="")

    keep_history_in_sqlite(sandbox, export)


def run_session(agent, *, prompt: str = "task"):
    """Seed a session, run one activation and close it; return the response and the close response."""
    webserver = agent.setup_webserver()
    # The server's failure middleware, so a reply carries its failure report.
    agent.setup_exception_middleware(webserver)
    with TestClient(webserver) as client:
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
    exports = []
    export_session_tree(sandbox, calls=exports)

    response, _ = run_session(agent)

    assert response.status_code == 200, response.text
    assert FailureHeader.decode(response.headers) is None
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
    # Only the session's own transcript is exported.
    assert exports == [[directory.rsplit("/", 1)[-1]]]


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
    assert config["agents"]["defaults"]["modelPolicy"] == {"allow": ["nemo/test-model", "nemo-subagents/test-model"]}
    assert config["agents"]["defaults"]["subagents"] == {"model": "nemo-subagents/test-model"}
    assert config["agents"]["defaults"]["model"] == {"primary": "nemo/test-model"}
    assert config["gateway"] == {"mode": "local", "bind": "loopback", "auth": {"mode": "token"}}
    # Sub-agents call the same model through a provider entry of their own, whose calls carry their session ID.
    providers = config["models"]["providers"]
    assert providers["nemo"]["headers"] == {"x-session-id": session_id}
    assert providers["nemo-subagents"] == {**providers["nemo"], "headers": {"x-session-id": f"{session_id}-subagents"}}
    # The provider plugin that states the replay policy is loaded with sub-agents as without them.
    assert config["plugins"]["allow"] == ["nemo-gym"]
    assert config["plugins"]["entries"] == {
        "nemo-gym": {"enabled": True},
        "memory-core": {"config": {"dreaming": {"enabled": False}}},
    }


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
    # One export of the session tree: the index, the root's transcript and the sub-agent's.
    session_id = sandbox.directory.rsplit("/", 1)[-1]
    assert exports == [[session_id, "--tree"]]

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


def test_the_result_is_read_from_the_envelope_the_gateway_prints(setup):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    # The transcript's last call holds no text, so the answer is the one in the command's output.
    final = message("assistant", responseId="call-1", content=[], usage={"input": 1, "output": 1}, stopReason="stop")
    sandbox.events = "\n".join(json.dumps(event) for event in [message("user", content="task"), final])
    result = {"payloads": [{"text": "PONG"}], "meta": {}}
    sandbox.stdout = json.dumps({"runId": "run-1", "status": "ok", "summary": "completed", "result": result})
    export_session_tree(sandbox, children={})

    response, _ = run_session(agent)

    assert response.json()["output"][-1]["content"][0]["text"] == "PONG"


def test_two_sub_agents_one_nested_under_the_other_are_reported_with_their_parents_and_usage(setup):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    nested = "agent:main:subagent:nested"
    export_session_tree(sandbox, children={CHILD_KEY: CHILD_ID, nested: "nested-session"}, parents={nested: CHILD_KEY})

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "completed"
    # Root calls (10 + 2 cached + 3, 5 + 2) and one call (7 + 1) of each sub-agent.
    assert response.json()["usage"]["total_tokens"] == 38
    session_id = sandbox.directory.rsplit("/", 1)[-1]
    invocations = [
        record for record in closed.json()["agent_observations"]["records"] if record["kind"] == "agent_invocation"
    ]
    assert [(record["invocation_id"], record["parent_invocation_id"]) for record in invocations] == [
        (session_id, None),
        (CHILD_KEY, session_id),
        (nested, CHILD_KEY),
    ]
    assert [[call["response_id"] for call in record["model_calls"]] for record in invocations] == [
        ["call-1", "call-2"],
        ["child-call-1"],
        ["nested-session-call-1"],
    ]
    assert [record["status"] for record in invocations] == ["completed"] * 3


def test_a_forked_sub_agent_reports_and_counts_only_its_own_calls(setup):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    root = [
        {**json.loads(line), "id": f"entry-{n}", "parentId": f"entry-{n - 1}" if n else None}
        for n, line in enumerate(root_events().splitlines())
    ]
    sandbox.events = "\n".join(json.dumps(event) for event in root)
    # `context="fork"`: the sub-agent's transcript starts with a copy of the root's entries up to its spawn call.
    own = [
        {**json.loads(line), "id": f"own-{n}", "parentId": f"own-{n - 1}" if n else "entry-1"}
        for n, line in enumerate(child_events().splitlines())
    ]
    header = {"type": "session", "id": CHILD_ID, "inheritedThrough": ["entry-1"]}
    export_session_tree(sandbox, child_transcript="\n".join(json.dumps(event) for event in [header, *root[:2], *own]))

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    # The root's first call (10 + 2 cached + 3) is counted once, though the sub-agent's transcript repeats it.
    assert response.json()["usage"]["total_tokens"] == 30
    root_invocation, child = [
        record for record in closed.json()["agent_observations"]["records"] if record["kind"] == "agent_invocation"
    ]
    assert [call["response_id"] for call in root_invocation["model_calls"]] == ["call-1", "call-2"]
    assert [call["response_id"] for call in child["model_calls"]] == ["child-call-1"]
    assert child["spawned_by_tool_call_id"] == "tool-1"
    # The copied entries stay in what the sub-agent saw.
    assert child["conversation"][0]["content"] == "task"


@pytest.mark.parametrize("subagents", [False, True])
def test_a_failed_export_fails_the_run_the_same_with_and_without_subagents(setup, subagents):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = subagents
    sandbox.events = root_events()
    # The command printed a result; without a transcript it is not a terminal assistant result.
    sandbox.stdout = json.dumps({"payloads": [{"text": "The sub-agent said PONG", "mediaUrl": None}], "meta": {}})
    exports = []
    export_session_tree(sandbox, fails=True, calls=exports)

    response, closed = run_session(agent)

    assert len(exports) == 1
    assert response.status_code == 502, response.text
    assert "OpenClaw produced no terminal assistant result" in response.text
    observations = closed.json()["agent_observations"]
    assert [record["invocation_id"] for record in observations["records"]] == [sandbox.directory.rsplit("/", 1)[-1]]
    assert observations["records"][0]["status"] == "failed"
    gaps = [(gap["code"], gap["invocation_id"]) for gap in observations["gaps"]]
    assert gaps.count(("agent_transcript_unavailable", None)) == 2
    assert (("subagent_hierarchy_unavailable", None) in gaps) == subagents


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
        export_session_tree(sandbox, unexported=frozenset({CHILD_ID}))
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
    # A failed sub-agent is one observed failure of the activation, which names it and fails nothing.
    report = FailureHeader.decode(response.headers)
    assert (report is not None) == (status == "failed")
    if report is not None:
        assert report.failure_id is None
        assert [(event.failure_kind, event.operation, event.operation_id) for event in report.events.values()] == [
            ("agent_run_error", "openclaw.subagent", CHILD_KEY)
        ]
    # A gap names a sub-agent whose transcript was not exported.
    gaps = [(gap["code"], gap["invocation_id"]) for gap in closed.json()["agent_observations"]["gaps"]]
    assert (("agent_transcript_unavailable", CHILD_KEY) in gaps) == (child is None)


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


def test_capture_reports_the_usage_of_the_root_and_its_sub_agent_and_gives_each_its_calls(setup, tmp_path):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    sandbox.events = root_events()
    export_session_tree(sandbox)
    # Every call the transcripts name, and an auxiliary one they do not.
    capture_calls(agent, sandbox, tmp_path, [ROOT_1, ROOT_2, CHILD_1, ("auxiliary", 3, 1)])

    response, closed = run_session(agent)

    assert response.status_code == 200, response.text
    assert response.json()["usage"]["total_tokens"] == 34
    root, child = [
        record for record in closed.json()["agent_observations"]["records"] if record["kind"] == "agent_invocation"
    ]
    # The sub-agent's call carries the root session's ID; its transcript names it, so it is the sub-agent's.
    assert [call["model_call_id"] for call in child["model_calls"]] == ["captured-2"]
    assert sorted(call["model_call_id"] for call in root["model_calls"]) == ["captured-0", "captured-1", "captured-3"]


def test_a_turn_the_wrapper_ended_on_a_gateway_error_fails_and_is_not_an_agent_timeout(setup):
    agent, sandbox = setup
    agent.config.openclaw_version = "2026.11.5"
    agent.config.subagents = True
    # The root session was waiting for its sub-agent when the wrapper gave up on the Gateway and exited 1.
    sandbox.events = "\n".join(root_events().splitlines()[:3])
    sandbox.stdout = json.dumps({"payloads": [{"text": "I'll wait for its completion event."}], "meta": {}})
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
