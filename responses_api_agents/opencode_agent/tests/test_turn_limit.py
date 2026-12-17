# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The policy turn limit of OpenCode 1 sandbox sessions (``max_policy_turns``).

The call after the limit is refused before it reaches the model server, with no note to the model before it, and the
episode is graded as the agent's own limit: the verifier scores what the answered calls did.
"""

import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from pydantic import BaseModel, ValidationError

from environment_servers.harbor.app import HarborEnvironmentServer
from environment_servers.single_agent_turn.app import (
    SingleAgentTurnEnvironmentServer,
    SingleAgentTurnEnvironmentServerConfig,
)
from nemo_gym.agents import (
    AGENT_OUTCOME_METADATA_KEY,
    AgentContinuationRequirements,
    AgentOutcome,
    AgentOutcomePolicyConfig,
    OutcomeAction,
    agent_outcome_policy,
)
from nemo_gym.client import ServerClient
from nemo_gym.config import get_first_server_config_dict
from nemo_gym.core import AGENT_LIMIT, NeMoGymResponse, TaskId
from nemo_gym.rollouts import RolloutCollectionConfig, RolloutCollectionHelper
from responses_api_agents.opencode_agent.app import OpenCodeAgentConfig
from responses_api_agents.opencode_agent.runtime import OPENCODE_V2_VERSION
from responses_api_agents.opencode_agent.tests.test_environment_routing import _resolved_config, _Response
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import (
    capture_observations,
    close_body,
    seed,
    setup,  # noqa: F401
)
from responses_api_agents.opencode_agent.turn_limit import (
    TURN_LIMIT_ERROR,
    TURN_LIMIT_PLUGIN_FILE,
    TURN_LIMIT_PLUGIN_SOURCE,
    TURN_LIMIT_REFUSAL,
    TURN_LIMIT_SETTINGS_FILE,
    answered_policy_calls,
    refused_call_id,
    turn_limit_settings,
)


ROLLOUT = "/ng-rollout/opencode-smoke-a2/v1/responses"
JS_RUNTIME = os.environ.get("NEMO_GYM_TEST_JS_RUNTIME") or shutil.which("node") or shutil.which("bun")


def answered(index: int, *, finish: str = "tool-calls") -> dict:
    """The saved message of answered policy model call ``index``: a bash call that ran, or (``stop``) the answer."""
    if finish == "stop":
        content = {"type": "text", "text": "Fixed"}
    else:
        content = {
            "type": "tool",
            "callID": f"tool-{index}",
            "tool": "bash",
            "state": {"status": "completed", "input": {"command": f"echo {index}"}, "output": f"{index}\n"},
        }
    return {
        "info": {
            "role": "assistant",
            "agent": "build",
            "time": {"created": 10 * index, "completed": 10 * index + 5},
            "finish": finish,
            "tokens": {"input": 10, "output": 2, "reasoning": 1, "cache": {"read": 3}, "total": 12},
        },
        "parts": [
            {"type": "step-start"},
            {"type": "reasoning", "text": f"Step {index}"},
            content,
            {"type": "step-finish", "reason": finish},
        ],
    }


# The call after the limit as OpenCode 1.19 saves it: created for the call, never answered, the refusal its error.
REFUSED = {
    "info": {
        "role": "assistant",
        "agent": "build",
        "time": {"created": 1000, "completed": 1000},
        "tokens": {"input": 0, "output": 0, "reasoning": 0, "cache": {"read": 0, "write": 0}},
        "error": TURN_LIMIT_ERROR,
    },
    "parts": [],
}


def run(calls: int, *, refused: bool, answer: bool = False) -> str:
    """The export of a run that made ``calls`` answered calls, the last one the answer when ``answer``, and then
    the refused call when ``refused``."""
    messages = [{"info": {"role": "user"}, "parts": [{"type": "text", "text": "task"}]}]
    messages += [answered(index) for index in range(1, calls)]
    messages.append(answered(calls, finish="stop" if answer else "tool-calls"))
    if refused:
        messages.append(REFUSED)
    return json.dumps({"messages": messages})


def run_session(agent, sandbox, tmp_path, body=None):
    """Seed, activate and close one session; the reply, the close receipt and the launch's PARAMS."""
    capture_observations(sandbox, tmp_path)
    body = body or seed()
    with TestClient(agent.setup_webserver()) as client:
        created = client.post("/v1/agent_sessions", json=body.model_dump(mode="json"))
        assert created.status_code == 200, created.text
        reply = client.post(ROLLOUT, json={"input": "task"})
        closed = client.post("/v1/agent_sessions/close", json=close_body(body.agent_session_id))
        assert closed.status_code == 200, closed.text
        params = sandbox.params()
    return reply, closed.json(), params


def root_invocation(receipt: dict) -> dict:
    return next(
        record
        for record in receipt["agent_observations"]["records"]
        if record["kind"] == "agent_invocation" and record.get("parent_invocation_id") is None
    )


@pytest.mark.parametrize("limit", [1, 3])
@pytest.mark.parametrize(("return_code", "timed_out"), [(1, False), (None, True)])
def test_call_after_the_limit_is_refused_and_graded_as_the_agents_limit(
    setup, tmp_path, limit, return_code, timed_out
):
    """`opencode run` exits 1 after the refusal; a deadline that passed while OpenCode stopped leaves no exit code."""
    agent, sandbox = setup
    agent.config.max_policy_turns = limit
    sandbox.events = run(limit, refused=True)
    sandbox.result.update(return_code=return_code, timed_out=timed_out)
    reply, receipt, _ = run_session(agent, sandbox, tmp_path)
    assert reply.status_code == 200, reply.text
    body = reply.json()
    # The agent's own limit, reported through ng_agent_outcome on the incomplete response.
    assert body["status"] == "incomplete"
    assert body["error"] is None
    assert body["incomplete_details"] is None
    assert "agent_stop_reason" not in body["metadata"]
    outcome = AgentOutcome.model_validate_json(body["metadata"][AGENT_OUTCOME_METADATA_KEY])
    assert outcome.failure_kind == AGENT_LIMIT
    # The outcome policy, and Harbor, which runs ClawEval, verify it: graded, never retried.
    response = NeMoGymResponse.model_validate(body)
    assert agent_outcome_policy(response) == OutcomeAction.VERIFY
    harbor = SimpleNamespace(config=SimpleNamespace(agent_outcome_policy=AgentOutcomePolicyConfig()))
    assert HarborEnvironmentServer._route_failed_response(harbor, response, handle=None) is None
    # The output ends with the last answered call, whose tools ran; the refused call adds nothing, not even usage.
    results = [item for item in body["output"] if item["type"] == "function_call_output"]
    assert [(item["output"], item["status"]) for item in results] == [
        (f"{index}\n", "completed") for index in range(1, limit + 1)
    ]
    assert body["output"][-1] == results[-1]
    assert body["usage"]["total_tokens"] == 16 * limit
    # The refused call is no turn of the trajectory, and leaves no unreadable message behind.
    trajectory = receipt["trajectory"]
    assert [turn["source_message_id"] for turn in trajectory["turns"]] == [
        f"message-{index}" for index in range(1, limit + 1)
    ]
    assert "turns_unavailable" not in {gap["code"] for gap in trajectory["gaps"]}
    invocation = root_invocation(receipt)
    assert invocation["status"] == "incomplete"
    assert invocation["stop_reason"] == "max_iterations"
    assert invocation.get("error_type") is None


def test_a_final_answer_at_the_limit_completes_the_run(setup, tmp_path):
    agent, sandbox = setup
    agent.config.max_policy_turns = 3
    sandbox.events = run(3, refused=False, answer=True)
    reply, receipt, _ = run_session(agent, sandbox, tmp_path)
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["status"] == "completed"
    assert "agent_stop_reason" not in body["metadata"]
    assert AGENT_OUTCOME_METADATA_KEY not in body["metadata"]
    assert body["output"][-1]["content"][0]["text"] == "Fixed"
    assert len(receipt["trajectory"]["turns"]) == 3
    assert root_invocation(receipt).get("stop_reason") is None


@pytest.mark.parametrize(
    ("calls", "refused", "detail"),
    [
        # The plugin did not keep the limit (it failed to load): the run went past it.
        (4, False, "OpenCode answered 4 policy model calls, more than max_policy_turns allows (3)"),
        # The plugin refused a call at another count than the agent's.
        (2, True, "OpenCode refused a policy model call after 2 answered ones, not after max_policy_turns (3)"),
    ],
)
def test_a_run_that_broke_the_limit_is_not_graded(setup, tmp_path, calls, refused, detail):
    agent, sandbox = setup
    agent.config.max_policy_turns = 3
    sandbox.events = run(calls, refused=refused, answer=not refused)
    sandbox.result["return_code"] = 1 if refused else 0
    reply, _, _ = run_session(agent, sandbox, tmp_path)
    assert reply.status_code == 502
    assert detail in reply.text


@pytest.mark.parametrize(("task_id", "limit"), [("short", 8), ("other", 30)])
def test_the_session_keeps_its_tasks_limit_with_no_step_limit(setup, tmp_path, task_id, limit):
    """A task named in task_max_policy_turns keeps its own limit, and any other task max_policy_turns."""
    agent, sandbox = setup
    agent.config.max_policy_turns = 30
    agent.config.task_max_policy_turns = {"short": 8}
    sandbox.events = run(limit, refused=True)
    sandbox.result["return_code"] = 1
    body = seed().model_copy(update={"task_id": TaskId(taskset="claweval", task_id=task_id)})
    reply, _, params = run_session(agent, sandbox, tmp_path, body)
    assert reply.status_code == 200, reply.text
    outcome = AgentOutcome.model_validate_json(reply.json()["metadata"][AGENT_OUTCOME_METADATA_KEY])
    assert outcome.failure_kind == AGENT_LIMIT
    config = json.loads(params["env"]["OPENCODE_CONFIG_CONTENT"])
    plugin = next(uri for uri in config["plugin"] if uri.endswith(f"/{TURN_LIMIT_PLUGIN_FILE}"))
    path = plugin.removeprefix("file://")
    assert sandbox.files[path] == TURN_LIMIT_PLUGIN_SOURCE.read_text()
    settings = json.loads(sandbox.files[path.replace(TURN_LIMIT_PLUGIN_FILE, TURN_LIMIT_SETTINGS_FILE)])
    assert settings == {"max_policy_turns": limit, "refusal": TURN_LIMIT_REFUSAL}
    # No agent has a step limit, so OpenCode never asks the model for a final answer with its max-steps note.
    assert not any("steps" in agent_config for agent_config in config.get("agent", {}).values())


def test_the_limit_needs_opencode_1_and_no_step_limit(setup):
    agent, _ = setup
    settings = agent.config.model_dump() | {"max_policy_turns": 30}
    with pytest.raises(ValidationError, match="max_policy_turns applies only to OpenCode 1"):
        OpenCodeAgentConfig(**(settings | {"opencode_version": OPENCODE_V2_VERSION}))
    with pytest.raises(ValidationError, match="max_policy_turns replaces agent.build.steps"):
        OpenCodeAgentConfig(**(settings | {"opencode_config": {"agent": {"build": {"steps": 30}}}}))
    for invalid in ({"max_policy_turns": 0}, {"task_max_policy_turns": {"task": 0}}):
        with pytest.raises(ValidationError):
            OpenCodeAgentConfig(**(settings | invalid))
    assert OpenCodeAgentConfig(**settings).max_policy_turns == 30


def test_the_limit_needs_a_sandbox_session_of_one_activation(setup):
    agent, sandbox = setup
    agent.config.max_policy_turns = 30
    with TestClient(agent.setup_webserver()) as client:
        local = client.post("/v1/responses", json={"input": "task"})
        assert local.status_code == 422
        assert "max_policy_turns applies only to sandbox sessions" in local.text
        continued = seed().model_copy(update={"continuation": AgentContinuationRequirements()})
        refused = client.post("/v1/agent_sessions", json=continued.model_dump(mode="json"))
        assert refused.status_code == 422
        assert "max_policy_turns limits a session of one activation" in refused.text
    sandbox.exec.assert_not_awaited()


async def test_the_environment_server_verifies_a_turn_limited_episode_once(setup, monkeypatch, tmp_path):
    """Through rollout collection and an environment server: one activation, one verification, whose reward is the
    episode's, and no mask."""
    agent, sandbox = setup
    sandbox.events = run(2, refused=True)
    sandbox.result["return_code"] = 1
    capture_observations(sandbox, tmp_path)
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    monkeypatch.setenv("NEMO_GYM_ALLOW_UNSUPPORTED_PAIRING", "1")
    config = _resolved_config()
    agent_name = "swebench_pro_opencode_agent"
    resources_name = "swebench_pro_opencode_resources_server"
    environment_name = config.environment_server_routes["swebench_pro:smoke"]
    agent.config = OpenCodeAgentConfig.model_validate(
        OmegaConf.to_container(get_first_server_config_dict(config, agent_name), resolve=True)
        | {"name": agent_name, "max_policy_turns": 2}
    )
    agent.server_client.global_config_dict = config
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = config
    client._resolve_base_url.side_effect = lambda name: f"http://{name}:8000"
    environment = SingleAgentTurnEnvironmentServer(
        config=SingleAgentTurnEnvironmentServerConfig.model_validate(
            OmegaConf.to_container(get_first_server_config_dict(config, environment_name), resolve=True)
            | {"name": environment_name}
        ),
        server_client=client,
    )
    paths, verified = [], []
    with (
        TestClient(agent.setup_webserver()) as agent_http,
        TestClient(environment.setup_webserver()) as environment_http,
    ):

        async def dispatch(*, server_name, url_path, json, cookies=None, headers=None, **_kwargs):
            body = json.model_dump(mode="json") if isinstance(json, BaseModel) else json
            paths.append(url_path)
            if server_name == environment_name:
                response = await asyncio.to_thread(environment_http.post, url_path, json=body)
                assert response.status_code == 200, response.text
                return _Response(response.json())
            if server_name == agent_name:
                agent_http.cookies.clear()
                agent_http.cookies.update(cookies or {})
                response = await asyncio.to_thread(agent_http.post, url_path, json=body, headers=headers)
                assert response.status_code == 200, response.text
                return _Response(response.json(), dict(response.cookies))
            assert server_name == resources_name
            if url_path == "/seed_session":
                return _Response(
                    {
                        "resources_session_id": body["resources_session_id"],
                        "sandbox_access": seed().sandbox_access.model_dump(mode="json"),
                    },
                    {"session": "resources-cookie"},
                )
            if url_path == "/verify":
                verified.append(body["response"])
                return _Response({**body, "reward": 0.5, "evaluation_completed": True, "mask_sample": False})
            assert url_path == "/close_session"
            return _Response({"resources_session_id": body["resources_session_id"]})

        client.post = AsyncMock(side_effect=dispatch)
        monkeypatch.setattr(RolloutCollectionHelper, "setup_server_client", lambda *args, **kwargs: client)
        materialized = {
            "task_id": {"taskset": "swebench_pro:smoke", "task_id": "case-1"},
            "task_input": {
                "responses_create_params": {"input": "Fix the code"},
                "task_data": {"instance_id": "case-1", "patch": "grader-only"},
            },
        }
        collection = RolloutCollectionConfig(
            input_jsonl_fpath="unused.jsonl",
            output_jsonl_fpath="unused-output.jsonl",
            environment_routing_mode=config.environment_routing_mode,
            environment_server_routes=dict(config.environment_server_routes),
            num_repeats=1,
        )
        rows = RolloutCollectionHelper._preprocess_raw_rows([(0, json.dumps(materialized), materialized)], collection)
        _, result = await next(RolloutCollectionHelper().run_examples(rows))
    assert result["failure"] is None, result
    assert result["result"]["reward"] == 0.5
    assert result["result"]["evaluation_completed"] is True
    assert result["result"]["mask_sample"] is False
    assert paths.count("/ng-rollout/0-0/v1/responses") == 1
    assert [
        AgentOutcome.model_validate_json(response["metadata"][AGENT_OUTCOME_METADATA_KEY]).failure_kind
        for response in verified
    ] == [AGENT_LIMIT]


def test_answered_policy_calls_count_as_the_plugin_counts():
    infos = [
        {"role": "user"},
        {"role": "assistant", "agent": "build", "finish": "tool-calls"},
        {"role": "assistant", "agent": "build", "finish": "stop"},
        # Neither an unanswered or failed call, a compaction summary nor OpenCode's title call counts.
        {"role": "assistant", "agent": "build"},
        {"role": "assistant", "agent": "build", "finish": "error"},
        {"role": "assistant", "agent": "build", "finish": "stop", "summary": True},
        {"role": "assistant", "agent": "compaction", "finish": "stop"},
        {"role": "assistant", "agent": "title", "finish": "stop"},
        REFUSED["info"],
    ]
    assert answered_policy_calls(infos) == 2


def test_refused_call_id_names_the_main_sessions_last_message_only_when_refused(tmp_path):
    database = tmp_path / "opencode.db"
    with sqlite3.connect(database) as connection:
        connection.executescript("""
            create table session(id text, parent_id text, time_created integer);
            create table message(id text, session_id text, data text, time_created integer);
            insert into session values ('root', null, 0), ('child', 'root', 1);
        """)
        rows = [("answered", "root", answered(1)["info"], 1), ("refused", "root", REFUSED["info"], 2)]
        connection.executemany(
            "insert into message values (?, ?, ?, ?)", [(*row[:2], json.dumps(row[2]), row[3]) for row in rows]
        )
    assert refused_call_id(database) == "refused"
    with sqlite3.connect(database) as connection:
        # A subagent's later message is not the main session's last.
        connection.execute(
            "insert into message values ('child-call', 'child', ?, 3)", (json.dumps(answered(2)["info"]),)
        )
    assert refused_call_id(database) == "refused"
    with sqlite3.connect(database) as connection:
        connection.execute("insert into message values ('later', 'root', ?, 4)", (json.dumps(answered(3)["info"]),))
    assert refused_call_id(database) is None


# Drives the plugin as OpenCode does: event hooks with saved messages, chat.params before each model call.
PLUGIN_DRIVER = """
import assert from "node:assert/strict";

const [plugin, refusal, freshData] = process.argv.slice(2);
const { TurnLimit } = await import(plugin);

// Whether the model call OpenCode would make with `input` is refused.
async function refused(hooks, input) {
  try {
    await hooks["chat.params"](input, { temperature: 1 });
    return false;
  } catch (error) {
    assert.equal(error.message, refusal);
    return true;
  }
}

const saved = (id, info = {}) => ({
  event: {
    type: "message.updated",
    properties: { info: { id, sessionID: "root", role: "assistant", agent: "build", finish: "tool-calls", ...info } },
  },
});
const build = { sessionID: "root", agent: "build" };
const subagent = { sessionID: "child", agent: "general" };

let hooks = await TurnLimit();
await hooks.event({ event: { type: "session.created", properties: { info: { id: "root" } } } });
await hooks.event({ event: { type: "session.created", properties: { info: { id: "child", parentID: "root" } } } });
for (const id of ["call-1", "call-2"]) {
  assert.equal(await refused(hooks, build), false);
  // Saved when the call starts, then again once it finished; OpenCode publishes a message each time it changes.
  await hooks.event(saved(id, { finish: undefined }));
  await hooks.event(saved(id));
  await hooks.event(saved(id));
}
// Neither a failed call, a compaction summary, OpenCode's title call, a subagent's call nor a user message counts.
await hooks.event(saved("failed", { finish: "error" }));
await hooks.event(saved("summary", { summary: true }));
await hooks.event(saved("compaction", { agent: "compaction" }));
await hooks.event(saved("title", { agent: "title" }));
await hooks.event(saved("subagent-call", { sessionID: "child" }));
await hooks.event({ event: { type: "message.updated", properties: { info: { id: "u", role: "user" } } } });
assert.equal(await refused(hooks, build), false);
await hooks.event(saved("call-3"));
// The call after the third answered one is refused; compaction, the title and subagents still run.
assert.equal(await refused(hooks, build), true);
for (const input of [{ sessionID: "root", agent: "compaction" }, { sessionID: "root", agent: "title" }, subagent]) {
  assert.equal(await refused(hooks, input), false);
}
// A relaunch of the session loads the plugin again and keeps the counts.
hooks = await TurnLimit();
assert.equal(await refused(hooks, build), true);
assert.equal(await refused(hooks, subagent), false);
// A relaunch that set the conversation aside starts from a new data directory, and so from no calls.
process.env.XDG_DATA_HOME = freshData;
hooks = await TurnLimit();
assert.equal(await refused(hooks, build), false);
"""


@pytest.mark.skipif(JS_RUNTIME is None, reason="no JavaScript runtime (node or bun) for the OpenCode plugin")
def test_plugin_refuses_the_main_sessions_call_after_the_limit(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    plugin = session / TURN_LIMIT_PLUGIN_FILE
    shutil.copyfile(TURN_LIMIT_PLUGIN_SOURCE, plugin)
    (session / TURN_LIMIT_SETTINGS_FILE).write_text(turn_limit_settings(3))
    data, fresh = tmp_path / "data", tmp_path / "data-fresh"
    data.mkdir()
    fresh.mkdir()
    driver = tmp_path / "driver.mjs"
    driver.write_text(PLUGIN_DRIVER)
    completed = subprocess.run(
        [JS_RUNTIME, str(driver), plugin.as_uri(), TURN_LIMIT_REFUSAL, str(fresh)],
        env={**os.environ, "XDG_DATA_HOME": str(data)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    # The counts live in OpenCode's data directory, which a relaunch keeps and a set-aside conversation takes along.
    assert (data / "turn_limit_answered.txt").read_text().split() == ["call-1", "call-2", "call-3"]
    assert (data / "turn_limit_subagent_sessions.txt").read_text().split() == ["child"]
    assert not any(fresh.iterdir())
