# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from pytest import MonkeyPatch
from synclaw.rollout.prompts import PROMPT_FINGERPRINT

from nemo_gym.agents import AgentSeedSessionRequest
from nemo_gym.core import EpisodeId, TaskId
from nemo_gym.server_runtime import AgentContext, DirectHTTPToolAccess
from resources_servers.synclaw.task_data import dataset_row
from responses_api_agents.synclaw_agent.tests.test_app import (
    _MESSAGE_ITEM,
    _make_agent,
    _make_rollout_result,
    _mock_response,
    _prepared_call,
)


_CONTEXT = {
    "task_id": "task-1",
    "target_smiles": "CCO",
    "system_prompt": "You are a chemist.",
    "question": "Synthesize ethanol.",
    "prompt_fingerprint": PROMPT_FINGERPRINT,
    "max_turns": 8,
}
_EPISODE = EpisodeId(rollout_id="0-0")
_GRANT = DirectHTTPToolAccess(
    name="synclaw_resources_server.direct_http",
    required=True,
    base_url="http://resources:9000",
    cookies={"session": "resources-seed"},
)


def _seed(*, context: dict[str, Any] | None = _CONTEXT, tool_accesses=(_GRANT,)) -> dict[str, Any]:
    return AgentSeedSessionRequest(
        agent_session_id="agent-session",
        episode_id=_EPISODE,
        task_id=TaskId(taskset="synclaw:example", task_id="task-1"),
        tool_accesses=list(tool_accesses),
        agent_context=AgentContext(values=context) if context is not None else None,
    ).model_dump(mode="json")


def _close() -> dict[str, Any]:
    return {"agent_session_id": "agent-session", "episode_id": _EPISODE.model_dump(mode="json")}


def test_session_turn_builds_the_prompt_and_reaches_tools_through_the_grant(monkeypatch: MonkeyPatch) -> None:
    agent, server_client = _make_agent()
    server_client.global_config_dict = {"observability_enabled": True}
    agent._fetch_served_max_model_len = AsyncMock(return_value=None)
    tool_reply = _mock_response({"valid": True, "results": []})
    tool_reply.cookies = {"session": "resources-after-tools"}
    tool_request = AsyncMock(return_value=tool_reply)
    monkeypatch.setattr("responses_api_agents.synclaw_agent.app.http_request", tool_request)
    seen = {}

    async def fake_run_rollout(*, transport, tool_executor, task, config, **kwargs):
        seen.update(prompt=list(transport.input_history), task=task, config=config)
        call = _prepared_call("call-1", "search_building_blocks", {"query": "CCO"})
        await tool_executor.execute([call], target_smiles=task.target_smiles, assistant_turn=1)
        transport.input_history.append(_MESSAGE_ITEM)
        return _make_rollout_result(submission={"similarity_to_target": 0.4})

    monkeypatch.setattr("responses_api_agents.synclaw_agent.app.run_rollout", fake_run_rollout)

    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=_seed()).status_code == 200
        turn = client.post("/ng-rollout/0-0/v1/responses", json={"input": [], "reasoning": {"effort": "low"}})
        closed = client.post("/v1/agent_sessions/close", json=_close())

    assert turn.status_code == 200, turn.text
    # The trajectory goes out with the close, not inside the response the Resources Server verifies.
    assert "_ng_trajectory" not in turn.json()
    assert turn.json()["synclaw_submission"] == {"similarity_to_target": 0.4}
    # The agent built the prompt the Resources Server's seed used to build, with the task's own budget.
    assert [item["role"] for item in seen["prompt"]] == ["system", "user"]
    assert seen["prompt"][1]["content"] == "Synthesize ethanol."
    assert "8 assistant turns" in seen["prompt"][0]["content"]
    assert seen["config"].max_turns == 8
    assert (seen["task"].task_id, seen["task"].target_smiles) == ("task-1", "CCO")
    # Tools go to the granted URL with the granted cookies; nothing goes to the configured Resources Server by name.
    tool_call = tool_request.await_args.kwargs
    assert tool_call["url"] == "http://resources:9000/search_building_blocks"
    assert tool_call["cookies"] == {"session": "resources-seed"}
    assert tool_call["json"]["extra_tool_call_arguments"] == {"target_smiles": "CCO"}
    server_client.post.assert_not_called()

    assert closed.status_code == 200, closed.text
    assert closed.json()["resources_cookies"] == {"session": "resources-after-tools"}
    invocation = closed.json()["trajectory"]["invocations"][0]
    assert invocation["in_session"] is True
    assert closed.json()["trajectory"]["tool_calls"][0]["tool_name"] == "search_building_blocks"


@pytest.mark.parametrize(
    "seed,detail",
    [
        (_seed(context=None), "agent_context does not satisfy SynClawAgentContext: task_id: Field required"),
        (_seed(tool_accesses=()), "needs one direct HTTP tool access"),
        (_seed(context=_CONTEXT | {"prompt_fingerprint": "stale"}), "Regenerate the taskset"),
        (_seed(context=_CONTEXT | {"excluded_tools": ["submit_pathway"]}), "Cannot exclude required tool"),
        (_seed(context=_CONTEXT | {"max_turns": 0}), "max_turns"),
        (_seed(context=_CONTEXT | {"verifier_metadata": {}}), "does not accept agent_context keys"),
    ],
)
def test_seed_refuses_a_task_it_cannot_run(seed: dict[str, Any], detail: str) -> None:
    agent, server_client = _make_agent()
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/agent_sessions", json=seed)
    assert response.status_code == 422
    assert detail in response.text
    server_client.post.assert_not_called()


def test_session_turn_with_its_own_input_is_refused(monkeypatch: MonkeyPatch) -> None:
    agent, _ = _make_agent()
    rollout = AsyncMock()
    monkeypatch.setattr("responses_api_agents.synclaw_agent.app.run_rollout", rollout)
    with TestClient(agent.setup_webserver()) as client:
        assert client.post("/v1/agent_sessions", json=_seed()).status_code == 200
        response = client.post("/v1/responses", json={"input": [{"role": "user", "content": "Do something else."}]})
    assert response.status_code == 422
    assert "builds the task's prompt" in response.json()["detail"]
    rollout.assert_not_called()


def test_a_converted_task_seeds_a_session() -> None:
    task = {"dataset": "chembl", "canonical_target_smiles": "CCO", "available_tools": ["submit_pathway"]}
    task |= {name: value for name, value in _CONTEXT.items()}
    row = dataset_row(task, agent_name="synclaw_agent")
    assert row["responses_create_params"] == {"input": []}
    assert row["agent_ref"] == {"type": "responses_api_agents", "name": "synclaw_agent"}
    # The Resources Server's copy keeps every task field; the agent gets only the ones it reads.
    assert row["target_smiles"] == "CCO" and row["dataset"] == "chembl"
    agent, _ = _make_agent()
    with TestClient(agent.setup_webserver()) as client:
        response = client.post("/v1/agent_sessions", json=_seed(context=row["agent_context"]["agent"]["values"]))
    assert response.status_code == 200, response.text
