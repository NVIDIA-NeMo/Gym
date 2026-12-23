# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The reference agent's turn rule (futuresearch_btf.agent.run_question), checked against scripted agent replies."""

import json
from typing import Any

import orjson
import pytest
from aiohttp import ClientConnectionError
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, ValidationError

from environment_servers.btf_forecast.app import (
    SESSION_LOST_METADATA_KEY,
    TURNS_METADATA_KEY,
    BtfForecastEnvironmentServer,
    BtfForecastEnvironmentServerConfig,
)
from nemo_gym.agents import AGENT_ACTIVATION_HEADER, AGENT_EPISODE_STEP_LIMIT_HEADER
from nemo_gym.client import ServerClient
from nemo_gym.config import BaseServerConfig
from nemo_gym.server_runtime import TOOL_CALL_ID_HEADER
from tests.helpers.single_agent_turn import _request


NUDGE = "Use one of the tools: search, read_page, or submit_forecast."
LAST_TURN = "This is your last turn. Call submit_forecast now."
END_RESEARCH = "/episode/end_research"
USAGE = {
    "input_tokens": 10,
    "output_tokens": 4,
    "total_tokens": 14,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens_details": {"reasoning_tokens": 1},
}
SESSION_LOST_BODY = {"detail": {"failure_kind": "session_lost", "message": "btf3_open has no session"}}


class _Cookie:
    def __init__(self, value: str) -> None:
        self.value = value


class _Response:
    ok = True

    def __init__(self, body: dict, cookies: dict[str, str] | None = None, status: int = 200) -> None:
        self.body = orjson.dumps(body)
        self.status = status
        self.ok = status < 400
        self.headers: dict[str, str] = {}
        self.cookies = {name: _Cookie(value) for name, value in (cookies or {}).items()}

    async def read(self) -> bytes:
        return self.body


class _ToolReply(_Response):
    """A tool route's reply: its body is the tool output text."""

    def __init__(self, text: str) -> None:
        super().__init__({})
        self.body = text.encode()


TOOL_REPLIES = {"search": "[]", "read_page": '{"text": "page"}', "submit_forecast": "forecast recorded"}


def _reply(output: list[dict[str, Any]], **fields: Any) -> dict[str, Any]:
    return {
        "id": "response",
        "created_at": 0,
        "model": "model",
        "object": "response",
        "tool_choice": "auto",
        "parallel_tool_calls": True,
        "tools": [],
        "usage": USAGE,
        "status": "completed",
        "output": output,
        **fields,
    }


def _call(step: int, name: str, arguments: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": f"fc{step}",
        "call_id": f"call{step}",
        "name": name,
        "arguments": arguments,
        "status": "completed",
    }


def _search(step: int) -> dict[str, Any]:
    return _reply(
        [
            _call(step, "search", '{"query": "q"}'),
            {"type": "function_call_output", "call_id": f"call{step}", "output": "[]"},
        ]
    )


def _submit(step: int) -> dict[str, Any]:
    return _reply(
        [
            _call(step, "submit_forecast", '{"probability": 0.4, "rationale": "r"}'),
            {"type": "function_call_output", "call_id": f"call{step}", "output": "forecast recorded"},
        ]
    )


def _prose(step: int) -> dict[str, Any]:
    return _reply(
        [
            {
                "type": "message",
                "id": f"msg{step}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "I think 40%.", "annotations": []}],
            }
        ]
    )


def _cut_off(step: int, arguments: str) -> dict[str, Any]:
    """A reply the model server cut off: its tool call was never run, so it has no output."""
    return _reply(
        [_call(step, "search", arguments)], status="incomplete", incomplete_details={"reason": "max_output_tokens"}
    )


class _Client(ServerClient):
    """The agent replies with ``steps`` in order; the task has ended once a reply holds an accepted forecast. The task
    state read after activation ``task_state_fails_at`` loses its connection, and ``/episode/end_research`` answers
    ``end_research_reply``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    calls: list[tuple[str, str, dict]]
    steps: list[dict]
    activations: int = 0
    ended: bool = False
    task_state_fails_at: int | None = None
    task_state_lost_at: int | None = None
    end_research_reply: Any = None

    async def post(self, server_name: str, url_path: str, **kwargs) -> _Response:
        body = kwargs.get("json")
        if isinstance(body, BaseModel):
            body = body.model_dump(mode="json")
        self.calls.append(("POST", url_path, {**kwargs, "json": body}))
        if url_path == "/seed_session":
            return _Response({"resources_session_id": body["resources_session_id"]}, {"resources": "seeded"})
        if url_path == "/v1/agent_sessions":
            return _Response({"agent_session_id": body["agent_session_id"]}, {"agent": "seeded"})
        if url_path.endswith("/v1/responses"):
            reply = self.steps[self.activations]
            self.activations += 1
            self.ended |= any(item.get("output") == "forecast recorded" for item in reply["output"])
            return _Response(reply)
        if url_path == END_RESEARCH:
            return self.end_research_reply or _Response({"research_ended": True})
        if url_path.lstrip("/") in TOOL_REPLIES:
            # A tool call this server makes itself, for a cut-off reply.
            name = url_path.lstrip("/")
            self.ended |= name == "submit_forecast"
            return _ToolReply(TOOL_REPLIES[name])
        if url_path == "/v1/agent_sessions/close":
            return _Response({"agent_session_id": body["agent_session_id"]})
        if url_path == "/verify":
            return _Response({**body, "reward": 1.0})
        if url_path == "/close_session":
            return _Response({"resources_session_id": body["resources_session_id"]})
        raise AssertionError(f"unexpected POST {server_name}{url_path}")

    async def get(self, server_name: str, url_path: str, **kwargs) -> _Response:
        self.calls.append(("GET", url_path, kwargs))
        assert url_path == "/task_state"
        if self.task_state_fails_at is not None and self.activations >= self.task_state_fails_at:
            raise ClientConnectionError("resources connection dropped")
        if self.task_state_lost_at is not None and self.activations >= self.task_state_lost_at:
            return _Response(SESSION_LOST_BODY, status=404)
        return _Response({"task_ended": self.ended})

    def _resolve_base_url(self, server_name: str) -> str:
        return f"http://{server_name}:8000"

    def activation_calls(self) -> list[dict]:
        return [kwargs for _, path, kwargs in self.calls if path.endswith("/v1/responses")]

    def inputs(self) -> list[list[dict]]:
        return [call["json"]["input"] for call in self.activation_calls()]

    def paths(self) -> list[str]:
        return [f"{method} {path.rsplit('/v1/', 1)[-1] if '/v1/' in path else path}" for method, path, _ in self.calls]

    def verified_response(self) -> dict:
        return next(kwargs["json"]["response"] for _, path, kwargs in self.calls if path == "/verify")


def _config(**overrides: Any) -> BtfForecastEnvironmentServerConfig:
    settings = {
        "name": "environment",
        "host": "environment",
        "port": 8002,
        "entrypoint": "app.py",
        "resources_server": {"type": "resources_servers", "name": "resources"},
        "agent_server": {"type": "responses_api_agents", "name": "agent"},
        "cleanup_timeout_seconds": 10,
        "resources_tool_transports": ["direct_http"],
        "max_turns": 3,
        "final_attempts": 2,
        "max_episode_steps": 5,
        "end_on_task_state": True,
        "nudge": NUDGE,
        "last_turn_message": LAST_TURN,
    }
    return BtfForecastEnvironmentServerConfig(**(settings | overrides))


def _server(
    steps: list[dict],
    *,
    token_capture: dict | None = None,
    agent: dict | None = None,
    policy: dict | None = None,
    **config: Any,
) -> tuple[BtfForecastEnvironmentServer, _Client]:
    agent_config = {
        "host": "agent",
        "port": 8001,
        "entrypoint": "app.py",
        "model_server": {"type": "responses_api_models", "name": "policy"},
        **(agent or {}),
    }
    global_config = {
        "resources": {"resources_servers": {"btf3_open": {"host": "resources", "port": 8000}}},
        "agent": {"responses_api_agents": {"simple_agent": agent_config}},
        "policy": {"responses_api_models": {"vllm_model": {"host": "policy", "port": 8003, **(policy or {})}}},
    }
    if token_capture is not None:
        global_config["token_id_capture"] = token_capture
    client = _Client(
        head_server_config=BaseServerConfig(host="head", port=1),
        global_config_dict=OmegaConf.create(global_config),
        calls=[],
        steps=steps,
    )
    return BtfForecastEnvironmentServer(config=_config(**config), server_client=client), client


def _user_messages(items: list[dict]) -> list[str]:
    return [item["content"] for item in items if item.get("role") == "user"]


async def test_a_turn_without_a_tool_call_is_nudged_and_the_episode_goes_on() -> None:
    server, client = _server([_search(1), _prose(2), _submit(3)], max_turns=5, max_episode_steps=7)

    await server.run_request(_request())

    assert client.activations == 3
    # The row's input, then the nudge after the prose turn, in order.
    assert _user_messages(client.inputs()[2]) == ["task", NUDGE]
    assert client.inputs()[2][-1]["content"] == NUDGE
    response = client.verified_response()
    assert response["metadata"][TURNS_METADATA_KEY] == "3"
    # The output is the conversation after the row's input, the nudge included where the model saw it.
    assert [(item["type"], item.get("role")) for item in response["output"]] == [
        ("function_call", None),
        ("function_call_output", None),
        ("message", "assistant"),
        ("message", "user"),
        ("function_call", None),
        ("function_call_output", None),
    ]
    assert response["output"][3]["content"] == NUDGE
    # Summed over the turns, as the agent's own loop sums its model calls.
    assert (response["usage"]["input_tokens"], response["usage"]["output_tokens"]) == (30, 12)


async def test_each_turn_is_one_activation_whose_step_limit_the_agent_never_reaches() -> None:
    server, client = _server([_search(1), _submit(2)])

    await server.run_request(_request())

    # One past the 5 turns allowed, so the agent records no turn limit of its own: this server records it.
    assert [call["headers"] for call in client.activation_calls()] == [
        {AGENT_ACTIVATION_HEADER: str(turn), AGENT_EPISODE_STEP_LIMIT_HEADER: "6"} for turn in (1, 2)
    ]


async def test_the_episode_ends_at_the_first_accepted_forecast() -> None:
    server, client = _server([_search(1), _submit(2), _search(3)])

    await server.run_request(_request())

    assert client.activations == 2
    assert f"POST {END_RESEARCH}" not in client.paths()
    assert "ng_termination_reason" not in client.verified_response()["metadata"]


async def test_the_last_turn_ends_research_and_leaves_final_attempts() -> None:
    server, client = _server([_search(1), _search(2), _search(3), _search(4), _submit(5)])

    await server.run_request(_request())

    assert client.activations == 5
    paths = client.paths()
    # Research ends, and the model is told to submit, before the third (last) turn, not before.
    third = [i for i, path in enumerate(paths) if path == "POST responses"][2]
    assert paths[third - 1] == f"POST {END_RESEARCH}"
    assert paths.count(f"POST {END_RESEARCH}") == 1
    assert _user_messages(client.inputs()[1]) == ["task"]
    assert _user_messages(client.inputs()[2]) == ["task", LAST_TURN]
    assert "ng_termination_reason" not in client.verified_response()["metadata"]


async def test_a_prose_turn_just_before_the_last_is_nudged_then_told_it_is_the_last() -> None:
    server, client = _server([_search(1), _prose(2), _submit(3)])

    await server.run_request(_request())

    assert _user_messages(client.inputs()[2]) == ["task", NUDGE, LAST_TURN]


async def test_a_turn_without_a_tool_call_on_the_final_turns_is_told_again_to_submit() -> None:
    server, client = _server([_search(1), _search(2), _prose(3), _submit(4)])

    await server.run_request(_request())

    assert _user_messages(client.inputs()[3]) == ["task", LAST_TURN, LAST_TURN]


async def test_no_forecast_within_the_turns_is_recorded_as_the_limit() -> None:
    server, client = _server([_search(n) for n in range(1, 6)])

    await server.run_request(_request())

    assert client.activations == 5
    response = client.verified_response()
    assert response["metadata"]["ng_termination_reason"] == "max_episode_steps"
    assert response["metadata"][TURNS_METADATA_KEY] == "5"


async def test_a_cut_off_reply_s_tool_calls_run_as_the_reference_agent_would() -> None:
    server, client = _server(
        [_cut_off(1, '{"query": "wid'), _cut_off(2, '{"query": "widget"}'), _submit(3)],
        max_turns=5,
        max_episode_steps=7,
    )

    await server.run_request(_request())

    assert client.activations == 3
    answers = [item for item in client.inputs()[2] if item.get("type") == "function_call_output"]
    assert [item["call_id"] for item in answers] == ["call1", "call2"]
    # Cut-off arguments get upstream's message for arguments that are not JSON, without a tool call.
    assert json.loads(answers[0]["output"])["error"].startswith("arguments are not valid JSON:")
    # Whole arguments run through the Resources Server, with the model's call id, as the agent would run them.
    assert answers[1]["output"] == TOOL_REPLIES["search"]
    tool_calls = [(path, kwargs) for _, path, kwargs in client.calls if path == "/search"]
    assert len(tool_calls) == 1
    assert tool_calls[0][1]["json"] == {"query": "widget"}
    assert tool_calls[0][1]["headers"] == {TOOL_CALL_ID_HEADER: "call2"}


async def test_a_forecast_in_a_cut_off_reply_is_submitted_and_ends_the_episode() -> None:
    cut_off_submit = _reply(
        [_call(1, "submit_forecast", '{"probability": 0.4, "rationale": "r"}')],
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
    )
    server, client = _server([cut_off_submit, _search(2)], max_turns=5, max_episode_steps=7)

    await server.run_request(_request())

    assert client.activations == 1
    output = client.verified_response()["output"]
    assert (output[-1]["type"], output[-1]["call_id"], output[-1]["output"]) == (
        "function_call_output",
        "call1",
        "forecast recorded",
    )


async def test_a_failed_task_state_read_after_the_last_turn_does_not_fail_the_episode() -> None:
    server, client = _server([_search(n) for n in range(1, 6)])
    client.task_state_fails_at = 5

    await server.run_request(_request())

    assert client.activations == 5
    assert client.verified_response()["metadata"]["ng_termination_reason"] == "max_episode_steps"


async def test_a_session_lost_at_end_research_ends_the_episode_and_says_so() -> None:
    server, client = _server([_search(n) for n in range(1, 6)])
    client.end_research_reply = _Response(SESSION_LOST_BODY, status=404)

    await server.run_request(_request())

    # No turn after the loss: the Resources Server could not serve it. Its /verify masks the episode on the record.
    assert client.activations == 2
    response = client.verified_response()
    assert response["metadata"][SESSION_LOST_METADATA_KEY] == "true"
    assert response["metadata"][TURNS_METADATA_KEY] == "2"
    assert "ng_termination_reason" not in response["metadata"]


async def test_a_session_lost_at_the_task_state_read_is_not_taken_for_a_finished_task() -> None:
    # A search ran, then the Resources Server restarted before the task state was read.
    server, client = _server([_search(1), _submit(2)], max_turns=5, max_episode_steps=7)
    client.task_state_lost_at = 1

    await server.run_request(_request())

    assert client.activations == 1
    response = client.verified_response()
    assert response["metadata"][SESSION_LOST_METADATA_KEY] == "true"
    # The turn's transcript and usage are kept.
    assert [item["type"] for item in response["output"]] == ["function_call", "function_call_output"]
    assert response["usage"]["input_tokens"] == 10


async def test_a_session_found_lost_before_the_first_turn_fails_the_episode_for_a_retry() -> None:
    server, client = _server([_submit(1)], max_turns=1, final_attempts=0, max_episode_steps=1)
    client.end_research_reply = _Response(SESSION_LOST_BODY, status=404)

    result = await server.run_request(_request())

    assert client.activations == 0
    assert "POST /verify" not in client.paths()
    assert result.failure is not None and result.failure.failure_kind == "session_lost"
    assert result.failure.terminal is False


async def test_an_episode_without_a_lost_session_says_nothing_about_one() -> None:
    server, client = _server([_search(1), _submit(2)])

    await server.run_request(_request())

    assert SESSION_LOST_METADATA_KEY not in client.verified_response()["metadata"]


def test_an_interrupted_episode_starts_over() -> None:
    server, _ = _server([])
    assert server.checkpoint_mode_in_effect() == "restart_only"


def test_the_step_limit_must_be_the_turns_plus_the_final_attempts() -> None:
    with pytest.raises(ValidationError, match="max_turns \\+ final_attempts"):
        _config(max_episode_steps=30)
    with pytest.raises(ValidationError, match="end_on_task_state"):
        _config(end_on_task_state=False)


@pytest.mark.parametrize(
    "setting",
    [
        {"token_capture": {"enabled": True, "all_agents": True, "dir": "/tmp/btf-capture"}},
        {"token_capture": {"enabled": True, "dir": "/tmp/btf-capture"}, "agent": {"token_id_capture": True}},
        {"policy": {"return_token_id_information": True}},
    ],
)
def test_the_server_refuses_to_start_when_the_run_would_record_tokens_for_training(setting: dict) -> None:
    with pytest.raises(ValueError, match="evaluation-only"):
        _server([], **setting)


def test_the_server_starts_when_nothing_records_tokens() -> None:
    _server([], token_capture={"enabled": False, "all_agents": True}, policy={"return_token_id_information": False})
