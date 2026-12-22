# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The reference agent's turn rule (futuresearch_btf.agent.run_question), checked against scripted agent replies."""

import json
from typing import Any

import orjson
import pytest
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, ValidationError

from environment_servers.btf_forecast.app import (
    INJECTED_MESSAGES_METADATA_KEY,
    TURNS_METADATA_KEY,
    BtfForecastEnvironmentServer,
    BtfForecastEnvironmentServerConfig,
)
from nemo_gym.client import ServerClient
from nemo_gym.config import BaseServerConfig
from tests.helpers.single_agent_turn import _request


NUDGE = "Use one of the tools: search, read_page, or submit_forecast."
LAST_TURN = "This is your last turn. Call submit_forecast now."
USAGE = {
    "input_tokens": 10,
    "output_tokens": 4,
    "total_tokens": 14,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens_details": {"reasoning_tokens": 1},
}


class _Cookie:
    def __init__(self, value: str) -> None:
        self.value = value


class _Response:
    ok = True
    status = 200

    def __init__(self, body: dict, cookies: dict[str, str] | None = None) -> None:
        self.body = orjson.dumps(body)
        self.headers: dict[str, str] = {}
        self.cookies = {name: _Cookie(value) for name, value in (cookies or {}).items()}

    async def read(self) -> bytes:
        return self.body


def _reply(output: list[dict[str, Any]]) -> dict[str, Any]:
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
    }


def _search(step: int) -> dict[str, Any]:
    return _reply(
        [
            {
                "type": "function_call",
                "id": f"fc{step}",
                "call_id": f"call{step}",
                "name": "search",
                "arguments": '{"query": "q"}',
                "status": "completed",
            },
            {"type": "function_call_output", "call_id": f"call{step}", "output": "[]"},
        ]
    )


def _submit(step: int) -> dict[str, Any]:
    return _reply(
        [
            {
                "type": "function_call",
                "id": f"fc{step}",
                "call_id": f"call{step}",
                "name": "submit_forecast",
                "arguments": '{"probability": 0.4, "rationale": "r"}',
                "status": "completed",
            },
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


class _Client(ServerClient):
    """The agent replies with ``steps`` in order; the task has ended once a reply holds an accepted forecast."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    calls: list[tuple[str, str, dict]]
    steps: list[dict]
    activations: int = 0
    ended: bool = False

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
        if url_path == "/end_research":
            return _Response({"research_ended": True})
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
        return _Response({"task_ended": self.ended})

    def _resolve_base_url(self, server_name: str) -> str:
        return f"http://{server_name}:8000"

    def inputs(self) -> list[list[dict]]:
        return [kwargs["json"]["input"] for _, path, kwargs in self.calls if path.endswith("/v1/responses")]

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
    steps: list[dict], *, token_capture: dict | None = None, **config: Any
) -> tuple[BtfForecastEnvironmentServer, _Client]:
    global_config = {
        "resources": {"resources_servers": {"btf3_open": {"host": "resources", "port": 8000}}},
        "agent": {"responses_api_agents": {"simple_agent": {"host": "agent", "port": 8001, "entrypoint": "app.py"}}},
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
    assert json.loads(response["metadata"][INJECTED_MESSAGES_METADATA_KEY]) == [
        {"after_output_items": 3, "content": NUDGE}
    ]
    # The nudge is not one of the agent's outputs.
    assert [item["type"] for item in response["output"]] == [
        "function_call",
        "function_call_output",
        "message",
        "function_call",
        "function_call_output",
    ]


async def test_the_episode_ends_at_the_first_accepted_forecast() -> None:
    server, client = _server([_search(1), _submit(2), _search(3)])

    await server.run_request(_request())

    assert client.activations == 2
    assert "POST /end_research" not in client.paths()
    assert "ng_termination_reason" not in client.verified_response()["metadata"]


async def test_the_last_turn_ends_research_and_leaves_final_attempts() -> None:
    server, client = _server([_search(1), _search(2), _search(3), _search(4), _submit(5)])

    await server.run_request(_request())

    assert client.activations == 5
    paths = client.paths()
    # Research ends, and the model is told to submit, before the third (last) turn, not before.
    third = [i for i, path in enumerate(paths) if path == "POST responses"][2]
    assert paths[third - 1] == "POST /end_research"
    assert paths.count("POST /end_research") == 1
    assert _user_messages(client.inputs()[1]) == ["task"]
    assert _user_messages(client.inputs()[2]) == ["task", LAST_TURN]
    assert "ng_termination_reason" not in client.verified_response()["metadata"]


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


def test_the_step_limit_must_be_the_turns_plus_the_final_attempts() -> None:
    with pytest.raises(ValidationError, match="max_turns \\+ final_attempts"):
        _config(max_episode_steps=30)
    with pytest.raises(ValidationError, match="end_on_task_state"):
        _config(end_on_task_state=False)


def test_the_server_refuses_to_start_under_token_capture() -> None:
    with pytest.raises(ValueError, match="evaluation-only"):
        _server([], token_capture={"enabled": True, "all_agents": True})
