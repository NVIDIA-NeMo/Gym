# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import orjson
import pytest
from pydantic import BaseModel, Field, ValidationError

from environment_servers.single_agent_turn.app import (
    SingleAgentTurnEnvironmentServer,
    SingleAgentTurnEnvironmentServerConfig,
)
from environment_servers.single_agent_turn_legacy.app import SingleAgentTurnLegacyEnvironmentServer
from nemo_gym.core import EpisodeId
from tests.helpers.single_agent_turn import _Client, _environment_server, _request, _Response


RESOURCES_SEED = "/seed_session"
AGENT_SEED = "/v1/agent_sessions"
ACTIVATE = "/v1/responses"
PATHS = [RESOURCES_SEED, AGENT_SEED, ACTIVATE, "/v1/agent_sessions/close", "/verify", "/close_session"]


class _BlockingClient(_Client):
    """Hold downstream calls while exercising the real episode, seed and cleanup paths."""

    gates: dict[str, asyncio.Event] = Field(default_factory=dict)
    entered: dict[str, int] = Field(default_factory=dict)
    changed: asyncio.Event = Field(default_factory=asyncio.Event)
    replies: dict[str, dict] = Field(default_factory=dict)
    fail_once: str | None = None

    async def post(self, server_name: str, url_path: str, **kwargs) -> _Response:
        body = kwargs["json"]
        if isinstance(body, BaseModel):
            body = body.model_dump(mode="json")
        self.calls.append((server_name, url_path, {**kwargs, "json": body}))
        path = ACTIVATE if url_path.endswith(ACTIVATE) else url_path
        self.entered[path] = self.entered.get(path, 0) + 1
        self.changed.set()
        if path in self.gates:
            await self.gates[path].wait()
        if path == self.fail_once:
            self.fail_once = None
            raise RuntimeError("seed failed after creating a session")
        reply = self.replies[path].copy()
        for key in ("resources_session_id", "agent_session_id"):
            if key in reply:
                reply[key] = body[key]
        return _Response(reply)

    async def wait_for_calls(self, path: str, count: int) -> None:
        async with asyncio.timeout(5):
            while self.entered.get(path, 0) < count:
                self.changed.clear()
                await self.changed.wait()


def _setup(
    *,
    resources_limit: int | None = None,
    agent_limit: int | None = None,
    server_type: type[SingleAgentTurnEnvironmentServer] = SingleAgentTurnEnvironmentServer,
) -> tuple[SingleAgentTurnEnvironmentServer, _BlockingClient]:
    configured, client = _environment_server(client_type=_BlockingClient)
    client.replies = {path: orjson.loads(reply.body) for path, reply in zip(PATHS, client.responses, strict=True)}
    client.gates = {path: asyncio.Event() for path in (RESOURCES_SEED, AGENT_SEED, ACTIVATE)}
    config = SingleAgentTurnEnvironmentServerConfig.model_validate(
        configured.config.model_dump()
        | {"max_concurrent_resources_seeds": resources_limit, "max_concurrent_agent_seeds": agent_limit}
    )
    return server_type(config=config, server_client=client), client


def _start(environment: SingleAgentTurnEnvironmentServer, name: str) -> asyncio.Task:
    request = _request().model_copy(update={"episode_id": EpisodeId(rollout_id=name, attempt=0)})
    return asyncio.create_task(environment.run_request(request))


@pytest.mark.parametrize("server_type", [SingleAgentTurnEnvironmentServer, SingleAgentTurnLegacyEnvironmentServer])
@pytest.mark.parametrize("resources_limit,agent_limit", [(2, 1), (None, None), (None, 1), (1, None)])
async def test_seed_limits_are_independent_and_do_not_limit_agent_turns(
    server_type: type[SingleAgentTurnEnvironmentServer], resources_limit: int | None, agent_limit: int | None
) -> None:
    environment, client = _setup(server_type=server_type, resources_limit=resources_limit, agent_limit=agent_limit)
    count = 5
    tasks = [_start(environment, f"rollout-{i}") for i in range(count)]
    try:
        await client.wait_for_calls(RESOURCES_SEED, resources_limit or count)
        await asyncio.sleep(0)  # Give every runnable episode a chance to enter the blocked seed.
        assert client.entered == {RESOURCES_SEED: resources_limit or count}

        client.gates[RESOURCES_SEED].set()
        await client.wait_for_calls(RESOURCES_SEED, count)
        await client.wait_for_calls(AGENT_SEED, agent_limit or count)
        await asyncio.sleep(0)
        assert client.entered == {RESOURCES_SEED: count, AGENT_SEED: agent_limit or count}

        client.gates[AGENT_SEED].set()
        await client.wait_for_calls(ACTIVATE, count)
        assert client.entered == {RESOURCES_SEED: count, AGENT_SEED: count, ACTIVATE: count}
        assert all(not task.done() for task in tasks)

        client.gates[ACTIVATE].set()
        async with asyncio.timeout(5):
            results = await asyncio.gather(*tasks)
        assert all(result.failure is None and result.result.reward == 1.0 for result in results)
        assert client.entered["/v1/agent_sessions/close"] == count
        assert client.entered["/close_session"] == count
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize("path", [RESOURCES_SEED, AGENT_SEED])
@pytest.mark.parametrize("failure", ["exception", "cancel_active", "cancel_waiting"])
async def test_seed_failure_or_cancellation_releases_slots_and_cleans_up(path: str, failure: str) -> None:
    environment, client = _setup(resources_limit=1, agent_limit=1)
    for key, gate in client.gates.items():
        if key != path:
            gate.set()
    first = _start(environment, "first")
    tasks = [first]
    try:
        await client.wait_for_calls(path, 1)
        if failure == "exception":
            client.fail_once = path
            client.gates[path].set()
            async with asyncio.timeout(5):
                result = await first
            assert result.failure is not None
            assert "seed failed" in result.failure.failure_reason
        elif failure == "cancel_active":
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        else:
            waiting = _start(environment, "waiting")
            tasks.append(waiting)
            # Both episodes have had a chance to reach the occupied seed slot.
            await asyncio.sleep(0)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            assert client.entered[path] == 1

        next_episode = _start(environment, "next")
        tasks.append(next_episode)
        await asyncio.sleep(0)
        if failure == "cancel_waiting":
            assert client.entered[path] == 1  # Cancelling a waiter must not release the holder's slot.
        else:
            await client.wait_for_calls(path, 2)
        client.gates[path].set()
        async with asyncio.timeout(5):
            result = await next_episode
            if failure == "cancel_waiting":
                await first
        assert result.failure is None
        assert result.result.reward == 1.0
        assert client.entered[path] == 2
        assert client.entered["/close_session"] == len(tasks)
        expected_agent_closes = 2 if path == AGENT_SEED or failure == "cancel_waiting" else 1
        assert client.entered["/v1/agent_sessions/close"] == expected_agent_closes
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize("key", ["max_concurrent_resources_seeds", "max_concurrent_agent_seeds"])
@pytest.mark.parametrize("value", [0, -1])
def test_seed_limits_must_be_positive(key: str, value: int) -> None:
    configured, _ = _environment_server()
    with pytest.raises(ValidationError, match=key):
        SingleAgentTurnEnvironmentServerConfig.model_validate(configured.config.model_dump() | {key: value})
