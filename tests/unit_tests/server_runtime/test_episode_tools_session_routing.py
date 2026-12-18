# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tool calls to a ``BaseEnvironmentServerWithTools`` reach the worker that runs the episode.

In-process workers share a real socket directory, as the workers of one server do.
"""

import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterator
from typing import Any, Optional
from unittest.mock import MagicMock

import pytest
from fastapi import Body
from fastapi.testclient import TestClient
from httpx import Response
from pydantic import BaseModel

from nemo_gym.client.server_client import ServerClient
from nemo_gym.config.config_types import AggregateMetrics, AggregateMetricsRequest
from nemo_gym.core.episode_types import BaseEpisodeRequest, BaseEpisodeResponse, EpisodeId, MaterializedTask, TaskId
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.server_runtime.base_environment_server import (
    BaseEnvironmentServerWithTools,
    BaseEnvironmentServerWithToolsConfig,
    CleanupContext,
    ServedTools,
    is_handled_episode_failure,
)
from nemo_gym.server_runtime.episode_tokens import EPISODE_TOKEN_HEADER, EpisodeTokens, episode_token_secret
from nemo_gym.server_runtime.episode_tools import TypedToolset, episode_tool
from nemo_gym.server_runtime.request_handling.session_routing import SESSION_OWNERS_DIR, install_session_routing


class _TaskInput(BaseModel):
    pass


class _Request(BaseEpisodeRequest[_TaskInput]):
    pass


class _Response(BaseEpisodeResponse[str]):
    pass


class _Amount(BaseModel):
    amount: int


class _Counter:
    def __init__(self) -> None:
        self.total = 0

    @episode_tool
    async def add(self, arguments: _Amount) -> dict[str, int]:
        """Add an amount to the episode's total."""
        self.total += arguments.amount
        return {"total": self.total}


class _Server(BaseEnvironmentServerWithTools[_Request, _Response]):
    request_model = _Request
    response_model = _Response

    async def run(self, request: _Request, cleanup: CleanupContext) -> _Response:
        raise NotImplementedError("the tests serve episodes directly")

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        return AggregateMetrics()


def _request(rollout_id: str, attempt: int = 0) -> _Request:
    return _Request(
        episode_id=EpisodeId(rollout_id=rollout_id, attempt=attempt),
        task=MaterializedTask(task_id=TaskId(taskset="t", task_id="0"), task_input=_TaskInput()),
    )


class _Worker:
    """One worker of a ``BaseEnvironmentServerWithTools``, wired as run_webserver wires it."""

    def __init__(self, socket_dir: Optional[str]) -> None:
        config = BaseEnvironmentServerWithToolsConfig(
            name="counter_environment",
            host="127.0.0.1",
            port=1234,
            entrypoint="app.py",
            cleanup_timeout_seconds=1,
            num_workers=2 if socket_dir is not None else 1,
            sandbox_provider={"local": {}},
        )
        server_client = MagicMock(spec=ServerClient)
        server_client._resolve_base_url.return_value = "http://127.0.0.1:1234"
        self.server = _Server(config=config, server_client=server_client)
        self.app = self.server.setup_webserver()
        key = self.server.get_session_middleware_key()
        self.routing_id = install_session_routing(
            self.app,
            socket_dir=socket_dir,
            session_cookie=key,
            secret_key=key,
            **self.server.owned_session_routing(),
        )
        self.client = TestClient(self.app, raise_server_exceptions=False)

    def serve(self, rollout_id: str, attempt: int = 0) -> tuple[ServedTools, CleanupContext, _Counter]:
        """Serve one episode's tools on this worker, in its event loop, as its run() would."""
        request = _request(rollout_id, attempt)
        cleanup = CleanupContext(episode_id=request.episode_id, cleanup_timeout_seconds=1)
        counter = _Counter()
        served = self.client.portal.call(self.server.serve_tools, request, TypedToolset(counter), cleanup)
        return served, cleanup, counter

    def end(self, cleanup: CleanupContext) -> None:
        self.client.portal.call(cleanup.aclose)

    def add(self, token: str, amount: int = 1) -> Response:
        return self.client.post("/add", json={"amount": amount}, headers={EPISODE_TOKEN_HEADER: token})


def _token(served: ServedTools) -> str:
    (grant,) = served.tool_accesses
    return grant.headers[EPISODE_TOKEN_HEADER]


def _owner(socket_dir: str, session_id: str) -> Optional[str]:
    path = os.path.join(socket_dir, SESSION_OWNERS_DIR, hashlib.sha256(session_id.encode("utf-8")).hexdigest())
    try:
        with open(path) as owner:
            return owner.read()
    except FileNotFoundError:
        return None


@pytest.fixture
def socket_dir() -> Iterator[str]:
    # Under /tmp, as in production: AF_UNIX paths are limited to about 100 bytes.
    path = tempfile.mkdtemp(prefix="ng-test-", dir="/tmp")
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def workers(socket_dir: str) -> Iterator[tuple[_Worker, _Worker]]:
    a, b = _Worker(socket_dir), _Worker(socket_dir)
    with a.client, b.client:
        yield a, b


def test_a_tool_call_that_reaches_another_worker_runs_on_the_episodes_worker(
    socket_dir: str, workers: tuple[_Worker, _Worker]
) -> None:
    a, b = workers
    served, _, counter = a.serve("3-0")

    first, second = b.add(_token(served), 2), b.add(_token(served), 3)

    assert (first.status_code, first.json(), second.json()) == (200, {"total": 2}, {"total": 5})
    assert counter.total == 5 and [call.name for call in served.calls] == ["add", "add"]
    assert _owner(socket_dir, "3-0") == a.routing_id


def test_routing_reads_the_episode_and_only_the_episodes_worker_checks_the_nonce(
    workers: tuple[_Worker, _Worker],
) -> None:
    a, b = workers
    served, _, counter = a.serve("3-0")
    # Both workers read tokens with the secret they inherit from the main process.
    forged, _ = EpisodeTokens(episode_token_secret()).mint(EpisodeId(rollout_id="3-0"))

    reply = b.add(forged)

    # Forwarded to the episode's worker, which refuses the nonce of another grant.
    assert reply.status_code == 403 and "not granted for this episode" in reply.json()["detail"]
    assert counter.total == 0 and served.calls == []


def test_a_token_that_names_no_episode_is_refused_where_it_lands(workers: tuple[_Worker, _Worker]) -> None:
    a, b = workers
    a.serve("3-0")

    assert b.add("garbage").status_code == 401
    assert b.client.post("/add", json={"amount": 1}).status_code == 401


def test_each_attempt_of_an_episode_has_its_own_owner(socket_dir: str, workers: tuple[_Worker, _Worker]) -> None:
    a, b = workers
    first_attempt, _, first_counter = a.serve("3-0")
    retry, _, retry_counter = b.serve("3-0", attempt=1)

    a.add(_token(retry), 10)
    b.add(_token(first_attempt), 1)

    assert (first_counter.total, retry_counter.total) == (1, 10)
    assert (_owner(socket_dir, "3-0"), _owner(socket_dir, "3-0-a1")) == (a.routing_id, b.routing_id)


def test_an_episode_running_on_another_worker_cannot_serve_its_tools_again(workers: tuple[_Worker, _Worker]) -> None:
    a, b = workers
    a.serve("3-0")

    with pytest.raises(NgFailureEvent, match="already serves its tools on another worker") as refused:
        b.serve("3-0")

    # A worker that died leaves its owner file; a resent /run is retried under a new attempt, not failed for good.
    assert is_handled_episode_failure(refused.value) and refused.value.episode_terminal is False


def test_a_token_reader_that_raises_is_handled_where_the_call_lands(
    workers: tuple[_Worker, _Worker], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The router reads the header outside the exception middleware, so a reader bug must not become a bare 500."""
    a, b = workers
    served, _, counter = a.serve("3-0")

    read, reads = b.server._episode_tokens.read, []

    def read_broken_for_the_router(token: str) -> Any:
        reads.append(token)
        if len(reads) == 1:
            raise RuntimeError("reader bug")
        return read(token)

    monkeypatch.setattr(b.server._episode_tokens, "read", read_broken_for_the_router)
    reply = b.add(_token(served))

    # Not forwarded: b's own handler read the token and answered that b does not run the episode.
    assert reply.status_code == 410 and "not running on this server" in reply.json()["detail"]
    assert counter.total == 0 and len(reads) == 2


def test_ownership_ends_with_the_episode(socket_dir: str, workers: tuple[_Worker, _Worker]) -> None:
    a, b = workers
    served, cleanup, _ = a.serve("3-0")
    a.end(cleanup)

    reply = b.add(_token(served))

    assert _owner(socket_dir, "3-0") is None
    # Nobody owns the episode, so the worker it reached answers that it does not run it.
    assert reply.status_code == 410 and "not running on this server" in reply.json()["detail"]


def test_a_tool_call_for_an_exited_workers_episode_gets_410(socket_dir: str) -> None:
    a, b = _Worker(socket_dir), _Worker(socket_dir)
    with b.client:
        a.client.__enter__()
        served, _, _ = a.serve("3-0")
        # The worker exits: its private socket closes, and it stays the owner.
        a.client.__exit__(None, None, None)

        reply = b.add(_token(served))

    assert _owner(socket_dir, "3-0") == a.routing_id
    assert reply.status_code == 410 and "no longer running" in reply.json()["detail"]


def test_one_worker_serves_tool_calls_without_owners() -> None:
    worker = _Worker(socket_dir=None)
    with worker.client:
        served, _, counter = worker.serve("3-0")

        reply = worker.add(_token(served), 4)

    assert worker.routing_id is None
    assert reply.json() == {"total": 4} and counter.total == 4
