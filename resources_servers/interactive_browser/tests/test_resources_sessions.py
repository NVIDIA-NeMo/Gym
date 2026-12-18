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
"""Sessions an Environment Server seeds and closes under its own resources_session_id.

The Environment Server assigns the id and registers the close before it seeds, so the
case these tests care most about is the one that motivated that design: a close that
arrives while, or before, the seed that opens the browser.
"""

import asyncio
import json
from base64 import b64decode
from itertools import count
from types import SimpleNamespace
from unittest.mock import MagicMock

import anyio
import app as app_module
import pytest
from app import InteractiveBrowserConfig, InteractiveBrowserResourcesServer
from browser import BrowserSessionHandle, BrowserSessionSpec, RemoteCDPBackend
from fastapi import HTTPException
from fastapi.testclient import TestClient
from itsdangerous import TimestampSigner
from pytest import MonkeyPatch

from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.core import SESSION_LOST, EpisodeId, TaskId
from nemo_gym.server_runtime import (
    ResourcesCloseSessionRequest,
    ResourcesSeedSessionRequest,
    check_resources_session_contract,
)
from nemo_gym.server_runtime.base_server import refuse_unsupported_num_workers


class _Browser:
    """Stands in for a real browser: records what it was opened on and how often it was closed."""

    def __init__(self, open_delay_s: float = 0.0):
        self.url = None
        self.closed = 0
        self._open_delay_s = open_delay_s

    async def open(self, initial_url: str) -> None:
        if self._open_delay_s:
            await asyncio.sleep(self._open_delay_s)
        self.url = initial_url

    async def observe(self, max_elements: int) -> SimpleNamespace:
        return SimpleNamespace(url=self.url, title="")

    async def current_url(self) -> str:
        return self.url

    async def text(self) -> str:
        return ""

    async def close(self) -> None:
        self.closed += 1


@pytest.fixture
def browsers(monkeypatch):
    """Every browser the server creates, in order. `open_delay_s` slows the next one's open."""
    created: list[_Browser] = []
    settings = {"open_delay_s": 0.0}

    def _create_backend(config, session_metadata=None):
        browser = _Browser(open_delay_s=settings["open_delay_s"])
        browser.session_metadata = session_metadata
        created.append(browser)
        return browser

    monkeypatch.setattr(app_module, "create_backend", _create_backend)
    created_settings = SimpleNamespace(created=created, settings=settings)
    return created_settings


def _server(**config) -> InteractiveBrowserResourcesServer:
    return InteractiveBrowserResourcesServer(
        config=InteractiveBrowserConfig(
            name="interactive_browser", host="0.0.0.0", port=8080, entrypoint="app.py", **config
        ),
        server_client=MagicMock(spec=ServerClient),
    )


_EPISODE = {"rollout_id": "rollout", "attempt": 0}
_TASK = {"taskset": "browser", "task_id": "task-1"}
_TASK_DATA = {"initial_url": "https://example.com/start", "verifier_metadata": {"url_contains": "done"}}


def _seed_json(session_id: str = "resources-session", episode=_EPISODE) -> dict:
    return {"resources_session_id": session_id, "episode_id": episode, "task_id": _TASK, "task_data": _TASK_DATA}


def _close_json(session_id: str = "resources-session", episode=_EPISODE) -> dict:
    return {"resources_session_id": session_id, "episode_id": episode}


class TestTypedSessionsOverHttp:
    def test_an_episode_seed_opens_the_browser_under_the_callers_id(self, browsers) -> None:
        server = _server()
        client = TestClient(server.setup_webserver())

        response = client.post("/seed_session", json=_seed_json())

        assert (response.status_code, response.json()["resources_session_id"]) == (200, "resources-session")
        assert len(browsers.created) == 1
        assert browsers.created[0].url == "https://example.com/start"
        assert server._session_id_to_state["resources-session"].gt == {"url_contains": "done"}

    def test_the_tool_calls_that_follow_find_the_same_browser(self, browsers) -> None:
        """The seed binds the cookie, so the agent's tool calls reach the browser the seed opened."""
        server = _server()
        client = TestClient(server.setup_webserver())
        client.post("/seed_session", json=_seed_json())

        finished = client.post("/browser_finish", json={"answer": "42"})

        assert finished.status_code == 200
        assert server._session_id_to_state["resources-session"].answer == "42"

    def test_a_retried_seed_for_the_same_episode_does_not_open_a_second_browser(self, browsers) -> None:
        client = TestClient(_server().setup_webserver())

        first = client.post("/seed_session", json=_seed_json())
        second = client.post("/seed_session", json=_seed_json())

        assert first.json() == second.json()
        assert len(browsers.created) == 1

    def test_one_id_cannot_be_seeded_for_two_episodes(self, browsers) -> None:
        client = TestClient(_server().setup_webserver())
        client.post("/seed_session", json=_seed_json())

        refused = client.post("/seed_session", json=_seed_json(episode={"rollout_id": "other", "attempt": 0}))

        assert refused.status_code == 409, "a conflict no retry can fix is refused as final"
        assert "already bound" in refused.json()["detail"]
        assert len(browsers.created) == 1

    def test_closing_an_episode_that_never_reached_verify_releases_its_browser(self, browsers) -> None:
        """The case the Environment Server's cleanup exists for: the episode ended before verify."""
        server = _server()
        client = TestClient(server.setup_webserver())
        client.post("/seed_session", json=_seed_json())

        response = client.post("/close_session", json=_close_json())

        assert (response.status_code, response.json()) == (200, {"resources_session_id": "resources-session"})
        assert browsers.created[0].closed == 1
        assert "resources-session" not in server._session_id_to_state

    def test_closing_twice_closes_the_browser_once(self, browsers) -> None:
        client = TestClient(_server().setup_webserver())
        client.post("/seed_session", json=_seed_json())

        client.post("/close_session", json=_close_json())
        again = client.post("/close_session", json=_close_json())

        assert again.status_code == 200
        assert browsers.created[0].closed == 1

    @pytest.mark.parametrize(
        "tool,arguments",
        [
            ("browser_navigate", {"url": "https://example.com"}),
            ("browser_click", {"element_id": 0}),
            ("browser_type", {"element_id": 0, "text": "hi"}),
            ("browser_observe", None),
            ("browser_finish", {"answer": "42"}),
        ],
    )
    def test_a_tool_call_without_a_browser_is_a_lost_session(self, browsers, tool, arguments) -> None:
        """A tool call with no browser gets 404 session_lost, so the trajectory records it as a failed call."""
        client = TestClient(_server().setup_webserver())
        client.post("/seed_session", json=_seed_json())
        client.post("/close_session", json=_close_json())

        response = client.post(f"/{tool}", json=arguments)

        assert response.status_code == 404
        assert response.json()["detail"]["failure_kind"] == SESSION_LOST

    def test_a_close_for_another_episode_is_refused(self, browsers) -> None:
        client = TestClient(_server().setup_webserver())
        client.post("/seed_session", json=_seed_json())

        refused = client.post("/close_session", json=_close_json(episode={"rollout_id": "other", "attempt": 0}))

        assert refused.status_code == 409
        assert "does not match" in refused.json()["detail"]
        assert browsers.created[0].closed == 0

    def test_a_close_for_another_episode_is_refused_after_the_close_too(self, browsers) -> None:
        client = TestClient(_server().setup_webserver())
        client.post("/seed_session", json=_seed_json())
        client.post("/close_session", json=_close_json())

        refused = client.post("/close_session", json=_close_json(episode={"rollout_id": "other", "attempt": 0}))

        assert refused.status_code == 409
        assert "does not match the closed" in refused.json()["detail"]

    def test_task_data_that_is_not_a_browser_task_is_refused_as_final(self, browsers) -> None:
        client = TestClient(_server().setup_webserver())
        body = _seed_json()
        body["task_data"] = {"initial_url": 5}

        refused = client.post("/seed_session", json=body)

        assert refused.status_code == 422, "a task no retry can fix is refused as final"
        assert "task_data is not an interactive_browser task" in refused.json()["detail"]
        assert browsers.created == []

    def test_a_refused_seed_leaves_the_clients_cookie_alone(self, browsers, monkeypatch: MonkeyPatch) -> None:
        """A refused seed must not rebind the client to the session it was refused, which another episode owns."""
        # Session middleware may renew the signature without changing the client's session.
        timestamps = count(1_000_000)
        monkeypatch.setattr(TimestampSigner, "get_timestamp", lambda self: next(timestamps))
        server = _server()
        app = server.setup_webserver()
        owner, other = TestClient(app), TestClient(app)
        assert owner.post("/seed_session", json=_seed_json("owner")).status_code == 200
        assert (
            other.post(
                "/seed_session", json=_seed_json("other", episode={"rollout_id": "other", "attempt": 0})
            ).status_code
            == 200
        )
        cookie_key = server.get_session_middleware_key()
        signer = TimestampSigner(cookie_key)
        bad_task = _seed_json("third", episode={"rollout_id": "other", "attempt": 0})
        bad_task["task_data"] = {"initial_url": 5}

        for body, status_code in (
            (_seed_json("owner", episode={"rollout_id": "other", "attempt": 0}), 409),
            (bad_task, 422),
        ):
            response = other.post("/seed_session", json=body)
            assert response.status_code == status_code
            session = json.loads(b64decode(signer.unsign(other.cookies[cookie_key])))
            assert session == {SESSION_ID_KEY: "other"}

        # The tool call still reaches this client's own browser, not the owner's.
        finished = other.post("/browser_finish", json={"answer": "42"})
        assert finished.status_code == 200
        assert server._session_id_to_state["other"].answer == "42"
        assert server._session_id_to_state["owner"].answer is None

    def test_a_malformed_close_is_a_validation_error_not_a_silent_success(self, browsers) -> None:
        client = TestClient(_server().setup_webserver())

        response = client.post("/close_session", json={"resources_session_id": "resources-session"})

        assert response.status_code == 422


class TestLegacySessionsStillWork:
    def test_an_agent_run_seed_still_gets_the_empty_response(self, browsers) -> None:
        client = TestClient(_server().setup_webserver())

        response = client.post("/seed_session", json={"initial_url": "https://example.com/"})

        assert (response.status_code, response.json()) == (200, {})
        assert len(browsers.created) == 1

    def test_an_empty_close_releases_the_cookie_session(self, browsers) -> None:
        client = TestClient(_server().setup_webserver())
        client.post("/seed_session", json={"initial_url": "https://example.com/"})

        response = client.post("/close_session")

        assert (response.status_code, response.json()) == (200, {"closed": True})
        assert browsers.created[0].closed == 1


def _request() -> SimpleNamespace:
    return SimpleNamespace(session={})


def _episode_seed(session_id: str = "resources-session") -> ResourcesSeedSessionRequest:
    return ResourcesSeedSessionRequest(
        resources_session_id=session_id,
        episode_id=EpisodeId(**_EPISODE),
        task_id=TaskId(**_TASK),
        task_data=_TASK_DATA,
    )


def _episode_close(session_id: str = "resources-session") -> dict:
    return ResourcesCloseSessionRequest(resources_session_id=session_id, episode_id=EpisodeId(**_EPISODE)).model_dump(
        mode="json"
    )


class TestCloseRacingTheSeed:
    """The Environment Server may close while the seed is still opening the browser, or before it lands."""

    def test_a_close_during_a_slow_seed_waits_and_then_releases_that_browser(self, browsers) -> None:
        browsers.settings["open_delay_s"] = 0.2
        server = _server()

        async def run():
            seed = asyncio.create_task(server.seed_session(_request(), _episode_seed()))
            await asyncio.sleep(0.05)  # the browser is still opening
            await server.close_resources_session(_request(), _episode_close())
            await seed

        asyncio.run(run())

        assert len(browsers.created) == 1
        assert browsers.created[0].closed == 1
        assert "resources-session" not in server._session_id_to_state

    def test_a_seed_that_lands_after_its_close_opens_nothing(self, browsers) -> None:
        """The client gave up and closed; the late seed must not open a browser nobody will close."""
        server = _server()

        async def run():
            await server.close_resources_session(_request(), _episode_close())
            with pytest.raises(HTTPException, match="already closed") as refused:
                await server.seed_session(_request(), _episode_seed())
            assert refused.value.status_code == 409

        asyncio.run(run())

        assert browsers.created == []


def test_episode_sessions_follow_the_session_contract(browsers) -> None:
    from test_verify_reporting import _body

    server = _server()
    check_resources_session_contract(
        server.setup_webserver(),
        _episode_seed("contract-session"),
        keeps_state=True,
        holds_state=lambda resources_session_id: (
            resources_session_id in server._session_id_to_state or resources_session_id in server._episode_identity
        ),
        verify_body=_body().model_dump(mode="json"),
    )
    assert all(browser.closed == 1 for browser in browsers.created)


def test_several_workers_are_allowed() -> None:
    """Session routing sends a seed and close by resources_session_id to the worker that holds the browser."""
    refuse_unsupported_num_workers(_server(num_workers=2))


def test_verify_after_close_is_a_masked_lost_session(browsers) -> None:
    """A verify that arrives after the close has nothing to score, so the sample is masked rather than scored 0."""
    from test_verify_reporting import _body

    server = _server()

    async def run():
        request = _request()
        await server.seed_session(request, _episode_seed())
        await server.close_resources_session(request, _episode_close())
        return await server.verify(SimpleNamespace(session={SESSION_ID_KEY: "resources-session"}), _body())

    response = asyncio.run(run())

    assert (response.reward, response.mask_sample, response.failure_kind) == (0.0, True, SESSION_LOST)
    assert response.failure_reason == "browser session not found at verify"


def test_a_lost_verify_ignores_response_fields_the_caller_sent(browsers) -> None:
    """The request allows extra fields; a caller's reward or mask must not override the lost-session verdict."""
    from test_verify_reporting import _body

    sent = {"reward": 1.0, "mask_sample": False, "failure_kind": "judge_error", "failure_reason": "sent by caller"}
    response = asyncio.run(
        _server().verify(SimpleNamespace(session={SESSION_ID_KEY: "resources-session"}), _body(**sent))
    )

    assert (response.reward, response.mask_sample, response.failure_kind) == (0.0, True, SESSION_LOST)
    assert response.failure_reason == "browser session not found at verify"


def test_mcp_tool_calls_reach_the_browser_opened_under_the_callers_id(browsers) -> None:
    """With MCP exposure on, the token minted at seed must name the caller's id, not a fresh one."""
    from nemo_gym.server_runtime import NEMO_GYM_MCP_SESSION_TOKEN_HEADER, maybe_auto_expose

    server = _server(expose_tools_over_mcp=True)
    app = server.setup_webserver()
    maybe_auto_expose(server, app)
    rpc_headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}

    with TestClient(app) as client:
        seed = client.post("/seed_session", json=_seed_json())
        token = seed.json()["resources_tools"]["headers"][NEMO_GYM_MCP_SESSION_TOKEN_HEADER]
        client.post(
            "/mcp",
            headers=rpc_headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "t", "version": "0"},
                },
            },
        )
        client.post("/mcp", headers=rpc_headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        called = client.post(
            "/mcp",
            headers={**rpc_headers, NEMO_GYM_MCP_SESSION_TOKEN_HEADER: token},
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "browser_finish", "arguments": {"answer": "42"}},
            },
        ).json()

        assert called["result"].get("isError") is not True, called
        assert len(browsers.created) == 1
        # Read while the server runs: stopping it closes the browser.
        assert server._session_id_to_state["resources-session"].answer == "42"


def test_the_browser_is_tagged_with_the_episode_the_training_side_records(browsers) -> None:
    """The resources_session_id is minted inside the Environment Server; only the episode
    reaches the training record, so that is what a provider-side session must carry."""
    client = TestClient(_server().setup_webserver())

    client.post("/seed_session", json=_seed_json(episode={"rollout_id": "rollout-7", "attempt": 2}))

    assert browsers.created[0].session_metadata == {
        "rollout_session_id": "resources-session",
        "rollout_id": "rollout-7",
        "attempt": "2",
    }


def test_an_agent_run_seed_has_no_episode_to_tag(browsers) -> None:
    client = TestClient(_server().setup_webserver())

    client.post("/seed_session", json={"initial_url": "https://example.com/"})

    assert set(browsers.created[0].session_metadata) == {"rollout_session_id"}


class _RecordingProvider:
    """A remote browser provider that records which sessions it ended.

    Its release can be made slow, like a degraded service, so a cut-short release shows as a session never recorded.
    """

    name = "recording"

    def __init__(self, close_delay_s: float = 0.0) -> None:
        self.released: list[str] = []
        self._close_delay_s = close_delay_s
        self._ids = count(1)

    async def acquire(self, spec: BrowserSessionSpec) -> BrowserSessionHandle:
        return BrowserSessionHandle(cdp_url="ws://unused", session_id=f"remote-{next(self._ids)}")

    async def release(self, handle: BrowserSessionHandle) -> None:
        await asyncio.sleep(self._close_delay_s)
        self.released.append(handle.session_id)


class _HeldRemoteBrowser(RemoteCDPBackend):
    """A remote browser that takes its provider session but skips the CDP connect.

    Closing it runs the real backend close, which is what hands the session back to the provider.
    """

    async def open(self, initial_url: str) -> None:
        self._handle = await self._provider.acquire(BrowserSessionSpec(metadata=dict(self.session_metadata)))


class _FailingBrowser(_Browser):
    async def close(self) -> None:
        await super().close()
        raise RuntimeError("provider unreachable")


def _serve_remote_browsers(monkeypatch, provider: _RecordingProvider) -> None:
    monkeypatch.setattr(
        app_module,
        "create_backend",
        lambda config, session_metadata=None: _HeldRemoteBrowser(provider, session_metadata=session_metadata),
    )


class TestShutdown:
    """Stopping the server closes the browsers it still holds; the provider would otherwise keep them running."""

    def test_stopping_the_server_releases_a_held_remote_browser(self, monkeypatch) -> None:
        provider = _RecordingProvider()
        _serve_remote_browsers(monkeypatch, provider)
        server = _server()

        with TestClient(server.setup_webserver()) as client:
            # An episode that never reached verify or close, as when the server stops mid-run.
            assert client.post("/seed_session", json=_seed_json()).status_code == 200
            assert provider.released == []

        assert provider.released == ["remote-1"]
        assert server._session_id_to_state == {}

    def test_a_slow_provider_release_still_finishes(self, monkeypatch) -> None:
        """Shutdown must not cut a release short: the step that ends the provider session comes last."""
        provider = _RecordingProvider(close_delay_s=0.5)
        _serve_remote_browsers(monkeypatch, provider)

        with TestClient(_server().setup_webserver()) as client:
            for session_id in ("first", "second"):
                assert client.post("/seed_session", json=_seed_json(session_id)).status_code == 200

        assert sorted(provider.released) == ["remote-1", "remote-2"]

    def test_one_failed_close_does_not_keep_the_others_open(self, monkeypatch, caplog) -> None:
        kinds = iter([_FailingBrowser, _Browser])
        created: list[_Browser] = []

        def _create_backend(config, session_metadata=None):
            created.append(next(kinds)())
            return created[-1]

        monkeypatch.setattr(app_module, "create_backend", _create_backend)
        server = _server()

        with caplog.at_level("WARNING", logger=app_module.logger.name):
            with TestClient(server.setup_webserver()) as client:
                for session_id in ("failing", "healthy"):
                    assert client.post("/seed_session", json=_seed_json(session_id)).status_code == 200

        assert [browser.closed for browser in created] == [1, 1]
        # The browser whose close failed is still held, so the server keeps its record.
        assert list(server._session_id_to_state) == ["failing"]
        assert "could not close the browser for session failing" in caplog.text


class _SlowClosingBrowser(_Browser):
    """A browser whose close has to await before it finishes, so a close the caller cancels never finishes."""

    async def close(self) -> None:
        await asyncio.sleep(0.01)
        await super().close()


class TestReleaseUnderCancellation:
    """A client that disconnects cancels its request; the browser the request was closing must still close."""

    async def test_a_release_in_a_cancelled_request_still_closes_the_browser_and_drops_its_record(self) -> None:
        server = _server()
        browser = _SlowClosingBrowser()
        server._session_id_to_state["session"] = app_module._SessionState(backend=browser, gt={})

        with anyio.fail_after(5):
            # A disconnect cancels the request's cancel scope, and anyio then cancels every later await in it.
            with anyio.CancelScope() as request_scope:
                request_scope.cancel()
                await server._release("session")

        assert browser.closed == 1
        assert server._session_id_to_state == {}


class TestReseedAfterAFailedClose:
    async def test_a_reseed_never_replaces_a_browser_whose_close_failed(self, browsers) -> None:
        server = _server()
        stuck = _FailingBrowser()
        server._session_id_to_state["session"] = app_module._SessionState(backend=stuck, gt={})

        with pytest.raises(HTTPException) as refused:
            await server._open_session("session", app_module.BrowserSeedSessionRequest.model_validate(_TASK_DATA))

        assert refused.value.status_code == 503

        assert server._session_id_to_state["session"].backend is stuck
        assert browsers.created == [], "no second browser was opened"


class _FailsOnceBrowser(_Browser):
    async def close(self) -> None:
        await super().close()
        if self.closed == 1:
            raise RuntimeError("provider unreachable")


@pytest.fixture
def fails_once(monkeypatch) -> list[_FailsOnceBrowser]:
    created: list[_FailsOnceBrowser] = []

    def _create_backend(config, session_metadata=None):
        created.append(_FailsOnceBrowser())
        return created[-1]

    monkeypatch.setattr(app_module, "create_backend", _create_backend)
    return created


class TestCloseAfterAFailedBrowserClose:
    """A close is acknowledged only once the browser closed; until then it is not fenced and can be retried."""

    def test_a_typed_close_whose_browser_close_fails_is_retried(self, fails_once) -> None:
        from test_verify_reporting import _body

        server = _server()
        client = TestClient(server.setup_webserver(), raise_server_exceptions=False)
        assert client.post("/seed_session", json=_seed_json()).status_code == 200

        assert client.post("/close_session", json=_close_json()).status_code == 503
        assert server._session_id_to_state["resources-session"].backend is fails_once[0]
        assert server._episode_identity["resources-session"][0] == EpisodeId(**_EPISODE)
        assert server._fences.get("resources-session") is None

        other = {"rollout_id": "another-rollout", "attempt": 0}
        assert client.post("/close_session", json=_close_json(episode=other)).status_code == 409

        assert client.post("/close_session", json=_close_json()).status_code == 200
        assert fails_once[0].closed == 2 and "resources-session" not in server._session_id_to_state
        assert client.post("/close_session", json=_close_json()).status_code == 200
        assert fails_once[0].closed == 2

        verdict = asyncio.run(server.verify(SimpleNamespace(session={SESSION_ID_KEY: "resources-session"}), _body()))
        assert (verdict.reward, verdict.mask_sample, verdict.failure_kind) == (0.0, True, SESSION_LOST)

    def test_an_empty_close_whose_browser_close_fails_is_retried(self, fails_once) -> None:
        server = _server()
        client = TestClient(server.setup_webserver(), raise_server_exceptions=False)
        client.post("/seed_session", json={"initial_url": "https://example.com/"})

        assert client.post("/close_session").status_code == 503
        assert len(server._session_id_to_state) == 1
        assert client.post("/close_session").status_code == 200
        assert fails_once[0].closed == 2 and server._session_id_to_state == {}


class _HeldBrowser(_Browser):
    def __init__(self) -> None:
        super().__init__()
        self.closing = asyncio.Event()
        self.release = asyncio.Event()

    async def close(self) -> None:
        self.closing.set()
        await self.release.wait()
        await super().close()


async def test_a_close_keeps_the_record_of_the_browser_a_reseed_installed_meanwhile() -> None:
    server = _server()
    old = _HeldBrowser()
    server._session_id_to_state["session"] = app_module._SessionState(backend=old, gt={})
    releasing = asyncio.create_task(server._release("session"))
    await asyncio.wait_for(old.closing.wait(), 5)
    new_state = app_module._SessionState(backend=_Browser(), gt={})
    server._session_id_to_state["session"] = new_state
    old.release.set()
    await asyncio.wait_for(releasing, 5)

    assert server._session_id_to_state.get("session") is new_state
