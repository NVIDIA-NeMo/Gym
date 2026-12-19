# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Tests of the OpenAI-compatible client in `nemo_gym.client.openai_client`."""

import asyncio
import json
import re
from contextlib import asynccontextmanager, nullcontext
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from aiohttp import (
    ClientOSError,
    ClientPayloadError,
    ClientResponse,
    ClientResponseError,
    ClientSession,
    ClientTimeout,
    web,
)
from aiohttp.test_utils import TestServer
from pydantic import ValidationError

from nemo_gym.client import http_client
from nemo_gym.client import openai_client as openai_client_module
from nemo_gym.client.http_client import ConnectionRetryWindow
from nemo_gym.client.openai_client import (
    MAX_NUM_TRIES,
    NeMoGymAsyncOpenAI,
    PermanentEndpointError,
    _error_body_is_permanent_auth,
    _error_body_is_permanent_quota,
)
from nemo_gym.core.episode_context import rollout_context
from nemo_gym.core.typed_exceptions import NgFailureEvent


@pytest.fixture(autouse=True)
def _jitter_at_its_upper_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nemo_gym.client.openai_client.random.uniform", lambda low, high: high)


class TestOpenAIUtils:
    def test_invalid_retry_configuration_rejected(self):
        with pytest.raises(ValidationError):
            NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1", max_http_attempts=0)

    async def test_NeMoGymAsyncOpenAI(self) -> None:
        NeMoGymAsyncOpenAI(api_key="abc", base_url="https://api.openai.com/v1")

    @pytest.mark.parametrize("debug_enabled", [True, False])
    async def test_failed_response_logs_request_only_when_request_debug_is_enabled(
        self, monkeypatch, capsys, debug_enabled: bool
    ) -> None:
        # set_global_aiohttp_client sets the flag on server_utils at startup, after openai_client was imported.
        monkeypatch.setattr("nemo_gym.client.http_client._GLOBAL_AIOHTTP_CLIENT_REQUEST_DEBUG", debug_enabled)
        monkeypatch.setattr(openai_client_module, "raise_for_status", AsyncMock())
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")
        request_kwargs = {"url": "https://example.com/v1/chat/completions", "json": {"model": "m"}}

        await client._raise_for_status(SimpleNamespace(ok=False), request_kwargs)

        logged = "Request kwargs:" in capsys.readouterr().out
        assert logged is debug_enabled

    async def test_create_embeddings_posts_to_embeddings_url(self, monkeypatch) -> None:
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")
        response = SimpleNamespace(ok=True)
        request = AsyncMock(return_value=response)
        monkeypatch.setattr(client, "_request", request)
        monkeypatch.setattr(client, "_raise_for_status", AsyncMock())
        monkeypatch.setattr(openai_client_module, "get_response_json", AsyncMock(return_value={"data": []}))

        result = await client.create_embeddings(model="m", input="hi")

        assert result == {"data": []}
        request.assert_awaited_once_with(
            method="POST", url="https://example.com/v1/embeddings", json={"model": "m", "input": "hi"}
        )

    async def test_explicit_attempt_cap_reaches_low_level_transport(
        self,
        monkeypatch,
    ) -> None:
        captured = {}
        response = SimpleNamespace(status=200)

        async def fake_request(**kwargs):
            captured.update(kwargs)
            return response

        monkeypatch.setattr(openai_client_module, "request", fake_request)
        client = NeMoGymAsyncOpenAI(
            api_key="abc",
            base_url="https://api.openai.com/v1",
            max_num_tries=1,
            max_connection_retries=2,
            request_timeout_seconds=300,
            connect_timeout_seconds=60,
        )

        assert await client._request(method="POST", url="https://example.test") is response
        assert captured["_max_num_tries"] == 1
        assert captured["_max_connection_retries"] == 2
        assert isinstance(captured["timeout"], ClientTimeout)
        assert captured["timeout"].total == 300
        assert captured["timeout"].connect == 60

    async def test_session_key_headers_carry_the_current_rollout(self, monkeypatch) -> None:
        sent = []

        async def fake_request(**kwargs):
            sent.append(kwargs["headers"])
            return SimpleNamespace(status=200)

        monkeypatch.setattr(openai_client_module, "request", fake_request)
        client = NeMoGymAsyncOpenAI(
            api_key="abc",
            base_url="https://example.test/v1",
            default_headers={"X-Static": "1"},
            session_key_headers=["X-Session", "X-Other-Session"],
        )

        with rollout_context("trial-1"):
            await client._request(method="POST", url="https://example.test/v1/responses")
        await client._request(method="POST", url="https://example.test/v1/responses")
        with rollout_context("trial-2"):
            await client._request(method="POST", url="https://example.test/v1/responses", headers={"X-Session": "own"})

        assert sent[0]["X-Session"] == sent[0]["X-Other-Session"] == "trial-1"
        assert sent[0]["X-Static"] == "1"
        assert "X-Session" not in sent[1]
        assert sent[2]["X-Session"] == "own"
        assert sent[2]["X-Other-Session"] == "trial-2"

    async def test_an_explicit_header_of_another_case_replaces_the_rollout_header(self, monkeypatch) -> None:
        sent = []

        async def fake_request(**kwargs):
            sent.append(kwargs["headers"])
            return SimpleNamespace(status=200)

        monkeypatch.setattr(openai_client_module, "request", fake_request)
        client = NeMoGymAsyncOpenAI(
            api_key="abc", base_url="https://example.test/v1", session_key_headers=["X-Session"]
        )

        with rollout_context("trial-1"):
            await client._request(method="POST", url="https://example.test/v1/responses", headers={"x-session": "own"})

        assert [value for name, value in sent[0].items() if name.lower() == "x-session"] == ["own"]

    async def test_a_default_header_of_another_case_is_replaced_by_the_rollout_header_only_inside_a_rollout(
        self, monkeypatch
    ) -> None:
        sent = []

        async def fake_request(**kwargs):
            sent.append(kwargs["headers"])
            return SimpleNamespace(status=200)

        monkeypatch.setattr(openai_client_module, "request", fake_request)
        client = NeMoGymAsyncOpenAI(
            api_key="abc",
            base_url="https://example.test/v1",
            default_headers={"x-session": "static"},
            session_key_headers=["X-Session"],
        )

        with rollout_context("trial-1"):
            await client._request(method="POST", url="https://example.test/v1/responses")
        await client._request(method="POST", url="https://example.test/v1/responses")

        assert [value for name, value in sent[0].items() if name.lower() == "x-session"] == ["trial-1"]
        assert [value for name, value in sent[1].items() if name.lower() == "x-session"] == ["static"]

    async def test_authorization_wins_over_a_header_of_another_case(self, monkeypatch) -> None:
        sent = []

        async def fake_request(**kwargs):
            sent.append(kwargs["headers"])
            return SimpleNamespace(status=200)

        monkeypatch.setattr(openai_client_module, "request", fake_request)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.test/v1")

        await client._request(method="POST", url="https://example.test/v1/responses", headers={"authorization": "x"})

        assert [value for name, value in sent[0].items() if name.lower() == "authorization"] == ["Bearer abc"]

    async def test_session_key_headers_carry_the_session_key(self, monkeypatch) -> None:
        sent = []

        async def fake_request(**kwargs):
            sent.append(kwargs["headers"])
            return SimpleNamespace(status=200)

        monkeypatch.setattr(openai_client_module, "request", fake_request)
        monkeypatch.setattr(openai_client_module, "current_session_key", lambda: "session-of-the-call")
        client = NeMoGymAsyncOpenAI(
            api_key="abc", base_url="https://example.test/v1", session_key_headers=["X-Session"]
        )

        await client._request(method="POST", url="https://example.test/v1/responses")

        assert sent[0]["X-Session"] == "session-of-the-call"

    async def test_session_key_headers_are_off_by_default(self, monkeypatch) -> None:
        sent = []

        async def fake_request(**kwargs):
            sent.append(kwargs["headers"])
            return SimpleNamespace(status=200)

        monkeypatch.setattr(openai_client_module, "request", fake_request)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.test/v1")

        with rollout_context("trial-1"):
            await client._request(method="POST", url="https://example.test/v1/responses")

        assert "X-Session" not in sent[0]

    async def test_request_id_names_the_rollout_inside_a_rollout_context(self, monkeypatch) -> None:
        captured = {}

        async def fake_request(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(status=200)

        monkeypatch.setattr(openai_client_module, "request", fake_request)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://api.openai.com/v1")
        with rollout_context("3-0"):
            await client._request(method="POST", url="https://example.test")
        first = captured["headers"]["X-Request-Id"]
        assert re.fullmatch(r"3-0-[0-9a-f]{8}", first)
        with rollout_context("3-0"):
            await client._request(method="POST", url="https://example.test")
        assert captured["headers"]["X-Request-Id"] != first

    async def test_request_id_is_absent_outside_a_rollout_and_never_overrides_the_callers(self, monkeypatch) -> None:
        captured = {}

        async def fake_request(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(status=200)

        monkeypatch.setattr(openai_client_module, "request", fake_request)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://api.openai.com/v1")
        await client._request(method="POST", url="https://example.test")
        assert "X-Request-Id" not in captured["headers"]
        with rollout_context("3-0"):
            await client._request(method="POST", url="https://example.test", headers={"x-request-id": "mine"})
        assert captured["headers"]["x-request-id"] == "mine"
        assert "X-Request-Id" not in captured["headers"]

    @pytest.mark.parametrize("internal", [False, True])
    @pytest.mark.parametrize("status", [429, 500, 503, 504])
    @pytest.mark.parametrize("captured", [False, True])
    async def test_explicit_attempt_cap_has_no_exhausted_status_sleep(
        self,
        monkeypatch,
        internal,
        status,
        captured,
    ) -> None:
        sleeps = []
        calls = 0

        class Body:
            async def read(self):
                return b"rate limited"

        response = SimpleNamespace(status=status, content=Body())

        async def fake_request(**kwargs):
            nonlocal calls
            del kwargs
            calls += 1
            return response

        async def fake_raise_for_status(actual_response, content=None):
            assert actual_response is response
            raise RuntimeError("rate limited")

        async def fake_sleep(seconds):
            sleeps.append(seconds)

        monkeypatch.setattr(openai_client_module, "request", fake_request)
        monkeypatch.setattr(
            openai_client_module,
            "raise_for_status",
            fake_raise_for_status,
        )
        monkeypatch.setattr(openai_client_module, "sleep", fake_sleep)
        client = NeMoGymAsyncOpenAI(
            api_key="abc",
            base_url="https://api.openai.com/v1",
            max_num_tries=None if captured else 1,
            internal=internal,
        )

        with pytest.raises(RuntimeError, match="rate limited"):
            await client._request(method="POST", url="https://example.test", _resend_after_disconnect=not captured)

        assert calls == 1
        assert sleeps == []

    def test_explicit_attempt_cap_only_supports_disabling_inner_retries(self) -> None:
        with pytest.raises(ValidationError, match="Input should be 1"):
            NeMoGymAsyncOpenAI(
                api_key="abc",
                base_url="https://api.openai.com/v1",
                max_num_tries=2,
            )

    def test_connect_timeout_requires_request_timeout(self) -> None:
        with pytest.raises(
            ValidationError,
            match="connect_timeout_seconds requires request_timeout_seconds",
        ):
            NeMoGymAsyncOpenAI(
                api_key="abc",
                base_url="https://api.openai.com/v1",
                connect_timeout_seconds=60,
            )

    async def test_external_endpoint_retries_are_bounded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        response = SimpleNamespace(status=504, content=SimpleNamespace(read=AsyncMock(return_value=b"")))
        request = AsyncMock(side_effect=[response] * MAX_NUM_TRIES + [SimpleNamespace(status=200)])
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", AsyncMock())

        async def raise_status(response, content=None):
            raise RuntimeError("bounded")

        monkeypatch.setattr("nemo_gym.client.openai_client.raise_for_status", raise_status)

        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")
        with pytest.raises(RuntimeError):
            await client._request_with_retry()

        assert request.await_count == MAX_NUM_TRIES

    @pytest.mark.parametrize("status", [404, 408])
    async def test_retry_reuses_request_with_growing_delay(self, monkeypatch, status):
        failure = SimpleNamespace(status=status, content=SimpleNamespace(read=AsyncMock(return_value=b"temporary")))
        success = SimpleNamespace(status=200)
        request = AsyncMock(side_effect=[failure, failure, success])
        sleep = AsyncMock()
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")
        payload = {"model": "judge", "input": [{"role": "user", "content": "preserved answer"}]}
        original = deepcopy(payload)

        result = await client._request_with_retry(method="POST", url="https://example.com/v1/responses", json=payload)

        assert result is success
        assert request.await_count == 3
        assert all(c.kwargs["json"] == original for c in request.await_args_list)
        assert payload == original
        assert sleep.await_args_list == [call(1.0), call(2.0)]

    async def test_non_retryable_http_errors_are_returned_once(self, monkeypatch):
        response = SimpleNamespace(status=400)
        request = AsyncMock(return_value=response)
        sleep = AsyncMock()
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")

        assert await client._request_with_retry() is response
        request.assert_awaited_once()
        sleep.assert_not_awaited()

    async def test_a_400_budget_reply_stays_a_per_call_error(self, monkeypatch):
        # Some providers send it for a short budget window that resets, so it must not stop the client.
        body = b'{"error":{"type":"budget_exceeded"}}'
        response = SimpleNamespace(status=400, content=SimpleNamespace(read=AsyncMock(return_value=body)))
        request = AsyncMock(return_value=response)
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", AsyncMock())
        client = NeMoGymAsyncOpenAI(api_key=["k0", "k1"], base_url="https://example.com/v1")

        assert await client._request_with_retry(url="https://example.com/v1/responses") is response
        assert await client._request_with_retry(url="https://example.com/v1/responses") is response
        assert request.await_count == 2 and client.current_api_key == "k0"

    @pytest.mark.parametrize("status", [404, 408])
    @pytest.mark.parametrize("attempts", [1, 3, 5])
    @pytest.mark.parametrize("internal", [False, True])
    async def test_configured_attempt_limit_preserves_terminal_error(self, monkeypatch, status, attempts, internal):
        replies = [
            SimpleNamespace(status=status, content=SimpleNamespace(read=AsyncMock(return_value=b"error body")))
            for _ in range(attempts)
        ]
        request = AsyncMock(side_effect=replies)
        sleep = AsyncMock()
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)

        async def raise_status(response, content=None):
            assert response is replies[-1]
            assert content == b"error body"
            raise RuntimeError("terminal error")

        monkeypatch.setattr("nemo_gym.client.openai_client.raise_for_status", raise_status)
        client = NeMoGymAsyncOpenAI(
            api_key="abc",
            base_url="https://example.com/v1",
            max_http_attempts=attempts,
            internal=internal,
        )
        with pytest.raises(RuntimeError, match="terminal error"):
            await client._request_with_retry()
        assert request.await_count == attempts
        assert sleep.await_args_list == [call(2.0**i) for i in range(attempts - 1)]

    @pytest.mark.parametrize(
        "body,expected",
        [
            (b'{"error":{"code":"budget_exceeded"}}', True),
            (b'{"error":{"type":"insufficient_quota"}}', True),
            (b'{"error":{"code":"rate_limit_exceeded"}}', False),
            (b'{"detail":{"error":{"type":"insufficient_quota"}}}', True),
            (b'{"detail":{"error":{"code":"rate_limit_exceeded"}}}', False),
            (b"Quota exceeded for quota metric requests per minute. Retry in 30 seconds.", False),
            (b'{"error":{"message":"quota exceeded"}}', False),
            (b"budget_exceeded", False),
        ],
    )
    def test_permanent_quota_classifier(self, body, expected):
        assert _error_body_is_permanent_quota(body) is expected

    @pytest.mark.parametrize(
        "body,expected",
        [
            (b'{"error":{"code":"invalid_api_key"}}', True),
            (b'{"error":{"type":"authentication_error"}}', True),
            (b'{"detail":{"error":{"code":"invalid_api_key"}}}', True),
            (b"Incorrect API key provided", True),
            (b'{"error":"unauthorized"}', False),
            (b'{"error":{"message":"model not available"}}', False),
        ],
    )
    def test_permanent_auth_classifier(self, body, expected):
        assert _error_body_is_permanent_auth(body) is expected

    @pytest.mark.parametrize(
        "status,body,raised",
        [
            (429, b'{"error":{"code":"budget_exceeded"}}', 429),
            (429, b'{"error":{"type":"insufficient_quota"}}', 429),
            # A LiteLLM proxy's spent key; raised as 429 so callers treat it as quota, not as a graded model error.
            (422, b'{"error":{"message":"Budget has been exceeded!","type":"budget_exceeded","code":"422"}}', 429),
            (401, b'{"error":{"code":"invalid_api_key"}}', 401),
            (403, b'{"error":{"type":"authentication_error"}}', 403),
        ],
    )
    async def test_permanent_quota_and_auth_errors_fail_fast(self, monkeypatch, status, body, raised):
        response = SimpleNamespace(status=status, content=SimpleNamespace(read=AsyncMock(return_value=body)))
        request = AsyncMock(return_value=response)
        sleep = AsyncMock()
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")

        with pytest.raises(PermanentEndpointError) as first:
            await client._request_with_retry(url="https://example.com/v1/responses")
        with pytest.raises(PermanentEndpointError) as second:
            await client._request_with_retry(url="https://example.com/v1/responses")

        assert first.value is not second.value
        assert first.value.status == raised
        assert first.value.response_content == body
        request.assert_awaited_once()
        sleep.assert_not_awaited()

    async def test_generic_quota_exceeded_429_still_retries(self, monkeypatch):
        failure = SimpleNamespace(
            status=429,
            content=SimpleNamespace(
                read=AsyncMock(return_value=b"Quota exceeded for quota metric requests per minute.")
            ),
        )
        success = SimpleNamespace(status=200)
        request = AsyncMock(side_effect=[failure, success])
        sleep = AsyncMock()
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")

        result = await client._request_with_retry(url="https://example.com/v1/responses")

        assert result is success
        assert request.await_count == 2
        sleep.assert_awaited_once_with(1.0)

    async def test_transient_429_still_retries(self, monkeypatch):
        failure = SimpleNamespace(
            status=429,
            content=SimpleNamespace(read=AsyncMock(return_value=b'{"error":"rate_limit_exceeded"}')),
        )
        success = SimpleNamespace(status=200)
        request = AsyncMock(side_effect=[failure, success])
        sleep = AsyncMock()
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")

        result = await client._request_with_retry(url="https://example.com/v1/responses")

        assert result is success
        assert request.await_count == 2
        sleep.assert_awaited_once_with(1.0)

    async def test_exhausted_transient_429_raises_without_tripping(self, monkeypatch):
        replies = [
            SimpleNamespace(
                status=429,
                content=SimpleNamespace(read=AsyncMock(return_value=b'{"error":"rate_limit_exceeded"}')),
            )
            for _ in range(MAX_NUM_TRIES)
        ]
        request = AsyncMock(side_effect=replies)
        sleep = AsyncMock()
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)
        seen = {}

        async def raise_status(response, content=None):
            seen["response"] = response
            seen["content"] = content
            raise RuntimeError("terminal 429")

        monkeypatch.setattr("nemo_gym.client.openai_client.raise_for_status", raise_status)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1", max_rate_limit_wait_seconds=0)

        with pytest.raises(RuntimeError, match="terminal 429"):
            await client._request_with_retry(url="https://example.com/v1/responses")
        assert request.await_count == MAX_NUM_TRIES
        assert seen["content"] == b'{"error":"rate_limit_exceeded"}'
        assert sleep.await_count == MAX_NUM_TRIES - 1

        later = SimpleNamespace(status=200)
        request.side_effect = [later]
        assert await client._request_with_retry(url="https://example.com/v1/responses") is later

    async def test_auth_without_key_marker_is_returned_once(self, monkeypatch):
        response = SimpleNamespace(
            status=401,
            content=SimpleNamespace(read=AsyncMock(return_value=b'{"error":"unauthorized"}')),
        )
        request = AsyncMock(return_value=response)
        sleep = AsyncMock()
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")

        assert await client._request_with_retry() is response
        assert await client._request_with_retry() is response
        assert request.await_count == 2
        sleep.assert_not_awaited()

    async def test_request_skips_the_wire_after_permanent_trip(self, monkeypatch):
        response = SimpleNamespace(
            status=429,
            content=SimpleNamespace(read=AsyncMock(return_value=b'{"error":{"code":"budget_exceeded"}}')),
        )
        request = AsyncMock(return_value=response)
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", AsyncMock())
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")

        with pytest.raises(PermanentEndpointError):
            await client._request(method="POST", url="https://example.com/v1/responses")
        with pytest.raises(PermanentEndpointError):
            await client._request(method="POST", url="https://example.com/v1/responses")

        request.assert_awaited_once()

    @pytest.mark.parametrize(
        "status,body",
        [
            (429, b'{"error":{"code":"budget_exceeded"}}'),
            (422, b'{"error":{"type":"budget_exceeded","code":"422"}}'),
            (401, b'{"error":{"code":"invalid_api_key"}}'),
        ],
    )
    async def test_a_spent_key_fails_over_to_the_next_key(self, monkeypatch, status, body):
        spent = SimpleNamespace(status=status, content=SimpleNamespace(read=AsyncMock(return_value=body)))
        ok = SimpleNamespace(status=200)
        request = AsyncMock(side_effect=[spent, ok, ok])
        sleep = AsyncMock()
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)
        client = NeMoGymAsyncOpenAI(api_key=["first", "second"], base_url="https://example.com/v1", max_num_tries=1)

        assert await client._request(method="POST", url="https://example.com/v1/responses") is ok
        assert await client._request(method="POST", url="https://example.com/v1/responses") is ok

        sent = [call.kwargs["headers"]["Authorization"] for call in request.await_args_list]
        assert sent == ["Bearer first", "Bearer second", "Bearer second"]
        sleep.assert_not_awaited()

    async def test_the_client_trips_once_every_key_is_spent(self, monkeypatch):
        spent = SimpleNamespace(
            status=429, content=SimpleNamespace(read=AsyncMock(return_value=b'{"error":{"code":"budget_exceeded"}}'))
        )
        request = AsyncMock(return_value=spent)
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", AsyncMock())
        client = NeMoGymAsyncOpenAI(api_key=["k0", "k1", "k2"], base_url="https://example.com/v1")

        with pytest.raises(PermanentEndpointError):
            await client._request(method="POST", url="https://example.com/v1/responses")
        with pytest.raises(PermanentEndpointError):
            await client._request(method="POST", url="https://example.com/v1/responses")

        sent = [call.kwargs["headers"]["Authorization"] for call in request.await_args_list]
        assert sent == ["Bearer k0", "Bearer k1", "Bearer k2"]

    async def test_a_request_that_failed_on_a_retired_key_resends_without_skipping_a_key(self, monkeypatch):
        import asyncio

        spent = SimpleNamespace(
            status=429, content=SimpleNamespace(read=AsyncMock(return_value=b'{"error":{"code":"budget_exceeded"}}'))
        )
        ok = SimpleNamespace(status=200)
        both_sent = asyncio.Event()
        sent: list[str] = []

        async def fake_request(**kwargs):
            sent.append(kwargs["headers"]["Authorization"])
            if len(sent) == 2:
                both_sent.set()
            await both_sent.wait()
            return spent if kwargs["headers"]["Authorization"] == "Bearer k0" else ok

        monkeypatch.setattr("nemo_gym.client.openai_client.request", fake_request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", AsyncMock())
        client = NeMoGymAsyncOpenAI(api_key=["k0", "k1", "k2"], base_url="https://example.com/v1")

        results = await asyncio.gather(
            client._request(method="POST", url="https://example.com/v1/responses"),
            client._request(method="POST", url="https://example.com/v1/responses"),
        )

        assert results == [ok, ok]
        assert sent == ["Bearer k0", "Bearer k0", "Bearer k1", "Bearer k1"]
        assert client.current_api_key == "k1"

    async def test_in_flight_retry_stops_after_sibling_trips(self, monkeypatch):
        import asyncio

        rate_limited = SimpleNamespace(
            status=429,
            content=SimpleNamespace(read=AsyncMock(return_value=b'{"error":"rate_limit_exceeded"}')),
        )
        spent = SimpleNamespace(
            status=429,
            content=SimpleNamespace(read=AsyncMock(return_value=b'{"error":{"code":"budget_exceeded"}}')),
        )
        gate = asyncio.Event()
        calls = 0

        async def fake_request(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return rate_limited
            return spent

        async def fake_sleep(_delay):
            await gate.wait()

        monkeypatch.setattr("nemo_gym.client.openai_client.request", fake_request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", fake_sleep)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")

        first = asyncio.create_task(client._request_with_retry(url="https://example.com/v1/responses"))
        await asyncio.sleep(0)
        with pytest.raises(PermanentEndpointError):
            await client._request_with_retry(url="https://example.com/v1/responses")
        gate.set()
        with pytest.raises(PermanentEndpointError):
            await first
        assert calls == 2

    async def test_create_chat_completion_surfaces_permanent_error_status(self, monkeypatch):
        body = b'{"error":{"code":"budget_exceeded"}}'
        response = SimpleNamespace(status=429, content=SimpleNamespace(read=AsyncMock(return_value=body)))
        monkeypatch.setattr("nemo_gym.client.openai_client.request", AsyncMock(return_value=response))
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", AsyncMock())
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")

        with pytest.raises(PermanentEndpointError) as exc_info:
            await client.create_chat_completion(model="judge", messages=[])

        assert isinstance(exc_info.value, ClientResponseError)
        assert exc_info.value.status == 429
        assert exc_info.value.response_content == body


def _busy(status: int = 429, retry_after: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        status=status,
        headers={"Retry-After": retry_after} if retry_after is not None else {},
        content=SimpleNamespace(read=AsyncMock(return_value=b'{"error":"rate_limit_exceeded"}')),
    )


def _sleep_on_a_fake_clock(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """A mocked retry sleep whose waits advance a fake clock, so the elapsed-time budget sees them as real time."""
    now = [0.0]

    async def advance(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr("nemo_gym.client.openai_client.monotonic", lambda: now[0])
    return AsyncMock(side_effect=advance)


class TestProviderBackoff:
    """How the client waits on a provider that is busy: growing jittered waits, Retry-After, a time budget."""

    def test_waits_are_jittered_across_the_whole_window(self, monkeypatch: pytest.MonkeyPatch) -> None:
        windows = []
        monkeypatch.setattr(
            "nemo_gym.client.openai_client.random.uniform", lambda low, high: windows.append((low, high)) or low
        )
        assert openai_client_module._retry_wait_seconds(3, _busy()) == 0.0
        assert windows == [(0, 4.0)]

    @pytest.mark.parametrize(
        ("retry_after", "expected"), [("7", 7.0), ("0.5", 0.5), ("3600", 60.0), ("soon", 1.0), ("0", 1.0), ("-5", 1.0)]
    )
    def test_retry_after_seconds_is_honoured_within_the_cap(self, retry_after: str, expected: float) -> None:
        assert openai_client_module._retry_wait_seconds(1, _busy(retry_after=retry_after)) == expected

    def test_retry_after_date_is_honoured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from datetime import datetime, timezone

        class _Now(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 10, 19, 12, 0, 0, tzinfo=timezone.utc)

        monkeypatch.setattr("nemo_gym.client.openai_client.datetime", _Now)
        for retry_after in ("Mon, 19 Oct 2026 12:00:20 GMT", "Mon, 19 Oct 2026 12:00:20 -0000"):
            assert openai_client_module._retry_wait_seconds(1, _busy(retry_after=retry_after)) == 20.0

    @pytest.mark.parametrize("status", [429, 503])
    async def test_a_busy_provider_is_waited_out_until_the_budget_is_spent(
        self, monkeypatch: pytest.MonkeyPatch, status: int
    ) -> None:
        request = AsyncMock(return_value=_busy(status))
        sleep = _sleep_on_a_fake_clock(monkeypatch)
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)

        async def raise_status(response, content=None):
            raise RuntimeError("still busy")

        monkeypatch.setattr("nemo_gym.client.openai_client.raise_for_status", raise_status)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1", max_rate_limit_wait_seconds=200)

        with pytest.raises(RuntimeError, match="still busy"):
            await client._request_with_retry(url="https://example.com/v1/responses")

        # 1 + 2 + 4 + ... + 64 would pass 200 s, so the 8th answer is the last: 1+2+4+8+16+32+60+60 = 183 s.
        assert [c.args[0] for c in sleep.await_args_list] == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]
        assert request.await_count == 9

    @pytest.mark.parametrize("tries", [7, 1025, 100000])
    def test_the_backoff_window_stays_capped_for_any_attempt(
        self, monkeypatch: pytest.MonkeyPatch, tries: int
    ) -> None:
        windows = []
        monkeypatch.setattr(
            "nemo_gym.client.openai_client.random.uniform", lambda low, high: windows.append((low, high)) or low
        )
        openai_client_module._retry_wait_seconds(tries, _busy())
        assert windows == [(0, 60.0)]

    async def test_an_internal_client_stops_waiting_out_a_busy_server_when_its_budget_is_spent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The mocked sleep advances a fake clock, as a real one would. The provider has a request ceiling, so a loop
        # that no longer ends fails here at once instead of spinning (mocked awaits never yield to a timeout).
        now = [0.0]

        async def sleep(seconds: float) -> None:
            now[0] += seconds

        async def busy_server(**kwargs):
            assert request.await_count < 50, "retried past the budget"
            return _busy(429, retry_after="1")

        request = AsyncMock(side_effect=busy_server)
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)
        monkeypatch.setattr("nemo_gym.client.openai_client.monotonic", lambda: now[0])
        monkeypatch.setattr(
            "nemo_gym.client.openai_client.raise_for_status", AsyncMock(side_effect=RuntimeError("still busy"))
        )
        client = NeMoGymAsyncOpenAI(
            api_key="abc", base_url="http://127.0.0.1:8000/v1", internal=True, max_rate_limit_wait_seconds=3
        )

        with pytest.raises(RuntimeError, match="still busy"):
            await client._request_with_retry(url="http://127.0.0.1:8000/v1/responses")
        assert request.await_count == 4

    @pytest.mark.parametrize("status", [429, 503])
    async def test_a_positive_budget_ends_the_request_before_max_http_attempts_does(
        self, monkeypatch: pytest.MonkeyPatch, status: int
    ) -> None:
        request = AsyncMock(return_value=_busy(status, retry_after="1"))
        sleep = _sleep_on_a_fake_clock(monkeypatch)
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)

        async def raise_status(response, content=None):
            raise RuntimeError("still busy")

        monkeypatch.setattr("nemo_gym.client.openai_client.raise_for_status", raise_status)
        client = NeMoGymAsyncOpenAI(
            api_key="abc", base_url="https://example.com/v1", max_http_attempts=36, max_rate_limit_wait_seconds=2
        )

        with pytest.raises(RuntimeError, match="still busy"):
            await client._request_with_retry(url="https://example.com/v1/responses")

        assert [c.args[0] for c in sleep.await_args_list] == [1.0, 1.0]
        assert request.await_count == 3

    async def test_a_zero_budget_keeps_busy_answers_on_the_attempt_count(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        request = AsyncMock(return_value=_busy(503))
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", AsyncMock())
        monkeypatch.setattr("nemo_gym.client.openai_client.random.uniform", lambda low, high: 0.0)

        async def raise_status(response, content=None):
            raise RuntimeError("still busy")

        monkeypatch.setattr("nemo_gym.client.openai_client.raise_for_status", raise_status)
        client = NeMoGymAsyncOpenAI(
            api_key="abc", base_url="https://example.com/v1", max_http_attempts=3, max_rate_limit_wait_seconds=0
        )

        with pytest.raises(RuntimeError, match="still busy"):
            await client._request_with_retry(url="https://example.com/v1/responses")

        assert request.await_count == 3

    async def test_a_429_with_retry_after_waits_that_long_then_succeeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        success = SimpleNamespace(status=200)
        request = AsyncMock(side_effect=[_busy(retry_after="3"), success])
        sleep = AsyncMock()
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")

        assert await client._request_with_retry(url="https://example.com/v1/responses") is success
        sleep.assert_awaited_once_with(3.0)

    async def test_status_retries_of_one_call_share_one_connection_retry_window(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        success = SimpleNamespace(status=200)
        request = AsyncMock(side_effect=[_busy(retry_after="1"), success, success])
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", AsyncMock())
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1", connection_retry_timeout_s=30.0)

        assert await client._request(method="POST", url="https://example.com/v1/responses") is success
        assert await client._request(method="POST", url="https://example.com/v1/responses") is success

        windows = [c.kwargs["_connection_retry_window"] for c in request.await_args_list]
        assert isinstance(windows[0], ConnectionRetryWindow) and windows[0].timeout_s == 30.0
        # The 503 retry keeps the call's window; the next call gets its own.
        assert windows[0] is windows[1]
        assert windows[2] is not windows[0]

    async def test_an_answer_after_a_connection_error_keeps_the_full_status_wait(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        success = MagicMock(ok=True, status=200)
        transport = MagicMock()
        transport.request = AsyncMock(
            side_effect=[ClientOSError(111, "refused"), _busy(status=503, retry_after="60"), success]
        )
        sleep = AsyncMock()
        monkeypatch.setattr("nemo_gym.client.http_client.get_global_aiohttp_client", lambda: transport)
        monkeypatch.setattr("nemo_gym.client.http_client.asyncio.sleep", AsyncMock())
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)
        client = NeMoGymAsyncOpenAI(
            api_key="abc",
            base_url="https://example.com/v1",
            request_timeout_seconds=30,
            max_rate_limit_wait_seconds=0,
            connection_retry_timeout_s=1.0,
        )

        # The 503 shows the server is reachable: its Retry-After is honored in full, and the retry is not
        # reported as the earlier "refused".
        assert await client._request(method="POST", url="https://example.com/v1/responses") is success
        sleep.assert_awaited_once_with(60.0)
        assert transport.request.await_count == 3

    async def test_an_unopened_window_keeps_the_full_status_wait(self, monkeypatch: pytest.MonkeyPatch) -> None:
        success = SimpleNamespace(status=200)
        request = AsyncMock(side_effect=[_busy(status=503, retry_after="60"), success])
        sleep = AsyncMock()
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", sleep)
        client = NeMoGymAsyncOpenAI(
            api_key="abc",
            base_url="https://example.com/v1",
            max_rate_limit_wait_seconds=0,
            connection_retry_timeout_s=1.0,
        )

        assert await client._request(method="POST", url="https://example.com/v1/responses") is success
        sleep.assert_awaited_once_with(60.0)

    async def test_no_connection_retry_window_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        request = AsyncMock(return_value=SimpleNamespace(status=200))
        monkeypatch.setattr("nemo_gym.client.openai_client.request", request)
        client = NeMoGymAsyncOpenAI(api_key="abc", base_url="https://example.com/v1")

        await client._request(method="POST", url="https://example.com/v1/responses")
        assert "_connection_retry_window" not in request.await_args.kwargs


class TestExhaustedAttemptCause:
    """The final HTTP error of exhausted retries is caused by the last attempt's observed failure."""

    @pytest.mark.parametrize("error_type", [ClientOSError, TimeoutError])
    async def test_error_body_read_without_failure_evidence_preserves_the_transport_error(self, error_type) -> None:
        error = error_type("response body was interrupted")
        read = AsyncMock(side_effect=error)
        response = SimpleNamespace(headers={}, content=SimpleNamespace(read=read))

        with pytest.raises(error_type) as raised:
            await openai_client_module._read_error_body(response, None)

        assert raised.value is error
        assert raised.value.__cause__ is None
        read.assert_awaited_once_with()

    @staticmethod
    def _http_error() -> ClientResponseError:
        return ClientResponseError(SimpleNamespace(real_url="http://model"), (), status=503, message="unavailable")

    async def test_the_last_attempt_becomes_the_explicit_cause(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from nemo_gym.client import openai_client as openai_utils
        from nemo_gym.core.failure_records import FailureBoundary
        from nemo_gym.core.typed_exceptions import NgFailureEvent

        error = self._http_error()
        monkeypatch.setattr(openai_utils, "raise_for_status", AsyncMock(side_effect=error))
        last = NgFailureEvent(
            boundary=FailureBoundary.MODEL,
            failure_kind="model_request_error",
            failure_reason="HTTP 503 from the model server",
            operation="model.request",
            http_status=503,
        )

        with pytest.raises(ClientResponseError) as raised:
            await openai_utils._raise_exhausted(SimpleNamespace(), b"", last)
        assert raised.value is error and error.__cause__ is last

    async def test_a_cause_already_set_is_kept(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from nemo_gym.client import openai_client as openai_utils

        error = self._http_error()
        rebuilt = RuntimeError("rebuilt remote failure")
        error.__cause__ = rebuilt
        monkeypatch.setattr(openai_utils, "raise_for_status", AsyncMock(side_effect=error))

        with pytest.raises(ClientResponseError) as raised:
            await openai_utils._raise_exhausted(SimpleNamespace(), b"", None)
        assert raised.value.__cause__ is rebuilt


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"[]", id="json-array"),
        pytest.param(b'"quota"', id="json-string"),
        pytest.param(b'{"error": 42}', id="error-neither-text-nor-object"),
        pytest.param(b"not json", id="not-json"),
    ],
)
def test_an_error_body_without_an_error_object_has_no_codes(body: bytes) -> None:
    from nemo_gym.client.openai_client import _parsed_error_codes

    # No code means no quota or auth classification: the caller keeps its ordinary retry handling.
    assert _parsed_error_codes(body) == []


@pytest.mark.parametrize(
    ("status", "body"),
    [
        pytest.param(401, b'{"error":{"code":"invalid_api_key"}}', id="permanent-auth"),
        pytest.param(429, b'{"error":{"code":"insufficient_quota"}}', id="permanent-quota"),
    ],
)
async def test_a_forwarded_permanent_failure_is_the_cause_of_only_the_call_it_ended(
    status: int, body: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over real HTTP: a Gym model server's forwarded failure causes the call it ended; later tripped calls send
    nothing and carry no cause."""
    import socket

    from aiohttp import web

    from nemo_gym.client.openai_client import NeMoGymAsyncOpenAI, PermanentEndpointError
    from nemo_gym.core.failure_records import FailureBoundary
    from nemo_gym.core.failure_transport import FailureHeader
    from nemo_gym.core.typed_exceptions import NgFailureEvent, failure_report_for

    remote = NgFailureEvent(
        boundary=FailureBoundary.MODEL,
        failure_kind="model_request_error",
        failure_reason=f"HTTP {status} from the model server",
        operation="model_request",
        http_status=status,
    )
    headers = FailureHeader.encode(failure_report_for(remote))
    hits = 0

    async def handler(request: web.Request) -> web.Response:
        nonlocal hits
        hits += 1
        await request.read()
        return web.Response(status=status, body=body, headers=headers, content_type="application/json")

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    await web.TCPSite(runner, "127.0.0.1", port).start()
    import aiohttp

    import nemo_gym.client.http_client

    session = aiohttp.ClientSession()  # a real HTTP client owned by this test's event loop
    monkeypatch.setattr(nemo_gym.client.http_client, "get_global_aiohttp_client", lambda: session)
    try:
        client = NeMoGymAsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="k", max_rate_limit_wait_seconds=0)
        call = dict(model="m", messages=[{"role": "user", "content": "hi"}])
        with pytest.raises(PermanentEndpointError) as first:
            await client.create_chat_completion(**call)
        assert hits == 1
        cause = first.value.__cause__
        assert isinstance(cause, NgFailureEvent) and cause.event_id == remote.event_id
        assert failure_report_for(first.value).failure_id == remote.event_id
        assert first.value.status == status and first.value.response_content == body

        with pytest.raises(PermanentEndpointError) as later:
            await client.create_chat_completion(**call)
        assert hits == 1 and later.value.__cause__ is None
    finally:
        await session.close()
        await runner.cleanup()


def test_with_reported_cost_copies_a_header_only_cost_into_the_usage() -> None:
    from nemo_gym.client.openai_client import with_reported_cost

    body = {"id": "c", "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
    priced = with_reported_cost(body, {"X-LiteLLM-Response-Cost": "0.25"})
    assert priced["usage"] == {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.25}
    assert "cost" not in body["usage"]
    # The body's own cost wins, and a header that is no cost changes nothing.
    reported = {"usage": {"prompt_tokens": 10, "cost": 0.1}}
    assert with_reported_cost(reported, {"x-litellm-response-cost": "0.25"}) is reported
    for headers in (None, {}, {"x-litellm-response-cost": "n/a"}, {"x-litellm-response-cost": "-1"}):
        assert with_reported_cost(body, headers) is body
    # Nowhere to put it: a body without usage is returned as it came.
    assert with_reported_cost({"id": "c"}, {"x-litellm-response-cost": "0.25"}) == {"id": "c"}


async def test_a_cost_the_provider_reports_only_in_a_header_reaches_the_chat_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over real HTTP: the caller of a Gym model server never sees the provider's headers, so the client
    carries a header-only cost in the body it returns."""
    import socket

    import aiohttp
    from aiohttp import web

    import nemo_gym.client.http_client
    from nemo_gym.client.openai_client import NeMoGymAsyncOpenAI

    completion = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }

    async def handler(request: web.Request) -> web.Response:
        await request.read()
        return web.json_response(completion, headers={"x-litellm-response-cost": "0.25"})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    await web.TCPSite(runner, "127.0.0.1", port).start()
    session = aiohttp.ClientSession()  # a real HTTP client owned by this test's event loop
    monkeypatch.setattr(nemo_gym.client.http_client, "get_global_aiohttp_client", lambda: session)
    try:
        client = NeMoGymAsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="k")
        body = await client.create_chat_completion(model="m", messages=[{"role": "user", "content": "hi"}])
        assert body["usage"] == {**completion["usage"], "cost": 0.25}
    finally:
        await session.close()
        await runner.cleanup()


def test_log_api_cost_appends_cost_headers_and_usage(tmp_path, monkeypatch) -> None:
    from nemo_gym.client.openai_client import API_COST_LOG_ENV_VAR_NAME, log_api_cost

    path = tmp_path / "cost.jsonl"
    log_api_cost("/responses", {"model": "m"}, {}, {"usage": {}})  # unset: nothing written
    assert not path.exists()
    monkeypatch.setenv(API_COST_LOG_ENV_VAR_NAME, str(path))
    headers = {
        "X-LiteLLM-Response-Cost": "0.0123",
        "x-litellm-response-cost-input": "0.01",
        "Authorization": "Bearer k",
    }
    usage = {"input_tokens": 10, "input_tokens_details": {"cached_tokens": 8}, "output_tokens": 3}
    log_api_cost(
        "/responses",
        {"model": "m", "prompt_cache_key": "conv-1", "input": "secret prompt"},
        headers,
        {"usage": usage, "output": ["secret answer"]},
    )
    log_api_cost("/chat/completions", {"model": "m"}, None, None)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[0]["cost"] == {"x-litellm-response-cost": "0.0123", "x-litellm-response-cost-input": "0.01"}
    assert lines[0]["usage"] == usage and lines[0]["prompt_cache_key"] == "conv-1"
    assert "secret" not in path.read_text() and "Bearer" not in path.read_text()
    assert lines[1]["usage"] is None and lines[1]["cost"] == {}


def test_log_api_cost_never_raises(tmp_path, monkeypatch) -> None:
    from nemo_gym.client.openai_client import API_COST_LOG_ENV_VAR_NAME, log_api_cost

    monkeypatch.setenv(API_COST_LOG_ENV_VAR_NAME, str(tmp_path / "missing-dir" / "cost.jsonl"))
    log_api_cost("/responses", {"model": "m"}, {}, {"usage": {}})


async def test_alog_api_cost_writes_in_a_worker_thread_only_when_enabled(tmp_path, monkeypatch) -> None:
    import threading

    from nemo_gym.client import openai_client
    from nemo_gym.client.openai_client import API_COST_LOG_ENV_VAR_NAME, alog_api_cost

    threads = []
    real = openai_client.log_api_cost
    monkeypatch.setattr(
        openai_client, "log_api_cost", lambda *args: threads.append(threading.current_thread()) or real(*args)
    )
    await alog_api_cost("/responses", {"model": "m"}, {}, {"usage": {}})
    assert threads == []  # off: no thread hop at all
    monkeypatch.setenv(API_COST_LOG_ENV_VAR_NAME, str(tmp_path / "cost.jsonl"))
    await alog_api_cost("/responses", {"model": "m"}, {}, {"usage": {}})
    assert len(threads) == 1 and threads[0] is not threading.main_thread()
    assert json.loads((tmp_path / "cost.jsonl").read_text())["model"] == "m"


def _sse(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload).encode() + b"\r\n\r\n"


def _chunk(delta: dict, finish_reason: str | None = None) -> bytes:
    choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    return _sse({"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [choice]})


@asynccontextmanager
async def _chat_stream_server(
    monkeypatch: pytest.MonkeyPatch, writes: list[bytes], json_reply: dict | None = None, *, hold_open: bool = False
):
    """A real endpoint that answers /chat/completions with ``writes`` as an SSE body (or ``json_reply`` as a plain
    JSON body); yields a client and the body the client sent. With ``hold_open``, the SSE body stays open after
    ``writes`` until the block exits."""
    sent = {}
    released = asyncio.Event()

    async def handler(request: web.Request) -> web.StreamResponse:
        sent.update(await request.json())
        if json_reply is not None:
            return web.json_response(json_reply)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for data in writes:
            await response.write(data)
        if hold_open:
            await released.wait()
        return response

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    async with TestServer(app) as server, ClientSession() as session:
        monkeypatch.setattr(http_client, "get_global_aiohttp_client", lambda: session)
        try:
            yield NeMoGymAsyncOpenAI(base_url=str(server.make_url("/v1")), api_key="k"), sent
        finally:
            released.set()


async def test_create_chat_completion_stream_assembles_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    """A streamed call returns the reply a non-streaming call would, from pieces split across chunks and writes."""
    tool_call = _chunk({"tool_calls": [{"index": 0, "id": "t1", "type": "function", "function": {"name": "f"}}]})
    writes = [
        _chunk({"role": "assistant", "content": ""}),
        _chunk({"reasoning_content": "Let me "}),
        _chunk({"reasoning_content": "think."}),
        _chunk({"content": "Calling f"}),
        tool_call[:30],  # an event split across two writes
        tool_call[30:],
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"a": '}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}),
        _chunk({}, "tool_calls"),
        _sse(
            {"id": "c1", "created": 1, "model": "m", "choices": [], "usage": {"prompt_tokens": 3, "total_tokens": 9}}
        ),
        b"data: [DONE]\n\n",
    ]
    async with _chat_stream_server(monkeypatch, writes) as (client, sent):
        reply = await client.create_chat_completion(_stream=True, model="m", messages=[])

    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    assert reply == {
        "id": "c1",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "usage": {"prompt_tokens": 3, "total_tokens": 9},
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "reasoning_content": "Let me think.",
                    "content": "Calling f",
                    "tool_calls": [
                        {"id": "t1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}
                    ],
                },
            }
        ],
    }


@pytest.mark.parametrize(
    "tail",
    [
        pytest.param([_sse({"error": {"message": "upstream disconnected"}}), b"data: [DONE]\n\n"], id="error-event"),
        pytest.param([], id="ends-without-done"),
    ],
)
async def test_create_chat_completion_stream_failure_is_body_failure(
    monkeypatch: pytest.MonkeyPatch, tail: list[bytes]
) -> None:
    """A stream that fails after the 200 status is the attempt's body failure, never a partial reply."""
    async with _chat_stream_server(monkeypatch, [_chunk({"content": "Partial"}), *tail]) as (client, _):
        with pytest.raises(ClientPayloadError) as caught:
            await client.create_chat_completion(_stream=True, model="m", messages=[])

    assert isinstance(caught.value.__cause__, NgFailureEvent)


async def test_create_chat_completion_stream_falls_back_to_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """An endpoint that answers a stream request with plain JSON gets the reply a non-streaming call gets."""
    reply = {
        "id": "c1",
        "object": "chat.completion",
        "created": 1,
        "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
        "usage": {"prompt_tokens": 3, "total_tokens": 4},
    }
    async with _chat_stream_server(monkeypatch, [], json_reply=reply) as (client, sent):
        assert await client.create_chat_completion(_stream=True, model="m", messages=[]) == reply
    assert sent["stream"] is True


@pytest.mark.parametrize(
    "writes",
    [
        pytest.param([_chunk({"content": "x"}, "stop")], id="no-done"),
        pytest.param([b"data: [DONE]\n\n"], id="no-choices"),
        pytest.param([_chunk({"content": "x"}), b"data: [DONE]\n\n"], id="no-finish-reason"),
    ],
)
async def test_create_chat_completion_stream_incomplete_is_body_failure(
    monkeypatch: pytest.MonkeyPatch, writes: list[bytes]
) -> None:
    """Each completeness check fails the read on its own: [DONE], at least one choice, a finish_reason each."""
    async with _chat_stream_server(monkeypatch, writes) as (client, _):
        with pytest.raises(ClientPayloadError) as caught:
            await client.create_chat_completion(_stream=True, model="m", messages=[])

    assert isinstance(caught.value.__cause__, NgFailureEvent)


async def test_create_chat_completion_stream_error_after_finished_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    """An error event fails the read even when every choice already has a finish_reason."""
    writes = [_chunk({"content": "x"}, "stop"), _sse({"error": {"message": "boom"}}), b"data: [DONE]\n\n"]
    async with _chat_stream_server(monkeypatch, writes) as (client, _):
        with pytest.raises(ClientPayloadError) as caught:
            await client.create_chat_completion(_stream=True, model="m", messages=[])

    assert isinstance(caught.value.__cause__, NgFailureEvent)


@pytest.mark.parametrize(
    "writes",
    [
        pytest.param([b"data: ping\n\n"], id="not-json"),
        pytest.param([b'data: "keepalive"\n\n'], id="not-an-object"),
    ],
)
async def test_create_chat_completion_stream_bad_event_is_body_failure(
    monkeypatch: pytest.MonkeyPatch, writes: list[bytes]
) -> None:
    """A data event that is not a JSON object is the attempt's body failure, not an unrecorded parse error."""
    async with _chat_stream_server(monkeypatch, writes) as (client, _):
        with pytest.raises(ClientPayloadError) as caught:
            await client.create_chat_completion(_stream=True, model="m", messages=[])

    assert isinstance(caught.value.__cause__, NgFailureEvent)


async def test_create_chat_completion_stream_reasoning_only_reply_has_null_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reply that is only reasoning still carries content: null, as a non-streamed reply does."""
    writes = [_chunk({"reasoning_content": "still thinking"}), _chunk({}, "length"), b"data: [DONE]\n\n"]
    async with _chat_stream_server(monkeypatch, writes) as (client, _):
        reply = await client.create_chat_completion(_stream=True, model="m", messages=[])

    assert reply["choices"][0]["message"] == {
        "role": "assistant",
        "content": None,
        "reasoning_content": "still thinking",
    }


async def test_create_chat_completion_stream_orders_choices_and_tool_calls_by_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Choices and tool calls assemble in index order however the chunks interleave; logprobs join in read order."""

    def chunk(index: int, delta: dict, finish_reason: str | None = None) -> bytes:
        return _sse(
            {
                "id": "c1",
                "created": 1,
                "model": "m",
                "choices": [{"index": index, "delta": delta, "finish_reason": finish_reason}],
            }
        )

    def logprobs(index: int, token: str) -> bytes:
        return _sse(
            {
                "id": "c1",
                "created": 1,
                "model": "m",
                "choices": [{"index": index, "delta": {}, "logprobs": {"content": [{"token": token}]}}],
            }
        )

    writes = [
        chunk(1, {"content": "B"}),
        chunk(0, {"content": "A"}),
        logprobs(1, "b"),
        logprobs(0, "a"),
        chunk(
            1,
            {
                "tool_calls": [
                    {"index": 1, "id": "tB", "type": "function", "function": {"name": "g", "arguments": "2"}}
                ]
            },
        ),
        chunk(
            1,
            {
                "tool_calls": [
                    {"index": 0, "id": "tA", "type": "function", "function": {"name": "f", "arguments": "1"}}
                ]
            },
        ),
        chunk(1, {}, "tool_calls"),
        chunk(0, {}, "stop"),
        b"data: [DONE]\n\n",
    ]
    async with _chat_stream_server(monkeypatch, writes) as (client, _):
        reply = await client.create_chat_completion(_stream=True, model="m", messages=[])

    assert reply["choices"] == [
        {
            "index": 0,
            "finish_reason": "stop",
            "logprobs": {"content": [{"token": "a"}]},
            "message": {"role": "assistant", "content": "A"},
        },
        {
            "index": 1,
            "finish_reason": "tool_calls",
            "logprobs": {"content": [{"token": "b"}]},
            "message": {
                "role": "assistant",
                "content": "B",
                "tool_calls": [
                    {"id": "tA", "type": "function", "function": {"name": "f", "arguments": "1"}},
                    {"id": "tB", "type": "function", "function": {"name": "g", "arguments": "2"}},
                ],
            },
        },
    ]


@pytest.mark.parametrize(
    "tail, fails",
    [
        pytest.param([_chunk({}, "stop"), b"data: [DONE]\n\n"], False, id="success"),
        pytest.param([_sse({"error": {"message": "boom"}})], True, id="failure"),
    ],
)
async def test_create_chat_completion_stream_closes_the_response(
    monkeypatch: pytest.MonkeyPatch, tail: list[bytes], fails: bool
) -> None:
    """The stream reader closes the response on success and on failure: a half-read stream is dropped at
    once, not left for the garbage collector to return to the pool."""
    closes = []
    real_close = ClientResponse.close
    monkeypatch.setattr(ClientResponse, "close", lambda self: closes.append(self) or real_close(self))

    async with _chat_stream_server(monkeypatch, [_chunk({"content": "Partial"}), *tail]) as (client, _):
        with pytest.raises(ClientPayloadError) if fails else nullcontext():
            await client.create_chat_completion(_stream=True, model="m", messages=[])

    assert len(closes) == 1


async def test_create_chat_completion_stream_returns_at_done(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reply is complete at [DONE]: the read returns then, even while the endpoint holds the body open."""
    writes = [_chunk({"content": "x"}, "stop"), b"data: [DONE]\n\n"]
    async with _chat_stream_server(monkeypatch, writes, hold_open=True) as (client, _):
        reply = await asyncio.wait_for(client.create_chat_completion(_stream=True, model="m", messages=[]), 5)

    assert reply["choices"][0]["message"] == {"role": "assistant", "content": "x"}


async def test_create_chat_completion_stream_joins_a_split_function_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """A function name sent in pieces is joined, as its arguments are."""
    writes = [
        _chunk({"tool_calls": [{"index": 0, "id": "t1", "type": "function", "function": {"name": "get_"}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"name": "weather", "arguments": "{}"}}]}),
        _chunk({}, "tool_calls"),
        b"data: [DONE]\n\n",
    ]
    async with _chat_stream_server(monkeypatch, writes) as (client, _):
        reply = await client.create_chat_completion(_stream=True, model="m", messages=[])

    assert reply["choices"][0]["message"]["tool_calls"] == [
        {"id": "t1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
    ]
