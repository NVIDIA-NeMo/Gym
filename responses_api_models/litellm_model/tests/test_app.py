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
import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import ClientResponseError
from fastapi.testclient import TestClient

from nemo_gym.client import NeMoGymAsyncOpenAI, ServerClient
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.trajectory import extract_cache_write_tokens
from responses_api_models.litellm_model.app import (
    LiteLLMModelServer,
    LiteLLMModelServerConfig,
    _normalize_to_response,
)


# -- Fixtures / helpers -------------------------------------------------------

NATIVE_RESPONSE = {
    "id": "resp_abc123",
    "created_at": 1700000000.0,
    "model": "openai/openai/gpt-5.4",
    "object": "response",
    "output": [
        {
            "id": "msg_abc123",
            "content": [{"annotations": [], "text": "Hello!", "type": "output_text"}],
            "role": "assistant",
            "status": "completed",
            "type": "message",
        }
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}

CHAT_COMPLETION_RESPONSE = {
    "id": "chatcmpl-xyz789",
    "choices": [
        {
            "finish_reason": "stop",
            "index": 0,
            "message": {"content": "Hi from Opus!", "role": "assistant"},
        }
    ],
    "created": 1700000000,
    "model": "azure/anthropic/claude-opus-4-6",
    "object": "chat.completion",
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}

HYBRID_RESPONSE = {
    "id": "chatcmpl-hybrid456",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "azure/anthropic/claude-opus-4-6",
    "output": [
        {
            "id": "msg_hybrid",
            "content": [{"annotations": [], "text": "Hybrid text!", "type": "output_text"}],
            "role": "assistant",
            "status": "completed",
            "type": "message",
        }
    ],
    "usage": {"input_tokens": 8, "output_tokens": 3, "total_tokens": 11},
}

CHAT_COMPLETION_TOOL_CALL_RESPONSE = {
    "id": "chatcmpl-tools123",
    "choices": [
        {
            "finish_reason": "tool_calls",
            "index": 0,
            "message": {
                "content": None,
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "type": "function",
                        "function": {
                            "name": "lookup_weather",
                            "arguments": '{"city":"San Francisco"}',
                        },
                    }
                ],
            },
        }
    ],
    "created": 1700000000,
    "model": "azure/anthropic/claude-opus-4-6",
    "object": "chat.completion",
    "usage": {"prompt_tokens": 12, "completion_tokens": 4},
}


def _make_server(max_concurrent_requests=None, **kwargs) -> LiteLLMModelServer:
    config = LiteLLMModelServerConfig(
        host="0.0.0.0",
        port=8081,
        openai_base_url="https://litellm.example.com/v1",
        openai_api_key="dummy_key",  # pragma: allowlist secret
        openai_model="dummy_model",
        max_concurrent_requests=max_concurrent_requests,
        entrypoint="",
        name="",
        **kwargs,
    )
    return LiteLLMModelServer(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))


# -- Unit tests for _normalize_to_response ------------------------------------


class TestNormalizeToResponse:
    def test_native_response_passthrough(self) -> None:
        """Native response format passes through unchanged."""
        data = deepcopy(NATIVE_RESPONSE)
        result = _normalize_to_response(data)
        assert result["object"] == "response"
        assert result["output"][0]["content"][0]["text"] == "Hello!"

    def test_reasoning_effort_none_fix(self) -> None:
        """reasoning.effort = 'none' (string) is normalized to null."""
        data = deepcopy(NATIVE_RESPONSE)
        data["reasoning"] = {"effort": "none"}
        result = _normalize_to_response(data)
        assert result["reasoning"]["effort"] is None
        # Still a native response, not converted
        assert result["object"] == "response"

    def test_reasoning_effort_valid_preserved(self) -> None:
        """Valid reasoning.effort values are not touched."""
        data = deepcopy(NATIVE_RESPONSE)
        data["reasoning"] = {"effort": "high"}
        result = _normalize_to_response(data)
        assert result["reasoning"]["effort"] == "high"

    def test_native_response_null_usage_details_normalized(self) -> None:
        """Native response with null usage details is normalized for NeMoGymResponse."""
        data = deepcopy(NATIVE_RESPONSE)
        data["usage"] = {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "input_tokens_details": None,
            "output_tokens_details": None,
        }
        result = _normalize_to_response(data)
        assert result["usage"]["input_tokens_details"] == {"cached_tokens": None}
        assert result["usage"]["output_tokens_details"] == {"reasoning_tokens": None}
        validated = NeMoGymResponse.model_validate(result)
        assert validated.usage.input_tokens == 10
        assert validated.usage.input_tokens_details.cached_tokens is None
        assert validated.usage.output_tokens_details.reasoning_tokens is None

    @pytest.mark.parametrize(
        "cache_write",
        [
            {"prompt_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 60}},
            {"prompt_tokens_details": {"cached_tokens": 100, "cache_creation_tokens": 60}},
            {"prompt_tokens_details": {"cached_tokens": 100}, "cache_creation_input_tokens": 60},
        ],
        ids=["openai", "litellm", "anthropic"],
    )
    def test_chat_completion_cache_writes_reach_the_response_usage(self, cache_write) -> None:
        data = {
            "object": "chat.completion",
            "id": "c1",
            "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 20, "total_tokens": 320} | cache_write,
        }

        result = _normalize_to_response(data)

        assert result["usage"]["input_tokens_details"] == {"cached_tokens": 100, "cache_write_tokens": 60}

    def test_native_response_cache_writes_reach_the_response_usage(self) -> None:
        data = deepcopy(NATIVE_RESPONSE)
        data["usage"] = {
            "prompt_tokens": 300,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 100, "cache_creation_tokens": 60},
        }

        result = _normalize_to_response(data)

        assert result["usage"]["input_tokens_details"] == {"cached_tokens": 100, "cache_write_tokens": 60}
        assert NeMoGymResponse.model_validate(result).usage.input_tokens_details.cache_write_tokens == 60

    @pytest.mark.parametrize(
        ("usage", "expected"),
        [
            (
                {
                    "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 0},
                    "cache_creation_input_tokens": 60,
                },
                60,
            ),
            ({"input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": "60"}}, None),
            ({"input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 60}}, 60),
            ({"input_tokens_details": {"cached_tokens": 100}}, None),
        ],
        ids=["anthropic wins over a canonical zero", "malformed canonical", "canonical", "none reported"],
    )
    def test_native_response_cache_writes_match_the_model_call_record(self, usage, expected) -> None:
        data = deepcopy(NATIVE_RESPONSE)
        data["usage"] = {"input_tokens": 300, "output_tokens": 20, "total_tokens": 320} | deepcopy(usage)

        result = _normalize_to_response(data)

        details = NeMoGymResponse.model_validate(result).usage.input_tokens_details
        assert (details.cached_tokens, details.cache_write_tokens) == (100, expected)
        # The model-call record of the same payload counts the same writes.
        assert extract_cache_write_tokens(usage) == expected

    def test_hybrid_response_cache_reads_and_writes_reach_the_response_usage(self) -> None:
        data = deepcopy(HYBRID_RESPONSE)
        data["usage"]["input_tokens_details"] = {"cached_tokens": 2, "cache_write_tokens": 3}

        result = _normalize_to_response(data)

        assert result["usage"]["input_tokens_details"] == {"cached_tokens": 2, "cache_write_tokens": 3}

    def test_native_response_reasoning_item_normalized(self) -> None:
        """Native response reasoning item missing summary and with output_text is normalized."""
        data = deepcopy(NATIVE_RESPONSE)
        data["output"] = [
            {
                "type": "reasoning",
                "id": "rs_123",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Reasoning steps", "annotations": []}],
            },
            {
                "type": "message",
                "id": "msg_123",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Answer", "annotations": []}],
            },
        ]
        result = _normalize_to_response(data)
        reasoning_item = result["output"][0]
        assert reasoning_item["summary"] == []
        assert reasoning_item["content"][0]["type"] == "reasoning_text"
        validated = NeMoGymResponse.model_validate(result)
        assert len(validated.output) == 2
        assert validated.output[0].type == "reasoning"
        assert validated.output[0].summary == []
        assert validated.output[0].content[0].type == "reasoning_text"

    def test_native_response_usage_details_preserved(self) -> None:
        """Reported token counts in native response usage details are preserved."""
        data = deepcopy(NATIVE_RESPONSE)
        data["usage"] = {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 3},
        }
        result = _normalize_to_response(data)
        assert result["usage"]["input_tokens_details"]["cached_tokens"] == 4
        assert result["usage"]["output_tokens_details"]["reasoning_tokens"] == 3
        validated = NeMoGymResponse.model_validate(result)
        assert validated.usage.input_tokens_details.cached_tokens == 4
        assert validated.usage.output_tokens_details.reasoning_tokens == 3

    def test_chat_completion_normalization(self) -> None:
        """Standard chat.completion with choices[] is normalized."""
        data = deepcopy(CHAT_COMPLETION_RESPONSE)
        result = _normalize_to_response(data)
        assert result["object"] == "response"
        assert result["output"][0]["content"][0]["text"] == "Hi from Opus!"
        assert result["usage"]["input_tokens"] == 10
        assert result["usage"]["output_tokens"] == 5
        assert result["usage"]["input_tokens_details"]["cached_tokens"] is None
        assert result["usage"]["output_tokens_details"]["reasoning_tokens"] is None

    def test_chat_completion_usage_details_preserved(self) -> None:
        data = deepcopy(CHAT_COMPLETION_RESPONSE)
        data["usage"]["prompt_tokens_details"] = {"cached_tokens": 4}
        data["usage"]["completion_tokens_details"] = {"reasoning_tokens": 2}

        result = _normalize_to_response(data)

        assert result["usage"]["input_tokens_details"]["cached_tokens"] == 4
        assert result["usage"]["output_tokens_details"]["reasoning_tokens"] == 2

    def test_hybrid_format_normalization(self) -> None:
        """chat.completion with output[] (LiteLLM hybrid) is normalized."""
        data = deepcopy(HYBRID_RESPONSE)
        result = _normalize_to_response(data)
        assert result["object"] == "response"
        assert result["output"][0]["content"][0]["text"] == "Hybrid text!"
        assert result["usage"]["input_tokens"] == 8

    def test_chat_completion_empty_content(self) -> None:
        """chat.completion with empty content produces empty text."""
        data = deepcopy(CHAT_COMPLETION_RESPONSE)
        data["choices"][0]["message"]["content"] = None
        result = _normalize_to_response(data)
        assert result["object"] == "response"
        assert result["output"][0]["content"][0]["text"] == ""

    def test_chat_completion_tool_calls_preserved(self) -> None:
        """chat.completion tool calls are converted into Responses API function_call items."""
        data = deepcopy(CHAT_COMPLETION_TOOL_CALL_RESPONSE)
        result = _normalize_to_response(data)
        assert result["object"] == "response"
        assert result["usage"]["total_tokens"] == 16
        assert any(item["type"] == "function_call" for item in result["output"])
        function_call = next(item for item in result["output"] if item["type"] == "function_call")
        assert function_call["call_id"] == "call_123"
        assert function_call["name"] == "lookup_weather"


# -- Shared fixture: mock version check so existing tests don't make real HTTP calls --


def _mock_health_response(payload=None, status: int = 200):
    mock_resp = MagicMock()
    mock_resp.status = status
    mock_resp.ok = status < 400
    mock_resp.headers = {}
    if payload is None:
        payload = {"litellm_version": "1.83.0"}
    mock_resp.json = AsyncMock(return_value=payload)
    return mock_resp


# Header sets observed on a LiteLLM 1.106.2 proxy with a route-scoped virtual key when the model
# rejected the one-token probe with a 400 (model-side BadRequestError). The chat-completion error
# path drops ``x-litellm-version``; the Responses API error path keeps it.
_CHAT_COMPLETIONS_ERROR_HEADERS = {
    "x-litellm-call-id": "0b1c8d3e-aaaa-bbbb-cccc-000000000001",
    "x-litellm-response-cost": "0.0",
    "x-litellm-key-max-budget": "100.0",
    "x-litellm-key-spend": "0.0",
    "x-litellm-timeout": "600.0",
}
_RESPONSES_API_ERROR_HEADERS = {
    "x-litellm-call-id": "0b1c8d3e-aaaa-bbbb-cccc-000000000002",
    "x-litellm-model-id": "0123456789abcdef",
    "x-litellm-version": "1.106.2",
    "x-litellm-response-cost": "0.0",
    "x-litellm-key-max-budget": "100.0",
    "x-litellm-key-spend": "0.0",
    "x-litellm-timeout": "600.0",
}


def _mock_probe_response(version=None, status: int = 200, headers=None):
    mock_resp = MagicMock()
    mock_resp.status = status
    mock_resp.ok = status < 400
    if headers is not None:
        mock_resp.headers = dict(headers)
    else:
        mock_resp.headers = {} if version is None else {"x-litellm-version": version}
    mock_resp.json = AsyncMock(return_value={"object": "response", "output": []})
    return mock_resp


@pytest.fixture
def mock_safe_version():
    with patch("responses_api_models.litellm_model.app.request", return_value=_mock_health_response()):
        yield


# -- Version check tests ------------------------------------------------------


class TestVersionCheck:
    async def test_compromised_version_blocks_startup(self) -> None:
        """Proxy running a known-malware version raises RuntimeError."""
        server = _make_server()
        mock_resp = _mock_health_response({"litellm_version": "1.82.7"})
        with patch("responses_api_models.litellm_model.app.request", return_value=mock_resp):
            with pytest.raises(RuntimeError, match="compromised"):
                await server._check_proxy_version()

    async def test_old_version_blocks_startup(self) -> None:
        """Any proxy older than the minimum safe version is blocked."""
        server = _make_server()
        mock_resp = _mock_health_response({"litellm_version": "1.82.6"})
        with patch("responses_api_models.litellm_model.app.request", return_value=mock_resp):
            with pytest.raises(RuntimeError, match="minimum safe version"):
                await server._check_proxy_version()

    async def test_safe_version_allows_startup(self) -> None:
        """Proxy running a clean version passes without raising."""
        server = _make_server()
        mock_resp = _mock_health_response({"litellm_version": "v1.83.0-stable"})
        with patch("responses_api_models.litellm_model.app.request", return_value=mock_resp) as mock_request:
            await server._check_proxy_version()

        mock_request.assert_awaited_once()
        headers = mock_request.await_args.kwargs["headers"]
        assert headers["Authorization"] == "Bearer dummy_key"
        assert headers["x-litellm-key"] == "dummy_key"

    async def test_missing_version_blocks_startup(self) -> None:
        """A proxy response without version info fails closed."""
        server = _make_server()
        mock_resp = _mock_health_response({})
        with patch("responses_api_models.litellm_model.app.request", return_value=mock_resp):
            with pytest.raises(RuntimeError, match="did not report litellm_version"):
                await server._check_proxy_version()

    async def test_health_auth_error_blocks_startup(self) -> None:
        """Auth failures on the version endpoint fail closed."""
        server = _make_server()
        mock_resp = _mock_health_response({"error": "unauthorized"}, status=401)
        with patch("responses_api_models.litellm_model.app.request", return_value=mock_resp):
            with pytest.raises(RuntimeError, match="Could not verify"):
                await server._check_proxy_version()

    async def test_unreachable_proxy_blocks_startup(self) -> None:
        """Unreachable proxy fails closed within the bounded version-check timeout."""
        server = _make_server()

        async def _hang_request(*args, **kwargs):
            await asyncio.sleep(3600)

        with patch("responses_api_models.litellm_model.app._PROXY_CHECK_TIMEOUT_SECONDS", 0.01):
            with patch("responses_api_models.litellm_model.app.request", new=_hang_request):
                with pytest.raises(RuntimeError, match="Could not verify"):
                    await server._check_proxy_version()

    async def test_forbidden_health_route_falls_back_to_probe_header(self) -> None:
        """A route-scoped key gets 403 on the health route; a one-token POST /v1/responses header is used instead."""
        server = _make_server()
        responses = [_mock_health_response({"detail": "not allowed"}, status=403), _mock_probe_response("1.105.1")]
        with patch("responses_api_models.litellm_model.app.request", side_effect=responses) as mock_request:
            await server._check_proxy_version()

        assert mock_request.await_count == 2
        health_call, probe_call = mock_request.await_args_list
        assert probe_call.args[:2] == ("POST", "https://litellm.example.com/v1/responses")
        assert probe_call.kwargs["headers"] == health_call.kwargs["headers"]
        assert probe_call.kwargs["json"] == {"model": "dummy_model", "input": "ping", "max_output_tokens": 1}

    async def test_probe_error_headers_from_responses_api_keep_the_version(self) -> None:
        """A model-side 400 on POST /v1/responses answers with the real Responses-API error header set.

        Observed on LiteLLM 1.106.2: the Responses API exception path still passes the version, so the
        error response carries ``x-litellm-version`` and the check passes.
        """
        server = _make_server()
        responses = [
            _mock_health_response(status=403),
            _mock_probe_response(status=400, headers=_RESPONSES_API_ERROR_HEADERS),
        ]
        with patch("responses_api_models.litellm_model.app.request", side_effect=responses) as mock_request:
            await server._check_proxy_version()

        assert mock_request.await_count == 2
        assert mock_request.await_args_list[1].args[:2] == ("POST", "https://litellm.example.com/v1/responses")

    async def test_probe_error_headers_from_chat_completions_fail_closed(self) -> None:
        """A model-side 400 carrying only the chat-completions error header set has no version and fails closed.

        Observed on LiteLLM 1.106.2: the chat-completion exception path omits ``x-litellm-version``. This is
        why the probe does not use ``/v1/chat/completions``; if it ever answered this way, startup must block.
        """
        server = _make_server()
        responses = [
            _mock_health_response(status=403),
            _mock_probe_response(status=400, headers=_CHAT_COMPLETIONS_ERROR_HEADERS),
        ]
        with patch("responses_api_models.litellm_model.app.request", side_effect=responses):
            with pytest.raises(RuntimeError, match="no x-litellm-version header"):
                await server._check_proxy_version()

    async def test_forbidden_health_route_old_header_version_blocks_startup(self) -> None:
        """The header fallback enforces the same minimum as the health route."""
        server = _make_server()
        responses = [_mock_health_response(status=403), _mock_probe_response("1.82.9")]
        with patch("responses_api_models.litellm_model.app.request", side_effect=responses):
            with pytest.raises(RuntimeError, match="minimum safe version 1.83.0"):
                await server._check_proxy_version()

    async def test_forbidden_health_route_missing_header_blocks_startup(self) -> None:
        """No x-litellm-version header on the probe response fails closed."""
        server = _make_server()
        responses = [_mock_health_response(status=403), _mock_probe_response()]
        with patch("responses_api_models.litellm_model.app.request", side_effect=responses):
            with pytest.raises(RuntimeError, match="no x-litellm-version header"):
                await server._check_proxy_version()

    async def test_forbidden_health_route_probe_transport_error_blocks_startup(self) -> None:
        """A probe that cannot be delivered fails closed."""
        server = _make_server()
        responses = [_mock_health_response(status=403), OSError("connection reset")]
        with patch("responses_api_models.litellm_model.app.request", side_effect=responses) as mock_request:
            with pytest.raises(RuntimeError, match="Could not verify"):
                await server._check_proxy_version()

        assert mock_request.await_count == 2

    async def test_non_auth_health_error_does_not_fall_back(self) -> None:
        """Only 401/403 trigger the probe fallback; other health failures fail closed immediately."""
        server = _make_server()
        mock_resp = _mock_health_response({"error": "boom"}, status=500)
        with patch("responses_api_models.litellm_model.app.request", return_value=mock_resp) as mock_request:
            with pytest.raises(RuntimeError, match="Could not verify"):
                await server._check_proxy_version()

        mock_request.assert_awaited_once()

    async def test_lifespan_runs_version_check(self) -> None:
        """Startup hook blocks the webserver before serving requests."""
        server = _make_server()
        app = server.setup_webserver()
        mock_resp = _mock_health_response({"litellm_version": "1.82.7"})

        with patch("responses_api_models.litellm_model.app.request", return_value=mock_resp):
            with pytest.raises(RuntimeError, match="compromised"):
                with TestClient(app):
                    pass


# -- Integration tests for the server -----------------------------------------


class TestLiteLLMModelServer:
    @pytest.fixture(autouse=True)
    def _mock_version(self, mock_safe_version):
        pass

    async def test_responses_native_format(self) -> None:
        """Server handles native response format from LiteLLM (e.g. GPT-5.4)."""
        server = _make_server()
        app = server.setup_webserver()

        mock_data = deepcopy(NATIVE_RESPONSE)

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(return_value=mock_data)

        with TestClient(app) as client:
            resp = client.post("/v1/responses", json={"input": "hello"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "response"
        assert body["output"][0]["content"][0]["text"] == "Hello!"

    async def test_responses_chat_completion_format(self) -> None:
        """Server normalizes chat.completion format from LiteLLM (e.g. Opus via Azure)."""
        server = _make_server()
        app = server.setup_webserver()

        mock_data = deepcopy(CHAT_COMPLETION_RESPONSE)

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(return_value=mock_data)

        with TestClient(app) as client:
            resp = client.post("/v1/responses", json={"input": "hello"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "response"
        assert body["output"][0]["content"][0]["text"] == "Hi from Opus!"

    async def test_responses_reasoning_effort_fix(self) -> None:
        """Server fixes reasoning.effort='none' before validation."""
        server = _make_server()
        app = server.setup_webserver()

        mock_data = deepcopy(NATIVE_RESPONSE)
        mock_data["reasoning"] = {"effort": "none"}

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(return_value=mock_data)

        with TestClient(app) as client:
            resp = client.post("/v1/responses", json={"input": "hello"})
        assert resp.status_code == 200

    async def test_chat_completions_passthrough(self) -> None:
        """chat_completions() is inherited from SimpleModelServer and works unchanged."""
        server = _make_server()
        app = server.setup_webserver()

        mock_chat_data = deepcopy(CHAT_COMPLETION_RESPONSE)

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_chat_completion = AsyncMock(return_value=mock_chat_data)

        with TestClient(app) as client:
            resp = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "chat.completion"

    async def test_model_override(self) -> None:
        """Config model name is always used regardless of request body."""
        server = _make_server()
        app = server.setup_webserver()

        mock_data = deepcopy(NATIVE_RESPONSE)
        called_args = {}

        async def mock_create_response(**kwargs):
            nonlocal called_args
            called_args = kwargs
            return mock_data

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(side_effect=mock_create_response)

        with TestClient(app) as client:
            client.post("/v1/responses", json={"input": "hello", "model": "wrong_model"})
        assert called_args.get("model") == "dummy_model"

    async def test_responses_respects_semaphore(self) -> None:
        """responses() retains the parent class concurrency cap."""
        server = _make_server(max_concurrent_requests=2)

        in_flight = 0
        peak = 0

        async def mock_create_response(**kwargs):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return deepcopy(NATIVE_RESPONSE)

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(side_effect=mock_create_response)

        await asyncio.gather(
            *(server.responses(body=NeMoGymResponseCreateParamsNonStreaming(input="hello")) for _ in range(8))
        )
        assert peak == 2

    async def test_responses_applies_the_upstream_retry_policy(self) -> None:
        server = _make_server(
            upstream_max_num_tries=1,
            upstream_retry_policy={"max_attempts": 2, "backoff_initial_seconds": 0},
        )
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(
            side_effect=[TimeoutError("transient provider timeout"), deepcopy(NATIVE_RESPONSE)]
        )

        response = await server.responses(body=NeMoGymResponseCreateParamsNonStreaming(input="hello"))

        assert response.output[0].content[0].text == "Hello!"
        assert server._client.create_response.await_count == 2

    async def test_responses_preserves_original_provider_exception(self) -> None:
        provider_error = ClientResponseError(
            SimpleNamespace(real_url="https://litellm.example.com/v1/responses"),
            (),
            status=400,
            message="bad request",
        )
        provider_error.response_content = b'{"error":{"code":"context_length_exceeded"}}'
        server = _make_server(propagate_upstream_http_status_codes=[400])
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(side_effect=provider_error)

        with pytest.raises(ClientResponseError) as exc_info:
            await server.responses(body=NeMoGymResponseCreateParamsNonStreaming(input="hello"))

        assert exc_info.value is provider_error

    async def test_responses_maps_an_allowed_provider_refusal(self) -> None:
        refusal_body = {"error": {"code": "bio_policy", "message": "Provider declined this request."}}
        provider_error = ClientResponseError(
            SimpleNamespace(real_url="https://litellm.example.com/v1/responses"),
            (),
            status=400,
            message="policy refusal",
        )
        provider_error.response_content = json.dumps(refusal_body).encode()
        server = _make_server(provider_refusal_codes=["bio_policy"])
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(side_effect=provider_error)
        request = NeMoGymResponseCreateParamsNonStreaming(
            input="hello",
            parallel_tool_calls=False,
            tool_choice="required",
            tools=[{"type": "function", "name": "search", "parameters": {"type": "object"}, "strict": False}],
        )

        response = await server.responses(body=request)

        assert response.output[0].content[0].type == "refusal"
        assert response.output[0].content[0].refusal == "Provider declined this request."
        assert response.parallel_tool_calls is False
        assert response.tool_choice == "required"
        assert response.model_dump(exclude_unset=True)["tools"] == request.tools
        assert response.usage is None
        assert response.metrics["provider_http_refusal"]["http_status"] == 400
        assert response.metrics["provider_http_refusal"]["error_code"] == "bio_policy"
        assert json.loads(response.metrics["provider_http_refusal"]["raw_error_body"]) == refusal_body
        server._client.create_response.assert_awaited_once()

    @pytest.mark.parametrize(
        "codes,status,code",
        [
            (frozenset(), 400, "bio_policy"),
            (["bio_policy"], 400, "content_filter"),
            (["bio_policy"], 401, "bio_policy"),
        ],
    )
    async def test_responses_preserves_errors_other_than_an_allowed_refusal(self, codes, status, code) -> None:
        provider_error = ClientResponseError(
            SimpleNamespace(real_url="https://litellm.example.com/v1/responses"),
            (),
            status=status,
            message="provider error",
        )
        provider_error.response_content = json.dumps(
            {"error": {"code": code, "message": "Provider declined this request."}}
        ).encode()
        server = _make_server(provider_refusal_codes=codes)
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(side_effect=provider_error)

        with pytest.raises(ClientResponseError) as exc_info:
            await server.responses(body=NeMoGymResponseCreateParamsNonStreaming(input="hello"))

        assert exc_info.value is provider_error

    @pytest.mark.parametrize("allowed,expected", [([], 500), ([429], 500), ([400], 400)])
    @pytest.mark.parametrize("api", ["responses", "chat/completions"])
    @pytest.mark.parametrize("stream", [False, True])
    def test_http_routes_respect_propagation_policy(self, allowed, expected, api, stream) -> None:
        server = _make_server(propagate_upstream_http_status_codes=allowed)
        error = ClientResponseError(SimpleNamespace(real_url="https://litellm.example/v1"), (), status=400)
        error.response_content = b'{"error":{"code":"context_length_exceeded"}}'
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(side_effect=error)
        server._client.create_chat_completion = AsyncMock(side_effect=error)
        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        body = {"input": "hello"} if api == "responses" else {"messages": [{"role": "user", "content": "hello"}]}
        body["stream"] = stream
        response = TestClient(app).post(f"/v1/{api}", json=body)
        assert response.status_code == expected
        if expected == 400:
            assert response.json() == {"error": {"code": "context_length_exceeded"}}
        operation = server._client.create_response if api == "responses" else server._client.create_chat_completion
        operation.assert_awaited_once()


# -- Codex API-model profiles (configs/openai-*-codex-api.yaml) -----------------

CODEX_TURN = {
    "model": "gym-policy-model",
    "instructions": "You are Codex.",
    "input": [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Optimize the kernel."}]},
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAAA-opaque"},
        {"type": "function_call", "call_id": "call_1", "name": "exec_command", "arguments": '{"cmd": "ls"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "kernel.cu"},
    ],
    "tools": [
        {
            "type": "function",
            "name": "exec_command",
            "description": "Run a command",
            "strict": False,
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
        }
    ],
    "tool_choice": "auto",
    "parallel_tool_calls": False,
    "store": True,
    "prompt_cache_key": "conv-123",
}


class TestRequestOverrides:
    @pytest.mark.parametrize("field", ["model", "input", "messages", "stream"])
    def test_request_overrides_refuse_the_model_payload_and_streaming(self, field: str) -> None:
        with pytest.raises(ValueError, match=f"request_overrides cannot set \\['{field}'\\]"):
            _make_server(request_overrides={field: "x", "store": False})

    async def test_request_overrides_win_over_caller_and_extra_body(self) -> None:
        server = _make_server(
            extra_body={"store": True, "temperature": 0.5},
            request_overrides={"store": False, "reasoning": {"effort": "high"}},
        )
        called = {}

        async def create_chat_completion(**kwargs):
            called.update(kwargs)
            return deepcopy(CHAT_COMPLETION_RESPONSE)

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_chat_completion = AsyncMock(side_effect=create_chat_completion)
        server._client.create_response = AsyncMock(return_value=deepcopy(NATIVE_RESPONSE))
        with patch.object(server, "_check_proxy_version", AsyncMock()):
            with TestClient(server.setup_webserver()) as client:
                client.post("/v1/responses", json={"input": "hi", "store": True, "reasoning": {"effort": "low"}})
                client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})

        responses_kwargs = server._client.create_response.await_args.kwargs
        assert responses_kwargs["store"] is False
        assert responses_kwargs["reasoning"] == {"effort": "high"}
        assert responses_kwargs["temperature"] == 0.5  # extra_body still fills unset fields
        assert called["store"] is False and called["reasoning"] == {"effort": "high"}
        # The config's overrides are not mutated by a request.
        assert server.config.request_overrides == {"store": False, "reasoning": {"effort": "high"}}


async def test_replayed_reasoning_without_an_id_goes_upstream_without_one() -> None:
    """Codex replays reasoning without its id; the provider rejects encrypted content under any other id."""
    server = _make_server()
    server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
    server._client.create_response = AsyncMock(return_value=deepcopy(NATIVE_RESPONSE))
    turn = deepcopy(CODEX_TURN)
    turn["input"].insert(1, {"type": "reasoning", "summary": [], "encrypted_content": "e1"})
    with patch.object(server, "_check_proxy_version", AsyncMock()), TestClient(server.setup_webserver()) as client:
        assert client.post("/v1/responses", json=turn).status_code == 200
    sent = [i for i in server._client.create_response.await_args.kwargs["input"] if i.get("type") == "reasoning"]
    assert sent[0] == {"type": "reasoning", "summary": [], "encrypted_content": "e1"}
    assert sent[1]["id"] == "rs_1"  # a provider id is kept
