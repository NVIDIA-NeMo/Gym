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
import logging
import socket
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import httpx
import pytest
from aiohttp import ClientResponseError
from fastapi.testclient import TestClient
from pytest import MonkeyPatch
from starlette.middleware.base import BaseHTTPMiddleware

from nemo_gym.client import PermanentEndpointError, ServerClient
from nemo_gym.core import (
    FailureHeader,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.models import CaptureStore
from nemo_gym.models.model_call_capture import _CaptureMiddleware
from nemo_gym.rollouts import aggregate_model_call_metrics, read_model_call_records
from nemo_gym.server_runtime import ModelSamplingMiddleware
from nemo_gym.telemetry import MeteredSemaphore, concurrency
from responses_api_models.openai_model import app as openai_model_module
from responses_api_models.openai_model.app import (
    NeMoGymAsyncOpenAI,
    SimpleModelServer,
    SimpleModelServerConfig,
    UpstreamRetryPolicy,
)


PROVIDER_RETRY_POLICY = {
    "max_attempts": 11,
    "pre_request_jitter_seconds": [0.0, 0.2],
    "backoff_initial_seconds": 1.0,
    "backoff_multiplier": 2.0,
    "backoff_jitter_fraction": 0.5,
    "terminal_http_status_codes": [400],
}


def _response_data() -> dict:
    return {
        "id": "resp_688babb004988199b26c5250ba69c1e80abdf302bcd600d3",
        "created_at": 1753983920.0,
        "model": "dummy_model",
        "object": "response",
        "output": [
            {
                "id": "msg_688babb17a7881998cc7a42d53c8e5790abdf302bcd600d3",
                "content": [
                    {
                        "annotations": [],
                        "text": "Hello! How can I help you today?",
                        "type": "output_text",
                    }
                ],
                "role": "assistant",
                "status": "completed",
                "type": "message",
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


class TestApp:
    def _setup_server(self, max_concurrent_requests=None, drop_input_reasoning_items=False, **kwargs):
        config = SimpleModelServerConfig(
            host="0.0.0.0",
            port=8081,
            openai_base_url="https://api.openai.com/v1",
            openai_api_key="dummy_key",  # pragma: allowlist secret
            openai_model="dummy_model",
            entrypoint="",
            name="test_model_server",
            max_concurrent_requests=max_concurrent_requests,
            drop_input_reasoning_items=drop_input_reasoning_items,
            **kwargs,
        )
        return SimpleModelServer(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))

    async def test_sanity(self) -> None:
        self._setup_server()

    @pytest.mark.parametrize("namespace", [None, "functions"])
    @pytest.mark.parametrize(
        "tool_output",
        [
            "42",
            [
                {"type": "input_text", "text": "Image result"},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jvLkAAAAASUVORK5CYII=",
                },
            ],
        ],
        ids=["text", "image-without-detail"],
    )
    def test_code_mode_custom_tool_and_continuation(
        self,
        namespace: str | None,
        tool_output: str | list[dict[str, str]],
    ) -> None:
        server = self._setup_server()
        grammar = {"type": "grammar", "syntax": "lark", "definition": "start: SOURCE\nSOURCE: /[\\s\\S]+/"}
        tool = {"type": "custom", "name": "exec", "format": grammar}
        flat_name = f"{namespace}__exec" if namespace else "exec"
        tool_input = (
            "text(42)"
            if isinstance(tool_output, str)
            else "image(await tools.view_image({path: '/default/image.png'}));"
        )
        call = {
            "type": "custom_tool_call",
            "id": "ctc_1",
            "call_id": "call_1",
            "name": flat_name,
            "input": tool_input,
        }
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(return_value={**_response_data(), "output": [call]})
        carried = {"type": "namespace", "name": namespace, "tools": [tool]} if namespace else tool
        body = {
            "stream": True,
            "input": [
                {"type": "additional_tools", "tools": [carried]},
                {"type": "message", "role": "user", "content": "Use the tool."},
            ],
        }
        with TestClient(server.setup_webserver()) as client:
            response = client.post("/v1/responses", json=body)
            assert response.status_code == 200
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
            returned = events[-1]["response"]["output"][0]
            assert (returned.get("namespace"), returned["name"], returned["input"]) == (namespace, "exec", tool_input)
            assert server._client.create_response.call_args.kwargs["tools"] == [{**tool, "name": flat_name}]
            body["input"].extend(
                [
                    returned,
                    {"type": "custom_tool_call_output", "call_id": "call_1", "output": tool_output},
                ]
            )
            assert client.post("/v1/responses", json=body).status_code == 200
        replay = server._client.create_response.call_args.kwargs["input"]
        assert replay[-2]["name"] == flat_name and replay[-2].get("namespace") is None
        assert replay[-1]["type"] == "custom_tool_call_output"
        assert replay[-1]["call_id"] == "call_1" and replay[-1]["output"] == tool_output

    @pytest.mark.parametrize("drop_custom,drop_hosted", [(False, False), (True, False), (False, True), (True, True)])
    def test_code_mode_respects_explicit_tool_drop_policy(self, drop_custom: bool, drop_hosted: bool) -> None:
        server = self._setup_server(drop_custom_tools=drop_custom, drop_hosted_tools=drop_hosted)
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(return_value=_response_data())
        custom = {"type": "custom", "name": "exec", "format": {"type": "text"}}
        hosted = {"type": "web_search"}
        with TestClient(server.setup_webserver()) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "stream": True,
                    "tools": [hosted],
                    "input": [
                        {"type": "additional_tools", "tools": [custom]},
                        {"role": "user", "content": "Answer the question."},
                    ],
                },
            )
        assert response.status_code == 200
        forwarded = server._client.create_response.call_args.kwargs
        assert forwarded.get("tools", []) == ([hosted] if not drop_hosted else []) + (
            [custom] if not drop_custom else []
        )

    async def test_session_key_headers_reach_the_upstream_client(self):
        assert self._setup_server(session_key_headers=["X-Session"])._client.session_key_headers == ["X-Session"]
        assert self._setup_server()._client.session_key_headers == []

    async def test_a_list_of_api_keys_reaches_the_upstream_client(self):
        config = SimpleModelServerConfig(
            host="0.0.0.0",
            port=8081,
            openai_base_url="https://api.openai.com/v1",
            openai_api_key=["k0", "k1"],  # pragma: allowlist secret
            openai_model="dummy_model",
            entrypoint="",
            name="test_model_server",
        )
        server = SimpleModelServer(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))
        assert server._client.current_api_key == "k0"
        assert server._client.api_key == ["k0", "k1"]

    async def test_retry_configuration_is_scoped_to_model_server(self):
        judge = self._setup_server(max_http_attempts=5)
        policy = self._setup_server()
        assert judge._client.max_http_attempts == 5
        assert policy._client.max_http_attempts == 3

    @pytest.mark.parametrize(
        "status,message,code",
        [
            (400, "This model's maximum context length is 262144 tokens.", "context_length_exceeded"),
            (429, "Rate limit exceeded", "rate_limit_exceeded"),
            (503, "Model service unavailable", "server_error"),
        ],
    )
    @pytest.mark.parametrize(
        "api,stream",
        [("chat/completions", False), ("chat/completions", True), ("responses", False), ("responses", True)],
    )
    def test_upstream_error_preserves_status_and_body(self, tmp_path, status, message, code, api, stream):
        server = self._setup_server(propagate_upstream_http_status_codes=[status])
        server.server_client.global_config_dict = {
            "observability_enabled": True,
            "model_call_capture_dir": str(tmp_path),
        }
        payload = {"error": {"message": message, "type": "upstream_error", "code": code}}
        error = ClientResponseError(MagicMock(), (), status=status, message=message)
        error.response_content = json.dumps(payload).encode()
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_chat_completion = AsyncMock(side_effect=error)
        server._client.create_response = AsyncMock(side_effect=error)
        body = (
            {"messages": [{"role": "user", "content": "hello"}]} if api == "chat/completions" else {"input": "hello"}
        )
        if stream:
            body["stream"] = True

        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        with TestClient(app) as client:
            response = client.post(f"/ng-rollout/upstream-error/v1/{api}", json=body)

        assert response.status_code == status
        assert response.headers["content-type"] == "application/json"
        assert response.json() == payload
        calls = read_model_call_records(CaptureStore(tmp_path), "upstream-error")
        assert len(calls) == 1
        assert calls[0].status_code == status

    @pytest.mark.parametrize("status", [400, 503])
    @pytest.mark.parametrize("propagate", [False, True])
    @pytest.mark.parametrize("body_format", ["bytes", "text", "absent"])
    async def test_late_chat_error_preserves_selected_provider_details(
        self, monkeypatch: MonkeyPatch, status: int, propagate: bool, body_format: str
    ) -> None:
        monkeypatch.setattr("nemo_gym.models.base_responses_api_model._CHAT_KEEPALIVE_SECONDS", 0.001)
        server = self._setup_server(propagate_upstream_http_status_codes=[status] if propagate else [])
        message = "Provider rejected the request"
        error = ClientResponseError(MagicMock(), (), status=status, message=message)
        detail = json.dumps({"error": {"message": message, "code": "provider_code"}})
        if body_format != "absent":
            error.response_content = detail.encode() if body_format == "bytes" else detail
        release = asyncio.Event()

        async def reject(**kwargs):
            await release.wait()
            raise error

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_chat_completion = AsyncMock(side_effect=reject)
        response = await server.chat_completions_dispatch(
            MagicMock(), {"stream": True, "messages": [{"role": "user", "content": "hello"}]}
        )
        stream = response.body_iterator
        assert await anext(stream) == b": keep-alive\n\n"
        release.set()
        events = [event async for event in stream]
        assert len(events) == 1
        assert events[0].startswith("event: error\ndata: ")
        saved_error = json.loads(events[0].split("data: ", 1)[1])["error"]
        expected_status = status if propagate else 500
        expected_detail = (message if body_format == "absent" else detail) if propagate else "Model request failed"
        assert saved_error == {
            "message": f"HTTP {expected_status}: {expected_detail}",
            "type": "server_error" if expected_status >= 500 else "invalid_request_error",
            "code": expected_status,
        }
        server._client.create_chat_completion.assert_awaited_once()

    @pytest.mark.parametrize("allowed", [[], [401]])
    @pytest.mark.parametrize("status", [400, 429, 503])
    @pytest.mark.parametrize("api", ["responses", "chat/completions"])
    @pytest.mark.parametrize("stream", [False, True])
    def test_unselected_upstream_http_status_keeps_compatibility(self, allowed, status, api, stream):
        server = self._setup_server(propagate_upstream_http_status_codes=allowed)
        error = ClientResponseError(SimpleNamespace(real_url="https://provider.example/v1"), (), status=status)
        error.response_content = b'{"error":{"code":"provider_error"}}'
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(side_effect=error)
        server._client.create_chat_completion = AsyncMock(side_effect=error)
        body = {"input": "hello"} if api == "responses" else {"messages": [{"role": "user", "content": "hello"}]}
        body["stream"] = stream
        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        with TestClient(app) as client:
            response = client.post(f"/v1/{api}", json=body)
        assert response.status_code == 500
        operation = server._client.create_response if api == "responses" else server._client.create_chat_completion
        operation.assert_awaited_once()

    async def test_chat_completions(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        server = self._setup_server()
        server.server_client.global_config_dict = {
            "observability_enabled": True,
            "model_call_capture_dir": str(tmp_path),
        }
        app = server.setup_webserver()
        client = TestClient(app)

        mock_chat_data = {
            "id": "chatcmpl-BzRdCFjIEIp59xXLBNYjdPPrcpDaa",  # pragma: allowlist secret
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {
                        "content": "Hello! How can I help you today?",
                        "role": "assistant",
                    },
                }
            ],
            "created": 1753983922,
            "model": "dummy_model",
            "object": "chat.completion",
        }

        called_args_chat = {}

        async def mock_create_chat(**kwargs):
            nonlocal called_args_chat
            called_args_chat = kwargs
            return mock_chat_data

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_chat_completion = AsyncMock(side_effect=mock_create_chat)

        chat_no_model = client.post(
            "/ng-rollout/chat-test/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert chat_no_model.status_code == 200
        assert called_args_chat.get("model") == "dummy_model"

        chat_with_model = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "model": "override_model",
            },
        )
        assert chat_with_model.status_code == 200
        assert called_args_chat.get("model") == "dummy_model"

        server._client.create_chat_completion.assert_any_await(
            messages=[{"role": "user", "content": "hi"}],
            model="dummy_model",
        )

        chat_244_fields = {
            "moderation": {"model": "omni-moderation-latest"},
            "prompt_cache_key": "cache-key",
            "prompt_cache_retention": "24h",
            "safety_identifier": "safe-user",
            "verbosity": "high",
        }
        forwarded = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], **chat_244_fields},
        )
        assert forwarded.status_code == 200
        assert {field: called_args_chat[field] for field in chat_244_fields} == chat_244_fields

        calls = read_model_call_records(CaptureStore(tmp_path), "chat-test")
        assert len(calls) == 1 and calls[0].dialect == "chat"

    async def test_chat_completions_forwards_provider_reasoning_extensions(self, monkeypatch: MonkeyPatch) -> None:
        """Claude judges send adaptive thinking + effort as body fields.

        The strict ingress schema must forward these documented gateway
        extensions exactly while still rejecting arbitrary extra keys.
        """
        server = self._setup_server()
        app = server.setup_webserver()
        client = TestClient(app)
        called_args_chat = {}

        async def mock_create_chat(**kwargs):
            nonlocal called_args_chat
            called_args_chat = kwargs
            return {
                "id": "chatcmpl-x",
                "choices": [{"finish_reason": "stop", "index": 0, "message": {"content": "ok", "role": "assistant"}}],
                "created": 1753983922,
                "model": "dummy_model",
                "object": "chat.completion",
            }

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_chat_completion = AsyncMock(side_effect=mock_create_chat)

        extensions = {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}
        forwarded = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], **extensions},
        )
        assert forwarded.status_code == 200
        assert {field: called_args_chat[field] for field in extensions} == extensions

        rejected = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "thinkng": {"type": "adaptive"}},
        )
        assert rejected.status_code == 422

    async def test_responses(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        server = self._setup_server()
        server.server_client.global_config_dict = {
            "observability_enabled": True,
            "model_call_capture_dir": str(tmp_path),
        }
        app = server.setup_webserver()
        client = TestClient(app)

        called_args_response = {}

        async def mock_create_response(**kwargs):
            nonlocal called_args_response
            called_args_response = kwargs
            return {**_response_data(), "reasoning": {"effort": "none"}}

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(side_effect=mock_create_response)

        # No model provided should use the one from the config
        res_no_model = client.post("/ng-rollout/openai-test/v1/responses", json={"input": "hello"})
        assert res_no_model.status_code == 200
        assert called_args_response.get("model") == "dummy_model"
        # The provider's reasoning effort is reported unchanged unless a stand-in is configured.
        assert res_no_model.json()["reasoning"]["effort"] == "none"

        # model provided should override config
        res_with_model = client.post("/v1/responses", json={"input": "hello", "model": "override_model"})
        assert res_with_model.status_code == 200
        assert called_args_response.get("model") == "dummy_model"

        server._client.create_response.assert_any_await(input="hello", model="dummy_model")
        calls = read_model_call_records(CaptureStore(tmp_path), "openai-test")
        assert len(calls) == 1
        assert calls[0].dialect == "responses"
        assert calls[0].model_ref is not None
        assert calls[0].model_ref.name == "test_model_server"
        assert calls[0].request == {"input": "hello"}
        assert aggregate_model_call_metrics(CaptureStore(tmp_path), "openai-test")["num_calls"] == 1

    @pytest.mark.parametrize("summary", [pytest.param(None, id="null"), pytest.param("missing", id="missing")])
    async def test_responses_normalizes_missing_reasoning_summary(self, summary: object) -> None:
        server = self._setup_server()
        client = TestClient(server.setup_webserver())
        response_data = {
            **_response_data(),
            "output": [
                {
                    "id": "rs_1",
                    "type": "reasoning",
                    "encrypted_content": "opaque",
                    "content": [{"type": "output_text", "text": "Reasoning"}],
                    **({} if summary == "missing" else {"summary": summary}),
                }
            ],
        }
        original = deepcopy(response_data)
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(return_value=response_data)

        response = client.post("/v1/responses", json={"input": "hello"})

        assert response.status_code == 200
        assert response.json()["output"][0]["summary"] == []
        assert response.json()["output"][0]["content"][0]["type"] == "reasoning_text"
        assert response_data == original

    def test_streaming_messages_capture(self, tmp_path) -> None:
        server = self._setup_server()
        server.server_client.global_config_dict = {
            "observability_enabled": True,
            "model_call_capture_dir": str(tmp_path),
        }
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(return_value=_response_data())
        app = server.setup_webserver()
        middleware_classes = [middleware.cls for middleware in app.user_middleware]
        # Sampling values are applied before capture records the request.
        assert middleware_classes.index(ModelSamplingMiddleware) < middleware_classes.index(_CaptureMiddleware)
        assert not issubclass(_CaptureMiddleware, BaseHTTPMiddleware)
        client = TestClient(app)

        response = client.post(
            "/ng-rollout/messages-test/v1/messages",
            json={
                "model": "claude-test",
                "max_tokens": 32,
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

        assert response.status_code == 200
        assert "event: message_stop" in response.text
        calls = read_model_call_records(CaptureStore(tmp_path), "messages-test")
        assert len(calls) == 1 and calls[0].dialect == "messages"
        assert calls[0].error_category is None

    async def test_responses_parses_hosted_mcp_call(self, monkeypatch: MonkeyPatch) -> None:
        """A server-side ``mcp_call`` output item must validate (200), not 500.

        NVIDIA-hosted gpt-oss surfaces its built-in python tool as an ``mcp_call``;
        before it was in the response schema this returned a 500 that aborted the
        whole rollout collection.
        """
        server = self._setup_server()
        client = TestClient(server.setup_webserver())

        mock_response_data = {
            "id": "resp_mcp",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [
                {
                    "type": "mcp_call",
                    "id": "mcp_1",
                    "name": "python",
                    "server_label": "exec",
                    "arguments": '{"code": "print(42)"}',
                    "output": "42\n",
                    "status": "completed",
                },
                {
                    "id": "msg_1",
                    "content": [{"annotations": [], "text": "(Answer: 42)", "type": "output_text"}],
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                },
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(return_value=mock_response_data)

        res = client.post("/v1/responses", json={"input": "compute qed"})
        assert res.status_code == 200
        assert res.json()["output"][0]["type"] == "mcp_call"

    async def test_provider_specific_service_tier_returns_200(self) -> None:
        """A provider tier outside the SDK's ``Literal`` must validate (200), not 500."""
        server = self._setup_server()
        client = TestClient(server.setup_webserver())
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(
            return_value={
                "id": "resp_tier",
                "created_at": 1753983920.0,
                "model": "dummy_model",
                "object": "response",
                "output": [],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "service_tier": "on-demand",
            }
        )
        server._client.create_chat_completion = AsyncMock(
            return_value={
                "id": "chatcmpl-tier",
                "choices": [{"finish_reason": "stop", "index": 0, "message": {"content": "hi", "role": "assistant"}}],
                "created": 1753983922,
                "model": "dummy_model",
                "object": "chat.completion",
                "service_tier": "on-demand",
            }
        )

        res = client.post("/v1/responses", json={"input": "hi"})
        assert res.status_code == 200
        assert res.json()["service_tier"] == "on-demand"

        res = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert res.status_code == 200
        assert res.json()["service_tier"] == "on-demand"

    async def test_chat_completions_keeps_the_cost_reported_in_the_usage(self) -> None:
        """A judge behind this server reads the provider's cost from ``usage.cost``: the client puts a
        header-only cost there, and this endpoint must not drop it."""
        server = self._setup_server()
        client = TestClient(server.setup_webserver())
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_chat_completion = AsyncMock(
            return_value={
                "id": "chatcmpl-cost",
                "choices": [{"finish_reason": "stop", "index": 0, "message": {"content": "hi", "role": "assistant"}}],
                "created": 1753983922,
                "model": "dummy_model",
                "object": "chat.completion",
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12, "cost": 0.25},
            }
        )

        res = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        assert res.status_code == 200
        assert res.json()["usage"]["cost"] == 0.25

    async def test_drop_input_reasoning_items_strips_reasoning(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_server(drop_input_reasoning_items=True)
        client = TestClient(server.setup_webserver())

        called_args = {}

        async def mock_create_response(**kwargs):
            nonlocal called_args
            called_args = kwargs
            return {
                "id": "resp_1",
                "created_at": 0.0,
                "model": "dummy_model",
                "object": "response",
                "output": [],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            }

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(side_effect=mock_create_response)

        res = client.post(
            "/v1/responses",
            json={
                "input": [
                    {"type": "reasoning", "id": "r1", "summary": []},
                    {"role": "user", "content": "hi", "type": "message"},
                ]
            },
        )
        assert res.status_code == 200
        sent_types = [item.get("type") for item in called_args["input"]]
        assert "reasoning" not in sent_types
        assert "message" in sent_types

    async def test_embeddings(self) -> None:
        server = self._setup_server()
        client = TestClient(server.setup_webserver())

        # A minimal OpenAI-compatible reply: base64 vectors, no usage or object fields.
        provider_json = {"data": [{"embedding": "AACAPwAAAEA=", "index": 0}], "model": "dummy_model"}
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_embeddings = AsyncMock(return_value=provider_json)

        response = client.post(
            "/v1/embeddings",
            json={"input": "hello world", "model": "override_model", "encoding_format": "base64"},
        )

        assert response.status_code == 200
        assert response.json() == provider_json
        server._client.create_embeddings.assert_awaited_once_with(
            input="hello world", model="dummy_model", encoding_format="base64"
        )

    async def test_embeddings_retry_through_upstream_policy(self) -> None:
        server = self._setup_server(
            upstream_max_num_tries=1,
            upstream_retry_policy={"max_attempts": 2, "backoff_initial_seconds": 0},
        )
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_embeddings = AsyncMock(side_effect=[TimeoutError("transient"), {"data": []}])

        assert await server.embeddings({"input": "hi"}) == {"data": []}
        assert server._client.create_embeddings.await_count == 2

    @pytest.mark.parametrize("stream", [False, True])
    async def test_reasoning_replayed_without_id_is_forwarded_without_id(self, stream: bool) -> None:
        server = self._setup_server()
        client = TestClient(server.setup_webserver())
        called_args = {}

        async def mock_create_response(**kwargs):
            called_args.update(kwargs)
            return {
                "id": "resp_1",
                "created_at": 0.0,
                "model": "dummy_model",
                "object": "response",
                "output": [],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            }

        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(side_effect=mock_create_response)
        reasoning = {"type": "reasoning", "summary": [], "encrypted_content": "opaque-content"}
        body = {"input": [{"role": "user", "content": "hi", "type": "message"}, reasoning]}
        if stream:
            body["stream"] = True

        res = client.post("/v1/responses", json=body)

        assert res.status_code == 200
        assert called_args["input"][1] == reasoning

    @pytest.mark.parametrize("replacement, expected_effort", [("minimal", "minimal"), ("low", "low"), (None, "none")])
    async def test_responses_reasoning_effort_none_replacement_is_configurable(
        self, replacement, expected_effort
    ) -> None:
        server = self._setup_server(reasoning_effort_none_replacement=replacement)
        app = server.setup_webserver()
        client = TestClient(app)

        mock_response_data = {
            "id": "resp_1",
            "created_at": 1753983920.0,
            "model": "dummy_model",
            "object": "response",
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "reasoning": {"effort": "none"},
        }
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(return_value=mock_response_data)

        res = client.post("/v1/responses", json={"input": "hello"})
        assert res.status_code == 200
        assert res.json()["reasoning"]["effort"] == expected_effort

    async def test_responses_accepts_a_validated_response_object_from_the_client(self) -> None:
        server = self._setup_server()
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(return_value=NeMoGymResponse.model_validate(_response_data()))

        response = await server.responses(NeMoGymResponseCreateParamsNonStreaming(input="hi"))

        assert response.id == _response_data()["id"]

    async def test_responses_reasoning_workarounds_apply_when_retrying(self) -> None:
        server = self._setup_server(
            drop_input_reasoning_items=True,
            reasoning_effort_none_replacement="low",
            upstream_max_num_tries=1,
            upstream_retry_policy={"max_attempts": 2, "backoff_initial_seconds": 0},
        )
        response_data = {**_response_data(), "reasoning": {"effort": "none"}}
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(
            side_effect=[TimeoutError("transient provider timeout"), response_data]
        )
        body = NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {"type": "reasoning", "id": "r1", "summary": []},
                {"role": "user", "content": "hi", "type": "message"},
            ]
        )

        response = await server.responses(body)

        assert response.reasoning.effort == "low"
        assert server._client.create_response.await_count == 2
        for call in server._client.create_response.await_args_list:
            assert call.kwargs == {
                "input": [{"role": "user", "content": "hi", "type": "message"}],
                "model": "dummy_model",
            }
        assert body.input[0].type == "reasoning"
        assert response_data["reasoning"]["effort"] == "none"

    async def test_embeddings_extra_body_request_wins_and_config_not_mutated(self) -> None:
        extra_body = {"dimensions": 256, "truncate": "END"}
        server = self._setup_server(extra_body=dict(extra_body))
        client = TestClient(server.setup_webserver())
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_embeddings = AsyncMock(
            return_value={
                "data": [{"embedding": [0.0], "index": 0, "object": "embedding"}],
                "model": "dummy_model",
                "object": "list",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }
        )

        response = client.post("/v1/embeddings", json={"input": ["a", "b"], "dimensions": 64})

        assert response.status_code == 200
        assert server._client.create_embeddings.await_args.kwargs == {
            "input": ["a", "b"],
            "dimensions": 64,
            "truncate": "END",
            "model": "dummy_model",
        }
        assert server.config.extra_body == extra_body

    @pytest.mark.parametrize("field", ["model", "input", "messages"])
    def test_drop_request_fields_refuses_the_model_and_payload(self, field: str) -> None:
        with pytest.raises(ValueError, match=f"drop_request_fields cannot drop \\['{field}'\\]"):
            self._setup_server(drop_request_fields=[field])

    def test_a_field_cannot_be_both_overridden_and_dropped(self) -> None:
        with pytest.raises(ValueError, match="drop_request_fields drops: \\['top_k'\\]"):
            self._setup_server(request_overrides={"top_k": 20}, drop_request_fields=["top_k"])

    async def test_drop_request_fields_removes_fields_from_both_routes(self, caplog) -> None:
        server = self._setup_server(
            extra_body={"chat_template_kwargs": {"enable_thinking": True}, "top_k": 20, "temperature": 0.5},
            drop_request_fields=["chat_template_kwargs", "top_k", "absent_field"],
        )
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_chat_completion = AsyncMock(
            return_value={
                "id": "chatcmpl-drop",
                "choices": [{"finish_reason": "stop", "index": 0, "message": {"content": "ok", "role": "assistant"}}],
                "created": 1753983922,
                "model": "dummy_model",
                "object": "chat.completion",
            }
        )
        server._client.create_response = AsyncMock(return_value=_response_data())
        with caplog.at_level(logging.WARNING), TestClient(server.setup_webserver()) as client:
            client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            client.post("/v1/responses", json={"input": "hi"})

        for sent in (
            server._client.create_chat_completion.await_args.kwargs,
            server._client.create_response.await_args.kwargs,
        ):
            assert "chat_template_kwargs" not in sent and "top_k" not in sent
            assert sent["temperature"] == 0.5 and sent["model"] == "dummy_model"
        assert server.config.extra_body["chat_template_kwargs"] == {"enable_thinking": True}
        # Each dropped field is logged once, however many requests carry it, also when it is null; an absent one is not.
        assert caplog.text.count("dropping the request field 'chat_template_kwargs'") == 1
        assert "absent_field" not in caplog.text

    async def test_a_null_field_is_dropped_and_logged(self, caplog) -> None:
        server = self._setup_server(drop_request_fields=["temperature"])
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(return_value=_response_data())
        with caplog.at_level(logging.WARNING), TestClient(server.setup_webserver()) as client:
            client.post("/v1/responses", json={"input": "hi", "temperature": None})

        assert "temperature" not in server._client.create_response.await_args.kwargs
        assert "dropping the request field 'temperature'" in caplog.text

    def test_semaphore_disabled_by_default(self) -> None:
        server = self._setup_server()
        assert isinstance(server._semaphore, type(nullcontext()))

    @pytest.mark.asyncio
    async def test_semaphore_caps_concurrency(self) -> None:
        server = self._setup_server(max_concurrent_requests=2)
        assert isinstance(server._semaphore, asyncio.Semaphore)

        in_flight = 0
        peak = 0

        async def worker() -> None:
            nonlocal in_flight, peak
            async with server._semaphore:
                in_flight += 1
                peak = max(peak, in_flight)
                await asyncio.sleep(0.01)
                in_flight -= 1

        await asyncio.gather(*(worker() for _ in range(8)))
        assert peak == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("upstream_retry_policy", "upstream_max_num_tries"),
        [
            ({}, None),
            (PROVIDER_RETRY_POLICY, 1),
        ],
    )
    async def test_upstream_calls_respect_max_concurrency(
        self,
        upstream_retry_policy: dict,
        upstream_max_num_tries: int | None,
        monkeypatch: MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(openai_model_module.random, "uniform", lambda _low, _high: 0.0)
        server = self._setup_server(
            max_concurrent_requests=2,
            upstream_retry_policy=upstream_retry_policy,
            upstream_max_num_tries=upstream_max_num_tries,
        )
        release_operations = asyncio.Event()
        two_operations_started = asyncio.Event()
        started = 0
        in_flight = 0
        peak = 0

        async def operation() -> str:
            nonlocal started, in_flight, peak
            started += 1
            in_flight += 1
            peak = max(peak, in_flight)
            if started == 2:
                two_operations_started.set()
            await release_operations.wait()
            in_flight -= 1
            return "completed"

        tasks = [asyncio.create_task(server._call_upstream(operation)) for _ in range(8)]
        await asyncio.wait_for(two_operations_started.wait(), timeout=1.0)

        # Give every queued task an opportunity to run. Only two provider
        # operations can have crossed the semaphore at this point.
        await asyncio.sleep(0)
        assert started == 2
        assert peak == 2

        release_operations.set()
        assert await asyncio.gather(*tasks) == ["completed"] * 8

    @pytest.mark.asyncio
    async def test_upstream_pool_timeout_only_times_slot_acquisition(self) -> None:
        server = self._setup_server(
            max_concurrent_requests=1,
            upstream_pool_timeout_seconds=0.01,
        )
        operation_called = False
        await server._semaphore.acquire()

        async def operation() -> str:
            nonlocal operation_called
            operation_called = True
            return "completed"

        timeouts_before = sum(concurrency._ADMISSION_TIMEOUTS.values())
        try:
            with pytest.raises(TimeoutError, match="acquiring an upstream provider slot"):
                await server._call_upstream(operation)
        finally:
            server._semaphore.release()

        assert operation_called is False
        assert sum(concurrency._ADMISSION_TIMEOUTS.values()) - timeouts_before == 1, "the slot limit counts it once"

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            pytest.param({}, None, id="no limit reports no limit"),
            pytest.param({"max_concurrent_requests": 4}, (4, None), id="limit without a pool timeout"),
            pytest.param(
                {"max_concurrent_requests": 4, "upstream_pool_timeout_seconds": 30.0},
                (4, 30.0),
                id="limit with a pool timeout",
            ),
        ],
    )
    def test_the_upstream_limit_reports_under_the_server_name(
        self, config: dict, expected: tuple[int, float | None] | None
    ) -> None:
        server = self._setup_server(**config)

        if expected is None:
            assert not isinstance(server._semaphore, MeteredSemaphore)
            return
        assert (server._semaphore.limit, server._semaphore.admission_timeout_s) == expected
        assert server._semaphore.attributes == {
            "nemo.gym.concurrency.component": "model_server",
            "nemo.gym.concurrency.limit_name": "upstream_requests",
            "nemo.gym.server.name": "test_model_server",
        }

    @pytest.mark.asyncio
    async def test_retry_backoff_releases_concurrency_slot(
        self,
        monkeypatch: MonkeyPatch,
    ) -> None:
        original_sleep = asyncio.sleep
        first_request_in_backoff = asyncio.Event()
        permit_first_request_retry = asyncio.Event()
        second_operation_started = asyncio.Event()

        async def controlled_sleep(seconds: float) -> None:
            if seconds == 1.0:
                first_request_in_backoff.set()
                await permit_first_request_retry.wait()
            else:
                await original_sleep(0)

        monkeypatch.setattr(openai_model_module.asyncio, "sleep", controlled_sleep)
        monkeypatch.setattr(openai_model_module.random, "uniform", lambda _low, _high: 0.0)
        server = self._setup_server(
            max_concurrent_requests=1,
            upstream_retry_policy=PROVIDER_RETRY_POLICY,
            upstream_max_num_tries=1,
        )
        first_attempts = 0

        async def first_operation() -> str:
            nonlocal first_attempts
            first_attempts += 1
            if first_attempts == 1:
                raise RuntimeError("transient")
            return "first completed"

        async def second_operation() -> str:
            second_operation_started.set()
            return "second completed"

        first_task = asyncio.create_task(server._call_upstream(first_operation))
        await asyncio.wait_for(first_request_in_backoff.wait(), timeout=1.0)

        # With a single slot, this second request can reach the provider only
        # if the failed first attempt released the slot before its backoff.
        second_task = asyncio.create_task(server._call_upstream(second_operation))
        await asyncio.wait_for(second_operation_started.wait(), timeout=1.0)
        assert await second_task == "second completed"

        permit_first_request_retry.set()
        assert await first_task == "first completed"
        assert first_attempts == 2

    def test_multi_attempt_retry_policy_requires_inner_retries_disabled(self) -> None:
        with pytest.raises(ValueError, match="upstream_max_num_tries=1"):
            self._setup_server(
                upstream_retry_policy=PROVIDER_RETRY_POLICY,
            )

    @pytest.mark.asyncio
    async def test_retry_policy_matches_configured_jitter_and_backoff(
        self,
        monkeypatch: MonkeyPatch,
    ) -> None:
        sleeps = []
        jitter_values = iter((0.1, 0.25, 0.1))

        async def fake_sleep(seconds):
            sleeps.append(seconds)

        monkeypatch.setattr(openai_model_module.asyncio, "sleep", fake_sleep)
        monkeypatch.setattr(
            openai_model_module.random,
            "uniform",
            lambda _low, _high: next(jitter_values),
        )
        server = self._setup_server(
            max_concurrent_requests=50,
            upstream_retry_policy=PROVIDER_RETRY_POLICY,
            upstream_max_num_tries=1,
            upstream_request_timeout_seconds=300,
            upstream_connect_timeout_seconds=300,
            upstream_pool_timeout_seconds=300,
        )
        calls = 0

        async def flaky_operation():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("transient")
            return "completed"

        assert await server._call_upstream(flaky_operation) == "completed"
        assert calls == 2
        assert sleeps == [0.1, 1.25, 0.1]
        assert server._client.max_num_tries == 1
        assert server._client.request_timeout_seconds == 300
        assert server._client.connect_timeout_seconds == 300
        assert server.config.upstream_pool_timeout_seconds == 300

    def test_pool_timeout_requires_a_concurrency_limit(self) -> None:
        with pytest.raises(
            ValueError,
            match="upstream_pool_timeout_seconds requires max_concurrent_requests",
        ):
            self._setup_server(upstream_pool_timeout_seconds=300)

    def test_connect_timeout_requires_a_request_timeout(self) -> None:
        with pytest.raises(
            ValueError,
            match=("upstream_connect_timeout_seconds requires upstream_request_timeout_seconds"),
        ):
            self._setup_server(upstream_request_timeout_seconds=None, upstream_connect_timeout_seconds=60)

    def test_provider_attempts_time_out_after_1800_seconds_by_default(self) -> None:
        assert self._setup_server()._client.request_timeout_seconds == 1800.0

    def test_a_busy_provider_is_waited_out_for_up_to_an_hour_by_default(self) -> None:
        assert self._setup_server()._client.max_rate_limit_wait_seconds == 3600.0

    def test_propagated_status_codes_must_be_http_errors(self) -> None:
        with pytest.raises(
            ValueError,
            match="must contain HTTP error statuses",
        ):
            self._setup_server(propagate_upstream_http_status_codes=[200, 600])

    @pytest.mark.asyncio
    async def test_retry_policy_does_not_retry_terminal_http_400(
        self,
        monkeypatch: MonkeyPatch,
    ) -> None:
        sleeps = []

        async def fake_sleep(seconds):
            sleeps.append(seconds)

        monkeypatch.setattr(openai_model_module.asyncio, "sleep", fake_sleep)
        monkeypatch.setattr(
            openai_model_module.random,
            "uniform",
            lambda _low, _high: 0.1,
        )
        server = self._setup_server(
            upstream_retry_policy=PROVIDER_RETRY_POLICY,
            upstream_max_num_tries=1,
        )
        calls = 0

        async def bad_request():
            nonlocal calls
            calls += 1
            raise ClientResponseError(
                SimpleNamespace(real_url="https://api.openai.com/v1/responses"),
                (),
                status=400,
                message="bad request",
            )

        with pytest.raises(ClientResponseError):
            await server._call_upstream(bad_request)

        assert calls == 1
        assert sleeps == [0.1]

    async def test_retry_policy_stops_on_a_permanent_endpoint_failure(self, monkeypatch: MonkeyPatch) -> None:
        provider_response = SimpleNamespace(
            status=429,
            content=SimpleNamespace(read=AsyncMock(return_value=b'{"error":{"type":"insufficient_quota"}}')),
        )
        transport = AsyncMock(return_value=provider_response)
        backoff_sleeps = []

        async def record_sleep(seconds):
            backoff_sleeps.append(seconds)

        monkeypatch.setattr("nemo_gym.client.openai_client.request", transport)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", AsyncMock())
        monkeypatch.setattr(openai_model_module.asyncio, "sleep", record_sleep)
        server = self._setup_server(
            upstream_max_num_tries=1,
            upstream_retry_policy={"max_attempts": 3, "backoff_initial_seconds": 1.0},
        )

        # The first request trips the client; the second never reaches the provider.
        for _ in range(2):
            with pytest.raises(PermanentEndpointError):
                await server.responses(NeMoGymResponseCreateParamsNonStreaming(input="hello"))

        transport.assert_awaited_once()
        assert backoff_sleeps == []

    def test_spent_keys_reach_the_caller_as_exhausted_quota_with_the_provider_reason(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        budget = b'{"error":{"message":"Budget has been exceeded!","type":"budget_exceeded","code":"422"}}'
        sent = []

        async def transport(**kwargs):
            sent.append(kwargs["headers"]["Authorization"])
            return SimpleNamespace(status=422, content=SimpleNamespace(read=AsyncMock(return_value=budget)))

        monkeypatch.setattr("nemo_gym.client.openai_client.request", transport)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", AsyncMock())
        config = SimpleModelServerConfig(
            host="0.0.0.0",
            port=8081,
            openai_base_url="https://api.openai.com/v1",
            openai_api_key=["k0", "k1"],  # pragma: allowlist secret
            openai_model="dummy_model",
            entrypoint="",
            name="test_model_server",
        )
        server = SimpleModelServer(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))
        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        with TestClient(app) as client:
            replies = [client.post("/v1/responses", json={"input": "hello"}) for _ in range(2)]

        # Each key is tried once; after the last one the client answers without calling the provider. The caller
        # gets a 429, not a 500 it would retry or a 422 an agent would grade, with the provider's reason.
        assert sent == ["Bearer k0", "Bearer k1"]
        assert [reply.status_code for reply in replies] == [429, 429]
        assert [reply.json()["error"]["type"] for reply in replies] == ["budget_exceeded", "budget_exceeded"]
        # The forwarded failure states 429 too, with the provider's 422 attempt as its cause.
        report = FailureHeader.decode(replies[0].headers)
        stated = report.events[report.failure_id]
        assert stated.http_status == 429 and report.events[stated.cause_id].http_status == 422

    @pytest.mark.parametrize("endpoint", ["responses", "chat_completions"])
    async def test_propagated_spent_key_stops_an_internal_receiving_client(
        self, endpoint: str, monkeypatch: MonkeyPatch
    ) -> None:
        server = self._setup_server(propagate_upstream_http_status_codes=[429])
        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        model_server = TestClient(app)
        provider_calls = model_server_replies = 0

        async def transport(*, url, json=None, **kwargs):
            nonlocal provider_calls, model_server_replies
            if url.startswith("https://api.openai.com/v1"):
                provider_calls += 1
                status, body = 429, b'{"error":{"type":"insufficient_quota"}}'
            else:
                model_server_replies += 1
                assert model_server_replies <= 3, "the receiving client kept retrying a spent key"
                reply = model_server.post(url.removeprefix("http://model-server"), json=json)
                status, body = reply.status_code, reply.content
            return SimpleNamespace(status=status, content=SimpleNamespace(read=AsyncMock(return_value=body)))

        monkeypatch.setattr("nemo_gym.client.openai_client.request", transport)
        monkeypatch.setattr("nemo_gym.client.openai_client.sleep", AsyncMock())
        receiving_client = NeMoGymAsyncOpenAI(base_url="http://model-server/v1", api_key="dummy", internal=True)

        # The first call stops after one model-server reply; the second never reaches the model server.
        for _ in range(2):
            with pytest.raises(PermanentEndpointError) as exc_info:
                if endpoint == "responses":
                    await receiving_client.create_response(input="hello")
                else:
                    await receiving_client.create_chat_completion(messages=[{"role": "user", "content": "hello"}])
            assert exc_info.value.status == 429

        assert (provider_calls, model_server_replies) == (1, 1)

    @pytest.mark.asyncio
    async def test_responses_raises_terminal_provider_error_without_retry(
        self,
        monkeypatch: MonkeyPatch,
    ) -> None:
        async def fake_sleep(_seconds):
            return None

        monkeypatch.setattr(openai_model_module.asyncio, "sleep", fake_sleep)
        server = self._setup_server(
            upstream_retry_policy=PROVIDER_RETRY_POLICY,
            upstream_max_num_tries=1,
            propagate_upstream_http_status_codes=[400],
        )
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(
            side_effect=ClientResponseError(
                SimpleNamespace(real_url="https://api.openai.com/v1/responses"),
                (),
                status=400,
                message="bad request",
            )
        )

        with pytest.raises(ClientResponseError) as exc_info:
            await server.responses(NeMoGymResponseCreateParamsNonStreaming(input="hello"))

        assert exc_info.value.status == 400
        assert exc_info.value.message == "bad request"
        assert server._client.create_response.await_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("endpoint", ["responses", "chat_completions"])
    async def test_default_retry_policy_does_not_translate_provider_http_400(
        self,
        endpoint: str,
    ) -> None:
        provider_error = ClientResponseError(
            SimpleNamespace(real_url="https://api.openai.com/v1"),
            (),
            status=400,
            message="bad request",
        )
        server = self._setup_server()
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)

        if endpoint == "responses":
            server._client.create_response = AsyncMock(side_effect=provider_error)
            operation = server.responses(NeMoGymResponseCreateParamsNonStreaming(input="hello"))
        else:
            server._client.create_chat_completion = AsyncMock(side_effect=provider_error)
            operation = server.chat_completions(
                NeMoGymChatCompletionCreateParamsNonStreaming(messages=[{"role": "user", "content": "hello"}])
            )

        with pytest.raises(ClientResponseError) as exc_info:
            await operation

        assert exc_info.value is provider_error

    @pytest.mark.parametrize("endpoint", ["responses", "chat_completions"])
    def test_opt_in_preserves_provider_http_400_across_server_hop(self, endpoint: str, tmp_path) -> None:
        provider_body = {"error": {"code": "context_length_exceeded", "message": "Input is too long."}}
        provider_error = ClientResponseError(
            SimpleNamespace(real_url="https://api.openai.com/v1"),
            (),
            status=400,
            message="bad request",
        )
        provider_error.response_content = json.dumps(provider_body).encode()
        server = self._setup_server(propagate_upstream_http_status_codes=[400])
        server.server_client.global_config_dict = {
            "observability_enabled": True,
            "model_call_capture_dir": str(tmp_path),
        }
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        client = TestClient(app)

        if endpoint == "responses":
            operation = server._client.create_response = AsyncMock(side_effect=provider_error)
            response = client.post("/ng-rollout/propagated/v1/responses", json={"input": "hello"})
        else:
            operation = server._client.create_chat_completion = AsyncMock(side_effect=provider_error)
            response = client.post(
                "/ng-rollout/propagated/v1/chat/completions", json={"messages": [{"role": "user", "content": "hello"}]}
            )

        # Callers such as Harbor's Terminus 2 agent recognize the provider's error code in the body.
        assert response.status_code == 400
        assert response.json() == provider_body
        operation.assert_awaited_once()
        [call] = read_model_call_records(CaptureStore(tmp_path), "propagated")
        assert (call.status_code, call.error_category) == (400, "client_error")
        assert call.response == provider_body

    def test_opt_in_propagation_applies_to_streaming_responses(self) -> None:
        provider_error = ClientResponseError(
            SimpleNamespace(real_url="https://api.openai.com/v1"),
            (),
            status=400,
            message="bad request",
        )
        provider_error.response_content = b'{"error":{"code":"context_length_exceeded"}}'
        server = self._setup_server(propagate_upstream_http_status_codes=[400])
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(side_effect=provider_error)
        app = server.setup_webserver()
        server.setup_exception_middleware(app)

        response = TestClient(app).post("/v1/responses", json={"input": "hello", "stream": True})

        assert response.status_code == 400
        assert response.json() == {"error": {"code": "context_length_exceeded"}}

    @pytest.mark.parametrize("endpoint", ["responses", "chat_completions"])
    @pytest.mark.parametrize("status_code", [429, 503])
    def test_exhausted_provider_http_retries_return_server_error(self, endpoint: str, status_code: int) -> None:
        provider_error = ClientResponseError(
            SimpleNamespace(real_url="https://api.openai.com/v1"),
            (),
            status=status_code,
            message="private upstream error details",
        )
        server = self._setup_server(
            propagate_upstream_http_status_codes=[status_code],
            upstream_max_num_tries=1,
            upstream_retry_policy={"max_attempts": 2, "backoff_initial_seconds": 0},
        )
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        client = TestClient(app)

        if endpoint == "responses":
            operation = server._client.create_response = AsyncMock(side_effect=provider_error)
            response = client.post("/v1/responses", json={"input": "hello"})
        else:
            operation = server._client.create_chat_completion = AsyncMock(side_effect=provider_error)
            response = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hello"}]})

        assert response.status_code == 500
        assert "after 2 attempts" in response.text
        assert operation.await_count == 2

    def test_exhausted_retries_keep_the_provider_status_for_capture(self, tmp_path) -> None:
        provider_error = ClientResponseError(
            SimpleNamespace(real_url="https://api.openai.com/v1"),
            (),
            status=429,
            message="rate limited",
        )
        provider_error.response_content = b'{"error":{"code":"rate_limit_exceeded"}}'
        server = self._setup_server(
            upstream_max_num_tries=1,
            upstream_retry_policy={"max_attempts": 2, "backoff_initial_seconds": 0},
        )
        server.server_client.global_config_dict = {
            "observability_enabled": True,
            "model_call_capture_dir": str(tmp_path),
        }
        server._client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._client.create_response = AsyncMock(side_effect=provider_error)
        app = server.setup_webserver()
        server.setup_exception_middleware(app)

        response = TestClient(app).post("/ng-rollout/exhausted/v1/responses", json={"input": "hello"})

        assert response.status_code == 500
        assert "after 2 attempts" in response.text
        [call] = read_model_call_records(CaptureStore(tmp_path), "exhausted")
        assert (call.status_code, call.error_category) == (429, "rate_limit")
        assert "rate_limit_exceeded" in call.response_raw

    @pytest.mark.parametrize("propagate_status_codes", [[], [400], [429]])
    async def test_exhausted_retries_wrap_http_errors_even_with_matching_propagation(
        self, propagate_status_codes
    ) -> None:
        provider_error = ClientResponseError(
            SimpleNamespace(real_url="https://api.openai.com/v1"),
            (),
            status=429,
            message="rate limited",
        )
        server = self._setup_server(
            propagate_upstream_http_status_codes=propagate_status_codes,
            upstream_max_num_tries=1,
            upstream_retry_policy={"max_attempts": 2, "backoff_initial_seconds": 0},
        )
        operation = AsyncMock(side_effect=provider_error)

        with pytest.raises(RuntimeError, match="after 2 attempts") as exc_info:
            await server._call_upstream(operation)

        assert exc_info.value.__cause__ is provider_error
        assert operation.await_count == 2

    @pytest.mark.asyncio
    async def test_retry_policy_stops_after_configured_provider_attempts(
        self,
        monkeypatch: MonkeyPatch,
    ) -> None:
        sleeps = []

        async def fake_sleep(seconds):
            sleeps.append(seconds)

        monkeypatch.setattr(openai_model_module.asyncio, "sleep", fake_sleep)
        monkeypatch.setattr(
            openai_model_module.random,
            "uniform",
            lambda _low, _high: 0.0,
        )
        server = self._setup_server(
            upstream_retry_policy=PROVIDER_RETRY_POLICY,
            upstream_max_num_tries=1,
        )
        calls = 0

        async def always_fails():
            nonlocal calls
            calls += 1
            raise RuntimeError("transient")

        with pytest.raises(RuntimeError, match="after 11 attempts"):
            await server._call_upstream(always_fails)

        assert calls == 11
        assert sleeps == [
            0.0,
            1.0,
            0.0,
            2.0,
            0.0,
            4.0,
            0.0,
            8.0,
            0.0,
            16.0,
            0.0,
            32.0,
            0.0,
            64.0,
            0.0,
            128.0,
            0.0,
            256.0,
            0.0,
            512.0,
            0.0,
        ]

    @pytest.mark.parametrize(
        "pre_request_jitter_seconds",
        [(-0.1, 0.2), (0.2, 0.1)],
    )
    def test_retry_policy_rejects_invalid_pre_request_jitter(
        self,
        pre_request_jitter_seconds: tuple[float, float],
    ) -> None:
        with pytest.raises(ValueError, match="nonnegative, ordered"):
            UpstreamRetryPolicy(
                pre_request_jitter_seconds=pre_request_jitter_seconds,
            )


class TestRefusedProviderConnection:
    """A provider endpoint that refuses connections must fail the call, not retry it forever."""

    @staticmethod
    def _closed_port() -> int:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            return listener.getsockname()[1]

    @pytest.fixture
    async def attempts(self, monkeypatch: MonkeyPatch):
        """Route Gym's outbound requests through a real aiohttp session that records each attempt.

        Past 10 attempts it fails the test, so a retry loop that never stops fails instead of hanging. `fail()`
        raises a BaseException, which the retry loop's `except Exception` cannot catch.
        """
        attempts: list[str] = []
        session = aiohttp.ClientSession()
        send = session.request

        async def request(method: str, url: str, **kwargs):
            attempts.append(url)
            if len(attempts) > 10:
                pytest.fail("connection retry loop did not stop")
            return await send(method, url, **kwargs)

        session.request = request
        monkeypatch.setattr("nemo_gym.client.http_client.get_global_aiohttp_client", lambda: session)
        yield attempts
        await session.close()

    def _setup_server(self, port: int, **kwargs) -> SimpleModelServer:
        config = SimpleModelServerConfig(
            host="0.0.0.0",
            port=8081,
            openai_base_url=f"http://127.0.0.1:{port}/v1",
            openai_api_key="dummy_key",  # pragma: allowlist secret
            openai_model="dummy_model",
            entrypoint="",
            name="judge_model_server",
            **kwargs,
        )
        return SimpleModelServer(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))

    @pytest.mark.parametrize("max_http_attempts", [3, 5])
    async def test_refused_connection_stops_after_max_http_attempts(
        self, attempts: list[str], max_http_attempts: int
    ) -> None:
        server = self._setup_server(self._closed_port(), max_http_attempts=max_http_attempts)

        with pytest.raises(aiohttp.ClientConnectorError):
            await server.responses(NeMoGymResponseCreateParamsNonStreaming(input="hello"))

        assert len(attempts) == max_http_attempts

    async def test_single_attempt_mode_still_makes_one_connection_attempt(self, attempts: list[str]) -> None:
        server = self._setup_server(self._closed_port(), upstream_max_num_tries=1)

        with pytest.raises(aiohttp.ClientConnectorError):
            await server.responses(NeMoGymResponseCreateParamsNonStreaming(input="hello"))

        assert len(attempts) == 1

    async def test_refused_connection_returns_server_error_with_the_cause(self, attempts: list[str]) -> None:
        server = self._setup_server(self._closed_port())
        app = server.setup_webserver()
        server.setup_exception_middleware(app)

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://judge") as client:
            response = await client.post("/v1/responses", json={"input": "hello"})

        assert response.status_code == 500
        assert "ClientConnectorError" in response.text
        assert len(attempts) == 3
