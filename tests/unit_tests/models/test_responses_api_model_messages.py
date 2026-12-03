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
"""Tests for the default ``/v1/messages`` route on ``SimpleResponsesAPIModel``.

Every Gym model server inherits an Anthropic Messages endpoint that maps Messages <-> Responses
around the server's own ``responses()``. Minimal servers cover both ``responses()`` signatures
and native-cause capture reconstruction.
"""

import asyncio
import json
from time import time
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from aiohttp import ClientResponseError
from fastapi import Body, HTTPException, Request
from fastapi.testclient import TestClient

from nemo_gym.client.server_client import ServerClient
from nemo_gym.core.responses_api_types import (
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.models.base_responses_api_model import (
    PROPAGATED_REFUSAL_CODE_ATTRIBUTE,
    BaseResponsesAPIModelConfig,
    SimpleResponsesAPIModel,
)
from nemo_gym.models.model_call_capture import _parse_sse_events, _reconstruct_anthropic_sse
from nemo_gym.models.token_capture.records import CONTEXT_LENGTH_EXCEEDED_ERROR_CODE


def _build_response(text: str, model: str = "downstream-model") -> NeMoGymResponse:
    return NeMoGymResponse(
        id=f"resp_{uuid4().hex}",
        created_at=int(time()),
        model=model,
        object="response",
        output=[
            {
                "type": "message",
                "id": f"msg_{uuid4().hex}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        tool_choice="auto",
        parallel_tool_calls=True,
        tools=[],
    )


class _BodyOnlyModel(SimpleResponsesAPIModel):
    """A server whose responses() takes only `body` (like openai_model)."""

    config: BaseResponsesAPIModelConfig
    last_params: object = None
    model_config = {"arbitrary_types_allowed": True}

    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming = Body()) -> NeMoGymResponse:
        object.__setattr__(self, "last_params", body)
        return _build_response("hi from body-only")

    async def chat_completions(
        self, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()
    ) -> NeMoGymChatCompletion:
        raise NotImplementedError


class _RequestAwareModel(SimpleResponsesAPIModel):
    """A server whose responses() also takes `request` (like vllm_model / azure)."""

    config: BaseResponsesAPIModelConfig
    saw_request: bool = False
    model_config = {"arbitrary_types_allowed": True}

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        object.__setattr__(self, "saw_request", isinstance(request, Request))
        return _build_response("hi from request-aware")

    async def chat_completions(
        self, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()
    ) -> NeMoGymChatCompletion:
        raise NotImplementedError


def _config() -> BaseResponsesAPIModelConfig:
    return BaseResponsesAPIModelConfig(host="0.0.0.0", port=8099, entrypoint="", name="")


def _client(model_cls) -> TestClient:
    server = model_cls(config=_config(), server_client=MagicMock(spec=ServerClient, global_config_dict={}))
    return TestClient(server.setup_webserver()), server


class TestDefaultMessagesRoute:
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("output_config", [None, {"effort": None}, {"effort": "max"}])
    def test_output_config_effort_remains_ignored(self, output_config: object, stream: bool) -> None:
        client, server = _client(_BodyOnlyModel)
        result = client.post(
            "/v1/messages",
            json={
                "model": "synthetic",
                "messages": [],
                "max_tokens": 8,
                "stream": stream,
                "output_config": output_config,
            },
        )
        assert result.status_code == 200
        assert "reasoning" not in server.last_params.model_dump(exclude_unset=True)

    def test_messages_route_registered_alongside_openai_routes(self) -> None:
        server = _BodyOnlyModel(config=_config(), server_client=MagicMock(spec=ServerClient, global_config_dict={}))
        paths = {route.path for route in server.setup_webserver().routes}
        assert {"/v1/messages", "/v1/responses", "/v1/chat/completions"} <= paths

    def test_body_only_responses_signature(self) -> None:
        client, server = _client(_BodyOnlyModel)
        resp = client.post(
            "/v1/messages",
            json={"model": "claude-x", "max_tokens": 32, "messages": [{"role": "user", "content": "hello"}]},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["role"] == "assistant"
        assert data["content"] == [{"type": "text", "text": "hi from body-only"}]
        assert data["model"] == "claude-x"  # request model echoed back
        # the inbound Anthropic request was translated to Responses params before delegating
        assert server.last_params.input[0].content == "hello"
        assert server.last_params.max_output_tokens == 32

    def test_request_aware_responses_signature(self) -> None:
        client, server = _client(_RequestAwareModel)
        resp = client.post(
            "/v1/messages",
            json={"model": "claude-x", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200
        assert resp.json()["content"] == [{"type": "text", "text": "hi from request-aware"}]
        assert server.saw_request is True  # request was forwarded to responses()

    def test_streaming_returns_anthropic_sse(self) -> None:
        client, _ = _client(_BodyOnlyModel)
        resp = client.post(
            "/v1/messages",
            json={
                "model": "claude-x",
                "max_tokens": 8,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = resp.text
        assert "event: message_start" in body
        assert "event: content_block_delta" in body
        assert "event: message_stop" in body


_KEEPALIVE = b": keep-alive\n\n"
_STREAM_BODY = {"model": "claude-x", "max_tokens": 8, "stream": True, "messages": [{"role": "user", "content": "hi"}]}


class _SlowModel(_BodyOnlyModel):
    """Answers after several keepalive intervals of the patched 10 ms."""

    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming = Body()) -> NeMoGymResponse:
        await asyncio.sleep(0.1)
        return _build_response("slow answer")


def _text(chunks: list[str | bytes]) -> str:
    return "".join(chunk.decode() if isinstance(chunk, bytes) else chunk for chunk in chunks)


def _refusal() -> ClientResponseError:
    error = ClientResponseError(MagicMock(), (), status=400, message="Bad Request")
    error.response_content = b'{"error": {"message": "This model\'s maximum context length is 8 tokens."}}'
    setattr(error, PROPAGATED_REFUSAL_CODE_ATTRIBUTE, CONTEXT_LENGTH_EXCEEDED_ERROR_CODE)
    return error


class TestStreamingMessagesKeepalive:
    @pytest.fixture(autouse=True)
    def short_interval(self, monkeypatch) -> None:
        monkeypatch.setattr("nemo_gym.models.base_responses_api_model._MESSAGES_KEEPALIVE_SECONDS", 0.01)

    def test_a_long_call_sends_comments_then_the_whole_message_over_http(self) -> None:
        client, _ = _client(_SlowModel)
        resp = client.post("/v1/messages", json=_STREAM_BODY)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.content.startswith(_KEEPALIVE)
        events = _parse_sse_events(resp.content)
        assert [event["type"] for event in events][0] == "message_start"
        assert events[-1] == {"type": "message_stop"}
        rebuilt = _reconstruct_anthropic_sse(events)
        assert rebuilt["content"] == [{"type": "text", "text": "slow answer"}]
        assert rebuilt["model"] == "claude-x"

    async def test_comments_arrive_while_the_call_runs(self, monkeypatch) -> None:
        _, server = _client(_BodyOnlyModel)
        release = asyncio.Event()

        async def delayed(*args, **kwargs):
            await release.wait()
            return _build_response("answer")

        monkeypatch.setattr(_BodyOnlyModel, "_invoke_responses", delayed)
        response = await server.messages(MagicMock(), dict(_STREAM_BODY))
        stream = response.body_iterator
        assert await asyncio.wait_for(anext(stream), 1) == _KEEPALIVE
        assert await asyncio.wait_for(anext(stream), 1) == _KEEPALIVE
        release.set()
        text = _text([chunk async for chunk in stream if chunk != _KEEPALIVE])
        assert text.startswith("event: message_start\n")
        assert _reconstruct_anthropic_sse(_parse_sse_events(text.encode()))["content"] == [
            {"type": "text", "text": "answer"}
        ]

    @pytest.mark.parametrize("status", [400, 429, 503])
    def test_a_quick_failure_keeps_its_http_status(self, monkeypatch, status: int) -> None:
        client, _ = _client(_BodyOnlyModel)
        monkeypatch.setattr(
            _BodyOnlyModel, "_invoke_responses", AsyncMock(side_effect=HTTPException(status, "backend rejected"))
        )
        resp = client.post("/v1/messages", json=_STREAM_BODY)
        assert resp.status_code == status
        assert resp.json()["detail"] == "backend rejected"

    @pytest.mark.parametrize(
        "error, expected",
        [
            (HTTPException(503, "unavailable"), {"type": "api_error", "message": "HTTP 503: unavailable"}),
            (
                RuntimeError("private backend details"),
                {"type": "api_error", "message": "HTTP 500: Model request failed"},
            ),
            (
                _refusal(),
                {"type": "invalid_request_error", "message": "This model's maximum context length is 8 tokens."},
            ),
        ],
    )
    async def test_a_later_failure_ends_the_stream_with_an_error_event(
        self, monkeypatch, error: Exception, expected: dict
    ) -> None:
        _, server = _client(_BodyOnlyModel)
        release = asyncio.Event()

        async def delayed(*args, **kwargs):
            await release.wait()
            raise error

        monkeypatch.setattr(_BodyOnlyModel, "_invoke_responses", delayed)
        response = await server.messages(MagicMock(), dict(_STREAM_BODY))
        assert await anext(response.body_iterator) == _KEEPALIVE
        release.set()
        rest = [chunk async for chunk in response.body_iterator if chunk != _KEEPALIVE]
        assert len(rest) == 1
        assert rest[0].startswith("event: error\ndata: ")
        assert json.loads(rest[0].split("data: ", 1)[1]) == {"type": "error", "error": expected}

    async def test_closing_the_stream_cancels_the_call(self, monkeypatch) -> None:
        _, server = _client(_BodyOnlyModel)
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def delayed(*args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        monkeypatch.setattr(_BodyOnlyModel, "_invoke_responses", delayed)
        response = await server.messages(MagicMock(), dict(_STREAM_BODY))
        await anext(response.body_iterator)
        await asyncio.wait_for(started.wait(), 1)
        await response.body_iterator.aclose()
        assert cancelled.is_set()


def test_anthropic_sse_reconstruction_preserves_zero_native_causes() -> None:
    response = _reconstruct_anthropic_sse(
        [
            {
                "type": "message_start",
                "message": {
                    "id": "message",
                    "type": "message",
                    "role": "assistant",
                    "model": "model",
                    "stop_reason": "end_turn",
                    "native_stop_reason": 0,
                    "native_finish_reason": 0,
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "answer"}},
            {"type": "message_stop"},
        ]
    )
    assert response["stop_reason"] == "end_turn"
    assert response["content"] == [{"type": "text", "text": "answer"}]
    for key in ("native_stop_reason", "native_finish_reason"):
        assert response[key] == 0
        assert type(response[key]) is int
