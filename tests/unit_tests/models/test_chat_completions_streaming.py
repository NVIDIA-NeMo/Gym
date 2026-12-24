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
"""Tests for the streaming Chat Completions dialect on ``SimpleResponsesAPIModel``.

Every Gym model server's ``/v1/chat/completions`` accepts the wire dialect Chat-Completions
streaming harnesses (e.g. the OpenClaw agent PinchBench runs) speak: ``stream: true`` plus a
``stream_options`` block. The request is sanitized onto the strict params model and the complete
response is re-emitted as a synthesized ``chat.completion.chunk`` SSE stream. Non-streaming
requests keep the historical strict-validation behavior.
"""

import asyncio
import json
from pathlib import Path
from time import time
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from nemo_gym.client.server_client import ServerClient
from nemo_gym.core.responses_api_types import (
    CHAT_REQUEST_PROVIDER_EXTENSION_FIELDS,
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.models.base_responses_api_model import BaseResponsesAPIModelConfig, SimpleResponsesAPIModel
from nemo_gym.models.chat_streaming import (
    chat_stream_error_status,
    sanitize_streaming_chat_body,
    synthesize_chat_completion_sse,
)
from nemo_gym.models.model_call_capture import (
    CaptureStore,
    ModelCallCaptureConfig,
    _parse_sse_events,
    _reconstruct_chat_sse,
    install_model_call_capture,
    reconstruct_upstream_chat_completion,
)


def test_reconstruct_upstream_requires_terminal_marker_and_keeps_token_evidence() -> None:
    identity = {"object": "chat.completion.chunk", "id": "chatcmpl-test", "model": "test", "created": 2026}
    events = [
        {
            "prompt_token_ids": [1, 2],
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "reasoning_content": "Reasoning."}, "token_ids": [3]}
            ],
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "Answer."},
                    "token_ids": [4],
                    "logprobs": {"content": [{"token": "token_id:4", "logprob": -0.5}]},
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 2}},
    ]
    body = "".join("data: " + json.dumps(identity | event) + "\n\n" for event in events).encode()
    with pytest.raises(ValueError, match="terminal marker"):
        reconstruct_upstream_chat_completion(body)
    result = reconstruct_upstream_chat_completion(body + b"data: [DONE]\n\n")
    assert result["prompt_token_ids"] == [1, 2]
    assert result["choices"][0]["token_ids"] == [3, 4]
    assert result["choices"][0]["logprobs"]["content"] == [{"token": "token_id:4", "logprob": -0.5}]
    assert result["choices"][0]["message"] == {
        "role": "assistant",
        "content": "Answer.",
        "reasoning_content": "Reasoning.",
    }
    assert result["choices"][0]["finish_reason"] == "stop"


def _completion(
    *,
    content=None,
    tool_calls=None,
    reasoning=None,
    refusal=None,
    finish_reason="stop",
    stop_reason=None,
    usage=None,
    choices=None,
) -> NeMoGymChatCompletion:
    if choices is None:
        message = {"role": "assistant", "content": content}
        if reasoning:
            message["reasoning_content"] = reasoning
        if refusal is not None:
            message["refusal"] = refusal
        if tool_calls:
            message["tool_calls"] = tool_calls
        choices = [{"index": 0, "finish_reason": finish_reason, "message": message}]
        if stop_reason is not None:
            choices[0]["stop_reason"] = stop_reason
    data = {
        "id": f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion",
        "created": int(time()),
        "model": "downstream-model",
        "choices": choices,
    }
    if usage is not None:
        data["usage"] = usage
    return NeMoGymChatCompletion.model_validate(data)


_USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
_TOOL_CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"SF"}'}}


def _events(sse_text: str) -> list[dict]:
    """Parse the JSON ``data:`` payloads out of a chat SSE stream (excluding the ``[DONE]`` marker)."""
    events = []
    for block in sse_text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                payload = line[len("data: ") :]
                if payload == "[DONE]":
                    continue
                events.append(json.loads(payload))
    return events


class TestSanitizeStreamingChatBody:
    def test_drops_stream_and_stream_options(self) -> None:
        cleaned, include_usage = sanitize_streaming_chat_body(
            {"messages": [], "stream": True, "stream_options": {"include_usage": True}}
        )
        assert set(cleaned) == {"messages"}
        assert include_usage is True
        NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(cleaned)

    def test_include_usage_false_by_default(self) -> None:
        _, include_usage = sanitize_streaming_chat_body({"messages": [], "stream": True})
        assert include_usage is False

    def test_include_usage_false_when_flag_unset(self) -> None:
        _, include_usage = sanitize_streaming_chat_body(
            {"messages": [], "stream": True, "stream_options": {"include_usage": False}}
        )
        assert include_usage is False

    def test_drops_unknown_top_level_fields(self) -> None:
        cleaned, _ = sanitize_streaming_chat_body(
            {"messages": [], "stream": True, "client_bookkeeping": {"x": 1}, "temperature": 0.5}
        )
        assert set(cleaned) == {"messages", "temperature"}
        NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(cleaned)

    def test_drops_provider_extension_fields(self) -> None:
        # The non-streaming schema accepts these; the streaming path keeps dropping them, including
        # values the strict schema would reject (e.g. ``thinking: true``).
        extensions = {
            "chat_template_kwargs": {"enable_thinking": True},
            "thinking": True,
            "output_config": {"effort": "high"},
        }
        assert set(extensions) == CHAT_REQUEST_PROVIDER_EXTENSION_FIELDS
        cleaned, _ = sanitize_streaming_chat_body({"messages": [], "stream": True, **extensions})
        assert set(cleaned) == {"messages"}
        NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(cleaned)

    def test_keeps_known_sampling_and_tool_fields(self) -> None:
        body = {
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "temperature": 0.7,
            "max_tokens": 128,
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
                }
            ],
        }
        cleaned, _ = sanitize_streaming_chat_body(body)
        params = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(cleaned)
        assert params.temperature == 0.7
        assert params.max_tokens == 128
        assert params.tools[0]["function"]["name"] == "get_weather"

    def test_does_not_mutate_caller_body(self) -> None:
        body = {"messages": [], "stream": True, "stream_options": {"include_usage": True}}
        sanitize_streaming_chat_body(body)
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}


class TestSynthesizeChatSSE:
    def test_text_event_sequence(self) -> None:
        completion = _completion(content="hello world", usage=_USAGE).model_dump(mode="json")
        text = "".join(synthesize_chat_completion_sse(completion))
        assert text.endswith("data: [DONE]\n\n")
        events = _events(text)
        # role delta first, terminal finish_reason last
        assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
        assert events[0]["object"] == "chat.completion.chunk"
        assert events[-1]["choices"][0]["finish_reason"] == "stop"
        assert events[-1]["choices"][0]["delta"] == {}
        # every chunk shares the completion identity
        assert {e["id"] for e in events} == {completion["id"]}

    def test_content_roundtrips_via_capture_reconstructor(self) -> None:
        completion = _completion(content="hello world", usage=_USAGE).model_dump(mode="json")
        text = "".join(synthesize_chat_completion_sse(completion))
        rebuilt = _reconstruct_chat_sse(_parse_sse_events(text.encode()))
        assert rebuilt["choices"][0]["message"]["content"] == "hello world"
        assert rebuilt["choices"][0]["finish_reason"] == "stop"

    @pytest.mark.parametrize(
        ("stop_reason", "native_finish_reason"),
        [(None, None), (0, None), (11, None), ("repetition_detected", None), (None, "repetition"), (0, "repetition")],
    )
    def test_provider_reasons_survive_capture_reconstruction(
        self, stop_reason: str | int | None, native_finish_reason: str | None
    ) -> None:
        terminal = {
            "index": 0,
            "delta": {},
            "finish_reason": "stop",
            "stop_reason": stop_reason,
            "native_finish_reason": native_finish_reason,
        }
        chunks = [
            {"id": "chatcmpl-stopped", "model": "m", "choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"reasoning_content": "Consider."}}]},
            {"choices": [{"delta": {"content": "Retained answer."}}]},
            {"choices": [terminal]},
            {"choices": [], "usage": _USAGE},
        ]
        raw = ("".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n").encode()

        rebuilt = _reconstruct_chat_sse(_parse_sse_events(raw))

        [choice] = rebuilt["choices"]
        assert choice.get("stop_reason") == stop_reason
        assert type(choice.get("stop_reason")) is type(stop_reason)
        assert ("stop_reason" in choice) is (stop_reason is not None)
        assert choice.get("native_finish_reason") == native_finish_reason
        assert type(choice.get("native_finish_reason")) is type(native_finish_reason)
        assert ("native_finish_reason" in choice) is (native_finish_reason is not None)
        assert choice["finish_reason"] == "stop"
        assert choice["message"] == {
            "role": "assistant",
            "content": "Retained answer.",
            "reasoning_content": "Consider.",
        }
        assert rebuilt["id"] == "chatcmpl-stopped"
        assert rebuilt["usage"] == _USAGE

    def test_reasoning_delta_emitted(self) -> None:
        completion = _completion(content="answer", reasoning="let me think").model_dump(mode="json")
        text = "".join(synthesize_chat_completion_sse(completion))
        rebuilt = _reconstruct_chat_sse(_parse_sse_events(text.encode()))
        assert rebuilt["choices"][0]["message"]["reasoning_content"] == "let me think"
        assert rebuilt["choices"][0]["message"]["content"] == "answer"

    @pytest.mark.parametrize("content", [None, "Additional information."])
    def test_refusal_delta_roundtrips(self, content) -> None:
        refusal = "I cannot help with that."
        completion = _completion(content=content, refusal=refusal).model_dump(mode="json")
        text = "".join(synthesize_chat_completion_sse(completion))
        events = _events(text)
        assert any(event["choices"][0]["delta"] == {"refusal": refusal} for event in events)
        assert events[-1]["choices"][0]["finish_reason"] == "stop"
        assert text.endswith("data: [DONE]\n\n")
        rebuilt = _reconstruct_chat_sse(_parse_sse_events(text.encode()))
        assert rebuilt["choices"][0]["message"]["refusal"] == refusal
        assert rebuilt["choices"][0]["message"]["content"] == content

    def test_reconstructor_joins_refusal_fragments(self) -> None:
        events = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"refusal": "I cannot "}}]},
            {"choices": [{"delta": {"refusal": "help with that."}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
        rebuilt = _reconstruct_chat_sse(events)
        assert rebuilt["choices"][0]["message"] == {
            "role": "assistant",
            "content": None,
            "refusal": "I cannot help with that.",
        }

    def test_tool_calls_roundtrip(self) -> None:
        completion = _completion(content=None, tool_calls=[_TOOL_CALL], finish_reason="tool_calls").model_dump(
            mode="json"
        )
        text = "".join(synthesize_chat_completion_sse(completion))
        rebuilt = _reconstruct_chat_sse(_parse_sse_events(text.encode()))
        tool_calls = rebuilt["choices"][0]["message"]["tool_calls"]
        assert tool_calls[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_calls[0]["function"]["arguments"]) == {"city": "SF"}
        assert rebuilt["choices"][0]["finish_reason"] == "tool_calls"
        assert rebuilt["choices"][0]["message"]["content"] is None

    def test_no_content_chunk_when_content_empty(self) -> None:
        completion = _completion(content=None, tool_calls=[_TOOL_CALL], finish_reason="tool_calls").model_dump(
            mode="json"
        )
        events = _events("".join(synthesize_chat_completion_sse(completion)))
        assert all("content" not in e["choices"][0]["delta"] for e in events)

    def test_usage_chunk_emitted_only_when_requested(self) -> None:
        completion = _completion(content="hi", usage=_USAGE).model_dump(mode="json")

        without = _events("".join(synthesize_chat_completion_sse(completion, include_usage=False)))
        assert all(e.get("usage") is None for e in without)

        with_usage = _events("".join(synthesize_chat_completion_sse(completion, include_usage=True)))
        usage_chunks = [e for e in with_usage if e.get("usage") is not None]
        assert len(usage_chunks) == 1
        assert usage_chunks[0]["choices"] == []
        assert usage_chunks[0]["usage"]["total_tokens"] == 10

    def test_usage_chunk_skipped_when_usage_absent(self) -> None:
        completion = _completion(content="hi", usage=None).model_dump(mode="json")
        events = _events("".join(synthesize_chat_completion_sse(completion, include_usage=True)))
        assert all(e.get("usage") is None for e in events)

    def test_multiple_choices(self) -> None:
        choices = [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "a"}},
            {"index": 1, "finish_reason": "stop", "message": {"role": "assistant", "content": "b"}},
        ]
        completion = _completion(choices=choices).model_dump(mode="json")
        events = _events("".join(synthesize_chat_completion_sse(completion)))
        seen_indices = {e["choices"][0]["index"] for e in events}
        assert seen_indices == {0, 1}

    def test_empty_choices_still_terminates(self) -> None:
        completion = _completion(choices=[]).model_dump(mode="json")
        text = "".join(synthesize_chat_completion_sse(completion))
        assert text == "data: [DONE]\n\n"


class _EchoChatModel(SimpleResponsesAPIModel):
    """Fake model server capturing the params its chat_completions() receives and echoing input."""

    config: BaseResponsesAPIModelConfig
    last_params: object = None
    model_config = {"arbitrary_types_allowed": True}

    async def chat_completions(
        self, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()
    ) -> NeMoGymChatCompletion:
        object.__setattr__(self, "last_params", body)
        text = "hi"
        for message in body.messages:
            if message.get("role") == "user" and isinstance(message.get("content"), str):
                text = message["content"]
        return _completion(content=text, usage=_USAGE)

    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming = Body()) -> NeMoGymResponse:
        raise NotImplementedError


class _RequestAwareEchoChatModel(_EchoChatModel):
    saw_request: bool = False

    async def chat_completions(
        self, request: Request, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()
    ) -> NeMoGymChatCompletion:
        object.__setattr__(self, "saw_request", isinstance(request, Request))
        return await super().chat_completions(body)


def _client(model_cls) -> tuple[TestClient, SimpleResponsesAPIModel]:
    server = model_cls(
        config=BaseResponsesAPIModelConfig(host="0.0.0.0", port=8099, entrypoint="", name=""),
        server_client=MagicMock(spec=ServerClient, global_config_dict={}),
    )
    return TestClient(server.setup_webserver()), server


class TestChatDispatchRoute:
    @pytest.mark.asyncio
    async def test_keepalives_arrive_before_delayed_backend_answer(self, monkeypatch) -> None:
        monkeypatch.setattr("nemo_gym.models.base_responses_api_model._CHAT_KEEPALIVE_SECONDS", 0.01)
        _, server = _client(_EchoChatModel)
        release = asyncio.Event()

        async def delayed(*args):
            await release.wait()
            return _completion(content="answer", usage=_USAGE)

        monkeypatch.setattr(_EchoChatModel, "_invoke_chat_completions", delayed)
        response = await server.chat_completions_dispatch(
            MagicMock(), {"stream": True, "messages": [], "stream_options": {"include_usage": True}}
        )
        stream = response.body_iterator
        assert response.headers["Cache-Control"] == "no-cache"
        assert response.headers["X-Accel-Buffering"] == "no"
        assert await asyncio.wait_for(anext(stream), 1) == b": keep-alive\n\n"
        assert await asyncio.wait_for(anext(stream), 1) == b": keep-alive\n\n"
        release.set()
        chunks = [chunk async for chunk in stream]
        text = "".join(chunk.decode() if isinstance(chunk, bytes) else chunk for chunk in chunks)
        rebuilt = _reconstruct_chat_sse(_parse_sse_events(text.encode()))
        assert rebuilt["choices"][0]["message"]["content"] == "answer"
        assert rebuilt["usage"]["total_tokens"] == 10
        assert text.endswith("data: [DONE]\n\n")

    @pytest.mark.asyncio
    async def test_closing_stream_cancels_pending_backend(self, monkeypatch) -> None:
        monkeypatch.setattr("nemo_gym.models.base_responses_api_model._CHAT_KEEPALIVE_SECONDS", 0.01)
        _, server = _client(_EchoChatModel)
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def delayed(*args):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        monkeypatch.setattr(_EchoChatModel, "_invoke_chat_completions", delayed)
        response = await server.chat_completions_dispatch(MagicMock(), {"stream": True, "messages": []})
        await anext(response.body_iterator)
        await asyncio.wait_for(started.wait(), 1)
        await response.body_iterator.aclose()
        assert cancelled.is_set()

    @pytest.mark.parametrize("status", [400, 401, 429, 503])
    def test_fast_streaming_backend_failure_preserves_http_status(self, monkeypatch, status) -> None:
        client, _ = _client(_EchoChatModel)
        monkeypatch.setattr(
            _EchoChatModel,
            "_invoke_chat_completions",
            AsyncMock(side_effect=HTTPException(status, "backend rejected request", headers={"Retry-After": "2"})),
        )
        response = client.post("/v1/chat/completions", json={"stream": True, "messages": []})
        assert response.status_code == status
        assert response.json()["detail"] == "backend rejected request"
        assert response.headers["Retry-After"] == "2"

    @pytest.mark.parametrize(
        "error,status,message",
        [
            (HTTPException(429, "rate limited"), 429, "rate limited"),
            (HTTPException(503, "unavailable"), 503, "unavailable"),
            (RuntimeError("private backend details"), 500, "Model request failed"),
        ],
    )
    async def test_delayed_failure_is_terminal_error_with_status(self, monkeypatch, error, status, message) -> None:
        monkeypatch.setattr("nemo_gym.models.base_responses_api_model._CHAT_KEEPALIVE_SECONDS", 0.01)
        _, server = _client(_EchoChatModel)
        release = asyncio.Event()

        async def delayed(*args):
            await release.wait()
            raise error

        monkeypatch.setattr(_EchoChatModel, "_invoke_chat_completions", delayed)
        response = await server.chat_completions_dispatch(MagicMock(), {"stream": True, "messages": []})
        assert await anext(response.body_iterator) == b": keep-alive\n\n"
        release.set()
        events = [event async for event in response.body_iterator]
        assert len(events) == 1
        reported = _events(events[0])[-1]["error"]
        assert reported == {
            "message": f"HTTP {status}: {message}",
            "type": "server_error" if status >= 500 else "invalid_request_error",
            "code": status,
        }
        # A client that keeps the message alone still has the status.
        assert chat_stream_error_status(reported["message"]) == status
        assert "[DONE]" not in events[0]

    @pytest.mark.parametrize(
        "message",
        [
            "This model's maximum context length is 8 tokens.",
            "Upstream HTTP 502: unavailable",
            '"HTTP 500: quoted"',
            # A status outside 400 to 599 is not the status of a failed request.
            "HTTP 200: OK",
            "HTTP 399: below",
            "HTTP 600: above",
            "",
        ],
    )
    def test_message_that_starts_with_no_status_states_none(self, message) -> None:
        assert chat_stream_error_status(message) is None

    @pytest.mark.parametrize("delayed", [False, True])
    async def test_capture_finalization_failure_is_not_hidden_in_sse(self, monkeypatch, delayed) -> None:
        monkeypatch.setattr("nemo_gym.models.base_responses_api_model._CHAT_KEEPALIVE_SECONDS", 0.01)
        _, server = _client(_EchoChatModel)
        release = asyncio.Event()

        async def completion(*args):
            if delayed:
                await release.wait()
            return _completion(content="answer")

        monkeypatch.setattr(_EchoChatModel, "_invoke_chat_completions", completion)
        monkeypatch.setattr(
            _EchoChatModel,
            "_stream_served_response",
            AsyncMock(side_effect=RuntimeError("capture failed")),
        )
        with pytest.raises(RuntimeError, match="capture failed"):
            response = await server.chat_completions_dispatch(MagicMock(), {"stream": True, "messages": []})
            assert delayed
            assert await anext(response.body_iterator) == b": keep-alive\n\n"
            release.set()
            await anext(response.body_iterator)

    async def test_cancel_before_headers_cancels_backend(self, monkeypatch) -> None:
        _, server = _client(_EchoChatModel)
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def delayed(*args):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        monkeypatch.setattr(_EchoChatModel, "_invoke_chat_completions", delayed)
        dispatch = asyncio.create_task(server.chat_completions_dispatch(MagicMock(), {"stream": True, "messages": []}))
        await started.wait()
        dispatch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await dispatch
        assert cancelled.is_set()

    def test_non_streaming_request_returns_plain_json(self) -> None:
        client, server = _client(_EchoChatModel)
        resp = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi there"}]})
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/json")
        assert resp.json()["choices"][0]["message"]["content"] == "hi there"
        assert server.last_params.messages[0]["content"] == "hi there"

    def test_non_streaming_request_still_validates_strictly(self) -> None:
        client, _ = _client(_EchoChatModel)
        resp = client.post("/v1/chat/completions", json={"model": "x"})  # missing required messages
        assert resp.status_code == 422
        assert resp.json()["detail"][0]["loc"][0] == "body"

    def test_non_streaming_request_does_not_forward_outer_tool_call_name(self) -> None:
        client, server = _client(_EchoChatModel)
        resp = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "name": "get_weather",
                                "function": {"name": "get_weather", "arguments": "{}"},
                            }
                        ],
                    }
                ]
            },
        )

        assert resp.status_code == 200
        forwarded = server.last_params.model_dump(exclude_unset=True)["messages"][0]["tool_calls"][0]
        assert "name" not in forwarded
        assert forwarded["function"]["name"] == "get_weather"

    def test_non_streaming_request_does_not_forward_outer_tool_call_index(self) -> None:
        client, server = _client(_EchoChatModel)
        resp = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "index": 0,
                                "function": {"name": "bash", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                ]
            },
        )

        assert resp.status_code == 200
        forwarded = server.last_params.model_dump(exclude_unset=True)["messages"][1]["tool_calls"][0]
        assert forwarded == {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}

    def test_streaming_request_returns_synthesized_sse(self) -> None:
        client, server = _client(_EchoChatModel)
        resp = client.post(
            "/v1/chat/completions",
            json={"stream": True, "messages": [{"role": "user", "content": "hello"}]},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers["Cache-Control"] == "no-cache"
        assert resp.headers["X-Accel-Buffering"] == "no"
        assert resp.text.endswith("data: [DONE]\n\n")
        # the server saw sanitized params (no stream flag reaches the strict model)
        assert server.last_params.stream is None
        rebuilt = _reconstruct_chat_sse(_parse_sse_events(resp.text.encode()))
        assert rebuilt["choices"][0]["message"]["content"] == "hello"

    def test_streaming_request_strips_bookkeeping_and_options(self) -> None:
        client, server = _client(_EchoChatModel)
        resp = client.post(
            "/v1/chat/completions",
            json={
                "stream": True,
                "stream_options": {"include_usage": True},
                "client_bookkeeping": {"cli": "openclaw"},
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert resp.status_code == 200
        # include_usage propagated -> a usage chunk is present
        usage_chunks = [e for e in _events(resp.text) if e.get("usage") is not None]
        assert len(usage_chunks) == 1
        assert usage_chunks[0]["usage"]["total_tokens"] == 10

    @pytest.mark.parametrize("delayed", [False, True])
    @pytest.mark.parametrize("include_usage", [False, True])
    def test_capture_records_usage_the_client_did_not_ask_for(
        self, tmp_path, monkeypatch, include_usage, delayed
    ) -> None:
        if delayed:
            # The answer arrives after the keepalive, so it streams from inside the committed response.
            monkeypatch.setattr("nemo_gym.models.base_responses_api_model._CHAT_KEEPALIVE_SECONDS", 0.01)

            async def slow(*args):
                await asyncio.sleep(0.05)
                return _completion(content="hello", usage=_USAGE)

            monkeypatch.setattr(_EchoChatModel, "_invoke_chat_completions", slow)
        _, server = _client(_EchoChatModel)
        app = server.setup_webserver()
        install_model_call_capture(
            app,
            ModelCallCaptureConfig(observability_enabled=True, model_call_capture_dir=tmp_path),
            model_server_name="srv",
            assistant_message_header=b"x-assistant-message-id",
        )
        resp = TestClient(app).post(
            "/ng-rollout/r1/v1/chat/completions",
            json={
                "stream": True,
                "stream_options": {"include_usage": include_usage},
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

        assert resp.text.startswith(": keep-alive") is delayed
        assert any(e.get("usage") for e in _events(resp.text)) is include_usage
        [exchange] = CaptureStore(tmp_path).read("r1")
        assert exchange["response"]["usage"]["total_tokens"] == _USAGE["total_tokens"]

    @pytest.mark.parametrize(
        ("finish_reason", "stop_reason", "refusal", "include_usage", "native_finish_reason"),
        [
            *(
                ("stop", stop, None, usage, None)
                for stop in (None, 0, 11, "repetition_detected")
                for usage in (False, True)
            ),
            ("repetition", None, None, False, "repetition"),
            ("repetition", 0, None, True, "repetition"),
            ("stop", None, "Cannot help with that request.", False, None),
        ],
    )
    def test_streamed_provider_reasons_survive_capture(
        self,
        tmp_path: Path,
        finish_reason: str,
        stop_reason: str | int | None,
        refusal: str | None,
        include_usage: bool,
        native_finish_reason: str | None,
    ) -> None:
        content = "Retained answer." if refusal is None else None
        completion = _completion(
            content=content,
            reasoning="Consider.",
            refusal=refusal,
            finish_reason=finish_reason,
            stop_reason=stop_reason,
            usage=_USAGE,
        )
        assert completion.choices[0].finish_reason == "stop"
        assert getattr(completion.choices[0], "native_finish_reason", None) == native_finish_reason

        class StoppedChatModel(_EchoChatModel):
            async def chat_completions(
                self, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()
            ) -> NeMoGymChatCompletion:
                return completion

        _, server = _client(StoppedChatModel)
        app = server.setup_webserver()
        install_model_call_capture(
            app,
            ModelCallCaptureConfig(observability_enabled=True, model_call_capture_dir=tmp_path),
            model_server_name="srv",
            assistant_message_header=b"x-assistant-message-id",
        )

        response = TestClient(app).post(
            "/ng-rollout/stopped/v1/chat/completions",
            json={
                "stream": True,
                "stream_options": {"include_usage": include_usage},
                "messages": [{"role": "user", "content": "question"}],
            },
        )

        assert response.status_code == 200
        assert response.text.endswith("data: [DONE]\n\n")
        events = _events(response.text)
        assert any(event.get("usage") for event in events) is include_usage
        choices = [choice for event in events for choice in event["choices"]]
        terminal = choices[-1]
        assert terminal["finish_reason"] == "stop"
        assert terminal["delta"] == {}
        assert terminal.get("stop_reason") == stop_reason
        assert type(terminal.get("stop_reason")) is type(stop_reason)
        assert ("stop_reason" in terminal) is (stop_reason is not None)
        assert terminal.get("native_finish_reason") == native_finish_reason
        assert type(terminal.get("native_finish_reason")) is type(native_finish_reason)
        assert ("native_finish_reason" in terminal) is (native_finish_reason is not None)
        assert all("stop_reason" not in choice for choice in choices[:-1])
        assert all("native_finish_reason" not in choice for choice in choices[:-1])
        [exchange] = CaptureStore(tmp_path).read("stopped")
        assert exchange["response_raw"] == response.text
        [captured] = exchange["response"]["choices"]
        assert captured.get("stop_reason") == stop_reason
        assert type(captured.get("stop_reason")) is type(stop_reason)
        assert ("stop_reason" in captured) is (stop_reason is not None)
        assert captured.get("native_finish_reason") == native_finish_reason
        assert type(captured.get("native_finish_reason")) is type(native_finish_reason)
        assert ("native_finish_reason" in captured) is (native_finish_reason is not None)
        assert captured["finish_reason"] == "stop"
        expected_message = {
            "role": "assistant",
            "content": content,
            "reasoning_content": "Consider.",
        }
        if refusal is not None:
            expected_message["refusal"] = refusal
        assert captured["message"] == expected_message
        assert exchange["response"]["usage"] == completion.usage.model_dump(mode="json")

    def test_streaming_request_invalid_params_returns_422(self) -> None:
        client, _ = _client(_EchoChatModel)
        resp = client.post(
            "/v1/chat/completions",
            json={"stream": True, "messages": [{"role": "user", "content": "hi"}], "temperature": "not-a-number"},
        )
        assert resp.status_code == 422
        assert resp.json()["detail"][0]["loc"][0] == "body"

    def test_dispatch_handles_request_aware_signature(self) -> None:
        client, server = _client(_RequestAwareEchoChatModel)
        resp = client.post(
            "/v1/chat/completions",
            json={"stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200
        assert server.saw_request is True

    @pytest.mark.parametrize("stream_value", ["false", "true", 1])
    def test_malformed_stream_value_stays_on_strict_path(self, stream_value) -> None:
        # Only a genuine boolean True streams; any other value is validated against the strict
        # model, where a non-``Literal[False]`` stream is rejected with a 422, as before.
        client, _ = _client(_EchoChatModel)
        resp = client.post(
            "/v1/chat/completions",
            json={"stream": stream_value, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 422
        assert resp.json()["detail"][0]["loc"][0] == "body"


def _legacy_app() -> TestClient:
    """A FastAPI app with the pre-PR direct typed-body binding, to compare 422 parity against."""
    app = FastAPI()

    async def chat_completions(body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()):
        return {"ok": True}

    app.post("/v1/chat/completions")(chat_completions)
    return TestClient(app)


_BAD_BODIES = [
    {"model": "x"},  # missing required messages
    {"messages": [], "temperature": "not-a-number"},  # wrong scalar type
    {"messages": "not-a-list"},  # messages wrong type
    {"messages": [{"role": "user"}]},  # user message missing required content
]


class Test422Parity:
    """The dispatch's 422 body must be byte-for-byte identical to the pre-PR typed-body binding."""

    @pytest.mark.parametrize("bad", _BAD_BODIES)
    def test_non_streaming_422_matches_legacy(self, bad) -> None:
        legacy, (client, _) = _legacy_app(), _client(_EchoChatModel)
        legacy_resp = legacy.post("/v1/chat/completions", json=bad)
        new_resp = client.post("/v1/chat/completions", json=bad)
        assert legacy_resp.status_code == 422 and new_resp.status_code == 422
        assert new_resp.json()["detail"] == legacy_resp.json()["detail"]

    @pytest.mark.parametrize("bad", _BAD_BODIES)
    def test_streaming_422_matches_legacy(self, bad) -> None:
        # The sanitized streaming body validates through the same path, so its 422 matches too
        # (stream:true is dropped by the sanitizer before validation).
        legacy, (client, _) = _legacy_app(), _client(_EchoChatModel)
        legacy_resp = legacy.post("/v1/chat/completions", json=bad)
        new_resp = client.post("/v1/chat/completions", json={**bad, "stream": True})
        assert legacy_resp.status_code == 422 and new_resp.status_code == 422
        assert new_resp.json()["detail"] == legacy_resp.json()["detail"]


class TestSynthesizeSystemFingerprint:
    def test_system_fingerprint_propagated_into_every_chunk(self) -> None:
        completion = _completion(content="hi", usage=_USAGE).model_dump(mode="json")
        completion["system_fingerprint"] = "fp_abc123"
        events = _events("".join(synthesize_chat_completion_sse(completion)))
        assert events
        assert all(event.get("system_fingerprint") == "fp_abc123" for event in events)
