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
import hashlib
import json
import logging
import os
import socket
import subprocess
import sys
import textwrap
import time
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Union
from unittest.mock import AsyncMock, MagicMock

from aiohttp import ClientConnectorError, ClientResponseError, ClientSession, RequestInfo
from fastapi import HTTPException, Response
from fastapi.testclient import TestClient
from multidict import CIMultiDict, CIMultiDictProxy
from omegaconf import DictConfig, OmegaConf
from pytest import MonkeyPatch, mark, raises
from yarl import URL

import nemo_gym.server_runtime.base_server
from nemo_gym import PARENT_DIR
from nemo_gym.client import SESSION_ID_KEY, NeMoGymAsyncOpenAI, PermanentEndpointError, ServerClient, raise_for_status
from nemo_gym.config import GlobalConfigDictParser, GlobalConfigDictParserConfig
from nemo_gym.core import (
    CHAT_REQUEST_PROVIDER_EXTENSION_FIELDS,
    FailureBoundary,
    FailureHeader,
    ModelCallSampling,
    NeMoGymChatCompletion,
    NeMoGymChatCompletionAssistantMessageForTrainingParam,
    NeMoGymChatCompletionAssistantMessageParam,
    NeMoGymChatCompletionContentPartTextParam,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymChatCompletionMessage,
    NeMoGymChatCompletionMessageForTraining,
    NeMoGymChatCompletionMessageToolCall,
    NeMoGymChatCompletionMessageToolCallFunctionParam,
    NeMoGymChatCompletionMessageToolCallParam,
    NeMoGymChatCompletionSystemMessageParam,
    NeMoGymChatCompletionToolMessageParam,
    NeMoGymChatCompletionUserMessageParam,
    NeMoGymChoice,
    NeMoGymEasyInputMessage,
    NeMoGymFunction,
    NeMoGymFunctionCallOutput,
    NeMoGymFunctionToolParam,
    NeMoGymMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseInput,
    NeMoGymResponseInputText,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputText,
    NeMoGymResponseReasoningItem,
    NeMoGymSummary,
    NgFailureEvent,
    encode_model_sampling,
    rollout_context,
)
from nemo_gym.models import (
    PROPAGATED_REFUSAL_CODE_ATTRIBUTE,
    CaptureStore,
    ChatCompletionsConverter,
    ModelCallCaptureConfig,
    PolicyModelParticipant,
    VLLMWorkerCaptureHandler,
    generation_cut_requester,
    install_model_call_capture,
    make_external_capture_handler,
    start_model_execution,
)
from nemo_gym.models.token_capture import (
    CaptureContext,
    InMemoryLineageStore,
    ParentResolutionStatus,
    TokenCaptureStore,
    reset_token_sink,
    resolve_parent,
    set_token_sink,
)
from nemo_gym.models.token_capture.staging import CaptureAdmission
from nemo_gym.rollouts import is_terminal_failure, read_model_call_records, run_health_checks
from nemo_gym.rollouts.rollout_collection import _agent_request_failure_row
from nemo_gym.rollouts.trajectory_builder import _build_trajectory_record
from nemo_gym.server_runtime import (
    CheckpointRequest,
    GenerationCutInventory,
    GenerationCutPrefixAck,
    GenerationCutReceipt,
)
from nemo_gym.trajectory import ModelCallRecord
from responses_api_agents.simple_agent.app import (
    ModelServerRef,
    ResourcesServerRef,
    SimpleAgent,
    SimpleAgentConfig,
    SimpleAgentRunRequest,
)
from responses_api_models.vllm_model.app import (
    EndpointBindingReleaseRequest,
    VLLMModel,
    VLLMModelConfig,
    _append_transport_io,
    _ContextErrorMiddleware,
    _is_context_length_error,
    _redacted_error_repr,
    _transport_images,
    _transport_log_context,
    apply_sampling_overrides,
    fold_nonleading_system_messages,
    merge_chat_extra_body,
)


# Used for mocking created_at timestamp generation
FIXED_TIME = 1691418000
FIXED_UUID = "123"

_TEST_LINEAGE = InMemoryLineageStore()


def lineage_index():
    return _TEST_LINEAGE.index


def test_strip_hosted_only_tool_fields_pops_strict() -> None:
    body_dict = {
        "tools": [
            {"type": "function", "function": {"name": "get_weather", "strict": True}},
            {"type": "custom", "custom": {"name": "not_a_function"}},
        ]
    }
    VLLMModel._strip_hosted_only_tool_fields(body_dict)
    assert "strict" not in body_dict["tools"][0]["function"]
    assert body_dict["tools"][0]["function"]["name"] == "get_weather"
    assert body_dict["tools"][1] == {"type": "custom", "custom": {"name": "not_a_function"}}

    # Tolerates absent tools.
    VLLMModel._strip_hosted_only_tool_fields({})


def test_tokenize_chat_body_omits_null_message_fields() -> None:
    """A tool-call-only assistant turn reaches /tokenize without `content`, not with `content: None`."""
    tool_call = {"id": "c1", "type": "function", "function": {"name": "search", "arguments": "{}"}}
    body = VLLMModel._get_tokenize_chat_body(
        {
            "model": "m",
            "temperature": 0.5,
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            ],
        }
    )
    assert body == {
        "model": "m",
        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "tool_calls": [tool_call]}],
    }


def test_preprocess_chat_completion_create_params_strips_strict(monkeypatch: MonkeyPatch) -> None:
    server = TestApp()._setup_server(monkeypatch)
    body_dict = {
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "strict": True}}],
    }
    body_dict = server._preprocess_chat_completion_create_params(MagicMock(), body_dict)
    assert "strict" not in body_dict["tools"][0]["function"]


@mark.parametrize("route", ["/v1/chat/completions", "/v1/responses"])
def test_tool_subvideo_and_screenshot_reach_chat_engine(monkeypatch: MonkeyPatch, route: str) -> None:
    server = TestApp()._setup_server(monkeypatch)
    engine = MagicMock(spec=NeMoGymAsyncOpenAI)
    engine.create_chat_completion = AsyncMock(return_value=TestApp._served_completion("done"))
    server._clients = [engine]
    original = "file:///videos/original.mp4"
    clip = "data:video/mp4;base64,Y2xpcA=="
    frame = "data:image/jpeg;base64,ZnJhbWU="
    tool_message = {
        "role": "tool",
        "tool_call_id": "cut-1",
        "content": [
            {"type": "video_url", "video_url": {"url": clip}},
            {"type": "image_url", "image_url": {"url": frame, "detail": "high"}},
        ],
    }
    if route == "/v1/responses":
        body = {
            "input": [
                {"role": "user", "content": [{"type": "input_video", "video_url": original}]},
                {"type": "function_call", "call_id": "cut-1", "name": "cut", "arguments": "{}"},
                {
                    "type": "function_call_output",
                    "call_id": "cut-1",
                    "output": [
                        {"type": "input_video", "video_url": clip},
                        {"type": "input_image", "image_url": frame, "detail": "high"},
                    ],
                },
            ]
        }
    else:
        body = {
            "messages": [
                {"role": "user", "content": [{"type": "video_url", "video_url": {"url": original}}]},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"type": "function", "id": "cut-1", "function": {"name": "cut", "arguments": "{}"}}
                    ],
                },
                tool_message,
            ]
        }
    response = TestClient(server.setup_webserver()).post(route, json=body)
    assert response.status_code == 200, response.text
    engine.create_chat_completion.assert_awaited_once()
    messages = engine.create_chat_completion.await_args.kwargs["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool"]
    assert messages[0]["content"] == [{"type": "video_url", "video_url": {"url": original}}]
    assert messages[1]["tool_calls"][0]["id"] == "cut-1"
    assert messages[2] == tool_message


def test_transport_io_writer_keeps_full_payload(monkeypatch: MonkeyPatch, tmp_path) -> None:
    log_path = tmp_path / "model-io-transport.jsonl"
    monkeypatch.setenv("NEMO_GYM_VLLM_TRANSPORT_LOG", str(log_path))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}},
                {"type": "text", "text": "inspect"},
            ],
        }
    ]

    _append_transport_io(
        {
            "schema_version": 1,
            "event": "transport_request",
            "request_payload": {"messages": messages},
            "embedded_images": _transport_images(messages),
        }
    )

    row = json.loads(log_path.read_text(encoding="utf-8"))
    assert row["request_payload"]["messages"] == messages
    assert row["embedded_images"][0]["decoded_bytes"] == 3


def test_transport_log_context_reads_generic_headers_without_body_fields() -> None:
    request = MagicMock()
    request.headers = {
        "x-nemo-gym-log-run-id": "run-001",
        "x-nemo-gym-log-adapter": "gym",
        "x-nemo-gym-log-sampling-event-id": "sampling-training-001",
        "x-nemo-gym-log-source-group-id": "dataset-group-001",
        "x-nemo-gym-log-rollout-id": "rollout-001",
        "x-nemo-gym-log-group-id": "group-001",
        "x-nemo-gym-log-rollout-index": "4",
        "x-nemo-gym-log-attempt-index": "2",
        "x-nemo-gym-log-task-id": "task-001",
        "x-nemo-gym-log-domain": "chrome",
        "x-nemo-gym-log-task-attempt": "2",
        "x-nemo-gym-log-step": "3",
        "x-nemo-gym-log-parse-attempt": "1",
    }

    assert _transport_log_context(request) == {
        "run_id": "run-001",
        "adapter": "gym",
        "sampling_event_id": "sampling-training-001",
        "source_group_id": "dataset-group-001",
        "rollout_id": "rollout-001",
        "group_id": "group-001",
        "rollout_index": 4,
        "attempt_index": 2,
        "task_id": "task-001",
        "domain": "chrome",
        "task_attempt": 2,
        "step": 3,
        "parse_attempt": 1,
    }


def test_redacted_error_repr_without_request_info() -> None:
    # NeMoGymAsyncOpenAI raises this with no request details after a permanent auth or quota failure.
    error = PermanentEndpointError(request_info=None, history=(), status=401, message="spent key", headers=None)

    assert _redacted_error_repr(error) == (
        "PermanentEndpointError(status=401, message='spent key', method=None, url=None)"
    )


class FakeUUID:
    """Used for mocking UUIDs"""

    hex = FIXED_UUID


COMMON_RESPONSE_PARAMS = dict(
    parallel_tool_calls=True,
    status="completed",
    tool_choice="auto",
)
OPENAI_SDK_OPTIONAL_CHAT_FIELDS = {
    "moderation",
    "prompt_cache_key",
    "prompt_cache_retention",
    "prompt_cache_options",
    "safety_identifier",
    "verbosity",
    *CHAT_REQUEST_PROVIDER_EXTENSION_FIELDS,
}

PARAMETERIZE_DATA = [
    # ----- EasyInputMessageParam: content as a list, id: "ez_list" -----
    (
        [
            NeMoGymEasyInputMessage(
                role="user",
                content=[{"type": "input_text", "text": "hello"}],
                type="message",
            )
        ],
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[
                NeMoGymChatCompletionUserMessageParam(
                    content=[
                        NeMoGymChatCompletionContentPartTextParam(
                            text="hello",
                            type="text",
                        ),
                    ],
                    role="user",
                )
            ],
        ),
        NeMoGymChatCompletion(
            id="chtcmpl-123",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(role="assistant", content="hi :) how are you?"),
                )
            ],
            created=FIXED_TIME,
            model="dummy_model",
            object="chat.completion",
        ),
        NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            created_at=FIXED_TIME,
            model="dummy_model",
            tools=[],
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    role="assistant",
                    status="completed",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            text="hi :) how are you?",
                            type="output_text",
                            annotations=[],
                        )
                    ],
                )
            ],
            object="response",
        ),
    ),
    # ----- EasyInputMessageParam: content as a string, id: "ez_str" -----
    (
        [
            NeMoGymEasyInputMessage(
                role="user",
                content="hello",
                type="message",
            )
        ],
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[
                NeMoGymChatCompletionUserMessageParam(
                    content="hello",
                    role="user",
                )
            ],
        ),
        NeMoGymChatCompletion(
            id="chtcmpl-123",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(role="assistant", content="hi :) how are you?"),
                )
            ],
            created=FIXED_TIME,
            model="dummy_model",
            object="chat.completion",
        ),
        NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            created_at=FIXED_TIME,
            model="dummy_model",
            tools=[],
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    role="assistant",
                    status="completed",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            text="hi :) how are you?",
                            type="output_text",
                            annotations=[],
                        )
                    ],
                )
            ],
            object="response",
        ),
    ),
    # ----- EasyInputMessageParam: content as a string, id: "str_only" -----
    (
        "hello",
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[
                NeMoGymChatCompletionUserMessageParam(
                    content=[
                        NeMoGymChatCompletionContentPartTextParam(
                            type="text",
                            text="hello",
                        )
                    ],
                    role="user",
                )
            ],
        ),
        NeMoGymChatCompletion(
            id="chtcmpl-123",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(role="assistant", content="hi :) how are you?"),
                )
            ],
            created=FIXED_TIME,
            model="dummy_model",
            object="chat.completion",
        ),
        NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            created_at=FIXED_TIME,
            model="dummy_model",
            tools=[],
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    role="assistant",
                    status="completed",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            text="hi :) how are you?",
                            type="output_text",
                            annotations=[],
                        )
                    ],
                )
            ],
            object="response",
        ),
    ),
    # ----- Message, id: "input_msg" -----
    (
        [
            NeMoGymMessage(
                content=[
                    {
                        "text": "hello",
                        "type": "input_text",
                    }
                ],
                role="user",
                status="completed",
                type="message",
            )
        ],
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[
                NeMoGymChatCompletionUserMessageParam(
                    content=[NeMoGymChatCompletionContentPartTextParam(type="text", text="hello")],
                    role="user",
                )
            ],
        ),
        NeMoGymChatCompletion(
            id="chtcmpl-123",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(role="assistant", content="hi :) how are you?"),
                )
            ],
            created=FIXED_TIME,
            model="dummy_model",
            object="chat.completion",
        ),
        NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            created_at=FIXED_TIME,
            model="dummy_model",
            tools=[],
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    role="assistant",
                    status="completed",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            text="hi :) how are you?",
                            type="output_text",
                            annotations=[],
                        )
                    ],
                )
            ],
            object="response",
        ),
    ),
    # ----- ResponseFunctionToolCallParam, id: "tc" -----
    (
        [
            NeMoGymResponseFunctionToolCall(
                arguments='{"city":"San Francisco"}',
                call_id="call_123",
                name="get_weather",
                type="function_call",
                id="func_123",
                status="completed",
            )
        ],
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[
                NeMoGymChatCompletionAssistantMessageParam(
                    content=None,
                    role="assistant",
                    tool_calls=[
                        NeMoGymChatCompletionMessageToolCallParam(
                            id="call_123",
                            type="function",
                            function=NeMoGymChatCompletionMessageToolCallFunctionParam(
                                arguments='{"city":"San Francisco"}',
                                name="get_weather",
                            ),
                        )
                    ],
                )
            ],
        ),
        NeMoGymChatCompletion(
            id="chtcmpl-123",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content="Getting the weather for San Francisco, CA..",
                        tool_calls=[
                            NeMoGymChatCompletionMessageToolCall(
                                id="call_123",
                                function=NeMoGymFunction(
                                    name="get_weather",
                                    arguments='{"city":"San Francisco"}',
                                ),
                                type="function",
                            )
                        ],
                    ),
                )
            ],
            created=FIXED_TIME,
            model="dummy_model",
            object="chat.completion",
        ),
        NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            created_at=FIXED_TIME,
            model="dummy_model",
            tools=[],
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    role="assistant",
                    status="completed",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            text="Getting the weather for San Francisco, CA..",
                            type="output_text",
                            annotations=[],
                        )
                    ],
                ),
                NeMoGymResponseFunctionToolCall(
                    arguments='{"city":"San Francisco"}',
                    call_id="call_123",
                    name="get_weather",
                    type="function_call",
                    id="call_123",
                    status="completed",
                ),
            ],
            object="response",
        ),
    ),
    # ----- FunctionCallOutput, id: "fc_output" -----
    (
        [
            NeMoGymFunctionCallOutput(
                call_id="call_123",
                output='{"temperature": 65, "condition": "partly cloudy", "humidity": 72}',
                type="function_call_output",
            )
        ],
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[
                NeMoGymChatCompletionToolMessageParam(
                    content='{"temperature": 65, "condition": "partly cloudy", "humidity": 72}',
                    role="tool",
                    tool_call_id="call_123",
                )
            ],
        ),
        NeMoGymChatCompletion(
            id="chtcmpl-123",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content="It is 65 degrees Fahrenheit with 72% humidity in SF",
                    ),
                )
            ],
            created=FIXED_TIME,
            model="dummy_model",
            object="chat.completion",
        ),
        NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            created_at=FIXED_TIME,
            model="dummy_model",
            tools=[],
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    role="assistant",
                    status="completed",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            text="It is 65 degrees Fahrenheit with 72% humidity in SF",
                            type="output_text",
                            annotations=[],
                        )
                    ],
                )
            ],
            object="response",
        ),
    ),
    # ----- ResponseReasoningItemParam, id: "rzning" -----
    (
        [
            NeMoGymResponseReasoningItem(
                id="rs_123",
                summary=[
                    NeMoGymSummary(
                        text="I have identified the city as San Francisco based on user input.",
                        type="summary_text",
                    )
                ],
                type="reasoning",
                status="completed",
            )
        ],
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[
                NeMoGymChatCompletionAssistantMessageParam(
                    role="assistant",
                    content="<think>I have identified the city as San Francisco based on user input.</think>",
                )
            ],
        ),
        NeMoGymChatCompletion(
            id="chtcmpl-123",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content="<think>I have identified the city as San Francisco based on user input.</think>",
                    ),
                )
            ],
            created=FIXED_TIME,
            model="dummy_model",
            object="chat.completion",
        ),
        NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            created_at=FIXED_TIME,
            model="dummy_model",
            tools=[],
            output=[
                NeMoGymResponseReasoningItem(
                    id="rs_123",
                    type="reasoning",
                    summary=[
                        NeMoGymSummary(
                            text="I have identified the city as San Francisco based on user input.",
                            type="summary_text",
                        )
                    ],
                    status="completed",
                ),
            ],
            object="response",
        ),
    ),
    # ----- Multi-reasoning, id: "multi_rzning" -----
    (
        [
            NeMoGymResponseReasoningItem(
                id="rs_123",
                summary=[
                    NeMoGymSummary(
                        text="I'll first think about the user's question.",
                        type="summary_text",
                    ),
                    NeMoGymSummary(text="Then I will answer.", type="summary_text"),
                ],
                type="reasoning",
                status="completed",
            )
        ],
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[
                NeMoGymChatCompletionAssistantMessageParam(
                    role="assistant",
                    content="<think>I'll first think about the user's question.</think><think>Then I will answer.</think>",
                )
            ],
        ),
        NeMoGymChatCompletion(
            id="chtcmpl-123",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content="<think>I'll first think about the user's question.</think><think>Then I will answer.</think>Hello!",
                    ),
                )
            ],
            created=FIXED_TIME,
            model="dummy_model",
            object="chat.completion",
        ),
        NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            created_at=FIXED_TIME,
            model="dummy_model",
            tools=[],
            output=[
                NeMoGymResponseReasoningItem(
                    id="rs_123",
                    type="reasoning",
                    summary=[
                        NeMoGymSummary(
                            text="I'll first think about the user's question.",
                            type="summary_text",
                        ),
                        NeMoGymSummary(
                            text="Then I will answer.",
                            type="summary_text",
                        ),
                    ],
                    status="completed",
                ),
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    role="assistant",
                    status="completed",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            text="Hello!",
                            type="output_text",
                            annotations=[],
                        )
                    ],
                ),
            ],
            object="response",
        ),
    ),
    # ----- ResponseOutputMessageParam, id: "output_msg" -----
    (
        [
            NeMoGymResponseOutputMessage(
                id="msg_123",
                role="assistant",
                content=[
                    NeMoGymResponseOutputText(
                        text="Hello! How can I assist you today?",
                        type="output_text",
                        annotations=[],
                    )
                ],
                type="message",
                status="completed",
            )
        ],
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[
                NeMoGymChatCompletionAssistantMessageParam(
                    role="assistant",
                    content="Hello! How can I assist you today?",
                )
            ],
        ),
        NeMoGymChatCompletion(
            id="chtcmpl-123",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content="By the way, I can give you the current weather if you provide a city and region.",
                    ),
                )
            ],
            created=FIXED_TIME,
            model="dummy_model",
            object="chat.completion",
        ),
        NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            created_at=FIXED_TIME,
            model="dummy_model",
            tools=[],
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    role="assistant",
                    status="completed",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            text="By the way, I can give you the current weather if you provide a city and region.",
                            type="output_text",
                            annotations=[],
                        )
                    ],
                )
            ],
            object="response",
        ),
    ),
]


def _engine_bad_request_error(message: str, status: int = 400) -> ClientResponseError:
    """Build an engine refusal in vLLM's error format: a JSON body with a top-level message and integer code."""
    request_info = MagicMock(real_url="http://vllm.test/v1/chat/completions")
    error = ClientResponseError(request_info, (), status=status, message="Bad Request")
    error.response_content = json.dumps(
        {"object": "error", "message": message, "type": "BadRequestError", "param": None, "code": status}
    ).encode()
    return error


@mark.parametrize(
    "status, message",
    [
        (400, "Unknown tool schema"),
        (401, "The decoder prompt is longer than the maximum model length"),
        (500, "CUDA unspecified launch failure"),
        (500, "The decoder prompt is longer than the maximum model length"),
    ],
)
def test_context_normalization_preserves_unrelated_provider_failures(status, message):
    error = ClientResponseError(MagicMock(), (), status=status)
    error.response_content = json.dumps({"error": {"message": message}}).encode()
    assert not _is_context_length_error(error)


class TestApp:
    @mark.parametrize(
        "status, code", [(429, "insufficient_quota"), (401, "invalid_api_key"), (403, "invalid_api_token")]
    )
    @mark.parametrize("use_completions_api", [False, True])
    def test_permanent_endpoint_failure_preserves_http_contract(
        self, monkeypatch: MonkeyPatch, status: int, code: str, use_completions_api: bool
    ) -> None:
        server = self._setup_server(monkeypatch)
        server.config.use_completions_api = use_completions_api
        error = PermanentEndpointError(MagicMock(), (), status=status, message="upstream permanent failure")
        error.response_content = json.dumps({"error": {"code": code}}).encode()
        client = MagicMock(spec=NeMoGymAsyncOpenAI)
        client.create_chat_completion = AsyncMock(side_effect=error)
        client.create_completion = AsyncMock(side_effect=error)
        server._clients = [client]
        app = server.setup_webserver()
        server.setup_exception_middleware(app)

        response = TestClient(app).post(
            "/v1/chat/completions",
            json={"model": "dummy_model", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )

        assert response.status_code == status
        assert response.json() == {"error": {"code": code}}
        used = client.create_completion if use_completions_api else client.create_chat_completion
        unused = client.create_chat_completion if use_completions_api else client.create_completion
        used.assert_awaited_once()
        unused.assert_not_called()

    def _setup_server(
        self,
        monkeypatch: MonkeyPatch,
        *,
        propagate_context_overflow_errors: bool = False,
        use_completions_api: bool = False,
        external_staging_backend: str | None = None,
        route_around_failing_endpoints: bool = False,
        endpoint_failure_threshold: int = 3,
        endpoint_retry_after_s: float = 60.0,
        endpoint_selection: str = "hash",
        session_move_margin: int | None = None,
        forward_session_id_as_conversation_id: bool = False,
        session_key_headers: list[str] | None = None,
        return_token_id_information: bool = False,
        dynamo_frontend: bool = False,
    ):
        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8081,
            base_url="http://api.openai.com/v1",
            api_key="dummy_key",  # pragma: allowlist secret
            model="dummy_model",
            entrypoint="",
            name="",
            return_token_id_information=return_token_id_information,
            dynamo_frontend=dynamo_frontend,
            uses_reasoning_parser=False,
            propagate_context_overflow_errors=propagate_context_overflow_errors,
            use_completions_api=use_completions_api,
            route_around_failing_endpoints=route_around_failing_endpoints,
            endpoint_failure_threshold=endpoint_failure_threshold,
            endpoint_retry_after_s=endpoint_retry_after_s,
            endpoint_selection=endpoint_selection,
            session_move_margin=session_move_margin,
            forward_session_id_as_conversation_id=forward_session_id_as_conversation_id,
            session_key_headers=session_key_headers or [],
        )

        get_global_config_dict_mock = MagicMock()
        get_global_config_dict_mock.return_value = dict()
        monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", get_global_config_dict_mock)

        global_config = {}
        if external_staging_backend is not None:
            global_config = {
                "token_id_capture": {
                    "enabled": True,
                    "external_staging": True,
                    "external_staging_backend": external_staging_backend,
                    "rebuild_response": False,
                }
            }
        return VLLMModel(
            config=config,
            server_client=MagicMock(spec=ServerClient, global_config_dict=global_config),
        )

    async def test_sanity(self, monkeypatch: MonkeyPatch) -> None:
        assert not self._setup_server(monkeypatch).config.propagate_context_overflow_errors

    @mark.parametrize("propagate", [False, True])
    @mark.parametrize("responses_api", [False, True])
    @mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
    @mark.parametrize(
        "error_content, expected_code, expected_param",
        [
            # The two refusals vLLM 0.29.0 issues when the window is full: the renderer's prompt-plus-
            # output check (vllm/renderers/params.py) and the max-tokens resolution's prompt-only check
            # (vllm/entrypoints/serve/utils/api_utils.py). Both bodies nest the message under "error"
            # with the integer code 400 (vLLM 0.10.1 and later).
            (
                json.dumps(
                    {
                        "error": {
                            "message": (
                                "This model's maximum context length is 32768 tokens. However, you requested 256 "
                                "output tokens and your prompt contains 32818 input tokens, for a total of 33074 "
                                "tokens. Please reduce the length of the input prompt or the number of requested "
                                "output tokens."
                            ),
                            "type": "BadRequestError",
                            "param": "input_tokens",
                            "code": 400,
                        }
                    }
                ).encode(),
                "context_length_exceeded",
                "input_tokens",
            ),
            (
                b'{"error":{"message":"Input length (32818) exceeds model\'s maximum context length (32768).",'
                b'"type":"BadRequestError","param":null,"code":400}}',
                "context_length_exceeded",
                None,
            ),
            # The engine's own check, which names the model length rather than the context length.
            (
                b'{"error":{"message":"The decoder prompt (length 32818) is longer than the maximum model length '
                b'of 32768. Make sure that max_model_len is no smaller than the number of text tokens.",'
                b'"type":"BadRequestError","param":null,"code":400}}',
                "context_length_exceeded",
                None,
            ),
            # llama.cpp names the refusal by type, not by phrase.
            (
                b'{"error":{"type":"exceed_context_size_error","message":"request too long","code":400}}',
                "context_length_exceeded",
                None,
            ),
            # An invalid output-token parameter is a length refusal too, but compaction would not fix
            # it, so the envelope carries no overflow code.
            (
                b'{"error":{"message":"max_tokens must be at least 1, got 0.","type":"BadRequestError",'
                b'"param":null,"code":400}}',
                None,
                None,
            ),
            (
                b'{"error":{"message":"max_completion_tokens=40000 cannot be greater than max_model_len (32768).",'
                b'"type":"BadRequestError","param":null,"code":400}}',
                None,
                None,
            ),
        ],
        ids=["prompt-plus-output", "prompt-only", "decoder-prompt", "llamacpp", "max-tokens", "max-completion-tokens"],
    )
    def test_context_overflow_propagation_flag(
        self,
        monkeypatch: MonkeyPatch,
        propagate: bool,
        responses_api: bool,
        use_completions_api: bool,
        error_content: bytes,
        expected_code: str | None,
        expected_param: str | None,
    ) -> None:
        server = self._setup_server(monkeypatch, propagate_context_overflow_errors=propagate)
        server.config.use_completions_api = use_completions_api
        request_info = MagicMock(real_url="http://vllm.test/v1/chat/completions")
        error = ClientResponseError(request_info, (), status=400, message="Bad Request")
        error.response_content = error_content
        model = NgFailureEvent(
            boundary=FailureBoundary.MODEL,
            failure_kind="model_request_error",
            failure_reason="HTTP 400 from the model",
            operation="model_request",
            http_status=400,
        )
        error.__cause__ = model
        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=error)
        mock_client.create_completion = AsyncMock(side_effect=error)
        server._clients = [mock_client]

        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        response = TestClient(app).post(
            "/v1/responses" if responses_api else "/v1/chat/completions",
            json={"model": "dummy_model", "input": [{"role": "user", "content": "hi"}]}
            if responses_api
            else {"model": "dummy_model", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )

        if propagate:
            # The engine's message and param are preserved verbatim inside OpenAI's error envelope.
            # vLLM's raw body carries the integer 400 as its code, which OpenAI-compatible harnesses
            # cannot match; the string code tells them whether compacting the prompt is the remedy.
            assert response.status_code == 400
            assert response.json() == {
                "error": {
                    "message": json.loads(error_content)["error"]["message"],
                    "type": "invalid_request_error",
                    "param": expected_param,
                    "code": expected_code,
                }
            }
            # The refusal ends the request: the reply names the model failure that caused it.
            report = FailureHeader.decode(response.headers)
            assert report is not None and report.failure_id == model.event_id
        else:
            assert response.status_code == 200
            assert FailureHeader.decode(response.headers) is None
            if responses_api:
                assert response.json()["incomplete_details"] == {"reason": "max_output_tokens"}
                assert response.json()["usage"]["input_tokens"] == 0
                assert response.json()["usage"]["output_tokens"] == 0
                assert response.json()["usage"]["total_tokens"] == 0
                assert response.json()["usage"]["input_tokens_details"]["cached_tokens"] == 0
                assert response.json()["usage"]["output_tokens_details"]["reasoning_tokens"] == 0
                assert response.json()["metadata"]["nemo_gym_context_window_exceeded"] == "true"
            else:
                assert '"finish_reason": "length"' in response.text

        used_method = mock_client.create_completion if use_completions_api else mock_client.create_chat_completion
        unused_method = mock_client.create_chat_completion if use_completions_api else mock_client.create_completion
        used_method.assert_awaited_once()
        unused_method.assert_not_awaited()

    def test_streaming_responses_context_overflow_is_an_http_400_before_the_stream(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Generation is buffered, so nothing has been sent when the engine refuses: the streaming
        # request gets the same HTTP 400 envelope as a plain one, which is how OpenAI answers an
        # overflow on a streaming request and what the harnesses handle.
        server = self._setup_server(monkeypatch, propagate_context_overflow_errors=True)
        request_info = MagicMock(real_url="http://vllm.test/v1/chat/completions")
        error = ClientResponseError(request_info, (), status=400, message="Bad Request")
        error.response_content = b'{"error":{"message":"maximum context length","code":400}}'
        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=error)
        server._clients = [mock_client]

        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        response = TestClient(app).post(
            "/v1/responses",
            json={"model": "dummy_model", "stream": True, "input": [{"role": "user", "content": "hi"}]},
        )

        assert response.status_code == 400
        assert response.json()["error"]["code"] == "context_length_exceeded"
        assert response.json()["error"]["message"] == "maximum context length"

    def test_streaming_chat_completions_context_overflow_after_the_keepalive_carries_the_envelope(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        # Once the keepalive has committed the SSE headers, the refusal can only be an error event;
        # it carries the same envelope as the HTTP path, so a chat-SSE harness can classify it too.
        monkeypatch.setattr("nemo_gym.models.base_responses_api_model._CHAT_KEEPALIVE_SECONDS", 0.01)
        server = self._setup_server(monkeypatch, propagate_context_overflow_errors=True)
        request_info = MagicMock(real_url="http://vllm.test/v1/chat/completions")
        error = ClientResponseError(request_info, (), status=400, message="Bad Request")
        error.response_content = (
            b'{"error":{"message":"Input length (32818) exceeds model\'s maximum context length (32768).",'
            b'"type":"BadRequestError","param":null,"code":400}}'
        )

        async def slow_refusal(**_kwargs):
            await asyncio.sleep(0.05)
            raise error

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=slow_refusal)
        server._clients = [mock_client]

        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        response = TestClient(app).post(
            "/v1/chat/completions",
            json={"model": "dummy_model", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.text.startswith(": keep-alive")
        error_lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
        payload = json.loads(error_lines[-1][len("data: ") :])
        assert payload == {
            "error": {
                "message": "Input length (32818) exceeds model's maximum context length (32768).",
                "type": "invalid_request_error",
                "param": None,
                "code": "context_length_exceeded",
            }
        }

    @staticmethod
    def _engine_window_refusal() -> ClientResponseError:
        """vLLM's refusal of a request whose output budget does not fit beside its prompt.

        The body names ``max_tokens`` and the context window, so the envelope carries
        ``context_length_exceeded``.
        """
        request_info = MagicMock(real_url="http://vllm.test/v1/chat/completions")
        error = ClientResponseError(request_info, (), status=400, message="Bad Request")
        error.response_content = (
            b"{\"error\":{\"message\":\"'max_tokens' or 'max_completion_tokens' is too large: 4000. This model's "
            b"maximum context length is 4096 tokens and your request has 1000 input tokens (4000 > 4096 - 1000). "
            b'Please reduce the length of the input prompt or the number of requested output tokens.",'
            b'"type":"BadRequestError","param":null,"code":400}}'
        )
        return error

    def _post_captured(self, server: VLLMModel, store: TokenCaptureStore, path: str, body: dict):
        """Send one captured request through the real dispatch, which registers the call intent."""
        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        token = set_token_sink(CaptureContext(capture_key="r0", model_call_id="mc-1", token_sink=store))
        try:
            return TestClient(app).post(path, json=body)
        finally:
            reset_token_sink(token)

    def _post_captured_chat_completion(self, server: VLLMModel, store: TokenCaptureStore, *, stream: bool = False):
        body: dict = {"model": "dummy_model", "messages": [{"role": "user", "content": "hi"}]}
        if stream:
            body["stream"] = True
        return self._post_captured(server, store, "/v1/chat/completions", body)

    @mark.parametrize(
        "route",
        [
            "chat-completions",
            "completions",
            "chat-stream-before-headers",
            "chat-stream-after-keepalive",
            "responses",
            "responses-stream",
        ],
    )
    def test_a_captured_rollout_records_the_propagated_refusal_and_freezes_complete(
        self, monkeypatch: MonkeyPatch, tmp_path, route: str
    ) -> None:
        # The dispatch registers the call's capture intent before the engine is called. The refused
        # call generates nothing, so no token record resolves that intent; the refusal record does,
        # and it tells a consumer the rollout ended at the context window rather than at the
        # harness's own stopping point. Codex and OpenCode stream by default, so the record must
        # also be written on the streaming paths: before the headers are committed the refusal is
        # the same HTTP 400, and after the chat keepalive it is an SSE error event on a 200 that
        # carries the same envelope, recorded from inside the dispatch task.
        store = TokenCaptureStore(tmp_path)
        server = self._setup_server(
            monkeypatch, propagate_context_overflow_errors=True, use_completions_api=route == "completions"
        )
        refusal = self._engine_window_refusal()
        if route == "chat-stream-after-keepalive":
            monkeypatch.setattr("nemo_gym.models.base_responses_api_model._CHAT_KEEPALIVE_SECONDS", 0.01)

            async def slow_refusal(**_kwargs):
                await asyncio.sleep(0.05)
                raise refusal

            engine_call = AsyncMock(side_effect=slow_refusal)
        else:
            engine_call = AsyncMock(side_effect=refusal)
        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = engine_call
        mock_client.create_completion = engine_call
        server._clients = [mock_client]

        if route.startswith("responses"):
            body = {
                "model": "dummy_model",
                "input": [{"role": "user", "content": "hi"}],
                "stream": route == "responses-stream",
            }
            response = self._post_captured(server, store, "/v1/responses", body)
        else:
            response = self._post_captured_chat_completion(server, store, stream=route.startswith("chat-stream"))

        if route == "chat-stream-after-keepalive":
            assert response.status_code == 200
            assert response.text.startswith(": keep-alive")
            error_lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
            assert json.loads(error_lines[-1][len("data: ") :])["error"]["code"] == "context_length_exceeded"
        else:
            assert response.status_code == 400
            assert response.json()["error"]["code"] == "context_length_exceeded"
        snapshot = store.freeze_now("r0")
        assert snapshot.entries == ()
        assert snapshot.incomplete is False
        (record,) = snapshot.engine_refusals
        assert (record.model_call_id, record.code) == ("mc-1", "context_length_exceeded")
        assert record.created_at > 0
        # The dispatch resolved the request's lineage before the engine was called; a request with
        # no model-authored history is a root, and the record carries that decision.
        assert (record.parent_call_id, record.parent_resolution) == (None, ParentResolutionStatus.ROOT)

    def test_a_max_tokens_only_400_is_a_refusal_without_a_code(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        # A 400 that names only the output-token parameter is still a request the engine refused
        # before generating, so it resolves the capture intent like any refusal. Its record carries
        # no code because the envelope carried none: compaction is not the remedy.
        store = TokenCaptureStore(tmp_path)
        server = self._setup_server(monkeypatch, propagate_context_overflow_errors=True)
        request_info = MagicMock(real_url="http://vllm.test/v1/chat/completions")
        error = ClientResponseError(request_info, (), status=400, message="Bad Request")
        error.response_content = (
            b'{"error":{"message":"max_tokens must be at least 1, got 0.","type":"BadRequestError",'
            b'"param":null,"code":400}}'
        )
        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=error)
        server._clients = [mock_client]

        response = self._post_captured_chat_completion(server, store)

        assert response.status_code == 400
        assert response.json()["error"]["code"] is None
        snapshot = store.freeze_now("r0")
        assert snapshot.incomplete is False
        assert [(record.model_call_id, record.code) for record in snapshot.engine_refusals] == [("mc-1", None)]

    def test_the_absorbed_overflow_records_no_refusal(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        # Without propagate_context_overflow_errors the caller sees an exhausted generation, not a
        # refusal, so nothing is recorded as refused.
        store = TokenCaptureStore(tmp_path)
        server = self._setup_server(monkeypatch, propagate_context_overflow_errors=False)
        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=self._engine_window_refusal())
        server._clients = [mock_client]

        response = self._post_captured_chat_completion(server, store)

        assert response.status_code == 200
        assert store.freeze_now("r0").engine_refusals == ()

    def test_an_uncaptured_request_is_still_refused_and_records_nothing(
        self, monkeypatch: MonkeyPatch, tmp_path
    ) -> None:
        # A request outside a captured rollout has no rollout to record against.
        store = TokenCaptureStore(tmp_path)
        server = self._setup_server(monkeypatch, propagate_context_overflow_errors=True)
        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=self._engine_window_refusal())
        server._clients = [mock_client]

        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        response = TestClient(app).post(
            "/v1/chat/completions",
            json={"model": "dummy_model", "messages": [{"role": "user", "content": "hi"}]},
        )

        assert response.status_code == 400
        assert list(store.root.iterdir()) == []

    @mark.parametrize("use_completions_api", [False, True])
    def test_an_engine_error_the_server_does_not_handle_is_logged_with_its_body(
        self, monkeypatch: MonkeyPatch, caplog, use_completions_api: bool
    ) -> None:
        # Unhandled engine errors preserve the upstream status/body for SDK classifiers.
        # The warning also retains the request path and rollout id for diagnosis.
        server = self._setup_server(monkeypatch, use_completions_api=use_completions_api)
        request_info = MagicMock(real_url="http://vllm.test/v1/chat/completions")
        error = ClientResponseError(request_info, (), status=422, message="Unprocessable Entity")
        error.response_content = (
            b'{"object":"error","message":"tools.3.type: Input should be \'function\'","type":"BadRequestError",'
            b'"param":null,"code":422}'
        )
        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=error)
        mock_client.create_completion = AsyncMock(side_effect=error)
        server._clients = [mock_client]

        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        with caplog.at_level(logging.WARNING, logger="nemo_gym.vllm_model"):
            response = TestClient(app).post(
                "/ng-rollout/r0/v1/chat/completions",
                json={"model": "dummy_model", "messages": [{"role": "user", "content": "hi"}]},
            )

        assert response.status_code == 422
        assert response.content == error.response_content
        logged = [
            record.getMessage()
            for record in caplog.records
            if record.levelno == logging.WARNING and "engine answered" in record.getMessage()
        ]
        assert len(logged) == 1
        assert "engine answered 422" in logged[0]
        assert "/v1/chat/completions" in logged[0]
        assert "(rollout r0)" in logged[0]
        assert "Input should be 'function'" in logged[0]

    def test_transport_log_error_event_omits_request_headers(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        log_path = tmp_path / "model-io-transport.jsonl"
        monkeypatch.setenv("NEMO_GYM_VLLM_TRANSPORT_LOG", str(log_path))
        fake_api_key = "sk-FAKE-transport-log-key"  # pragma: allowlist secret
        server = self._setup_server(monkeypatch)
        # A failed model call with the bearer token in its request headers. The key is in the URL query too, so
        # that logging `str(e)` (which includes the URL) also fails this test.
        url = URL(f"http://vllm.test/v1/chat/completions?api-key={fake_api_key}")
        request_info = RequestInfo(
            url=url,
            method="POST",
            headers=CIMultiDictProxy(CIMultiDict({"Authorization": f"Bearer {fake_api_key}"})),
            real_url=url,
        )
        response = MagicMock(ok=False, request_info=request_info)
        response.raise_for_status.side_effect = ClientResponseError(
            request_info=request_info, history=(), status=400, message="Bad Request"
        )

        async def failed_call(**kwargs: Any) -> None:
            # The real `raise_for_status` keeps the request headers on the exception it raises.
            await raise_for_status(response, b'{"error":{"message":"invalid request","code":400}}')

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=failed_call)
        server._clients = [mock_client]

        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        TestClient(app).post(
            "/v1/chat/completions", json={"model": "dummy_model", "messages": [{"role": "user", "content": "hi"}]}
        )

        log_text = log_path.read_text(encoding="utf-8")
        assert fake_api_key not in log_text
        (error_event,) = [json.loads(line) for line in log_text.splitlines() if "transport_error_response" in line]
        assert error_event["error"] == (
            "ClientResponseError(status=400, message='Bad Request', method='POST', "
            "url='http://vllm.test/v1/chat/completions')"
        )

    @staticmethod
    def _provider_reply(finish_reason: str) -> dict:
        return {
            "id": "chatcmpl-provider",
            "object": "chat.completion",
            "created": FIXED_TIME,
            "model": "dummy_model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {"role": "assistant", "content": "18"},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    @mark.parametrize("responses_api", [False, True])
    @mark.parametrize("finish_reason", ["abort", "length", "stop"])
    def test_provider_abort_is_an_error_before_response_conversion(
        self, monkeypatch: MonkeyPatch, responses_api: bool, finish_reason: str
    ) -> None:
        server = self._setup_server(monkeypatch)
        provider_reply = self._provider_reply(finish_reason)
        provider = MagicMock(spec=NeMoGymAsyncOpenAI)
        provider.create_chat_completion = AsyncMock(return_value=provider_reply)
        server._clients = [provider]
        app = server.setup_webserver()
        server.setup_exception_middleware(app)
        response = TestClient(app).post(
            "/v1/responses" if responses_api else "/v1/chat/completions",
            json={"input": [{"role": "user", "content": "hi"}], "max_output_tokens": 4096}
            if responses_api
            else {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4096},
        )
        assert provider.create_chat_completion.call_args.kwargs["max_tokens"] == 4096
        if finish_reason == "abort":
            assert response.status_code == 503
            assert response.json()["detail"] == {
                "type": "provider_cancelled",
                "finish_reason": "abort",
                "request_id": "chatcmpl-provider",
                "message": "vLLM cancelled the generation; retry the rollout.",
            }
            assert "incomplete_details" not in response.json()
            assert "output" not in response.json()
            assert provider_reply["choices"][0]["finish_reason"] == "abort"
        else:
            assert response.status_code == 200
            if responses_api:
                assert response.json()["status"] == ("incomplete" if finish_reason == "length" else "completed")
                assert response.json()["incomplete_details"] == (
                    {"reason": "max_output_tokens"} if finish_reason == "length" else None
                )
            else:
                assert response.json()["choices"][0]["finish_reason"] == finish_reason

    @mark.parametrize(
        "max_model_retries,abort_count",
        [(None, 1), (None, 3), (0, 1)],
        ids=["agent-recovers", "agent-exhausts-retries", "agent-retries-disabled"],
    )
    async def test_provider_abort_skips_scoring_and_can_be_retried(
        self, monkeypatch: MonkeyPatch, max_model_retries: int | None, abort_count: int
    ) -> None:
        model = self._setup_server(monkeypatch)
        provider = MagicMock(spec=NeMoGymAsyncOpenAI)
        provider.create_chat_completion = AsyncMock(
            side_effect=[self._provider_reply("abort") for _ in range(abort_count)] + [self._provider_reply("stop")]
        )
        model._clients = [provider]
        model_app = model.setup_webserver()
        model.setup_exception_middleware(model_app)
        model_client = TestClient(model_app)
        transport = MagicMock(spec=ServerClient, global_config_dict={})
        agent = SimpleAgent(
            config=SimpleAgentConfig(
                host="127.0.0.1",
                port=8080,
                name="agent",
                entrypoint="",
                model_server=ModelServerRef(type="responses_api_models", name="model"),
                resources_server=ResourcesServerRef(type="resources_servers", name="resources"),
            ),
            server_client=transport,
        )
        if max_model_retries is not None:
            agent.config.max_model_retries = max_model_retries
        request = MagicMock(cookies={}, path_params={}, headers={})
        verify = AsyncMock()

        def reply(payload: dict, status: int = 200) -> MagicMock:
            result = MagicMock(ok=status < 400, status=status, cookies={})
            result.read = AsyncMock(return_value=json.dumps(payload).encode())
            result.content.read = result.read
            if status >= 400:
                result.raise_for_status.side_effect = ClientResponseError(
                    MagicMock(real_url="http://model/v1/responses"), (), status=status
                )
            return result

        async def post(*, server_name, url_path, json, cookies, headers=None):
            if server_name == "model":
                verify.assert_not_awaited()
                result = model_client.post(url_path, json=json.model_dump(exclude_none=True))
                return reply(result.json(), result.status_code)
            if url_path == "/seed_session":
                return reply({})
            if server_name == "agent":
                result = await agent.responses(request, Response(), json)
                return reply(result.model_dump())
            assert url_path == "/verify"
            await verify(json)
            return reply({**json, "reward": 1.0})

        transport.post = AsyncMock(side_effect=post)
        body = SimpleAgentRunRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                input=[{"role": "user", "content": "hi"}], max_output_tokens=4096
            )
        )
        if abort_count > agent.config.max_model_retries:
            with raises(ClientResponseError) as error:
                await agent.run(request, body)
            verify.assert_not_awaited()
            assert provider.create_chat_completion.await_count == agent.config.max_model_retries + 1
            failure = _agent_request_failure_row(error.value, error.value.status)
            assert "provider_cancelled" in failure["_ng_failure_response_body"]
            assert "abort" in failure["_ng_failure_response_body"]
            assert "reward" not in failure and "response" not in failure
            assert not is_terminal_failure(failure)

        # Recovery happens within the agent retry budget, or in a fresh rollout
        # after that budget is exhausted. Only the successful response is scored.
        result = await agent.run(request, body)
        verify.assert_awaited_once()
        assert result.response.status == "completed"
        assert result.response.incomplete_details is None
        assert result.reward == 1.0
        assert provider.create_chat_completion.await_count == abort_count + 1

    def test_megatron_capture_handler_prepares_an_admitted_child_request(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_server(monkeypatch, external_staging_backend="megatron_worker")
        context = CaptureContext(
            capture_key="rollout-1",
            model_call_id="c2",
            token_sink=None,
            external_staging=True,
            capture_admission=CaptureAdmission(
                capture_key="rollout-1",
                model_call_id="c2",
                parent_call_id="c1",
                prev_len=3,
                mode="token_in",
                required_prefix_token_ids=[10, 11, 12],
                parent_chain_hash="0" * 64,
            ),
        )
        token = set_token_sink(context)
        try:
            outbound = server._preprocess_chat_completion_create_params(
                MagicMock(),
                {"messages": [{"role": "user", "content": "continue"}]},
            )
        finally:
            reset_token_sink(token)

        # The prefix contract travels only inside the admission in offload_params;
        # the worker resolves it from staging_chain, so the body carries no prefix
        # copy and requests no token echo.
        assert "return_tokenized_data" not in outbound
        assert "required_prefix_token_ids" not in outbound
        assert outbound["logprobs"] is True
        assert outbound["top_logprobs"] == 0
        assert outbound["offload_params"]["ng_capture"] == context.capture_admission.model_dump(mode="json")
        assert "ng_capture" not in outbound
        assert "return_tokens_as_token_ids" not in outbound

    async def test_megatron_capture_handler_finalizes_through_chat_completions(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_server(monkeypatch, external_staging_backend="megatron_worker")
        client = MagicMock(spec=NeMoGymAsyncOpenAI)
        client.create_chat_completion = AsyncMock(
            return_value={
                "id": "minf-17",
                "object": "chat.completion",
                "created": FIXED_TIME,
                "model": "dummy_model",
                "ng_commit_coords": {
                    "schema_version": 3,
                    "digest_version": 2,
                    "extras_digest_version": 1,
                    "capture_key": "rollout-1",
                    "model_call_id": "c1",
                    "parent_call_id": None,
                    "prev_len": 0,
                    "delta_len": 3,
                    "cum_len": 3,
                    "weight_version": 7,
                    "disposition": "staged",
                    "digest": "0" * 64,
                    "extras_digest": "1" * 64,
                    "staging_key": "rollout-1/c1",
                    "chain_hash": "2" * 64,
                    "cumulative_hash": "3" * 64,
                },
                # Transport-only token data at every location the capture handler
                # must scrub before the completion leaves the model server.
                "prompt_token_ids": [10, 11],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "token_ids": [12, 13, 14],
                        "logprobs": {
                            "content": [
                                {"token": "token_id:12", "logprob": -0.1, "bytes": None, "top_logprobs": []},
                                {"token": "token_id:13", "logprob": -0.2, "bytes": None, "top_logprobs": []},
                                {"token": "token_id:14", "logprob": -0.3, "bytes": None, "top_logprobs": []},
                            ]
                        },
                        "message": {
                            "role": "assistant",
                            "content": "done",
                            "prompt_token_ids": [10, 11],
                            # Megatron ``return_tokenized_data`` echo of the exact prompt form.
                            "compact_prompt_token_ids": [10, 11],
                            "generation_token_ids": [12, 13, 14],
                            "generation_log_probs": [-0.1, -0.2, -0.3],
                        },
                    }
                ],
            }
        )
        server._clients = [client]
        request = MagicMock()
        request.session = {SESSION_ID_KEY: "session-1"}
        request.headers = {}
        lineage_store = InMemoryLineageStore()
        context = CaptureContext(
            capture_key="rollout-1",
            model_call_id="c1",
            token_sink=None,
            lineage_store=lineage_store,
            external_staging=True,
            admitted_at=1.5,
            request_items=[{"role": "user", "content": "go"}],
            capture_admission=CaptureAdmission(
                capture_key="rollout-1",
                model_call_id="c1",
                mode="text",
            ),
        )
        token = set_token_sink(context)
        try:
            response = await server.chat_completions(
                request,
                NeMoGymChatCompletionCreateParamsNonStreaming(
                    messages=[{"role": "user", "content": "go"}],
                ),
            )
            # The worker acknowledgement is parked on the context until the
            # final API representation is known; lineage is not yet published.
            assert context.external_commit_coords is not None
            assert context.external_commit_coords["staging_key"] == "rollout-1/c1"
            assert context.committed is False
            await server._finalize_served_response(response)
        finally:
            reset_token_sink(token)

        outbound = client.create_chat_completion.await_args.kwargs
        assert "return_tokenized_data" not in outbound
        assert outbound["offload_params"]["ng_capture"] == context.capture_admission.model_dump(mode="json")
        assert "ng_capture" not in outbound
        assert context.committed is True
        manifest = await lineage_store.manifest("rollout-1")
        assert manifest["records"][0]["staging_key"] == "rollout-1/c1"
        assert manifest["records"][0]["weight_version"] == 7
        assert manifest["records"][0]["response_id"] == "minf-17"
        # ``NeMoGymChatCompletion`` inherits the OpenAI SDK's ``extra="allow"``, so
        # any transport field left on the dict would be re-admitted verbatim into
        # the served response. Every injected location must therefore be gone.
        response_payload = response.model_dump()
        assert "prompt_token_ids" not in response_payload
        assert "ng_commit_coords" not in response_payload
        served_choice = response_payload["choices"][0]
        assert "token_ids" not in served_choice
        # ``logprobs`` is a declared ``Choice`` field: stripping the dict entry
        # leaves the pydantic default rather than removing the key.
        assert served_choice["logprobs"] is None
        served_message = served_choice["message"]
        for field_name in (
            "prompt_token_ids",
            "compact_prompt_token_ids",
            "generation_token_ids",
            "generation_log_probs",
        ):
            assert field_name not in served_message, field_name

    @mark.parametrize(
        ("capture", "result", "error"),
        [
            (False, {"prompt_token_ids": [1, 2], "generation_token_ids": [3], "generation_log_probs": [-0.5]}, None),
            (False, None, "without nvext.nemo_rl"),
            (
                False,
                {"prompt_token_ids": [1, 2], "generation_token_ids": [3]},
                "without: generation_log_probs",
            ),
            (
                False,
                {"prompt_token_ids": [1, 2], "generation_token_ids": [3], "generation_log_probs": [-0.5, -0.1]},
                "mismatched generation token IDs and log probabilities",
            ),
            (True, None, None),
            (
                False,
                {
                    "prompt_token_ids": [1, 2],
                    "generation_token_ids": [3],
                    "generation_log_probs": [-0.5],
                    # Router replay: the base64 routes envelope, as the native endpoint attaches it.
                    "routed_experts": "cm91dGVz",
                },
                None,
            ),
        ],
        ids=[
            "token-information",
            "missing-result",
            "missing-logprobs",
            "logprob-count-mismatch",
            "capture",
            "routed-experts",
        ],
    )
    async def test_dynamo_frontend_dialect(self, monkeypatch: MonkeyPatch, capture, result, error) -> None:
        # The Dynamo frontend accepts only OpenAI fields plus nvext. NeMo RL's request fields ride in one
        # `nemo_rl:gym:` annotation and its call result in `nvext.nemo_rl`, both under the native names.
        server = self._setup_server(
            monkeypatch,
            dynamo_frontend=True,
            return_token_id_information=not capture,
            external_staging_backend="dynamo_worker" if capture else None,
        )
        context = None
        if capture:
            context = CaptureContext(
                capture_key="rollout-1",
                model_call_id="c1",
                token_sink=None,
                lineage_store=InMemoryLineageStore(),
                external_staging=True,
                request_items=[{"role": "user", "content": "go"}],
                capture_admission=CaptureAdmission(capture_key="rollout-1", model_call_id="c1", mode="text"),
            )
            result = {
                "ng_commit_coords": {
                    "capture_key": "rollout-1",
                    "model_call_id": "c1",
                    "prev_len": 0,
                    "delta_len": 3,
                    "cum_len": 3,
                    "weight_version": 7,
                    "digest": "0" * 64,
                    "extras_digest": "1" * 64,
                    "staging_key": "rollout-1/c1",
                    "chain_hash": "2" * 64,
                    "cumulative_hash": "3" * 64,
                }
            }
        engine_response = {
            "id": "dynamo-1",
            "object": "chat.completion",
            "created": FIXED_TIME,
            "model": "dummy_model",
            "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "done"}},
            ],
        }
        if result is not None:
            engine_response["nvext"] = {"nemo_rl": result}
        sent = []

        async def fake_request(**kwargs):
            sent.append(kwargs)
            return SimpleNamespace(status=200, ok=True, read=AsyncMock(return_value=json.dumps(engine_response)))

        monkeypatch.setattr("nemo_gym.client.openai_client.request", fake_request)
        server._clients = [
            NeMoGymAsyncOpenAI(base_url="http://dynamo/v1", api_key="key", default_headers={"x-default": "kept"})
        ]
        request = MagicMock()
        request.session = {SESSION_ID_KEY: "session-1"}
        request.headers = {}
        body = NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[
                {"role": "user", "content": "hi"},
                # A token-information turn echoed back by the agent.
                {
                    "role": "assistant",
                    "content": "hello",
                    "prompt_token_ids": [1],
                    "generation_token_ids": [2],
                    "generation_log_probs": [-0.1],
                },
                {"role": "user", "content": "go"},
            ],
        )
        token = set_token_sink(context) if capture else None
        try:
            with raises(RuntimeError, match=error) if error else nullcontext():
                response = await server.chat_completions(request, body)
            if capture:
                await server._finalize_served_response(response)
        finally:
            if token is not None:
                reset_token_sink(token)

        outbound = sent[0]["json"]
        assert "prompt_token_ids" not in outbound["messages"][1]
        assert "generation_token_ids" not in outbound["messages"][1]
        assert "generation_log_probs" not in outbound["messages"][1]
        assert not {"ng_capture", "required_prefix_token_ids"} & outbound.keys()
        # A capture call carries its admission; otherwise the echoed turn's tokens ride as the prefix the
        # engine splices, as NeMo RL's native server derives it from the messages.
        assert outbound["nvext"].keys() == {"annotations"}
        (annotation,) = outbound["nvext"]["annotations"]
        assert annotation.startswith("nemo_rl:gym:")
        extras = json.loads(annotation.removeprefix("nemo_rl:gym:"))
        if capture:
            assert extras.keys() == {"ng_capture"}
            assert CaptureAdmission.model_validate(extras["ng_capture"]) == context.capture_admission
        else:
            assert extras == {"required_prefix_token_ids": [1, 2]}
        assert sent[0]["headers"]["x-default"] == "kept"
        if error:
            return
        served = response.model_dump()
        assert "nvext" not in served
        if capture:
            # The admission is the only capture field in the annotation. The call asks for the sampled
            # tokens' log probabilities, which the engine generates with and stages.
            assert (outbound["logprobs"], outbound["top_logprobs"]) == (True, 0)
            assert outbound["stream"] is False
            assert sent[0]["headers"]["x-dynamo-session-id"] == "rollout-1"
            assert context.committed is True
            manifest = await context.lineage_store.manifest("rollout-1")
            assert manifest["records"][0]["staging_key"] == "rollout-1/c1"
            assert "ng_commit_coords" not in served
        else:
            assert "x-dynamo-session-id" not in sent[0]["headers"]
            message = served["choices"][0]["message"]
            assert message["prompt_token_ids"] == [1, 2]
            assert message["generation_token_ids"] == [3]
            assert message["generation_log_probs"] == [-0.5]
            assert message.get("routed_experts") == result.get("routed_experts")

    @mark.parametrize(
        ("settings", "error"),
        [
            # The dialect covers only the chat completions call.
            ({"use_completions_api": True}, "dynamo_frontend is not supported with"),
            ({"is_responses_native": True}, "dynamo_frontend is not supported with"),
            # The frontend rejects the top-level required_prefix_token_ids field.
            ({"supply_prefix_token_ids": True}, "dynamo_frontend is not supported with"),
            # The frontend rejects the return_token_ids field this flag sends.
            ({"request_prompt_and_generation_token_ids": True}, "return_token_ids"),
            # The frontend rejects the conversation_params field this flag sends.
            ({"forward_session_id_as_conversation_id": True}, "conversation_params"),
            # An echoed reasoning turn would carry both `reasoning` and its alias.
            ({"uses_reasoning_parser": True, "reasoning_field": "both"}, "duplicate field 'reasoning'"),
            ({"uses_reasoning_parser": True, "reasoning_field": "reasoning_content"}, None),
            # Reasoning is parsed from responses but never replayed, so no message carries both keys.
            ({"uses_reasoning_parser": True, "uses_interleaved_reasoning": False, "reasoning_field": "both"}, None),
            (
                {
                    "uses_reasoning_parser": True,
                    "reasoning_field": "both",
                    "preserve_reasoning_in_assistant_content": True,
                },
                None,
            ),
        ],
    )
    def test_dynamo_frontend_rejects_settings_it_cannot_serve(self, settings, error) -> None:
        fields = {
            "host": "0.0.0.0",
            "port": 8081,
            "base_url": "http://dynamo/v1",
            "api_key": "dummy_key",  # pragma: allowlist secret
            "model": "dummy_model",
            "entrypoint": "",
            "name": "",
            "dynamo_frontend": True,
            "return_token_id_information": True,
            "uses_reasoning_parser": False,
            **settings,
        }
        with raises(ValueError, match=error) if error else nullcontext():
            VLLMModelConfig(**fields)

    @mark.parametrize(
        ("backend", "dynamo_frontend", "error"),
        [
            # A judge shares the global dynamo_worker capture block without speaking the dialect.
            ("dynamo_worker", False, None),
            ("vllm_worker", True, "needs token_id_capture.external_staging_backend=dynamo_worker"),
        ],
    )
    def test_dynamo_worker_backend_pairing(self, monkeypatch: MonkeyPatch, backend, dynamo_frontend, error) -> None:
        with raises(ValueError, match=error) if error else nullcontext():
            self._setup_server(monkeypatch, external_staging_backend=backend, dynamo_frontend=dynamo_frontend)

    def test_dynamo_frontend_sends_an_empty_annotation_for_a_plain_call(self, monkeypatch: MonkeyPatch) -> None:
        # NeMo RL's chat engine refuses a chat call without the annotation, so a call with no capture and no
        # echoed turn still carries one.
        server = self._setup_server(monkeypatch, dynamo_frontend=True)
        outbound = server._preprocess_chat_completion_create_params(
            MagicMock(), {"messages": [{"role": "user", "content": "hi"}]}
        )
        assert outbound["nvext"] == {"annotations": ["nemo_rl:gym:{}"]}

    def test_session_client_routing_is_stable_across_workers(self, monkeypatch: MonkeyPatch) -> None:
        workers = [self._setup_server(monkeypatch) for _ in range(2)]
        for worker in workers:
            worker._clients = [MagicMock(spec=NeMoGymAsyncOpenAI) for _ in range(4)]

        workers[0]._session_id_to_client = {"prior-a": workers[0]._clients[0]}
        workers[1]._session_id_to_client = {
            "prior-b": workers[1]._clients[0],
            "prior-c": workers[1]._clients[1],
            "prior-d": workers[1]._clients[2],
        }
        request = MagicMock()
        request.session = {SESSION_ID_KEY: "target-session"}

        client_indices = []
        for worker in workers:
            selected_client = worker._resolve_client(request)
            client_indices.append(next(i for i, client in enumerate(worker._clients) if client is selected_client))

        assert client_indices[0] == client_indices[1]

    def test_calls_of_one_rollout_share_an_endpoint_whatever_their_session(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_server(monkeypatch)
        server._clients = [MagicMock(spec=NeMoGymAsyncOpenAI) for _ in range(4)]

        with rollout_context("task-7-0"):
            picked = {server._resolve_client(self._request_for_session(f"fresh-{i}")) for i in range(32)}

        assert len(picked) == 1

    def test_endpoint_selection_keys_on_the_session_key(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_server(monkeypatch)
        server._clients = [MagicMock(spec=NeMoGymAsyncOpenAI) for _ in range(4)]
        monkeypatch.setattr("responses_api_models.vllm_model.app.current_session_key", lambda: "the-session")

        picked = {server._resolve_client(self._request_for_session(f"fresh-{i}")) for i in range(32)}

        assert picked == {server._clients[self._hashed_client_idx("the-session", 4)]}
        assert list(server._session_id_to_client) == ["the-session"]

    def test_the_header_and_the_endpoint_selection_name_the_same_session(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_server(monkeypatch)
        server._clients = [MagicMock(spec=NeMoGymAsyncOpenAI) for _ in range(4)]
        upstream = NeMoGymAsyncOpenAI(
            api_key="abc", base_url="https://example.test/v1", session_key_headers=["X-Session-Id"]
        )

        for capture_key in ("task-7-0", "task-7-0-a2"):
            with rollout_context(capture_key):
                header = upstream._session_headers()["X-Session-Id"]
                server._resolve_client(self._request_for_session("a-cookie-session"))

            assert header == capture_key
            assert capture_key in server._session_id_to_client

    def test_session_key_headers_reach_every_endpoint_client(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_server(monkeypatch, session_key_headers=["X-Session-Id"])

        assert [client.session_key_headers for client in server._clients] == [["X-Session-Id"]]

    def test_no_session_key_headers_by_default(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_server(monkeypatch)

        assert [client.session_key_headers for client in server._clients] == [[]]

    def test_rollouts_spread_across_endpoints(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_server(monkeypatch)
        server._clients = [MagicMock(spec=NeMoGymAsyncOpenAI) for _ in range(2)]

        picked = []
        for task in range(64):
            with rollout_context(f"task-{task}-0"):
                picked.append(server._resolve_client(self._request_for_session("one-shared-session")))

        assert set(picked) == set(server._clients)

    def test_without_a_rollout_the_session_still_picks_the_endpoint(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_server(monkeypatch)
        server._clients = [MagicMock(spec=NeMoGymAsyncOpenAI) for _ in range(4)]

        picked = server._resolve_client(self._request_for_session("session-a"))

        assert picked is server._clients[self._hashed_client_idx("session-a", 4)]

    @staticmethod
    def _request_for_session(session_id: str) -> MagicMock:
        request = MagicMock()
        request.session = {SESSION_ID_KEY: session_id}
        request.url.path = "/v1/chat/completions"
        return request

    @staticmethod
    def _hashed_client_idx(session_id: str, n_clients: int) -> int:
        digest = hashlib.sha256(session_id.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], byteorder="big") % n_clients

    def _setup_routing_server(self, monkeypatch: MonkeyPatch, *, route_around: bool, **config_kwargs) -> VLLMModel:
        server = self._setup_server(monkeypatch, route_around_failing_endpoints=route_around, **config_kwargs)
        server._clients = [MagicMock(spec=NeMoGymAsyncOpenAI, base_url=f"http://engine-{i}/v1") for i in range(4)]
        return server

    def test_a_failing_endpoint_loses_its_sessions_and_takes_no_new_ones(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_routing_server(monkeypatch, route_around=True, endpoint_failure_threshold=3)
        pinned = server._resolve_client(self._request_for_session("session-a"))
        server._note_endpoint_failure(pinned)
        server._note_endpoint_failure(pinned)
        # Two failures are below the threshold: the session stays where its id hashes.
        assert server._resolve_client(self._request_for_session("session-a")) is pinned

        server._note_endpoint_failure(pinned)
        moved = server._resolve_client(self._request_for_session("session-a"))
        assert moved is not pinned
        # The move is sticky, and new sessions spread over the serving endpoints only.
        assert server._resolve_client(self._request_for_session("session-a")) is moved
        new_clients = {server._resolve_client(self._request_for_session(f"new-{i}")) for i in range(64)}
        assert new_clients == set(server._clients) - {pinned}

    def test_without_the_gate_a_failing_endpoint_keeps_its_sessions(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_routing_server(monkeypatch, route_around=False)
        pinned = server._resolve_client(self._request_for_session("session-a"))
        for _ in range(5):
            server._note_endpoint_failure(pinned)
        assert server._resolve_client(self._request_for_session("session-a")) is pinned
        hashed = server._clients[self._hashed_client_idx("new-0", len(server._clients))]
        assert server._resolve_client(self._request_for_session("new-0")) is hashed

    def test_a_good_answer_resets_the_consecutive_failure_count(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_routing_server(monkeypatch, route_around=True, endpoint_failure_threshold=3)
        pinned = server._resolve_client(self._request_for_session("session-a"))
        server._note_endpoint_failure(pinned)
        server._note_endpoint_failure(pinned)
        server._note_endpoint_success(pinned)
        server._note_endpoint_failure(pinned)
        server._note_endpoint_failure(pinned)
        assert server._resolve_client(self._request_for_session("session-a")) is pinned

    def test_a_failed_endpoint_takes_one_trial_call_per_retry_interval(self, monkeypatch: MonkeyPatch) -> None:
        clock = [1000.0]
        monkeypatch.setattr("responses_api_models.vllm_model.app.monotonic", lambda: clock[0])
        server = self._setup_routing_server(
            monkeypatch, route_around=True, endpoint_failure_threshold=1, endpoint_retry_after_s=60.0
        )
        failed = server._clients[0]
        server._note_endpoint_failure(failed)
        # New sessions whose id hashes onto the failed endpoint.
        probes = [f"probe-{i}" for i in range(400) if self._hashed_client_idx(f"probe-{i}", 4) == 0]
        assert len(probes) >= 6

        clock[0] += 59.0
        assert server._resolve_client(self._request_for_session(probes[0])) is not failed
        clock[0] += 1.0
        # The interval has run out: the first new session is the trial and restarts the interval.
        assert server._resolve_client(self._request_for_session(probes[1])) is failed
        assert server._resolve_client(self._request_for_session(probes[2])) is not failed
        # A failed trial waits a whole interval again.
        server._note_endpoint_failure(failed)
        clock[0] += 59.0
        assert server._resolve_client(self._request_for_session(probes[3])) is not failed
        clock[0] += 1.0
        assert server._resolve_client(self._request_for_session(probes[4])) is failed
        # A good answer, here from the trial, puts the endpoint back in the pool.
        server._note_endpoint_success(failed)
        assert not server._endpoint_failed(failed)
        assert server._resolve_client(self._request_for_session(probes[5])) is failed

    def test_a_moved_session_returns_to_its_own_endpoint_when_it_serves_again(self, monkeypatch: MonkeyPatch) -> None:
        clock = [1000.0]
        monkeypatch.setattr("responses_api_models.vllm_model.app.monotonic", lambda: clock[0])
        server = self._setup_routing_server(
            monkeypatch, route_around=True, endpoint_failure_threshold=1, endpoint_retry_after_s=60.0
        )
        request = self._request_for_session("session-a")
        own = server._resolve_client(request)
        server._note_endpoint_failure(own)
        moved = server._resolve_client(request)
        assert moved is not own
        clock[0] += 59.0
        assert server._resolve_client(request) is moved
        # With no new sessions in a wave, the moved session is what tries its own
        # endpoint once the interval has run out; a failed trial sends it back.
        clock[0] += 1.0
        assert server._resolve_client(request) is own
        server._note_endpoint_failure(own)
        assert server._resolve_client(request) is moved
        clock[0] += 60.0
        assert server._resolve_client(request) is own
        server._note_endpoint_success(own)
        assert server._resolve_client(request) is own
        assert server._resolve_client(request) is own

    def _resolve_rollout(self, server: VLLMModel, capture_key: str) -> NeMoGymAsyncOpenAI:
        with rollout_context(capture_key):
            return server._resolve_client(self._request_for_session("a-cookie-session"))

    @staticmethod
    def _session_counts(server: VLLMModel) -> list[int]:
        return [server._endpoint_session_counts[client.base_url] for client in server._clients]

    @staticmethod
    async def _release(server: VLLMModel, capture_key: str) -> bool:
        return (await server.release_endpoint_binding(EndpointBindingReleaseRequest(session_key=capture_key))).released

    def test_least_sessions_sends_a_new_rollout_to_the_endpoint_with_fewest_sessions(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        server = self._setup_routing_server(monkeypatch, route_around=False, endpoint_selection="least_sessions")
        clients = server._clients

        assert [self._resolve_rollout(server, f"task-{i}-0") for i in range(3)] == clients[:3]
        assert self._resolve_rollout(server, "task-3-0") is clients[3]
        # Every endpoint holds one rollout: the tie goes to the endpoint listed first.
        assert self._resolve_rollout(server, "task-4-0") is clients[0]
        assert self._session_counts(server) == [2, 1, 1, 1]

    async def test_least_sessions_keeps_a_rollout_on_its_endpoint(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_routing_server(monkeypatch, route_around=False, endpoint_selection="least_sessions")
        for i in range(5):
            self._resolve_rollout(server, f"task-{i}-0")
        for i in range(1, 4):
            assert await self._release(server, f"task-{i}-0")

        assert self._session_counts(server) == [2, 0, 0, 0]
        # Without session_move_margin a rollout stays where it started, however busy that endpoint is now.
        assert {self._resolve_rollout(server, "task-4-0") for _ in range(8)} == {server._clients[0]}
        assert self._session_counts(server) == [2, 0, 0, 0]

    def test_a_released_session_no_longer_counts_against_its_endpoint(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_server(monkeypatch, endpoint_selection="least_sessions")
        clients = [MagicMock(spec=NeMoGymAsyncOpenAI, base_url=f"http://engine-{i}/v1") for i in range(2)]
        for client in clients:
            client.create_chat_completion = AsyncMock(return_value=self._served_completion("served"))
        server._clients = clients
        http = TestClient(server.setup_webserver())
        chat = {"model": "dummy_model", "messages": [{"role": "user", "content": "hi"}]}

        # The capture key in a call's /ng-rollout/ prefix, attempt suffix included, is the key its endpoint is
        # bound under: the key a Harbor episode posts to the release route.
        for capture_key in ("task-0-0-a2", "task-1-0"):
            assert http.post(f"/ng-rollout/{capture_key}/v1/chat/completions", json=chat).status_code == 200
        assert server._rollout_session_to_client == {"task-0-0-a2": clients[0], "task-1-0": clients[1]}

        released = http.post("/endpoint_binding/release", json={"session_key": "task-0-0-a2"})

        assert released.status_code == 200 and released.json() == {"released": True}
        assert self._session_counts(server) == [0, 1]
        assert "task-0-0-a2" not in server._rollout_session_to_client
        assert http.post("/ng-rollout/task-2-0/v1/chat/completions", json=chat).status_code == 200
        assert server._rollout_session_to_client["task-2-0"] is clients[0]
        assert [client.create_chat_completion.await_count for client in clients] == [2, 1]
        # Releasing the same key again finds nothing to release.
        again = http.post("/endpoint_binding/release", json={"session_key": "task-0-0-a2"})
        assert again.json() == {"released": False}
        assert self._session_counts(server) == [1, 1]

    async def test_release_in_hash_mode_only_drops_the_cached_assignment(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_routing_server(monkeypatch, route_around=False)
        picked = self._resolve_rollout(server, "task-0-0")

        assert await self._release(server, "task-0-0")

        assert "task-0-0" not in server._session_id_to_client and not server._endpoint_session_counts
        assert self._resolve_rollout(server, "task-0-0") is picked
        assert not await self._release(server, "task-9-0")

    async def test_least_sessions_logs_each_bind_and_release_with_the_counts(
        self, monkeypatch: MonkeyPatch, caplog
    ) -> None:
        server = self._setup_routing_server(monkeypatch, route_around=False, endpoint_selection="least_sessions")
        server._clients = server._clients[:2]
        first, second = (client.base_url for client in server._clients)

        with caplog.at_level(logging.DEBUG, logger="nemo_gym.vllm_model"):
            self._resolve_rollout(server, "task-0-0")
            self._resolve_rollout(server, "task-0-0")
            await self._release(server, "task-0-0")
            await self._release(server, "task-0-0")

        # The second call keeps its binding and logs nothing; a release that finds no binding says so.
        assert [record.getMessage() for record in caplog.records if record.name == "nemo_gym.vllm_model"] == [
            f"rollout session task-0-0 bound to {first}; sessions per endpoint: {{'{first}': 1, '{second}': 0}}",
            f"rollout session task-0-0 released from {first}; sessions per endpoint: {{'{first}': 0, '{second}': 0}}",
            "release of session task-0-0: no endpoint is bound to it",
        ]

    async def test_session_move_margin_moves_a_session_off_a_much_busier_endpoint(
        self, monkeypatch: MonkeyPatch, caplog
    ) -> None:
        server = self._setup_routing_server(
            monkeypatch, route_around=False, endpoint_selection="least_sessions", session_move_margin=2
        )
        server._clients = server._clients[:2]
        busy, idle = server._clients
        # Rollouts alternate between the two endpoints: the even ones on `busy`, the odd ones on `idle`.
        for i in range(6):
            self._resolve_rollout(server, f"task-{i}-0")
        for capture_key in ("task-1-0", "task-3-0"):
            await self._release(server, capture_key)

        # A gap of 2 is within the margin: the session stays.
        assert self._session_counts(server) == [3, 1]
        assert self._resolve_rollout(server, "task-0-0") is busy
        await self._release(server, "task-5-0")
        # A gap of 3 moves the session on its next call, and both counts follow it.
        assert self._session_counts(server) == [3, 0]
        with caplog.at_level(logging.INFO, logger="nemo_gym.vllm_model"):
            assert self._resolve_rollout(server, "task-0-0") is idle
        assert self._session_counts(server) == [2, 1]
        assert [record.getMessage() for record in caplog.records if record.levelno == logging.INFO] == [
            f"rollout session task-0-0 moves from {busy.base_url} (3 sessions) to {idle.base_url} (0 sessions): "
            "more than session_move_margin=2 apart; it loses its prefix cache"
        ]
        assert self._resolve_rollout(server, "task-2-0") is busy

    def test_least_sessions_skips_a_failed_endpoint_and_probes_it_with_a_new_session(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        clock = [1000.0]
        monkeypatch.setattr("responses_api_models.vllm_model.app.monotonic", lambda: clock[0])
        server = self._setup_routing_server(
            monkeypatch,
            route_around=True,
            endpoint_failure_threshold=1,
            endpoint_retry_after_s=60.0,
            endpoint_selection="least_sessions",
        )
        failed = server._clients[0]
        assert self._resolve_rollout(server, "task-0-0") is failed
        for i in range(1, 4):
            self._resolve_rollout(server, f"task-{i}-0")
        server._note_endpoint_failure(failed)

        # The rollout on the failed endpoint moves on its next call, and stays where it moved.
        moved = self._resolve_rollout(server, "task-0-0")
        assert moved is not failed and self._resolve_rollout(server, "task-0-0") is moved
        assert self._session_counts(server)[0] == 0
        # The failed endpoint holds the fewest sessions, yet new rollouts avoid it until the retry interval is over.
        clock[0] += 59.0
        assert failed not in {self._resolve_rollout(server, f"task-{i}-0") for i in range(4, 7)}
        clock[0] += 1.0
        # Then one new rollout goes there, as the trial call, and the next one does not.
        assert self._resolve_rollout(server, "task-7-0") is failed
        assert self._resolve_rollout(server, "task-8-0") is not failed

    async def test_least_sessions_new_rollouts_probe_each_failed_endpoint_that_is_due(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """One-call rollouts, each released before the next starts: the failed endpoint that stays down takes its
        trial call, and the next new rollout probes the other failed endpoint, so the one that recovered serves."""
        clock = [1000.0]
        monkeypatch.setattr("responses_api_models.vllm_model.app.monotonic", lambda: clock[0])
        server = self._setup_routing_server(
            monkeypatch,
            route_around=True,
            endpoint_failure_threshold=1,
            endpoint_retry_after_s=60.0,
            endpoint_selection="least_sessions",
        )
        server._clients = server._clients[:3]
        down, recovers, healthy = server._clients
        server._note_endpoint_failure(down)
        server._note_endpoint_failure(recovers)

        async def one_call(capture_key: str) -> NeMoGymAsyncOpenAI:
            client = self._resolve_rollout(server, capture_key)
            # The endpoint that stays down fails the call; the others answer it.
            (server._note_endpoint_failure if client is down else server._note_endpoint_success)(client)
            assert await self._release(server, capture_key)
            return client

        assert [await one_call(f"task-{i}-0") for i in range(3)] == [healthy] * 3
        clock[0] += 60.0
        # Both failed endpoints are due. The first new rollout is the trial of the one listed first, which fails
        # again; the second is the trial of the other, which has recovered and serves from then on.
        assert await one_call("task-3-0") is down
        assert await one_call("task-4-0") is recovers
        assert server._endpoint_failed(down) and not server._endpoint_failed(recovers)
        assert await one_call("task-5-0") is recovers
        assert self._session_counts(server) == [0, 0, 0]

    async def test_least_sessions_new_rollouts_probe_a_failed_endpoint_listed_after_a_healthy_one(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """One-call rollouts with every count back at zero: the healthy endpoint is listed first, and the failed one
        still gets its trial call once per interval, so it serves again after it recovers."""
        clock = [1000.0]
        monkeypatch.setattr("responses_api_models.vllm_model.app.monotonic", lambda: clock[0])
        server = self._setup_routing_server(
            monkeypatch,
            route_around=True,
            endpoint_failure_threshold=1,
            endpoint_retry_after_s=60.0,
            endpoint_selection="least_sessions",
        )
        server._clients = server._clients[:2]
        healthy, failed = server._clients
        server._note_endpoint_failure(failed)
        still_down = [True]

        async def one_call(capture_key: str) -> NeMoGymAsyncOpenAI:
            client = self._resolve_rollout(server, capture_key)
            fails = client is failed and still_down[0]
            (server._note_endpoint_failure if fails else server._note_endpoint_success)(client)
            assert await self._release(server, capture_key)
            return client

        assert [await one_call(f"task-{i}-0") for i in range(2)] == [healthy, healthy]
        clock[0] += 60.0
        # One trial per interval: it fails, and the next new rollouts stay on the healthy endpoint.
        assert [await one_call(f"task-{i}-0") for i in range(2, 5)] == [failed, healthy, healthy]
        still_down[0] = False
        clock[0] += 60.0
        assert await one_call("task-5-0") is failed
        assert not server._endpoint_failed(failed)
        assert self._session_counts(server) == [0, 0]

    async def test_least_sessions_rollouts_moved_off_a_failed_endpoint_probe_it_and_go_back(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """With no new rollouts in a wave, the rollouts moved off a failed endpoint are what probe it, as under the
        hash, while a rollout that was never there keeps its endpoint."""
        clock = [1000.0]
        monkeypatch.setattr("responses_api_models.vllm_model.app.monotonic", lambda: clock[0])
        server = self._setup_routing_server(
            monkeypatch,
            route_around=True,
            endpoint_failure_threshold=1,
            endpoint_retry_after_s=60.0,
            endpoint_selection="least_sessions",
        )
        server._clients = server._clients[:2]
        failed, healthy = server._clients
        assert [self._resolve_rollout(server, f"task-{i}-0") for i in range(3)] == [failed, healthy, failed]
        server._note_endpoint_failure(failed)
        assert {self._resolve_rollout(server, capture_key) for capture_key in ("task-0-0", "task-2-0")} == {healthy}
        assert self._session_counts(server) == [0, 3]

        clock[0] += 59.0
        assert {self._resolve_rollout(server, f"task-{i}-0") for i in range(3)} == {healthy}
        clock[0] += 1.0
        # The interval has run out: the rollout that was never on the failed endpoint stays, the first moved one is
        # the trial call, and the other waits for the trial's answer.
        assert self._resolve_rollout(server, "task-1-0") is healthy
        assert self._resolve_rollout(server, "task-0-0") is failed
        assert self._resolve_rollout(server, "task-2-0") is healthy
        assert self._session_counts(server) == [1, 2]
        # A good answer puts the endpoint back in the pool, and the other moved rollout goes back on its next call.
        server._note_endpoint_success(failed)
        assert not server._endpoint_failed(failed)
        assert self._resolve_rollout(server, "task-2-0") is failed
        assert [self._resolve_rollout(server, f"task-{i}-0") for i in range(3)] == [failed, healthy, failed]
        assert self._session_counts(server) == [2, 1]
        assert not server._rollout_session_moved_from
        for i in range(3):
            assert await self._release(server, f"task-{i}-0")
        assert self._session_counts(server) == [0, 0]

    async def test_least_sessions_rollout_moved_off_two_failed_endpoints_probes_the_first_one(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """A rollout moved A -> B -> C before A's retry interval runs out still probes A: the second move must not
        overwrite the record of the first. Existing rollouts alone restore both endpoints."""
        clock = [1000.0]
        monkeypatch.setattr("responses_api_models.vllm_model.app.monotonic", lambda: clock[0])
        server = self._setup_routing_server(
            monkeypatch,
            route_around=True,
            endpoint_failure_threshold=1,
            endpoint_retry_after_s=60.0,
            endpoint_selection="least_sessions",
        )
        server._clients = server._clients[:3]
        first, second, third = server._clients
        assert [self._resolve_rollout(server, f"task-{i}-0") for i in range(3)] == [first, second, third]
        server._note_endpoint_failure(first)
        assert self._resolve_rollout(server, "task-0-0") is second
        clock[0] += 10.0
        server._note_endpoint_failure(second)
        assert [self._resolve_rollout(server, f"task-{i}-0") for i in range(3)] == [third, third, third]
        assert self._session_counts(server) == [0, 0, 3]

        # The first endpoint's interval runs out first: the rollout that started there is its trial call.
        clock[0] += 50.0
        assert self._resolve_rollout(server, "task-1-0") is third
        assert self._resolve_rollout(server, "task-0-0") is first
        assert self._resolve_rollout(server, "task-2-0") is third
        server._note_endpoint_success(first)
        # Then the second's: its own rollout probes it, and the rollout back on the first endpoint stays there.
        clock[0] += 10.0
        assert self._resolve_rollout(server, "task-0-0") is first
        assert self._resolve_rollout(server, "task-1-0") is second
        server._note_endpoint_success(second)
        for _ in range(2):
            assert [self._resolve_rollout(server, f"task-{i}-0") for i in range(3)] == [first, second, third]
        assert self._session_counts(server) == [1, 1, 1]
        assert not server._rollout_session_moved_from
        for i in range(3):
            assert await self._release(server, f"task-{i}-0")
        assert self._session_counts(server) == [0, 0, 0]

    async def test_least_sessions_rollout_goes_back_to_its_earliest_failed_endpoint(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """When the endpoint a rollout left second recovers first, the rollout goes there and still keeps the
        first one, returning to it once that one serves."""
        clock = [1000.0]
        monkeypatch.setattr("responses_api_models.vllm_model.app.monotonic", lambda: clock[0])
        server = self._setup_routing_server(
            monkeypatch,
            route_around=True,
            endpoint_failure_threshold=1,
            endpoint_retry_after_s=60.0,
            endpoint_selection="least_sessions",
        )
        server._clients = server._clients[:3]
        first, second, third = server._clients
        assert [self._resolve_rollout(server, f"task-{i}-0") for i in range(3)] == [first, second, third]
        server._note_endpoint_failure(first)
        assert self._resolve_rollout(server, "task-0-0") is second
        clock[0] += 10.0
        server._note_endpoint_failure(second)
        assert self._resolve_rollout(server, "task-0-0") is third
        # Another caller restores the second endpoint; the rollout goes back there, as the first is not due yet.
        server._note_endpoint_success(second)
        assert self._resolve_rollout(server, "task-0-0") is second
        clock[0] += 50.0
        assert self._resolve_rollout(server, "task-0-0") is first
        assert self._session_counts(server) == [1, 1, 1]
        assert not server._rollout_session_moved_from

    async def test_least_sessions_running_rollouts_probe_a_failed_endpoint_none_of_them_left(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """Rollouts moved A -> B -> C forget B when they go back to A. With B's own rollouts finished and no new
        ones, the rollouts already running must still find B recovered, and session_move_margin then uses it."""
        clock = [1000.0]
        monkeypatch.setattr("responses_api_models.vllm_model.app.monotonic", lambda: clock[0])
        server = self._setup_routing_server(
            monkeypatch,
            route_around=True,
            endpoint_failure_threshold=1,
            endpoint_retry_after_s=60.0,
            endpoint_selection="least_sessions",
            session_move_margin=1,
        )
        server._clients = server._clients[:3]
        first, second, third = server._clients
        capture_keys = [f"task-{i}-0" for i in range(9)]
        started_on_first = capture_keys[0::3]
        started = [self._resolve_rollout(server, capture_key) for capture_key in capture_keys]
        assert started == [first, second, third] * 3
        # The second endpoint's own rollouts finish, then the first endpoint fails and the second one after it.
        for capture_key in capture_keys[1::3]:
            assert await self._release(server, capture_key)
        server._note_endpoint_failure(first)
        assert {self._resolve_rollout(server, capture_key) for capture_key in started_on_first} == {second}
        clock[0] += 10.0
        server._note_endpoint_failure(second)
        assert {self._resolve_rollout(server, capture_key) for capture_key in started_on_first} == {third}
        assert self._session_counts(server) == [0, 0, 6]

        # The first endpoint recovers and its rollouts go back, which forgets the second endpoint.
        clock[0] += 50.0
        assert self._resolve_rollout(server, "task-0-0") is first
        server._note_endpoint_success(first)
        assert [self._resolve_rollout(server, capture_key) for capture_key in started_on_first] == [first] * 3
        assert self._session_counts(server) == [3, 0, 3]
        assert not server._rollout_session_moved_from

        # The second endpoint's interval runs out. No rollout is bound to it or was moved off it, so the next call
        # of any running rollout is its trial call, and only that one.
        clock[0] += 10.0
        assert self._resolve_rollout(server, "task-2-0") is second
        assert self._resolve_rollout(server, "task-5-0") is third
        assert self._resolve_rollout(server, "task-0-0") is first
        assert self._session_counts(server) == [3, 1, 2]
        server._note_endpoint_success(second)
        assert not server._endpoint_failed(second)
        # The recovered endpoint counts for session_move_margin again: a rollout leaves the busiest endpoint for it.
        assert self._resolve_rollout(server, "task-0-0") is second
        assert self._session_counts(server) == [2, 2, 2]
        running = [capture_key for capture_key in capture_keys if capture_key not in capture_keys[1::3]]
        bound = [self._resolve_rollout(server, capture_key) for capture_key in running]
        assert [self._resolve_rollout(server, capture_key) for capture_key in running] == bound
        assert self._session_counts(server) == [2, 2, 2]
        for capture_key in running:
            assert await self._release(server, capture_key)
        assert self._session_counts(server) == [0, 0, 0]

    def test_least_sessions_running_rollouts_restore_a_forgotten_endpoint_through_the_routes(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """The same successive failure through the HTTP routes: six running rollouts and no new ones put both
        failed endpoints back, and session_move_margin evens the endpoints out again."""
        clock = [1000.0]
        monkeypatch.setattr("responses_api_models.vllm_model.app.monotonic", lambda: clock[0])
        server = self._setup_server(
            monkeypatch,
            route_around_failing_endpoints=True,
            endpoint_failure_threshold=1,
            endpoint_retry_after_s=60.0,
            endpoint_selection="least_sessions",
            session_move_margin=1,
        )
        clients = [MagicMock(spec=NeMoGymAsyncOpenAI, base_url=f"http://engine-{i}/v1") for i in range(3)]
        server._clients = clients
        first, second, _ = clients

        def serve(client: MagicMock, *, up: bool) -> None:
            client.create_chat_completion = (
                AsyncMock(return_value=self._served_completion("served"))
                if up
                else AsyncMock(side_effect=_engine_bad_request_error("Internal Server Error", status=500))
            )

        for client in clients:
            serve(client, up=True)
        http = TestClient(server.setup_webserver(), raise_server_exceptions=False)
        chat = {"model": "dummy_model", "messages": [{"role": "user", "content": "hi"}]}

        def call(*capture_keys: str) -> list[bool]:
            return [
                http.post(f"/ng-rollout/{capture_key}/v1/chat/completions", json=chat).status_code == 200
                for capture_key in capture_keys
            ]

        capture_keys = [f"task-{i}-0" for i in range(9)]
        started_on_first = capture_keys[0::3]
        running = [capture_key for capture_key in capture_keys if capture_key not in capture_keys[1::3]]
        assert all(call(*capture_keys)) and self._session_counts(server) == [3, 3, 3]
        # The first endpoint fails, the second endpoint's own rollouts finish, then the second fails as well.
        serve(first, up=False)
        assert call("task-0-0") == [False] and server._endpoint_failed(first)
        for capture_key in capture_keys[1::3]:
            assert http.post("/endpoint_binding/release", json={"session_key": capture_key}).json()["released"]
        assert all(call(*started_on_first)) and self._session_counts(server) == [0, 3, 3]
        clock[0] += 10.0
        serve(second, up=False)
        assert call("task-0-0") == [False] and server._endpoint_failed(second)
        assert all(call(*started_on_first)) and self._session_counts(server) == [0, 0, 6]
        serve(first, up=True)
        serve(second, up=True)

        # The first endpoint's rollouts go back to it, and nothing has called the second yet.
        clock[0] += 50.0
        assert all(call(*started_on_first)) and self._session_counts(server) == [3, 0, 3]
        assert all(call(*running)) and self._session_counts(server) == [3, 0, 3]
        assert [server._endpoint_failed(client) for client in clients] == [False, True, False]
        second.create_chat_completion.assert_not_awaited()
        # Its interval over, the first call is its trial, and a rollout on the busiest endpoint follows.
        clock[0] += 10.0
        assert all(call(*running))
        assert [server._endpoint_failed(client) for client in clients] == [False, False, False]
        assert self._session_counts(server) == [2, 2, 2]
        assert second.create_chat_completion.await_count == 2
        assert all(call(*running)) and self._session_counts(server) == [2, 2, 2]

    async def test_least_sessions_rollout_whose_trial_call_fails_keeps_probing_that_endpoint(
        self, monkeypatch: MonkeyPatch
    ) -> None:
        """The rollout that took a failed endpoint's trial call is moved off it when the call fails, so it is the
        one that probes it from then on: the other rollouts keep their endpoints and their prefix caches."""
        clock = [1000.0]
        monkeypatch.setattr("responses_api_models.vllm_model.app.monotonic", lambda: clock[0])
        server = self._setup_routing_server(
            monkeypatch,
            route_around=True,
            endpoint_failure_threshold=1,
            endpoint_retry_after_s=60.0,
            endpoint_selection="least_sessions",
        )
        server._clients = server._clients[:3]
        first, failed, third = server._clients
        assert [self._resolve_rollout(server, f"task-{i}-0") for i in range(2)] == [first, failed]
        assert [self._resolve_rollout(server, f"task-{i}-0") for i in range(2, 5)] == [third, first, failed]
        server._note_endpoint_failure(failed)
        # A rollout still bound to the failed endpoint has yet to call: the due trial is left to it.
        clock[0] += 60.0
        assert self._resolve_rollout(server, "task-0-0") is first
        assert self._resolve_rollout(server, "task-1-0") is failed
        server._note_endpoint_failure(failed)
        # So is it while a rollout moved off the endpoint is running.
        assert self._resolve_rollout(server, "task-1-0") is third
        assert self._resolve_rollout(server, "task-4-0") is first
        clock[0] += 60.0
        assert self._resolve_rollout(server, "task-0-0") is first
        for capture_key in ("task-1-0", "task-4-0"):
            assert await self._release(server, capture_key)
        assert self._session_counts(server) == [2, 0, 1]

        # Nothing is left to probe the endpoint: the next call takes the trial, and the rest stay.
        assert self._resolve_rollout(server, "task-2-0") is failed
        assert [self._resolve_rollout(server, f"task-{i}-0") for i in (0, 3)] == [first, first]
        server._note_endpoint_failure(failed)
        assert self._resolve_rollout(server, "task-2-0") is third
        for _ in range(2):
            clock[0] += 60.0
            # The other rollouts call first and stay; the rollout whose trial failed takes the next one.
            assert [self._resolve_rollout(server, f"task-{i}-0") for i in (0, 3)] == [first, first]
            assert self._resolve_rollout(server, "task-2-0") is failed
            server._note_endpoint_failure(failed)
            assert self._resolve_rollout(server, "task-2-0") is third
        assert server._rollout_session_moved_from == {"task-2-0": [failed]}
        assert self._session_counts(server) == [2, 0, 1]

    def test_least_sessions_rollout_records_each_failed_endpoint_once(self, monkeypatch: MonkeyPatch) -> None:
        """With every endpoint failed a rollout is bound to one it already left; leaving it again adds nothing."""
        clock = [1000.0]
        monkeypatch.setattr("responses_api_models.vllm_model.app.monotonic", lambda: clock[0])
        server = self._setup_routing_server(
            monkeypatch,
            route_around=True,
            endpoint_failure_threshold=1,
            endpoint_retry_after_s=60.0,
            endpoint_selection="least_sessions",
        )
        server._clients = server._clients[:2]
        first, second = server._clients
        assert self._resolve_rollout(server, "task-0-0") is first
        server._note_endpoint_failure(first)
        assert self._resolve_rollout(server, "task-0-0") is second
        server._note_endpoint_failure(second)

        for _ in range(6):
            self._resolve_rollout(server, "task-0-0")

        assert server._rollout_session_moved_from == {"task-0-0": [first, second]}
        assert sum(self._session_counts(server)) == 1

    def test_least_sessions_keeps_the_hash_for_calls_without_a_rollout(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_routing_server(monkeypatch, route_around=False, endpoint_selection="least_sessions")
        hashed = self._hashed_client_idx("session-a", 4)
        # Rollouts on the endpoints up to the hashed one, so the least-loaded endpoint is another one.
        for i in range(hashed + 1):
            self._resolve_rollout(server, f"task-{i}-0")
        counts = self._session_counts(server)

        picked = server._resolve_client(self._request_for_session("session-a"))

        assert picked is server._clients[hashed]
        # A session no release will end is not counted.
        assert self._session_counts(server) == counts
        assert "session-a" not in server._rollout_session_to_client

    def test_least_sessions_refuses_several_workers(self, monkeypatch: MonkeyPatch) -> None:
        least_sessions = self._setup_server(monkeypatch, endpoint_selection="least_sessions")

        reason = least_sessions.multiple_workers_unsupported_reason()

        assert reason is not None and "endpoint_selection=least_sessions" in reason
        assert self._setup_server(monkeypatch).multiple_workers_unsupported_reason() is None

    def test_session_move_margin_requires_least_sessions(self, monkeypatch: MonkeyPatch) -> None:
        with raises(ValueError, match="session_move_margin requires endpoint_selection=least_sessions"):
            self._setup_server(monkeypatch, session_move_margin=2)
        # A margin of 0 would move a session back and forth between two endpoints one session apart.
        with raises(ValueError, match="greater than or equal to 1"):
            self._setup_server(monkeypatch, endpoint_selection="least_sessions", session_move_margin=0)

    @staticmethod
    def _served_completion(content: str) -> dict:
        return NeMoGymChatCompletion(
            id="chtcmpl",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(role="assistant", content=content, tool_calls=[]),
                )
            ],
        ).model_dump()

    async def test_engine_server_errors_move_the_session_to_a_serving_endpoint(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_server(monkeypatch, route_around_failing_endpoints=True, endpoint_failure_threshold=2)
        dead = MagicMock(spec=NeMoGymAsyncOpenAI, base_url="http://dead/v1")
        dead.create_chat_completion = AsyncMock(
            side_effect=_engine_bad_request_error("Internal Server Error", status=500)
        )
        live = MagicMock(spec=NeMoGymAsyncOpenAI, base_url="http://live/v1")
        live.create_chat_completion = AsyncMock(return_value=self._served_completion("served"))
        server._clients = [dead, live]
        server._session_id_to_client["session-a"] = dead
        request = self._request_for_session("session-a")
        body = NeMoGymChatCompletionCreateParamsNonStreaming(
            model="dummy_model", messages=[NeMoGymChatCompletionUserMessageParam(role="user", content="hi")]
        )

        for _ in range(2):
            with raises(ClientResponseError):
                await server.chat_completions(request, body)
        result = await server.chat_completions(request, body)

        assert result.choices[0].message.content == "served"
        assert dead.create_chat_completion.await_count == 2
        assert live.create_chat_completion.await_count == 1

    async def test_an_engine_refusal_does_not_count_against_its_endpoint(self, monkeypatch: MonkeyPatch) -> None:
        server = self._setup_server(monkeypatch, route_around_failing_endpoints=True, endpoint_failure_threshold=1)
        refusing = MagicMock(spec=NeMoGymAsyncOpenAI, base_url="http://refusing/v1")
        refusing.create_chat_completion = AsyncMock(
            side_effect=_engine_bad_request_error("tools.3.type: Input should be 'function'", status=422)
        )
        server._clients = [refusing, MagicMock(spec=NeMoGymAsyncOpenAI, base_url="http://other/v1")]
        server._session_id_to_client["session-a"] = refusing
        request = self._request_for_session("session-a")
        body = NeMoGymChatCompletionCreateParamsNonStreaming(
            model="dummy_model", messages=[NeMoGymChatCompletionUserMessageParam(role="user", content="hi")]
        )

        with raises(ClientResponseError):
            await server.chat_completions(request, body)

        assert server._resolve_client(request) is refusing

    @mark.parametrize("forward", [False, True])
    async def test_chat_completions_forwards_session_id_as_conversation_id(
        self, monkeypatch: MonkeyPatch, forward: bool
    ) -> None:
        server = self._setup_server(monkeypatch, forward_session_id_as_conversation_id=forward)
        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl-conv",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(role="assistant", content="done", tool_calls=[]),
                )
            ],
        )
        captured_kwargs = {}

        async def mock_create_chat_completion(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_chat_completion.model_dump()

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        server._clients = [mock_client]

        request = MagicMock()
        request.session = {SESSION_ID_KEY: "session-1"}
        request.headers = {}

        await server.chat_completions(
            request,
            NeMoGymChatCompletionCreateParamsNonStreaming(messages=[{"role": "user", "content": "go"}]),
        )

        if forward:
            assert captured_kwargs["conversation_params"] == {"conversation_id": "session-1"}
        else:
            assert "conversation_params" not in captured_kwargs

    def test_responses_multistep(self, monkeypatch: MonkeyPatch):
        server = self._setup_server(monkeypatch)
        app = server.setup_webserver()
        client = TestClient(app)

        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl-123",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="tool_calls",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content="<think>Gathering order status and delivery info...</think>",
                        tool_calls=[
                            NeMoGymChatCompletionMessageToolCall(
                                id="call_123",
                                function=NeMoGymFunction(
                                    name="get_order_status",
                                    arguments='{"order_id": "123"}',
                                ),
                                type="function",
                            ),
                            NeMoGymChatCompletionMessageToolCall(
                                id="call_234",
                                function=NeMoGymFunction(
                                    name="get_delivery_date",
                                    arguments='{"order_id": "234"}',
                                ),
                                type="function",
                            ),
                        ],
                    ),
                )
            ],
        )

        input_messages = [
            NeMoGymEasyInputMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="Check my order status", type="input_text")],
                status="completed",
            ),
            NeMoGymEasyInputMessage(
                type="message",
                role="assistant",
                content=[NeMoGymResponseInputText(text="Sure, one sec.", type="input_text")],
                status="completed",
            ),
        ]

        input_tools = [
            NeMoGymFunctionToolParam(
                name="get_order_status",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The ID of the order",
                        },
                    },
                    "required": ["order_id"],
                },
                type="function",
                description="Get the current status for a given order",
                strict=True,
            ),
            NeMoGymFunctionToolParam(
                name="get_delivery_date",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The ID of the order",
                        },
                    },
                    "required": ["order_id"],
                },
                type="function",
                description="Get the estimated delivery date for a given order",
                strict=True,
            ),
        ]

        expected_response = NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            object="response",
            tools=input_tools,
            created_at=FIXED_TIME,
            model="dummy_model",
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    role="assistant",
                    status="completed",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            type="output_text",
                            text="<think>Gathering order status and delivery info...</think>",
                            annotations=[],
                        )
                    ],
                ),
                NeMoGymResponseFunctionToolCall(
                    type="function_call",
                    name="get_order_status",
                    arguments='{"order_id": "123"}',
                    call_id="call_123",
                    status="completed",
                    id="call_123",
                ),
                NeMoGymResponseFunctionToolCall(
                    type="function_call",
                    name="get_delivery_date",
                    arguments='{"order_id": "234"}',
                    call_id="call_234",
                    status="completed",
                    id="call_234",
                ),
            ],
        )

        mock_method = AsyncMock(return_value=mock_chat_completion)
        monkeypatch.setattr(
            VLLMModel,
            "chat_completions",
            mock_method,
        )

        monkeypatch.setattr("responses_api_models.vllm_model.app.time", lambda: FIXED_TIME)
        monkeypatch.setattr("nemo_gym.models.chat_completions_converter.uuid4", lambda: FakeUUID())

        request_body = NeMoGymResponseCreateParamsNonStreaming(
            input=input_messages,
            tools=input_tools,
        )

        response = client.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        data = response.json()

        expected_dict = expected_response.model_dump()
        assert data == expected_dict

        # Verify input_messages made it to the model
        assert mock_method.await_args is not None
        called_args, _ = mock_method.await_args
        sent_tools = called_args[1].tools

        def _standardize(messages: list) -> list:
            return [
                (
                    i["role"],
                    i["content"][0]["text"] if isinstance(i["content"], list) else i["content"],
                )
                for i in messages
            ]

        assert _standardize([m.model_dump() for m in input_messages]) == _standardize(called_args[1].messages)

        actual_sent_tools = [t["function"] for t in sent_tools]
        expected_sent_tools = [
            {
                "name": "get_order_status",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The ID of the order",
                        }
                    },
                    "required": ["order_id"],
                },
                "description": "Get the current status for a given order",
                "strict": True,
            },
            {
                "name": "get_delivery_date",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The ID of the order",
                        }
                    },
                    "required": ["order_id"],
                },
                "description": "Get the estimated delivery date for a given order",
                "strict": True,
            },
        ]
        assert expected_sent_tools == actual_sent_tools

    def test_responses_multiturn(self, monkeypatch: MonkeyPatch):
        server = self._setup_server(monkeypatch)
        app = server.setup_webserver()
        client = TestClient(app)

        mock_chat_completion_data = NeMoGymChatCompletion(
            id="chtcmpl-123",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content="<think>Searching for a location before analyzing weather patterns...</think>What city and/or region do you need weather data for?",
                        tool_calls=[],
                    ),
                )
            ],
            usage=None,
        )

        input_messages = [
            NeMoGymMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="Hello", type="input_text")],
                status="completed",
            ),
            NeMoGymResponseReasoningItem(
                id="rs_123",
                type="reasoning",
                summary=[
                    NeMoGymSummary(
                        type="summary_text",
                        text="Considering ways to greet the user...",
                    )
                ],
                status="completed",
            ),
            NeMoGymResponseOutputMessage(
                id="msg_123",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    NeMoGymResponseOutputText(type="output_text", text="Hi, how can I help?", annotations=[]),
                ],
            ),
            NeMoGymMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(type="input_text", text="What's the weather?")],
                status="completed",
            ),
        ]

        expected_response = NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            object="response",
            tools=[],
            created_at=FIXED_TIME,
            model="dummy_model",
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    status="completed",
                    role="assistant",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            type="output_text",
                            text="<think>Searching for a location before analyzing weather patterns...</think>What city and/or region do you need weather data for?",
                            annotations=[],
                        )
                    ],
                ),
            ],
        )

        mock_method = AsyncMock(return_value=mock_chat_completion_data)
        monkeypatch.setattr(
            VLLMModel,
            "chat_completions",
            mock_method,
        )
        monkeypatch.setattr("responses_api_models.vllm_model.app.time", lambda: FIXED_TIME)
        monkeypatch.setattr("nemo_gym.models.chat_completions_converter.uuid4", lambda: FakeUUID())

        request_body = NeMoGymResponseCreateParamsNonStreaming(
            input=input_messages,
        )

        response = client.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        data = response.json()

        expected_dict = expected_response.model_dump()
        assert data == expected_dict

        # Verify input_messages made it to the model
        assert mock_method.await_args is not None
        called_args, _ = mock_method.await_args
        sent_messages = called_args[1].messages

        expected_sent_messages = [
            {"content": [{"text": "Hello", "type": "text"}], "role": "user"},
            {
                "content": "<think>Considering ways to greet the user...</think>Hi, how can I help?",
                "role": "assistant",
            },
            {
                "content": [{"text": "What's the weather?", "type": "text"}],
                "role": "user",
            },
        ]

        assert expected_sent_messages == sent_messages

    def test_responses_multistep_multiturn(self, monkeypatch: MonkeyPatch):
        server = self._setup_server(monkeypatch)
        app = server.setup_webserver()
        client = TestClient(app)

        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl-123",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="tool_calls",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content="<think>Order #1234 is shipped and scheduled for delivery tomorrow. Tomorrow's date is 2025-08-14. The next day is 2025-08-15 and is not a holiday. I need to send a note to the courier to update the delivery date to 2025-08-15.</think>",
                        tool_calls=[
                            NeMoGymChatCompletionMessageToolCall(
                                id="call_123",
                                function=NeMoGymFunction(
                                    name="get_order_status",
                                    arguments='{"order_id": "1234"}',
                                ),
                                type="function",
                            ),
                            NeMoGymChatCompletionMessageToolCall(
                                id="call_123",
                                function=NeMoGymFunction(
                                    name="get_delivery_date",
                                    arguments='{"order_id": "1234"}',
                                ),
                                type="function",
                            ),
                            NeMoGymChatCompletionMessageToolCall(
                                id="call_123",
                                function=NeMoGymFunction(
                                    name="reschedule_delivery",
                                    arguments='{"order_id": "1234", "date": "2025-08-15"}',
                                ),
                                type="function",
                            ),
                        ],
                    ),
                )
            ],
            usage=None,
        )

        input_messages = [
            NeMoGymMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="Hi, can you check my order?", type="input_text")],
                status="completed",
            ),
            NeMoGymResponseReasoningItem(
                id="rs_123",
                type="reasoning",
                summary=[
                    NeMoGymSummary(
                        type="summary_text",
                        text="Checking order details...",
                    )
                ],
                status="completed",
            ),
            NeMoGymResponseOutputMessage(
                id="msg_123",
                type="message",
                role="assistant",
                status="completed",
                content=[NeMoGymResponseOutputText(text="Sure, one sec.", type="output_text", annotations=[])],
            ),
            NeMoGymResponseOutputMessage(
                id="msg_123",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    NeMoGymResponseOutputText(
                        text="Gathering order status and delivery info..",
                        type="output_text",
                        annotations=[],
                    )
                ],
            ),
            NeMoGymResponseFunctionToolCall(
                type="function_call",
                call_id="call_123",
                name="get_order_status",
                arguments='{"order_id": "1234"}',
                status="completed",
            ),
            NeMoGymFunctionCallOutput(
                call_id="call_123",
                output='{"order_status": "shipped"}',
                type="function_call_output",
            ),
            NeMoGymResponseFunctionToolCall(
                type="function_call",
                call_id="call_123",
                name="get_delivery_date",
                arguments='{"order_id": "1234"}',
                status="completed",
            ),
            NeMoGymFunctionCallOutput(
                call_id="call_123",
                output='{"delivery_date": "2025-08-14"}',
                type="function_call_output",
            ),
            NeMoGymResponseOutputMessage(
                id="msg_123",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    NeMoGymResponseOutputText(
                        text="Order #1234 is shipped and arrives tomorrow.",
                        type="output_text",
                        annotations=[],
                    )
                ],
            ),
            NeMoGymMessage(
                type="message",
                role="user",
                content=[
                    NeMoGymResponseInputText(
                        text="I need to change my delivery date to the day after.",
                        type="input_text",
                    )
                ],
                status="completed",
            ),
        ]

        input_tools = [
            NeMoGymFunctionToolParam(
                name="reschedule_delivery",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The ID of the order",
                        },
                        "date": {
                            "type": "date",
                            "description": "New delivery date in YYYY-MM-DD format",
                        },
                        "note": {
                            "type": "string",
                            "description": "Leave a note for the driver",
                        },
                    },
                    "required": ["order_id", "date"],
                },
                type="function",
                description="Request to postpone delivery to a later date",
                strict=True,
            ),
        ]

        expected_response = NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            object="response",
            tools=input_tools,
            created_at=FIXED_TIME,
            model="dummy_model",
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    status="completed",
                    role="assistant",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            type="output_text",
                            text="<think>Order #1234 is shipped and scheduled for delivery tomorrow. Tomorrow's date is 2025-08-14. The next day is 2025-08-15 and is not a holiday. I need to send a note to the courier to update the delivery date to 2025-08-15.</think>",
                            annotations=[],
                        )
                    ],
                ),
                NeMoGymResponseFunctionToolCall(
                    call_id="call_123",
                    type="function_call",
                    name="get_order_status",
                    arguments='{"order_id": "1234"}',
                    status="completed",
                    id="call_123",
                ),
                NeMoGymResponseFunctionToolCall(
                    call_id="call_123",
                    type="function_call",
                    name="get_delivery_date",
                    arguments='{"order_id": "1234"}',
                    status="completed",
                    id="call_123",
                ),
                NeMoGymResponseFunctionToolCall(
                    call_id="call_123",
                    type="function_call",
                    name="reschedule_delivery",
                    arguments='{"order_id": "1234", "date": "2025-08-15"}',
                    status="completed",
                    id="call_123",
                ),
            ],
        )

        mock_method = AsyncMock(return_value=mock_chat_completion)
        monkeypatch.setattr(
            VLLMModel,
            "chat_completions",
            mock_method,
        )
        monkeypatch.setattr("responses_api_models.vllm_model.app.time", lambda: FIXED_TIME)
        monkeypatch.setattr("nemo_gym.models.chat_completions_converter.uuid4", lambda: FakeUUID())

        request_body = NeMoGymResponseCreateParamsNonStreaming(
            input=input_messages,
            tools=input_tools,
        )

        response = client.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        data = response.json()

        expected_dict = expected_response.model_dump()
        assert data == expected_dict

        # Verify input_messages made it to the model
        assert mock_method.await_args is not None
        called_args, _ = mock_method.await_args
        sent_messages = called_args[1].messages
        sent_tools = called_args[1].tools

        expected_sent_messages = [
            {
                "content": [{"text": "Hi, can you check my order?", "type": "text"}],
                "role": "user",
            },
            {
                "content": "<think>Checking order details...</think>Sure, one sec.Gathering order status and delivery info..",
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "function": {
                            "arguments": '{"order_id": "1234"}',
                            "name": "get_order_status",
                        },
                        "type": "function",
                    }
                ],
            },
            {
                "content": '{"order_status": "shipped"}',
                "role": "tool",
                "tool_call_id": "call_123",
            },
            {
                "content": None,
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "function": {
                            "arguments": '{"order_id": "1234"}',
                            "name": "get_delivery_date",
                        },
                        "type": "function",
                    }
                ],
            },
            {
                "content": '{"delivery_date": "2025-08-14"}',
                "role": "tool",
                "tool_call_id": "call_123",
            },
            {
                "content": "Order #1234 is shipped and arrives tomorrow.",
                "role": "assistant",
            },
            {
                "content": [
                    {
                        "text": "I need to change my delivery date to the day after.",
                        "type": "text",
                    }
                ],
                "role": "user",
            },
        ]

        assert expected_sent_messages == sent_messages

        actual_sent_tools = [t["function"] for t in sent_tools]
        expected_sent_tools = [
            {
                "name": "reschedule_delivery",
                "description": "Request to postpone delivery to a later date",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The ID of the order",
                        },
                        "date": {
                            "type": "date",
                            "description": "New delivery date in YYYY-MM-DD format",
                        },
                        "note": {
                            "type": "string",
                            "description": "Leave a note for the driver",
                        },
                    },
                    "required": ["order_id", "date"],
                },
                "strict": True,
            }
        ]
        assert expected_sent_tools == actual_sent_tools

    @mark.parametrize(
        "single_input, _, mock_chat_completion, expected_response",
        PARAMETERIZE_DATA,
        ids=[
            "ez_list",
            "ez_str",
            "str_only",
            "input_msg",
            "tc",
            "fc_out",
            "rzning",
            "multi_rzning",
            "output_msg",
        ],
    )
    def test_responses_e2e(
        self,
        monkeypatch: MonkeyPatch,
        single_input: Union[str, NeMoGymResponseInput],
        _,
        mock_chat_completion: NeMoGymChatCompletion,
        expected_response: NeMoGymResponse,
    ):
        """
        Test entire pipeline from api endpoint -> final output:
        Response Create Params -> Response
        """
        server = self._setup_server(monkeypatch)
        server._converter.uses_reasoning_parser = True
        app = server.setup_webserver()
        client = TestClient(app)

        monkeypatch.setattr("nemo_gym.models.chat_completions_converter.uuid4", lambda: FakeUUID())
        monkeypatch.setattr("responses_api_models.vllm_model.app.time", lambda: FIXED_TIME)

        responses_create_params = NeMoGymResponseCreateParamsNonStreaming(input=single_input)

        monkeypatch.setattr(
            VLLMModel,
            "chat_completions",
            AsyncMock(return_value=mock_chat_completion),
        )

        response = client.post(
            "/v1/responses",
            json=responses_create_params.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        assert expected_response.model_dump() == response.json()

    @mark.parametrize(
        "single_input, expected_chat_completion_create_params, _, __",
        PARAMETERIZE_DATA,
        ids=[
            "ez_list",
            "ez_str",
            "str_only",
            "input_msg",
            "tc",
            "fc_out",
            "rzning",
            "multi_rzning",
            "output_msg",
        ],
    )
    def test_responses_to_chat_completion_create_params(
        self,
        monkeypatch: MonkeyPatch,
        single_input: Union[str, NeMoGymResponseInput],
        expected_chat_completion_create_params: NeMoGymChatCompletionCreateParamsNonStreaming,
        _,
        __,
    ):
        """
        Tests conversion from api endpoint -> internal request schema
        Response Params -> Chat Completion Params
        """
        server = self._setup_server(monkeypatch)
        app = server.setup_webserver()
        client = TestClient(app)

        responses_create_params = NeMoGymResponseCreateParamsNonStreaming(input=single_input)

        captured_params: dict[str, Any] = {}

        # Returning this dummy response allows us to call /responses vs.
        # server._converter.responses_to_chat_completion_create_params() directly
        async def _mock_and_capture(self, request, create_params):
            captured_params["value"] = create_params
            return NeMoGymChatCompletion(
                id="chtcmpl-123",
                choices=[
                    NeMoGymChoice(
                        index=0,
                        finish_reason="stop",
                        message=NeMoGymChatCompletionMessage(role="assistant", content="some response"),
                    )
                ],
                created=123,
                model="mock-model",
                object="chat.completion",
            )

        monkeypatch.setattr(VLLMModel, "chat_completions", _mock_and_capture)

        response = client.post(
            "/v1/responses",
            json=responses_create_params.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        assert captured_params["value"] == expected_chat_completion_create_params

    def test_client_session_routing(self):
        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8081,
            base_url=["http://api.openai.com/v1", "http://api.openai.com/v2"],
            api_key="dummy_key",  # pragma: allowlist secret
            model="dummy_model",
            entrypoint="",
            name="",
            return_token_id_information=False,
            uses_reasoning_parser=False,
        )
        server = VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))
        app = server.setup_webserver()

        assert len(server._clients) == 2

        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content="",
                        tool_calls=[],
                    ),
                )
            ],
        )

        input_messages = [
            NeMoGymEasyInputMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="Check my order status", type="input_text")],
                status="completed",
            ),
        ]
        request_body = NeMoGymResponseCreateParamsNonStreaming(
            input=input_messages,
        )

        mock_chat_completion_1 = mock_chat_completion.model_copy(deep=True)
        mock_chat_completion_1.choices[0].message.content = "1"
        mock_method_1 = AsyncMock(return_value=mock_chat_completion_1.model_dump())
        client_1 = MagicMock(spec=NeMoGymAsyncOpenAI)
        client_1.create_chat_completion = mock_method_1

        mock_chat_completion_2 = mock_chat_completion.model_copy(deep=True)
        mock_chat_completion_2.choices[0].message.content = "2"
        mock_method_2 = AsyncMock(return_value=mock_chat_completion_2.model_dump())
        client_2 = MagicMock(spec=NeMoGymAsyncOpenAI)
        client_2.create_chat_completion = mock_method_2

        server._clients = [client_1, client_2]

        # Record the backend selected for each new session.
        client_1 = TestClient(app)
        response_1_1 = client_1.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response_1_1.status_code == 200
        data = response_1_1.json()
        routed_output_1 = data["output"][0]["content"][0]["text"]

        client_2 = TestClient(app)
        response_2_1 = client_2.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response_2_1.status_code == 200
        data = response_2_1.json()
        routed_output_2 = data["output"][0]["content"][0]["text"]

        client_3 = TestClient(app)
        response_3_1 = client_3.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response_3_1.status_code == 200
        data = response_3_1.json()
        routed_output_3 = data["output"][0]["content"][0]["text"]

        # TestClient preserves the session cookie, so every second request must
        # return through the same backend selected for that session's first request.
        response_1_2 = client_1.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response_1_2.status_code == 200
        data = response_1_2.json()
        assert data["output"][0]["content"][0]["text"] == routed_output_1

        # We do this out of order as 1 -> 3 -> 2 instead of 1 -> 2 -> 3 to test any ordering effects.
        response_3_2 = client_3.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response_3_2.status_code == 200
        data = response_3_2.json()
        assert data["output"][0]["content"][0]["text"] == routed_output_3

        response_2_2 = client_2.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response_2_2.status_code == 200
        data = response_2_2.json()
        assert data["output"][0]["content"][0]["text"] == routed_output_2

    @mark.parametrize("reasoning_field", ["reasoning_content", "reasoning"])
    @mark.parametrize("format_type", ["json_schema", "json_object"])
    def test_structured_responses_preserve_literal_tags_and_judge_schema(
        self, monkeypatch, reasoning_field, format_type
    ):
        server = self._setup_server(monkeypatch)
        server.config.uses_reasoning_parser = server._converter.uses_reasoning_parser = True
        verdict = {"coverage_outcome": "fulfilled", "justification": "Literal <think>text</think> stays"}
        final = json.dumps(verdict)
        upstream = AsyncMock(
            return_value={
                "id": "judge",
                "model": "test",
                "created": 0,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": final,
                            reasoning_field: "Check the claim",
                        },
                    }
                ],
            }
        )
        server._clients = [MagicMock(create_chat_completion=upstream)]
        schema = {
            "type": "object",
            "properties": {"coverage_outcome": {"type": "string"}, "justification": {"type": "string"}},
            "required": ["coverage_outcome", "justification"],
            "additionalProperties": False,
        }
        format_config = {"type": format_type}
        if format_type == "json_schema":
            format_config.update(name="verdict", schema=schema, strict=True)
        with TestClient(server.setup_webserver()) as client:
            response = client.post(
                "/v1/responses",
                json={
                    "input": [{"role": "user", "content": "Judge this claim"}],
                    "text": {"format": format_config},
                    "temperature": 0,
                    "max_output_tokens": 2048,
                },
            )
        assert response.status_code == 200
        output = response.json()["output"]
        assert [item["type"] for item in output] == ["reasoning", "message"]
        assert output[0]["summary"][0]["text"] == "Check the claim"
        assert output[1]["content"][0]["text"] == final
        sent = upstream.await_args.kwargs
        expected = {"type": format_type}
        if format_type == "json_schema":
            expected["json_schema"] = {"name": "verdict", "schema": schema, "strict": True}
        assert sent["response_format"] == expected
        assert sent["temperature"] == 0 and sent["max_tokens"] == 2048

    def test_responses_reasoning_parser(self, monkeypatch: MonkeyPatch):
        server = self._setup_server(monkeypatch)
        server.config.uses_reasoning_parser = True
        server._converter.uses_reasoning_parser = True

        app = server.setup_webserver()
        client = TestClient(app)

        # START: First turn
        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl-123",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="tool_calls",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content=" hello hello",
                        tool_calls=[
                            NeMoGymChatCompletionMessageToolCall(
                                id="call_123",
                                function=NeMoGymFunction(
                                    name="get_order_status",
                                    arguments='{"order_id": "123"}',
                                ),
                                type="function",
                            ),
                            NeMoGymChatCompletionMessageToolCall(
                                id="call_234",
                                function=NeMoGymFunction(
                                    name="get_delivery_date",
                                    arguments='{"order_id": "234"}',
                                ),
                                type="function",
                            ),
                        ],
                        reasoning_content="Gathering order status and delivery info...",
                    ),
                )
            ],
        )

        input_messages = [
            NeMoGymEasyInputMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="Check my order status", type="input_text")],
                status="completed",
            ),
            NeMoGymResponseReasoningItem(
                id="rs_123",
                status="completed",
                type="reasoning",
                summary=[
                    NeMoGymSummary(
                        type="summary_text",
                        text="First reasoning item",
                    )
                ],
            ),
            NeMoGymEasyInputMessage(
                type="message",
                role="assistant",
                content=[NeMoGymResponseInputText(text="Sure, one sec.", type="input_text")],
                status="completed",
            ),
            NeMoGymEasyInputMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="cool", type="input_text")],
                status="completed",
            ),
            NeMoGymEasyInputMessage(
                type="message",
                role="assistant",
                content=[NeMoGymResponseInputText(text="I'm still checking", type="input_text")],
                status="completed",
            ),
            NeMoGymEasyInputMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="ok", type="input_text")],
                status="completed",
            ),
        ]

        input_tools = [
            NeMoGymFunctionToolParam(
                name="get_order_status",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The ID of the order",
                        },
                    },
                    "required": ["order_id"],
                },
                type="function",
                description="Get the current status for a given order",
                strict=True,
            ),
            NeMoGymFunctionToolParam(
                name="get_delivery_date",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The ID of the order",
                        },
                    },
                    "required": ["order_id"],
                },
                type="function",
                description="Get the estimated delivery date for a given order",
                strict=True,
            ),
        ]

        expected_response = NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            object="response",
            tools=input_tools,
            created_at=FIXED_TIME,
            model="dummy_model",
            output=[
                NeMoGymResponseReasoningItem(
                    id="rs_123",
                    status="completed",
                    type="reasoning",
                    summary=[
                        NeMoGymSummary(
                            type="summary_text",
                            text="Gathering order status and delivery info...",
                        )
                    ],
                ),
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    status="completed",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            type="output_text",
                            text=" hello hello",
                            annotations=[],
                            logprobs=None,
                        )
                    ],
                ),
                NeMoGymResponseFunctionToolCall(
                    type="function_call",
                    name="get_order_status",
                    arguments='{"order_id": "123"}',
                    call_id="call_123",
                    status="completed",
                    id="call_123",
                ),
                NeMoGymResponseFunctionToolCall(
                    type="function_call",
                    name="get_delivery_date",
                    arguments='{"order_id": "234"}',
                    call_id="call_234",
                    status="completed",
                    id="call_234",
                ),
            ],
        )

        mock_method = AsyncMock(return_value=mock_chat_completion.model_dump())
        monkeypatch.setattr(
            server._clients[0].__class__,
            "create_chat_completion",
            mock_method,
        )

        monkeypatch.setattr("responses_api_models.vllm_model.app.time", lambda: FIXED_TIME)
        monkeypatch.setattr("nemo_gym.models.chat_completions_converter.uuid4", lambda: FakeUUID())

        request_body = NeMoGymResponseCreateParamsNonStreaming(
            input=input_messages,
            tools=input_tools,
        )

        response = client.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        data = response.json()

        expected_dict = expected_response.model_dump()
        assert data == expected_dict

        expected_messages = [
            {"content": [{"text": "Check my order status", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "Sure, one sec.",
                "reasoning_content": "First reasoning item",
                "reasoning": "First reasoning item",
            },
            {"content": [{"text": "cool", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "I'm still checking",
            },
            {"content": [{"text": "ok", "type": "text"}], "role": "user"},
        ]
        actual_messages = mock_method.call_args.kwargs["messages"]
        assert expected_messages == actual_messages

        # START: Second turn
        input_messages = [
            *input_messages,
            *data["output"],
            NeMoGymEasyInputMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="user", type="input_text")],
                status="completed",
            ),
        ]
        request_body = NeMoGymResponseCreateParamsNonStreaming(
            input=input_messages,
            tools=input_tools,
        )

        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl-123",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="tool_calls",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        # Test the None path ehre
                        content=None,
                        tool_calls=[],
                        reasoning_content="None content test",
                    ),
                )
            ],
        )
        mock_method = AsyncMock(return_value=mock_chat_completion.model_dump())
        monkeypatch.setattr(
            server._clients[0].__class__,
            "create_chat_completion",
            mock_method,
        )

        response = client.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        data = response.json()

        expected_response = NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            object="response",
            tools=input_tools,
            created_at=FIXED_TIME,
            model="dummy_model",
            output=[
                NeMoGymResponseReasoningItem(
                    id="rs_123",
                    status="completed",
                    type="reasoning",
                    summary=[
                        NeMoGymSummary(
                            type="summary_text",
                            text="None content test",
                        )
                    ],
                ),
            ],
        )
        expected_dict = expected_response.model_dump()
        assert data == expected_dict

        expected_messages = [
            {"content": [{"text": "Check my order status", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "Sure, one sec.",
                "reasoning_content": "First reasoning item",
                "reasoning": "First reasoning item",
            },
            {"content": [{"text": "cool", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "I'm still checking",
            },
            {"content": [{"text": "ok", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": " hello hello",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "function": {"arguments": '{"order_id": "123"}', "name": "get_order_status"},
                        "type": "function",
                    },
                    {
                        "id": "call_234",
                        "function": {"arguments": '{"order_id": "234"}', "name": "get_delivery_date"},
                        "type": "function",
                    },
                ],
                "reasoning_content": "Gathering order status and delivery info...",
                "reasoning": "Gathering order status and delivery info...",
            },
            {"content": [{"text": "user", "type": "text"}], "role": "user"},
        ]
        actual_messages = mock_method.call_args.kwargs["messages"]
        assert expected_messages == actual_messages

        # START: Third turn
        input_messages = [
            *input_messages,
            *data["output"],
            NeMoGymEasyInputMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="user", type="input_text")],
                status="completed",
            ),
        ]
        request_body = NeMoGymResponseCreateParamsNonStreaming(
            input=input_messages,
            tools=input_tools,
        )

        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl-123",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="tool_calls",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        # Test the None path ehre
                        content="None reasoning test",
                        tool_calls=[],
                        reasoning_content=None,
                    ),
                )
            ],
        )
        mock_method = AsyncMock(return_value=mock_chat_completion.model_dump())
        monkeypatch.setattr(
            server._clients[0].__class__,
            "create_chat_completion",
            mock_method,
        )

        response = client.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        data = response.json()

        expected_response = NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            object="response",
            tools=input_tools,
            created_at=FIXED_TIME,
            model="dummy_model",
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    status="completed",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            type="output_text",
                            text="None reasoning test",
                            annotations=[],
                            logprobs=None,
                        )
                    ],
                ),
            ],
        )
        expected_dict = expected_response.model_dump()
        assert data == expected_dict

        expected_messages = [
            {"content": [{"text": "Check my order status", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "Sure, one sec.",
                "reasoning_content": "First reasoning item",
                "reasoning": "First reasoning item",
            },
            {"content": [{"text": "cool", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "I'm still checking",
            },
            {"content": [{"text": "ok", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": " hello hello",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "function": {"arguments": '{"order_id": "123"}', "name": "get_order_status"},
                        "type": "function",
                    },
                    {
                        "id": "call_234",
                        "function": {"arguments": '{"order_id": "234"}', "name": "get_delivery_date"},
                        "type": "function",
                    },
                ],
                "reasoning_content": "Gathering order status and delivery info...",
                "reasoning": "Gathering order status and delivery info...",
            },
            {"content": [{"text": "user", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "None content test",
                "reasoning": "None content test",
            },
            {"content": [{"text": "user", "type": "text"}], "role": "user"},
        ]
        actual_messages = mock_method.call_args.kwargs["messages"]
        assert expected_messages == actual_messages

    def test_responses_reasoning_parser_reasoning(self, monkeypatch: MonkeyPatch):
        # See the TODO wrt reasoning_content in vllm_model/app.py
        server = self._setup_server(monkeypatch)
        server.config.uses_reasoning_parser = True
        server._converter.uses_reasoning_parser = True

        app = server.setup_webserver()
        client = TestClient(app)

        # START: First turn
        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl-123",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="tool_calls",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content=" hello hello",
                        tool_calls=[
                            NeMoGymChatCompletionMessageToolCall(
                                id="call_123",
                                function=NeMoGymFunction(
                                    name="get_order_status",
                                    arguments='{"order_id": "123"}',
                                ),
                                type="function",
                            ),
                            NeMoGymChatCompletionMessageToolCall(
                                id="call_234",
                                function=NeMoGymFunction(
                                    name="get_delivery_date",
                                    arguments='{"order_id": "234"}',
                                ),
                                type="function",
                            ),
                        ],
                        reasoning="Gathering order status and delivery info...",
                    ),
                )
            ],
        )

        input_messages = [
            NeMoGymEasyInputMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="Check my order status", type="input_text")],
                status="completed",
            ),
            NeMoGymResponseReasoningItem(
                id="rs_123",
                status="completed",
                type="reasoning",
                summary=[
                    NeMoGymSummary(
                        type="summary_text",
                        text="First reasoning item",
                    )
                ],
            ),
            NeMoGymEasyInputMessage(
                type="message",
                role="assistant",
                content=[NeMoGymResponseInputText(text="Sure, one sec.", type="input_text")],
                status="completed",
            ),
            NeMoGymEasyInputMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="cool", type="input_text")],
                status="completed",
            ),
            NeMoGymEasyInputMessage(
                type="message",
                role="assistant",
                content=[NeMoGymResponseInputText(text="I'm still checking", type="input_text")],
                status="completed",
            ),
            NeMoGymEasyInputMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="ok", type="input_text")],
                status="completed",
            ),
        ]

        input_tools = [
            NeMoGymFunctionToolParam(
                name="get_order_status",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The ID of the order",
                        },
                    },
                    "required": ["order_id"],
                },
                type="function",
                description="Get the current status for a given order",
                strict=True,
            ),
            NeMoGymFunctionToolParam(
                name="get_delivery_date",
                parameters={
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The ID of the order",
                        },
                    },
                    "required": ["order_id"],
                },
                type="function",
                description="Get the estimated delivery date for a given order",
                strict=True,
            ),
        ]

        expected_response = NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            object="response",
            tools=input_tools,
            created_at=FIXED_TIME,
            model="dummy_model",
            output=[
                NeMoGymResponseReasoningItem(
                    id="rs_123",
                    status="completed",
                    type="reasoning",
                    summary=[
                        NeMoGymSummary(
                            type="summary_text",
                            text="Gathering order status and delivery info...",
                        )
                    ],
                ),
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    status="completed",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            type="output_text",
                            text=" hello hello",
                            annotations=[],
                            logprobs=None,
                        )
                    ],
                ),
                NeMoGymResponseFunctionToolCall(
                    type="function_call",
                    name="get_order_status",
                    arguments='{"order_id": "123"}',
                    call_id="call_123",
                    status="completed",
                    id="call_123",
                ),
                NeMoGymResponseFunctionToolCall(
                    type="function_call",
                    name="get_delivery_date",
                    arguments='{"order_id": "234"}',
                    call_id="call_234",
                    status="completed",
                    id="call_234",
                ),
            ],
        )

        mock_method = AsyncMock(return_value=mock_chat_completion.model_dump())
        monkeypatch.setattr(
            server._clients[0].__class__,
            "create_chat_completion",
            mock_method,
        )

        monkeypatch.setattr("responses_api_models.vllm_model.app.time", lambda: FIXED_TIME)
        monkeypatch.setattr("nemo_gym.models.chat_completions_converter.uuid4", lambda: FakeUUID())

        request_body = NeMoGymResponseCreateParamsNonStreaming(
            input=input_messages,
            tools=input_tools,
        )

        response = client.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        data = response.json()

        expected_dict = expected_response.model_dump()
        assert data == expected_dict

        expected_messages = [
            {"content": [{"text": "Check my order status", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "Sure, one sec.",
                "reasoning_content": "First reasoning item",
                "reasoning": "First reasoning item",
            },
            {"content": [{"text": "cool", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "I'm still checking",
            },
            {"content": [{"text": "ok", "type": "text"}], "role": "user"},
        ]
        actual_messages = mock_method.call_args.kwargs["messages"]
        assert expected_messages == actual_messages

        # START: Second turn
        input_messages = [
            *input_messages,
            *data["output"],
            NeMoGymEasyInputMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="user", type="input_text")],
                status="completed",
            ),
        ]
        request_body = NeMoGymResponseCreateParamsNonStreaming(
            input=input_messages,
            tools=input_tools,
        )

        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl-123",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="tool_calls",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        # Test the None path ehre
                        content=None,
                        tool_calls=[],
                        reasoning="None content test",
                    ),
                )
            ],
        )
        mock_method = AsyncMock(return_value=mock_chat_completion.model_dump())
        monkeypatch.setattr(
            server._clients[0].__class__,
            "create_chat_completion",
            mock_method,
        )

        response = client.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        data = response.json()

        expected_response = NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            object="response",
            tools=input_tools,
            created_at=FIXED_TIME,
            model="dummy_model",
            output=[
                NeMoGymResponseReasoningItem(
                    id="rs_123",
                    status="completed",
                    type="reasoning",
                    summary=[
                        NeMoGymSummary(
                            type="summary_text",
                            text="None content test",
                        )
                    ],
                ),
            ],
        )
        expected_dict = expected_response.model_dump()
        assert data == expected_dict

        expected_messages = [
            {"content": [{"text": "Check my order status", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "Sure, one sec.",
                "reasoning_content": "First reasoning item",
                "reasoning": "First reasoning item",
            },
            {"content": [{"text": "cool", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "I'm still checking",
            },
            {"content": [{"text": "ok", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": " hello hello",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "function": {"arguments": '{"order_id": "123"}', "name": "get_order_status"},
                        "type": "function",
                    },
                    {
                        "id": "call_234",
                        "function": {"arguments": '{"order_id": "234"}', "name": "get_delivery_date"},
                        "type": "function",
                    },
                ],
                "reasoning_content": "Gathering order status and delivery info...",
                "reasoning": "Gathering order status and delivery info...",
            },
            {"content": [{"text": "user", "type": "text"}], "role": "user"},
        ]
        actual_messages = mock_method.call_args.kwargs["messages"]
        assert expected_messages == actual_messages

        # START: Third turn
        input_messages = [
            *input_messages,
            *data["output"],
            NeMoGymEasyInputMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="user", type="input_text")],
                status="completed",
            ),
        ]
        request_body = NeMoGymResponseCreateParamsNonStreaming(
            input=input_messages,
            tools=input_tools,
        )

        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl-123",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="tool_calls",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        # Test the None path ehre
                        content="None reasoning test",
                        tool_calls=[],
                        reasoning=None,
                    ),
                )
            ],
        )
        mock_method = AsyncMock(return_value=mock_chat_completion.model_dump())
        monkeypatch.setattr(
            server._clients[0].__class__,
            "create_chat_completion",
            mock_method,
        )

        response = client.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        data = response.json()

        expected_response = NeMoGymResponse(
            **COMMON_RESPONSE_PARAMS,
            id="resp_123",
            object="response",
            tools=input_tools,
            created_at=FIXED_TIME,
            model="dummy_model",
            output=[
                NeMoGymResponseOutputMessage(
                    id="msg_123",
                    status="completed",
                    type="message",
                    content=[
                        NeMoGymResponseOutputText(
                            type="output_text",
                            text="None reasoning test",
                            annotations=[],
                            logprobs=None,
                        )
                    ],
                ),
            ],
        )
        expected_dict = expected_response.model_dump()
        assert data == expected_dict

        expected_messages = [
            {"content": [{"text": "Check my order status", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "Sure, one sec.",
                "reasoning_content": "First reasoning item",
                "reasoning": "First reasoning item",
            },
            {"content": [{"text": "cool", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "I'm still checking",
            },
            {"content": [{"text": "ok", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": " hello hello",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "function": {"arguments": '{"order_id": "123"}', "name": "get_order_status"},
                        "type": "function",
                    },
                    {
                        "id": "call_234",
                        "function": {"arguments": '{"order_id": "234"}', "name": "get_delivery_date"},
                        "type": "function",
                    },
                ],
                "reasoning_content": "Gathering order status and delivery info...",
                "reasoning": "Gathering order status and delivery info...",
            },
            {"content": [{"text": "user", "type": "text"}], "role": "user"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "None content test",
                "reasoning": "None content test",
            },
            {"content": [{"text": "user", "type": "text"}], "role": "user"},
        ]
        actual_messages = mock_method.call_args.kwargs["messages"]
        assert expected_messages == actual_messages

    def test_responses_sequential_reasoning_allowed_False(self, monkeypatch: MonkeyPatch):
        server = self._setup_server(monkeypatch)
        server.config.uses_reasoning_parser = True
        server.config.sequential_reasoning_allowed = False

        app = server.setup_webserver()
        client = TestClient(app)

        input_messages = [
            NeMoGymEasyInputMessage(
                type="message",
                role="user",
                content=[NeMoGymResponseInputText(text="Check my order status", type="input_text")],
                status="completed",
            ),
            NeMoGymResponseReasoningItem(
                id="rs_123",
                status="completed",
                type="reasoning",
                summary=[
                    NeMoGymSummary(
                        type="summary_text",
                        text="First reasoning item",
                    )
                ],
            ),
        ]

        expected_response = NeMoGymResponse(
            **(COMMON_RESPONSE_PARAMS | {"status": "incomplete"}),
            id="resp_123",
            object="response",
            tools=[],
            created_at=FIXED_TIME,
            model="dummy_model",
            output=[
                {
                    "content": [
                        {
                            "annotations": [],
                            "logprobs": None,
                            "text": "",
                            "type": "output_text",
                        },
                    ],
                    "id": "msg_123",
                    "role": "assistant",
                    "status": "completed",
                    "type": "message",
                },
            ],
            incomplete_details={"reason": "content_filter"},
        )

        request_body = NeMoGymResponseCreateParamsNonStreaming(
            input=input_messages,
            tools=[],
        )

        monkeypatch.setattr("responses_api_models.vllm_model.app.time", lambda: FIXED_TIME)
        monkeypatch.setattr("nemo_gym.models.chat_completions_converter.uuid4", lambda: FakeUUID())

        response = client.post(
            "/v1/responses",
            json=request_body.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        data = response.json()

        expected_dict = expected_response.model_dump()
        assert data == expected_dict


class TestChatCompletionsConverter:
    def setup_method(self, _):
        self.converter = ChatCompletionsConverter(return_token_id_information=False)

    def test_responses_input_types_EasyInputMessageParam(self) -> None:
        """
        Tests the conversion of ResponseCreateParams to ChatCompletionCreateParams
        """

        responses_create_params = NeMoGymResponseCreateParamsNonStreaming(
            input=[
                # ----- Baseline -----
                NeMoGymEasyInputMessage(
                    content="my content",
                    role="user",
                    type="message",
                ),
                # ----- Ablate `content` -----
                NeMoGymEasyInputMessage(
                    content=[
                        NeMoGymResponseInputText(
                            type="input_text",
                            text="my content 1",
                        ),
                        NeMoGymResponseInputText(
                            type="input_text",
                            text="my content 2",
                        ),
                    ],
                    role="user",
                    type="message",
                ),
                # ----- Ablate `role` -----
                NeMoGymEasyInputMessage(
                    content=[NeMoGymResponseInputText(text="assistant content", type="input_text")],
                    role="assistant",
                    type="message",
                ),
                NeMoGymEasyInputMessage(
                    content=[NeMoGymResponseInputText(text="system content", type="input_text")],
                    role="system",
                    type="message",
                ),
                NeMoGymEasyInputMessage(
                    content=[NeMoGymResponseInputText(text="developer content", type="input_text")],
                    role="developer",
                    type="message",
                ),
                # ----- Ablate `type` -----
                NeMoGymEasyInputMessage(
                    content=[NeMoGymResponseInputText(text="user content", type="input_text")],
                    role="user",
                    # type (omitted)
                ),
            ],
        )

        expected_chat_completion_create_params = NeMoGymChatCompletionCreateParamsNonStreaming(
            parallel_tool_calls=COMMON_RESPONSE_PARAMS["parallel_tool_calls"],
            tool_choice=COMMON_RESPONSE_PARAMS["tool_choice"],
            messages=[
                {
                    "role": "user",
                    "content": "my content",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "my content 1"},
                        {"type": "text", "text": "my content 2"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": "assistant content",
                },
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "system content"}],
                },
                {
                    "role": "developer",
                    "content": [{"type": "text", "text": "developer content"}],
                },
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "user content"}],
                    # No type
                },
            ],
        )
        actual_chat_completion_create_params = self.converter.responses_to_chat_completion_create_params(
            responses_create_params
        )
        assert expected_chat_completion_create_params.messages == actual_chat_completion_create_params.messages

    @mark.parametrize(
        "_, __, mock_chat_completion, expected_response",
        PARAMETERIZE_DATA,
        ids=[
            "ez_list",
            "ez_str",
            "str_only",
            "input_msg",
            "tc",
            "fc_out",
            "rzning",
            "multi_rzning",
            "output_msg",
        ],
    )
    def test_chat_completion_to_responses_postprocessing(
        self,
        monkeypatch: MonkeyPatch,
        _,
        __,
        mock_chat_completion: NeMoGymChatCompletion,
        expected_response: NeMoGymResponse,
    ):
        """
        Test internal postprocessing logic
        ChatCompletion output -> Response output
        """

        monkeypatch.setattr("nemo_gym.models.chat_completions_converter.uuid4", lambda: FakeUUID())

        monkeypatch.setattr("responses_api_models.vllm_model.app.time", lambda: FIXED_TIME)

        choice = mock_chat_completion.choices[0]

        processed_output = self.converter.postprocess_chat_response(choice)

        assert processed_output == expected_response.output

    def test_extract_reasoning_from_content(self):
        # Single reasoning block
        content_single = "This is some main content.<think>Here is the reasoning.</think>More content."
        reasoning_single, main_content_single = self.converter._extract_reasoning_from_content(content_single)
        assert reasoning_single == ["Here is the reasoning."]
        assert main_content_single == "This is some main content.More content."

        # Multiple reasoning blocks
        content_multiple = "First part.<think>Thought 1.</think>Second part.<think>Thought 2.</think>Final part."
        reasoning_multiple, main_content_multiple = self.converter._extract_reasoning_from_content(content_multiple)
        assert reasoning_multiple == ["Thought 1.", "Thought 2."]
        assert main_content_multiple == "First part.Second part.Final part."

        # No reasoning
        content_none = "Just plain content here."
        reasoning_none, main_content_none = self.converter._extract_reasoning_from_content(content_none)
        assert reasoning_none == []
        assert main_content_none == "Just plain content here."

    def test_postprocess_chat_response_multiple_reasoning_items(self, monkeypatch: MonkeyPatch):
        monkeypatch.setattr("nemo_gym.models.chat_completions_converter.uuid4", lambda: FakeUUID())
        monkeypatch.setattr("responses_api_models.vllm_model.app.time", lambda: FIXED_TIME)

        raw_model_response = (
            "<think>I need to check the user's order ID.</think>"
            "<think>The order ID is 12345.</think>"
            "Your order has been shipped."
        )

        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl-123",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content=raw_model_response,
                    ),
                )
            ],
        )

        expected_output = [
            NeMoGymResponseReasoningItem(
                id=f"rs_{FIXED_UUID}",
                type="reasoning",
                summary=[
                    NeMoGymSummary(text="I need to check the user's order ID.", type="summary_text"),
                    NeMoGymSummary(text="The order ID is 12345.", type="summary_text"),
                ],
                status="completed",
            ),
            NeMoGymResponseOutputMessage(
                id=f"msg_{FIXED_UUID}",
                role="assistant",
                content=[
                    NeMoGymResponseOutputText(
                        type="output_text",
                        text="Your order has been shipped.",
                        annotations=[],
                    )
                ],
                status="completed",
                type="message",
            ),
        ]

        choice = mock_chat_completion.choices[0]
        actual_output = self.converter.postprocess_chat_response(
            choice,
        )

        assert actual_output == expected_output

    @mark.parametrize(
        "single_input, expected_chat_completion_create_params, _, __",
        PARAMETERIZE_DATA,
        ids=[
            "ez_list",
            "ez_str",
            "str_only",
            "input_msg",
            "tc",
            "fc_out",
            "rzning",
            "multi_rzning",
            "output_msg",
        ],
    )
    def test_responses_to_chat_completion_create_params_converter(
        self,
        single_input: Union[str, NeMoGymResponseInput],
        expected_chat_completion_create_params: NeMoGymChatCompletionCreateParamsNonStreaming,
        _,
        __,
    ):
        responses_create_params = NeMoGymResponseCreateParamsNonStreaming(input=single_input)

        actual_chat_completion_create_params = self.converter.responses_to_chat_completion_create_params(
            responses_create_params
        )

        assert actual_chat_completion_create_params.messages == expected_chat_completion_create_params.messages

    def test_round_trip_chat_completions(self) -> None:
        message = NeMoGymChatCompletionMessage(
            content="<think>I'm thinking</think>I'm chatting!",
            role="assistant",
            tool_calls=[
                NeMoGymChatCompletionMessageToolCall(
                    id="tool call 1",
                    function=NeMoGymFunction(name="get_weather", arguments='{"city_name": "new york"}'),
                    type="function",
                ),
                NeMoGymChatCompletionMessageToolCall(
                    id="tool call 2",
                    function=NeMoGymFunction(name="get_weather", arguments='{"city_name": "boston"}'),
                    type="function",
                ),
            ],
        )
        actual_response_output_items = self.converter.postprocess_chat_response(
            choice=NeMoGymChoice(
                finish_reason="tool_calls",
                index=0,
                message=message,
            )
        )
        assert len(actual_response_output_items) == 4

        chat_completion_create_params = self.converter.responses_to_chat_completion_create_params(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                input=[
                    NeMoGymEasyInputMessage(
                        content="system",
                        role="system",
                    ),
                    NeMoGymEasyInputMessage(
                        content="hello!",
                        role="user",
                    ),
                    *actual_response_output_items,
                ],
            )
        )
        actual_messages = chat_completion_create_params.messages

        expected_messages = [
            NeMoGymChatCompletionSystemMessageParam(
                content="system",
                role="system",
            ),
            NeMoGymChatCompletionUserMessageParam(
                content="hello!",
                role="user",
            ),
            NeMoGymChatCompletionAssistantMessageParam(
                role="assistant",
                content="<think>I'm thinking</think>I'm chatting!",
                tool_calls=[
                    NeMoGymChatCompletionMessageToolCallParam(
                        id="tool call 1",
                        function=NeMoGymChatCompletionMessageToolCallFunctionParam(
                            name="get_weather", arguments='{"city_name": "new york"}'
                        ),
                        type="function",
                    ),
                    NeMoGymChatCompletionMessageToolCallParam(
                        id="tool call 2",
                        function=NeMoGymChatCompletionMessageToolCallFunctionParam(
                            name="get_weather", arguments='{"city_name": "boston"}'
                        ),
                        type="function",
                    ),
                ],
            ),
        ]
        assert expected_messages == actual_messages

        test_data_fpath = f"{PARENT_DIR}/responses_api_models/vllm_model/tests/round_trip_test_data.json"
        with open(test_data_fpath) as f:
            test_data = json.load(f)

        chat_completion_create_params = self.converter.responses_to_chat_completion_create_params(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                input=[
                    NeMoGymEasyInputMessage(
                        content="system",
                        role="system",
                    ),
                    NeMoGymEasyInputMessage(
                        content="hello!",
                        role="user",
                    ),
                    *test_data["input"]["output"],
                ],
            )
        )

        expected_output = test_data["expected_output"]
        assert expected_output == chat_completion_create_params.model_dump(exclude=OPENAI_SDK_OPTIONAL_CHAT_FIELDS)

    def test_round_trip_chat_completions_return_token_id_information(self) -> None:
        converter = ChatCompletionsConverter(return_token_id_information=True)

        message = NeMoGymChatCompletionMessageForTraining(
            content="<think>I'm thinking</think>I'm chatting!",
            role="assistant",
            tool_calls=[
                NeMoGymChatCompletionMessageToolCall(
                    id="tool call 1",
                    function=NeMoGymFunction(name="get_weather", arguments='{"city_name": "new york"}'),
                    type="function",
                ),
                NeMoGymChatCompletionMessageToolCall(
                    id="tool call 2",
                    function=NeMoGymFunction(name="get_weather", arguments='{"city_name": "boston"}'),
                    type="function",
                ),
            ],
            prompt_token_ids=[1, 2, 3],
            generation_token_ids=[4, 5, 6],
            generation_log_probs=[7.0, 8.0, 9.0],
        )
        actual_response_output_items = converter.postprocess_chat_response(
            choice=NeMoGymChoice(
                finish_reason="tool_calls",
                index=0,
                message=message,
            )
        )
        assert len(actual_response_output_items) == 4

        chat_completion_create_params = converter.responses_to_chat_completion_create_params(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                input=[
                    NeMoGymEasyInputMessage(
                        content="system",
                        role="system",
                    ),
                    NeMoGymEasyInputMessage(
                        content="hello!",
                        role="user",
                    ),
                    *actual_response_output_items,
                ],
            )
        )
        actual_messages = chat_completion_create_params.messages

        expected_messages = [
            NeMoGymChatCompletionSystemMessageParam(
                content="system",
                role="system",
            ),
            NeMoGymChatCompletionUserMessageParam(
                content="hello!",
                role="user",
            ),
            NeMoGymChatCompletionAssistantMessageForTrainingParam(
                role="assistant",
                content="<think>I'm thinking</think>I'm chatting!",
                tool_calls=[
                    NeMoGymChatCompletionMessageToolCallParam(
                        id="tool call 1",
                        function=NeMoGymChatCompletionMessageToolCallFunctionParam(
                            name="get_weather", arguments='{"city_name": "new york"}'
                        ),
                        type="function",
                    ),
                    NeMoGymChatCompletionMessageToolCallParam(
                        id="tool call 2",
                        function=NeMoGymChatCompletionMessageToolCallFunctionParam(
                            name="get_weather", arguments='{"city_name": "boston"}'
                        ),
                        type="function",
                    ),
                ],
                prompt_token_ids=[1, 2, 3],
                generation_token_ids=[4, 5, 6],
                generation_log_probs=[7.0, 8.0, 9.0],
            ),
        ]
        assert expected_messages == actual_messages

        test_data_fpath = f"{PARENT_DIR}/responses_api_models/vllm_model/tests/round_trip_test_data.json"
        with open(test_data_fpath) as f:
            test_data = json.load(f)

        chat_completion_create_params = converter.responses_to_chat_completion_create_params(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                input=[
                    NeMoGymEasyInputMessage(
                        content="system",
                        role="system",
                    ),
                    NeMoGymEasyInputMessage(
                        content="hello!",
                        role="user",
                    ),
                    *test_data["input"]["output"],
                ],
            )
        )

        expected_output = test_data["expected_output_return_token_id_information"]
        assert expected_output == chat_completion_create_params.model_dump(exclude=OPENAI_SDK_OPTIONAL_CHAT_FIELDS)

    def test_whitespace_round_trip_chat_completions(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr("nemo_gym.models.chat_completions_converter.uuid4", lambda: FakeUUID())

        message = NeMoGymChatCompletionMessage(
            content="<think> \n \n I'm thinking \n \n </think> \n \n I'm chatting! \n \n ",
            role="assistant",
            tool_calls=[
                NeMoGymChatCompletionMessageToolCall(
                    id="tool call 1",
                    function=NeMoGymFunction(name="get_weather", arguments='{"city_name": "new york"}'),
                    type="function",
                ),
                NeMoGymChatCompletionMessageToolCall(
                    id="tool call 2",
                    function=NeMoGymFunction(name="get_weather", arguments='{"city_name": "boston"}'),
                    type="function",
                ),
            ],
        )
        actual_response_output_items = self.converter.postprocess_chat_response(
            choice=NeMoGymChoice(
                finish_reason="tool_calls",
                index=0,
                message=message,
            )
        )
        expected_response_output_items = [
            NeMoGymResponseReasoningItem(
                id="rs_123",
                summary=[NeMoGymSummary(text=" \n \n I'm thinking \n \n ", type="summary_text")],
                type="reasoning",
                encrypted_content=None,
            ),
            NeMoGymResponseOutputMessage(
                id="msg_123",
                content=[
                    NeMoGymResponseOutputText(
                        annotations=[], text=" \n \n I'm chatting! \n \n ", type="output_text", logprobs=None
                    )
                ],
                role="assistant",
                status="completed",
                type="message",
            ),
            NeMoGymResponseFunctionToolCall(
                arguments='{"city_name": "new york"}',
                call_id="tool call 1",
                name="get_weather",
                type="function_call",
                id="tool call 1",
                status="completed",
            ),
            NeMoGymResponseFunctionToolCall(
                arguments='{"city_name": "boston"}',
                call_id="tool call 2",
                name="get_weather",
                type="function_call",
                id="tool call 2",
                status="completed",
            ),
        ]
        assert expected_response_output_items == actual_response_output_items

        chat_completion_create_params = self.converter.responses_to_chat_completion_create_params(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
                input=[
                    NeMoGymEasyInputMessage(
                        content=" \n \n system \n \n ",
                        role="system",
                    ),
                    NeMoGymEasyInputMessage(
                        content=" \n \n hello! \n \n ",
                        role="user",
                    ),
                    *actual_response_output_items,
                ],
            )
        )
        actual_messages = chat_completion_create_params.messages

        expected_messages = [
            NeMoGymChatCompletionSystemMessageParam(
                content=" \n \n system \n \n ",
                role="system",
            ),
            NeMoGymChatCompletionUserMessageParam(
                content=" \n \n hello! \n \n ",
                role="user",
            ),
            NeMoGymChatCompletionAssistantMessageParam(
                role="assistant",
                content="<think> \n \n I'm thinking \n \n </think> \n \n I'm chatting! \n \n ",
                tool_calls=[
                    NeMoGymChatCompletionMessageToolCallParam(
                        id="tool call 1",
                        function=NeMoGymChatCompletionMessageToolCallFunctionParam(
                            name="get_weather", arguments='{"city_name": "new york"}'
                        ),
                        type="function",
                    ),
                    NeMoGymChatCompletionMessageToolCallParam(
                        id="tool call 2",
                        function=NeMoGymChatCompletionMessageToolCallFunctionParam(
                            name="get_weather", arguments='{"city_name": "boston"}'
                        ),
                        type="function",
                    ),
                ],
            ),
        ]
        assert expected_messages == actual_messages

    @staticmethod
    def _chat_client_capturing_upstream(
        *, response_payload: dict[str, Any] | None = None, **config_overrides: Any
    ) -> tuple[TestClient, dict[str, Any]]:
        """Chat-path vllm_model behind a TestClient; returns the kwargs sent upstream."""
        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8081,
            base_url="http://api.openai.com/v1",
            api_key="dummy_key",  # pragma: allowlist secret
            model="dummy_model",
            entrypoint="",
            name="",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            **config_overrides,
        )
        server = VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))
        app = server.setup_webserver()
        captured_kwargs: dict[str, Any] = {}

        async def mock_create_chat_completion(**kwargs):
            captured_kwargs.clear()
            captured_kwargs.update(kwargs)
            if response_payload is not None:
                return deepcopy(response_payload)
            return NeMoGymChatCompletion(
                id="chtcmpl",
                object="chat.completion",
                created=FIXED_TIME,
                model="dummy_model",
                choices=[
                    NeMoGymChoice(
                        index=0,
                        finish_reason="stop",
                        message=NeMoGymChatCompletionMessage(role="assistant", content="response", tool_calls=[]),
                    )
                ],
            ).model_dump()

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        server._clients = [mock_client]
        return TestClient(app), captured_kwargs

    @mark.parametrize("responses_api", [False, True], ids=["chat", "responses"])
    @mark.parametrize("stop_reason", [None, "repetition_detected"], ids=["native-finish-only", "stock-stop"])
    def test_default_chat_path_preserves_repetition_termination(
        self, responses_api: bool, stop_reason: str | None
    ) -> None:
        choice = {
            "index": 0,
            "finish_reason": "repetition",
            "message": {"role": "assistant", "content": "Retained answer."},
        }
        if stop_reason is not None:
            choice["stop_reason"] = stop_reason
        payload = {
            "id": "chatcmpl-repetition",
            "object": "chat.completion",
            "created": FIXED_TIME,
            "model": "dummy_model",
            "choices": [choice],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
        client, upstream = self._chat_client_capturing_upstream(response_payload=payload)
        body = {"input": "Question"} if responses_api else {"messages": [{"role": "user", "content": "Question"}]}

        response = client.post("/v1/responses" if responses_api else "/v1/chat/completions", json=body)

        assert response.status_code == 200, response.text
        assert "messages" in upstream
        assert "prompt" not in upstream
        if responses_api:
            saved = NeMoGymResponse.model_validate_json(response.content)
            assert saved.status == "completed"
            assert saved.incomplete_details is None
            assert saved.output_text == "Retained answer."
            assert saved.native_finish_reason == "repetition"
            assert getattr(saved, "native_stop_reason", None) == stop_reason
            assert (saved.usage.input_tokens, saved.usage.output_tokens, saved.usage.total_tokens) == (3, 2, 5)
        else:
            saved = NeMoGymChatCompletion.model_validate_json(response.content)
            assert saved.choices[0].finish_reason == "stop"
            assert saved.choices[0].native_finish_reason == "repetition"
            assert getattr(saved.choices[0], "stop_reason", None) == stop_reason
            assert saved.choices[0].message.content == "Retained answer."
            assert (saved.usage.prompt_tokens, saved.usage.completion_tokens, saved.usage.total_tokens) == (3, 2, 5)

    @mark.parametrize("stream", [False, True])
    @mark.parametrize("aws_region_name", [None, "us-east-1", 123, {"ignored": ["value"]}])
    def test_openhands_request_fields_are_accepted_and_not_forwarded(
        self, stream: bool, aws_region_name: object
    ) -> None:
        """Exercise ingress and forwarding with OpenHands fields and #4483 replay metadata."""
        client, captured_kwargs = self._chat_client_capturing_upstream()
        tool_call = {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}
        body = {
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [tool_call],
                    "provider_specific_fields": {"refusal": None},
                },
                {"role": "tool", "tool_call_id": "c1", "name": "ls", "content": "ok"},
            ],
            "aws_region_name": aws_region_name,
            "stream": stream,
        }

        response = client.post("/v1/chat/completions", json=body)

        assert response.status_code == 200, response.text
        assert "aws_region_name" not in captured_kwargs
        assert captured_kwargs["messages"] == [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "c1", "name": "ls", "content": "ok"},
        ]
        if stream:
            assert response.headers["content-type"].startswith("text/event-stream")
            frames = [line.removeprefix("data: ") for line in response.text.splitlines() if line.startswith("data: ")]
            assert frames[-1] == "[DONE]"
            chunks = [json.loads(frame) for frame in frames[:-1]]
            assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
            assert "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks) == "response"
        else:
            assert response.json()["choices"][0]["message"]["content"] == "response"

    @mark.parametrize("stream", [False, True])
    def test_tool_message_image_reaches_the_backend(self, stream: bool) -> None:
        client, captured_kwargs = self._chat_client_capturing_upstream()
        tool_call = {"id": "c1", "type": "function", "function": {"name": "load_image", "arguments": "{}"}}
        messages = [
            {"role": "user", "content": "What color is the image?"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": [
                    {"type": "text", "text": "Image loaded."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj"}},
                ],
            },
        ]

        response = client.post("/v1/chat/completions", json={"messages": messages, "stream": stream})

        assert response.status_code == 200, response.text
        assert captured_kwargs["messages"] == messages

    def test_request_chat_template_kwargs_precedence(self, caplog):
        """Config baseline -> direct request field -> metadata override.

        Stirrup sends ``chat_template_kwargs`` as a body field; the strict
        schema must accept it, and when forwarding is opted in the proxy merges
        it above the configured baseline and below per-request metadata.
        """
        client, captured_kwargs = self._chat_client_capturing_upstream(
            chat_template_kwargs={"enable_thinking": False, "baseline_only": 1},
            forward_request_chat_template_kwargs=True,
        )

        with caplog.at_level(logging.WARNING, logger="nemo_gym.vllm_model"):
            response = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "chat_template_kwargs": {"enable_thinking": True, "request_only": 2},
                },
            )
        assert response.status_code == 200
        assert captured_kwargs["chat_template_kwargs"] == {
            "enable_thinking": True,
            "baseline_only": 1,
            "request_only": 2,
        }
        assert "chat_template_kwargs" not in caplog.text

        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": True},
                "metadata": {"chat_template_kwargs": json.dumps({"enable_thinking": False})},
            },
        )
        assert response.status_code == 200
        assert captured_kwargs["chat_template_kwargs"]["enable_thinking"] is False

        rejected = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": "not-a-mapping"},
        )
        assert rejected.status_code == 422

    def test_request_chat_template_kwargs_dropped_by_default(self, caplog):
        """By default the field is accepted at ingress but not forwarded.

        Agents attach ``enable_thinking`` on every call; honoring it would
        change the policy's generation regime relative to runs collected
        without it, so the default drops it and warns once per server.
        """
        client, captured_kwargs = self._chat_client_capturing_upstream(chat_template_kwargs={"enable_thinking": True})
        request = {
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": False, "request_only": 2},
        }

        with caplog.at_level(logging.WARNING, logger="nemo_gym.vllm_model"):
            for _ in range(2):
                response = client.post("/v1/chat/completions", json=request)
                assert response.status_code == 200
                assert captured_kwargs["chat_template_kwargs"] == {"enable_thinking": True}

        warnings = [record for record in caplog.records if "chat_template_kwargs" in record.getMessage()]
        assert len(warnings) == 1
        assert warnings[0].levelno == logging.WARNING
        assert "forward_request_chat_template_kwargs is false" in warnings[0].getMessage()

    def test_empty_request_chat_template_kwargs_does_not_warn(self, caplog):
        client, captured_kwargs = self._chat_client_capturing_upstream()

        with caplog.at_level(logging.WARNING, logger="nemo_gym.vllm_model"):
            response = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {}},
            )
        assert response.status_code == 200
        assert "chat_template_kwargs" not in captured_kwargs
        assert "chat_template_kwargs" not in caplog.text

    @mark.parametrize(
        "enabled,request_fields,expected_effort,expected_thinking",
        [
            (True, {"reasoning_effort": "none"}, None, False),
            (True, {"chat_template_kwargs": {"reasoning_effort": "none"}}, None, False),
            (
                True,
                {
                    "reasoning_effort": "none",
                    "metadata": {
                        "chat_template_kwargs": json.dumps({"reasoning_effort": "high", "enable_thinking": True})
                    },
                },
                None,
                False,
            ),
            (True, {"reasoning_effort": "medium"}, "medium", True),
            (True, {}, None, True),
            (False, {"reasoning_effort": "none"}, "none", True),
        ],
    )
    def test_translate_explicit_none_reasoning_effort(
        self, enabled: bool, request_fields: dict, expected_effort: str | None, expected_thinking: bool
    ) -> None:
        config = {"translate_none_reasoning_effort": True} if enabled else {}
        client, captured_kwargs = self._chat_client_capturing_upstream(
            chat_template_kwargs={"enable_thinking": True, "baseline_only": 1},
            forward_request_chat_template_kwargs=True,
            **config,
        )

        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], **request_fields},
        )

        assert response.status_code == 200, response.text
        if expected_effort is None:
            assert "reasoning_effort" not in captured_kwargs
        else:
            assert captured_kwargs["reasoning_effort"] == expected_effort
        assert captured_kwargs["chat_template_kwargs"] == {
            "enable_thinking": expected_thinking,
            "baseline_only": 1,
        }

    @mark.parametrize("stream", [False, True])
    def test_translate_none_reasoning_effort_preserves_sampling_defaults(self, stream):
        client, captured_kwargs = self._chat_client_capturing_upstream(
            translate_none_reasoning_effort=True,
            sampling_overrides={"chat_template_kwargs": {"reasoning_effort": "none", "enable_thinking": True}},
        )
        request = {"messages": [{"role": "user", "content": "hi"}], "stream": stream}

        response = client.post("/v1/chat/completions", json=request)
        assert response.status_code == 200, response.text
        assert captured_kwargs["chat_template_kwargs"] == {"enable_thinking": False}

        response = client.post("/v1/chat/completions", json={**request, "reasoning_effort": "medium"})
        assert response.status_code == 200, response.text
        assert captured_kwargs["reasoning_effort"] == "medium"
        assert captured_kwargs["chat_template_kwargs"] == {"reasoning_effort": "none", "enable_thinking": True}

    @mark.parametrize(
        ("enabled", "request_fields", "expected_kwargs"),
        [
            # The request's effort joins the configured template arguments, over a configured effort.
            (True, {"reasoning_effort": "max"}, {"enable_thinking": True, "reasoning_effort": "max"}),
            # A row's metadata.chat_template_kwargs still wins over the request's effort.
            (
                True,
                {
                    "reasoning_effort": "max",
                    "metadata": {"chat_template_kwargs": json.dumps({"reasoning_effort": "medium"})},
                },
                {"enable_thinking": True, "reasoning_effort": "medium"},
            ),
            (True, {}, {"enable_thinking": True, "reasoning_effort": "high"}),
            (False, {"reasoning_effort": "max"}, {"enable_thinking": True, "reasoning_effort": "high"}),
        ],
    )
    def test_reasoning_effort_to_chat_template_kwargs(
        self, enabled: bool, request_fields: dict, expected_kwargs: dict
    ) -> None:
        client, captured_kwargs = self._chat_client_capturing_upstream(
            chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "high"},
            reasoning_effort_to_chat_template_kwargs=enabled,
        )

        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], **request_fields},
        )

        assert response.status_code == 200, response.text
        assert captured_kwargs["chat_template_kwargs"] == expected_kwargs
        # The top-level field is kept for engines that read it.
        assert captured_kwargs.get("reasoning_effort") == request_fields.get("reasoning_effort")

    @mark.parametrize(
        ("fields", "message"),
        [
            ({"is_responses_native": True}, "requires is_responses_native=false"),
            ({"use_completions_api": True}, "requires use_completions_api=false"),
        ],
    )
    def test_reasoning_effort_to_chat_template_kwargs_needs_the_chat_conversion(self, fields, message) -> None:
        with raises(ValueError, match=message):
            VLLMModelConfig(
                host="0.0.0.0",
                port=8081,
                base_url="http://localhost:8000/v1",
                api_key="dummy_key",  # pragma: allowlist secret
                model="dummy_model",
                entrypoint="",
                name="",
                return_token_id_information=False,
                uses_reasoning_parser=False,
                reasoning_effort_to_chat_template_kwargs=True,
                **fields,
            )

    def test_provider_reasoning_extensions_forwarded_unchanged(self):
        """``thinking`` / ``output_config`` pass ingress and reach vLLM as sent on the chat path."""
        client, captured_kwargs = self._chat_client_capturing_upstream()
        extensions = {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}

        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], **extensions},
        )
        assert response.status_code == 200
        assert {field: captured_kwargs[field] for field in extensions} == extensions

    def test_metadata_chat_template_kwargs_override(self, monkeypatch: MonkeyPatch):
        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8081,
            base_url="http://api.openai.com/v1",
            api_key="dummy_key",  # pragma: allowlist secret
            model="dummy_model",
            entrypoint="",
            name="",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            chat_template_kwargs={"enable_thinking": True, "some_other_param": "value1"},
        )
        server = VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))
        app = server.setup_webserver()

        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content="response",
                        tool_calls=[],
                    ),
                )
            ],
        )

        captured_kwargs = {}

        async def mock_create_chat_completion(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_chat_completion.model_dump()

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        server._clients = [mock_client]

        request_body_with_override = NeMoGymResponseCreateParamsNonStreaming(
            input=[
                NeMoGymEasyInputMessage(
                    type="message",
                    role="user",
                    content="hello",
                )
            ],
            metadata={"chat_template_kwargs": json.dumps({"enable_thinking": False})},
        )

        client = TestClient(app)
        response = client.post(
            "/v1/responses",
            json=request_body_with_override.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        assert "chat_template_kwargs" in captured_kwargs
        assert captured_kwargs["chat_template_kwargs"]["enable_thinking"] is False
        assert captured_kwargs["chat_template_kwargs"]["some_other_param"] == "value1"

        captured_kwargs.clear()
        request_body_no_override = NeMoGymResponseCreateParamsNonStreaming(
            input=[
                NeMoGymEasyInputMessage(
                    type="message",
                    role="user",
                    content="hello",
                )
            ],
        )

        response = client.post(
            "/v1/responses",
            json=request_body_no_override.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        assert "chat_template_kwargs" in captured_kwargs
        assert captured_kwargs["chat_template_kwargs"]["enable_thinking"] is True
        assert captured_kwargs["chat_template_kwargs"]["some_other_param"] == "value1"

        captured_kwargs.clear()
        request_body_null_metadata = NeMoGymResponseCreateParamsNonStreaming(
            input=[
                NeMoGymEasyInputMessage(
                    type="message",
                    role="user",
                    content="hello",
                )
            ],
            metadata=None,
        )

        response = client.post(
            "/v1/responses",
            json=request_body_null_metadata.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        assert "chat_template_kwargs" in captured_kwargs
        assert captured_kwargs["chat_template_kwargs"]["enable_thinking"] is True
        assert captured_kwargs["chat_template_kwargs"]["some_other_param"] == "value1"

        captured_kwargs.clear()
        request_body_multi_override = NeMoGymResponseCreateParamsNonStreaming(
            input=[
                NeMoGymEasyInputMessage(
                    type="message",
                    role="user",
                    content="hello",
                )
            ],
            metadata={
                "chat_template_kwargs": json.dumps(
                    {"enable_thinking": False, "some_other_param": "value2", "new_param": "new"}
                )
            },
        )

        response = client.post(
            "/v1/responses",
            json=request_body_multi_override.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        assert captured_kwargs["chat_template_kwargs"]["enable_thinking"] is False
        assert captured_kwargs["chat_template_kwargs"]["some_other_param"] == "value2"
        assert captured_kwargs["chat_template_kwargs"]["new_param"] == "new"

    def test_metadata_extra_body_override(self, monkeypatch: MonkeyPatch):
        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8081,
            base_url="http://api.openai.com/v1",
            api_key="dummy_key",  # pragma: allowlist secret
            model="dummy_model",
            entrypoint="",
            name="",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            extra_body={"guided_json": '{"type": "object"}', "min_tokens": 10},
        )
        server = VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))
        app = server.setup_webserver()

        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content="response",
                        tool_calls=[],
                    ),
                )
            ],
        )

        captured_kwargs = {}

        async def mock_create_chat_completion(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_chat_completion.model_dump()

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        server._clients = [mock_client]

        request_body_with_override = NeMoGymResponseCreateParamsNonStreaming(
            input=[
                NeMoGymEasyInputMessage(
                    type="message",
                    role="user",
                    content="hello",
                )
            ],
            metadata={"extra_body": json.dumps({"min_tokens": 20, "new_param": "value"})},
        )

        client = TestClient(app)
        response = client.post(
            "/v1/responses",
            json=request_body_with_override.model_dump(exclude_unset=True, mode="json"),
        )
        assert response.status_code == 200

        assert captured_kwargs["guided_json"] == '{"type": "object"}'
        assert captured_kwargs["min_tokens"] == 20
        assert captured_kwargs["new_param"] == "value"

    def test_benchmark_extra_body_survives_model_type_config_and_reaches_vllm(self, tmp_path) -> None:
        # `gym eval run --benchmark <b> --model-type vllm_model` merges the vllm_model config after the benchmark
        # config; the per-request budget and template kwargs a benchmark sets must still reach the engine.
        benchmark_settings = {
            "extra_body": {"thinking_token_budget": 17408},
            "chat_template_kwargs": {"enable_thinking": True},
        }
        benchmark_config = tmp_path / "config.yaml"
        benchmark_config.write_text(
            json.dumps({"policy_model": {"responses_api_models": {"vllm_model": benchmark_settings}}})
        )
        model_type_config = PARENT_DIR / "responses_api_models/vllm_model/configs/vllm_model.yaml"
        resolved = GlobalConfigDictParser().parse(
            GlobalConfigDictParserConfig(
                initial_global_config_dict=DictConfig(
                    {
                        "config_paths": [str(benchmark_config), str(model_type_config)],
                        "policy_base_url": "http://api.openai.com/v1",
                        "policy_api_key": "dummy_key",  # pragma: allowlist secret
                        "policy_model_name": "dummy_model",
                    }
                ),
                skip_load_from_cli=True,
                skip_load_from_dotenv=True,
                offline=True,
            )
        )
        block = OmegaConf.to_container(resolved["policy_model"]["responses_api_models"]["vllm_model"], resolve=True)
        config = VLLMModelConfig.model_validate({"name": "policy_model", **block})  # the parser assigns host/port
        server = VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))
        app = server.setup_webserver()

        mock_chat_completion = NeMoGymChatCompletion(
            id="chtcmpl",
            object="chat.completion",
            created=FIXED_TIME,
            model="dummy_model",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(role="assistant", content="response", tool_calls=[]),
                )
            ],
        )
        captured_kwargs = {}

        async def mock_create_chat_completion(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_chat_completion.model_dump()

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        server._clients = [mock_client]

        request = NeMoGymResponseCreateParamsNonStreaming(
            input=[NeMoGymEasyInputMessage(type="message", role="user", content="hello")]
        )
        response = TestClient(app).post("/v1/responses", json=request.model_dump(exclude_unset=True, mode="json"))

        assert response.status_code == 200
        assert captured_kwargs["thinking_token_budget"] == 17408
        assert captured_kwargs["chat_template_kwargs"] == {"enable_thinking": True}


# ──────────────────────────────────────────────────────────────────────────────
# Assistant reasoning history preprocessing
# ──────────────────────────────────────────────────────────────────────────────


def _make_reasoning_history_config(**overrides: Any) -> VLLMModelConfig:
    return VLLMModelConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="vllm_model",
        base_url="http://localhost:9999/v1",
        api_key="dummy_key",  # pragma: allowlist secret
        model="dummy-model",
        return_token_id_information=False,
        uses_reasoning_parser=True,
        uses_interleaved_reasoning=True,
        **overrides,
    )


def _make_reasoning_history_model(*, preserve_content: bool, **overrides: Any) -> VLLMModel:
    config = _make_reasoning_history_config(preserve_reasoning_in_assistant_content=preserve_content, **overrides)
    return VLLMModel(config=config, server_client=MagicMock(spec=ServerClient))


class TestAssistantReasoningHistoryPreprocess:
    @staticmethod
    def _body(content: Any) -> dict[str, Any]:
        return {
            "model": "caller-model",
            "messages": [
                {"role": "system", "content": "system"},
                {"role": "assistant", "content": content},
                {"role": "user", "content": "next"},
            ],
        }

    def test_default_still_splits_think_history(self) -> None:
        model = _make_reasoning_history_model(preserve_content=False)
        result = model._preprocess_chat_completion_create_params(
            MagicMock(), self._body("<think>reason</think>\n## Action:\nact")
        )

        assistant = result["messages"][1]
        assert assistant["content"] == "\n## Action:\nact"
        assert assistant["reasoning_content"] == "reason"
        assert assistant["reasoning"] == "reason"

    def test_preserve_mode_keeps_string_history_byte_for_byte(self) -> None:
        model = _make_reasoning_history_model(preserve_content=True)
        original = "<think>reason</think>\n## Action:\nact"
        result = model._preprocess_chat_completion_create_params(MagicMock(), self._body(original))

        assistant = result["messages"][1]
        assert assistant == {"role": "assistant", "content": original}

    def test_preserve_mode_keeps_list_history_byte_for_byte(self) -> None:
        model = _make_reasoning_history_model(preserve_content=True)
        original = [{"type": "text", "text": "<think>reason</think>\n## Action:\nact"}]
        result = model._preprocess_chat_completion_create_params(MagicMock(), self._body(original))

        assistant = result["messages"][1]
        assert assistant == {"role": "assistant", "content": original}


class TestReasoningFieldConfig:
    @staticmethod
    def _body(content: Any) -> dict[str, Any]:
        # Preprocessing strips reasoning in place; copy so parametrized cases stay independent.
        return {"model": "caller-model", "messages": [{"role": "assistant", "content": deepcopy(content)}]}

    @mark.parametrize(
        "reasoning_field,expected_keys",
        [
            ("both", {"reasoning", "reasoning_content"}),
            ("reasoning", {"reasoning"}),
            ("reasoning_content", {"reasoning_content"}),
        ],
    )
    @mark.parametrize("content", [None, "visible answer", [{"type": "text", "text": "visible answer"}]])
    @mark.parametrize("input_field", ["reasoning_content", "reasoning"])
    def test_explicit_harness_reasoning_reaches_selected_backend_fields(
        self, reasoning_field: str, expected_keys: set[str], content: Any, input_field: str
    ) -> None:
        model = _make_reasoning_history_model(preserve_content=False, reasoning_field=reasoning_field)
        body = NeMoGymChatCompletionCreateParamsNonStreaming.model_validate(
            {
                "model": "caller-model",
                "messages": [{"role": "assistant", "content": content, input_field: "prior reasoning"}],
            }
        )
        assistant = model._preprocess_chat_completion_create_params(MagicMock(), body.model_dump(exclude_unset=True))[
            "messages"
        ][0]

        assert assistant["content"] == content
        assert {key for key in ("reasoning", "reasoning_content") if key in assistant} == expected_keys
        assert all(assistant[key] == "prior reasoning" for key in expected_keys)

    @mark.parametrize(
        "reasoning_field,expected_keys",
        [
            ("both", {"reasoning", "reasoning_content"}),
            ("reasoning", {"reasoning"}),
            ("reasoning_content", {"reasoning_content"}),
        ],
    )
    @mark.parametrize(
        "content",
        ["<think>reason</think>act", [{"type": "text", "text": "<think>reason</think>act"}]],
        ids=["string", "list"],
    )
    def test_reasoning_field_selects_outgoing_keys(
        self, monkeypatch: MonkeyPatch, reasoning_field: str, expected_keys: set[str], content: Any
    ) -> None:
        monkeypatch.delenv("NEMO_GYM_REASONING_FIELD", raising=False)
        model = _make_reasoning_history_model(preserve_content=False, reasoning_field=reasoning_field)
        assistant = model._preprocess_chat_completion_create_params(MagicMock(), self._body(content))["messages"][0]

        assert {key for key in ("reasoning", "reasoning_content") if key in assistant} == expected_keys
        assert all(assistant[key] == "reason" for key in expected_keys)

    @mark.parametrize("env_value,expected", [(None, "both"), ("", "both"), ("  reasoning ", "reasoning")])
    def test_default_falls_back_to_env_var(self, monkeypatch: MonkeyPatch, env_value: Any, expected: str) -> None:
        if env_value is None:
            monkeypatch.delenv("NEMO_GYM_REASONING_FIELD", raising=False)
        else:
            monkeypatch.setenv("NEMO_GYM_REASONING_FIELD", env_value)
        assert _make_reasoning_history_config().reasoning_field == expected

    def test_config_overrides_env_var(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("NEMO_GYM_REASONING_FIELD", "reasoning")
        assert (
            _make_reasoning_history_config(reasoning_field="reasoning_content").reasoning_field == "reasoning_content"
        )

    def test_invalid_config_value_is_rejected(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.delenv("NEMO_GYM_REASONING_FIELD", raising=False)
        with raises(ValueError, match="reasoning_field"):
            _make_reasoning_history_config(reasoning_field="reasoning_text")

    def test_invalid_env_var_is_rejected_at_config_time(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setenv("NEMO_GYM_REASONING_FIELD", "reasoning_text")
        with raises(ValueError, match="NEMO_GYM_REASONING_FIELD"):
            _make_reasoning_history_config()


# ──────────────────────────────────────────────────────────────────────────────
# Audio sidechannel splice (metadata.audio_data → user-message content block)
#
# Lets audio benchmarks like librispeech_pc carry audio data-URIs through the
# Responses API even though `ResponseInputContentParam` has no audio variant.
# These tests exercise `_preprocess_chat_completion_create_params` directly
# with synthetic body_dicts so they don't need a running vLLM endpoint.
# Note that the spliced *content block* is still typed ``audio_url`` because
# that's vLLM's wire format — only the *metadata key* on the JSONL row is
# named ``audio_data``.
# ──────────────────────────────────────────────────────────────────────────────


_AUDIO_DATA = "data:audio/wav;base64,QUFB"  # placeholder bytes


def _make_minimal_audio_model() -> VLLMModel:
    """A VLLMModel instance with the minimum config needed to hit the splice path."""
    config = VLLMModelConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="vllm_model",
        base_url="http://localhost:9999/v1",
        api_key="dummy_key",  # pragma: allowlist secret
        model="dummy-model",
        return_token_id_information=False,
        uses_reasoning_parser=False,
        uses_interleaved_reasoning=False,
    )
    return VLLMModel(config=config, server_client=MagicMock(spec=ServerClient))


def _translate_responses_request(model: VLLMModel, request: NeMoGymResponseCreateParamsNonStreaming) -> dict:
    chat = model._converter.responses_to_chat_completion_create_params(request)
    return model._preprocess_chat_completion_create_params(MagicMock(), chat.model_dump(exclude_unset=True))


def test_responses_metadata_sampling_reaches_vllm() -> None:
    model = _make_minimal_audio_model()
    request = NeMoGymResponseCreateParamsNonStreaming(
        input="Solve the problem.",
        temperature=1.0,
        top_p=0.95,
        max_output_tokens=120000,
        metadata={
            "chat_template_kwargs": json.dumps({"enable_thinking": True}),
            "extra_body": json.dumps({"top_k": 64, "seed": 3}),
        },
    )

    outbound = _translate_responses_request(model, request)

    assert (outbound["temperature"], outbound["top_p"], outbound["max_tokens"]) == (1.0, 0.95, 120000)
    assert outbound["top_k"] == 64
    assert outbound["seed"] == 3
    assert outbound["chat_template_kwargs"] == {"enable_thinking": True}


def test_indic_ifeval_prepared_sampling_reaches_vllm() -> None:
    from benchmarks.indic.ifeval.prepare import build_rows

    row = build_rows(
        [
            {
                "key": 1,
                "prompt": "नमस्ते लिखिए।",
                "instruction_id_list": ["keywords:existence"],
                "kwargs": [{"keywords": ["नमस्ते"]}],
                "tags": ["correct"],
            }
        ],
        language="hi",
    )[0]
    request = NeMoGymResponseCreateParamsNonStreaming.model_validate(row["responses_create_params"])
    outbound = _translate_responses_request(_make_minimal_audio_model(), request)
    assert (outbound["temperature"], outbound["max_tokens"]) == (0.0, 1280)
    assert outbound["messages"] == [{"role": "user", "content": "नमस्ते लिखिए।"}]
    assert "top_k" not in outbound
    assert "chat_template_kwargs" not in outbound


class TestAudioDataSplice:
    def test_no_metadata_passthrough(self) -> None:
        """No audio_data in metadata → user message content stays a plain string."""
        model = _make_minimal_audio_model()
        body = {
            "model": "dummy-model",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello"},
            ],
        }
        result = model._preprocess_chat_completion_create_params(MagicMock(), body)
        assert result["messages"][1]["content"] == "hello"

    def test_splice_into_string_user_content(self) -> None:
        model = _make_minimal_audio_model()
        body = {
            "model": "dummy-model",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Transcribe please."},
            ],
            "metadata": {"audio_data": _AUDIO_DATA},
        }
        result = model._preprocess_chat_completion_create_params(MagicMock(), body)

        # metadata cleared because the only key was consumed
        assert "metadata" not in result

        user_content = result["messages"][1]["content"]
        assert isinstance(user_content, list)
        # Audio block must come BEFORE the text part (some audio models care).
        assert user_content[0] == {"type": "audio_url", "audio_url": {"url": _AUDIO_DATA}}
        assert user_content[1] == {"type": "text", "text": "Transcribe please."}

    def test_splice_into_list_user_content(self) -> None:
        model = _make_minimal_audio_model()
        body = {
            "model": "dummy-model",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Transcribe please."}],
                }
            ],
            "metadata": {"audio_data": _AUDIO_DATA, "other": "keep"},
        }
        result = model._preprocess_chat_completion_create_params(MagicMock(), body)

        # audio_data stripped, but the "other" key is preserved
        assert result["metadata"] == {"other": "keep"}
        assert result["messages"][0]["content"][0]["type"] == "audio_url"
        assert result["messages"][0]["content"][1]["type"] == "text"

    def test_splice_targets_most_recent_user(self) -> None:
        """Multi-turn: audio attaches to the LATEST user message."""
        model = _make_minimal_audio_model()
        body = {
            "model": "dummy-model",
            "messages": [
                {"role": "user", "content": "first turn"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "second turn"},
            ],
            "metadata": {"audio_data": _AUDIO_DATA},
        }
        result = model._preprocess_chat_completion_create_params(MagicMock(), body)

        assert result["messages"][0]["content"] == "first turn"
        assert isinstance(result["messages"][2]["content"], list)
        assert result["messages"][2]["content"][0]["type"] == "audio_url"

    def test_no_user_message_creates_one(self) -> None:
        model = _make_minimal_audio_model()
        body = {
            "model": "dummy-model",
            "messages": [{"role": "system", "content": "sys"}],
            "metadata": {"audio_data": _AUDIO_DATA},
        }
        result = model._preprocess_chat_completion_create_params(MagicMock(), body)

        assert len(result["messages"]) == 2
        assert result["messages"][1]["role"] == "user"
        assert result["messages"][1]["content"][0]["type"] == "audio_url"

    def test_empty_audio_data_is_noop(self) -> None:
        """Falsy audio_data string skips the splice (and leaves metadata untouched)."""
        model = _make_minimal_audio_model()
        body = {
            "model": "dummy-model",
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"audio_data": ""},
        }
        result = model._preprocess_chat_completion_create_params(MagicMock(), body)
        assert result["messages"][0]["content"] == "hi"


# ──────────────────────────────────────────────────────────────────────────────
# Audio sidechannel: file-path mode (metadata.audio_path)
#
# Path-mode is the size-friendly alternative to the data-URI form: the JSONL
# only carries a path, and the URL is materialized at request time per
# ``audio_path_mode``. Tests below exercise the splice with a real on-disk
# WAV-shaped file so the data-URI branch has bytes to encode.
# ──────────────────────────────────────────────────────────────────────────────

import base64 as _b64  # noqa: E402  (kept local to the audio_path tests)

import nemo_gym.client.http_client
import nemo_gym.client.server_client


_AUDIO_BYTES = b"RIFF" + b"\x00" * 8 + b"WAVEfmt "  # not a valid WAV — splice doesn't decode


def _make_audio_path_model(audio_root: str | None = None) -> VLLMModel:
    """Like _make_minimal_audio_model but lets tests pin audio_root."""
    config = VLLMModelConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="vllm_model",
        base_url="http://localhost:9999/v1",
        api_key="dummy_key",  # pragma: allowlist secret
        model="dummy-model",
        return_token_id_information=False,
        uses_reasoning_parser=False,
        uses_interleaved_reasoning=False,
        audio_root=audio_root,
    )
    return VLLMModel(config=config, server_client=MagicMock(spec=ServerClient))


class TestAudioPathSplice:
    def test_responses_audio_path_encodes_to_data_uri(self, tmp_path) -> None:
        wav = tmp_path / "clip.wav"
        wav.write_bytes(_AUDIO_BYTES)

        model = _make_audio_path_model()
        request = NeMoGymResponseCreateParamsNonStreaming(
            input="Transcribe.",
            metadata={"audio_path": str(wav)},
        )
        result = _translate_responses_request(model, request)

        # audio_path consumed; metadata empty → dropped.
        assert "metadata" not in result

        audio_block = result["messages"][0]["content"][0]
        assert audio_block["type"] == "audio_url"
        url = audio_block["audio_url"]["url"]
        prefix = "data:audio/wav;base64,"
        assert url.startswith(prefix)
        assert _b64.b64decode(url[len(prefix) :]) == _AUDIO_BYTES

    def test_relative_path_resolves_against_audio_root(self, tmp_path) -> None:
        (tmp_path / "sub").mkdir()
        wav = tmp_path / "sub" / "clip.flac"
        wav.write_bytes(_AUDIO_BYTES)

        model = _make_audio_path_model(audio_root=str(tmp_path))
        body = {
            "model": "dummy-model",
            "messages": [{"role": "user", "content": "Transcribe."}],
            "metadata": {"audio_path": "sub/clip.flac"},
        }
        result = model._preprocess_chat_completion_create_params(MagicMock(), body)

        url = result["messages"][0]["content"][0]["audio_url"]["url"]
        # MIME picked from extension, not hard-coded to wav.
        assert url.startswith("data:audio/flac;base64,")

    def test_relative_path_without_audio_root_raises(self) -> None:
        model = _make_audio_path_model(audio_root=None)
        body = {
            "model": "dummy-model",
            "messages": [{"role": "user", "content": "Transcribe."}],
            "metadata": {"audio_path": "sub/clip.wav"},
        }
        try:
            model._preprocess_chat_completion_create_params(MagicMock(), body)
        except ValueError as e:
            assert "audio_root" in str(e)
        else:
            raise AssertionError("expected ValueError for relative path without audio_root")

    def test_missing_file_raises(self, tmp_path) -> None:
        model = _make_audio_path_model()
        body = {
            "model": "dummy-model",
            "messages": [{"role": "user", "content": "Transcribe."}],
            "metadata": {"audio_path": str(tmp_path / "does_not_exist.wav")},
        }
        try:
            model._preprocess_chat_completion_create_params(MagicMock(), body)
        except FileNotFoundError as e:
            assert "does_not_exist.wav" in str(e)
        else:
            raise AssertionError("expected FileNotFoundError for missing audio file")

    def test_unknown_extension_raises(self, tmp_path) -> None:
        weird = tmp_path / "clip.xyz"
        weird.write_bytes(_AUDIO_BYTES)

        model = _make_audio_path_model()
        body = {
            "model": "dummy-model",
            "messages": [{"role": "user", "content": "Transcribe."}],
            "metadata": {"audio_path": str(weird)},
        }
        try:
            model._preprocess_chat_completion_create_params(MagicMock(), body)
        except ValueError as e:
            assert ".xyz" in str(e)
        else:
            raise AssertionError("expected ValueError for unknown audio extension")

    def test_audio_paths_list_emits_one_block_per_clip_in_order(self, tmp_path) -> None:
        # Mirrors Skills' ``audios`` multi-clip schema: each entry becomes a
        # separate audio block, all placed before the text in order.
        a = tmp_path / "a.wav"
        b = tmp_path / "b.flac"
        a.write_bytes(b"AAAA")
        b.write_bytes(b"BBBB")

        model = _make_audio_path_model()
        body = {
            "model": "dummy-model",
            "messages": [{"role": "user", "content": "Compare these."}],
            "metadata": {"audio_paths": [str(a), str(b)]},
        }
        result = model._preprocess_chat_completion_create_params(MagicMock(), body)

        content = result["messages"][0]["content"]
        assert len(content) == 3  # two audio + one text
        assert content[0]["type"] == "audio_url"
        assert content[0]["audio_url"]["url"].startswith("data:audio/wav;base64,")
        assert _b64.b64decode(content[0]["audio_url"]["url"].split(",", 1)[1]) == b"AAAA"
        assert content[1]["type"] == "audio_url"
        assert content[1]["audio_url"]["url"].startswith("data:audio/flac;base64,")
        assert _b64.b64decode(content[1]["audio_url"]["url"].split(",", 1)[1]) == b"BBBB"
        assert content[2] == {"type": "text", "text": "Compare these."}

    def test_audio_paths_rejects_a_plain_path_string(self, tmp_path) -> None:
        # A bare path is neither a list nor a JSON-encoded list.
        model = _make_audio_path_model()
        body = {
            "model": "dummy-model",
            "messages": [{"role": "user", "content": "x"}],
            "metadata": {"audio_paths": str(tmp_path / "a.wav")},
        }
        with raises(ValueError, match="must be a list or JSON-encoded list"):
            model._preprocess_chat_completion_create_params(MagicMock(), body)

    @mark.parametrize(
        "audio_paths",
        [
            "123",  # valid JSON, but not a list
            '"a.wav"',
            '{"a": "a.wav"}',
            "null",
            "[]",  # an empty list carries no audio
            '[""]',  # empty entry
            '["a.wav", ""]',
            "[1]",  # non-string entry
            '["a.wav", null]',
            '[["a.wav"]]',  # nested list
        ],
    )
    def test_audio_paths_json_must_be_a_nonempty_list_of_path_strings(self, audio_paths) -> None:
        model = _make_audio_path_model()
        body = {
            "model": "dummy-model",
            "messages": [{"role": "user", "content": "x"}],
            "metadata": {"audio_paths": audio_paths},
        }
        with raises(ValueError, match="nonempty list of path strings"):
            model._preprocess_chat_completion_create_params(MagicMock(), body)

    @mark.parametrize("audio_paths", [["a.wav", ""], [1], [None]])
    def test_audio_paths_list_entries_must_be_nonempty_strings(self, audio_paths) -> None:
        model = _make_audio_path_model()
        body = {
            "model": "dummy-model",
            "messages": [{"role": "user", "content": "x"}],
            "metadata": {"audio_paths": audio_paths},
        }
        with raises(ValueError, match="nonempty list of path strings"):
            model._preprocess_chat_completion_create_params(MagicMock(), body)

    def test_audio_paths_accept_json_encoded_list(self, tmp_path) -> None:
        a = tmp_path / "a.wav"
        b = tmp_path / "b.wav"
        a.write_bytes(b"AAAA")
        b.write_bytes(b"BBBB")
        model = _make_audio_path_model()
        body = {
            "model": "dummy-model",
            "messages": [{"role": "user", "content": "Compare these."}],
            "metadata": {"audio_paths": json.dumps([str(a), str(b)])},
        }
        result = model._preprocess_chat_completion_create_params(MagicMock(), body)
        content = result["messages"][0]["content"]
        assert [part["type"] for part in content] == ["audio_url", "audio_url", "text"]
        assert _b64.b64decode(content[0]["audio_url"]["url"].split(",", 1)[1]) == b"AAAA"
        assert _b64.b64decode(content[1]["audio_url"]["url"].split(",", 1)[1]) == b"BBBB"

    def test_audio_keys_mutually_exclusive(self, tmp_path) -> None:
        wav = tmp_path / "clip.wav"
        wav.write_bytes(_AUDIO_BYTES)

        model = _make_audio_path_model()
        # Any pairing of the three keys should raise — we spot-check two
        # combinations rather than the full three pairs.
        for metadata in (
            {"audio_data": _AUDIO_DATA, "audio_path": str(wav)},
            {"audio_path": str(wav), "audio_paths": [str(wav)]},
        ):
            body = {
                "model": "dummy-model",
                "messages": [{"role": "user", "content": "Transcribe."}],
                "metadata": metadata,
            }
            try:
                model._preprocess_chat_completion_create_params(MagicMock(), body)
            except ValueError as e:
                assert "mutually exclusive" in str(e)
            else:
                raise AssertionError(f"expected ValueError for metadata={metadata}")


# ──────────────────────────────────────────────────────────────────────────────
# /v1/completions backend tests
#
# Exercises VLLMModel when ``use_completions_api`` is True: the chat
# completions handler talks to vLLM's /v1/completions instead of
# /v1/chat/completions, and a synthesized chat-completion shape is returned to
# the caller. Covers rendering rules, hard-rejects, and inline/fallback
# token-ID extraction.
# ──────────────────────────────────────────────────────────────────────────────


def _make_completions_backend_model(
    *,
    return_token_id_information: bool = False,
    extra_body: dict | None = None,
) -> VLLMModel:
    config = VLLMModelConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="vllm_completions",
        base_url="http://localhost:9999/v1",
        api_key="dummy_key",  # pragma: allowlist secret
        model="base-model",
        return_token_id_information=return_token_id_information,
        uses_reasoning_parser=False,
        uses_interleaved_reasoning=False,
        use_completions_api=True,
        extra_body=extra_body,
    )
    return VLLMModel(
        config=config,
        server_client=MagicMock(spec=ServerClient, global_config_dict={}),
    )


_WINDOW_32768 = json.dumps(
    {
        "message": "This model's maximum context length is 32768 tokens. However, you requested 40010 tokens "
        "(10 in the messages, 40000 in the completion). Please reduce the length of the messages or completion."
    }
)


@mark.parametrize("propagate", [False, True], ids=["finish-reason-length", "propagate-error"])
@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
@mark.parametrize(
    ("budget", "error_content", "categories"),
    [
        (
            {"max_tokens": 256, "max_completion_tokens": 40000},
            _WINDOW_32768,
            ("invalid_output_token_parameter", "context_length_exceeded"),
        ),
        (
            {"max_tokens": 40000, "max_completion_tokens": 256},
            _WINDOW_32768,
            ("context_length_exceeded", "invalid_output_token_parameter"),
        ),
        ({"max_completion_tokens": 40000}, _WINDOW_32768, ("invalid_output_token_parameter",) * 2),
        (
            {"max_completion_tokens": 40000},
            '{"message": "max_completion_tokens=40000 cannot be greater than max_model_len=32768."}',
            ("invalid_output_token_parameter",) * 2,
        ),
        (
            {"max_tokens": 40000},
            json.dumps(
                {
                    "message": "max_tokens=40000 cannot be greater than max_model_len=max_total_tokens=32768. "
                    "Please request fewer output tokens. (parameter=max_tokens, value=40000)"
                }
            ),
            ("invalid_output_token_parameter",) * 2,
        ),
        ({"max_tokens": 32768}, _WINDOW_32768, ("context_length_exceeded",) * 2),
        ({}, _WINDOW_32768, ("context_length_exceeded",) * 2),
        (
            {"max_tokens": 40000},
            '{"message": "max_tokens must be at least 1, got -6677."}',
            ("context_length_exceeded",) * 2,
        ),
    ],
    ids=[
        "chat-budget-over-window",
        "completions-budget-over-window",
        "alias-only-over-window",
        "max-model-len",
        "vllm-0.27-max-total-tokens",
        "budget-equal-to-window",
        "no-budget",
        "no-window-named",
    ],
)
async def test_a_budget_larger_than_the_named_window_is_an_invalid_parameter(
    monkeypatch: MonkeyPatch,
    propagate: bool,
    use_completions_api: bool,
    budget: dict,
    error_content: str,
    categories: tuple[str, str],
) -> None:
    """No prompt fits a budget larger than the whole window the engine names, so the budget is at fault. The budget
    is the one the engine received: chat reads max_completion_tokens first, and completions passes max_tokens."""
    monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", MagicMock(return_value={}))
    monkeypatch.setattr(nemo_gym.client.http_client, "get_global_config_dict", MagicMock(return_value={}))
    model = _make_completions_backend_model() if use_completions_api else TestApp()._setup_server(monkeypatch)
    model.config.propagate_context_overflow_errors = propagate
    # Classifies the refusal as served; refitting the budget would replace it.
    model.config.refit_output_budget_to_window = False
    error = ClientResponseError(MagicMock(), (), status=400, message="backend request failed")
    error.response_content = error_content.encode()
    client = MagicMock(spec=NeMoGymAsyncOpenAI)
    client.create_chat_completion = AsyncMock(side_effect=error)
    client.create_completion = AsyncMock(side_effect=error)
    model._clients = [client]
    request = MagicMock()
    request.session = {SESSION_ID_KEY: "invalid-budget-test"}
    request.headers = {}
    body = NeMoGymChatCompletionCreateParamsNonStreaming(
        messages=[NeMoGymChatCompletionUserMessageParam(role="user", content="hello")], **budget
    )

    if propagate:
        with raises(ClientResponseError):
            await model.chat_completions(request, body)
    else:
        assert (await model.chat_completions(request, body)).choices[0].finish_reason == "length"

    category = categories[use_completions_api]
    execution = request.state.nemo_gym_model_execution
    assert execution["error_category"] == category
    assert execution["local_response_reason"] == (None if propagate else category)


@mark.parametrize("propagate", [False, True], ids=["finish-reason-length", "propagate-error"])
@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
@mark.parametrize(
    ("status", "error_content", "expect_length"),
    [
        (400, '{"message": "This model\'s maximum context length is 262144 tokens."}', True),
        (400, '{"message": "max_tokens must be at least 1, got -6677."}', True),
        (
            400,
            json.dumps({"error": {"type": "exceed_context_size_error", "message": "request too long"}}),
            True,
        ),
        (
            400,
            "request (268821 tokens) exceeds the available context size (262144 tokens), try increasing it",
            True,
        ),
        (400, "input (268821 tokens) is larger than the max context size (262144 tokens)", True),
        (
            500,
            json.dumps(
                {
                    "error": {
                        "type": "exceed_context_size_error",
                        "message": "request (268821 tokens) exceeds the available context size (262144 tokens)",
                    }
                }
            ),
            False,
        ),
        (500, '{"message": "context length allocation failed"}', False),
        (500, "unified KV cache is full: context size exceeded", False),
        (500, "speculative batch index is outside the sub-batch", False),
        (401, '{"error": {"message": "Invalid API key"}}', False),
        (400, '{"error": {"message": "Unknown model"}}', False),
        (400, "Invalid context size configuration", False),
        (400, "unified KV cache is full: context size exceeded", False),
    ],
    ids=[
        "vllm-context-length",
        "vllm-max-tokens",
        "llamacpp-error-type",
        "llamacpp-request-text",
        "llamacpp-input-text",
        "http500-overflow",
        "http500-context-length",
        "http500-unified-kv",
        "http500-speculative-batch",
        "http401-auth",
        "http400-unrelated",
        "http400-context-config",
        "http400-unified-kv",
    ],
)
async def test_backend_context_overflow_handling(
    monkeypatch: MonkeyPatch,
    propagate: bool,
    use_completions_api: bool,
    status: int,
    error_content: str,
    expect_length: bool,
) -> None:
    monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", MagicMock(return_value={}))
    monkeypatch.setattr(nemo_gym.client.http_client, "get_global_config_dict", MagicMock(return_value={}))
    model = _make_completions_backend_model() if use_completions_api else TestApp()._setup_server(monkeypatch)
    model.config.propagate_context_overflow_errors = propagate
    error = ClientResponseError(MagicMock(), (), status=status, message="backend request failed")
    error.response_content = error_content.encode()
    client = MagicMock(spec=NeMoGymAsyncOpenAI)
    client.create_chat_completion = AsyncMock(side_effect=error)
    client.create_completion = AsyncMock(side_effect=error)
    model._clients = [client]
    request = MagicMock()
    request.session = {SESSION_ID_KEY: "context-overflow-test"}
    request.headers = {}
    body = NeMoGymChatCompletionCreateParamsNonStreaming(
        messages=[NeMoGymChatCompletionUserMessageParam(role="user", content="hello")],
    )

    if expect_length and not propagate:
        result = await model.chat_completions(request, body)
        assert result.object == "chat.completion"
        assert result.model == model.config.model
        assert len(result.choices) == 1
        assert result.choices[0].finish_reason == "length"
        assert result.choices[0].message.role == "assistant"
        assert result.choices[0].message.content is None
        assert result.choices[0].message.tool_calls is None
        assert result.usage is not None
        assert result.usage.prompt_tokens == 0
        assert result.usage.completion_tokens == 0
        assert result.usage.total_tokens == 0
        assert result.usage.prompt_tokens_details.cached_tokens == 0
        assert result.usage.completion_tokens_details.reasoning_tokens == 0
    else:
        with raises(ClientResponseError) as exc_info:
            await model.chat_completions(request, body)
        assert exc_info.value is error
        assert exc_info.value.status == status
        assert exc_info.value.response_content == error_content.encode()

    execution = request.state.nemo_gym_model_execution
    assert execution["upstream_attempted"] is True
    assert execution["upstream_status_code"] == status
    if expect_length:
        assert execution["error_category"] == "context_length_exceeded"
    else:
        assert "error_category" not in execution
    if expect_length and not propagate:
        assert execution["response_source"] == "local"
        assert execution["local_response_reason"] == "context_length_exceeded"
    else:
        assert execution["response_source"] == "upstream"
        assert execution["local_response_reason"] is None

    used_method = client.create_completion if use_completions_api else client.create_chat_completion
    unused_method = client.create_chat_completion if use_completions_api else client.create_completion
    used_method.assert_awaited_once()
    unused_method.assert_not_awaited()


class TestCompletionsBackendRawRender:
    def test_single_user_message_string_content(self) -> None:
        model = _make_completions_backend_model()
        prompt = model._render_messages_to_prompt([{"role": "user", "content": "Hello world"}])
        assert prompt == "Hello world"

    def test_single_user_message_text_block_list(self) -> None:
        model = _make_completions_backend_model()
        prompt = model._render_messages_to_prompt(
            [{"role": "user", "content": [{"type": "text", "text": "Hello world"}]}]
        )
        assert prompt == "Hello world"

    def test_input_text_block_type_accepted(self) -> None:
        # ChatCompletionsConverter._format_message rewrites input_text → text, but be
        # defensive: accept the input_text variant directly too.
        model = _make_completions_backend_model()
        prompt = model._render_messages_to_prompt(
            [{"role": "user", "content": [{"type": "input_text", "text": "Hi"}]}]
        )
        assert prompt == "Hi"

    def test_system_then_user_concatenated_with_double_newline(self) -> None:
        model = _make_completions_backend_model()
        prompt = model._render_messages_to_prompt(
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "What is 2+2?"},
            ]
        )
        assert prompt == "You are helpful.\n\nWhat is 2+2?"

    def test_assistant_message_rejected(self) -> None:
        model = _make_completions_backend_model()
        try:
            model._render_messages_to_prompt(
                [
                    {"role": "user", "content": "x"},
                    {"role": "assistant", "content": "y"},
                ]
            )
        except ValueError as e:
            assert "system, user" in str(e)
        else:
            raise AssertionError("expected ValueError for assistant message")

    def test_three_messages_rejected(self) -> None:
        model = _make_completions_backend_model()
        try:
            model._render_messages_to_prompt(
                [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "u1"},
                    {"role": "user", "content": "u2"},
                ]
            )
        except ValueError as e:
            assert "at most" in str(e)
        else:
            raise AssertionError("expected ValueError for >2 messages")

    def test_lone_system_message_rejected(self) -> None:
        model = _make_completions_backend_model()
        try:
            model._render_messages_to_prompt([{"role": "system", "content": "s"}])
        except ValueError as e:
            assert "user message" in str(e)
        else:
            raise AssertionError("expected ValueError for lone system message")

    def test_image_block_rejected(self) -> None:
        model = _make_completions_backend_model()
        try:
            model._render_messages_to_prompt(
                [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
            )
        except ValueError as e:
            assert "text content blocks" in str(e)
        else:
            raise AssertionError("expected ValueError for image block")


class TestCompletionsBackendHardRejects:
    def test_tools_rejected(self) -> None:
        import asyncio

        model = _make_completions_backend_model()
        body = NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[{"role": "user", "content": "hi"}],
            tools=[
                {
                    "type": "function",
                    "function": {"name": "f", "parameters": {"type": "object"}},
                }
            ],
        )
        try:
            asyncio.run(model._chat_completions_via_completions_api(MagicMock(), body))
        except ValueError as e:
            assert "tools are not supported" in str(e)
        else:
            raise AssertionError("expected ValueError when tools are set")

    def test_audio_metadata_rejected(self) -> None:
        import asyncio

        model = _make_completions_backend_model()
        body = NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[{"role": "user", "content": "hi"}],
            metadata={"audio_data": "data:audio/wav;base64,QUFB"},
        )
        try:
            asyncio.run(model._chat_completions_via_completions_api(MagicMock(), body))
        except ValueError as e:
            assert "audio metadata" in str(e)
        else:
            raise AssertionError("expected ValueError when audio metadata is set")


class TestCompletionsBackendBodyTranslation:
    def test_basic_fields_passthrough(self) -> None:
        model = _make_completions_backend_model()
        out = model._build_completion_body_from_chat_body(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 64,
                "temperature": 0.7,
                "top_p": 0.9,
                "seed": 42,
                "stop": ["</s>"],
            },
            prompt="hi",
        )
        assert out["model"] == "base-model"
        assert out["prompt"] == "hi"
        assert out["max_tokens"] == 64
        assert out["temperature"] == 0.7
        assert out["top_p"] == 0.9
        assert out["seed"] == 42
        assert out["stop"] == ["</s>"]
        # No token-id machinery requested.
        assert "logprobs" not in out
        assert "return_token_ids" not in out
        assert "return_tokens_as_token_ids" not in out
        assert "prompt_logprobs" not in out

    def test_max_completion_tokens_aliased(self) -> None:
        model = _make_completions_backend_model()
        out = model._build_completion_body_from_chat_body({"max_completion_tokens": 32}, prompt="x")
        assert out["max_tokens"] == 32

    def test_top_logprobs_maps_to_logprobs_int(self) -> None:
        model = _make_completions_backend_model()
        out = model._build_completion_body_from_chat_body({"top_logprobs": 5}, prompt="x")
        assert out["logprobs"] == 5

    def test_response_format_passthrough(self) -> None:
        model = _make_completions_backend_model()
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object"},
            },
        }
        out = model._build_completion_body_from_chat_body(
            {"response_format": response_format},
            prompt="x",
        )
        assert out["response_format"] == response_format

    def test_extra_body_does_not_override_request_fields(self) -> None:
        model = _make_completions_backend_model(extra_body={"top_p": 0.1, "min_p": 0.05})
        out = model._build_completion_body_from_chat_body(
            {"top_p": 0.95},
            prompt="x",
        )
        # Request-level top_p wins; min_p only present via extra_body.
        assert out["top_p"] == 0.95
        assert out["min_p"] == 0.05

    def test_token_id_information_sets_logprobs_and_extra_flags(self) -> None:
        model = _make_completions_backend_model(return_token_id_information=True)
        out = model._build_completion_body_from_chat_body({}, prompt="x")
        assert out["logprobs"] == 0
        assert out["return_token_ids"] is True
        assert out["return_tokens_as_token_ids"] is True
        assert "prompt_logprobs" not in out


class TestCompletionsBackendResponseTranslation:
    def test_provider_metrics_preserved(self) -> None:
        model = _make_completions_backend_model()
        metrics = {"speculative_decoding": {"num_spec_steps": 4, "acceptance_histogram": [1, 0, 0, 3]}}
        completion = model._completion_dict_to_chat_completion(
            {
                "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
                "metrics": metrics,
            }
        )
        assert completion.metrics == metrics

    def test_text_lifted_into_assistant_message(self) -> None:
        model = _make_completions_backend_model()
        chat_completion = model._completion_dict_to_chat_completion(
            {
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 123,
                "model": "base-model",
                "choices": [{"index": 0, "text": "the answer is 4", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
            }
        )
        assert chat_completion.choices[0].message.role == "assistant"
        assert chat_completion.choices[0].message.content == "the answer is 4"
        assert chat_completion.choices[0].finish_reason == "stop"
        assert chat_completion.usage.prompt_tokens == 5

    def test_matched_stop_not_appended(self) -> None:
        model = _make_completions_backend_model()
        chat_completion = model._completion_dict_to_chat_completion(
            {
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 123,
                "model": "base-model",
                "choices": [
                    {
                        "index": 0,
                        "text": "answer",
                        "finish_reason": "stop",
                        "matched_stop": "</s>",
                    }
                ],
            }
        )
        assert chat_completion.choices[0].message.content == "answer"

    def test_inline_token_ids_used(self) -> None:
        model = _make_completions_backend_model(return_token_id_information=True)
        chat_completion = model._completion_dict_to_chat_completion(
            {
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 123,
                "model": "base-model",
                "choices": [
                    {
                        "index": 0,
                        "text": "ok",
                        "finish_reason": "stop",
                        "logprobs": {
                            "tokens": ["token_id:42", "token_id:43"],
                            "token_logprobs": [-0.1, -0.2],
                        },
                        "prompt_token_ids": [6, 7, 8],
                        "token_ids": [42, 43],
                    }
                ],
            }
        )
        msg = chat_completion.choices[0].message
        assert isinstance(msg, NeMoGymChatCompletionMessageForTraining)
        assert msg.generation_token_ids == [42, 43]
        assert msg.generation_log_probs == [-0.1, -0.2]
        assert msg.prompt_token_ids == [6, 7, 8]

    def test_default_id_uses_chat_completion_prefix(self) -> None:
        model = _make_completions_backend_model()
        chat_completion = model._completion_dict_to_chat_completion(
            {
                "object": "text_completion",
                "created": 123,
                "model": "base-model",
                "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
            }
        )
        assert chat_completion.id == "chatcmpl-completions"

    def test_missing_logprobs_raises(self) -> None:
        model = _make_completions_backend_model(return_token_id_information=True)
        with raises(RuntimeError, match="Cannot extract token IDs or logprobs"):
            model._completion_dict_to_chat_completion(
                {
                    "id": "cmpl-1",
                    "object": "text_completion",
                    "created": 123,
                    "model": "base-model",
                    "choices": [
                        {
                            "index": 0,
                            "text": "ok",
                            "finish_reason": "stop",
                            "logprobs": None,
                            "prompt_token_ids": [6, 7],
                            "token_ids": [42],
                        }
                    ],
                }
            )


class TestCompletionsBackendEndToEnd:
    @staticmethod
    def _install_fake_client(model: VLLMModel, completion_response: dict) -> tuple[MagicMock, dict]:
        """Replace model._clients with a single mock client whose create_completion
        returns ``completion_response``. Returns the mock and a captured-kwargs dict.
        """
        captured: dict = {}

        async def fake_create_completion(**kwargs):
            captured["kwargs"] = kwargs
            return completion_response

        fake_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        fake_client.create_completion = fake_create_completion
        fake_client.create_chat_completion = AsyncMock(
            side_effect=AssertionError("create_chat_completion must not be called")
        )
        model._clients = [fake_client]
        # Reset the per-session client routing so the new mock is picked up.
        model._session_id_to_client = {}
        return fake_client, captured

    @mark.parametrize("render_chat_template", [False, True], ids=["raw", "chat-template"])
    @mark.parametrize("responses_api", [False, True], ids=["chat", "responses"])
    @mark.parametrize(
        ("finish_reason", "stop_reason"),
        [
            ("stop", None),
            ("stop", 0),
            ("stop", 11),
            ("stop", "repetition_detected"),
            ("repetition", "repetition_detected"),
        ],
        ids=["missing", "zero", "eos", "repetition", "stock-repetition"],
    )
    def test_provider_stop_reason_survives_completion_translation(
        self,
        monkeypatch: MonkeyPatch,
        render_chat_template: bool,
        responses_api: bool,
        finish_reason: str,
        stop_reason: str | int | None,
    ) -> None:
        monkeypatch.setattr(
            nemo_gym.server_runtime.base_server, "get_global_config_dict", MagicMock(return_value=dict())
        )
        model = _make_chat_template_model()[0] if render_chat_template else _make_completions_backend_model()
        choice = {"index": 0, "text": "Retained answer.", "finish_reason": finish_reason}
        if stop_reason is not None:
            choice["stop_reason"] = stop_reason
        _, captured = self._install_fake_client(
            model,
            {
                "id": "cmpl-stopped",
                "object": "text_completion",
                "created": 1,
                "model": "base-model",
                "choices": [choice],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
        )
        body = {"input": "Question"} if responses_api else {"messages": [{"role": "user", "content": "Question"}]}

        response = TestClient(model.setup_webserver()).post(
            "/v1/responses" if responses_api else "/v1/chat/completions", json=body
        )

        assert response.status_code == 200, response.text
        if responses_api:
            saved = NeMoGymResponse.model_validate_json(response.content)
            observed_stop_reason = getattr(saved, "native_stop_reason", None)
            observed_native_finish_reason = getattr(saved, "native_finish_reason", None)
            assert ("native_finish_reason" in saved.model_dump()) is (finish_reason == "repetition")
            assert ("native_stop_reason" in saved.model_dump()) is (stop_reason is not None)
            assert saved.status == "completed"
            assert saved.incomplete_details is None
            assert saved.output_text == "Retained answer."
            assert (saved.usage.input_tokens, saved.usage.output_tokens, saved.usage.total_tokens) == (3, 2, 5)
        else:
            saved = NeMoGymChatCompletion.model_validate_json(response.content)
            observed_stop_reason = getattr(saved.choices[0], "stop_reason", None)
            observed_native_finish_reason = getattr(saved.choices[0], "native_finish_reason", None)
            assert ("native_finish_reason" in saved.choices[0].model_dump()) is (finish_reason == "repetition")
            assert ("stop_reason" in saved.choices[0].model_dump()) is (stop_reason is not None)
            assert saved.choices[0].finish_reason == "stop"
            assert saved.choices[0].message.content == "Retained answer."
            assert (saved.usage.prompt_tokens, saved.usage.completion_tokens, saved.usage.total_tokens) == (3, 2, 5)
        assert observed_stop_reason == stop_reason
        assert type(observed_stop_reason) is type(stop_reason)
        assert observed_native_finish_reason == ("repetition" if finish_reason == "repetition" else None)
        assert captured["kwargs"]["prompt"] == (
            "<|user|>Question<|assistant|>" if render_chat_template else "Question"
        )

    def test_chat_completions_call_routes_to_create_completion(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(
            nemo_gym.server_runtime.base_server, "get_global_config_dict", MagicMock(return_value=dict())
        )

        model = _make_completions_backend_model()
        _, captured = self._install_fake_client(
            model,
            {
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 1,
                "model": "base-model",
                "choices": [{"index": 0, "text": "world", "finish_reason": "stop"}],
            },
        )

        app = model.setup_webserver()
        test_client = TestClient(app)
        resp = test_client.post(
            "/v1/chat/completions",
            json={
                "model": "ignored-by-server",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 8,
                "temperature": 0.0,
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["choices"][0]["message"]["content"] == "world"
        # Forwarded prompt is the verbatim message content.
        assert captured["kwargs"]["prompt"] == "hello"
        assert captured["kwargs"]["max_tokens"] == 8
        # Server-config model wins over whatever the caller put in "model".
        assert captured["kwargs"]["model"] == "base-model"

    def test_request_chat_template_kwargs_dropped_with_warning(self, monkeypatch: MonkeyPatch, caplog) -> None:
        """The completions path never forwards a request's top-level chat_template_kwargs."""
        monkeypatch.setattr(
            nemo_gym.server_runtime.base_server, "get_global_config_dict", MagicMock(return_value=dict())
        )
        model = _make_completions_backend_model()
        _, captured = self._install_fake_client(
            model,
            {
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 1,
                "model": "base-model",
                "choices": [{"index": 0, "text": "world", "finish_reason": "stop"}],
            },
        )
        test_client = TestClient(model.setup_webserver())

        with caplog.at_level(logging.WARNING, logger="nemo_gym.vllm_model"):
            resp = test_client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hello"}], "chat_template_kwargs": {"x": 1}},
            )
        assert resp.status_code == 200, resp.text
        assert "chat_template_kwargs" not in captured["kwargs"]
        assert "use_completions_api is true" in caplog.text

    def test_responses_with_string_input_routes_to_completions(self, monkeypatch: MonkeyPatch) -> None:
        monkeypatch.setattr(
            nemo_gym.server_runtime.base_server, "get_global_config_dict", MagicMock(return_value=dict())
        )
        monkeypatch.setattr("nemo_gym.models.chat_completions_converter.uuid4", lambda: FakeUUID())
        monkeypatch.setattr("responses_api_models.vllm_model.app.time", lambda: FIXED_TIME)

        model = _make_completions_backend_model()
        _, captured = self._install_fake_client(
            model,
            {
                "id": "cmpl-1",
                "object": "text_completion",
                "created": FIXED_TIME,
                "model": "base-model",
                "choices": [{"index": 0, "text": " 4", "finish_reason": "stop"}],
            },
        )

        app = model.setup_webserver()
        test_client = TestClient(app)
        resp = test_client.post(
            "/v1/responses",
            json={"input": "What is 2+2?"},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        output_texts = [
            block["text"]
            for item in data["output"]
            if item.get("type") == "message"
            for block in item.get("content", [])
            if block.get("type") == "output_text"
        ]
        assert output_texts == [" 4"]
        assert captured["kwargs"]["prompt"] == "What is 2+2?"

    def test_inline_token_ids_skip_tokenize(self) -> None:
        import asyncio

        model = _make_completions_backend_model(return_token_id_information=True)
        fake_client, captured = self._install_fake_client(
            model,
            {
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 1,
                "model": "base-model",
                "choices": [
                    {
                        "index": 0,
                        "text": "ok",
                        "finish_reason": "stop",
                        "logprobs": {
                            "tokens": ["token_id:42"],
                            "token_logprobs": [-0.1],
                        },
                        "prompt_token_ids": [6, 7],
                        "token_ids": [42],
                    }
                ],
            },
        )
        fake_client.create_tokenize = AsyncMock(
            side_effect=AssertionError("create_tokenize must not be called when inline IDs are present")
        )
        model._resolve_client = lambda _request: fake_client  # type: ignore[assignment]

        body = NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[{"role": "user", "content": "hello"}],
        )
        result = asyncio.run(model._chat_completions_via_completions_api(MagicMock(), body))

        assert captured["kwargs"]["return_token_ids"] is True
        fake_client.create_tokenize.assert_not_awaited()
        message = result.choices[0].message
        assert isinstance(message, NeMoGymChatCompletionMessageForTraining)
        assert message.prompt_token_ids == [6, 7]
        assert message.generation_token_ids == [42]

    def test_missing_inline_token_ids_fall_back(self) -> None:
        import asyncio

        model = _make_completions_backend_model(
            return_token_id_information=True,
            extra_body={"add_special_tokens": False},
        )
        fake_client, _ = self._install_fake_client(
            model,
            {
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 1,
                "model": "base-model",
                "choices": [
                    {
                        "index": 0,
                        "text": "ok",
                        "finish_reason": "stop",
                        "logprobs": {
                            "tokens": ["token_id:42", "token_id:43"],
                            "token_logprobs": [-0.1, -0.2],
                        },
                    }
                ],
            },
        )
        fake_client.create_tokenize = AsyncMock(return_value={"tokens": [6, 7, 8]})
        model._resolve_client = lambda _request: fake_client  # type: ignore[assignment]

        body = NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[{"role": "user", "content": "hello"}],
        )
        result = asyncio.run(model._chat_completions_via_completions_api(MagicMock(), body))

        fake_client.create_tokenize.assert_awaited_once_with(
            model="base-model",
            prompt="hello",
            add_special_tokens=False,
        )
        message = result.choices[0].message
        assert isinstance(message, NeMoGymChatCompletionMessageForTraining)
        assert message.prompt_token_ids == [6, 7, 8]
        assert message.generation_token_ids == [42, 43]
        assert message.generation_log_probs == [-0.1, -0.2]


# ──────────────────────────────────────────────────────────────────────────────
# /v1/completions backend with render_chat_template=True
#
# Exercises the client-side HF AutoTokenizer.apply_chat_template render path.
# Uses a stand-in tokenizer object (no transformers / HF download in tests) to
# stay hermetic — VLLMModel only calls ``apply_chat_template(messages,
# tokenize=False, add_generation_prompt=True, tools=..., **chat_template_kwargs)``,
# so the test double captures those args and returns a known string.
# ──────────────────────────────────────────────────────────────────────────────


class _FakeTokenizer:
    """Minimal stand-in for AutoTokenizer used by the chat-template render path.

    Records the apply_chat_template call args and returns a deterministic
    string composed from the messages so tests can assert the render path
    forwarded the right inputs.
    """

    def __init__(self, *, has_chat_template: bool = True):
        self.chat_template = "<jinja>" if has_chat_template else None
        self.last_call: dict | None = None

    def apply_chat_template(self, messages, **kwargs):
        self.last_call = {"messages": messages, **kwargs}
        rendered_parts = []
        for m in messages:
            content = m.get("content")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content)
            rendered_parts.append(f"<|{m['role']}|>{content}")
        if kwargs.get("add_generation_prompt"):
            rendered_parts.append("<|assistant|>")
        return "".join(rendered_parts)


def _make_chat_template_model(
    *,
    has_chat_template: bool = True,
    chat_template_kwargs: dict | None = None,
) -> tuple[VLLMModel, _FakeTokenizer]:
    config = VLLMModelConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="vllm_completions_ct",
        base_url="http://localhost:9999/v1",
        api_key="dummy_key",  # pragma: allowlist secret
        model="base-model",
        return_token_id_information=False,
        uses_reasoning_parser=False,
        uses_interleaved_reasoning=False,
        use_completions_api=True,
        # Note: render_chat_template is left False so VLLMModel doesn't try to
        # actually load HF AutoTokenizer at construction. We flip it on after
        # injecting a _FakeTokenizer instance.
        chat_template_kwargs=chat_template_kwargs,
    )
    model = VLLMModel(
        config=config,
        server_client=MagicMock(spec=ServerClient, global_config_dict={}),
    )
    fake_tokenizer = _FakeTokenizer(has_chat_template=has_chat_template)
    model._chat_template_tokenizer = fake_tokenizer
    # Now flip the config flag — model_post_init has already run; we just
    # need _chat_completions_via_completions_api to hit the chat_template branch.
    object.__setattr__(model.config, "render_chat_template", True)
    return model, fake_tokenizer


class TestCompletionsBackendChatTemplateRender:
    def test_multi_turn_messages_pass_through_to_apply_chat_template(self) -> None:
        model, tokenizer = _make_chat_template_model()
        messages = [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "what's 2+2?"},
        ]
        prompt = model._render_messages_via_chat_template({"messages": messages})

        assert tokenizer.last_call["messages"] == messages
        assert tokenizer.last_call["tokenize"] is False
        assert tokenizer.last_call["add_generation_prompt"] is True
        assert tokenizer.last_call["tools"] is None
        # Sanity-check the rendered string surfaces the multi-turn structure.
        assert prompt == ("<|system|>Be terse.<|user|>hi<|assistant|>hello<|user|>what's 2+2?<|assistant|>")

    def test_tools_pass_through_to_apply_chat_template(self) -> None:
        model, tokenizer = _make_chat_template_model()
        tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
        model._render_messages_via_chat_template(
            {
                "messages": [{"role": "user", "content": "x"}],
                "tools": tools,
            }
        )
        assert tokenizer.last_call["tools"] == tools

    def test_image_block_rejected(self) -> None:
        model, _ = _make_chat_template_model()
        with raises(ValueError, match="only accepts text content blocks"):
            model._render_messages_via_chat_template(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "image_url", "image_url": {"url": "x"}}],
                        }
                    ]
                }
            )

    def test_chat_template_kwargs_merged_with_metadata_override(self) -> None:
        model, tokenizer = _make_chat_template_model(
            chat_template_kwargs={"enable_thinking": True, "tool_use_mode": "tool_calls"},
        )
        body_dict = {
            "messages": [{"role": "user", "content": "x"}],
            "metadata": {
                # Per-request override — JSON string, mirroring the chat-completions path.
                "chat_template_kwargs": json.dumps({"enable_thinking": False, "extra_knob": 7}),
            },
        }
        model._render_messages_via_chat_template(body_dict)

        # Per-request override beats global config; non-overridden global keys persist;
        # new metadata-only keys are added.
        kwargs_seen = {
            k: v
            for k, v in tokenizer.last_call.items()
            if k not in {"messages", "tokenize", "add_generation_prompt", "tools"}
        }
        assert kwargs_seen == {
            "enable_thinking": False,  # metadata override
            "tool_use_mode": "tool_calls",  # global config preserved
            "extra_knob": 7,  # metadata-only addition
        }

    def test_post_init_loads_tokenizer_when_render_chat_template_is_set(self, monkeypatch: MonkeyPatch) -> None:
        """Construction with render_chat_template=True triggers tokenizer load."""
        captured = {}

        class _StubAutoTokenizer:
            @staticmethod
            def from_pretrained(name_or_path, **kwargs):
                captured["name_or_path"] = name_or_path
                captured["kwargs"] = kwargs
                tok = _FakeTokenizer(has_chat_template=True)
                return tok

        # Inject a fake transformers module so `from transformers import AutoTokenizer` works.
        import sys as _sys
        import types as _types

        fake_module = _types.SimpleNamespace(AutoTokenizer=_StubAutoTokenizer)
        monkeypatch.setitem(_sys.modules, "transformers", fake_module)

        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="ct",
            base_url="http://localhost:9999/v1",
            api_key="dummy",  # pragma: allowlist secret
            model="base-model",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            uses_interleaved_reasoning=False,
            use_completions_api=True,
            render_chat_template=True,
            tokenizer="some-instruct-model",
        )
        VLLMModel(
            config=config,
            server_client=MagicMock(spec=ServerClient, global_config_dict={}),
        )

        assert captured["name_or_path"] == "some-instruct-model"
        assert captured["kwargs"].get("trust_remote_code") is True

    def test_post_init_falls_back_to_model_when_tokenizer_unset(self, monkeypatch: MonkeyPatch) -> None:
        captured = {}

        class _StubAutoTokenizer:
            @staticmethod
            def from_pretrained(name_or_path, **kwargs):
                captured["name_or_path"] = name_or_path
                return _FakeTokenizer(has_chat_template=True)

        import sys as _sys
        import types as _types

        monkeypatch.setitem(_sys.modules, "transformers", _types.SimpleNamespace(AutoTokenizer=_StubAutoTokenizer))

        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="ct",
            base_url="http://localhost:9999/v1",
            api_key="dummy",  # pragma: allowlist secret
            model="base-model",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            uses_interleaved_reasoning=False,
            use_completions_api=True,
            render_chat_template=True,
            # tokenizer left unset
        )
        VLLMModel(
            config=config,
            server_client=MagicMock(spec=ServerClient, global_config_dict={}),
        )
        assert captured["name_or_path"] == "base-model"

    def test_post_init_raises_when_loaded_tokenizer_has_no_chat_template(self, monkeypatch: MonkeyPatch) -> None:
        class _StubAutoTokenizer:
            @staticmethod
            def from_pretrained(name_or_path, **kwargs):
                return _FakeTokenizer(has_chat_template=False)

        import sys as _sys
        import types as _types

        monkeypatch.setitem(_sys.modules, "transformers", _types.SimpleNamespace(AutoTokenizer=_StubAutoTokenizer))

        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="ct",
            base_url="http://localhost:9999/v1",
            api_key="dummy",  # pragma: allowlist secret
            model="base-model",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            uses_interleaved_reasoning=False,
            use_completions_api=True,
            render_chat_template=True,
        )
        try:
            VLLMModel(
                config=config,
                server_client=MagicMock(spec=ServerClient, global_config_dict={}),
            )
        except RuntimeError as e:
            assert "no chat_template" in str(e)
        else:
            raise AssertionError("expected RuntimeError when tokenizer has no chat_template")

    def test_tools_allowed_in_chat_template_mode(self) -> None:
        """Tools must NOT be rejected when render_chat_template=True."""
        import asyncio

        model, _tokenizer = _make_chat_template_model()
        body = NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[{"role": "user", "content": "hi"}],
            tools=[
                {
                    "type": "function",
                    "function": {"name": "f", "parameters": {"type": "object"}},
                }
            ],
        )
        # Mock the underlying client.create_completion so the request reaches
        # rendering but doesn't actually hit the network.
        captured: dict = {}

        async def fake_create_completion(**kwargs):
            captured["kwargs"] = kwargs
            return {
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 1,
                "model": "base-model",
                "choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}],
            }

        fake_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        fake_client.create_completion = fake_create_completion
        model._clients = [fake_client]
        model._session_id_to_client = {}

        # Patch _resolve_client to skip the session machinery.
        model._resolve_client = lambda r: fake_client  # type: ignore[assignment]
        request = MagicMock()

        result = asyncio.run(model._chat_completions_via_completions_api(request, body))
        assert result.choices[0].message.content == "ok"
        # Prompt forwarded contains the rendered template (with the tool slot
        # delegated to the template implementation; here our fake just emits
        # the role+content marker).
        assert "<|user|>hi" in captured["kwargs"]["prompt"]


def _make_top_logprobs_model(
    return_token_id_information: bool,
    *,
    extra_body: dict[str, Any] | None = None,
    sampling_overrides: dict[str, Any] | None = None,
    request_prompt_and_generation_token_ids: bool = False,
    dynamo_frontend: bool = False,
) -> VLLMModel:
    """A VLLMModel with the minimum config needed to exercise top_logprobs handling."""
    config = VLLMModelConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="vllm_model",
        base_url="http://localhost:9999/v1",
        api_key="dummy_key",  # pragma: allowlist secret
        model="dummy_model",
        return_token_id_information=return_token_id_information,
        request_prompt_and_generation_token_ids=request_prompt_and_generation_token_ids,
        uses_reasoning_parser=False,
        uses_interleaved_reasoning=False,
        extra_body=extra_body,
        sampling_overrides=sampling_overrides,
        dynamo_frontend=dynamo_frontend,
    )
    return VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))


class TestTopLogprobsHandling:
    """With logprobs=True, vLLM treats top_logprobs=null as "no logprobs" but a missing
    field as its default (0, the chosen token's logprob). A null commonly appears in
    replayed rollout JSONL and empties the captured token ids, zeroing the training loss
    mask. These tests cover how the model server defends against that.
    """

    @mark.parametrize("source", ["request", "extra_body", "sampling_overrides"])
    @mark.parametrize("count", [None, 0, 16])
    @mark.parametrize("captured", [False, True])
    def test_normalizes_after_all_overrides(self, source: str, count: int | None, captured: bool) -> None:
        fields = {"top_logprobs": count}
        model = _make_top_logprobs_model(
            return_token_id_information=False,
            extra_body=fields if source == "extra_body" else None,
            sampling_overrides=fields if source == "sampling_overrides" else None,
        )
        body = {"messages": [{"role": "user", "content": "hi"}], "logprobs": not captured, "temperature": 0.6}
        if source == "request":
            body.update(fields)
        if captured:
            model._external_capture_handler = VLLMWorkerCaptureHandler()
            token = set_token_sink(
                CaptureContext(
                    capture_key="r1",
                    model_call_id="c1",
                    token_sink=None,
                    external_staging=True,
                    capture_admission=CaptureAdmission(capture_key="r1", model_call_id="c1", mode="text"),
                )
            )
        try:
            result = model._preprocess_chat_completion_create_params(MagicMock(), body)
        finally:
            if captured:
                reset_token_sink(token)
        assert result["logprobs"] is True
        assert result["top_logprobs"] == (0 if count is None else count)
        assert result["temperature"] == 0.6

    @mark.parametrize("source", ["request", "extra_body", "sampling_overrides"])
    @mark.parametrize("token_ids", [[1], list(range(16))])
    # The Dynamo handler sends the admission in the annotation, with no top-level ng_capture.
    @mark.parametrize("backend", ["vllm_worker", "dynamo_worker"])
    def test_topk_capture_rejects_specific_logprob_ids(self, source: str, token_ids: list[int], backend: str) -> None:
        fields = {"logprob_token_ids": token_ids}
        model = _make_top_logprobs_model(
            return_token_id_information=False,
            extra_body=fields if source == "extra_body" else None,
            sampling_overrides=fields if source == "sampling_overrides" else None,
            dynamo_frontend=backend == "dynamo_worker",
        )
        model._external_capture_handler = make_external_capture_handler(backend)
        body = {"messages": [{"role": "user", "content": "hi"}], "top_logprobs": 16}
        if source == "request":
            body.update(fields)
        token = set_token_sink(
            CaptureContext(
                capture_key="r1",
                model_call_id="c1",
                token_sink=None,
                external_staging=True,
                capture_admission=CaptureAdmission(capture_key="r1", model_call_id="c1", mode="text"),
            )
        )
        try:
            with raises(HTTPException) as error:
                model._preprocess_chat_completion_create_params(MagicMock(), body)
        finally:
            reset_token_sink(token)
        assert error.value.status_code == 400
        assert "logprob_token_ids" in error.value.detail

    @mark.parametrize("token_ids", [None, []])
    def test_topk_capture_allows_unset_specific_logprob_ids(self, token_ids: list[int] | None) -> None:
        model = _make_top_logprobs_model(return_token_id_information=False)
        body = {
            "messages": [],
            "logprobs": True,
            "top_logprobs": 16,
            "ng_capture": {"rollout_id": "r1"},
            "logprob_token_ids": token_ids,
        }
        result = model._preprocess_chat_completion_create_params(MagicMock(), body)
        assert result["top_logprobs"] == 16

    def test_specific_logprob_ids_without_capture_are_preserved(self) -> None:
        model = _make_top_logprobs_model(return_token_id_information=False)
        body = {"messages": [], "logprobs": True, "top_logprobs": 16, "logprob_token_ids": [1, 2]}
        result = model._preprocess_chat_completion_create_params(MagicMock(), body)
        assert result["logprob_token_ids"] == [1, 2]

    def test_capture_path_pins_top_logprobs_to_zero(self) -> None:
        """With return_token_id_information=True the server pins top_logprobs=0 regardless
        of the inbound value, so no dataset value can defeat token-id capture."""
        model = _make_top_logprobs_model(return_token_id_information=True)

        # Inbound explicit null — the regression case.
        result = model._preprocess_chat_completion_create_params(
            MagicMock(),
            {"model": "dummy_model", "messages": [{"role": "user", "content": "hi"}], "top_logprobs": None},
        )
        assert result["top_logprobs"] == 0
        assert result["logprobs"] is True
        assert result["return_tokens_as_token_ids"] is True
        assert "return_token_ids" not in result

        # Inbound non-zero value must also be overridden, not inherited.
        result = model._preprocess_chat_completion_create_params(
            MagicMock(),
            {"model": "dummy_model", "messages": [{"role": "user", "content": "hi"}], "top_logprobs": 5},
        )
        assert result["top_logprobs"] == 0

    def test_capture_path_can_request_prompt_and_generation_token_ids(self) -> None:
        model = _make_top_logprobs_model(
            return_token_id_information=True,
            request_prompt_and_generation_token_ids=True,
        )

        result = model._preprocess_chat_completion_create_params(
            MagicMock(),
            {"model": "dummy_model", "messages": [{"role": "user", "content": "hi"}]},
        )

        assert result["return_token_ids"] is True

    def test_capture_path_rejects_multiple_choices(self) -> None:
        model = _make_top_logprobs_model(return_token_id_information=True)

        with raises(ValueError, match="requires n=1"):
            model._preprocess_chat_completion_create_params(
                MagicMock(),
                {
                    "model": "dummy_model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "n": 2,
                },
            )

    def test_noncapture_path_normalizes_null_top_logprobs(self) -> None:
        """Enabled logprobs use an explicit zero count instead of forwarding null."""
        model = _make_top_logprobs_model(return_token_id_information=False)

        result = model._preprocess_chat_completion_create_params(
            MagicMock(),
            {
                "model": "dummy_model",
                "messages": [{"role": "user", "content": "hi"}],
                "logprobs": True,
                "top_logprobs": None,
            },
        )
        assert result["top_logprobs"] == 0

        # A genuine integer value must pass through untouched.
        result = model._preprocess_chat_completion_create_params(
            MagicMock(),
            {
                "model": "dummy_model",
                "messages": [{"role": "user", "content": "hi"}],
                "logprobs": True,
                "top_logprobs": 3,
            },
        )
        assert result["top_logprobs"] == 3

        # An omitted field stays omitted.
        result = model._preprocess_chat_completion_create_params(
            MagicMock(),
            {"model": "dummy_model", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert "top_logprobs" not in result

    def _capture_chat_completion_dict(
        self,
        logprobs: Union[dict, None],
        message_extra: Union[dict, None] = None,
        choice_extra: Union[dict, None] = None,
        response_extra: Union[dict, None] = None,
    ) -> dict:
        message = {"role": "assistant", "content": "hi", "tool_calls": None}
        if message_extra:
            message.update(message_extra)
        choice = {
            "index": 0,
            "finish_reason": "stop",
            "message": message,
            "logprobs": logprobs,
        }
        if choice_extra:
            choice.update(choice_extra)
        response = {
            "id": "chtcmpl",
            "object": "chat.completion",
            "created": FIXED_TIME,
            "model": "dummy_model",
            "choices": [choice],
        }
        if response_extra:
            response.update(response_extra)
        return response

    def test_capture_path_succeeds_with_inbound_null_top_logprobs(self) -> None:
        """End-to-end regression: a request with top_logprobs=null no longer empties capture;
        token ids and logprobs come back populated (and coerced to int)."""
        model = _make_top_logprobs_model(return_token_id_information=True)
        app = model.setup_webserver()

        captured_kwargs: dict[str, Any] = {}

        async def mock_create_chat_completion(**kwargs):
            captured_kwargs.update(kwargs)
            return self._capture_chat_completion_dict(
                logprobs={
                    "content": [
                        {"token": "token_id:123", "logprob": -0.1, "bytes": None, "top_logprobs": []},
                        {"token": "token_id:456", "logprob": -0.2, "bytes": None, "top_logprobs": []},
                    ]
                }
            )

        async def mock_create_tokenize(**kwargs):
            return {"tokens": [10, 20, 30]}

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        mock_client.create_tokenize = AsyncMock(side_effect=mock_create_tokenize)
        model._clients = [mock_client]

        client = TestClient(app)
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "top_logprobs": None},
        )
        assert response.status_code == 200

        # The request forwarded to vLLM had top_logprobs pinned to 0, not the inbound null.
        assert captured_kwargs["top_logprobs"] == 0

        message = response.json()["choices"][0]["message"]
        assert message["generation_token_ids"] == [123, 456]
        assert message["generation_log_probs"] == [-0.1, -0.2]
        assert message["prompt_token_ids"] == [10, 20, 30]

    def test_capture_path_prefers_vllm_response_token_ids(self) -> None:
        model = _make_top_logprobs_model(
            return_token_id_information=True,
            request_prompt_and_generation_token_ids=True,
        )
        app = model.setup_webserver()

        async def mock_create_chat_completion(**kwargs):
            assert kwargs["return_token_ids"] is True
            return self._capture_chat_completion_dict(
                logprobs={
                    "content": [
                        {"token": "token_id:123", "logprob": -0.1, "bytes": None, "top_logprobs": []},
                        {"token": "token_id:456", "logprob": -0.2, "bytes": None, "top_logprobs": []},
                    ]
                },
                choice_extra={"token_ids": [123, 456]},
                response_extra={"prompt_token_ids": [10, 20, 30]},
            )

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        mock_client.create_tokenize = AsyncMock(
            side_effect=AssertionError("create_tokenize must not be called when inline IDs are present")
        )
        model._clients = [mock_client]

        response = TestClient(app).post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

        assert response.status_code == 200
        mock_client.create_tokenize.assert_not_awaited()
        data = response.json()
        message = data["choices"][0]["message"]
        assert message["prompt_token_ids"] == [10, 20, 30]
        assert message["generation_token_ids"] == [123, 456]
        assert message["generation_log_probs"] == [-0.1, -0.2]
        assert "prompt_token_ids" not in data
        assert "token_ids" not in data["choices"][0]

    def test_capture_path_accepts_framework_message_bundle(self) -> None:
        model = _make_top_logprobs_model(return_token_id_information=True)
        app = model.setup_webserver()
        token_bundle = {
            "prompt_token_ids": [10, 20],
            "generation_token_ids": [123],
            "generation_log_probs": [-0.1],
        }

        async def mock_create_chat_completion(**kwargs):
            return self._capture_chat_completion_dict(
                logprobs=None,
                message_extra=token_bundle,
                choice_extra={"token_ids": [123]},
                response_extra={"prompt_token_ids": [10, 20]},
            )

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        mock_client.create_tokenize = AsyncMock(
            side_effect=AssertionError("create_tokenize must not be called for a framework token bundle")
        )
        model._clients = [mock_client]

        response = TestClient(app).post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

        assert response.status_code == 200
        message = response.json()["choices"][0]["message"]
        for field, value in token_bundle.items():
            assert message[field] == value
        mock_client.create_tokenize.assert_not_awaited()

    def test_capture_path_rejects_disagreeing_duplicate_ids(self) -> None:
        model = _make_top_logprobs_model(return_token_id_information=True)
        app = model.setup_webserver()

        async def mock_create_chat_completion(**kwargs):
            return self._capture_chat_completion_dict(
                logprobs=None,
                message_extra={
                    "prompt_token_ids": [10, 20],
                    "generation_token_ids": [123],
                    "generation_log_probs": [-0.1],
                },
                choice_extra={"token_ids": [999]},
                response_extra={"prompt_token_ids": [10, 20]},
            )

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        model._clients = [mock_client]

        with raises(RuntimeError, match="disagrees with vLLM response token IDs"):
            TestClient(app).post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

    def test_capture_path_forwards_prompt_affecting_fields_to_tokenize(self) -> None:
        model = _make_top_logprobs_model(
            return_token_id_information=True,
            extra_body={
                "mm_processor_kwargs": {"fps": 2},
                "required_prefix_token_ids": [1, 2, 3],
            },
        )
        app = model.setup_webserver()

        async def mock_create_chat_completion(**kwargs):
            return self._capture_chat_completion_dict(
                logprobs={
                    "content": [
                        {"token": "token_id:123", "logprob": -0.1, "bytes": None, "top_logprobs": []},
                    ]
                }
            )

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        mock_client.create_tokenize = AsyncMock(return_value={"tokens": [10, 20]})
        model._clients = [mock_client]

        response = TestClient(app).post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

        assert response.status_code == 200
        mock_client.create_tokenize.assert_awaited_once_with(
            model="dummy_model",
            messages=[{"role": "user", "content": "hi"}],
            mm_processor_kwargs={"fps": 2},
            required_prefix_token_ids=[1, 2, 3],
        )

    def test_capture_path_rejects_partial_message_bundle(self) -> None:
        model = _make_top_logprobs_model(return_token_id_information=True)
        app = model.setup_webserver()

        async def mock_create_chat_completion(**kwargs):
            return self._capture_chat_completion_dict(
                logprobs=None,
                message_extra={"prompt_token_ids": [10, 20]},
            )

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        model._clients = [mock_client]

        with raises(RuntimeError, match="partial token metadata"):
            TestClient(app).post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

    def test_capture_path_rejects_mismatched_generation_lengths(self) -> None:
        model = _make_top_logprobs_model(return_token_id_information=True)
        app = model.setup_webserver()

        async def mock_create_chat_completion(**kwargs):
            return self._capture_chat_completion_dict(
                logprobs=None,
                message_extra={
                    "prompt_token_ids": [10, 20],
                    "generation_token_ids": [123, 456],
                    "generation_log_probs": [-0.1],
                },
            )

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        model._clients = [mock_client]

        with raises(RuntimeError, match="mismatched generation token IDs"):
            TestClient(app).post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )

    def test_capture_path_preserves_routed_experts(self) -> None:
        model = _make_top_logprobs_model(return_token_id_information=True)
        app = model.setup_webserver()
        routed_experts = [
            [[0, 1]],
            [[2, 3]],
            [[4, 5]],
        ]

        async def mock_create_chat_completion(**kwargs):
            return self._capture_chat_completion_dict(
                logprobs={
                    "content": [
                        {"token": "token_id:123", "logprob": -0.1, "bytes": None, "top_logprobs": []},
                    ]
                },
                message_extra={"routed_experts": routed_experts},
            )

        async def mock_create_tokenize(**kwargs):
            return {"tokens": [10, 20]}

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        mock_client.create_tokenize = AsyncMock(side_effect=mock_create_tokenize)
        model._clients = [mock_client]

        client = TestClient(app)
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

        assert response.status_code == 200
        message = response.json()["choices"][0]["message"]
        assert message["routed_experts"] == routed_experts

    def test_capture_path_preserves_routed_experts_string_envelope(self) -> None:
        """Training frameworks may ship routes as one opaque string (e.g. NeMo-RL's
        "nrlre1:<dtype>:<SxLxK>:<base64>"); it must pass through unmodified."""
        model = _make_top_logprobs_model(return_token_id_information=True)
        app = model.setup_webserver()
        routed_experts = "nrlre1:int16:3x1x2:AAABAAIAAwAEAAUA"

        async def mock_create_chat_completion(**kwargs):
            return self._capture_chat_completion_dict(
                logprobs={
                    "content": [
                        {"token": "token_id:123", "logprob": -0.1, "bytes": None, "top_logprobs": []},
                    ]
                },
                message_extra={"routed_experts": routed_experts},
            )

        async def mock_create_tokenize(**kwargs):
            return {"tokens": [10, 20]}

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        mock_client.create_tokenize = AsyncMock(side_effect=mock_create_tokenize)
        model._clients = [mock_client]

        client = TestClient(app)
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )

        assert response.status_code == 200
        message = response.json()["choices"][0]["message"]
        assert message["routed_experts"] == routed_experts

    def test_capture_path_raises_when_logprobs_missing(self) -> None:
        """If capture is on but vLLM returns no logprobs, fail loudly with an actionable
        error instead of an opaque TypeError or silently empty training data."""
        model = _make_top_logprobs_model(return_token_id_information=True)
        app = model.setup_webserver()

        async def mock_create_chat_completion(**kwargs):
            return self._capture_chat_completion_dict(logprobs=None)

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        mock_client.create_tokenize = AsyncMock()
        model._clients = [mock_client]

        client = TestClient(app)
        with raises(RuntimeError, match="Cannot extract token ids"):
            client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
        # The tokenize endpoint must not be reached once the contract check fails.
        mock_client.create_tokenize.assert_not_called()


class TestSamplingOverrides:
    """Forcing the sampling params on every request.

    An external harness picks its own temperature and top_p. On-policy RL requires
    generation to match the distribution the policy is optimized under, so the
    server overrides whatever the client sent rather than trusting it.
    """

    @staticmethod
    def _server(overrides: dict[str, object] | None, **kwargs: object) -> VLLMModel:
        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8081,
            base_url="http://api.openai.com/v1",
            api_key="dummy_key",  # pragma: allowlist secret
            model="dummy_model",
            entrypoint="",
            name="",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            sampling_overrides=overrides,
            **kwargs,
        )
        return VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))

    def test_overrides_replace_what_the_client_sent(self) -> None:
        server = self._server({"temperature": 1.0, "top_p": 1.0})
        out = server._preprocess_chat_completion_create_params(
            MagicMock(), {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.2, "top_p": 0.5}
        )
        assert out["temperature"] == 1.0
        assert out["top_p"] == 1.0

    def test_overrides_apply_even_when_the_client_sent_nothing(self) -> None:
        server = self._server({"temperature": 1.0})
        out = server._preprocess_chat_completion_create_params(
            MagicMock(), {"messages": [{"role": "user", "content": "hi"}]}
        )
        assert out["temperature"] == 1.0

    def test_unset_leaves_the_request_alone(self) -> None:
        server = self._server(None)
        out = server._preprocess_chat_completion_create_params(
            MagicMock(), {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.2}
        )
        assert out["temperature"] == 0.2

    def test_overrides_reach_the_completions_api_path(self) -> None:
        """``use_completions_api`` skips chat preprocessing entirely.

        ``chat_completions`` branches into ``_chat_completions_via_completions_api`` before
        ``_preprocess_chat_completion_create_params`` runs, so a pin applied only there would be
        silently inert on the path base-model training uses.
        """
        server = self._server({"temperature": 1.0, "top_p": 1.0, "top_k": -1}, use_completions_api=True)
        out = server._build_completion_body_from_chat_body(
            {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.2, "top_p": 0.5, "top_k": 50},
            "hi",
        )
        assert out["temperature"] == 1.0
        assert out["top_p"] == 1.0
        # No first-class /v1/completions field; the body is forwarded as raw JSON so it still lands.
        assert out["top_k"] == -1

    def test_overrides_win_over_extra_body_on_the_completions_path(self) -> None:
        """``extra_body`` merges under the request body; the pin is applied after both."""
        server = self._server(
            {"temperature": 1.0},
            use_completions_api=True,
            extra_body={"temperature": 0.7, "min_p": 0.05},
        )
        out = server._build_completion_body_from_chat_body({"messages": [], "temperature": 0.2}, "hi")
        assert out["temperature"] == 1.0
        assert out["min_p"] == 0.05

    def test_overrides_reach_the_responses_native_path(self) -> None:
        server = self._server({"temperature": 1.0}, is_responses_native=True)
        body = {"model": "dummy_model", "temperature": 0.2}
        assert server._apply_sampling_overrides(body, api="chat")["temperature"] == 1.0

    def test_pinned_limit_wins_over_a_request_limit_spelled_differently(self) -> None:
        """A ``max_tokens`` pin must not lose to a request's ``max_completion_tokens``, which vLLM reads first."""
        server = self._server({"max_tokens": 100})
        out = server._preprocess_chat_completion_create_params(
            MagicMock(), {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 500}
        )
        assert out["max_tokens"] == 100
        assert "max_completion_tokens" not in out

    def test_null_limit_pins_lift_the_request_limit(self) -> None:
        """Recipes pin every name to null so the engine's remaining-context default replaces the harness's cap."""
        server = self._server({"max_output_tokens": None, "max_tokens": None, "max_completion_tokens": None})
        out = server._preprocess_chat_completion_create_params(
            MagicMock(), {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 262144}
        )
        assert "max_completion_tokens" not in out
        assert "max_tokens" not in out
        # Not a Chat Completions field, and stricter endpoints reject it.
        assert "max_output_tokens" not in out

    def test_a_null_override_removes_the_parameter(self) -> None:
        """A null pin sends no value, so the engine's default replaces the request's and ``extra_body``'s."""
        server = self._server({"temperature": None, "top_k": None, "top_p": 1.0}, extra_body={"top_k": 20})
        out = server._preprocess_chat_completion_create_params(
            MagicMock(), {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.2, "top_p": 0.5}
        )
        assert "temperature" not in out
        assert "top_k" not in out
        assert out["top_p"] == 1.0

    @mark.parametrize("api", ["chat", "completions", "responses"])
    @mark.parametrize("pinned_name", ["max_tokens", "max_completion_tokens", "max_output_tokens"])
    def test_a_null_limit_pin_sends_no_limit_on_any_endpoint(self, api: str, pinned_name: str) -> None:
        """A null limit pin removes the request's limit under every name and sends none, on every endpoint."""
        server = self._server({pinned_name: None})
        body = {"temperature": 0.2, "max_tokens": 500, "max_completion_tokens": 500, "max_output_tokens": 500}
        assert server._apply_sampling_overrides(body, api=api) == {"temperature": 0.2}

    @mark.parametrize("is_responses_native", [False, True])
    def test_a_null_max_tokens_pin_lifts_a_responses_request_limit(self, is_responses_native: bool) -> None:
        """A ``/v1/responses`` request that sets ``max_output_tokens`` reaches the engine with no limit under any name,
        whether the server forwards it to the Chat endpoint or to the Responses endpoint."""
        server = self._server({"max_tokens": None}, is_responses_native=is_responses_native)
        provider = MagicMock(spec=NeMoGymAsyncOpenAI)
        provider.create_chat_completion = AsyncMock(
            return_value={
                "id": "chatcmpl",
                "object": "chat.completion",
                "created": FIXED_TIME,
                "model": "dummy_model",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            }
        )
        provider.create_response = AsyncMock(
            return_value={
                "id": "resp_1",
                "object": "response",
                "created_at": FIXED_TIME,
                "model": "dummy_model",
                "output": [],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            }
        )
        server._clients = [provider]

        response = TestClient(server.setup_webserver()).post(
            "/v1/responses", json={"input": "hi", "max_output_tokens": 500}
        )

        assert response.status_code == 200
        call = provider.create_response if is_responses_native else provider.create_chat_completion
        assert not {"max_tokens", "max_completion_tokens", "max_output_tokens"} & call.await_args.kwargs.keys()

    def test_a_non_null_limit_pin_is_sent_next_to_a_null_one(self) -> None:
        """The first pinned name in ``_OUTPUT_BUDGET_KEYS`` order still decides the limit. Here that name carries 200,
        so every endpoint sends 200 and the null under the other name changes nothing."""
        server = self._server({"temperature": 1.0, "max_tokens": None, "max_completion_tokens": 200})
        sent = [
            server._apply_sampling_overrides({"temperature": 0.2, "max_tokens": 500}, api=api)
            for api in ("chat", "completions", "responses")
        ]
        assert sent == [
            {"temperature": 1.0, "max_completion_tokens": 200},
            {"temperature": 1.0, "max_tokens": 200},
            {"temperature": 1.0, "max_output_tokens": 200},
        ]

    def test_a_null_limit_pin_under_the_first_name_sends_no_limit(self, caplog) -> None:
        """The first pinned name in ``_OUTPUT_BUDGET_KEYS`` order decides the limit also when its value is null:
        no endpoint sends a limit, the 200 under the later name is not sent, and the start-up warning says so."""
        with caplog.at_level(logging.WARNING, logger="nemo_gym.vllm_model"):
            server = self._server({"max_completion_tokens": None, "max_tokens": 200})
        sent = [
            server._apply_sampling_overrides({"max_tokens": 500}, api=api)
            for api in ("chat", "completions", "responses")
        ]
        assert sent == [{}, {}, {}]
        assert "every endpoint sends no limit, because max_completion_tokens is null" in caplog.text

    def test_pinned_limit_reaches_the_responses_native_path_as_max_output_tokens(self) -> None:
        """vLLM's Responses endpoint reads only ``max_output_tokens``, so a Chat-spelled pin is sent under that name."""
        server = self._server({"max_tokens": 100}, is_responses_native=True)
        provider = MagicMock(spec=NeMoGymAsyncOpenAI)
        provider.create_response = AsyncMock(
            return_value={
                "id": "resp_1",
                "object": "response",
                "created_at": FIXED_TIME,
                "model": "dummy_model",
                "output": [],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            }
        )
        server._clients = [provider]

        response = TestClient(server.setup_webserver()).post(
            "/v1/responses", json={"input": "hi", "max_output_tokens": 500}
        )

        assert response.status_code == 200
        sent = provider.create_response.await_args.kwargs
        assert sent["max_output_tokens"] == 100
        assert "max_tokens" not in sent

    def test_pinned_limit_reaches_the_completions_path_as_max_tokens(self) -> None:
        server = self._server({"max_completion_tokens": 100}, use_completions_api=True)
        out = server._build_completion_body_from_chat_body({"messages": [], "max_tokens": 500}, "hi")
        assert out["max_tokens"] == 100
        assert "max_completion_tokens" not in out

    def test_request_limit_wins_over_an_extra_body_limit_spelled_differently(self) -> None:
        """A request capped at 11 must not reach vLLM next to an operator default of 4096, which vLLM would read.

        The Responses-to-Chat conversion spells the request's limit ``max_tokens``, so an operator default spelled
        ``max_completion_tokens`` used to arrive beside it and win.
        """
        server = self._server(None, extra_body={"max_completion_tokens": 4096})
        provider = MagicMock(spec=NeMoGymAsyncOpenAI)
        provider.create_chat_completion = AsyncMock(
            return_value={
                "id": "chatcmpl",
                "object": "chat.completion",
                "created": FIXED_TIME,
                "model": "dummy_model",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            }
        )
        server._clients = [provider]

        response = TestClient(server.setup_webserver()).post(
            "/v1/responses", json={"input": "hi", "max_output_tokens": 11}
        )

        assert response.status_code == 200
        sent = provider.create_chat_completion.await_args.kwargs
        assert sent["max_tokens"] == 11
        assert "max_completion_tokens" not in sent

    def test_extra_body_limit_applies_when_the_request_has_none(self) -> None:
        server = self._server(None, extra_body={"max_completion_tokens": 4096})
        out = server._preprocess_chat_completion_create_params(
            MagicMock(), {"messages": [{"role": "user", "content": "hi"}]}
        )
        assert out["max_completion_tokens"] == 4096

    def test_completions_path_applies_a_chat_spelled_extra_body_limit(self) -> None:
        """``/v1/completions`` ignores ``max_completion_tokens``; renaming keeps the default from falling to 16."""
        server = self._server(None, use_completions_api=True, extra_body={"max_completion_tokens": 1024})
        out = server._build_completion_body_from_chat_body({"messages": []}, "hi")
        assert out["max_tokens"] == 1024
        assert "max_completion_tokens" not in out

    def test_completions_path_keeps_an_extra_body_max_tokens_over_its_chat_spelled_limit(self) -> None:
        """With both names in ``extra_body``, its completions-native ``max_tokens`` wins over the renamed one."""
        server = self._server(
            None, use_completions_api=True, extra_body={"max_tokens": 512, "max_completion_tokens": 1024}
        )
        out = server._build_completion_body_from_chat_body({"messages": []}, "hi")
        assert out["max_tokens"] == 512
        assert "max_completion_tokens" not in out

    @mark.parametrize("limit_name", ["max_tokens", "max_completion_tokens"])
    def test_completions_path_null_request_limit_keeps_the_extra_body_default(self, limit_name: str) -> None:
        """A null request limit is unset, so the operator default still applies instead of vLLM's 16 tokens."""
        server = self._server(None, use_completions_api=True, extra_body={"max_completion_tokens": 1024})
        out = server._build_completion_body_from_chat_body({"messages": [], limit_name: None}, "hi")
        assert out["max_tokens"] == 1024

    def test_completions_path_request_limit_wins_over_the_extra_body_limit(self) -> None:
        """Renaming the default must not overwrite an explicit request cap."""
        server = self._server(None, use_completions_api=True, extra_body={"max_completion_tokens": 1024})
        out = server._build_completion_body_from_chat_body({"messages": [], "max_tokens": 11}, "hi")
        assert out["max_tokens"] == 11

    def test_mismatched_limit_pins_send_one_value_on_every_endpoint(self, caplog) -> None:
        """Pins that give the limit different values under different names send the same value on every endpoint,
        and the server warns at start-up which value that is."""
        with caplog.at_level(logging.WARNING, logger="nemo_gym.vllm_model"):
            server = self._server({"max_tokens": 100, "max_completion_tokens": 200})
        sent = [server._apply_sampling_overrides({}, api=api) for api in ("chat", "completions", "responses")]
        assert sent == [{"max_completion_tokens": 200}, {"max_tokens": 200}, {"max_output_tokens": 200}]
        assert "every endpoint sends max_completion_tokens=200" in caplog.text

    def test_a_null_request_limit_keeps_the_extra_body_default(self) -> None:
        """A request that sends ``max_tokens: null`` sets no limit, so the operator default still applies."""
        server = self._server(None, extra_body={"max_completion_tokens": 4096})
        out = server._preprocess_chat_completion_create_params(
            MagicMock(), {"messages": [{"role": "user", "content": "hi"}], "max_tokens": None}
        )
        assert out["max_completion_tokens"] == 4096

    def test_a_responses_spelled_pin_reaches_the_chat_path_as_max_tokens(self) -> None:
        """vLLM's Chat endpoint ignores ``max_output_tokens``, so a pin under that name must be sent as ``max_tokens``."""
        server = self._server({"max_output_tokens": 100})
        out = server._preprocess_chat_completion_create_params(
            MagicMock(), {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 500}
        )
        assert out["max_tokens"] == 100
        assert "max_output_tokens" not in out

    def test_limit_pins_that_agree_log_no_warning(self, caplog) -> None:
        """Configs pin every name to null; pins with one value are not a mismatch."""
        with caplog.at_level(logging.WARNING, logger="nemo_gym.vllm_model"):
            self._server({"max_output_tokens": None, "max_tokens": None, "max_completion_tokens": None})
        assert "different values under different names" not in caplog.text

    @mark.parametrize("api", ["chat", "completions", "responses"])
    def test_a_null_limit_pin_removes_every_limit_name_and_keeps_the_other_pins(self, api: str) -> None:
        """Other pins still apply, the limit is removed under every name, and the caller's pins are not mutated."""
        pins = {"temperature": 1.0, "max_tokens": None}
        body = {"temperature": 0.2, "max_tokens": 500, "max_completion_tokens": 500, "max_output_tokens": 500}
        assert apply_sampling_overrides(body, sampling_overrides=pins, api=api) == {"temperature": 1.0}
        assert pins == {"temperature": 1.0, "max_tokens": None}

    def test_a_request_limit_beats_an_extra_body_limit_under_either_chat_name(self) -> None:
        """extra_body's limit is a default: it applies only when the request sets no limit of its own."""
        extra_body = {"max_completion_tokens": 64, "temperature": 0.5}
        assert merge_chat_extra_body({"max_tokens": 500}, extra_body=extra_body) == {
            "max_tokens": 500,
            "temperature": 0.5,
        }
        assert merge_chat_extra_body({}, extra_body=extra_body) == extra_body
        # A null request limit sets no limit, so the default still applies.
        assert merge_chat_extra_body({"max_tokens": None}, extra_body=extra_body) == {**extra_body, "max_tokens": None}

    def test_transport_log_records_the_request_the_engine_receives(
        self, monkeypatch: MonkeyPatch, tmp_path, capsys
    ) -> None:
        """The opt-in transport log is the request trace: it records the body after overrides."""
        log_path = tmp_path / "model-io-transport.jsonl"
        monkeypatch.setenv("NEMO_GYM_VLLM_TRANSPORT_LOG", str(log_path))
        server = self._server({"temperature": 1.0, "top_p": 1.0})
        sent: dict[str, Any] = {}

        async def create_chat_completion(**kwargs: Any) -> dict[str, Any]:
            sent.update(kwargs)
            return {
                "id": "chatcmpl",
                "object": "chat.completion",
                "created": FIXED_TIME,
                "model": "dummy_model",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            }

        provider = MagicMock(spec=NeMoGymAsyncOpenAI)
        provider.create_chat_completion = AsyncMock(side_effect=create_chat_completion)
        server._clients = [provider]
        request = NeMoGymResponseCreateParamsNonStreaming(
            input=[NeMoGymEasyInputMessage(type="message", role="user", content="hello")],
            temperature=0.2,
            top_p=0.5,
            metadata={"extra_body": json.dumps({"new_param": "value"})},
        )

        response = TestClient(server.setup_webserver()).post(
            "/v1/responses", json=request.model_dump(exclude_unset=True, mode="json")
        )

        assert response.status_code == 200
        (event,) = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if json.loads(line)["event"] == "transport_request"
        ]
        assert event["request_payload"]["temperature"] == sent["temperature"] == 1.0
        assert event["request_payload"]["top_p"] == sent["top_p"] == 1.0
        assert event["request_payload"]["new_param"] == sent["new_param"] == "value"
        # Nothing is printed per request; the trace exists only when the log is enabled.
        assert capsys.readouterr().out == ""


# ──────────────────────────────────────────────────────────────────────────────
# A training framework's sampling values in the model URL (/ng-sampling/<values|null>)
# ──────────────────────────────────────────────────────────────────────────────


def _sampling_model_server(
    tmp_path, *, sampling_overrides=None, required: bool = True, policy_checkpoint: bool = False
) -> VLLMModel:
    global_config = {
        "observability_enabled": True,
        "model_call_capture_dir": str(tmp_path),
        "policy": {"responses_api_models": {"vllm_model": {}}},
        "model_call_sampling": {"required_model_servers": ["policy"] if required else []},
    }
    if policy_checkpoint:
        global_config["checkpoint"] = {"enabled": True, "control_auth_token": "test"}
    return VLLMModel(
        config=VLLMModelConfig(
            host="127.0.0.1",
            port=0,
            name="policy",
            entrypoint="app.py",
            base_url="http://unused/v1",
            api_key="gym",  # pragma: allowlist secret
            model="served-policy",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            sampling_overrides=sampling_overrides,
            checkpoint={"policy": policy_checkpoint},
        ),
        server_client=MagicMock(spec=ServerClient, global_config_dict=global_config),
    )


def _sampling_provider() -> MagicMock:
    provider = MagicMock()
    provider.create_chat_completion = AsyncMock(
        return_value={
            "id": "chatcmpl-sampling",
            "object": "chat.completion",
            "created": 0,
            "model": "served-policy",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )
    return provider


_SAMPLING_BODIES = {
    "chat/completions": (
        {"messages": [{"role": "user", "content": "task"}], "max_tokens": 1024},
        "max_completion_tokens",
    ),
    "responses": ({"input": [{"role": "user", "content": "task"}], "max_output_tokens": 1024}, "max_output_tokens"),
    # Claude Code's endpoint: Gym serves Anthropic Messages through its own Responses path.
    "messages": ({"messages": [{"role": "user", "content": "task"}], "max_tokens": 1024}, "max_tokens"),
}


@mark.parametrize("dialect", list(_SAMPLING_BODIES))
@mark.parametrize("policy_checkpoint", [False, True])
def test_a_trained_agents_values_reach_the_engine_and_capture_after_admission(tmp_path, dialect, policy_checkpoint):
    server = _sampling_model_server(tmp_path, policy_checkpoint=policy_checkpoint)
    provider = _sampling_provider()
    server._clients = [provider]
    app = server.setup_webserver()
    if policy_checkpoint:
        gate = app.state.nemo_gym_policy_gate
        gate.admit = AsyncMock(wraps=gate.admit)
    capture_path = "/training-token-capture" if policy_checkpoint else ""
    sampling = ModelCallSampling(temperature=0.0, top_p=0.8, max_output_tokens=73)
    body, limit_field = _SAMPLING_BODIES[dialect]

    response = TestClient(app).post(
        f"/ng-rollout/integration-a2{capture_path}/ng-sampling/{encode_model_sampling(sampling)}/v1/{dialect}",
        json=body | {"temperature": 1.0, "top_p": 1.0},
    )

    assert response.status_code == 200, response.text
    if policy_checkpoint:
        gate.admit.assert_awaited_once_with("integration-a2")
    sent = provider.create_chat_completion.await_args.kwargs
    assert (sent["temperature"], sent["top_p"]) == (0.0, 0.8)
    # Exactly one limit reaches the engine; a caller limit left next to the cap would let the larger one win.
    assert [sent[k] for k in ("max_tokens", "max_completion_tokens") if k in sent] == [73]
    # A trained agent's call is not flagged, so a training framework's generation server still checks it.
    assert "_headers" not in sent
    [captured] = CaptureStore(tmp_path).read("integration-a2")
    assert (captured["request"]["temperature"], captured["request"]["top_p"]) == (0.0, 0.8)
    assert captured["request"][limit_field] == 73


def test_a_trained_agents_server_refuses_a_call_that_dropped_its_segment(tmp_path):
    server = _sampling_model_server(tmp_path)
    provider = _sampling_provider()
    server._clients = [provider]

    response = TestClient(server.setup_webserver()).post(
        "/ng-rollout/dropped-a1/v1/responses", json={"input": "task", "temperature": 1.0, "top_p": 1.0}
    )

    assert response.status_code == 422, response.text
    provider.create_chat_completion.assert_not_awaited()
    assert CaptureStore(tmp_path).read("dropped-a1") == []


# A judge on the trained agent's Model Server, or on its own Model Server with or without a pin. A trained agent's
# Model Server cannot pin; see the startup test.
@mark.parametrize("required, sampling_overrides", [(True, None), (False, None), (False, {"top_p": 0.5})])
def test_an_untrained_callers_call_keeps_its_own_sampling_and_is_flagged(tmp_path, required, sampling_overrides):
    server = _sampling_model_server(tmp_path, required=required, sampling_overrides=sampling_overrides)
    provider = _sampling_provider()
    server._clients = [provider]

    response = TestClient(server.setup_webserver()).post(
        "/ng-rollout/judge-a1/ng-sampling/null/v1/responses",
        json={"input": "grade", "temperature": 0.0, "top_p": 0.9},
    )

    assert response.status_code == 200, response.text
    sent = provider.create_chat_completion.await_args.kwargs
    assert sent["temperature"] == 0.0
    assert sent["top_p"] == (sampling_overrides or {"top_p": 0.9})["top_p"]
    # The generation server learns that this call keeps its caller's sampling.
    assert sent["_headers"] == {"x-ng-sampling": "null"}


async def test_a_null_calls_header_reaches_the_wire(monkeypatch):
    """vllm_model hands x-ng-sampling: null to the client (see above); the client must put it on the HTTP request.

    NeMo RL's vLLM skips its train/val check only on that header, so losing it fails every judge call there.
    """

    class Sent(Exception):
        pass

    captured: dict[str, Any] = {}

    async def fake_request(**kwargs: Any) -> None:
        captured.update(kwargs)
        raise Sent

    monkeypatch.setattr("nemo_gym.client.openai_client.request", fake_request)
    client = NeMoGymAsyncOpenAI(api_key="abc", base_url="http://engine/v1", default_headers={"x-default": "1"})
    with raises(Sent):
        await client.create_chat_completion(_headers={"x-ng-sampling": "null"}, model="m", messages=[])
    assert captured["headers"]["x-ng-sampling"] == "null"
    assert captured["headers"]["x-default"] == "1"
    assert captured["headers"]["Authorization"] == "Bearer abc"


def test_a_pinned_server_refuses_a_training_frameworks_values(tmp_path):
    server = _sampling_model_server(tmp_path, required=False, sampling_overrides={"temperature": 1.0})
    provider = _sampling_provider()
    server._clients = [provider]
    app = server.setup_webserver()
    server.setup_exception_middleware(app)
    segment = encode_model_sampling(ModelCallSampling(temperature=0.6, top_p=0.95))

    response = TestClient(app, raise_server_exceptions=False).post(
        f"/ng-sampling/{segment}/v1/responses", json={"input": "task"}
    )

    # A configuration conflict, not a transient failure: 409 ends the rollout instead of retrying it.
    assert response.status_code == 409
    assert "sampling_overrides ['temperature']" in response.text
    provider.create_chat_completion.assert_not_awaited()


def test_a_trained_agents_server_cannot_also_pin_sampling(tmp_path):
    with raises(ValueError, match=r"cannot set sampling_overrides \['temperature'\]"):
        _sampling_model_server(tmp_path, sampling_overrides={"temperature": 1.0, "logprobs": True})


def test_a_trained_agents_server_may_pin_what_the_engine_reports(tmp_path):
    """Score centering pins logprobs and top_logprobs on the policy's server; they do not change sampling."""
    server = _sampling_model_server(tmp_path, sampling_overrides={"logprobs": True, "top_logprobs": 16})
    provider = _sampling_provider()
    server._clients = [provider]
    segment = encode_model_sampling(ModelCallSampling(temperature=0.6, top_p=0.95))

    response = TestClient(server.setup_webserver()).post(
        f"/ng-rollout/trained-a1/ng-sampling/{segment}/v1/responses", json={"input": "task"}
    )

    assert response.status_code == 200, response.text
    sent = provider.create_chat_completion.await_args.kwargs
    assert (sent["temperature"], sent["top_p"]) == (0.6, 0.95)
    assert (sent["logprobs"], sent["top_logprobs"]) == (True, 16)


def _completions_provider() -> MagicMock:
    provider = _sampling_provider()
    provider.create_completion = AsyncMock(
        return_value={
            "id": "cmpl-sampling",
            "object": "text_completion",
            "created": 0,
            "model": "served-policy",
            "choices": [{"index": 0, "text": "done", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )
    return provider


@mark.parametrize("harness_limit, expected", [(1024, 73), (11, 11)])
def test_a_trained_call_on_the_completions_path_sends_the_cap_as_max_tokens(tmp_path, harness_limit, expected):
    """/v1/completions reads only max_tokens; the cap the middleware writes as max_completion_tokens must arrive."""
    server = _sampling_model_server(tmp_path)
    server.config.use_completions_api = True
    provider = _completions_provider()
    server._clients = [provider]
    sampling = ModelCallSampling(temperature=0.0, top_p=0.8, max_output_tokens=73)

    response = TestClient(server.setup_webserver()).post(
        f"/ng-rollout/c-a1/ng-sampling/{encode_model_sampling(sampling)}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "task"}], "max_tokens": harness_limit, "temperature": 1.0},
    )

    assert response.status_code == 200, response.text
    sent = provider.create_completion.await_args.kwargs
    assert (sent["temperature"], sent["top_p"], sent["max_tokens"]) == (0.0, 0.8, expected)
    provider.create_chat_completion.assert_not_awaited()


def test_a_streamed_trained_call_samples_with_the_values(tmp_path):
    server = _sampling_model_server(tmp_path)
    provider = _sampling_provider()
    server._clients = [provider]
    sampling = ModelCallSampling(temperature=0.0, top_p=0.8, max_output_tokens=73)

    response = TestClient(server.setup_webserver()).post(
        f"/ng-rollout/s-a1/ng-sampling/{encode_model_sampling(sampling)}/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "task"}], "stream": True, "temperature": 1.0, "top_p": 1.0},
    )

    assert response.status_code == 200, response.text
    sent = provider.create_chat_completion.await_args.kwargs
    assert (sent["temperature"], sent["top_p"], sent["max_completion_tokens"]) == (0.0, 0.8, 73)
    assert "_headers" not in sent


def test_a_malformed_segment_never_reaches_the_engine(tmp_path):
    server = _sampling_model_server(tmp_path)
    provider = _sampling_provider()
    server._clients = [provider]

    response = TestClient(server.setup_webserver()).post(
        "/ng-rollout/m-a1/ng-sampling/not+valid/v1/responses", json={"input": "task"}
    )

    assert response.status_code == 422
    provider.create_chat_completion.assert_not_awaited()


def test_gym_only_evaluation_sends_the_request_unchanged(tmp_path):
    """Without the model_call_sampling block, a call without a segment passes as before and is not flagged."""
    server = VLLMModel(
        config=VLLMModelConfig(
            host="127.0.0.1",
            port=0,
            name="policy",
            entrypoint="app.py",
            base_url="http://unused/v1",
            api_key="gym",  # pragma: allowlist secret
            model="served-policy",
            return_token_id_information=False,
            uses_reasoning_parser=False,
        ),
        server_client=MagicMock(spec=ServerClient, global_config_dict={}),
    )
    provider = _sampling_provider()
    server._clients = [provider]

    response = TestClient(server.setup_webserver()).post(
        "/ng-rollout/e-a1/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "task"}], "temperature": 0.3, "top_p": 0.4, "max_tokens": 9},
    )

    assert response.status_code == 200, response.text
    sent = provider.create_chat_completion.await_args.kwargs
    assert (sent["temperature"], sent["top_p"], sent["max_tokens"]) == (0.3, 0.4, 9)
    assert "max_completion_tokens" not in sent
    assert "_headers" not in sent


@mark.parametrize("use_completions_api", [False, True])
def test_a_pinned_server_refuses_values_on_every_endpoint(tmp_path, use_completions_api):
    server = _sampling_model_server(tmp_path, required=False, sampling_overrides={"top_p": 0.5})
    server.config.use_completions_api = use_completions_api
    provider = _completions_provider()
    server._clients = [provider]
    app = server.setup_webserver()
    server.setup_exception_middleware(app)
    segment = encode_model_sampling(ModelCallSampling(temperature=0.6, top_p=0.95))

    response = TestClient(app, raise_server_exceptions=False).post(
        f"/ng-sampling/{segment}/v1/chat/completions", json={"messages": [{"role": "user", "content": "task"}]}
    )

    assert response.status_code == 409, response.text
    provider.create_chat_completion.assert_not_awaited()
    provider.create_completion.assert_not_awaited()


def test_a_null_call_on_the_completions_path_carries_no_header(tmp_path):
    """Documents current behavior: x-ng-sampling: null is sent only on /v1/chat/completions."""
    server = _sampling_model_server(tmp_path)
    server.config.use_completions_api = True
    provider = _completions_provider()
    server._clients = [provider]

    response = TestClient(server.setup_webserver()).post(
        "/ng-rollout/j-a1/ng-sampling/null/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "grade"}], "temperature": 0.0},
    )

    assert response.status_code == 200, response.text
    assert "_headers" not in provider.create_completion.await_args.kwargs


class TestEndpointFile:
    def _make_server(self, tmp_path, **overrides) -> VLLMModel:
        params = dict(
            host="0.0.0.0",
            port=8081,
            base_url="http://placeholder:8712/v1",
            api_key="dummy_key",  # pragma: allowlist secret
            model="dummy_model",
            entrypoint="",
            name="safety_judge_model",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            endpoint_file=str(tmp_path / "endpoint.txt"),
        )
        params.update(overrides)
        return VLLMModel(config=VLLMModelConfig(**params), server_client=MagicMock(spec=ServerClient))

    def test_rebound_clients_keep_session_key_headers(self, tmp_path) -> None:
        (tmp_path / "endpoint.txt").write_text("http://new-host:8712/v1\n")
        os.utime(tmp_path / "endpoint.txt", (1000, 1000))
        server = self._make_server(tmp_path, endpoint_check_interval_s=3600.0, session_key_headers=["X-Session-Id"])

        server._maybe_rebind_endpoint()

        assert [client.session_key_headers for client in server._clients] == [["X-Session-Id"]]

    def test_publish_rebinds_clients_and_clears_sessions(self, tmp_path) -> None:
        (tmp_path / "endpoint.txt").write_text("http://new-host:8712/v1\n")
        os.utime(tmp_path / "endpoint.txt", (1000, 1000))
        server = self._make_server(tmp_path, endpoint_check_interval_s=3600.0)
        server._session_id_to_client["session-on-old-host"] = server._clients[0]
        server._bind_session("rollout-on-old-host", server._clients[0])

        server._maybe_rebind_endpoint()

        assert server.config.base_url == ["http://new-host:8712/v1"]
        assert [client.base_url for client in server._clients] == ["http://new-host:8712/v1"]
        # endpoint_file-backed clients are retry-bounded so in-flight calls
        # against a dead host fail fast and re-enter through the rebound
        # client; sessions re-resolve onto the new host.
        assert server._clients[0].max_connection_retries == 8
        assert server._clients[0].max_rate_limit_wait_seconds == 0
        assert not server._session_id_to_client
        assert not server._rollout_session_to_client and not server._endpoint_session_counts
        # Within endpoint_check_interval_s the filesystem is left alone, so a
        # fresh publish is only seen once the window is over.
        (tmp_path / "endpoint.txt").write_text("http://newer-host:8712/v1\n")
        os.utime(tmp_path / "endpoint.txt", (1001, 1001))
        server._maybe_rebind_endpoint()
        assert server.config.base_url == ["http://new-host:8712/v1"]
        server._endpoint_last_check_at = None  # window over: the next call re-checks
        server._maybe_rebind_endpoint()
        assert server.config.base_url == ["http://newer-host:8712/v1"]
        # Static base_url clients without route-around keep unbounded connection retries.
        static = self._make_server(tmp_path, endpoint_file=None)._clients[0]
        assert static.max_connection_retries is None
        assert static.max_rate_limit_wait_seconds == 0

    def test_route_around_bounds_connection_retries_over_a_static_url_list(self, tmp_path) -> None:
        """``route_around_failing_endpoints`` needs bounded clients even without an endpoint file.

        ``_call_endpoint`` counts a connection error against an endpoint only once the client
        raises it, and a client built with ``max_connection_retries=None`` retries a refused
        connection forever, so an unbounded client would never let a dead endpoint reach the
        failure threshold that moves its sessions elsewhere.
        """
        static_urls = ["http://engine-0:8712/v1", "http://engine-1:8712/v1"]
        server = self._make_server(
            tmp_path,
            endpoint_file=None,
            base_url=static_urls,
            route_around_failing_endpoints=True,
            endpoint_connection_retries=3,
        )
        assert [client.max_connection_retries for client in server._clients] == [3, 3]
        # Without route-around or an endpoint file, the same list keeps unbounded retries.
        server = self._make_server(tmp_path, endpoint_file=None, base_url=static_urls)
        assert [client.max_connection_retries for client in server._clients] == [None, None]

    def test_connection_retry_timeout_reaches_every_client(self, tmp_path) -> None:
        static_urls = ["http://engine-0:8712/v1", "http://engine-1:8712/v1"]
        server = self._make_server(tmp_path, endpoint_file=None, base_url=static_urls)
        assert [client.connection_retry_timeout_s for client in server._clients] == [None, None]

        server = self._make_server(
            tmp_path, endpoint_file=None, base_url=static_urls, endpoint_connection_retry_timeout_s=30.0
        )
        assert [client.connection_retry_timeout_s for client in server._clients] == [30.0, 30.0]

        (tmp_path / "endpoint.txt").write_text("http://new-host:8712/v1\n")
        server = self._make_server(tmp_path, endpoint_connection_retry_timeout_s=30.0)
        server._maybe_rebind_endpoint()
        assert [client.connection_retry_timeout_s for client in server._clients] == [30.0]

    async def test_a_dead_engine_fails_the_call_within_the_retry_timeout(
        self, tmp_path, monkeypatch: MonkeyPatch
    ) -> None:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            refused_url = f"http://127.0.0.1:{sock.getsockname()[1]}/v1"
        server = self._make_server(
            tmp_path, endpoint_file=None, base_url=refused_url, endpoint_connection_retry_timeout_s=1.0
        )
        async with ClientSession() as session:
            monkeypatch.setattr(nemo_gym.client.http_client, "get_global_aiohttp_client", lambda: session)
            started = time.monotonic()
            with raises(ClientConnectorError):
                await server._clients[0].create_chat_completion(model="dummy_model", messages=[])
            assert time.monotonic() - started < 1.8

    def test_unpublished_endpoint_grace_lifecycle(self, tmp_path, monkeypatch: MonkeyPatch) -> None:
        endpoint_file = tmp_path / "endpoint.txt"
        server = self._make_server(tmp_path)  # grace defaults to 300s
        now = 1000.0
        monkeypatch.setattr("responses_api_models.vllm_model.app.monotonic", lambda: now)

        server._maybe_rebind_endpoint()  # absent: the clock starts, last known-good client kept
        assert server.config.base_url == ["http://placeholder:8712/v1"]
        now = 1100.0
        endpoint_file.write_text("")  # empty is as unpublished as missing: no clock reset
        os.utime(endpoint_file, (now, now))
        server._maybe_rebind_endpoint()
        now = 1301.0  # past the grace COUNTED FROM 1000, proving the empty write reset nothing
        with raises(RuntimeError, match="no longer published"):
            server._maybe_rebind_endpoint()

        endpoint_file.write_text("http://placeholder:8712/v1\n")  # republish on the SAME host
        now = 1301.5  # within the check window: the publish is not seen yet, the raise stays loud
        # Explicit mtimes keep rapid writes distinct on coarse-resolution filesystems.
        os.utime(endpoint_file, (now, now))
        with raises(RuntimeError, match="no longer published"):
            server._maybe_rebind_endpoint()
        now = 1311.5  # next window: heals with no rebind needed
        server._maybe_rebind_endpoint()
        assert server._endpoint_missing_since is None

        now = 1400.0
        endpoint_file.unlink()
        server._maybe_rebind_endpoint()  # a fresh absence starts a fresh clock
        now = 1650.0
        server._maybe_rebind_endpoint()  # 250s in: within grace, so the republish reset the clock
        now = 1701.0
        with raises(RuntimeError, match="no longer published"):
            server._maybe_rebind_endpoint()


@mark.parametrize(
    ("control_urls", "expected_routes"),
    [
        (
            None,
            {
                "http://worker-0:8000/ng-control/v1/generation-cut": ["call-0"],
                "http://worker-1:8000/ng-control/v1/generation-cut": ["call-1"],
            },
        ),
        (
            ["http://control-0:9000", "http://control-1:9000/"],
            {
                "http://control-0:9000/ng-control/v1/generation-cut": ["call-0"],
                "http://control-1:9000/ng-control/v1/generation-cut": ["call-1"],
            },
        ),
        (["http://control-0:9000"], None),
    ],
    ids=["own-route", "control-url", "misaligned-control-url"],
)
@mark.asyncio
async def test_generation_cut_reaches_each_owning_backend(
    monkeypatch: MonkeyPatch,
    control_urls: list[str] | None,
    expected_routes: dict[str, list[str]] | None,
) -> None:
    with nullcontext() if expected_routes else raises(ValueError, match="one control URL per base_url"):
        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="policy",
            base_url=["http://worker-0:8000/v1", "http://worker-1:8000/v1"],
            generation_cut_control_url=control_urls,
            api_key="dummy_key",  # pragma: allowlist secret
            model="dummy_model",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            uses_interleaved_reasoning=False,
        )
    if expected_routes is None:
        return
    model = VLLMModel(config=config, server_client=MagicMock(spec=ServerClient))
    participant = PolicyModelParticipant(
        server_name="policy",
        cut_requester=generation_cut_requester("t", control_root=model.generation_cut_control_root),
    )
    for index, client in enumerate(model._clients):
        ticket = participant.gate.enter(f"rollout-{index}")
        ticket.backend = client.base_url
        ticket.capture = CaptureContext(
            capture_key=f"rollout-{index}", model_call_id=f"call-{index}", token_sink=None, request_items=[]
        )
    routes: dict[str, list[str]] = {}

    async def fake_request(**kwargs: Any) -> SimpleNamespace:
        worker_inventory = GenerationCutInventory.model_validate(kwargs["json"])
        routes[kwargs["url"]] = [prefix.model_call_id for prefix in worker_inventory.active_prefixes]
        receipt = GenerationCutReceipt(
            checkpoint_id=worker_inventory.checkpoint_id,
            cut_id=f"worker-{worker_inventory.inventory_digest}",
            inventory_digest=worker_inventory.inventory_digest,
            inventory=worker_inventory,
            backend_snapshot_id=f"tq-{worker_inventory.inventory_digest}",
            prefixes=tuple(
                GenerationCutPrefixAck(
                    **prefix.model_dump(mode="json"),
                    disposition="durable_prefix",
                    cut_kind="active_prefix",
                    frozen_buffer_id="buffer-1",
                    staging_keys=(f"prefix-{prefix.ticket_id}",),
                    prefix_token_count=5,
                    prefix_digest="a" * 64,
                    effective_output_limit=128,
                )
                for prefix in worker_inventory.active_prefixes
            ),
        )
        return SimpleNamespace(payload=receipt.model_dump(mode="json"))

    async def fake_raise_for_status(_response: SimpleNamespace) -> None:
        return None

    async def fake_get_response_json(response: SimpleNamespace) -> dict[str, Any]:
        return response.payload

    monkeypatch.setattr("nemo_gym.client.http_client.request", fake_request)
    monkeypatch.setattr("nemo_gym.client.http_client.raise_for_status", fake_raise_for_status)
    monkeypatch.setattr("nemo_gym.client.http_client.get_response_json", fake_get_response_json)

    await participant.close_admission(CheckpointRequest(checkpoint_id="checkpoint-1", deadline_ts=time.time() + 5))

    assert routes == expected_routes
    assert {ticket.cut.disposition for ticket in participant.gate.tickets} == {"durable_prefix"}


class TestPrefixSupply:
    """Supply a verified parent's exact tokens to the engine.

    Re-rendering can tokenize an assistant turn differently from generation.
    A reasoning template can also omit earlier thinking.
    Either case breaks the token chain.
    """

    @staticmethod
    def _server(
        monkeypatch: MonkeyPatch,
        *,
        enabled: bool,
        match_chat_tool_reasoning: bool = False,
        match_hermes_parallel_tool_ids: bool = False,
        **config_overrides: Any,
    ) -> VLLMModel:
        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8081,
            base_url="http://api.openai.com/v1",
            api_key="dummy_key",  # pragma: allowlist secret
            model="dummy_model",
            entrypoint="",
            name="",
            return_token_id_information=enabled,
            uses_reasoning_parser=match_chat_tool_reasoning,
            match_chat_tool_reasoning=match_chat_tool_reasoning,
            match_hermes_parallel_tool_ids=match_hermes_parallel_tool_ids,
            supply_prefix_token_ids=enabled,
            **config_overrides,
        )
        get_global_config_dict_mock = MagicMock(return_value={})
        monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", get_global_config_dict_mock)
        return VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))

    @staticmethod
    def _armed(rollout_id: str, tmp_path) -> CaptureContext:
        return CaptureContext(
            capture_key=rollout_id,
            model_call_id="call-x",
            token_sink=TokenCaptureStore(tmp_path),
            lineage_store=_TEST_LINEAGE,
        )

    def test_requires_token_information_for_generation_proof(self) -> None:
        with raises(ValueError, match="return_token_id_information=true"):
            VLLMModelConfig(
                host="0.0.0.0",
                port=8081,
                base_url="http://api.openai.com/v1",
                api_key="dummy_key",  # pragma: allowlist secret
                model="dummy_model",
                entrypoint="",
                name="",
                return_token_id_information=False,
                uses_reasoning_parser=False,
                supply_prefix_token_ids=True,
            )

    @mark.parametrize(
        ("enabled", "dialect", "extra_body", "expected"),
        [
            (False, "chat", None, False),
            (True, "chat", None, True),
            (True, "chat", "{}", True),
            (True, "chat", '{"seed": 1}', True),
            (True, "chat", '{"messages": []}', True),
            (True, "responses", None, False),
        ],
    )
    def test_reasoning_equivalence_capture_is_opt_in_for_chat(
        self, monkeypatch, tmp_path, enabled, dialect, extra_body, expected
    ) -> None:
        server = self._server(monkeypatch, enabled=False, match_chat_tool_reasoning=enabled)
        context = self._armed("reasoning", tmp_path)
        if dialect == "chat":
            body = NeMoGymChatCompletionCreateParamsNonStreaming(
                messages=[{"role": "user", "content": "Use a tool"}],
                metadata={"extra_body": extra_body} if extra_body is not None else None,
            )
        else:
            body = NeMoGymResponseCreateParamsNonStreaming(input="Use a tool")
        token = set_token_sink(context)
        try:
            server._validate_capture_request(body)
            assert context.match_chat_tool_reasoning is expected
        finally:
            reset_token_sink(token)

    def test_reasoning_equivalence_rejects_message_replacement_by_sampling_overrides(self, monkeypatch):
        with raises(ValueError, match="no messages override"):
            self._server(
                monkeypatch,
                enabled=False,
                match_chat_tool_reasoning=True,
                sampling_overrides={"messages": [{"role": "user", "content": "Replacement"}]},
            )

    @mark.parametrize(
        ("mode", "expected"),
        [("fingerprint", True), ("source_history", False)],
    )
    def test_hermes_parallel_tool_ids_require_fingerprint_parent_resolution(
        self, monkeypatch, tmp_path, mode, expected
    ):
        server = self._server(
            monkeypatch, enabled=False, match_chat_tool_reasoning=True, match_hermes_parallel_tool_ids=True
        )
        context = self._armed("hermes-ids", tmp_path)
        context.parent_resolution_mode = mode
        body = NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[{"role": "user", "content": "Use tools"}],
        )
        token = set_token_sink(context)
        try:
            server._validate_capture_request(body)
            assert context.match_hermes_parallel_tool_ids is expected
        finally:
            reset_token_sink(token)

    def test_rejects_completions_api_prefix_supply(self) -> None:
        with raises(ValueError, match="not supported with use_completions_api=true"):
            VLLMModelConfig(
                host="0.0.0.0",
                port=8081,
                base_url="http://api.openai.com/v1",
                api_key="dummy_key",  # pragma: allowlist secret
                model="dummy_model",
                entrypoint="",
                name="",
                return_token_id_information=True,
                uses_reasoning_parser=False,
                supply_prefix_token_ids=True,
                use_completions_api=True,
            )

    def test_supplies_the_parents_cumulative_tokens(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        server = self._server(monkeypatch, enabled=True)
        first_turn = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        lineage_index().for_rollout("sup-0").record("parent", first_turn, [1, 2, 3, 4], "d")

        token = set_token_sink(self._armed("sup-0", tmp_path))
        try:
            asyncio.run(resolve_parent(first_turn + [{"role": "user", "content": "next"}]))
            out = server._apply_prefix_supply({"messages": first_turn + [{"role": "user", "content": "next"}]})
        finally:
            reset_token_sink(token)

        assert out["required_prefix_token_ids"] == [1, 2, 3, 4]

    def test_off_by_default(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        server = self._server(monkeypatch, enabled=False)
        turn = [{"role": "assistant", "content": "hello"}]
        lineage_index().for_rollout("sup-1").record("parent", turn, [1, 2], "d")

        token = set_token_sink(self._armed("sup-1", tmp_path))
        try:
            asyncio.run(resolve_parent(turn))
            out = server._apply_prefix_supply({"messages": turn})
        finally:
            reset_token_sink(token)

        assert "required_prefix_token_ids" not in out

    def test_uncorrelated_call_is_left_alone(self, monkeypatch: MonkeyPatch) -> None:
        server = self._server(monkeypatch, enabled=True)
        asyncio.run(resolve_parent([{"role": "assistant", "content": "hello"}]))
        out = server._apply_prefix_supply({"messages": [{"role": "assistant", "content": "hello"}]})
        assert "required_prefix_token_ids" not in out

    def test_fingerprint_miss_falls_back_rather_than_supplying_something_wrong(
        self, monkeypatch: MonkeyPatch, tmp_path
    ) -> None:
        """Leave a rewritten history untouched.

        The backend trusts the supplied prefix.
        A wrong prefix would generate from a conversation that the harness never requested.
        """
        server = self._server(monkeypatch, enabled=True)
        lineage_index().for_rollout("sup-2").record("parent", [{"role": "assistant", "content": "hello"}], [1, 2], "d")

        token = set_token_sink(self._armed("sup-2", tmp_path))
        try:
            asyncio.run(resolve_parent([{"role": "assistant", "content": "a summary"}]))
            out = server._apply_prefix_supply({"messages": [{"role": "assistant", "content": "a summary"}]})
        finally:
            reset_token_sink(token)

        assert "required_prefix_token_ids" not in out

    def test_ambiguous_parent_is_not_supplied(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        server = self._server(monkeypatch, enabled=True)
        turn = [{"role": "assistant", "content": "same"}]
        lineage = lineage_index().for_rollout("sup-3")
        lineage.record("a", turn, [1, 2], "da")
        lineage.record("b", turn, [3, 4], "db")

        token = set_token_sink(self._armed("sup-3", tmp_path))
        try:
            asyncio.run(resolve_parent(turn))
            out = server._apply_prefix_supply({"messages": turn})
        finally:
            reset_token_sink(token)

        assert "required_prefix_token_ids" not in out

    def test_a_fork_gets_the_parents_prefix_not_the_previous_calls(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        """Give each branch the verified parent's cumulative tokens.

        A running cursor would include the first branch's generation in the second branch.
        The backend would then generate from a conversation that never happened.
        """
        server = self._server(monkeypatch, enabled=True)
        shared = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "plan"}]
        lineage = lineage_index().for_rollout("sup-4")
        lineage.record("parent", shared, [1, 2, 3], "dp")
        lineage.record(
            "branch-a",
            shared + [{"role": "user", "content": "a"}, {"role": "assistant", "content": "A"}],
            [1, 2, 3, 9, 9],
            "da",
        )

        token = set_token_sink(self._armed("sup-4", tmp_path))
        try:
            asyncio.run(resolve_parent(shared + [{"role": "user", "content": "b"}]))
            out = server._apply_prefix_supply({"messages": shared + [{"role": "user", "content": "b"}]})
        finally:
            reset_token_sink(token)

        assert out["required_prefix_token_ids"] == [1, 2, 3]

    def test_reasoning_stripped_history_still_supplies_the_real_tokens(
        self, monkeypatch: MonkeyPatch, tmp_path
    ) -> None:
        """Restore reasoning tokens omitted from the rendered history.

        A reasoning template can drop earlier thinking from a later prompt.
        The rendered prompt then cannot extend the previous generation.
        The verified parent's recorded tokens restore the chain.
        """
        server = self._server(monkeypatch, enabled=True)
        # The recorded turn included reasoning.
        # The history returned by the harness does not.
        recorded_turn = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "answer"}]
        real_tokens_including_reasoning = [1, 2, 3, 4, 5, 6, 7]
        lineage_index().for_rollout("sup-5").record("parent", recorded_turn, real_tokens_including_reasoning, "d")

        token = set_token_sink(self._armed("sup-5", tmp_path))
        try:
            asyncio.run(resolve_parent(recorded_turn + [{"role": "user", "content": "next"}]))
            out = server._apply_prefix_supply({"messages": recorded_turn + [{"role": "user", "content": "next"}]})
        finally:
            reset_token_sink(token)

        assert out["required_prefix_token_ids"] == real_tokens_including_reasoning


class TestPrefixSupplyAccounting:
    """Distinguish requested prefixes from prefixes proven to be applied.

    Contiguous chains do not prove that supply fired.
    ``prefix_requested`` records intent only.
    ``prefix_supplied`` records generation-time proof.
    A lock protects the diagnostic counters.
    """

    def test_supplied_call_is_only_requested_until_generation_proves_it(
        self, monkeypatch: MonkeyPatch, tmp_path
    ) -> None:
        server = TestPrefixSupply._server(monkeypatch, enabled=True)
        turn = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
        lineage_index().for_rollout("acct-0").record("parent", turn, [1, 2, 3], "d")

        ctx = CaptureContext(
            capture_key="acct-0",
            model_call_id="c",
            token_sink=TokenCaptureStore(tmp_path),
            lineage_store=_TEST_LINEAGE,
        )
        token = set_token_sink(ctx)
        try:
            asyncio.run(resolve_parent(turn + [{"role": "user", "content": "next"}]))
            out = server._apply_prefix_supply({"messages": turn + [{"role": "user", "content": "next"}]})
        finally:
            reset_token_sink(token)

        assert out["required_prefix_token_ids"] == [1, 2, 3]
        assert ctx.prefix_requested is True
        assert ctx.prefix_supplied is False
        # A resolved parent makes this call eligible.
        # Generation proof has not landed yet.
        assert server._prefix_supply_counts == [0, 1, 1]

    def test_fallback_counts_in_total_but_not_as_eligible(self, monkeypatch: MonkeyPatch, tmp_path) -> None:
        server = TestPrefixSupply._server(monkeypatch, enabled=True)
        lineage_index().for_rollout("acct-1").record("parent", [{"role": "assistant", "content": "a"}], [1, 2], "d")

        ctx = CaptureContext(
            capture_key="acct-1",
            model_call_id="c",
            token_sink=TokenCaptureStore(tmp_path),
            lineage_store=_TEST_LINEAGE,
        )
        token = set_token_sink(ctx)
        try:
            # A rewritten history has no unique verified parent.
            # Prefix supply must decline.
            asyncio.run(resolve_parent([{"role": "assistant", "content": "rewritten"}]))
            out = server._apply_prefix_supply({"messages": [{"role": "assistant", "content": "rewritten"}]})
        finally:
            reset_token_sink(token)

        assert "required_prefix_token_ids" not in out
        assert ctx.prefix_supplied is False
        # A call without a resolved parent is not eligible.
        assert server._prefix_supply_counts == [0, 0, 1]


class TestPrefixSupplyReachesTokenize:
    """Require generation-time proof for supplied prefixes.

    The generation request carries ``required_prefix_token_ids``.
    A supplied request skips the separate tokenize call.
    The generation response must return the actual ``prompt_token_ids``.
    Those token IDs prove whether the backend applied the requested prefix.
    """

    @staticmethod
    def _model() -> VLLMModel:
        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="vllm_model",
            base_url="http://localhost:9999/v1",
            api_key="dummy_key",  # pragma: allowlist secret
            model="dummy_model",
            return_token_id_information=True,
            uses_reasoning_parser=False,
            uses_interleaved_reasoning=False,
            supply_prefix_token_ids=True,
        )
        return VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))

    def test_supplied_prefix_uses_generation_prompt_proof(self, tmp_path) -> None:
        model = self._model()
        app = model.setup_webserver()

        turn = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        lineage_index().for_rollout("tok-0").record("parent", turn, [11, 12, 13], "d")

        chat_kwargs: dict[str, Any] = {}
        tokenize_kwargs: dict[str, Any] = {}

        async def mock_create_chat_completion(**kwargs):
            chat_kwargs.update(kwargs)
            return {
                "id": "c",
                "object": "chat.completion",
                "created": 0,
                "model": "dummy_model",
                "prompt_token_ids": [11, 12, 13, 77],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "token_ids": [77],
                        "message": {"role": "assistant", "content": "ok"},
                        "logprobs": {
                            "content": [{"token": "token_id:77", "logprob": -0.5, "bytes": None, "top_logprobs": []}]
                        },
                    }
                ],
            }

        async def mock_create_tokenize(**kwargs):
            tokenize_kwargs.update(kwargs)
            return {"tokens": [11, 12, 13, 77]}

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        mock_client.create_tokenize = AsyncMock(side_effect=mock_create_tokenize)
        model._clients = [mock_client]

        sink = set_token_sink(
            CaptureContext(
                capture_key="tok-0",
                model_call_id="call-y",
                token_sink=TokenCaptureStore(tmp_path),
                lineage_store=_TEST_LINEAGE,
            )
        )
        try:
            client = TestClient(app)
            response = client.post(
                "/v1/chat/completions",
                json={"messages": turn + [{"role": "user", "content": "next"}]},
            )
        finally:
            reset_token_sink(sink)

        assert response.status_code == 200
        assert chat_kwargs["required_prefix_token_ids"] == [11, 12, 13]
        assert tokenize_kwargs == {}
        assert mock_client.create_tokenize.await_count == 0

    def _supply_and_return_prompt(
        self, tmp_path, prompt_tokens: list[int] | None, rollout: str
    ) -> tuple[CaptureContext, RuntimeError | None]:
        """Run one supplied call against an engine that returns ``prompt_tokens``."""
        model = self._model()
        app = model.setup_webserver()

        turn = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        lineage_index().for_rollout(rollout).record("parent", turn, [11, 12, 13], "d")

        async def mock_create_chat_completion(**kwargs):
            return {
                "id": "c",
                "object": "chat.completion",
                "created": 0,
                "model": "dummy_model",
                "prompt_token_ids": prompt_tokens,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "token_ids": [77],
                        "message": {"role": "assistant", "content": "ok"},
                        "logprobs": {
                            "content": [{"token": "token_id:77", "logprob": -0.5, "bytes": None, "top_logprobs": []}]
                        },
                    }
                ],
            }

        async def mock_create_tokenize(**kwargs):
            return {"tokens": prompt_tokens}

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        mock_client.create_tokenize = AsyncMock(side_effect=mock_create_tokenize)
        model._clients = [mock_client]

        context = CaptureContext(
            capture_key=rollout,
            model_call_id="call-v",
            token_sink=TokenCaptureStore(tmp_path),
            lineage_store=_TEST_LINEAGE,
        )
        sink = set_token_sink(context)
        error = None
        try:
            response = TestClient(app).post(
                "/v1/chat/completions",
                json={"messages": turn + [{"role": "user", "content": "next"}]},
            )
        except RuntimeError as caught:
            error = caught
            response = None
        finally:
            reset_token_sink(sink)
        if response is not None:
            assert response.status_code == 200
        return context, error

    def test_a_backend_that_ignores_the_prefix_is_recorded_as_not_supplied(self, tmp_path, caplog) -> None:
        """Treat a requested prefix as intent until the generation response proves application.

        A backend can ignore an unsupported request field and answer normally.
        Only generation-time prompt_token_ids can detect that behavior.
        """
        with caplog.at_level(logging.ERROR):
            context, error = self._supply_and_return_prompt(tmp_path, [900, 901, 77], "ver-ignored")
        assert error is not None
        assert context.prefix_supplied is False
        assert "do not start with required_prefix_token_ids" in str(error)

    def test_a_backend_that_applies_the_prefix_is_recorded_as_supplied(self, tmp_path) -> None:
        """Record supply when generation-time prompt_token_ids start with the requested prefix."""
        context, error = self._supply_and_return_prompt(tmp_path, [11, 12, 13, 77], "ver-applied")
        assert error is None
        assert context.prefix_supplied is True

    def test_a_backend_without_generation_prompt_proof_fails_closed(self, tmp_path) -> None:
        context, error = self._supply_and_return_prompt(tmp_path, None, "ver-unproved")
        assert error is not None
        assert "did not include prompt_token_ids" in str(error)
        assert context.prefix_supplied is False

    def test_tokenize_body_omits_the_prefix_when_supply_did_not_fire(self, tmp_path) -> None:
        """Omit the prefix when no verified parent was resolved."""
        model = self._model()
        app = model.setup_webserver()

        tokenize_kwargs: dict[str, Any] = {}

        async def mock_create_chat_completion(**kwargs):
            return {
                "id": "c",
                "object": "chat.completion",
                "created": 0,
                "model": "dummy_model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                        "logprobs": {
                            "content": [{"token": "token_id:77", "logprob": -0.5, "bytes": None, "top_logprobs": []}]
                        },
                    }
                ],
            }

        async def mock_create_tokenize(**kwargs):
            tokenize_kwargs.update(kwargs)
            return {"tokens": [5]}

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        mock_client.create_tokenize = AsyncMock(side_effect=mock_create_tokenize)
        model._clients = [mock_client]

        sink = set_token_sink(
            CaptureContext(
                capture_key="tok-unknown",
                model_call_id="call-z",
                token_sink=TokenCaptureStore(tmp_path),
                lineage_store=_TEST_LINEAGE,
            )
        )
        try:
            client = TestClient(app)
            response = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        finally:
            reset_token_sink(sink)

        assert response.status_code == 200
        assert "required_prefix_token_ids" not in tokenize_kwargs


class TestPrefixSupplyUsesTheRequestAsReceived:
    """Resolve the parent before request conversion or preprocessing.

    Responses-to-Chat conversion and preprocessing can reshape the request body.
    The lineage index records the request as received.
    Resolving from the reshaped body could miss a verified parent.
    """

    def test_supply_does_not_fire_without_a_resolved_parent(self, monkeypatch, tmp_path):
        server = TestPrefixSupply._server(monkeypatch, enabled=True)
        turn = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        lineage_index().for_rollout("sup-x").record("parent", turn, [1, 2, 3], "d")

        token = set_token_sink(TestPrefixSupply._armed("sup-x", tmp_path))
        try:
            # No parent resolution proved that this request continues another call.
            out = server._apply_prefix_supply({"messages": turn})
        finally:
            reset_token_sink(token)

        assert "required_prefix_token_ids" not in out

    def test_a_body_reshaped_after_resolution_still_supplies(self, monkeypatch, tmp_path):
        """Preserve a verified parent decision across later request reshaping."""
        server = TestPrefixSupply._server(monkeypatch, enabled=True)
        original = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        lineage_index().for_rollout("sup-y").record("parent", original, [7, 8, 9], "d")

        token = set_token_sink(TestPrefixSupply._armed("sup-y", tmp_path))
        try:
            asyncio.run(resolve_parent(original))
            # Conversion reshaped the messages before prefix supply ran.
            out = server._apply_prefix_supply(
                {"messages": [{"role": "user", "content": "reshaped beyond recognition"}]}
            )
        finally:
            reset_token_sink(token)

        assert out["required_prefix_token_ids"] == [7, 8, 9]


class TestGenerationProofAcceptsBundleShape:
    """Read generation-time prompt tokens from every supported response shape.

    A backend can return prompt token IDs in a message-level bundle or a top-level transport field.
    Prefix verification uses the same priority order as token capture.
    """

    def test_a_backend_returning_a_message_bundle_passes_verification(self, tmp_path) -> None:
        model = TestPrefixSupplyReachesTokenize._model()
        app = model.setup_webserver()

        turn = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        lineage_index().for_rollout("bundle-0").record("parent", turn, [11, 12, 13], "d")

        async def mock_create_chat_completion(**kwargs):
            return {
                "id": "c",
                "object": "chat.completion",
                "created": 0,
                "model": "dummy_model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "ok",
                            "prompt_token_ids": [11, 12, 13, 77],
                            "generation_token_ids": [77],
                            "generation_log_probs": [-0.5],
                        },
                    }
                ],
            }

        mock_client = MagicMock(spec=NeMoGymAsyncOpenAI)
        mock_client.create_chat_completion = AsyncMock(side_effect=mock_create_chat_completion)
        mock_client.create_tokenize = AsyncMock()
        model._clients = [mock_client]

        context = CaptureContext(
            capture_key="bundle-0",
            model_call_id="call-b",
            token_sink=TokenCaptureStore(tmp_path),
            lineage_store=_TEST_LINEAGE,
        )
        sink = set_token_sink(context)
        try:
            response = TestClient(app).post(
                "/v1/chat/completions",
                json={"messages": turn + [{"role": "user", "content": "next"}]},
            )
        finally:
            reset_token_sink(sink)

        assert response.status_code == 200
        assert context.prefix_supplied is True
        assert mock_client.create_tokenize.await_count == 0

    def _verify(self, tmp_path, response: dict) -> CaptureContext:
        model = TestPrefixSupplyReachesTokenize._model()
        context = CaptureContext(
            capture_key="bundle-1",
            model_call_id="call-b",
            token_sink=TokenCaptureStore(tmp_path),
            lineage_store=_TEST_LINEAGE,
        )
        context.prefix_requested = True
        token = set_token_sink(context)
        try:
            result = model._verify_generation_prefix({"required_prefix_token_ids": [11, 12, 13]}, response)
        finally:
            reset_token_sink(token)
        assert result is None  # The proof has no consumer; the function returns nothing.
        return context

    def test_message_level_prompt_token_ids_outrank_top_level(self, tmp_path) -> None:
        context = self._verify(
            tmp_path,
            {
                "prompt_token_ids": [900, 901],
                "choices": [{"index": 0, "message": {"role": "assistant", "prompt_token_ids": [11, 12, 13, 77]}}],
            },
        )
        assert context.prefix_supplied is True

    def test_top_level_prompt_token_ids_remain_a_valid_source(self, tmp_path) -> None:
        context = self._verify(
            tmp_path,
            {
                "prompt_token_ids": [11, 12, 13, 77],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
            },
        )
        assert context.prefix_supplied is True


class TestPrefixSupplyRejectsResponsesNative:
    def test_rejected_at_construction(self) -> None:
        with raises(ValueError, match="not supported with is_responses_native=true"):
            VLLMModelConfig(
                host="0.0.0.0",
                port=8081,
                base_url="http://api.openai.com/v1",
                api_key="dummy_key",  # pragma: allowlist secret
                model="dummy_model",
                entrypoint="",
                name="",
                return_token_id_information=True,
                uses_reasoning_parser=False,
                supply_prefix_token_ids=True,
                is_responses_native=True,
            )


# ──────────────────────────────────────────────────────────────────────────────
# Responses request fields with no Chat Completions representation
# ──────────────────────────────────────────────────────────────────────────────


class TestUnrepresentableRequestFields:
    """``drop_unrepresentable_request_fields`` decides what the server does with a Responses
    request field that the Chat Completions conversion cannot express.

    ``include`` stands for the whole group here: it names extra fields the provider is asked to
    report on the response object, so it changes nothing about what the model generates.
    """

    BODY = {"input": "hi", "include": ["reasoning.encrypted_content"]}

    @staticmethod
    def _client(
        monkeypatch: MonkeyPatch, *, drop: bool, inline_tool_output_images: bool = False
    ) -> tuple[TestClient, dict[str, Any]]:
        """A test client for a model server, plus the dict that records the converted chat params."""
        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="vllm_model",
            base_url="http://localhost:9999/v1",
            api_key="dummy_key",  # pragma: allowlist secret
            model="dummy-model",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            drop_unrepresentable_request_fields=drop,
            inline_tool_output_images=inline_tool_output_images,
        )
        server = VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))
        captured: dict[str, Any] = {}

        async def _capture(self, request, create_params):
            captured["value"] = create_params
            return NeMoGymChatCompletion(
                id="chatcmpl-123",
                choices=[
                    NeMoGymChoice(
                        index=0,
                        finish_reason="stop",
                        message=NeMoGymChatCompletionMessage(role="assistant", content="hello"),
                    )
                ],
                created=FIXED_TIME,
                model="dummy-model",
                object="chat.completion",
            )

        monkeypatch.setattr(VLLMModel, "chat_completions", _capture)
        return TestClient(server.setup_webserver()), captured

    def test_refused_by_default(self, monkeypatch: MonkeyPatch) -> None:
        client, _ = self._client(monkeypatch, drop=False)

        with raises(NotImplementedError, match="include"):
            client.post("/v1/responses", json=self.BODY)

    def test_dropped_when_configured(self, monkeypatch: MonkeyPatch) -> None:
        client, captured = self._client(monkeypatch, drop=True)

        assert client.post("/v1/responses", json=self.BODY).status_code == 200
        assert "include" not in captured["value"].model_dump(exclude_unset=True)
        assert captured["value"].messages == [{"content": [{"text": "hi", "type": "text"}], "role": "user"}]

    def test_dropped_on_the_streaming_path_too(self, monkeypatch: MonkeyPatch) -> None:
        # Codex always sends `stream: true`; the streaming dispatch sanitizes the body and then
        # runs the same conversion, so the switch applies there as well.
        client, captured = self._client(monkeypatch, drop=True)

        response = client.post("/v1/responses", json={**self.BODY, "stream": True})

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert "event: response.completed" in response.text
        assert "include" not in captured["value"].model_dump(exclude_unset=True)

    IMAGE_OUTPUT_BODY = {
        "input": [
            {"type": "function_call", "call_id": "c1", "name": "view_image", "arguments": '{"path":"a.png"}'},
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [{"type": "input_image", "image_url": "data:image/png;base64,YWJj"}],
            },
        ]
    }

    @mark.parametrize("stream", [False, True])
    @mark.parametrize(
        ("drop", "inline_tool_output_images", "expected_part"),
        [
            (True, False, {"type": "text", "text": "[image omitted from tool output]"}),
            (False, True, {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj", "detail": "auto"}}),
            (True, True, {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj", "detail": "auto"}}),
        ],
        ids=["placeholder", "image", "image_wins_over_placeholder"],
    )
    def test_tool_output_image(
        self, monkeypatch: MonkeyPatch, stream: bool, drop: bool, inline_tool_output_images: bool, expected_part: dict
    ) -> None:
        # `inline_tool_output_images` passes Codex's `view_image` output to the backend as an image part
        # of the tool message; without it the image becomes the placeholder.
        client, captured = self._client(monkeypatch, drop=drop, inline_tool_output_images=inline_tool_output_images)

        assert client.post("/v1/responses", json={**self.IMAGE_OUTPUT_BODY, "stream": stream}).status_code == 200
        assert captured["value"].messages[-1] == {"role": "tool", "tool_call_id": "c1", "content": [expected_part]}


class TestPreserveEnvelopeIdFollowsCaptureContext:
    """The served envelope id is kept per request, not per server."""

    def test_uncaptured_request_on_external_staging_server_mints_resp_id(self) -> None:
        model = TestPrefixSupplyReachesTokenize._model()
        model._external_capture_handler = VLLMWorkerCaptureHandler()

        assert model._preserve_envelope_id() is False

        captured = CaptureContext(
            capture_key="env-0",
            model_call_id="call-a",
            token_sink=None,
            lineage_store=_TEST_LINEAGE,
            external_staging=True,
        )
        token = set_token_sink(captured)
        try:
            assert model._preserve_envelope_id() is True
        finally:
            reset_token_sink(token)

        local = CaptureContext(
            capture_key="env-0",
            model_call_id="call-b",
            token_sink=None,
            lineage_store=_TEST_LINEAGE,
            external_staging=False,
        )
        token = set_token_sink(local)
        try:
            assert model._preserve_envelope_id() is False
        finally:
            reset_token_sink(token)


class TestFoldNonleadingSystemMessages:
    @staticmethod
    def _model(**overrides: Any) -> VLLMModel:
        config = VLLMModelConfig(
            host="0.0.0.0",
            port=8080,
            entrypoint="",
            name="vllm_model",
            base_url="http://localhost:9999/v1",
            api_key="dummy_key",  # pragma: allowlist secret
            model="dummy-model",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            **overrides,
        )
        return VLLMModel(config=config, server_client=MagicMock(spec=ServerClient))

    @staticmethod
    def _messages() -> list[dict[str, Any]]:
        # The Responses conversion merges `instructions` and the leading system/developer messages into one system
        # message; a harness adds the later ones after a tool turn.
        return [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Fix the bug."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "developer", "content": "Prefer small diffs."},
            {"role": "system", "content": "Background task finished."},
        ]

    def test_leading_system_block_kept_later_system_becomes_user(self) -> None:
        messages = fold_nonleading_system_messages(self._messages())

        assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "user", "user"]
        assert messages[-1]["content"] == "Background task finished."  # only the role changes

    def test_without_leading_system_every_system_message_is_folded(self) -> None:
        messages = [{"role": "user", "content": "hi"}, {"role": "system", "content": "note"}]
        assert [m["role"] for m in fold_nonleading_system_messages(messages)] == ["user", "user"]

    def test_leading_system_and_developer_messages_are_kept(self) -> None:
        # A Chat Completions request is not converted, so it can reach the fold with several leading messages.
        messages = [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "developer", "content": "Prefer small diffs."},
            {"role": "user", "content": "Fix the bug."},
        ]
        assert [m["role"] for m in fold_nonleading_system_messages(messages)] == ["system", "developer", "user"]

    def test_preprocess_applies_fold_only_when_enabled(self) -> None:
        default = self._model()._preprocess_chat_completion_create_params(MagicMock(), {"messages": self._messages()})
        assert [m["role"] for m in default["messages"]][-1] == "system"

        folded = self._model(fold_nonleading_system_messages=True)._preprocess_chat_completion_create_params(
            MagicMock(), {"messages": self._messages()}
        )
        assert [m["role"] for m in folded["messages"]] == ["system", "user", "assistant", "tool", "user", "user"]

    def test_fold_runs_after_developer_to_system_replacement(self) -> None:
        model = self._model(fold_nonleading_system_messages=True, replace_developer_role_with_system=True)
        result = model._preprocess_chat_completion_create_params(MagicMock(), {"messages": self._messages()})
        assert [m["role"] for m in result["messages"]] == ["system", "user", "assistant", "tool", "user", "user"]

    def test_responses_native_rejects_fold(self) -> None:
        with raises(ValueError, match="fold_nonleading_system_messages applies to the Chat Completions conversion"):
            self._model(fold_nonleading_system_messages=True, is_responses_native=True)


def _control_url_config(**overrides: Any) -> VLLMModelConfig:
    return VLLMModelConfig(
        **{
            "host": "0.0.0.0",
            "port": 8080,
            "entrypoint": "",
            "name": "policy",
            "base_url": ["http://worker-0:8000/v1"],
            "generation_cut_control_url": ["http://control-0:9000"],
            "api_key": "dummy_key",  # pragma: allowlist secret
            "model": "dummy_model",
            "return_token_id_information": False,
            "uses_reasoning_parser": False,
            "uses_interleaved_reasoning": False,
        }
        | overrides
    )


def test_generation_cut_control_urls_are_refused_with_an_endpoint_file() -> None:
    # The endpoint file moves the backends to base URLs that no control URL is listed for.
    with raises(ValueError, match="cannot be used with endpoint_file"):
        _control_url_config(endpoint_file="/tmp/endpoint")


def test_a_backend_without_a_control_url_fails_its_cut_instead_of_guessing_a_root() -> None:
    model = VLLMModel(config=_control_url_config(), server_client=MagicMock(spec=ServerClient))

    assert model.generation_cut_control_root("http://worker-0:8000/v1") == "http://control-0:9000"
    with raises(ValueError, match="no generation_cut_control_url is configured for backend http://worker-9:8000/v1"):
        model.generation_cut_control_root("http://worker-9:8000/v1")


# ──────────────────────────────────────────────────────────────────────────────
# Codex CLI requests on the chat-backed Responses path
# ──────────────────────────────────────────────────────────────────────────────


# Codex's tools for subagents, which a chat engine is offered as `collaboration__<name>`.
COLLABORATION_TOOLS = {
    "type": "namespace",
    "name": "collaboration",
    "description": "Tools for spawning and managing subagents.",
    "tools": [
        {
            "type": "function",
            "name": name,
            "description": "Manage a subagent.",
            "strict": False,
            "parameters": {"type": "object", "properties": {}},
        }
        for name in ("spawn_agent", "wait_agent")
    ],
}


class TestCodexRequests:
    """Options that let the chat-backed Responses path serve the Codex CLI's requests as sent."""

    REASONING_TEXT = "Look at the failing test before editing."
    SHELL_TOOL = {
        "type": "function",
        "name": "shell_command",
        "description": "Run a shell command.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        "strict": False,
    }
    APPLY_PATCH_TOOL = {
        "type": "custom",
        "name": "apply_patch",
        "description": "Use the `apply_patch` tool to edit files.",
        "format": {"type": "grammar", "syntax": "lark", "definition": "start: begin_patch hunk+ end_patch"},
    }
    # What a Codex deployment against a chat backend turns on for its request fields.
    CODEX_FIELDS = {"drop_unrepresentable_request_fields": True, "forward_unvalidated_reasoning_effort": True}

    @staticmethod
    def _server(**overrides: Any) -> tuple[VLLMModel, MagicMock]:
        settings = dict(
            host="0.0.0.0",
            port=8081,
            base_url="http://vllm.test/v1",
            api_key="dummy_key",  # pragma: allowlist secret
            model="served-model",
            entrypoint="",
            name="policy",
            return_token_id_information=False,
            uses_reasoning_parser=True,
            reasoning_field="both",
        )
        config = VLLMModelConfig(**{**settings, **overrides})
        server = VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))
        client = MagicMock(spec=NeMoGymAsyncOpenAI)
        server._clients = [client]
        return server, client

    @staticmethod
    def _completion(message: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": FIXED_TIME,
            "model": "served-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16},
        }

    @classmethod
    def _codex_body(cls, input_items: list[dict[str, Any]]) -> dict[str, Any]:
        """A streaming request shaped like the ones the Codex CLI sends, effort max and reasoning context on."""
        return {
            "model": "codex-model",
            "instructions": "You are Codex.",
            "input": input_items,
            "tools": [cls.SHELL_TOOL, cls.APPLY_PATCH_TOOL],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "reasoning": {"effort": "max", "summary": "auto", "context": "all_turns"},
            "store": False,
            "stream": True,
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": "019a-thread",
            "text": {"verbosity": "low"},
            "client_metadata": {"x-codex-turn": "1"},
        }

    @staticmethod
    def _events(text: str) -> list[dict[str, Any]]:
        return [json.loads(line[len("data: ") :]) for line in text.splitlines() if line.startswith("data: ")]

    USER = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "fix the test"}]}

    def test_forward_unvalidated_reasoning_effort_requires_the_chat_path(self) -> None:
        with raises(ValueError, match="requires is_responses_native=false"):
            self._server(forward_unvalidated_reasoning_effort=True, is_responses_native=True)
        # /v1/completions has no reasoning_effort, so the forwarded effort would be dropped silently.
        with raises(ValueError, match="requires use_completions_api=false"):
            self._server(forward_unvalidated_reasoning_effort=True, use_completions_api=True)
        default, _ = self._server()
        assert not default.config.forward_unvalidated_reasoning_effort

    def test_codex_turns_convert_to_the_expected_chat_requests(self) -> None:
        server, client = self._server(**self.CODEX_FIELDS, drop_custom_tools=True)
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "shell_command", "arguments": '{"command":"ls"}'},
        }
        client.create_chat_completion = AsyncMock(
            return_value=self._completion(
                {"role": "assistant", "content": None, "reasoning": self.REASONING_TEXT, "tool_calls": [call]}
            )
        )
        app = server.setup_webserver()

        first = TestClient(app).post("/v1/responses", json=self._codex_body([self.USER]))

        assert first.status_code == 200
        events = self._events(first.text)
        assert [event["type"] for event in events] == [
            "response.created",
            "response.output_item.done",
            "response.output_item.done",
            "response.completed",
        ]
        reasoning_item, call_item = (event["item"] for event in events[1:3])
        assert reasoning_item["type"] == "reasoning"
        assert reasoning_item["summary"] == [{"type": "summary_text", "text": self.REASONING_TEXT}]
        assert reasoning_item["encrypted_content"] is None
        assert call_item["type"] == "function_call"
        expected_request = {
            "model": "served-model",
            "messages": [
                {"role": "system", "content": "You are Codex."},
                {"role": "user", "content": [{"type": "text", "text": "fix the test"}]},
            ],
            # The custom apply_patch tool is dropped by drop_custom_tools.
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "shell_command",
                        "description": "Run a shell command.",
                        "parameters": self.SHELL_TOOL["parameters"],
                    },
                }
            ],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "reasoning_effort": "max",
            "store": False,
            "prompt_cache_key": "019a-thread",
            "verbosity": "low",
        }
        assert client.create_chat_completion.await_args.kwargs == expected_request

        # Codex replays the reasoning item it received (summary only) with the call and its output.
        # The reasoning reaches the engine on the assistant turn that made the call.
        output = {"type": "function_call_output", "call_id": "call_1", "output": "a.py"}
        client.create_chat_completion = AsyncMock(
            return_value=self._completion({"role": "assistant", "content": "Fixed.", "reasoning": "Done."})
        )

        second = TestClient(app).post(
            "/v1/responses", json=self._codex_body([self.USER, reasoning_item, call_item, output])
        )

        assert second.status_code == 200
        assert self._events(second.text)[-1]["type"] == "response.completed"
        assert client.create_chat_completion.await_args.kwargs == {
            **expected_request,
            "messages": [
                *expected_request["messages"],
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": self.REASONING_TEXT,
                    "reasoning": self.REASONING_TEXT,
                    "tool_calls": [call],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "a.py"},
            ],
        }

    def test_slow_codex_turn_streams_keepalives_until_the_completion_returns(self) -> None:
        server, client = self._server(**self.CODEX_FIELDS, drop_custom_tools=True, stream_keepalive_s=0.02)

        async def slow_completion(**_: Any) -> dict[str, Any]:
            await asyncio.sleep(0.3)
            return self._completion({"role": "assistant", "content": "Fixed.", "reasoning": "Long thought."})

        client.create_chat_completion = AsyncMock(side_effect=slow_completion)

        response = TestClient(server.setup_webserver()).post("/v1/responses", json=self._codex_body([self.USER]))

        assert response.status_code == 200
        types = [event["type"] for event in self._events(response.text)]
        assert types[:2] == ["response.created", "response.in_progress"]
        assert types.count("response.in_progress") >= 2
        assert types.count("response.created") == 1
        assert types[-3:] == ["response.output_item.done", "response.output_item.done", "response.completed"]
        assert client.create_chat_completion.await_args.kwargs["reasoning_effort"] == "max"
        events = self._events(response.text)
        assert {event["response"]["id"] for event in events if "response" in event} == {events[0]["response"]["id"]}

    def test_keepalive_streams_are_refused_on_the_native_responses_path(self) -> None:
        # vLLM issues the native path's response ids, which a keepalive stream cannot announce in advance.
        # The config refuses it when it loads, before a local engine starts, not only in setup_webserver.
        with raises(ValueError, match="stream_keepalive_s applies to the Chat Completions conversion"):
            self._server(is_responses_native=True, stream_keepalive_s=0.02)

    def test_non_streaming_request_forwards_the_effort_too(self) -> None:
        server, client = self._server(forward_unvalidated_reasoning_effort=True)
        client.create_chat_completion = AsyncMock(
            return_value=self._completion({"role": "assistant", "content": "ok", "reasoning": "r"})
        )
        response = TestClient(server.setup_webserver()).post(
            "/v1/responses", json={"input": "hi", "reasoning": {"effort": "max"}}
        )
        assert response.status_code == 200
        assert response.json()["status"] == "completed"
        assert client.create_chat_completion.await_args.kwargs["reasoning_effort"] == "max"

    @mark.parametrize(
        "overrides, reasoning, include, expected",
        [
            # The SDK now accepts "max"; other unsupported fields still require their own options.
            ({}, {"effort": "max"}, None, "max"),
            ({}, {"effort": "high"}, ["reasoning.encrypted_content"], "failed"),
            ({}, {"effort": "high", "summary": "auto"}, None, "failed"),
            ({}, {"effort": "high", "context": "all_turns"}, None, "failed"),
            # Each option relaxes only its own fields.
            ({"forward_unvalidated_reasoning_effort": True}, {"effort": "max"}, None, "max"),
            (
                {"forward_unvalidated_reasoning_effort": True},
                {"effort": "max"},
                ["reasoning.encrypted_content"],
                "failed",
            ),
            ({"forward_unvalidated_reasoning_effort": True}, {"effort": ""}, None, 422),
            (
                {"drop_unrepresentable_request_fields": True},
                {"effort": "high"},
                ["reasoning.encrypted_content"],
                "high",
            ),
            ({"drop_unrepresentable_request_fields": True}, {"effort": "max"}, ["reasoning.encrypted_content"], "max"),
            (
                {"drop_unrepresentable_request_fields": True},
                {"effort": "high", "summary": "auto", "context": "all_turns"},
                None,
                "high",
            ),
            (
                {"drop_unrepresentable_request_fields": True},
                {"effort": "high", "context": "current_turn"},
                None,
                "failed",
            ),
            # Efforts the SDK lists keep their existing path, "none" included.
            (CODEX_FIELDS, {"effort": "none", "summary": "auto"}, None, "none"),
            (CODEX_FIELDS, {"effort": "xhigh"}, ["reasoning.encrypted_content"], "xhigh"),
            (
                CODEX_FIELDS,
                {"effort": "max", "summary": "auto", "context": "all_turns"},
                ["reasoning.encrypted_content"],
                "max",
            ),
        ],
    )
    def test_each_option_is_opt_in(
        self, overrides: dict[str, Any], reasoning: dict[str, Any], include: Any, expected: Union[int, str]
    ) -> None:
        server, client = self._server(**overrides)
        client.create_chat_completion = AsyncMock(
            return_value=self._completion({"role": "assistant", "content": "ok", "reasoning": "r"})
        )
        body = {"stream": True, "input": "hi", "reasoning": reasoning}
        if include is not None:
            body["include"] = include

        response = TestClient(server.setup_webserver()).post("/v1/responses", json=body)

        if isinstance(expected, int):
            assert response.status_code == expected
            client.create_chat_completion.assert_not_awaited()
            return
        assert response.status_code == 200
        terminal = self._events(response.text)[-1]
        if expected == "failed":
            assert terminal["type"] == "response.failed"
            client.create_chat_completion.assert_not_awaited()
        else:
            assert terminal["type"] == "response.completed"
            assert client.create_chat_completion.await_args.kwargs["reasoning_effort"] == expected

    PATCH = "*** Begin Patch\n*** Update File: a.py\n@@\n-x = 1\n+x = 2\n*** End Patch\n"
    PATCH_OUTPUT = "Success. Updated the following files:\nM a.py\n"

    @classmethod
    def _apply_patch_completion(cls) -> dict[str, Any]:
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "apply_patch", "arguments": json.dumps({"input": cls.PATCH})},
        }
        return cls._completion(
            {"role": "assistant", "content": None, "reasoning": cls.REASONING_TEXT, "tool_calls": [call]}
        )

    def test_codex_apply_patch_round_trips_through_the_function_bridge(self) -> None:
        # The configuration a Codex deployment uses: the request-field options and main's function
        # bridge for apply_patch. drop_custom_tools stays off, because it would drop the tool first.
        server, client = self._server(**self.CODEX_FIELDS, custom_tool_strategy="function_bridge")
        client.create_chat_completion = AsyncMock(return_value=self._apply_patch_completion())
        app = server.setup_webserver()

        first = TestClient(app).post("/v1/responses", json=self._codex_body([self.USER]))

        assert first.status_code == 200
        events = self._events(first.text)
        assert [event["type"] for event in events] == [
            "response.created",
            "response.output_item.done",
            "response.output_item.done",
            "response.completed",
        ]
        reasoning_item, call_item = (event["item"] for event in events[1:3])
        assert reasoning_item["type"] == "reasoning"
        assert call_item == {
            "type": "custom_tool_call",
            "call_id": "call_1",
            "id": "call_1",
            "name": "apply_patch",
            "input": self.PATCH,
            "caller": None,
            "namespace": None,
            "status": "completed",
        }
        assert events[-1]["response"]["output"] == [reasoning_item, call_item]
        sent_tools = client.create_chat_completion.await_args.kwargs["tools"]
        assert sent_tools[1] == {
            "type": "function",
            "function": {
                "name": "apply_patch",
                "description": "Use the `apply_patch` tool to edit files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "input": {"type": "string", "description": "The raw text payload of this free-form tool."}
                    },
                    "required": ["input"],
                },
            },
        }
        assert sent_tools[0]["function"]["name"] == "shell_command"

        # Codex replays the reasoning, the custom tool call and its output on the next turn.
        output = {"type": "custom_tool_call_output", "call_id": "call_1", "output": self.PATCH_OUTPUT}
        client.create_chat_completion = AsyncMock(
            return_value=self._completion({"role": "assistant", "content": "Fixed.", "reasoning": "Done."})
        )

        second = TestClient(app).post(
            "/v1/responses", json=self._codex_body([self.USER, reasoning_item, call_item, output])
        )

        assert second.status_code == 200
        assert self._events(second.text)[-1]["type"] == "response.completed"
        assert client.create_chat_completion.await_args.kwargs["messages"] == [
            {"role": "system", "content": "You are Codex."},
            {"role": "user", "content": [{"type": "text", "text": "fix the test"}]},
            {
                # The prior reasoning reaches the engine on the turn that made the call.
                "role": "assistant",
                "content": "",
                "reasoning_content": self.REASONING_TEXT,
                "reasoning": self.REASONING_TEXT,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "apply_patch", "arguments": json.dumps({"input": self.PATCH})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": self.PATCH_OUTPUT},
        ]

    def test_non_streaming_response_carries_the_custom_tool_call(self) -> None:
        server, client = self._server(custom_tool_strategy="function_bridge")
        client.create_chat_completion = AsyncMock(return_value=self._apply_patch_completion())

        response = TestClient(server.setup_webserver()).post(
            "/v1/responses", json={"input": "fix the test", "tools": [self.APPLY_PATCH_TOOL]}
        )

        assert response.status_code == 200
        output = response.json()["output"]
        assert [item["type"] for item in output] == ["reasoning", "custom_tool_call"]
        assert (output[1]["call_id"], output[1]["name"], output[1]["input"]) == ("call_1", "apply_patch", self.PATCH)
        # The response echoes the custom tool as the client sent it.
        assert [(tool["type"], tool["name"]) for tool in response.json()["tools"]] == [("custom", "apply_patch")]
        sent_tool = client.create_chat_completion.await_args.kwargs["tools"][0]
        assert (sent_tool["type"], sent_tool["function"]["name"]) == ("function", "apply_patch")

    def test_custom_tools_are_unchanged_without_the_conversion(self) -> None:
        server, client = self._server(**self.CODEX_FIELDS)
        client.create_chat_completion = AsyncMock(return_value=self._apply_patch_completion())
        app = server.setup_webserver()

        first = TestClient(app).post("/v1/responses", json=self._codex_body([self.USER]))

        # The custom tool is forwarded as a Chat Completions custom tool, and the call stays a function call.
        assert client.create_chat_completion.await_args.kwargs["tools"][1] == {
            "type": "custom",
            "custom": {
                "name": "apply_patch",
                "description": "Use the `apply_patch` tool to edit files.",
                "format": {
                    "type": "grammar",
                    "grammar": {"syntax": "lark", "definition": "start: begin_patch hunk+ end_patch"},
                },
            },
        }
        assert self._events(first.text)[2]["item"]["type"] == "function_call"

        # A replayed custom tool call has no chat representation.
        client.create_chat_completion.reset_mock()
        call_item = {"type": "custom_tool_call", "call_id": "call_1", "name": "apply_patch", "input": self.PATCH}
        output = {"type": "custom_tool_call_output", "call_id": "call_1", "output": self.PATCH_OUTPUT}
        second = TestClient(app).post("/v1/responses", json=self._codex_body([self.USER, call_item, output]))

        assert second.status_code == 200
        assert self._events(second.text)[-1]["type"] == "response.failed"
        client.create_chat_completion.assert_not_awaited()

    VIEW_IMAGE_CALL = {
        "type": "function_call",
        "call_id": "call_img",
        "name": "view_image",
        "arguments": json.dumps({"path": "/app/work/plot.png"}),
    }
    PNG_URL = "data:image/png;base64,iVBORw0KGgo="
    # As the Codex CLI sends it: the image alone, with detail "high".
    VIEW_IMAGE_OUTPUT = {
        "type": "function_call_output",
        "call_id": "call_img",
        "output": [{"type": "input_image", "image_url": PNG_URL, "detail": "high"}],
    }

    THINKING_BLOCKS = [{"type": "thinking", "thinking": "Read the test first.", "signature": "EqQBCkgIBhAB-sig"}]

    def test_preserve_thinking_blocks_needs_the_chat_path(self) -> None:
        with raises(ValueError, match="requires is_responses_native=false"):
            self._server(preserve_thinking_blocks=True, is_responses_native=True)
        with raises(ValueError, match="requires use_completions_api=false"):
            self._server(preserve_thinking_blocks=True, use_completions_api=True)

    def test_preserve_thinking_blocks_round_trips_through_the_server(self) -> None:
        # An Anthropic model behind LiteLLM: signed thinking blocks on the answer must come back, verbatim, on the
        # assistant message of the next turn, or the provider rejects the tool-call continuation.
        server, client = self._server(**self.CODEX_FIELDS, preserve_thinking_blocks=True)
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "shell_command", "arguments": json.dumps({"command": "ls"})},
        }
        answer = {
            "role": "assistant",
            "content": None,
            "reasoning": self.REASONING_TEXT,
            "provider_specific_fields": {"thinking_blocks": self.THINKING_BLOCKS},
            "tool_calls": [call],
        }
        client.create_chat_completion = AsyncMock(return_value=self._completion(answer))
        app = server.setup_webserver()

        first = TestClient(app).post("/v1/responses", json=self._codex_body([self.USER]))
        assert first.status_code == 200
        items = [event["item"] for event in self._events(first.text) if event["type"] == "response.output_item.done"]
        reasoning = next(item for item in items if item["type"] == "reasoning")
        assert reasoning["encrypted_content"]

        client.create_chat_completion.reset_mock()
        tool_output = {"type": "function_call_output", "call_id": "call_1", "output": "a.py"}
        second = TestClient(app).post("/v1/responses", json=self._codex_body([self.USER, *items, tool_output]))
        assert second.status_code == 200
        messages = [
            message if isinstance(message, dict) else dict(message)
            for message in client.create_chat_completion.await_args.kwargs["messages"]
        ]
        assistant = next(message for message in messages if message["role"] == "assistant")
        assert assistant["thinking_blocks"] == self.THINKING_BLOCKS

    def test_inline_tool_output_images_needs_the_chat_path(self) -> None:
        with raises(ValueError, match="requires is_responses_native=false"):
            self._server(inline_tool_output_images=True, is_responses_native=True)
        # /v1/completions takes text-only messages, so every inlined image would be refused.
        with raises(ValueError, match="requires use_completions_api=false"):
            self._server(inline_tool_output_images=True, use_completions_api=True)

    @mark.parametrize(
        ("overrides", "content"),
        [
            (
                {"inline_tool_output_images": True},
                [{"type": "image_url", "image_url": {"url": PNG_URL, "detail": "high"}}],
            ),
            # Without it, drop_unrepresentable_request_fields puts its placeholder in the image's place.
            ({}, [{"type": "text", "text": "[image omitted from tool output]"}]),
        ],
        ids=["inline", "placeholder"],
    )
    def test_codex_view_image_output_reaches_the_engine(
        self, overrides: dict[str, Any], content: list[dict[str, Any]]
    ) -> None:
        server, client = self._server(**self.CODEX_FIELDS, **overrides)
        client.create_chat_completion = AsyncMock(
            return_value=self._completion({"role": "assistant", "content": "done", "reasoning": "r"})
        )

        response = TestClient(server.setup_webserver()).post(
            "/v1/responses", json=self._codex_body([self.USER, self.VIEW_IMAGE_CALL, self.VIEW_IMAGE_OUTPUT])
        )

        assert response.status_code == 200
        assert self._events(response.text)[-1]["type"] == "response.completed"
        assert client.create_chat_completion.await_args.kwargs["messages"][-1] == {
            "role": "tool",
            "tool_call_id": "call_img",
            "content": content,
        }

    def test_view_image_output_fails_the_turn_by_default(self) -> None:
        server, client = self._server()
        client.create_chat_completion = AsyncMock()

        response = TestClient(server.setup_webserver()).post(
            "/v1/responses",
            json={"stream": True, "input": [self.USER, self.VIEW_IMAGE_CALL, self.VIEW_IMAGE_OUTPUT]},
        )

        assert response.status_code == 200
        terminal = self._events(response.text)[-1]
        assert terminal["type"] == "response.failed"
        assert "input_image" in terminal["response"]["error"]["message"]
        client.create_chat_completion.assert_not_awaited()

    URLLESS_IMAGES = [
        {"type": "input_image", "file_id": "file-1", "detail": "auto"},
        {"type": "input_image", "image_url": "", "detail": "auto"},
    ]

    @mark.parametrize("image", URLLESS_IMAGES, ids=["file_id", "empty_url"])
    def test_inlining_keeps_the_placeholder_for_an_image_without_a_url(self, image: dict[str, Any]) -> None:
        server, client = self._server(**self.CODEX_FIELDS, inline_tool_output_images=True)
        client.create_chat_completion = AsyncMock(
            return_value=self._completion({"role": "assistant", "content": "done", "reasoning": "r"})
        )
        output = {**self.VIEW_IMAGE_OUTPUT, "output": [image]}

        response = TestClient(server.setup_webserver()).post(
            "/v1/responses", json=self._codex_body([self.USER, self.VIEW_IMAGE_CALL, output])
        )

        assert response.status_code == 200
        assert self._events(response.text)[-1]["type"] == "response.completed"
        assert client.create_chat_completion.await_args.kwargs["messages"][-1]["content"] == [
            {"type": "text", "text": "[image omitted from tool output]"}
        ]

    @mark.parametrize("image", URLLESS_IMAGES, ids=["file_id", "empty_url"])
    def test_inlining_an_image_without_a_url_fails_without_dropping(self, image: dict[str, Any]) -> None:
        server, client = self._server(inline_tool_output_images=True)
        client.create_chat_completion = AsyncMock()
        output = {**self.VIEW_IMAGE_OUTPUT, "output": [image]}

        response = TestClient(server.setup_webserver()).post(
            "/v1/responses", json={"stream": True, "input": [self.USER, self.VIEW_IMAGE_CALL, output]}
        )

        assert response.status_code == 200
        assert self._events(response.text)[-1]["type"] == "response.failed"
        client.create_chat_completion.assert_not_awaited()

    SPAWN_CALL = {
        "type": "function_call",
        "call_id": "call_spawn",
        "namespace": "collaboration",
        "name": "spawn_agent",
        "arguments": json.dumps({"task_name": "check", "message": "Check the result."}),
    }
    SPAWN_OUTPUT = {"type": "function_call_output", "call_id": "call_spawn", "output": '{"task_name":"/root/check"}'}
    WAIT_CALL = {
        "type": "function_call",
        "call_id": "call_wait",
        "namespace": "collaboration",
        "name": "wait_agent",
        "arguments": "{}",
    }
    WAIT_OUTPUT = {
        "type": "function_call_output",
        "call_id": "call_wait",
        "output": '{"message":"Wait completed.","timed_out":false}',
    }
    # The reasoning item of a response whose tool call Codex discarded, as Codex sends it back.
    WAIT_REASONING = {
        "type": "reasoning",
        "id": "rs_wait",
        "summary": [{"type": "summary_text", "text": "I wait for the subagent."}],
        "content": None,
        "encrypted_content": None,
    }
    TASK_TEXT = "Message Type: NEW_TASK\nTask name: /root/check\nSender: /root\nPayload:\nCheck the result."
    # The task as Codex sends it: the payload is the `message` argument of the spawn call.
    TASK = {
        "type": "agent_message",
        "author": "/root",
        "recipient": "/root/check",
        "content": [
            {"type": "input_text", "text": TASK_TEXT.removesuffix("Check the result.")},
            {"type": "encrypted_content", "encrypted_content": "Check the result."},
        ],
    }
    ANSWER_TEXT = "Message Type: FINAL_ANSWER\nTask name: /root\nSender: /root/check\nPayload:\nThe result holds."
    ANSWER = {
        "type": "agent_message",
        "author": "/root/check",
        "recipient": "/root",
        "content": [{"type": "input_text", "text": ANSWER_TEXT}],
    }

    @staticmethod
    def _developer(text: str) -> dict[str, Any]:
        """Return a developer message that holds ``text`` in one ``input_text`` part."""
        return {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]}

    def _chat_messages(self, server: VLLMModel, client: MagicMock, input_items: list[dict[str, Any]]) -> list[dict]:
        """Send a Codex request with the subagent tools and return the messages that reach the engine."""
        client.create_chat_completion = AsyncMock(
            return_value=self._completion({"role": "assistant", "content": "done"})
        )
        body = {**self._codex_body(input_items), "tools": [COLLABORATION_TOOLS]}
        response = TestClient(server.setup_webserver()).post("/v1/responses", json=body)
        assert response.status_code == 200
        assert self._events(response.text)[-1]["type"] == "response.completed"
        return client.create_chat_completion.await_args.kwargs["messages"]

    @mark.parametrize(
        ("settings", "role"),
        [({}, "developer"), ({"replace_developer_role_with_system": True}, "system")],
        ids=["default", "developer-as-system"],
    )
    def test_subagent_request_ends_with_its_task(self, settings: dict[str, bool], role: str) -> None:
        """A spawned agent's first request holds its parent's conversation, which Codex passes on by default.

        Codex's developer messages follow that conversation. They reach the engine with the developer role, or
        as system messages when that role is replaced.
        """
        server, client = self._server(**self.CODEX_FIELDS, **settings)
        inherited = [self.USER, self.SPAWN_CALL, {**self.SPAWN_OUTPUT, "output": "aborted"}]
        developer_messages = [
            self._developer("You are now a newly spawned child agent."),
            self._developer("Report to /root."),
        ]

        messages = self._chat_messages(server, client, [*inherited, *developer_messages, self.TASK])

        assert [message["role"] for message in messages] == ["system", "user", "assistant", "tool", role, role, "user"]
        assert messages[2]["tool_calls"][0]["function"]["name"] == "collaboration__spawn_agent"
        assert messages[-1] == {"role": "user", "content": [{"type": "text", "text": self.TASK_TEXT}]}

    def _messages_since_the_spawn(self, later_items: list[dict[str, Any]]) -> list[dict]:
        """Return the messages that a parent's later request adds to those of its request after the spawn."""
        server, client = self._server(**self.CODEX_FIELDS)
        thread = [self.USER, self.SPAWN_CALL, self.SPAWN_OUTPUT]
        before = self._chat_messages(server, client, thread)
        after = self._chat_messages(server, client, [*thread, *later_items])
        # The later items extend the thread: the earlier messages reach the engine unchanged.
        assert after[: len(before)] == before
        return after[len(before) :]

    def test_parent_request_carries_the_answer_after_the_wait(self) -> None:
        added = self._messages_since_the_spawn([self.WAIT_CALL, self.WAIT_OUTPUT, self.ANSWER])

        assert [message["role"] for message in added] == ["assistant", "tool", "user"]
        assert added[-1] == {"role": "user", "content": [{"type": "text", "text": self.ANSWER_TEXT}]}

    def test_parent_request_carries_the_answer_after_a_discarded_response(self) -> None:
        """Codex discards the tool call of a parent response that it reads while the answer arrives."""
        added = self._messages_since_the_spawn([self.WAIT_REASONING, self.ANSWER])

        # The reasoning that Codex keeps is an assistant turn of its own, without text and without a call.
        reasoning = self.WAIT_REASONING["summary"][0]["text"]
        assert added == [
            {"role": "assistant", "content": "", "reasoning": reasoning, "reasoning_content": reasoning},
            {"role": "user", "content": [{"type": "text", "text": self.ANSWER_TEXT}]},
        ]


def _custom_tool_config(**overrides: Any) -> VLLMModelConfig:
    return VLLMModelConfig(
        **{
            "host": "0.0.0.0",
            "port": 8080,
            "entrypoint": "",
            "name": "policy",
            "base_url": "http://worker-0:8000/v1",
            "api_key": "dummy_key",  # pragma: allowlist secret
            "model": "dummy_model",
            "return_token_id_information": False,
            "uses_reasoning_parser": False,
        }
        | overrides
    )


def test_get_converter_forwards_the_custom_tool_strategy() -> None:
    model = VLLMModel(
        config=_custom_tool_config(custom_tool_strategy="function_bridge"),
        server_client=MagicMock(spec=ServerClient),
    )
    assert model.get_converter().custom_tool_strategy == "function_bridge"


def test_get_converter_forwards_the_tool_parameter_types() -> None:
    types = {"write_stdin": {"session_id": "integer"}}
    model = VLLMModel(
        config=_custom_tool_config(tool_parameter_types=types),
        server_client=MagicMock(spec=ServerClient),
    )
    assert model.get_converter().tool_parameter_types == types
    default = VLLMModel(config=_custom_tool_config(), server_client=MagicMock(spec=ServerClient))
    assert default.get_converter().tool_parameter_types == {}


def test_responses_returns_the_listed_parameters_of_an_undeclared_tool_typed(monkeypatch: MonkeyPatch) -> None:
    # The request declares only `exec`, so the engine's tool parser has no schema for `write_stdin`
    # and returns its parameters as strings. `/v1/responses` returns the listed ones as integers.
    monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", MagicMock(return_value={}))
    upstream_arguments = json.dumps({"session_id": "86902", "chars": "12\n", "yield_time_ms": "1000"})
    chat_completion = NeMoGymChatCompletion(
        id="chtcmpl-123",
        object="chat.completion",
        created=FIXED_TIME,
        model="dummy_model",
        choices=[
            NeMoGymChoice(
                index=0,
                finish_reason="tool_calls",
                message=NeMoGymChatCompletionMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        NeMoGymChatCompletionMessageToolCall(
                            id="call_1",
                            function=NeMoGymFunction(name="write_stdin", arguments=upstream_arguments),
                            type="function",
                        )
                    ],
                ),
            )
        ],
    )
    monkeypatch.setattr(VLLMModel, "chat_completions", AsyncMock(return_value=chat_completion))
    body = {
        "input": "continue",
        "tools": [
            {
                "type": "function",
                "name": "exec",
                "parameters": {"type": "object", "properties": {"code": {"type": "string"}}},
                "strict": False,
            }
        ],
    }

    def served_arguments(**overrides: Any) -> str:
        model = VLLMModel(
            config=_custom_tool_config(**overrides),
            server_client=MagicMock(spec=ServerClient, global_config_dict={}),
        )
        response = TestClient(model.setup_webserver()).post("/v1/responses", json=body)
        assert response.status_code == 200
        calls = [item for item in response.json()["output"] if item["type"] == "function_call"]
        assert [call["name"] for call in calls] == ["write_stdin"]
        return calls[0]["arguments"]

    typed = served_arguments(
        tool_parameter_types={"write_stdin": {"session_id": "integer", "yield_time_ms": "integer"}}
    )
    assert json.loads(typed) == {"session_id": 86902, "chars": "12\n", "yield_time_ms": 1000}
    # Without the setting the call is returned as the engine sent it.
    assert served_arguments() == upstream_arguments


def test_tool_parameter_types_are_refused_on_the_native_responses_route() -> None:
    with raises(ValueError, match="tool_parameter_types is not supported with is_responses_native=true"):
        _custom_tool_config(tool_parameter_types={"write_stdin": {"session_id": "integer"}}, is_responses_native=True)


def test_function_bridge_is_rejected_with_the_native_responses_route() -> None:
    with raises(ValueError, match="custom_tool_strategy=function_bridge is not supported with is_responses_native"):
        _custom_tool_config(custom_tool_strategy="function_bridge", is_responses_native=True)


def test_streaming_sanitize_applies_the_configured_custom_tool_strategy() -> None:
    # The helper is the one shared by every `/v1/responses` dispatch (the compaction
    # server's included), so this pins the config-to-sanitizer wiring for all of them.
    def body() -> dict:
        return {
            "model": "policy",
            "stream": True,
            "tools": [],
            "input": [
                {
                    "type": "additional_tools",
                    "id": "at_1",
                    "role": "developer",
                    "tools": [{"type": "custom", "name": "exec", "description": "Run JavaScript."}],
                },
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]},
            ],
        }

    bridged = VLLMModel(
        config=_custom_tool_config(custom_tool_strategy="function_bridge"),
        server_client=MagicMock(spec=ServerClient),
    )
    cleaned, _ = bridged._sanitize_streaming_responses_body(body())
    assert [(tool["type"], tool["name"]) for tool in cleaned["tools"]] == [("custom", "exec")]

    passthrough = VLLMModel(config=_custom_tool_config(), server_client=MagicMock(spec=ServerClient))
    cleaned, _ = passthrough._sanitize_streaming_responses_body(body())
    assert cleaned["tools"] == []


@mark.parametrize("request_timeout_seconds", [None, 30.0])
def test_request_timeout_reaches_every_engine_client(request_timeout_seconds) -> None:
    """Unset keeps the engine request unbounded; a value bounds each HTTP attempt of every client."""
    config = VLLMModelConfig(
        host="0.0.0.0",
        port=8081,
        base_url=["http://engine-a/v1", "http://engine-b/v1"],
        api_key="dummy_key",  # pragma: allowlist secret
        model="dummy_model",
        entrypoint="",
        name="vllm_model",
        return_token_id_information=False,
        uses_reasoning_parser=False,
        **({} if request_timeout_seconds is None else {"request_timeout_seconds": request_timeout_seconds}),
    )
    server = VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))

    assert [client.request_timeout_seconds for client in server._clients] == [request_timeout_seconds] * 2


# ──────────────────────────────────────────────────────────────────────────────
# Output budget refit
#
# A run served at a window smaller than the benchmark's output budget gets a length refusal on every call. With
# ``refit_output_budget_to_window`` (on by default) the server retries such a call once with the budget lowered to
# what the window leaves after the prompt. Only a budget that alone exceeds the window is lowered.
# ──────────────────────────────────────────────────────────────────────────────

_REFIT_WINDOW = 8192
_REFIT_PROMPT_TOKENS = 100
_REFIT_APPLIED = _REFIT_WINDOW - _REFIT_PROMPT_TOKENS - 16
_REFIT_STATED_PROMPT = (
    "This model's maximum context length is 8192 tokens. However, you requested 131172 tokens "
    "(100 in the messages, 131072 in the completion). Please reduce the length of the messages or completion."
)
_REFIT_STATED_PROMPT_V029 = (
    "This model's maximum context length is 8192 tokens. However, you requested 131072 output tokens and your "
    "prompt contains 100 input tokens, for a total of 131172 tokens. Please reduce the length of the input prompt "
    "or the number of requested output tokens."
)
_REFIT_NO_PROMPT_COUNT = (
    "max_tokens=131072 cannot be greater than max_model_len=8192. Please request fewer output tokens."
)
# How NeMo RL's chat engine, behind a Dynamo frontend, refuses a prompt that fills the window.
_REFIT_DYNAMO_PROMPT_FILLS_WINDOW = (
    "Prompt length (8200) fills or exceeds this model's maximum context length (8192). No room for output tokens."
)


def _refit_model(monkeypatch: MonkeyPatch, use_completions_api: bool) -> VLLMModel:
    monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", MagicMock(return_value={}))
    monkeypatch.setattr(nemo_gym.client.http_client, "get_global_config_dict", MagicMock(return_value={}))
    return _make_completions_backend_model() if use_completions_api else TestApp()._setup_server(monkeypatch)


def _refit_request() -> MagicMock:
    request = MagicMock()
    request.session = {SESSION_ID_KEY: "refit-test"}
    request.headers = {}
    return request


def _refit_served(use_completions_api: bool, finish_reason: str = "stop") -> dict:
    if use_completions_api:
        return {
            "id": "cmpl-refit",
            "object": "text_completion",
            "created": FIXED_TIME,
            "model": "base-model",
            "choices": [{"index": 0, "text": "answer", "finish_reason": finish_reason}],
        }
    return NeMoGymChatCompletion(
        id="chtcmpl-refit",
        object="chat.completion",
        created=FIXED_TIME,
        model="dummy_model",
        choices=[
            NeMoGymChoice(
                index=0,
                finish_reason=finish_reason,
                message=NeMoGymChatCompletionMessage(role="assistant", content="answer", tool_calls=[]),
            )
        ],
    ).model_dump()


def _refit_engine(*answers: Any) -> MagicMock:
    """An engine that gives ``answers`` in order on both generation endpoints and counts 100 prompt tokens."""
    client = MagicMock(spec=NeMoGymAsyncOpenAI)
    client.create_chat_completion = AsyncMock(side_effect=list(answers))
    client.create_completion = AsyncMock(side_effect=list(answers))
    client.create_tokenize = AsyncMock(
        return_value={
            "count": _REFIT_PROMPT_TOKENS,
            "max_model_len": _REFIT_WINDOW,
            "tokens": list(range(_REFIT_PROMPT_TOKENS)),
        }
    )
    return client


def _refit_body(budget: dict) -> NeMoGymChatCompletionCreateParamsNonStreaming:
    return NeMoGymChatCompletionCreateParamsNonStreaming(
        messages=[NeMoGymChatCompletionUserMessageParam(role="user", content="hello")], **budget
    )


def _generation_calls(client: MagicMock, use_completions_api: bool) -> list[dict]:
    endpoint = client.create_completion if use_completions_api else client.create_chat_completion
    return [call.kwargs for call in endpoint.await_args_list]


def test_refit_output_budget_to_window_is_on_by_default(monkeypatch: MonkeyPatch) -> None:
    assert TestApp()._setup_server(monkeypatch).config.refit_output_budget_to_window is True


@mark.parametrize("propagate", [False, True], ids=["finish-reason-length", "propagate-error"])
@mark.parametrize(
    ("use_completions_api", "budget_key", "sent_key"),
    [
        (False, "max_completion_tokens", "max_completion_tokens"),
        (False, "max_tokens", "max_tokens"),
        (True, "max_tokens", "max_tokens"),
        (True, "max_completion_tokens", "max_tokens"),
    ],
    ids=["chat-max-completion-tokens", "chat-max-tokens", "completions-max-tokens", "completions-alias"],
)
@mark.parametrize("message", [_REFIT_STATED_PROMPT, _REFIT_STATED_PROMPT_V029], ids=["vllm-0.10", "vllm-0.29"])
async def test_a_budget_over_the_window_is_refitted_once_from_the_stated_prompt(
    monkeypatch: MonkeyPatch, propagate: bool, use_completions_api: bool, budget_key: str, sent_key: str, message: str
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    model.config.propagate_context_overflow_errors = propagate
    client = _refit_engine(_engine_bad_request_error(message), _refit_served(use_completions_api, "length"))
    model._clients = [client]
    request = _refit_request()

    result = await model.chat_completions(request, _refit_body({budget_key: 131072}))

    # The refitted call is an ordinary generation: a truncation is reported as such, not as a refusal.
    assert result.choices[0].finish_reason == "length"
    assert result.choices[0].message.content == "answer"
    first, second = _generation_calls(client, use_completions_api)
    assert first[sent_key] == 131072
    assert second[sent_key] == _REFIT_APPLIED
    assert {key: value for key, value in second.items() if key != sent_key} == {
        key: value for key, value in first.items() if key != sent_key
    }
    client.create_tokenize.assert_not_awaited()
    execution = request.state.nemo_gym_model_execution
    assert execution["requested_max_tokens"] == 131072
    assert execution["applied_max_tokens"] == _REFIT_APPLIED
    assert execution["output_budget_refit"] == {
        "requested_max_tokens": 131072,
        "window": _REFIT_WINDOW,
        "applied_max_tokens": _REFIT_APPLIED,
    }
    assert execution["response_source"] == "upstream"
    assert execution["local_response_reason"] is None
    assert "error_category" not in execution


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
async def test_a_refit_counts_the_prompt_with_tokenize_when_the_refusal_does_not(
    monkeypatch: MonkeyPatch, use_completions_api: bool
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    client = _refit_engine(_engine_bad_request_error(_REFIT_NO_PROMPT_COUNT), _refit_served(use_completions_api))
    model._clients = [client]
    request = _refit_request()

    assert (await model.chat_completions(request, _refit_body({"max_tokens": 131072}))).choices[
        0
    ].finish_reason == "stop"

    first, second = _generation_calls(client, use_completions_api)
    assert second["max_tokens"] == _REFIT_APPLIED
    # The prompt counted is the one generation renders.
    [tokenize] = client.create_tokenize.await_args_list
    if use_completions_api:
        assert tokenize.kwargs == {"model": "base-model", "prompt": first["prompt"]}
    else:
        assert tokenize.kwargs == {"model": "dummy_model", "messages": first["messages"]}
    execution = request.state.nemo_gym_model_execution
    assert (execution["requested_max_tokens"], execution["applied_max_tokens"]) == (131072, _REFIT_APPLIED)


async def test_a_refusal_through_dynamo_is_not_counted_with_tokenize(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(nemo_gym.client.server_client, "get_global_config_dict", MagicMock(return_value={}))
    monkeypatch.setattr(nemo_gym.client.http_client, "get_global_config_dict", MagicMock(return_value={}))
    model = TestApp()._setup_server(monkeypatch, dynamo_frontend=True)
    client = _refit_engine(_engine_bad_request_error(_REFIT_DYNAMO_PROMPT_FILLS_WINDOW))
    model._clients = [client]

    response = await model.chat_completions(_refit_request(), _refit_body({"max_tokens": 131072}))

    assert response.choices[0].finish_reason == "length"
    # The frontend has no /tokenize, and the budget is NeMo RL's to lower: one call, no count, no resend.
    [call] = _generation_calls(client, False)
    assert call["max_tokens"] == 131072
    client.create_tokenize.assert_not_awaited()


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
async def test_a_budget_that_fits_is_sent_once_without_tokenize(
    monkeypatch: MonkeyPatch, use_completions_api: bool
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    client = _refit_engine(_refit_served(use_completions_api))
    model._clients = [client]
    request = _refit_request()

    await model.chat_completions(request, _refit_body({"max_tokens": 2048}))

    [call] = _generation_calls(client, use_completions_api)
    assert call["max_tokens"] == 2048
    client.create_tokenize.assert_not_awaited()
    execution = request.state.nemo_gym_model_execution
    assert "requested_max_tokens" not in execution
    assert "applied_max_tokens" not in execution
    assert "output_budget_refit" not in execution


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
@mark.parametrize(
    ("budget", "message", "category"),
    [
        # The prompt alone leaves no room for even one output token.
        (
            2048,
            "This model's maximum context length is 8192 tokens. However, you requested 11048 tokens "
            "(9000 in the messages, 2048 in the completion). Please reduce the length of the messages or completion.",
            "context_length_exceeded",
        ),
        (2048, "Input length (9000) exceeds model's maximum context length (8192).", "context_length_exceeded"),
        (
            2048,
            "This model's maximum context length is 8192 tokens. However, you requested 10240 tokens "
            "(8180 in the messages, 2048 in the completion). Please reduce the length of the messages or completion.",
            "context_length_exceeded",
        ),
        # No window is named, so there is nothing to fit the budget to.
        (131072, "Please reduce the length of the messages or completion: context length exceeded.", None),
        (131072, "max_tokens must be at least 1, got -6677.", None),
    ],
    ids=["prompt-over-window", "input-length", "prompt-within-margin", "window-not-named", "no-window-max-tokens"],
)
async def test_a_refusal_the_budget_cannot_fix_keeps_todays_handling(
    monkeypatch: MonkeyPatch, use_completions_api: bool, budget: int, message: str, category: str | None
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    client = _refit_engine(_engine_bad_request_error(message), _refit_served(use_completions_api))
    model._clients = [client]
    request = _refit_request()

    assert (await model.chat_completions(request, _refit_body({"max_tokens": budget}))).choices[
        0
    ].finish_reason == "length"

    assert len(_generation_calls(client, use_completions_api)) == 1
    client.create_tokenize.assert_not_awaited()
    execution = request.state.nemo_gym_model_execution
    assert execution["error_category"] == (category or "context_length_exceeded")
    assert execution["local_response_reason"] == execution["error_category"]
    assert "applied_max_tokens" not in execution


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
async def test_a_refitted_call_that_is_refused_again_is_not_refitted_twice(
    monkeypatch: MonkeyPatch, use_completions_api: bool
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    again = _engine_bad_request_error(
        "This model's maximum context length is 8192 tokens. However, you requested 8300 tokens "
        "(224 in the messages, 8076 in the completion). Please reduce the length of the messages or completion."
    )
    client = _refit_engine(_engine_bad_request_error(_REFIT_STATED_PROMPT), again, _refit_served(use_completions_api))
    model._clients = [client]
    request = _refit_request()

    assert (await model.chat_completions(request, _refit_body({"max_tokens": 131072}))).choices[
        0
    ].finish_reason == "length"

    assert len(_generation_calls(client, use_completions_api)) == 2
    execution = request.state.nemo_gym_model_execution
    assert execution["error_category"] == "context_length_exceeded"
    assert (execution["requested_max_tokens"], execution["applied_max_tokens"]) == (131072, _REFIT_APPLIED)


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
async def test_refit_output_budget_to_window_off_keeps_the_refusal(
    monkeypatch: MonkeyPatch, use_completions_api: bool
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    model.config.refit_output_budget_to_window = False
    client = _refit_engine(_engine_bad_request_error(_REFIT_STATED_PROMPT), _refit_served(use_completions_api))
    model._clients = [client]
    request = _refit_request()

    assert (await model.chat_completions(request, _refit_body({"max_tokens": 131072}))).choices[
        0
    ].finish_reason == "length"

    assert len(_generation_calls(client, use_completions_api)) == 1
    client.create_tokenize.assert_not_awaited()
    assert request.state.nemo_gym_model_execution["error_category"] == "invalid_output_token_parameter"


# A budget that fits the window while the prompt and the budget together overflow it: kept as a refusal unless
# ``refit_output_budget_to_prompt`` opts in to the same single resend.
_REFIT_FITTING_BUDGET = 8000
_REFIT_LONG_PROMPT_TOKENS = 4000
_REFIT_LONG_PROMPT_APPLIED = _REFIT_WINDOW - _REFIT_LONG_PROMPT_TOKENS - 16
_REFIT_OVERFLOW_TOGETHER = (
    "This model's maximum context length is 8192 tokens. However, you requested 12000 tokens "
    "(4000 in the messages, 8000 in the completion). Please reduce the length of the messages or completion."
)
_REFIT_OVERFLOW_TOGETHER_V029 = (
    "This model's maximum context length is 8192 tokens. However, you requested 8000 output tokens and your "
    "prompt contains 4000 input tokens, for a total of 12000 tokens. Please reduce the length of the input prompt "
    "or the number of requested output tokens."
)


def test_refit_output_budget_to_prompt_is_off_by_default(monkeypatch: MonkeyPatch) -> None:
    assert TestApp()._setup_server(monkeypatch).config.refit_output_budget_to_prompt is False


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
@mark.parametrize("window_refit", [True, False], ids=["window-refit-on", "window-refit-off"])
@mark.parametrize("propagate", [False, True], ids=["finish-reason-length", "propagate-error"])
@mark.parametrize("message", [_REFIT_OVERFLOW_TOGETHER, _REFIT_OVERFLOW_TOGETHER_V029], ids=["vllm-0.10", "vllm-0.29"])
async def test_a_prompt_and_budget_that_overflow_together_are_refitted_once_when_opted_in(
    monkeypatch: MonkeyPatch, use_completions_api: bool, window_refit: bool, propagate: bool, message: str
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    model.config.refit_output_budget_to_prompt = True
    model.config.refit_output_budget_to_window = window_refit
    model.config.propagate_context_overflow_errors = propagate
    client = _refit_engine(_engine_bad_request_error(message), _refit_served(use_completions_api, "length"))
    model._clients = [client]
    request = _refit_request()

    result = await model.chat_completions(request, _refit_body({"max_tokens": _REFIT_FITTING_BUDGET}))

    assert result.choices[0].finish_reason == "length"
    assert result.choices[0].message.content == "answer"
    first, second = _generation_calls(client, use_completions_api)
    assert first["max_tokens"] == _REFIT_FITTING_BUDGET
    assert second["max_tokens"] == _REFIT_LONG_PROMPT_APPLIED
    assert {key: value for key, value in second.items() if key != "max_tokens"} == {
        key: value for key, value in first.items() if key != "max_tokens"
    }
    client.create_tokenize.assert_not_awaited()
    execution = request.state.nemo_gym_model_execution
    assert execution["requested_max_tokens"] == _REFIT_FITTING_BUDGET
    assert execution["applied_max_tokens"] == _REFIT_LONG_PROMPT_APPLIED
    assert execution["output_budget_refit"] == {
        "requested_max_tokens": _REFIT_FITTING_BUDGET,
        "window": _REFIT_WINDOW,
        "applied_max_tokens": _REFIT_LONG_PROMPT_APPLIED,
    }
    assert execution["response_source"] == "upstream"
    assert "error_category" not in execution


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
async def test_the_chat_budget_key_that_was_sent_is_the_one_refitted_when_opted_in(
    monkeypatch: MonkeyPatch, use_completions_api: bool
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    model.config.refit_output_budget_to_prompt = True
    client = _refit_engine(_engine_bad_request_error(_REFIT_OVERFLOW_TOGETHER), _refit_served(use_completions_api))
    model._clients = [client]

    await model.chat_completions(_refit_request(), _refit_body({"max_completion_tokens": _REFIT_FITTING_BUDGET}))

    first, second = _generation_calls(client, use_completions_api)
    sent_key = "max_tokens" if use_completions_api else "max_completion_tokens"
    assert (first[sent_key], second[sent_key]) == (_REFIT_FITTING_BUDGET, _REFIT_LONG_PROMPT_APPLIED)


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
async def test_a_prompt_that_overflows_with_the_budget_keeps_the_refusal_when_the_setting_is_off(
    monkeypatch: MonkeyPatch, use_completions_api: bool
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    client = _refit_engine(_engine_bad_request_error(_REFIT_OVERFLOW_TOGETHER), _refit_served(use_completions_api))
    model._clients = [client]
    request = _refit_request()

    assert (await model.chat_completions(request, _refit_body({"max_tokens": _REFIT_FITTING_BUDGET}))).choices[
        0
    ].finish_reason == "length"

    assert len(_generation_calls(client, use_completions_api)) == 1
    client.create_tokenize.assert_not_awaited()
    execution = request.state.nemo_gym_model_execution
    assert execution["error_category"] == "context_length_exceeded"
    assert "applied_max_tokens" not in execution
    assert "output_budget_refit" not in execution


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
@mark.parametrize(
    "message",
    [
        # The prompt alone is over the window, or leaves no output token.
        "This model's maximum context length is 8192 tokens. However, you requested 11048 tokens "
        "(9000 in the messages, 2048 in the completion). Please reduce the length of the messages or completion.",
        "This model's maximum context length is 8192 tokens. However, you requested 2048 output tokens and your "
        "prompt contains 9000 input tokens, for a total of 11048 tokens.",
        "Input length (9000) exceeds model's maximum context length (8192).",
        "This model's maximum context length is 8192 tokens. However, you requested 10240 tokens "
        "(8180 in the messages, 2048 in the completion). Please reduce the length of the messages or completion.",
    ],
    ids=["messages", "input-tokens", "input-length", "prompt-within-margin"],
)
async def test_a_prompt_that_alone_overflows_the_window_is_still_a_context_length_failure_when_opted_in(
    monkeypatch: MonkeyPatch, use_completions_api: bool, message: str
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    model.config.refit_output_budget_to_prompt = True
    client = _refit_engine(_engine_bad_request_error(message), _refit_served(use_completions_api))
    model._clients = [client]
    request = _refit_request()

    assert (await model.chat_completions(request, _refit_body({"max_tokens": 2048}))).choices[
        0
    ].finish_reason == "length"

    assert len(_generation_calls(client, use_completions_api)) == 1
    execution = request.state.nemo_gym_model_execution
    assert execution["error_category"] == "context_length_exceeded"
    assert execution["local_response_reason"] == "context_length_exceeded"
    assert "applied_max_tokens" not in execution
    assert "output_budget_refit" not in execution


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
async def test_a_prompt_that_alone_overflows_the_window_propagates_when_opted_in(
    monkeypatch: MonkeyPatch, use_completions_api: bool
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    model.config.refit_output_budget_to_prompt = True
    model.config.propagate_context_overflow_errors = True
    message = (
        "This model's maximum context length is 8192 tokens. However, you requested 11048 tokens "
        "(9000 in the messages, 2048 in the completion). Please reduce the length of the messages or completion."
    )
    client = _refit_engine(_engine_bad_request_error(message), _refit_served(use_completions_api))
    model._clients = [client]

    with raises(ClientResponseError):
        await model.chat_completions(_refit_request(), _refit_body({"max_tokens": 2048}))

    assert len(_generation_calls(client, use_completions_api)) == 1


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
async def test_a_prompt_refit_counts_the_prompt_with_tokenize_when_the_refusal_does_not(
    monkeypatch: MonkeyPatch, use_completions_api: bool
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    model.config.refit_output_budget_to_prompt = True
    message = "This model's maximum context length is 8192 tokens. Please reduce the length of the messages."
    client = _refit_engine(_engine_bad_request_error(message), _refit_served(use_completions_api))
    model._clients = [client]
    request = _refit_request()

    await model.chat_completions(request, _refit_body({"max_tokens": 8100}))

    first, second = _generation_calls(client, use_completions_api)
    assert (first["max_tokens"], second["max_tokens"]) == (8100, _REFIT_APPLIED)
    client.create_tokenize.assert_awaited_once()
    assert request.state.nemo_gym_model_execution["output_budget_refit"]["applied_max_tokens"] == _REFIT_APPLIED


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
async def test_a_prompt_refit_never_raises_the_budget(monkeypatch: MonkeyPatch, use_completions_api: bool) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    model.config.refit_output_budget_to_prompt = True
    # The count leaves more room than the call asked for, so the refusal is not about the budget and stays.
    message = "This model's maximum context length is 8192 tokens. Please reduce the length of the messages."
    client = _refit_engine(_engine_bad_request_error(message), _refit_served(use_completions_api))
    model._clients = [client]
    request = _refit_request()

    assert (await model.chat_completions(request, _refit_body({"max_tokens": 2048}))).choices[
        0
    ].finish_reason == "length"

    assert len(_generation_calls(client, use_completions_api)) == 1
    assert request.state.nemo_gym_model_execution["error_category"] == "context_length_exceeded"


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
async def test_a_budget_over_the_window_is_left_to_the_window_setting_when_only_the_prompt_setting_is_on(
    monkeypatch: MonkeyPatch, use_completions_api: bool
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    model.config.refit_output_budget_to_prompt = True
    model.config.refit_output_budget_to_window = False
    client = _refit_engine(_engine_bad_request_error(_REFIT_STATED_PROMPT), _refit_served(use_completions_api))
    model._clients = [client]
    request = _refit_request()

    await model.chat_completions(request, _refit_body({"max_tokens": 131072}))

    assert len(_generation_calls(client, use_completions_api)) == 1
    assert request.state.nemo_gym_model_execution["error_category"] == "invalid_output_token_parameter"


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
async def test_a_prompt_refit_is_not_repeated_when_the_refitted_call_is_refused_again(
    monkeypatch: MonkeyPatch, use_completions_api: bool
) -> None:
    model = _refit_model(monkeypatch, use_completions_api)
    model.config.refit_output_budget_to_prompt = True
    client = _refit_engine(
        _engine_bad_request_error(_REFIT_OVERFLOW_TOGETHER),
        _engine_bad_request_error(_REFIT_OVERFLOW_TOGETHER),
        _refit_served(use_completions_api),
    )
    model._clients = [client]
    request = _refit_request()

    assert (await model.chat_completions(request, _refit_body({"max_tokens": _REFIT_FITTING_BUDGET}))).choices[
        0
    ].finish_reason == "length"

    assert len(_generation_calls(client, use_completions_api)) == 2
    assert request.state.nemo_gym_model_execution["error_category"] == "context_length_exceeded"


def test_the_trajectory_carries_the_refitted_budget() -> None:
    from nemo_gym.rollouts.trajectory_builder import _build_trajectory_record

    trajectory = _build_trajectory_record(
        {"_ng_task_index": 0, "_ng_rollout_index": 0},
        {
            "ng_model_call_capture": {
                "calls": [
                    {
                        "model_call_id": "refitted",
                        "status_code": 200,
                        "finish_reason": "length",
                        "requested_max_tokens": 131072,
                        "applied_max_tokens": _REFIT_APPLIED,
                        "output_budget_refit": {
                            "requested_max_tokens": 131072,
                            "window": _REFIT_WINDOW,
                            "applied_max_tokens": _REFIT_APPLIED,
                        },
                    },
                    {"model_call_id": "unchanged", "status_code": 200, "finish_reason": "stop"},
                ]
            }
        },
    )

    refitted, unchanged = (call.response_metadata for call in trajectory.model_calls)
    assert (refitted.requested_max_tokens, refitted.applied_max_tokens) == (131072, _REFIT_APPLIED)
    assert refitted.output_budget_refit.model_dump() == {
        "requested_max_tokens": 131072,
        "window": _REFIT_WINDOW,
        "applied_max_tokens": _REFIT_APPLIED,
    }
    assert (unchanged.requested_max_tokens, unchanged.applied_max_tokens) == (None, None)
    assert unchanged.output_budget_refit is None


@mark.parametrize("propagate", [False, True], ids=["finish-reason-length", "propagate-error"])
@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
@mark.parametrize(
    "message",
    [
        "This model's maximum context length is 8192 tokens. However, you requested 9048 tokens "
        "(7000 in the messages, 2048 in the completion). Please reduce the length of the messages or completion.",
        "This model's maximum context length is 8192 tokens. However, you requested 2048 output tokens and your "
        "prompt contains 7000 input tokens, for a total of 9048 tokens. Please reduce the length of the input prompt "
        "or the number of requested output tokens.",
        # States no prompt length, so a refit would have to count it: a budget within the window is not counted for.
        "This model's maximum context length is 8192 tokens. Please reduce the length of the messages or completion.",
    ],
    ids=["vllm-0.10", "vllm-0.29", "no-prompt-count"],
)
async def test_a_budget_within_the_window_keeps_the_overflow_refusal(
    monkeypatch: MonkeyPatch, propagate: bool, use_completions_api: bool, message: str
) -> None:
    """A 2048 budget fits an 8192 window; the 7000-token prompt and the budget together do not. That refusal is the
    harness's cue to compact its history, so the budget is not lowered to slip the call under the window."""
    model = _refit_model(monkeypatch, use_completions_api)
    model.config.propagate_context_overflow_errors = propagate
    refusal = _engine_bad_request_error(message)
    client = _refit_engine(refusal, _refit_served(use_completions_api))
    model._clients = [client]
    request = _refit_request()

    if propagate:
        with raises(ClientResponseError) as raised:
            await model.chat_completions(request, _refit_body({"max_tokens": 2048}))
        assert raised.value is refusal
    else:
        assert (await model.chat_completions(request, _refit_body({"max_tokens": 2048}))).choices[
            0
        ].finish_reason == "length"

    [call] = _generation_calls(client, use_completions_api)
    assert call["max_tokens"] == 2048
    client.create_tokenize.assert_not_awaited()
    execution = request.state.nemo_gym_model_execution
    assert execution["error_category"] == "context_length_exceeded"
    assert execution["local_response_reason"] == (None if propagate else "context_length_exceeded")
    assert "requested_max_tokens" not in execution
    assert "applied_max_tokens" not in execution
    assert "output_budget_refit" not in execution


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
@mark.parametrize(
    ("budget", "refitted"), [(131072, True), (8193, True), (8192, False)], ids=["131072", "8193", "8192"]
)
async def test_only_a_budget_over_the_window_is_refitted(
    monkeypatch: MonkeyPatch, use_completions_api: bool, budget: int, refitted: bool
) -> None:
    """The boundary is the one ``invalid_output_token_parameter`` uses: a budget larger than the whole window."""
    model = _refit_model(monkeypatch, use_completions_api)
    message = (
        f"This model's maximum context length is 8192 tokens. However, you requested {budget + 100} tokens "
        f"(100 in the messages, {budget} in the completion). Please reduce the length of the messages or completion."
    )
    client = _refit_engine(_engine_bad_request_error(message), _refit_served(use_completions_api))
    model._clients = [client]
    request = _refit_request()

    result = await model.chat_completions(request, _refit_body({"max_tokens": budget}))

    calls = _generation_calls(client, use_completions_api)
    execution = request.state.nemo_gym_model_execution
    if refitted:
        assert [call["max_tokens"] for call in calls] == [budget, _REFIT_APPLIED]
        assert result.choices[0].finish_reason == "stop"
        assert (execution["requested_max_tokens"], execution["applied_max_tokens"]) == (budget, _REFIT_APPLIED)
        assert execution["output_budget_refit"]["window"] == _REFIT_WINDOW
    else:
        assert [call["max_tokens"] for call in calls] == [budget]
        assert result.choices[0].finish_reason == "length"
        assert execution["error_category"] == "context_length_exceeded"
        assert "applied_max_tokens" not in execution
        assert "output_budget_refit" not in execution


# The body a baseline received for every policy call when its reasoning effort was not one the deployment serves.
_REASONING_EFFORT_REFUSAL = "Unexpected reasoning effort high. Supported types are xhigh (default), medium, and low."


@mark.parametrize("use_completions_api", [False, True], ids=["chat-completions", "completions"])
@mark.parametrize(
    ("error_content", "category"),
    [
        (
            json.dumps(
                {
                    "object": "error",
                    "message": _REASONING_EFFORT_REFUSAL,
                    "type": "BadRequestError",
                    "param": None,
                    "code": 400,
                }
            ),
            "invalid_request_parameter",
        ),
        (
            json.dumps(
                {
                    "error": {
                        "message": "Unsupported value: 'reasoning_effort' does not support 'high' with this model. "
                        "Supported values are: 'medium'.",
                        "type": "invalid_request_error",
                        "param": "reasoning_effort",
                        "code": "unsupported_value",
                    }
                }
            ),
            "invalid_request_parameter",
        ),
        (
            json.dumps({"error": {"message": "effort not served", "code": "unsupported_value"}}),
            "invalid_request_parameter",
        ),
        ('{"message": "This model\'s maximum context length is 262144 tokens."}', "context_length_exceeded"),
        ('{"message": "max_tokens must be at least 1, got -6677."}', "context_length_exceeded"),
        ('{"error": {"message": "Unknown model"}}', None),
        ("Unsupported parameter: 'logprobs' is not supported with this model.", None),
    ],
    ids=[
        "reasoning-effort",
        "openai-unsupported-value",
        "unsupported-value-code",
        "context-window",
        "output-budget",
        "unknown-model",
        "unsupported-parameter",
    ],
)
async def test_a_400_for_an_unsupported_parameter_value_records_invalid_request_parameter(
    monkeypatch: MonkeyPatch, use_completions_api: bool, error_content: str, category: str | None
) -> None:
    """The refusal still reaches the caller unchanged; only the recorded error category names it. A length refusal
    keeps its own category, decided first."""
    model = _refit_model(monkeypatch, use_completions_api)
    model.config.propagate_context_overflow_errors = True
    model.config.refit_output_budget_to_window = False
    error = ClientResponseError(MagicMock(), (), status=400, message="Bad Request")
    error.response_content = error_content.encode()
    model._clients = [_refit_engine(error)]
    request = _refit_request()

    with raises(ClientResponseError) as raised:
        await model.chat_completions(request, _refit_body({}))
    assert raised.value is error and raised.value.response_content == error_content.encode()

    execution = request.state.nemo_gym_model_execution
    assert execution["upstream_status_code"] == 400
    assert execution.get("error_category") == category


@mark.parametrize("finish_reason", ["stop", "tool_calls", "length"])
async def test_responses_notes_the_chat_finish_reason_for_model_call_capture(
    monkeypatch: MonkeyPatch, finish_reason: str
) -> None:
    model = _refit_model(monkeypatch, False)
    completion = PARAMETERIZE_DATA[0][2].model_copy(deep=True)
    completion.choices[0].finish_reason = finish_reason
    monkeypatch.setattr(VLLMModel, "chat_completions", AsyncMock(return_value=completion))
    request = _refit_request()
    start_model_execution(request, upstream_attempted=True)

    await model.responses(request, NeMoGymResponseCreateParamsNonStreaming(input="hi"))

    assert request.state.nemo_gym_model_execution["finish_reason"] == finish_reason


async def test_a_context_refusal_after_the_reply_started_propagates() -> None:
    # The status is already sent, so the error envelope cannot replace it.
    error = ClientResponseError(MagicMock(real_url="http://vllm.test/v1/chat/completions"), (), status=400)
    error.response_content = b'{"error":{"message":"maximum context length","code":400}}'
    setattr(error, PROPAGATED_REFUSAL_CODE_ATTRIBUTE, "context_length_exceeded")

    async def streams_then_refuses(scope, receive, send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise error

    sent = []

    async def send(message) -> None:
        sent.append(message)

    with raises(ClientResponseError) as raised:
        await _ContextErrorMiddleware(streams_then_refuses)({"type": "http"}, AsyncMock(), send)

    assert raised.value is error
    assert [message["status"] for message in sent] == [200]


def test_transport_log_uses_capture_identity_over_trace_headers():
    from starlette.requests import Request

    request = Request(
        {
            "type": "http",
            "headers": [(b"x-nemo-gym-log-rollout-id", b"untrusted")],
            "state": {"nemo_gym_model_call_identity": {"rollout_id": "0-0", "model_call_id": "unique-call"}},
        }
    )
    assert _transport_log_context(request) == {"rollout_id": "0-0", "model_call_id": "unique-call"}


def _capture_vllm_messages(tmp_path: Path, *, stream: bool, completions: bool, finish: str, stop: str | int | None):
    server = VLLMModel(
        config=VLLMModelConfig(
            host="0.0.0.0",
            port=8099,
            entrypoint="",
            name="srv",
            base_url="http://127.0.0.1:8001/v1",
            api_key="synthetic",
            model="synthetic-model",
            return_token_id_information=False,
            uses_reasoning_parser=False,
            use_completions_api=completions,
        ),
        server_client=MagicMock(spec=ServerClient, global_config_dict={}),
    )
    choice = {"index": 0, "finish_reason": finish}
    choice.update(
        {"text": "Retained answer."}
        if completions
        else {"message": {"role": "assistant", "content": "Retained answer."}}
    )
    if stop is not None:
        choice["stop_reason"] = stop
    provider = MagicMock(spec=NeMoGymAsyncOpenAI, base_url="http://127.0.0.1:8001/v1")
    generation = AsyncMock(
        return_value={
            "id": "provider-response",
            "created": 1,
            "object": "text_completion" if completions else "chat.completion",
            "model": "synthetic-model",
            "choices": [choice],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
    )
    if completions:
        provider.create_completion = generation
    else:
        provider.create_chat_completion = generation
    server._clients = [provider]
    app = server.setup_webserver()
    capture_dir = tmp_path / "capture"
    install_model_call_capture(
        app,
        ModelCallCaptureConfig(observability_enabled=True, model_call_capture_dir=capture_dir),
        model_server_name="srv",
        assistant_message_header=b"x-assistant-message-id",
    )
    with TestClient(app) as client:
        received = client.post(
            "/ng-rollout/messages-native/v1/messages",
            json={
                "model": "caller-model",
                "max_tokens": 32,
                "stream": stream,
                "messages": [{"role": "user", "content": "Question"}],
            },
        )
    assert received.status_code == 200, received.text
    generation.assert_awaited_once()
    forwarded = generation.await_args.kwargs
    assert ("prompt" in forwarded) is completions
    assert ("messages" in forwarded) is not completions
    store = CaptureStore(capture_dir)
    [exchange] = store.read("messages-native")
    [call] = read_model_call_records(store, "messages-native")
    return received, exchange, call


def _health_for_messages_call(tmp_path: Path, call: ModelCallRecord, *, bound: bool = True):
    indices = {"_ng_task_index": 0, "_ng_rollout_index": 0}
    result = {
        "response": {
            "output": [{"type": "message", "role": "assistant", "content": "Retained answer."}],
            "usage": {"input_tokens": 3, "output_tokens": 2},
        },
        "ng_trajectory": {
            "task_id": "0",
            "rollout_id": "0-0",
            "turns": [
                {
                    "invocation_id": "root",
                    "task_id": "0",
                    "rollout_id": "0-0",
                    "turn_no": 1,
                    "timestamp": 1.0,
                    "answer": "Retained answer.",
                    "step_count": 1,
                    "model_calls": [{"model_call_id": call.model_call_id if bound else "not-captured"}],
                }
            ],
            "model_calls": [],
        },
        "ng_model_call_capture": {"calls": [call.model_dump(mode="json")]},
    }
    result["ng_trajectory"] = _build_trajectory_record(indices, result).model_dump(mode="json")
    saved = tmp_path / "rollouts.jsonl"
    saved.write_text(json.dumps({**indices, **result}) + "\n")
    before = saved.read_bytes()
    [digest] = run_health_checks(saved, output_dir=tmp_path / "health", workers=1).rollouts
    assert saved.read_bytes() == before
    return digest


@mark.parametrize("stream", [False, True], ids=["json", "sse"])
@mark.parametrize("completions", [False, True], ids=["chat-backend", "completions-backend"])
@mark.parametrize(
    "finish,stop,runaway",
    [
        ("repetition", "repetition_detected", True),
        ("repetition", None, True),
        ("stop", "repetition_detected", True),
        ("stop", 0, False),
        ("stop", 11, False),
        ("stop", None, False),
    ],
)
def test_messages_preserve_native_provider_causes_and_saved_response_population(
    tmp_path: Path, stream: bool, completions: bool, finish: str, stop: str | int | None, runaway: bool
) -> None:
    received, exchange, call = _capture_vllm_messages(
        tmp_path, stream=stream, completions=completions, finish=finish, stop=stop
    )
    if stream:
        events = [json.loads(line[6:]) for line in received.text.splitlines() if line.startswith("data: ")]
        served = next(event["message"] for event in events if event["type"] == "message_start")
        assert served["stop_reason"] is None
        assert served["usage"] == {"input_tokens": 3, "output_tokens": 0}
        [final] = [event for event in events if event["type"] == "message_delta"]
        served = {**served, **final["delta"], "usage": {**served["usage"], **final["usage"]}}
        assert events[-1]["type"] == "message_stop"
        assert [event["delta"]["text"] for event in events if event["type"] == "content_block_delta"] == [
            "Retained answer."
        ]
    else:
        served = received.json()
        assert served["content"] == [{"type": "text", "text": "Retained answer."}]
    assert served["stop_reason"] == "end_turn"
    assert served["usage"] == {"input_tokens": 3, "output_tokens": 2}
    native_finish = "repetition" if finish == "repetition" else None
    for key, value in (("native_stop_reason", stop), ("native_finish_reason", native_finish)):
        assert served.get(key) == value
        assert type(served.get(key)) is type(value)
        assert (key in served) is (value is not None)
        assert exchange["response"].get(key) == value
        assert type(exchange["response"].get(key)) is type(value)
        assert (key in exchange["response"]) is (value is not None)
    if stream:
        assert exchange["response_raw"] == received.text
    else:
        assert exchange["response"] == received.json()
    assert exchange["response"]["content"] == [{"type": "text", "text": "Retained answer."}]
    assert exchange["response"]["stop_reason"] == "end_turn"
    assert exchange["response"]["usage"] == {"input_tokens": 3, "output_tokens": 2}
    assert call.dialect == "messages" and call.finish_reason == "end_turn"
    assert (call.tokens_in, call.tokens_out, call.tokens_total) == (3, 2, 5)
    assert call.tokens_reasoning is None
    digest = _health_for_messages_call(tmp_path, call)
    assert digest.responses == {"selected": [call.model_call_id], "faulted": [call.model_call_id] if runaway else []}
    assert ("model_call_runaway_generation" in {finding.check for finding in digest.findings}) is runaway
    assert not digest.unobserved


def test_messages_repetition_capture_does_not_invent_a_bound_response(tmp_path: Path) -> None:
    _, _, call = _capture_vllm_messages(
        tmp_path, stream=True, completions=False, finish="repetition", stop="repetition_detected"
    )
    digest = _health_for_messages_call(tmp_path, call, bound=False)
    assert digest.responses is None
    assert "model_call_runaway_generation" in digest.unobserved


@mark.parametrize("forwarded", [True, False])
def test_messages_request_forwards_the_effort_of_output_config_when_configured(forwarded: bool) -> None:
    server, client = TestCodexRequests._server(forward_anthropic_reasoning_effort=forwarded)
    client.create_chat_completion = AsyncMock(
        return_value=TestCodexRequests._completion({"role": "assistant", "content": "ok"})
    )
    body = {
        "model": "m",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}],
        "output_config": {"effort": "xhigh"},
    }

    response = TestClient(server.setup_webserver()).post("/v1/messages", json=body)

    assert response.status_code == 200
    assert client.create_chat_completion.await_args.kwargs.get("reasoning_effort") == ("xhigh" if forwarded else None)


def test_forwarding_the_effort_of_a_messages_request_is_refused_when_completions_serve_it() -> None:
    # /v1/completions has no reasoning_effort, so the forwarded effort would be dropped silently.
    with raises(ValueError, match="forward_anthropic_reasoning_effort is not supported: .*/v1/completions"):
        TestCodexRequests._server(forward_anthropic_reasoning_effort=True, use_completions_api=True)


def test_native_responses_route_forwards_the_effort_of_a_messages_request_with_use_completions_api() -> None:
    # is_responses_native serves a Messages request from /v1/responses, which use_completions_api does not change.
    server, client = TestCodexRequests._server(
        forward_anthropic_reasoning_effort=True, is_responses_native=True, use_completions_api=True
    )
    client.create_response = AsyncMock(
        return_value={
            "id": "resp_1",
            "object": "response",
            "created_at": FIXED_TIME,
            "model": "served-model",
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
    )
    body = {
        "model": "m",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}],
        "output_config": {"effort": "xhigh"},
    }

    response = TestClient(server.setup_webserver()).post("/v1/messages", json=body)

    assert response.status_code == 200
    assert client.create_response.await_args.kwargs["reasoning"] == {"effort": "xhigh"}
    client.create_completion.assert_not_called()


@mark.parametrize(
    ("old_name", "new_name"),
    [
        ("VLLMConverter", "ChatCompletionsConverter"),
        ("VLLMConverterResponsesToChatCompletionsState", "ChatCompletionsConverterState"),
    ],
)
def test_converter_aliases_resolve_from_this_module_with_a_warning(old_name: str, new_name: str) -> None:
    # In a fresh interpreter: each old path warns only on its first use in a process.
    code = textwrap.dedent(
        f"""
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            from responses_api_models.vllm_model.app import {old_name} as old
        from nemo_gym.models.chat_completions_converter import {new_name} as new
        assert old is new, (old, new)
        messages = [str(w.message) for w in caught if w.category is DeprecationWarning and "{old_name}`" in str(w.message)]
        assert len(messages) == 1, messages
        (message,) = messages
        assert "chat_completions_converter.{new_name}`" in message, message
        assert "removed in nemo_gym 0.10.0" in message, message
        """
    )
    # The repository root puts responses_api_models on the path, wherever pytest was started.
    subprocess.run([sys.executable, "-c", code], check=True, cwd=PARENT_DIR)


class TestSeparateReasoningInChatReplies:
    """A Chat Completions harness that replays a reasoning field gets the reasoning in one."""

    REASONING = "Plan: read the file before editing."
    TOOL_CALL = {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}
    CHAT_REQUEST = {"model": "served-model", "messages": [{"role": "user", "content": "Fix the bug."}]}

    @classmethod
    def _message(cls, *, content: str | None = "Reading it now.", reasoning_key: str = "reasoning_content") -> dict:
        return {"role": "assistant", "content": content, reasoning_key: cls.REASONING, "tool_calls": [cls.TOOL_CALL]}

    @staticmethod
    def _client(*engine_messages: dict[str, Any], **overrides: Any) -> tuple[TestClient, MagicMock]:
        settings = dict(
            host="0.0.0.0",
            port=8081,
            base_url="http://vllm.test/v1",
            api_key="dummy_key",  # pragma: allowlist secret
            model="served-model",
            entrypoint="",
            name="policy",
            return_token_id_information=False,
            uses_reasoning_parser=True,
            reasoning_field="both",
        )
        config = VLLMModelConfig(**{**settings, **overrides})
        server = VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))
        engine = MagicMock(spec=NeMoGymAsyncOpenAI)

        def reply(**_body: Any) -> dict[str, Any]:
            return {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": FIXED_TIME,
                "model": "served-model",
                "choices": [
                    {"index": index, "finish_reason": "tool_calls", "message": deepcopy(message)}
                    for index, message in enumerate(engine_messages)
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
            }

        engine.create_chat_completion = AsyncMock(side_effect=reply)
        server._clients = [engine]
        return TestClient(server.setup_webserver()), engine

    def test_reasoning_stays_inline_by_default(self) -> None:
        client, _ = self._client(self._message())
        message = client.post("/v1/chat/completions", json=self.CHAT_REQUEST).json()["choices"][0]["message"]
        assert message["content"] == f"<think>{self.REASONING}</think>Reading it now."
        assert "reasoning_content" not in message

    def test_reply_carries_reasoning_apart_from_the_visible_text(self) -> None:
        client, _ = self._client(self._message(), separate_reasoning_in_chat_replies=True)
        message = client.post("/v1/chat/completions", json=self.CHAT_REQUEST).json()["choices"][0]["message"]
        assert message["reasoning_content"] == self.REASONING
        assert message["content"] == "Reading it now."
        assert message["tool_calls"][0]["function"] == self.TOOL_CALL["function"]

    def test_reply_with_reasoning_and_tool_calls_only_has_no_content(self) -> None:
        client, _ = self._client(self._message(content=None), separate_reasoning_in_chat_replies=True)
        message = client.post("/v1/chat/completions", json=self.CHAT_REQUEST).json()["choices"][0]["message"]
        assert message["reasoning_content"] == self.REASONING
        assert message["content"] is None

    def test_tags_inside_the_engine_fields_are_left_as_text(self) -> None:
        # The engine's own split is kept: a closing tag in the reasoning does not end it, and an answer that
        # shows a tag pair keeps it.
        reasoning = "Search for </think> in the template."
        answer = "<think>example</think> is how the template marks reasoning."
        engine_message = {"role": "assistant", "content": answer, "reasoning_content": reasoning}
        client, engine = self._client(engine_message, separate_reasoning_in_chat_replies=True)
        message = client.post("/v1/chat/completions", json=self.CHAT_REQUEST).json()["choices"][0]["message"]
        assert (message["reasoning_content"], message["content"]) == (reasoning, answer)

        # Returned as served, both reach the engine as they were: the quoted pair is not taken for reasoning.
        echoed = {key: message[key] for key in ("role", "content", "reasoning_content")}
        history = [*self.CHAT_REQUEST["messages"], echoed, {"role": "user", "content": "Go on."}]
        assert client.post("/v1/chat/completions", json={"model": "served-model", "messages": history}).is_success
        replayed = engine.create_chat_completion.await_args.kwargs["messages"][1]
        assert (replayed["reasoning_content"], replayed["reasoning"], replayed["content"]) == (
            reasoning,
            reasoning,
            answer,
        )

    @mark.parametrize("no_reasoning", [{}, {"reasoning_content": None}, {"reasoning_content": ""}])
    def test_turn_without_reasoning_keeps_a_tag_pair_in_its_visible_text(self, no_reasoning: dict[str, Any]) -> None:
        # The engine reported no reasoning, so the reply had none and the harness returns none.
        answer = "<think>example</think> is how the template marks reasoning."
        client, engine = self._client(
            {"role": "assistant", "content": answer}, separate_reasoning_in_chat_replies=True
        )
        message = client.post("/v1/chat/completions", json=self.CHAT_REQUEST).json()["choices"][0]["message"]
        assert message["content"] == answer
        assert not message.get("reasoning_content")

        echoed = {"role": "assistant", "content": message["content"], **no_reasoning}
        history = [*self.CHAT_REQUEST["messages"], echoed, {"role": "user", "content": "Go on."}]
        assert client.post("/v1/chat/completions", json={"model": "served-model", "messages": history}).is_success
        replayed = engine.create_chat_completion.await_args.kwargs["messages"][1]
        assert replayed["content"] == answer
        assert not replayed.get("reasoning_content")
        assert not replayed.get("reasoning")

    def test_every_choice_carries_its_reasoning_under_the_same_key(self) -> None:
        # vLLM 0.16.0 and later name the field `reasoning`; the reply names it `reasoning_content` on each choice.
        other_reasoning = "Plan: run the tests first."
        second = {
            **self._message(reasoning_key="reasoning"),
            "content": "Second answer.",
            "reasoning": other_reasoning,
        }
        client, _ = self._client(
            self._message(reasoning_key="reasoning"), second, separate_reasoning_in_chat_replies=True
        )
        choices = client.post("/v1/chat/completions", json={**self.CHAT_REQUEST, "n": 2}).json()["choices"]
        assert [choice["message"]["reasoning_content"] for choice in choices] == [self.REASONING, other_reasoning]
        assert [choice["message"]["content"] for choice in choices] == ["Reading it now.", "Second answer."]
        assert all("reasoning" not in choice["message"] for choice in choices)

    PREFILL_REQUEST = {
        "model": "served-model",
        "messages": [*CHAT_REQUEST["messages"], {"role": "assistant", "content": "Reading"}],
    }
    # The three ways a request ends up continuing its final assistant message.
    CONTINUATION_SETTINGS = {
        "config_flag": ({"continue_final_assistant_message": True}, {}),
        "config_extra_body": ({"extra_body": {"continue_final_message": True, "add_generation_prompt": False}}, {}),
        "request_metadata": (
            {},
            {"metadata": {"extra_body": json.dumps({"continue_final_message": True, "add_generation_prompt": False})}},
        ),
    }

    @mark.parametrize("enabled_by", list(CONTINUATION_SETTINGS))
    @mark.parametrize("reasoning_key", ["reasoning_content", "reasoning"])
    @mark.parametrize("stream", [False, True])
    def test_prefill_continuation_is_served_as_visible_text(
        self, enabled_by: str, reasoning_key: str, stream: bool
    ) -> None:
        # With a trailing assistant prefix the engine reports the text that continues it as reasoning, with no
        # content. It is the answer, not reasoning.
        overrides, request_fields = self.CONTINUATION_SETTINGS[enabled_by]
        engine_message = {"role": "assistant", "content": None, reasoning_key: " it now."}
        client, engine = self._client(engine_message, separate_reasoning_in_chat_replies=True, **overrides)
        response = client.post(
            "/v1/chat/completions", json={**self.PREFILL_REQUEST, **request_fields, "stream": stream}
        )
        assert response.status_code == 200
        assert engine.create_chat_completion.await_args.kwargs["continue_final_message"] is True
        if stream:
            deltas = [
                json.loads(line[len("data: ") :])["choices"][0]["delta"]
                for line in response.text.splitlines()
                if line.startswith("data: {")
            ]
            assert [delta["content"] for delta in deltas if delta.get("content")] == [" it now."]
            assert not any(delta.get("reasoning_content") or delta.get("reasoning") for delta in deltas)
        else:
            message = response.json()["choices"][0]["message"]
            assert message["content"] == " it now."
            assert not message.get("reasoning_content")
            assert "reasoning" not in message

    def test_prefill_continuation_joins_the_engine_split_and_keeps_tool_calls(self) -> None:
        engine_message = {**self._message(content=" now."), "reasoning_content": " it"}
        client, _ = self._client(
            engine_message, separate_reasoning_in_chat_replies=True, continue_final_assistant_message=True
        )
        message = client.post("/v1/chat/completions", json=self.PREFILL_REQUEST).json()["choices"][0]["message"]
        assert message["content"] == " it now."
        assert not message.get("reasoning_content")
        assert message["tool_calls"][0]["function"] == self.TOOL_CALL["function"]

    def test_new_turn_reasoning_stays_apart_when_continuation_is_configured(self) -> None:
        # The request does not end on an assistant message, so nothing is continued.
        client, engine = self._client(
            self._message(), separate_reasoning_in_chat_replies=True, continue_final_assistant_message=True
        )
        message = client.post("/v1/chat/completions", json=self.CHAT_REQUEST).json()["choices"][0]["message"]
        assert "continue_final_message" not in engine.create_chat_completion.await_args.kwargs
        assert (message["reasoning_content"], message["content"]) == (self.REASONING, "Reading it now.")

    def test_streamed_reply_carries_reasoning_in_its_own_delta(self) -> None:
        client, _ = self._client(self._message(), separate_reasoning_in_chat_replies=True)
        response = client.post("/v1/chat/completions", json={**self.CHAT_REQUEST, "stream": True})
        assert response.status_code == 200
        deltas = [
            json.loads(line[len("data: ") :])["choices"][0]["delta"]
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]
        assert [delta["reasoning_content"] for delta in deltas if "reasoning_content" in delta] == [self.REASONING]
        assert [delta["content"] for delta in deltas if delta.get("content")] == ["Reading it now."]

    def test_replayed_reasoning_field_reaches_the_engine_as_reasoning(self) -> None:
        # The second request of a harness that returns the served assistant message as it received it.
        client, engine = self._client(self._message(content=None), separate_reasoning_in_chat_replies=True)
        served = client.post("/v1/chat/completions", json=self.CHAT_REQUEST).json()["choices"][0]["message"]
        echoed = {key: served[key] for key in ("role", "content", "reasoning_content", "tool_calls")}
        history = [
            *self.CHAT_REQUEST["messages"],
            echoed,
            {"role": "tool", "tool_call_id": "call_1", "content": "def f(): ..."},
        ]
        second = client.post("/v1/chat/completions", json={"model": "served-model", "messages": history})
        assert second.status_code == 200
        assistant = engine.create_chat_completion.await_args.kwargs["messages"][1]
        assert assistant["reasoning_content"] == self.REASONING
        assert assistant["reasoning"] == self.REASONING

    def test_responses_requests_still_get_a_reasoning_item(self) -> None:
        client, _ = self._client(self._message(), separate_reasoning_in_chat_replies=True)
        response = client.post("/v1/responses", json={"input": "Fix the bug."})
        assert response.status_code == 200
        reasoning = [item for item in response.json()["output"] if item["type"] == "reasoning"]
        assert [summary["text"] for item in reasoning for summary in item["summary"]] == [self.REASONING]

    def test_needs_the_reasoning_parser_and_the_chat_path(self) -> None:
        with raises(ValueError, match="separate_reasoning_in_chat_replies needs uses_reasoning_parser"):
            self._client(separate_reasoning_in_chat_replies=True, uses_reasoning_parser=False)
        with raises(ValueError, match="requires use_completions_api=false"):
            self._client(separate_reasoning_in_chat_replies=True, use_completions_api=True)
