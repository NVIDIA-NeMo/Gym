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
"""Unit tests for the shared Responses API <-> Chat Completions converter."""

import json
import logging
from copy import deepcopy
from types import SimpleNamespace

import pytest
from openai.types.completion_usage import CompletionTokensDetails, CompletionUsage, PromptTokensDetails
from pydantic import ValidationError

from nemo_gym.core.responses_api_types import (
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymChatCompletionMessage,
    NeMoGymChatCompletionMessageToolCall,
    NeMoGymChoice,
    NeMoGymEasyInputMessage,
    NeMoGymFunction,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseFunctionWebSearch,
    NeMoGymResponseInputText,
    NeMoGymResponseInputTokensDetails,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputMessageForTraining,
    NeMoGymResponseOutputRefusal,
    NeMoGymResponseOutputText,
    NeMoGymResponseOutputTokensDetails,
    NeMoGymResponseReasoningItem,
    NeMoGymResponseUsage,
    NeMoGymSummary,
    training_variant_of,
)
from nemo_gym.models.chat_completions_converter import (
    ChatCompletionsConverter,
    ChatCompletionsConverterState,
    _usage_detail,
    chat_completion_usage_to_response_usage,
    split_responses_input_output_items,
)
from nemo_gym.trajectory.model_call_record import _cache_signal, extract_token_stats


FIXED_UUID = "123"


@pytest.mark.parametrize(
    "metrics",
    [
        None,
        {"speculative_decoding": None},
        {
            "speculative_decoding": {
                "num_spec_steps": 4,
                "num_draft_tokens": 12,
                "num_accepted_draft_tokens": 9,
                "num_spec_tokens": 3,
                "acceptance_histogram": [1, 0, 0, 3],
                "per_step_accepted": [0, 3, 3, 3],
                "per_step_drafted": [3, 3, 3, 3],
            },
            "time_to_first_token": 0.5,
        },
    ],
)
def test_provider_metrics_survive_response_conversion(converter, metrics):
    completion = NeMoGymChatCompletion.model_validate(
        {
            "id": "chatcmpl-metrics",
            "created": 123,
            "model": "test",
            "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            "metrics": metrics,
        }
    )
    response = converter.chat_completion_to_response(
        NeMoGymResponseCreateParamsNonStreaming(input="test", model="test"), completion
    )
    assert NeMoGymResponse.model_validate_json(response.model_dump_json()).metrics == metrics


class FakeUUID:
    hex = FIXED_UUID


@pytest.fixture
def converter() -> ChatCompletionsConverter:
    return ChatCompletionsConverter(return_token_id_information=False)


@pytest.fixture(autouse=True)
def _fixed_uuid(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("nemo_gym.models.chat_completions_converter.uuid4", lambda: FakeUUID())


def test_usage_detail_ignores_ambiguous_top_level_names():
    usage = {"cached_tokens": 99, "cached_input_tokens": 7, "reasoning_tokens": 88, "reasoning_output_tokens": 3}
    assert _usage_detail(usage, "prompt_tokens_details", "cached_tokens", "cached_input_tokens") == 7
    assert _usage_detail(usage, "completion_tokens_details", "reasoning_tokens", "reasoning_output_tokens") == 3


def test_chat_completion_usage_to_response_usage():
    assert chat_completion_usage_to_response_usage(None) is None

    usage = chat_completion_usage_to_response_usage(
        CompletionUsage(
            prompt_tokens=300,
            completion_tokens=1400,
            total_tokens=1701,
            prompt_tokens_details=PromptTokensDetails(cached_tokens=100),
            completion_tokens_details=CompletionTokensDetails(reasoning_tokens=1200),
        )
    )

    # The provider total is kept as reported, not recomputed from prompt + completion.
    assert usage.model_dump() == {
        "input_tokens": 300,
        "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": None},
        "output_tokens": 1400,
        "output_tokens_details": {"reasoning_tokens": 1200},
        "total_tokens": 1701,
    }


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        ({"cache_creation_input_tokens": 60}, 60),
        ({"cache_creation_input_tokens": 9, "prompt_tokens_details": {"cache_write_tokens": 60}}, 9),
        ({"cache_creation_input_tokens": 0, "prompt_tokens_details": {"cache_write_tokens": 60}}, 0),
        ({"prompt_tokens_details": {"cache_write_tokens": 60}}, 60),
        ({"prompt_tokens_details": {"cache_creation_tokens": 7}}, 7),
        ({"prompt_tokens_details": {"cache_creation_tokens": 0}}, 0),
        ({"prompt_tokens_details": {"cache_write_tokens": 60, "cache_creation_tokens": 7}}, 60),
        ({"prompt_tokens_details": {"cached_tokens": 4}}, None),
        ({"prompt_tokens_details": {"cache_write_tokens": -1}}, None),
        ({"prompt_tokens_details": {"cache_write_tokens": True}}, None),
        ({"prompt_tokens_details": {"cache_write_tokens": "60"}}, None),
        ({"prompt_tokens_details": {"cache_write_tokens": 60.0}}, None),
        ({"prompt_tokens_details": {"cache_write_tokens": True, "cache_creation_tokens": 7}}, 7),
        ({"cache_creation_input_tokens": "60"}, None),
        ({"cache_creation_input_tokens": True}, None),
        ({"prompt_tokens_details": {"cache_creation_tokens": "7"}}, None),
        ({"prompt_tokens_details": {"cache_creation_tokens": True}}, None),
    ],
    ids=[
        "anthropic",
        "anthropic wins over openai",
        "anthropic zero wins over openai",
        "openai",
        "litellm",
        "litellm zero",
        "openai wins over litellm",
        "none reported",
        "openai negative",
        "openai boolean",
        "openai string",
        "openai float",
        "openai boolean falls through to litellm",
        "anthropic string",
        "anthropic boolean",
        "litellm string",
        "litellm boolean",
    ],
)
def test_converted_usage_counts_the_cache_writes_the_provider_reported(reported, expected):
    raw_usage = {"prompt_tokens": 300, "completion_tokens": 20, "total_tokens": 320} | reported
    completion = NeMoGymChatCompletion.model_validate(
        {
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": raw_usage,
        }
    )

    converted = chat_completion_usage_to_response_usage(completion.usage)

    assert converted.input_tokens_details.cache_write_tokens == expected
    # The model-call records of the provider's call and of the converted response count the same writes.
    assert extract_token_stats(raw_usage)["cache_creation_tokens"] == expected
    assert extract_token_stats(converted.model_dump())["cache_creation_tokens"] == expected


def test_usage_detail_prefers_nested_details_in_mappings():
    usage = {
        "prompt_tokens_details": {"cached_tokens": 5},
        "cached_input_tokens": 7,
    }

    assert _usage_detail(usage, "prompt_tokens_details", "cached_tokens", "cached_input_tokens") == 5


@pytest.mark.parametrize("count", [None, 0, 7])
def test_chat_cache_write_usage_preserves_reported_counts(count: int | None) -> None:
    details = {} if count is None else {"cache_write_tokens": count}
    usage = CompletionUsage(prompt_tokens=11, completion_tokens=3, total_tokens=99, prompt_tokens_details=details)

    converted = chat_completion_usage_to_response_usage(usage)

    assert converted.input_tokens_details.cache_write_tokens == count
    assert (converted.input_tokens, converted.output_tokens, converted.total_tokens) == (11, 3, 99)


# ===========================================================================
# Reasoning helpers
# ===========================================================================


def test_wrap_reasoning_in_think_tags_filters_empty():
    assert ChatCompletionsConverter._wrap_reasoning_in_think_tags(["a", "", "b"]) == "<think>a</think><think>b</think>"
    assert ChatCompletionsConverter._wrap_reasoning_in_think_tags([]) == ""


def test_extract_reasoning_from_content(converter: ChatCompletionsConverter):
    matches, cleaned = converter._extract_reasoning_from_content(
        "before<think>thought 1</think>middle<think>thought 2</think>after"
    )
    assert matches == ["thought 1", "thought 2"]
    assert cleaned == "beforemiddleafter"

    matches, cleaned = converter._extract_reasoning_from_content("no reasoning here")
    assert matches == []
    assert cleaned == "no reasoning here"


# ===========================================================================
# ChatCompletionsConverterState.flush_assistant
# ===========================================================================


def test_flush_assistant_noop_on_empty_buffer():
    state = ChatCompletionsConverterState(return_token_id_information=False)
    state.flush_assistant()
    assert state.messages == []


def test_flush_assistant_emits_plain_message():
    state = ChatCompletionsConverterState(return_token_id_information=False)
    state.content_buffer = "hello"
    state.flush_assistant()
    assert len(state.messages) == 1
    assert state.messages[0]["role"] == "assistant"
    assert state.messages[0]["content"] == "hello"
    # Buffers are reset after a flush.
    assert state.content_buffer == ""
    assert state.tool_calls_buffer == []


def test_flush_assistant_emits_training_message_when_token_info_present():
    state = ChatCompletionsConverterState(return_token_id_information=True)
    state.content_buffer = "hello"
    from nemo_gym.core.responses_api_types import TokenIDLogProbMixin

    state.token_information = TokenIDLogProbMixin(
        prompt_token_ids=[1, 2],
        generation_token_ids=[3],
        generation_log_probs=[-0.1],
    )
    state.flush_assistant()
    assert state.messages[0]["prompt_token_ids"] == [1, 2]
    assert state.messages[0]["generation_token_ids"] == [3]
    assert state.token_information is None


def test_flush_assistant_clears_token_info_when_no_assistant_is_buffered():
    state = ChatCompletionsConverterState(
        return_token_id_information=True,
        token_information={
            "prompt_token_ids": [1],
            "generation_token_ids": [2],
            "generation_log_probs": [-0.1],
        },
    )

    state.flush_assistant()

    assert state.messages == []
    assert state.token_information is None


# ===========================================================================
# responses_to_chat_completion_create_params
# ===========================================================================


def test_responses_to_chat_completion_string_input(converter: ChatCompletionsConverter):
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(input="just a string")
    )
    assert params.messages == [{"role": "user", "content": [{"type": "text", "text": "just a string"}]}]


def test_responses_to_chat_completion_all_message_roles(converter: ChatCompletionsConverter):
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                NeMoGymEasyInputMessage(role="system", content="sys", type="message"),
                NeMoGymEasyInputMessage(role="developer", content="dev", type="message"),
                NeMoGymEasyInputMessage(role="user", content="usr", type="message"),
                # type is inferred from the presence of a role.
                NeMoGymEasyInputMessage(role="user", content="no type given"),
                NeMoGymEasyInputMessage(
                    role="assistant",
                    content=[NeMoGymResponseInputText(text="assistant content", type="input_text")],
                    type="message",
                ),
            ]
        )
    )
    roles = [m["role"] for m in params.messages]
    assert roles == ["system", "developer", "user", "user", "assistant"]
    assert params.messages[-1]["content"] == "assistant content"


def test_responses_to_chat_completion_instructions_become_leading_system_message(converter: ChatCompletionsConverter):
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            instructions="you are a coding agent",
            input=[NeMoGymEasyInputMessage(role="user", content="usr", type="message")],
        )
    )
    # instructions are inserted before any input-derived messages (Responses API semantics)
    assert params.messages[0] == {"role": "system", "content": "you are a coding agent"}
    assert [m["role"] for m in params.messages] == ["system", "user"]


def test_responses_to_chat_completion_instructions_fold_leading_system_and_developer(
    converter: ChatCompletionsConverter,
):
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            instructions="you are a coding agent",
            input=[
                NeMoGymEasyInputMessage(role="system", content="sys", type="message"),
                NeMoGymEasyInputMessage(role="developer", content="dev", type="message"),
                NeMoGymEasyInputMessage(role="user", content="usr", type="message"),
            ],
        )
    )
    # chat backends commonly admit a single system message at position 0, so the leading run of
    # system/developer messages is folded into the instructions message
    assert params.messages[0] == {"role": "system", "content": "you are a coding agent\n\nsys\n\ndev"}
    assert [m["role"] for m in params.messages] == ["system", "user"]


def test_explicit_prompt_cache_breakpoints_survive_the_chat_conversion(converter: ChatCompletionsConverter):
    mark = {"mode": "explicit"}
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "task", "prompt_cache_breakpoint": mark},
                        {"type": "input_text", "text": "context"},
                    ],
                },
                {"type": "function_call", "call_id": "call_1", "name": "run", "arguments": "{}"},
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [{"type": "input_text", "text": "ok", "prompt_cache_breakpoint": mark}],
                },
            ],
            prompt_cache_options={"mode": "explicit"},
        )
    )

    assert params.prompt_cache_options == {"mode": "explicit"}
    assert params.messages[0]["content"] == [
        {"type": "text", "text": "task", "prompt_cache_breakpoint": mark},
        {"type": "text", "text": "context"},
    ]
    assert params.messages[-1]["content"] == [{"type": "text", "text": "ok", "prompt_cache_breakpoint": mark}]


@pytest.mark.parametrize("inline_tool_output_images", [True, False], ids=["inlined", "placeholder"])
def test_a_breakpoint_on_an_image_part_survives_the_chat_conversion(inline_tool_output_images: bool):
    mark = {"mode": "explicit"}
    url = "data:image/png;base64,AAAA"
    converter = ChatCompletionsConverter(
        return_token_id_information=False, inline_tool_output_images=inline_tool_output_images
    )
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "look"},
                        {"type": "input_image", "image_url": url, "detail": "auto", "prompt_cache_breakpoint": mark},
                    ],
                },
                {"type": "function_call", "call_id": "call_1", "name": "view", "arguments": "{}"},
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [
                        {"type": "input_image", "image_url": url, "detail": "auto", "prompt_cache_breakpoint": mark}
                    ],
                },
            ],
            prompt_cache_options={"mode": "explicit"},
        ),
        # Without inlining, a tool output image becomes a text placeholder only when dropping is allowed.
        drop_unrepresentable_request_fields=not inline_tool_output_images,
    )

    image = {"type": "image_url", "image_url": {"url": url, "detail": "auto"}, "prompt_cache_breakpoint": mark}
    assert params.messages[0]["content"][-1] == image
    placeholder = {"type": "text", "text": "[image omitted from tool output]", "prompt_cache_breakpoint": mark}
    assert params.messages[-1]["content"] == [image if inline_tool_output_images else placeholder]


def test_a_breakpoint_on_assistant_history_text_marks_the_assistant_message(converter: ChatCompletionsConverter):
    mark = {"mode": "explicit"}
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {"role": "user", "content": "task"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "input_text", "text": "first "},
                        {"type": "input_text", "text": "history", "prompt_cache_breakpoint": mark},
                    ],
                },
                {"role": "user", "content": "next"},
                {"role": "assistant", "content": [{"type": "input_text", "text": "plain"}]},
                {"role": "user", "content": "last"},
            ],
            prompt_cache_options={"mode": "explicit"},
        )
    )

    assert params.prompt_cache_options == {"mode": "explicit"}
    marked, plain = (message for message in params.messages if message["role"] == "assistant")
    assert marked["content"] == [{"type": "text", "text": "first history", "prompt_cache_breakpoint": mark}]
    # An assistant message without a breakpoint keeps its string content.
    assert plain["content"] == "plain"


def test_a_breakpoint_in_the_folded_leading_messages_marks_the_whole_system_message(
    converter: ChatCompletionsConverter,
):
    mark = {"mode": "explicit"}
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            instructions="you are a coding agent",
            input=[
                {"role": "system", "content": "sys"},
                {
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "dev", "prompt_cache_breakpoint": mark}],
                },
                {"role": "user", "content": "usr"},
            ],
        )
    )

    # One text part with the same joined text, so a template that joins parts renders it unchanged.
    assert params.messages[0] == {
        "role": "system",
        "content": [{"type": "text", "text": "you are a coding agent\n\nsys\n\ndev", "prompt_cache_breakpoint": mark}],
    }
    assert [m["role"] for m in params.messages] == ["system", "user"]


def test_responses_to_chat_completion_instructions_fold_joins_message_parts_with_a_newline(
    converter: ChatCompletionsConverter,
):
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            instructions="you are a coding agent",
            input=[
                NeMoGymEasyInputMessage(
                    role="developer",
                    content=[
                        {"type": "input_text", "text": "first"},
                        {"type": "input_text", "text": ""},
                        {"type": "input_text", "text": "second"},
                    ],
                    type="message",
                ),
                NeMoGymEasyInputMessage(role="user", content="usr", type="message"),
            ],
        )
    )
    assert params.messages[0] == {"role": "system", "content": "you are a coding agent\n\nfirst\nsecond"}


def test_responses_to_chat_completion_no_instructions_adds_no_message(converter: ChatCompletionsConverter):
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[NeMoGymEasyInputMessage(role="user", content="usr", type="message")]
        )
    )
    assert [m["role"] for m in params.messages] == ["user"]


def test_responses_to_chat_completion_input_image_part(
    converter: ChatCompletionsConverter,
):
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {
                    "role": "user",
                    "type": "message",
                    "content": [
                        {"type": "input_text", "text": "what is this?"},
                        {"type": "input_image", "image_url": "http://img", "detail": "high"},
                    ],
                }
            ]
        )
    )
    parts = params.messages[0]["content"]
    assert {"type": "text", "text": "what is this?"} in parts
    assert {"type": "image_url", "image_url": {"url": "http://img", "detail": "high"}} in parts


def test_responses_to_chat_completion_empty_image_url_raises(
    converter: ChatCompletionsConverter,
):
    with pytest.raises(ValueError, match="requires a non-empty image_url"):
        converter._format_message(
            {
                "role": "user",
                "content": [{"type": "input_image", "image_url": ""}],
            },
            ChatCompletionsConverterState(return_token_id_information=False),
        )


@pytest.mark.parametrize(
    ("video_field", "video_url"),
    [
        ("video_url", "file:///videos/example.mp4"),
        ("video_url", {"url": "https://example.com/video.mp4"}),
        ("video", "file:///videos/example.mp4"),
    ],
)
def test_responses_to_chat_completion_video_part(
    converter: ChatCompletionsConverter,
    video_field: str,
    video_url: object,
):
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {
                    "role": "user",
                    "type": "message",
                    "content": [
                        {"type": "input_text", "text": "what happens?"},
                        {"type": "input_video", video_field: video_url},
                    ],
                }
            ]
        )
    )

    expected_url = video_url["url"] if isinstance(video_url, dict) else video_url
    assert params.messages[0]["content"] == [
        {"type": "text", "text": "what happens?"},
        {"type": "video_url", "video_url": {"url": expected_url}},
    ]


def test_responses_to_chat_completion_empty_video_url_raises(
    converter: ChatCompletionsConverter,
):
    with pytest.raises(ValueError, match="requires a non-empty URL"):
        converter._format_message(
            {
                "role": "user",
                "content": [{"type": "input_video", "video_url": ""}],
            },
            ChatCompletionsConverterState(return_token_id_information=False),
        )


def test_responses_video_schema_preserves_mixed_sdk_items_as_dicts():
    request = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {
                "role": "user",
                "type": "message",
                "content": [
                    {"type": "input_file", "file_url": "https://example.com/context.txt"},
                    {"type": "input_video", "video_url": "https://example.com/video.mp4"},
                ],
            }
        ]
    )

    content = request.input[0].content
    assert isinstance(content[0], dict)
    assert isinstance(content[1], dict)
    assert content[0]["type"] == "input_file"
    assert content[1]["type"] == "input_video"


@pytest.mark.parametrize(
    "video_part",
    [
        {"type": "input_video"},
        {"type": "input_video", "video_url": "", "video": "https://example.com/video.mp4"},
        {
            "type": "input_video",
            "video_url": "https://example.com/a.mp4",
            "video": "https://example.com/b.mp4",
        },
        {"type": "input_video", "video_url": {"url": ""}},
    ],
)
def test_responses_video_schema_requires_exactly_one_nonempty_source(video_part: dict):
    with pytest.raises(ValueError, match="exactly one|non-empty URL"):
        NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "type": "message", "content": [video_part]}])


def test_responses_schema_rejects_chat_style_media_aliases():
    with pytest.raises(ValueError):
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {
                    "role": "user",
                    "type": "message",
                    "content": [{"type": "video_url", "video_url": "https://example.com/video.mp4"}],
                }
            ]
        )


def test_chat_schema_accepts_only_canonical_video_url():
    request = NeMoGymChatCompletionCreateParamsNonStreaming(
        messages=[
            {
                "role": "user",
                "content": [{"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}],
            }
        ]
    )
    assert request.messages[0]["content"][0]["type"] == "video_url"

    with pytest.raises(ValueError):
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "input_video", "video_url": "https://example.com/video.mp4"}],
                }
            ]
        )


@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_image", "file_id": "file_123", "detail": "high"},
        {"type": "input_image", "image_url": "http://img", "detail": "original"},
    ],
    ids=["file_id", "original_detail"],
)
def test_responses_to_chat_completion_rejects_unrepresentable_input_images(
    converter: ChatCompletionsConverter, part: dict
):
    params = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "type": "message", "content": [part]}])

    with pytest.raises(NotImplementedError):
        converter.responses_to_chat_completion_create_params(params)


def test_responses_to_chat_completion_unsupported_part_raises(converter: ChatCompletionsConverter):
    # Exercise the converter directly with an unsupported content part type. A raw
    # ResponseCreateParams would reject this at schema-validation time, so we call the
    # message formatter directly to cover the converter's own guard.
    with pytest.raises(NotImplementedError):
        converter._format_message(
            {"role": "user", "content": [{"type": "input_audio", "text": "x"}]},
            ChatCompletionsConverterState(return_token_id_information=False),
        )


def test_responses_to_chat_completion_assistant_invalid_content_raises(converter: ChatCompletionsConverter):
    with pytest.raises(NotImplementedError):
        converter._format_message(
            {"role": "assistant", "content": 42},
            ChatCompletionsConverterState(return_token_id_information=False),
        )


def test_responses_to_chat_completion_preserves_assistant_refusal(converter: ChatCompletionsConverter):
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                NeMoGymResponseOutputMessage(
                    id="msg_refusal",
                    role="assistant",
                    status="completed",
                    content=[NeMoGymResponseOutputRefusal(refusal="I cannot answer.")],
                ),
                NeMoGymEasyInputMessage(role="user", content="Why?"),
            ]
        )
    )

    assert params.messages[0]["role"] == "assistant"
    assert params.messages[0]["content"] is None
    assert params.messages[0]["refusal"] == "I cannot answer."


def test_responses_to_chat_completion_function_call_and_output(converter: ChatCompletionsConverter):
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {"role": "user", "type": "message", "content": "call a tool"},
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city": "nyc"}',
                },
                {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
            ]
        )
    )
    # user message, assistant message with tool call, tool result
    assert params.messages[0]["role"] == "user"
    assistant_msg = params.messages[1]
    assert assistant_msg["role"] == "assistant"
    assert assistant_msg["tool_calls"][0]["id"] == "call_1"
    assert assistant_msg["tool_calls"][0]["function"]["name"] == "get_weather"
    tool_msg = params.messages[2]
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "call_1"
    assert tool_msg["content"] == "sunny"


def test_responses_to_chat_completion_preserves_structured_function_output_text(converter: ChatCompletionsConverter):
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [
                        {"type": "input_text", "text": "first"},
                        {"type": "input_text", "text": "second"},
                    ],
                }
            ]
        )
    )

    assert params.messages == [
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "first"},
                {"type": "text", "text": "second"},
            ],
        }
    ]


@pytest.mark.parametrize(
    ("output", "unsupported_type"),
    [
        ([{"type": "input_image", "file_id": "file_123"}], "input_image"),
        ([{"type": "input_file", "file_id": "file_123"}], "input_file"),
    ],
)
def test_responses_to_chat_completion_rejects_unrepresentable_function_output(
    converter: ChatCompletionsConverter, output: list[dict], unsupported_type: str
):
    responses_params = NeMoGymResponseCreateParamsNonStreaming(
        input=[{"type": "function_call_output", "call_id": "call_1", "output": output}]
    )

    with pytest.raises(
        NotImplementedError,
        match=rf"Chat tool messages cannot represent content part type\(s\) '{unsupported_type}'",
    ):
        converter.responses_to_chat_completion_create_params(responses_params)


def test_responses_to_chat_completion_renders_a_function_output_image_as_a_placeholder(
    converter: ChatCompletionsConverter, caplog
):
    # With the switch on, an image a tool returned becomes a neutral text placeholder in the tool
    # message, so the conversion succeeds and the text parts around it keep their positions. The
    # drop is logged at debug like the other drops: the whole transcript is re-converted on every
    # later turn, so a warning would repeat for the rest of the rollout.
    responses_params = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [
                    {"type": "input_text", "text": "Rendered the plot."},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "auto"},
                    {"type": "input_text", "text": "The axes are labeled."},
                ],
            }
        ]
    )

    with caplog.at_level(logging.DEBUG, logger="nemo_gym.models.chat_completions_converter"):
        params = converter.responses_to_chat_completion_create_params(
            responses_params, drop_unrepresentable_request_fields=True
        )

    (tool_message,) = params.messages
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_1"
    assert tool_message["content"] == [
        {"type": "text", "text": "Rendered the plot."},
        {"type": "text", "text": "[image omitted from tool output]"},
        {"type": "text", "text": "The axes are labeled."},
    ]
    image_records = [r for r in caplog.records if "text placeholder" in r.getMessage()]
    assert [r.levelno for r in image_records] == [logging.DEBUG]


def test_responses_to_chat_completion_still_rejects_other_function_output_parts_when_dropping(
    converter: ChatCompletionsConverter,
):
    """The switch covers image parts only; every other part type still fails the conversion."""
    responses_params = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [{"type": "input_file", "file_id": "file_123"}],
            }
        ]
    )

    with pytest.raises(
        NotImplementedError,
        match=r"Chat tool messages cannot represent content part type\(s\) 'input_file'",
    ):
        converter.responses_to_chat_completion_create_params(
            responses_params, drop_unrepresentable_request_fields=True
        )


PNG_URL = "data:image/png;base64,iVBORw0KGgo="


def _tool_output_params(*parts: dict) -> NeMoGymResponseCreateParamsNonStreaming:
    return NeMoGymResponseCreateParamsNonStreaming(
        input=[{"type": "function_call_output", "call_id": "call_1", "output": list(parts)}]
    )


@pytest.fixture
def inlining_converter() -> ChatCompletionsConverter:
    return ChatCompletionsConverter(return_token_id_information=False, inline_tool_output_images=True)


@pytest.mark.parametrize(
    ("inline_tool_output_images", "expected_part"),
    [
        (False, {"type": "text", "text": "[image omitted from tool output]"}),
        (True, {"type": "image_url", "image_url": {"url": PNG_URL, "detail": "high"}}),
    ],
)
def test_format_function_call_output_defaults_to_converter_image_policy(
    inline_tool_output_images: bool, expected_part: dict
) -> None:
    converter = ChatCompletionsConverter(
        return_token_id_information=False, inline_tool_output_images=inline_tool_output_images
    )
    state = ChatCompletionsConverterState(return_token_id_information=False)
    output = [{"type": "input_image", "image_url": PNG_URL, "detail": "high"}]

    converter._format_function_call_output(
        {"type": "function_call_output", "call_id": "call_1", "output": output},
        state,
        drop_unrepresentable_request_fields=True,
    )

    assert state.messages == [{"role": "tool", "tool_call_id": "call_1", "content": [expected_part]}]


def test_inline_tool_output_images_keeps_each_image_in_the_tool_message(inlining_converter: ChatCompletionsConverter):
    params = inlining_converter.responses_to_chat_completion_create_params(
        _tool_output_params(
            {"type": "input_text", "text": "plot:"},
            {"type": "input_image", "image_url": PNG_URL, "detail": "high"},
            {"type": "input_image", "image_url": PNG_URL},
        )
    )

    assert params.messages == [
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "plot:"},
                {"type": "image_url", "image_url": {"url": PNG_URL, "detail": "high"}},
                {"type": "image_url", "image_url": {"url": PNG_URL, "detail": "auto"}},
            ],
        }
    ]


def test_inline_tool_output_images_takes_precedence_over_the_placeholder(inlining_converter: ChatCompletionsConverter):
    # The Codex CLI needs drop_unrepresentable_request_fields for its other fields; its images still reach the model.
    params = inlining_converter.responses_to_chat_completion_create_params(
        _tool_output_params({"type": "input_image", "image_url": PNG_URL, "detail": "high"}),
        drop_unrepresentable_request_fields=True,
    )

    assert params.messages[0]["content"] == [{"type": "image_url", "image_url": {"url": PNG_URL, "detail": "high"}}]


def test_inline_tool_output_images_sends_original_detail_as_high(inlining_converter: ChatCompletionsConverter):
    # The Codex CLI's view_image with detail "original" (full resolution), which Chat Completions lacks.
    params = inlining_converter.responses_to_chat_completion_create_params(
        _tool_output_params({"type": "input_image", "image_url": PNG_URL, "detail": "original"})
    )

    assert params.messages[0]["content"] == [{"type": "image_url", "image_url": {"url": PNG_URL, "detail": "high"}}]


def test_inline_tool_output_images_rejects_an_image_without_a_url(inlining_converter: ChatCompletionsConverter):
    with pytest.raises(NotImplementedError, match="file_id"):
        inlining_converter.responses_to_chat_completion_create_params(
            _tool_output_params({"type": "input_image", "file_id": "file_123"})
        )


def test_inline_tool_output_images_leaves_other_parts_unrepresentable(inlining_converter: ChatCompletionsConverter):
    with pytest.raises(NotImplementedError, match=r"content part type\(s\) 'input_file'$"):
        inlining_converter.responses_to_chat_completion_create_params(
            _tool_output_params(
                {"type": "input_image", "image_url": PNG_URL}, {"type": "input_file", "file_id": "file_123"}
            )
        )


def test_responses_to_chat_completion_plain_assistant_turn_omits_tool_calls(converter: ChatCompletionsConverter):
    """A plain assistant turn must not carry `tool_calls: []`.

    OpenAI rejects an empty array outright ("empty array. Expected an array with minimum
    length 1"), which breaks any dataset row that carries conversation history.
    """
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "bye"},
            ]
        )
    )
    assistant_msg = params.messages[1]
    assert assistant_msg["content"] == "hello"
    assert "tool_calls" not in assistant_msg


def test_responses_to_chat_completion_chat_shaped_tool_turn(converter: ChatCompletionsConverter):
    """Chat-Completions-shaped tool turns embedded in `input` convert without loss.

    Datasets that carry pre-canned tool turns (e.g. IHEval) express them as an assistant
    message with `tool_calls` and no `content` key at all, followed by a `role: "tool"`
    result, rather than as `function_call`/`function_call_output` items.
    """
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {"role": "user", "content": "call a tool"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "nyc"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "sunny"},
            ]
        )
    )
    assert [m["role"] for m in params.messages] == ["user", "assistant", "tool"]
    assistant_msg = params.messages[1]
    assert assistant_msg["content"] is None
    assert assistant_msg["tool_calls"] == [
        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "nyc"}'}}
    ]
    tool_msg = params.messages[2]
    assert tool_msg["tool_call_id"] == "call_1"
    assert tool_msg["content"] == "sunny"


def test_responses_to_chat_completion_reasoning_prepended(converter: ChatCompletionsConverter):
    reasoning = NeMoGymResponseReasoningItem(
        id="rs_1",
        type="reasoning",
        status="completed",
        summary=[NeMoGymSummary(type="summary_text", text="thinking...")],
    )
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                reasoning.model_dump(),
                {"role": "assistant", "type": "message", "content": "the answer"},
            ]
        )
    )
    assert params.messages[0]["content"] == "<think>thinking...</think>the answer"


def test_responses_to_chat_completion_reasoning_without_summary_is_noop(converter: ChatCompletionsConverter):
    reasoning = NeMoGymResponseReasoningItem(id="rs_1", type="reasoning", status="completed", summary=[])
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                reasoning.model_dump(),
                {"role": "assistant", "type": "message", "content": "the answer"},
            ]
        )
    )
    assert params.messages[0]["content"] == "the answer"


@pytest.mark.parametrize(
    "extra_content",
    [
        {"encrypted_content": "opaque-content"},
        {"content": [{"type": "reasoning_text", "text": "Do not discard this reasoning"}]},
    ],
)
def test_reasoning_content_without_chat_representation_is_rejected(
    converter: ChatCompletionsConverter, extra_content: dict
) -> None:
    params = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Keep this summary too"}],
                **extra_content,
            }
        ]
    )
    with pytest.raises(NotImplementedError, match="reasoning content/encrypted_content cannot be preserved"):
        converter.responses_to_chat_completion_create_params(params)


def test_responses_to_chat_completion_model_and_max_tokens_and_tools(converter: ChatCompletionsConverter):
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input="hi",
            model="my-model",
            max_output_tokens=128,
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {}},
                    "strict": True,
                }
            ],
        )
    )
    assert params.model == "my-model"
    assert params.max_tokens == 128
    assert params.tools[0]["type"] == "function"
    assert params.tools[0]["function"]["name"] == "get_weather"
    assert params.tools[0]["function"]["strict"] is True


@pytest.mark.parametrize(
    "tool",
    [
        {
            "type": "function",
            "name": "get_weather",
            "parameters": {},
            "strict": True,
            "defer_loading": True,
        },
        {
            "type": "custom",
            "name": "shell",
            "defer_loading": True,
        },
    ],
    ids=["function", "custom"],
)
def test_responses_to_chat_completion_rejects_deferred_tool(converter: ChatCompletionsConverter, tool: dict):
    params = NeMoGymResponseCreateParamsNonStreaming(input="hi", tools=[tool])

    with pytest.raises(NotImplementedError, match="defer_loading"):
        converter.responses_to_chat_completion_create_params(params)


@pytest.mark.parametrize(
    ("chat_tool", "responses_tool"),
    [
        (
            {"type": "function", "function": {"name": "get_weather"}},
            {"type": "function", "name": "get_weather", "parameters": None, "strict": None},
        ),
        (
            {"type": "custom", "custom": {"name": "shell", "description": "Run a command"}},
            {"type": "custom", "name": "shell", "description": "Run a command"},
        ),
        (
            {
                "type": "custom",
                "custom": {
                    "name": "parser",
                    "format": {
                        "type": "grammar",
                        "grammar": {
                            "definition": "start: WORD",
                            "syntax": "lark",
                        },
                    },
                },
            },
            {
                "type": "custom",
                "name": "parser",
                "format": {
                    "type": "grammar",
                    "definition": "start: WORD",
                    "syntax": "lark",
                },
            },
        ),
    ],
    ids=["minimal_function", "custom", "custom_grammar"],
)
def test_tool_definitions_round_trip(
    converter: ChatCompletionsConverter,
    chat_tool: dict,
    responses_tool: dict,
):
    responses_params = converter.chat_completion_to_responses_create_params(
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[{"role": "user", "content": "hi"}],
            tools=[chat_tool],
        )
    )
    assert responses_params.tools == [responses_tool]

    chat_params = converter.responses_to_chat_completion_create_params(responses_params)
    assert chat_params.tools[0]["type"] == chat_tool["type"]
    tool_type = chat_tool["type"]
    assert chat_params.tools[0][tool_type]["name"] == chat_tool[tool_type]["name"]
    if tool_type == "function":
        assert chat_params.tools[0]["function"].get("parameters") is None
        assert chat_params.tools[0]["function"].get("strict") is None
    else:
        assert chat_params.tools == [chat_tool]


@pytest.mark.parametrize(
    ("chat_choice", "responses_choice"),
    [
        (
            {"type": "function", "function": {"name": "get_weather"}},
            {"type": "function", "name": "get_weather"},
        ),
        (
            {"type": "custom", "custom": {"name": "shell"}},
            {"type": "custom", "name": "shell"},
        ),
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [
                        {"type": "function", "function": {"name": "get_weather"}},
                        {"type": "custom", "custom": {"name": "shell"}},
                    ],
                },
            },
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [
                    {"type": "function", "name": "get_weather"},
                    {"type": "custom", "name": "shell"},
                ],
            },
        ),
    ],
    ids=["named_function", "named_custom", "allowed_tools"],
)
def test_tool_choices_round_trip(
    converter: ChatCompletionsConverter,
    chat_choice: dict,
    responses_choice: dict,
):
    assert converter._chat_to_responses_tool_choice(chat_choice) == responses_choice
    assert converter._responses_to_chat_tool_choice(responses_choice) == chat_choice

    chat_params = NeMoGymChatCompletionCreateParamsNonStreaming(
        messages=[{"role": "user", "content": "hi"}],
        tool_choice=chat_choice,
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
    )

    responses_params = converter.chat_completion_to_responses_create_params(chat_params)
    round_tripped = converter.responses_to_chat_completion_create_params(responses_params)
    assert json.loads(round_tripped.model_dump_json())["tool_choice"] == chat_choice


@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "apply_patch"},
        {"type": "shell"},
        {"type": "mcp", "server_label": "server"},
        {"type": "file_search"},
    ],
    ids=["apply_patch", "shell", "mcp", "hosted"],
)
def test_responses_to_chat_completion_rejects_responses_only_tool_choices(
    converter: ChatCompletionsConverter,
    tool_choice: dict,
):
    params = NeMoGymResponseCreateParamsNonStreaming(
        input="hi",
        tool_choice=tool_choice,
        tools=[
            {
                "type": "function",
                "name": "get_weather",
                "parameters": None,
                "strict": None,
            }
        ],
    )

    with pytest.raises(NotImplementedError, match="tool choice"):
        converter.responses_to_chat_completion_create_params(params)


def test_responses_to_chat_completion_rejects_responses_only_allowed_tool_reference(
    converter: ChatCompletionsConverter,
):
    params = NeMoGymResponseCreateParamsNonStreaming(
        input="hi",
        tool_choice={
            "type": "allowed_tools",
            "mode": "auto",
            "tools": [{"type": "mcp", "server_label": "server"}],
        },
        tools=[
            {
                "type": "function",
                "name": "get_weather",
                "parameters": None,
                "strict": None,
            }
        ],
    )

    with pytest.raises(NotImplementedError, match="tool reference"):
        converter.responses_to_chat_completion_create_params(params)


@pytest.mark.parametrize("tools_kwargs", [{}, {"tools": []}], ids=["tools_absent", "tools_empty"])
def test_responses_to_chat_completion_no_tools_drops_tool_choice(
    converter: ChatCompletionsConverter, tools_kwargs: dict
):
    # vLLM rejects tool_choice without tools ("When using `tool_choice`, `tools` must be set."),
    # so requests with absent or empty tools must not carry tool_choice / parallel_tool_calls.
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input="hi",
            model="my-model",
            tool_choice="auto",
            parallel_tool_calls=True,
            **tools_kwargs,
        )
    )
    dumped = params.model_dump(exclude_unset=True)
    assert "tools" not in dumped
    assert "tool_choice" not in dumped
    assert "parallel_tool_calls" not in dumped


@pytest.mark.parametrize("tools_kwargs", [{}, {"tools": []}], ids=["tools_absent", "tools_empty"])
def test_responses_to_chat_completion_no_tools_rejects_required_tool_choice(
    converter: ChatCompletionsConverter, tools_kwargs: dict
):
    with pytest.raises(ValueError, match="requires at least one tool"):
        converter.responses_to_chat_completion_create_params(
            NeMoGymResponseCreateParamsNonStreaming(
                input="hi",
                model="my-model",
                tool_choice="required",
                **tools_kwargs,
            )
        )


@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "function", "name": "get_weather"},
        {
            "type": "allowed_tools",
            "mode": "required",
            "tools": [{"type": "function", "name": "get_weather"}],
        },
    ],
    ids=["named", "allowed"],
)
def test_responses_to_chat_completion_no_tools_rejects_structured_tool_choice(
    converter: ChatCompletionsConverter,
    tool_choice: dict,
):
    with pytest.raises(ValueError, match="requires at least one tool"):
        converter.responses_to_chat_completion_create_params(
            NeMoGymResponseCreateParamsNonStreaming(
                input="hi",
                tool_choice=tool_choice,
            )
        )


def test_responses_to_chat_completion_with_tools_keeps_tool_choice(converter: ChatCompletionsConverter):
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input="hi",
            model="my-model",
            tool_choice="auto",
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {}},
                    "strict": True,
                }
            ],
        )
    )
    dumped = params.model_dump(exclude_unset=True)
    assert dumped["tool_choice"] == "auto"
    assert len(params.tools) == 1


def test_chat_completion_to_responses_tools_accepts_none(converter: ChatCompletionsConverter):
    assert converter._chat_completion_to_responses_tools(None) == []


@pytest.mark.parametrize("effort", ["none", "minimal", "low", "medium", "high", "xhigh"])
def test_reasoning_effort_round_trips_between_request_schemas(converter: ChatCompletionsConverter, effort: str):
    responses_params = converter.chat_completion_to_responses_create_params(
        NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort=effort,
            tools=[],
        )
    )

    assert responses_params.reasoning == {"effort": effort}

    chat_params = converter.responses_to_chat_completion_create_params(responses_params)
    assert chat_params.reasoning_effort == effort


def test_shared_openai_request_fields_round_trip(converter: ChatCompletionsConverter):
    chat_params = NeMoGymChatCompletionCreateParamsNonStreaming(
        messages=[{"role": "user", "content": "hi"}],
        moderation={"model": "omni-moderation-latest"},
        prompt_cache_key="cache-key",
        prompt_cache_retention="24h",
        safety_identifier="safe-user",
        verbosity="high",
        tools=[],
    )

    responses_params = converter.chat_completion_to_responses_create_params(chat_params)
    assert responses_params.moderation == {"model": "omni-moderation-latest"}
    assert responses_params.prompt_cache_key == "cache-key"
    assert responses_params.prompt_cache_retention == "24h"
    assert responses_params.safety_identifier == "safe-user"
    assert responses_params.text == {"verbosity": "high"}

    round_tripped = converter.responses_to_chat_completion_create_params(responses_params)
    assert round_tripped.moderation == chat_params.moderation
    assert round_tripped.prompt_cache_key == chat_params.prompt_cache_key
    assert round_tripped.prompt_cache_retention == chat_params.prompt_cache_retention
    assert round_tripped.safety_identifier == chat_params.safety_identifier
    assert round_tripped.verbosity == chat_params.verbosity


def _message_with_phase() -> NeMoGymResponseCreateParamsNonStreaming:
    return NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "phase": "commentary",
                "content": [{"type": "output_text", "text": "working", "annotations": []}],
            }
        ]
    )


def test_responses_to_chat_completion_rejects_message_phase(converter: ChatCompletionsConverter):
    with pytest.raises(NotImplementedError, match="phase"):
        converter.responses_to_chat_completion_create_params(_message_with_phase())


def test_responses_to_chat_completion_drops_message_phase_when_configured(converter: ChatCompletionsConverter):
    chat_params = converter.responses_to_chat_completion_create_params(
        _message_with_phase(), drop_unrepresentable_request_fields=True
    )

    (message,) = chat_params.messages
    assert message["role"] == "assistant"
    assert message["content"] == "working"
    assert "phase" not in message


def test_responses_to_chat_completion_rejects_function_namespace(converter: ChatCompletionsConverter):
    params = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "run",
                "namespace": "tools",
                "arguments": "{}",
            }
        ]
    )

    with pytest.raises(NotImplementedError, match="namespace"):
        converter.responses_to_chat_completion_create_params(params)


def test_responses_to_chat_completion_token_id_information_path():
    converter = ChatCompletionsConverter(return_token_id_information=True)
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {
                    "role": "assistant",
                    "type": "message",
                    "content": "trained answer",
                    "prompt_token_ids": [1, 2, 3],
                    "generation_token_ids": [4, 5],
                    "generation_log_probs": [-0.1, -0.2],
                }
            ]
        )
    )
    msg = params.messages[0]
    assert msg["prompt_token_ids"] == [1, 2, 3]
    assert msg["generation_token_ids"] == [4, 5]


def test_responses_to_chat_completion_preserves_empty_prompt_token_ids():
    converter = ChatCompletionsConverter(return_token_id_information=True)
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {
                    "role": "assistant",
                    "type": "message",
                    "content": "trained answer",
                    "prompt_token_ids": [],
                    "generation_token_ids": [4],
                    "generation_log_probs": [-0.1],
                }
            ]
        )
    )

    assert params.messages[0]["prompt_token_ids"] == []
    assert params.messages[0]["generation_token_ids"] == [4]


def test_responses_to_chat_completion_does_not_leak_token_info_between_turns():
    converter = ChatCompletionsConverter(return_token_id_information=True)
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {
                    "role": "assistant",
                    "type": "message",
                    "content": "trained answer",
                    "prompt_token_ids": [1],
                    "generation_token_ids": [2],
                    "generation_log_probs": [-0.1],
                },
                {"role": "user", "type": "message", "content": "next"},
                {"role": "assistant", "type": "message", "content": "plain answer"},
            ]
        )
    )

    first_assistant, _, second_assistant = params.messages
    assert first_assistant["prompt_token_ids"] == [1]
    assert "prompt_token_ids" not in second_assistant
    assert "generation_token_ids" not in second_assistant
    assert "generation_log_probs" not in second_assistant


def test_responses_to_chat_completion_preserves_empty_training_assistant():
    converter = ChatCompletionsConverter(return_token_id_information=True)
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {
                    "role": "assistant",
                    "type": "message",
                    "content": "",
                    "prompt_token_ids": [],
                    "generation_token_ids": [],
                    "generation_log_probs": [],
                }
            ]
        )
    )

    assert params.messages == [
        {
            "role": "assistant",
            "content": None,
            "prompt_token_ids": [],
            "generation_token_ids": [],
            "generation_log_probs": [],
        }
    ]


@pytest.mark.parametrize(
    "token_metadata",
    [
        {"prompt_token_ids": [1]},
        {
            "prompt_token_ids": [1],
            "generation_token_ids": "not-a-list",
            "generation_log_probs": [-0.1],
        },
    ],
    ids=["partial", "malformed"],
)
def test_response_input_rejects_invalid_token_metadata_atomically(token_metadata: dict):
    with pytest.raises(ValueError, match="token|Token"):
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {
                    "role": "assistant",
                    "type": "message",
                    "content": "answer",
                    **token_metadata,
                }
            ]
        )


# ===========================================================================
# postprocess_assistant_message_dict / postprocess_chat_response
# ===========================================================================


def _choice_with_logprobs(content: str = "YES") -> dict:
    return {
        "finish_reason": "stop",
        "index": 0,
        "message": {"role": "assistant", "content": content},
        "logprobs": {
            "content": [
                {
                    "token": content,
                    "logprob": -0.05,
                    "bytes": None,
                    "top_logprobs": [
                        {"token": "YES", "logprob": -0.05, "bytes": None},
                        {"token": "NO", "logprob": -3.10, "bytes": None},
                    ],
                }
            ]
        },
    }


def test_postprocess_carries_choice_logprobs_onto_the_output_text(converter: ChatCompletionsConverter):
    """Chat reports logprobs on the choice, not the message; a message-only
    conversion drops them."""
    choice = NeMoGymChoice.model_validate(_choice_with_logprobs())
    part = converter.postprocess_chat_response(choice)[0].content[0]

    assert part.logprobs is not None
    entry = part.logprobs[0]
    alternatives = entry["top_logprobs"] if isinstance(entry, dict) else entry.top_logprobs
    assert [(a["token"] if isinstance(a, dict) else a.token) for a in alternatives] == ["YES", "NO"]


def _choice_with_tokens(tokens):
    content = "".join(tokens)
    return NeMoGymChoice.model_validate(
        {
            "finish_reason": "stop",
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "logprobs": {
                "content": [
                    {"token": t, "logprob": -0.1 * (i + 1), "bytes": None, "top_logprobs": []}
                    for i, t in enumerate(tokens)
                ]
            },
        }
    )


def test_postprocess_logprobs_follow_the_output_text_when_reasoning_is_extracted(converter: ChatCompletionsConverter):
    output = converter.postprocess_chat_response(_choice_with_tokens(["<think>", "reason", "</think>", "NO"]))
    part = output[1].content[0]
    assert part.text == "NO"
    tokens = [(e["token"] if isinstance(e, dict) else e.token) for e in part.logprobs]
    assert tokens == ["NO"]


@pytest.mark.parametrize(
    "tokens",
    [
        ["<think>", "NOT", " the right reagent.", "</think>", "NO"],  # answer is a substring of the reasoning
        ["<think>", "NO", "</think>", "NO"],  # answer repeated verbatim inside the reasoning
    ],
)
def test_postprocess_keeps_the_answer_tokens_not_a_lookalike_in_the_reasoning(
    converter: ChatCompletionsConverter, tokens
):
    output = converter.postprocess_chat_response(_choice_with_tokens(tokens))
    part = output[1].content[0]
    assert part.text == "NO"
    assert len(part.logprobs) == 1
    entry = part.logprobs[0]
    assert (entry["token"] if isinstance(entry, dict) else entry.token) == "NO"
    # the kept entry is the LAST token of the generation, not the one inside <think>
    assert (entry["logprob"] if isinstance(entry, dict) else entry.logprob) == pytest.approx(-0.1 * len(tokens))


def test_postprocess_drops_logprobs_it_cannot_align(converter: ChatCompletionsConverter):
    choice = _choice_with_tokens(["<think>", "reason", "</think>", "NO"])
    choice.logprobs.content[0].token = "<thin"  # tokens no longer reconstruct the content
    output = converter.postprocess_chat_response(choice)
    assert output[1].content[0].text == "NO"
    assert output[1].content[0].logprobs is None


def test_postprocess_without_logprobs_leaves_the_field_unset(converter: ChatCompletionsConverter):
    choice = NeMoGymChoice.model_validate(
        {"finish_reason": "stop", "index": 0, "message": {"role": "assistant", "content": "NO"}}
    )
    assert converter.postprocess_chat_response(choice)[0].content[0].logprobs is None


@pytest.mark.parametrize("format_type", ["json_schema", "json_object"])
@pytest.mark.parametrize("prefix", ["", "<think>draft</think>", " \n<think>one</think>\n<think>two</think>"])
def test_structured_response_preserves_literal_think_tags(converter, format_type, prefix):
    final = '{"quoted": "<think>literal</think>", "nested": ["</think>", "<think>"]}'
    format_config = {"type": format_type}
    if format_type == "json_schema":
        format_config.update(name="verdict", schema={"type": "object"}, strict=True)
    request = NeMoGymResponseCreateParamsNonStreaming(input="test", model="test", text={"format": format_config})
    completion = NeMoGymChatCompletion(
        id="chat",
        model="test",
        created=0,
        object="chat.completion",
        choices=[_choice_with_tokens([prefix, final])],
    )
    response = converter.chat_completion_to_response(request, completion)
    messages = [item for item in response.output if item.type == "message"]
    assert len(messages) == 1
    assert messages[0].content[0].text == (" \n\n" if prefix.startswith(" ") else "") + final
    reasoning = [summary.text for item in response.output if item.type == "reasoning" for summary in item.summary]
    assert reasoning == (["one", "two"] if prefix.startswith(" ") else ["draft"] if prefix else [])


def test_structured_reasoning_removal_aligns_only_removed_token_spans(converter):
    tokens = ["<think>", "draft", "</think>", '{"quote":"', "<think>", "literal", "</think>", '"}']
    output = converter.postprocess_chat_response(_choice_with_tokens(tokens), structured_output=True)
    part = output[1].content[0]
    assert part.text == "".join(tokens[3:])
    entries = [entry if isinstance(entry, dict) else entry.model_dump() for entry in part.logprobs]
    assert [entry["token"] for entry in entries] == tokens[3:]
    assert [entry["logprob"] for entry in entries] == pytest.approx([-0.1 * (i + 1) for i in range(3, len(tokens))])


@pytest.mark.parametrize("content", ['{"broken":"<think>literal</think>', '<think>unfinished {"draft":true}'])
def test_structured_conversion_does_not_repair_malformed_json_or_unclosed_reasoning(converter, content):
    output = converter.postprocess_chat_response(_choice_with_tokens([content]), structured_output=True)
    assert len(output) == 1 and output[0].type == "message"
    assert output[0].content[0].text == content


def test_structured_conversion_respects_disabled_reasoning_parser():
    converter = ChatCompletionsConverter(return_token_id_information=False, uses_reasoning_parser=False)
    content = '<think>draft</think>{"quote":"<think>literal</think>"}'
    output = converter.postprocess_chat_response(_choice_with_tokens([content]), structured_output=True)
    assert len(output) == 1 and output[0].content[0].text == content


def test_postprocess_extracts_reasoning_when_enabled(converter: ChatCompletionsConverter):
    output = converter.postprocess_assistant_message_dict(
        {"role": "assistant", "content": "<think>reasoning</think>the answer"}
    )
    assert isinstance(output[0], NeMoGymResponseReasoningItem)
    assert output[0].summary[0].text == "reasoning"
    assert isinstance(output[1], NeMoGymResponseOutputMessage)
    assert output[1].content[0].text == "the answer"


def test_postprocess_keeps_think_inline_when_disabled():
    converter = ChatCompletionsConverter(return_token_id_information=False, uses_reasoning_parser=False)
    output = converter.postprocess_assistant_message_dict(
        {"role": "assistant", "content": "<think>reasoning</think>the answer"}
    )
    assert all(not isinstance(item, NeMoGymResponseReasoningItem) for item in output)
    assert output[0].content[0].text == "<think>reasoning</think>the answer"


def test_postprocess_empty_output_emits_empty_message(converter: ChatCompletionsConverter):
    output = converter.postprocess_assistant_message_dict({"role": "assistant", "content": ""})
    assert len(output) == 1
    assert isinstance(output[0], NeMoGymResponseOutputMessage)
    assert output[0].content[0].text == ""


def test_postprocess_refusal_preserves_provider_signal(converter: ChatCompletionsConverter):
    output = converter.postprocess_assistant_message_dict(
        {"role": "assistant", "content": None, "refusal": "Policy refusal."}
    )

    assert len(output) == 1
    assert isinstance(output[0], NeMoGymResponseOutputMessage)
    assert output[0].content == [NeMoGymResponseOutputRefusal(refusal="Policy refusal.")]


def test_postprocess_preserves_text_alongside_provider_refusal(converter: ChatCompletionsConverter):
    output = converter.postprocess_assistant_message_dict(
        {"role": "assistant", "content": "Partial answer.", "refusal": "Policy refusal."}
    )

    assert len(output) == 1
    assert isinstance(output[0], NeMoGymResponseOutputMessage)
    assert [item.type for item in output[0].content] == ["output_text", "refusal"]
    assert isinstance(output[0].content[0], NeMoGymResponseOutputText)
    assert isinstance(output[0].content[1], NeMoGymResponseOutputRefusal)
    assert output[0].content[0].text == "Partial answer."
    assert output[0].content[1].refusal == "Policy refusal."


def test_postprocess_tool_calls(converter: ChatCompletionsConverter):
    output = converter.postprocess_assistant_message_dict(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "function": {"name": "get_weather", "arguments": "{}"}},
            ],
        }
    )
    tool_calls = [item for item in output if isinstance(item, NeMoGymResponseFunctionToolCall)]
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "get_weather"
    assert tool_calls[0].call_id == "call_1"


def _function_call_arguments(converter: ChatCompletionsConverter, name: str, arguments: str) -> str:
    output = converter.postprocess_assistant_message_dict(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "function": {"name": name, "arguments": arguments}}],
        }
    )
    tool_calls = [item for item in output if isinstance(item, NeMoGymResponseFunctionToolCall)]
    assert len(tool_calls) == 1
    return tool_calls[0].arguments


# Tool parameter types as a run configures them (`tool_parameter_types`): the
# parameters of the Codex CLI's shell tools that are not strings.
_TOOL_PARAMETER_TYPES = {
    "exec_command": {"yield_time_ms": "integer", "max_output_tokens": "integer", "login": "boolean", "tty": "boolean"},
    "write_stdin": {"session_id": "integer", "yield_time_ms": "integer", "max_output_tokens": "integer"},
}


@pytest.fixture
def typing_converter() -> ChatCompletionsConverter:
    return ChatCompletionsConverter(return_token_id_information=False, tool_parameter_types=_TOOL_PARAMETER_TYPES)


def test_listed_tool_parameters_get_their_json_type_back(typing_converter: ChatCompletionsConverter):
    """A tool parser types parameters from the declared schema, so an undeclared tool's parameters are all strings."""
    write_stdin = _function_call_arguments(
        typing_converter,
        "write_stdin",
        json.dumps({"session_id": "86902", "chars": "12\n", "yield_time_ms": " 1000 "}),
    )
    assert json.loads(write_stdin) == {"session_id": 86902, "chars": "12\n", "yield_time_ms": 1000}

    exec_command = _function_call_arguments(
        typing_converter,
        "exec_command",
        json.dumps({"cmd": "sleep 30", "yield_time_ms": '"30000"', "max_output_tokens": "-1", "tty": "False"}),
    )
    assert json.loads(exec_command) == {
        "cmd": "sleep 30",
        "yield_time_ms": 30000,
        "max_output_tokens": -1,
        "tty": False,
    }


@pytest.mark.parametrize(
    "name, arguments",
    [
        # Already typed by the parser: returned byte for byte, key order and spacing included.
        ("exec_command", '{"yield_time_ms":1000,  "cmd":"ls"}'),
        # A string parameter that happens to spell a number is not one of the listed parameters.
        ("exec_command", '{"cmd": "42", "workdir": "7"}'),
        # Not a whole number or a boolean: the harness reports the value itself.
        ("exec_command", '{"cmd": "ls", "yield_time_ms": "1.5", "login": "yes"}'),
        ("write_stdin", '{"session_id": "abc", "yield_time_ms": "-"}'),
        # A digit outside ASCII, and more digits than a 64-bit integer holds.
        ("write_stdin", '{"session_id": "\u00b2", "yield_time_ms": "1234567890123456789"}'),
        # Arguments that are not a JSON object.
        ("write_stdin", "not json"),
        ("write_stdin", '["86902"]'),
        # A tool that is not listed is left alone, whatever its parameters are called.
        ("get_weather", '{"session_id": "86902", "yield_time_ms": "1000"}'),
    ],
)
def test_retyping_leaves_every_other_call_unchanged(
    typing_converter: ChatCompletionsConverter, name: str, arguments: str
):
    assert _function_call_arguments(typing_converter, name, arguments) == arguments


def test_a_converter_without_tool_parameter_types_converts_nothing(converter: ChatCompletionsConverter):
    arguments = json.dumps({"session_id": "86902", "yield_time_ms": "1000"})
    assert _function_call_arguments(converter, "write_stdin", arguments) == arguments


def test_tool_parameter_types_refuses_an_unknown_type():
    with pytest.raises(ValidationError):
        ChatCompletionsConverter(
            return_token_id_information=False, tool_parameter_types={"write_stdin": {"session_id": "number"}}
        )


def test_postprocess_chat_response_via_choice(converter: ChatCompletionsConverter):
    choice = NeMoGymChoice(
        index=0,
        finish_reason="stop",
        message=NeMoGymChatCompletionMessage(role="assistant", content="hello"),
    )
    output = converter.postprocess_chat_response(choice)
    assert output[0].content[0].text == "hello"


def test_postprocess_token_id_information_wraps_last_item():
    converter = ChatCompletionsConverter(return_token_id_information=True)
    output = converter.postprocess_assistant_message_dict(
        {
            "role": "assistant",
            "content": "answer",
            "prompt_token_ids": [1, 2],
            "generation_token_ids": [3],
            "generation_log_probs": [-0.1],
        }
    )
    assert isinstance(output[-1], NeMoGymResponseOutputMessageForTraining)
    assert output[-1].prompt_token_ids == [1, 2]


def test_postprocess_rejects_partial_token_metadata():
    converter = ChatCompletionsConverter(return_token_id_information=True)
    with pytest.raises(ValueError, match="missing"):
        converter.postprocess_assistant_message_dict(
            {
                "role": "assistant",
                "content": "answer",
                "prompt_token_ids": [1, 2],
            }
        )


# ===========================================================================
# chat_completions_messages_to_responses_items
# ===========================================================================


def test_chat_messages_to_responses_items_all_roles(converter: ChatCompletionsConverter):
    items = converter.chat_completions_messages_to_responses_items(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": None},
            {"role": "assistant", "content": "hi"},
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ]
    )
    # system, user (None -> ""), assistant message, tool output
    assert items[1].content == ""
    assert any(isinstance(item, NeMoGymFunctionCallOutput) for item in items)


def test_chat_structured_tool_text_to_responses_preserves_parts(converter: ChatCompletionsConverter):
    items = converter.chat_completions_messages_to_responses_items(
        [
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [
                    {"type": "text", "text": "first"},
                    {"type": "text", "text": "second"},
                ],
            }
        ]
    )

    assert items[0].model_dump()["output"] == [
        {"type": "input_text", "text": "first"},
        {"type": "input_text", "text": "second"},
    ]


def test_chat_tool_image_to_responses_becomes_input_image(converter: ChatCompletionsConverter):
    items = converter.chat_completions_messages_to_responses_items(
        [
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [
                    {"type": "text", "text": "Image loaded."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,YWJj", "detail": "high"}},
                    {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
                ],
            }
        ]
    )

    assert items[0].model_dump()["output"] == [
        {"type": "input_text", "text": "Image loaded."},
        {"type": "input_image", "image_url": "data:image/png;base64,YWJj", "detail": "high"},
        {"type": "input_image", "image_url": "https://example.com/image.png", "detail": "auto"},
    ]


def test_chat_tool_image_parts_round_trip_through_responses_items(inlining_converter: ChatCompletionsConverter):
    tool_message = {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": [
            {"type": "text", "text": "plot:"},
            {"type": "image_url", "image_url": {"url": PNG_URL, "detail": "high"}},
        ],
    }

    items = inlining_converter.chat_completions_messages_to_responses_items([deepcopy(tool_message)])
    output = items[0].model_dump(exclude_none=True)["output"]
    assert output == [
        {"type": "input_text", "text": "plot:"},
        {"type": "input_image", "image_url": PNG_URL, "detail": "high"},
    ]
    params = inlining_converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[{"type": "function_call_output", "call_id": "call_1", "output": output}]
        )
    )
    assert params.messages == [tool_message]


@pytest.mark.parametrize("drop", [False, True])
def test_parallel_tool_videos_round_trip_in_call_order(converter: ChatCompletionsConverter, drop: bool) -> None:
    file_url = "file:///shared/original.mp4"
    child_url = "data:video/mp4;base64,Y2xpcA=="
    other_url = "file:///shared/other.mp4"
    user = {"role": "user", "content": [{"type": "video_url", "video_url": {"url": file_url}}]}
    calls = [
        {"type": "function", "id": name, "function": {"name": "inspect", "arguments": "{}"}}
        for name in ("clip", "frame", "other")
    ]
    assistant = {"role": "assistant", "content": None, "tool_calls": calls}
    screenshot = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,c2NyZWVu", "detail": "high"}}
    clip = {
        "role": "tool",
        "tool_call_id": "clip",
        "content": [
            {"type": "text", "text": "clip"},
            {"type": "video_url", "video_url": {"url": child_url}},
            screenshot,
            {"type": "text", "text": "end"},
        ],
    }
    frame = {"role": "tool", "tool_call_id": "frame", "content": [screenshot]}
    other = {
        "role": "tool",
        "tool_call_id": "other",
        "content": [{"type": "video_url", "video_url": {"url": other_url}}],
    }
    arrival = [user, assistant, other, frame, clip]
    expected = [user, assistant, clip, frame, other]
    assert NeMoGymChatCompletionCreateParamsNonStreaming(messages=arrival).messages == expected
    assert arrival[-1] == clip

    # Feed arrival order through the inverse converter too, before Chat validation can order the results.
    history = converter.chat_completions_messages_to_responses_items(arrival)
    assert [item.call_id for item in history if isinstance(item, NeMoGymFunctionCallOutput)] == [
        "other",
        "frame",
        "clip",
    ]
    result = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(input=history), drop_unrepresentable_request_fields=drop
    )
    assert result.messages == expected


def test_video_result_keeps_the_previous_image_only_turn_policy(converter: ChatCompletionsConverter) -> None:
    image = {"type": "input_image", "image_url": PNG_URL}
    history = [
        {"type": "function_call_output", "call_id": "previous", "output": [image]},
        {"type": "function_call", "name": "cut", "call_id": "clip", "arguments": "{}"},
        {"call_id": "clip", "output": [image, {"type": "input_video", "video": "file:///shared/clip.mp4"}]},
    ]
    messages = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(input=history), drop_unrepresentable_request_fields=True
    ).messages
    assert messages[0]["content"] == [{"type": "text", "text": "[image omitted from tool output]"}]
    assert [p["type"] for p in messages[2]["content"]] == ["image_url", "video_url"]


@pytest.mark.parametrize("ids", [("a", "a"), ("a", "unknown")])
def test_parallel_video_results_require_unambiguous_call_ids(ids: tuple[str, str]) -> None:
    calls = [{"type": "function", "id": c, "function": {"name": "cut", "arguments": "{}"}} for c in ("a", "b")]
    part = {"type": "video_url", "video_url": {"url": "file:///shared/clip.mp4"}}
    results = [{"role": "tool", "tool_call_id": c, "content": [part]} for c in ids]
    with pytest.raises(ValidationError, match="distinct declared tool calls"):
        NeMoGymChatCompletionCreateParamsNonStreaming(messages=[{"role": "assistant", "tool_calls": calls}, *results])


def test_chat_messages_to_responses_items_unrecognized_role_raises(converter: ChatCompletionsConverter):
    with pytest.raises(NotImplementedError):
        converter.chat_completions_messages_to_responses_items([{"role": "alien", "content": "x"}])


# ===========================================================================
# chat_completion_to_response
# ===========================================================================


@pytest.mark.parametrize(
    ("finish_reason", "status", "incomplete_details"),
    [
        ("tool_calls", "completed", None),
        ("length", "incomplete", {"reason": "max_output_tokens"}),
        ("content_filter", "incomplete", {"reason": "content_filter"}),
    ],
)
def test_chat_completion_to_response_sanity(
    converter: ChatCompletionsConverter, finish_reason, status, incomplete_details
):
    actual_response = converter.chat_completion_to_response(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
            model="",
            input=[
                dict(
                    role="user",
                    content="hello",
                ),
            ],
        ),
        chat_completion=NeMoGymChatCompletion(
            id="",
            created=0,
            model="",
            object="chat.completion",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason=finish_reason,
                    message=NeMoGymChatCompletionMessage(
                        role="assistant",
                        content="hi",
                        tool_calls=[],
                    ),
                )
            ],
            usage=CompletionUsage(
                prompt_tokens=11,
                completion_tokens=5,
                total_tokens=19,
                prompt_tokens_details=PromptTokensDetails(cached_tokens=7),
                completion_tokens_details=CompletionTokensDetails(reasoning_tokens=3),
            ),
        ),
    )

    expected_response = NeMoGymResponse(
        id="resp_123",
        created_at=0.0,
        model="",
        object="response",
        output=[
            NeMoGymResponseOutputMessage(
                id="msg_123",
                content=[
                    NeMoGymResponseOutputText(text="hi", type="output_text", annotations=[]),
                ],
                role="assistant",
            )
        ],
        parallel_tool_calls=True,
        status=status,
        incomplete_details=incomplete_details,
        usage=NeMoGymResponseUsage(
            input_tokens=11,
            input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=7),
            output_tokens=5,
            output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=3),
            total_tokens=19,
        ),
        tool_choice="auto",
        tools=[],
    )

    assert expected_response == actual_response


@pytest.mark.parametrize(
    ("chat_completion_id", "preserve_envelope_id", "expected_id"),
    [
        # Default path mints a Gym-owned resp_* id regardless of the backend's id.
        ("chatcmpl-777", False, "resp_123"),
        # Capture path reuses the served envelope id: it is the terminal-attribution join key.
        ("chatcmpl-777", True, "chatcmpl-777"),
        # A backend that omits its id still gets a minted one (the capture
        # record site fails closed on the missing id independently).
        ("", True, "resp_123"),
    ],
)
def test_chat_completion_to_response_envelope_id(
    converter: ChatCompletionsConverter, chat_completion_id, preserve_envelope_id, expected_id
):
    response = converter.chat_completion_to_response(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(model="", input="hello"),
        chat_completion=NeMoGymChatCompletion(
            id=chat_completion_id,
            created=0,
            model="",
            object="chat.completion",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(role="assistant", content="hi", tool_calls=[]),
                )
            ],
        ),
        preserve_envelope_id=preserve_envelope_id,
    )

    assert response.id == expected_id


@pytest.mark.parametrize(
    ("provider_tier", "request_tier", "expected_tier"),
    [
        ("on-demand", None, "on-demand"),
        ("on-demand", "default", "on-demand"),
        (None, "priority", "priority"),
        (None, None, None),
    ],
)
def test_chat_completion_to_response_service_tier(
    converter: ChatCompletionsConverter, provider_tier: str | None, request_tier: str | None, expected_tier: str | None
) -> None:
    response = converter.chat_completion_to_response(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
            model="test-model", input="hello", service_tier=request_tier
        ),
        chat_completion=NeMoGymChatCompletion(
            id="chatcmpl-tier",
            created=0,
            model="test-model",
            object="chat.completion",
            service_tier=provider_tier,
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(role="assistant", content="hi"),
                )
            ],
        ),
    )

    assert response.service_tier == expected_tier


def test_chat_completion_to_response_preserves_unknown_usage_details(converter: ChatCompletionsConverter):
    response = converter.chat_completion_to_response(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(model="", input="hello"),
        chat_completion=NeMoGymChatCompletion(
            id="",
            created=0,
            model="",
            object="chat.completion",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    message=NeMoGymChatCompletionMessage(role="assistant", content="hi"),
                )
            ],
            usage=CompletionUsage(prompt_tokens=11, completion_tokens=5, total_tokens=16),
        ),
    )

    assert response.usage is not None
    assert response.usage.input_tokens_details.cached_tokens is None
    assert response.usage.output_tokens_details.reasoning_tokens is None
    assert _cache_signal(response.usage.model_dump()) == (None, None)


def test_chat_completion_to_response_preserves_native_finish_reason(converter: ChatCompletionsConverter):
    response = converter.chat_completion_to_response(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(model="", input="hello"),
        chat_completion=NeMoGymChatCompletion(
            id="",
            created=0,
            model="",
            object="chat.completion",
            choices=[
                NeMoGymChoice(
                    index=0,
                    finish_reason="stop",
                    native_finish_reason="refusal",
                    message=NeMoGymChatCompletionMessage(role="assistant", content=None),
                )
            ],
        ),
    )

    assert response.native_finish_reason == "refusal"


@pytest.mark.parametrize("stop_reason", [None, 0, 11, "repetition_detected"])
def test_chat_completion_to_response_preserves_stop_reason(
    converter: ChatCompletionsConverter, stop_reason: str | int | None
) -> None:
    completion = NeMoGymChatCompletion.model_validate(
        {
            "id": "chatcmpl-stopped",
            "created": 0,
            "model": "test",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "stop_reason": stop_reason,
                    "message": {"role": "assistant", "content": "retained answer"},
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
    )

    response = converter.chat_completion_to_response(
        NeMoGymResponseCreateParamsNonStreaming(model="test", input="question"), completion
    )
    saved = NeMoGymResponse.model_validate_json(response.model_dump_json())

    assert getattr(saved, "native_stop_reason", None) == stop_reason
    assert ("native_stop_reason" in saved.model_dump()) is (stop_reason is not None)
    assert saved.status == "completed"
    assert saved.incomplete_details is None
    assert saved.output_text == "retained answer"
    assert (saved.usage.input_tokens, saved.usage.output_tokens, saved.usage.total_tokens) == (3, 2, 5)


# ===========================================================================
# split_responses_input_output_items
# ===========================================================================


def test_split_empty_returns_empty():
    assert split_responses_input_output_items([]) == ([], [])


def test_split_on_assistant_message():
    user = NeMoGymEasyInputMessage(role="user", content="hi", type="message")
    assistant = NeMoGymResponseOutputMessage(
        id="msg_1",
        role="assistant",
        type="message",
        status="completed",
        content=[NeMoGymResponseOutputText(type="output_text", text="hi", annotations=[])],
    )
    inputs, outputs = split_responses_input_output_items([user, assistant])
    assert inputs == [user]
    assert outputs == [assistant]


def test_a_non_message_item_with_an_assistant_role_is_not_a_boundary():
    """The role shortcut must not decide the split for items that are not messages.

    An item type outside the boundary set stays on the prompt side however its role reads.
    No item type at the pinned SDK carries a role without being a message, so this is a guard
    against a later version adding one rather than a fix for something reachable today.
    A non-message item that opened the trained segment would label replayed prompt as generation.
    """

    class _RoledNonMessage:
        type = "not_a_boundary_type"
        role = "assistant"

    user = NeMoGymEasyInputMessage(role="user", content="hi", type="message")
    carrier = _RoledNonMessage()

    inputs, outputs = split_responses_input_output_items([user, carrier])

    assert inputs == [user, carrier], "a non-message item must not open the trained segment"
    assert outputs == []


def test_split_on_function_call():
    user = NeMoGymEasyInputMessage(role="user", content="hi", type="message")
    fc = NeMoGymResponseFunctionToolCall(
        id="call_1",
        call_id="call_1",
        name="get_weather",
        arguments="{}",
        type="function_call",
        status="completed",
    )
    inputs, outputs = split_responses_input_output_items([user, fc])
    assert inputs == [user]
    assert outputs == [fc]


def test_split_on_reasoning():
    user = NeMoGymEasyInputMessage(role="user", content="hi", type="message")
    reasoning = NeMoGymResponseReasoningItem(id="rs_1", type="reasoning", summary=[], status="completed")
    inputs, outputs = split_responses_input_output_items([user, reasoning])
    assert inputs == [user]
    assert outputs == [reasoning]


def test_split_on_web_search_call():
    user = NeMoGymEasyInputMessage(role="user", content="hi", type="message")
    web_search_call = NeMoGymResponseFunctionWebSearch(
        id="ws_1",
        type="web_search_call",
        status="completed",
        action={"type": "search", "query": "current weather"},
    )
    inputs, outputs = split_responses_input_output_items([user, web_search_call])
    assert inputs == [user]
    assert outputs == [web_search_call]


@pytest.mark.parametrize(
    "output_type",
    [
        "code_interpreter_call",
        "computer_call",
        "custom_tool_call",
        "file_search_call",
        "function_call",
        "image_generation_call",
        "local_shell_call",
        "mcp_approval_request",
        "mcp_call",
        "mcp_list_tools",
        "reasoning",
        "web_search_call",
    ],
)
def test_split_on_model_output_item_type(output_type: str):
    user = NeMoGymEasyInputMessage(role="user", content="hi", type="message")
    output_item = SimpleNamespace(type=output_type)
    inputs, outputs = split_responses_input_output_items([user, output_item])
    assert inputs == [user]
    assert outputs == [output_item]


def test_split_input_only_items():
    system = NeMoGymEasyInputMessage(role="system", content="policy", type="message")
    user = NeMoGymEasyInputMessage(role="user", content="hi", type="message")
    inputs, outputs = split_responses_input_output_items([system, user])
    assert inputs == [system, user]
    assert outputs == []


def test_round_trip_with_tool_calls(converter: ChatCompletionsConverter):
    """A chat message with reasoning + tool calls survives a round trip back to chat params."""
    choice = NeMoGymChoice(
        index=0,
        finish_reason="tool_calls",
        message=NeMoGymChatCompletionMessage(
            role="assistant",
            content="<think>thinking</think>chatting",
            tool_calls=[
                NeMoGymChatCompletionMessageToolCall(
                    id="call_1",
                    type="function",
                    function=NeMoGymFunction(name="get_weather", arguments='{"city": "nyc"}'),
                )
            ],
        ),
    )
    output_items = converter.postprocess_chat_response(choice)
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(input=[item.model_dump() for item in output_items])
    )
    assistant_msg = params.messages[0]
    assert assistant_msg["role"] == "assistant"
    assert assistant_msg["content"] == "<think>thinking</think>chatting"
    assert assistant_msg["tool_calls"][0]["function"]["name"] == "get_weather"


# ===========================================================================
# training_variant_of
# ===========================================================================


def test_training_variant_of_returns_the_registered_variant():
    assert training_variant_of(NeMoGymResponseOutputMessage) is NeMoGymResponseOutputMessageForTraining


def test_training_variant_of_covers_everything_postprocess_can_emit():
    """postprocess_assistant_message_dict passes response_output[-1] to training_variant_of, so
    every class it appends must be registered."""
    for cls in (
        NeMoGymResponseReasoningItem,
        NeMoGymResponseOutputMessage,
        NeMoGymResponseFunctionToolCall,
    ):
        assert training_variant_of(cls) is not None


def test_downconverting_an_unsupported_type_names_it_and_the_way_out():
    """A Responses-only item reaching a chat backend must say which type and what to do.

    This is the sibling of the training-variant error.
    It fires mid-rollout, on whichever model server downconverts.
    The message names the type rather than dumping the item, because an item can carry an opaque blob.
    """
    converter = ChatCompletionsConverter(return_token_id_information=False)
    params = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {
                "type": "file_search_call",
                "id": "fs_1",
                "queries": ["a-query-that-should-not-reach-the-error"],
                "status": "completed",
            }
        ]
    )

    with pytest.raises(NotImplementedError) as excinfo:
        converter.responses_to_chat_completion_create_params(params)

    message = str(excinfo.value)
    assert "'file_search_call'" in message, "the error must name the offending type"
    assert "Responses through" in message, "the error must point at the way out"
    assert "a-query-that-should-not-reach-the-error" not in message, (
        "the item payload must not be interpolated into the error"
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("background", True),
        ("context_management", []),
        ("conversation", "conv_1"),
        ("include", ["reasoning.encrypted_content"]),
        ("max_tool_calls", 2),
        ("previous_response_id", "resp_1"),
        ("prompt", {"id": "pmpt_1"}),
        ("truncation", "auto"),
    ],
)
def test_downconverting_present_responses_only_fields_fails_explicitly(
    converter: ChatCompletionsConverter, field: str, value
):
    params = NeMoGymResponseCreateParamsNonStreaming(input="hi", **{field: value})

    with pytest.raises(NotImplementedError, match=field):
        converter.responses_to_chat_completion_create_params(params)


def test_downconverting_treats_empty_include_as_absent(converter: ChatCompletionsConverter):
    params = NeMoGymResponseCreateParamsNonStreaming(input="hi", include=[])

    chat_params = converter.responses_to_chat_completion_create_params(params)

    assert "include" not in chat_params.model_dump(exclude_unset=True)
    assert chat_params.messages == [{"content": [{"text": "hi", "type": "text"}], "role": "user"}]


def test_downconverting_null_responses_only_fields_treats_them_as_absent(converter: ChatCompletionsConverter):
    params = NeMoGymResponseCreateParamsNonStreaming(
        input="hi",
        background=None,
        context_management=None,
        conversation=None,
        include=None,
        max_tool_calls=None,
        previous_response_id=None,
        prompt=None,
        truncation=None,
    )

    converted = converter.responses_to_chat_completion_create_params(params)

    assert converted.messages == [{"content": [{"text": "hi", "type": "text"}], "role": "user"}]


def test_downconverting_drops_include_when_configured(converter: ChatCompletionsConverter):
    # `include` selects extra fields on the response object and does not change what the model
    # generates, so a chat backend answers the request faithfully without it.
    params = NeMoGymResponseCreateParamsNonStreaming(input="hi", include=["reasoning.encrypted_content"])

    converted = converter.responses_to_chat_completion_create_params(params, drop_unrepresentable_request_fields=True)

    assert converted.messages == [{"content": [{"text": "hi", "type": "text"}], "role": "user"}]


@pytest.mark.parametrize(
    "reasoning",
    [
        {"effort": "high", "summary": "auto"},
        {"effort": "high", "generate_summary": "auto"},
        {"effort": "high", "summary": "detailed", "generate_summary": "concise"},
    ],
)
def test_downconverting_drops_reporting_only_reasoning_fields_when_configured(
    converter: ChatCompletionsConverter, reasoning: dict
):
    # The summary fields, under the current and the deprecated name, select what the provider
    # reports back. The effort is the only reasoning field a chat completion carries, and it still
    # travels.
    params = NeMoGymResponseCreateParamsNonStreaming(input="hi", reasoning=reasoning)

    converted = converter.responses_to_chat_completion_create_params(params, drop_unrepresentable_request_fields=True)

    assert converted.reasoning_effort == "high"
    assert converted.messages == [{"content": [{"text": "hi", "type": "text"}], "role": "user"}]


@pytest.mark.parametrize("context", ["auto", "current_turn", "all_turns"])
def test_downconverting_rejects_a_reasoning_context_by_default(converter: ChatCompletionsConverter, context: str):
    params = NeMoGymResponseCreateParamsNonStreaming(input="hi", reasoning={"effort": "high", "context": context})

    with pytest.raises(NotImplementedError, match="context"):
        converter.responses_to_chat_completion_create_params(params)


@pytest.mark.parametrize("context", ["auto", "all_turns"])
def test_downconverting_drops_a_reasoning_context_the_conversion_behaves_as_when_configured(
    converter: ChatCompletionsConverter, context: str, caplog: pytest.LogCaptureFixture
):
    """The conversion passes every replayed reasoning item to the backend and leaves what is rendered
    to its chat template: what `all_turns` and `auto` ask for. The Codex CLI sends `all_turns` with
    a model catalog that enables reasoning context."""
    params = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {"role": "user", "content": "fix the test"},
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Look first."}]},
            {"type": "function_call", "call_id": "call_1", "name": "shell", "arguments": '{"command":"ls"}'},
            {"type": "function_call_output", "call_id": "call_1", "output": "a.py"},
        ],
        reasoning={"effort": "high", "summary": "auto", "context": context},
    )

    with caplog.at_level("DEBUG", logger="nemo_gym.models.chat_completions_converter"):
        converted = converter.responses_to_chat_completion_create_params(
            params, drop_unrepresentable_request_fields=True
        )

    assert converted.reasoning_effort == "high"
    # The earlier turn's reasoning still reaches the backend with the call it led to.
    assert converted.messages[1]["content"] == "<think>Look first.</think>"
    assert "['summary', 'context']" in caplog.text


def test_downconverting_still_rejects_a_current_turn_reasoning_context_when_configured(
    converter: ChatCompletionsConverter,
):
    """`current_turn` asks the provider to leave the earlier turns' reasoning out of the prompt. The
    conversion passes every reasoning item on, so it refuses the value even with the switch on."""
    params = NeMoGymResponseCreateParamsNonStreaming(
        input="hi", reasoning={"effort": "high", "context": "current_turn"}
    )

    with pytest.raises(NotImplementedError, match="context"):
        converter.responses_to_chat_completion_create_params(params, drop_unrepresentable_request_fields=True)


def test_downconverting_replayed_turn_merges_text_and_tool_call(converter: ChatCompletionsConverter):
    # A harness replays a prior model turn as separate items: the assistant message (possibly
    # without annotations, as the Codex CLI sends it) and the function call. They must fold back
    # into one assistant chat message with the text kept and the tool-call id unchanged.
    params = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]},
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Let me inspect the workload first."}],
            },
            {"type": "function_call", "call_id": "chatcmpl-tool-KNOWN0000", "name": "exec_command", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "chatcmpl-tool-KNOWN0000", "output": "ok"},
        ]
    )

    converted = converter.responses_to_chat_completion_create_params(params)

    assert [m["role"] for m in converted.messages] == ["user", "assistant", "tool"]
    assistant = converted.messages[1]
    assert assistant["content"] == "Let me inspect the workload first."
    assert [(c["id"], c["function"]["name"]) for c in assistant["tool_calls"]] == [
        ("chatcmpl-tool-KNOWN0000", "exec_command")
    ]
    assert converted.messages[2]["tool_call_id"] == "chatcmpl-tool-KNOWN0000"


def test_downconverting_json_object_text_format(converter: ChatCompletionsConverter):
    params = NeMoGymResponseCreateParamsNonStreaming(input="hi", text={"format": {"type": "json_object"}})

    converted = converter.responses_to_chat_completion_create_params(params)

    assert converted.response_format == {"type": "json_object"}


def test_downconverting_json_schema_text_format(converter: ChatCompletionsConverter):
    schema = {
        "type": "object",
        "properties": {"score": {"type": "integer"}},
        "required": ["score"],
        "additionalProperties": False,
    }
    params = NeMoGymResponseCreateParamsNonStreaming(
        input="hi",
        text={"format": {"type": "json_schema", "name": "evaluation", "schema": schema, "strict": True}},
    )

    converted = converter.responses_to_chat_completion_create_params(params)

    assert converted.response_format == {
        "type": "json_schema",
        "json_schema": {"name": "evaluation", "schema": schema, "strict": True},
    }


def test_downconverting_json_schema_preserves_description_without_defaulting_strict(
    converter: ChatCompletionsConverter,
):
    schema = {"type": "object", "properties": {"score": {"type": "integer"}}}
    params = NeMoGymResponseCreateParamsNonStreaming(
        input="hi",
        text={
            "format": {
                "type": "json_schema",
                "name": "evaluation",
                "description": "Score the response.",
                "schema": schema,
            }
        },
    )

    converted = converter.responses_to_chat_completion_create_params(params)

    assert converted.response_format == {
        "type": "json_schema",
        "json_schema": {
            "name": "evaluation",
            "description": "Score the response.",
            "schema": schema,
        },
    }


@pytest.mark.parametrize("field", ["context", "generate_summary", "summary"])
def test_downconverting_responses_only_reasoning_fields_fails_explicitly(
    converter: ChatCompletionsConverter, field: str
):
    params = NeMoGymResponseCreateParamsNonStreaming(input="hi", reasoning={field: "auto"})

    with pytest.raises(NotImplementedError, match=field):
        converter.responses_to_chat_completion_create_params(params)


def test_training_variant_of_raises_a_named_error_for_an_unregistered_class():
    """An unregistered class raises NotImplementedError, not KeyError."""

    class _NotAnItem:
        pass

    with pytest.raises(NotImplementedError, match="has no ForTraining variant"):
        training_variant_of(_NotAnItem)


def test_empty_include_preserves_reasoning_and_tool_history(converter: ChatCompletionsConverter):
    params = NeMoGymResponseCreateParamsNonStreaming(
        include=[],
        input=[
            {"role": "user", "content": "Inspect the repository"},
            {"type": "reasoning", "id": "r1", "summary": [{"type": "summary_text", "text": "Check files first"}]},
            {"type": "function_call", "call_id": "c1", "name": "shell", "arguments": '{"cmd":"ls"}'},
            {"type": "function_call_output", "call_id": "c1", "output": "README.md"},
        ],
    )
    converted = converter.responses_to_chat_completion_create_params(params)
    without_include = params.model_copy(update={"include": None})
    assert converted == converter.responses_to_chat_completion_create_params(without_include)
    assert converted.messages[1]["content"] == "<think>Check files first</think>"
    assert converted.messages[1]["tool_calls"][0]["id"] == "c1"
    assert converted.messages[2]["content"] == "README.md"
    assert params.include == []
    assert params.input[1].summary[0].text == "Check files first"


# ===========================================================================
# Conversion without repeated dump and validation passes
# ===========================================================================

_TOKENS = {"prompt_token_ids": [1, 2, 3], "generation_token_ids": [4, 5], "generation_log_probs": [-0.1, -0.2]}


def _completion(message: dict) -> NeMoGymChatCompletion:
    return NeMoGymChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "created": 123,
            "model": "test",
            "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
        }
    )


def test_request_token_metadata_comes_from_the_items_and_is_not_shared_with_them():
    converter = ChatCompletionsConverter(return_token_id_information=True)
    request = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {"role": "user", "content": "q"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}", **_TOKENS},
            {"type": "function_call_output", "call_id": "c1", "output": "r"},
            {"role": "assistant", "type": "message", "content": "a", **_TOKENS, "prompt_token_ids": [9]},
        ]
    )
    before = request.model_dump()

    messages = converter.responses_to_chat_completion_create_params(request).messages

    assert messages[1]["prompt_token_ids"] == [1, 2, 3]
    assert messages[3]["prompt_token_ids"] == [9]
    # The chat request owns its lists: editing it cannot reach the source request.
    assert messages[1]["prompt_token_ids"] is not request.input[1].prompt_token_ids
    assert request.model_dump() == before


def test_request_token_metadata_carried_as_extras_still_reaches_the_next_assistant_turn():
    # A custom tool output has no training variant, so its token fields stay extras on the base model.
    # As before this change, token metadata on a non-assistant item reaches the next assistant message.
    converter = ChatCompletionsConverter(return_token_id_information=True, custom_tool_strategy="function_bridge")
    request = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {"type": "custom_tool_call_output", "call_id": "c1", "output": "r", **_TOKENS},
            {"role": "assistant", "type": "message", "content": "a"},
        ]
    )

    messages = converter.responses_to_chat_completion_create_params(request).messages

    assert messages[1]["prompt_token_ids"] == [1, 2, 3]
    assert messages[1]["generation_log_probs"] == [-0.1, -0.2]


def test_request_token_metadata_null_extras_count_as_absent():
    converter = ChatCompletionsConverter(return_token_id_information=True, custom_tool_strategy="function_bridge")
    request = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {"type": "custom_tool_call_output", "call_id": "c1", "output": "r", **_TOKENS},
            {"role": "assistant", "type": "message", "content": "a"},
        ]
    )
    # A dump with exclude_none drops null extras, so nulled token extras mean no token metadata.
    for name in _TOKENS:
        setattr(request.input[0], name, None)

    messages = converter.responses_to_chat_completion_create_params(request).messages

    assert messages[1] == {"role": "assistant", "content": "a"}


def test_request_raw_dict_with_null_token_fields_is_rejected():
    converter = ChatCompletionsConverter(return_token_id_information=True)
    request = NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "q"}])
    # A raw dict added after validation is dumped with its null values, so its token fields are present
    # and invalid rather than absent.
    request.input.append({"type": "message", "role": "assistant", "content": "a", **dict.fromkeys(_TOKENS)})

    with pytest.raises(ValidationError):
        converter.responses_to_chat_completion_create_params(request)


def test_request_without_token_metadata_drops_nothing_from_the_messages():
    converter = ChatCompletionsConverter(return_token_id_information=True)
    request = NeMoGymResponseCreateParamsNonStreaming(
        input=[{"role": "user", "content": "q"}, {"role": "assistant", "type": "message", "content": "a"}]
    )

    messages = converter.responses_to_chat_completion_create_params(request).messages

    assert messages == [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]


def test_response_items_keep_every_field_set_for_replay():
    converter = ChatCompletionsConverter(return_token_id_information=False)
    completion = _completion(
        {
            "role": "assistant",
            "content": "<think>plan</think>answer",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
        }
    )

    response = converter.chat_completion_to_response(
        NeMoGymResponseCreateParamsNonStreaming(input="q", model="test"), completion
    )

    for item in response.output:
        assert item.model_fields_set == set(type(item).model_fields)
    # An exclude_unset dump, as request replay makes, still carries the null fields.
    reasoning, message, call = response.model_dump(exclude_unset=True)["output"]
    assert "encrypted_content" in reasoning and reasoning["encrypted_content"] is None
    assert "phase" in message and message["phase"] is None
    assert "namespace" in call and call["namespace"] is None


def test_response_token_metadata_is_copied_from_the_backend_completion():
    converter = ChatCompletionsConverter(return_token_id_information=True)
    completion = _completion({"role": "assistant", "content": "answer", **_TOKENS})

    response = converter.chat_completion_to_response(
        NeMoGymResponseCreateParamsNonStreaming(input="q", model="test"), completion
    )

    (item,) = response.output
    assert isinstance(item, NeMoGymResponseOutputMessageForTraining)
    assert item.prompt_token_ids == [1, 2, 3]
    assert item.model_fields_set == set(type(item).model_fields)
    assert item.prompt_token_ids is not completion.choices[0].message.prompt_token_ids


def test_response_token_metadata_is_dropped_when_not_requested():
    converter = ChatCompletionsConverter(return_token_id_information=False)
    completion = _completion({"role": "assistant", "content": "answer", **_TOKENS})

    response = converter.chat_completion_to_response(
        NeMoGymResponseCreateParamsNonStreaming(input="q", model="test"), completion
    )

    (item,) = response.output
    assert type(item) is NeMoGymResponseOutputMessage
    assert "prompt_token_ids" not in item.model_dump()


@pytest.mark.parametrize(
    ("message", "expected_keys"),
    [
        ({"role": "developer", "content": "d"}, {"role", "content"}),
        ({"role": "system", "content": "s"}, {"role", "content"}),
        ({"role": "user", "content": "u"}, {"role", "content"}),
        ({"role": "tool", "content": "t", "tool_call_id": "c1"}, {"role", "content", "tool_call_id"}),
        ({"role": "assistant", "content": "a"}, {"role", "content"}),
        ({"role": "assistant", "content": "a", **_TOKENS}, {"role", "content", *_TOKENS}),
    ],
)
def test_chat_message_union_picks_the_member_by_role_and_token_metadata(message, expected_keys):
    params = NeMoGymChatCompletionCreateParamsNonStreaming(messages=[message])

    assert set(params.messages[0]) == expected_keys


@pytest.mark.parametrize(
    "message",
    [
        {"role": "narrator", "content": "x"},
        {"content": "no role"},
        {"role": "user", "content": "u", **_TOKENS},
        {"role": "assistant", "content": "a", "prompt_token_ids": [1]},
        {"role": "developer", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]},
    ],
)
def test_chat_message_union_rejects_messages_no_member_accepts(message):
    with pytest.raises(ValidationError):
        NeMoGymChatCompletionCreateParamsNonStreaming(messages=[message])


@pytest.mark.parametrize("message", [{"role": "narrator", "content": "x"}, {"content": "no role"}, "text"])
def test_chat_message_without_a_known_role_gets_one_error_naming_the_roles(message):
    with pytest.raises(ValidationError) as excinfo:
        NeMoGymChatCompletionCreateParamsNonStreaming(messages=[message])

    (error,) = excinfo.value.errors()
    assert error["type"] == "chat_message_role"
    assert "role" in error["msg"] and "assistant" in error["msg"]


# ===========================================================================
# preserve_thinking_blocks: signed provider thinking through the Responses side
# ===========================================================================

SIGNED_BLOCKS = [{"type": "thinking", "thinking": "ls -a shows dotfiles.", "signature": "EqQBCkgIBhABGAIiQ..."}]


def _assistant_with_thinking() -> dict:
    # LiteLLM's Anthropic chat answer: a reasoning summary, signed blocks, a tool call.
    return {
        "role": "assistant",
        "content": "<think>Use ls -a.</think>",
        "provider_specific_fields": {"thinking_blocks": SIGNED_BLOCKS},
        "tool_calls": [
            {
                "id": "toolu_1",
                "type": "function",
                "function": {"name": "exec_command", "arguments": '{"cmd": "ls -a"}'},
            }
        ],
    }


@pytest.mark.parametrize("content", [None, []])
def test_preserve_thinking_blocks_round_trip(content) -> None:
    converter = ChatCompletionsConverter(return_token_id_information=False, preserve_thinking_blocks=True)
    output = converter.postprocess_assistant_message_dict(_assistant_with_thinking())
    reasoning = [o for o in output if o.type == "reasoning"]
    reasoning[0].content = content
    assert len(reasoning) == 1
    assert reasoning[0].summary[0].text == "Use ls -a."
    assert ChatCompletionsConverter.decode_thinking_blocks(reasoning[0].encrypted_content) == SIGNED_BLOCKS

    # The next turn as a Responses client (Codex) sends it: the output items verbatim, then the tool result.
    items = [o.model_dump(exclude_none=True) for o in output]
    params = converter.responses_to_chat_completion_create_params(
        NeMoGymResponseCreateParamsNonStreaming(
            input=[
                {"role": "user", "content": "List /tmp."},
                *items,
                {"type": "function_call_output", "call_id": "toolu_1", "output": ".\n.hidden"},
            ]
        )
    )
    messages = [dict(m) for m in params.messages]
    assistant = next(m for m in messages if m["role"] == "assistant")
    assert assistant["thinking_blocks"] == SIGNED_BLOCKS
    assert "<think>" not in (assistant.get("content") or "")  # the blocks carry the thinking, not the summary
    assert assistant["tool_calls"][0]["id"] == "toolu_1"
    assert messages[-1]["role"] == "tool"
    # Validation keeps the field on the outbound body.
    dumped = params.model_dump(exclude_none=True)
    assert next(m for m in dumped["messages"] if m["role"] == "assistant")["thinking_blocks"] == SIGNED_BLOCKS


def test_preserve_thinking_blocks_does_not_discard_separate_reasoning_content() -> None:
    converter = ChatCompletionsConverter(return_token_id_information=False, preserve_thinking_blocks=True)
    params = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "A readable summary"}],
                "encrypted_content": converter.encode_thinking_blocks(SIGNED_BLOCKS),
                "content": [{"type": "reasoning_text", "text": "Keep this separate reasoning"}],
            }
        ]
    )
    with pytest.raises(NotImplementedError, match="reasoning content/encrypted_content cannot be preserved"):
        converter.responses_to_chat_completion_create_params(params)


def test_thinking_blocks_ignored_unless_enabled() -> None:
    converter = ChatCompletionsConverter(return_token_id_information=False)
    output = converter.postprocess_assistant_message_dict(_assistant_with_thinking())
    reasoning = [o for o in output if o.type == "reasoning"]
    assert reasoning[0].encrypted_content is None
    # And an encoded item from elsewhere is still refused by a converter without the flag.
    with pytest.raises(NotImplementedError):
        converter.responses_to_chat_completion_create_params(
            NeMoGymResponseCreateParamsNonStreaming(
                input=[
                    {
                        "type": "reasoning",
                        "id": "rs_1",
                        "summary": [],
                        "encrypted_content": ChatCompletionsConverter.encode_thinking_blocks(SIGNED_BLOCKS),
                    }
                ]
            )
        )


def test_preserve_thinking_blocks_creates_item_without_summary() -> None:
    converter = ChatCompletionsConverter(return_token_id_information=False, preserve_thinking_blocks=True)
    message = _assistant_with_thinking()
    message["content"] = "Running it."
    message["thinking_blocks"] = message.pop("provider_specific_fields")["thinking_blocks"]
    reasoning = [o for o in converter.postprocess_assistant_message_dict(message) if o.type == "reasoning"]
    assert reasoning and reasoning[0].summary == []
    assert ChatCompletionsConverter.decode_thinking_blocks(reasoning[0].encrypted_content) == SIGNED_BLOCKS
