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
"""Tests for the ingress (inverse) direction of the shared AnthropicConverter.

The egress direction (Responses -> Anthropic request, Anthropic response -> Responses) is
covered by responses_api_models/anthropic_model/tests/test_app.py. These tests cover the new
inverse direction used by an Anthropic Messages ingress proxy, plus round-trips that guard the
two directions against drift.
"""

import copy
import json
import re

import pytest
from anthropic.types import Message

from nemo_gym.core.responses_api_types import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseInputTokensDetails,
    NeMoGymResponseOutputTokensDetails,
    NeMoGymResponseUsage,
)
from nemo_gym.models.anthropic_converter import AnthropicConverter


PNG_DATA_URL = "data:image/png;base64,aGVsbG8="  # "hello"


def _converter() -> AnthropicConverter:
    return AnthropicConverter()


class TestAnthropicRequestToResponses:
    def test_system_string_and_user_text(self) -> None:
        params = _converter().anthropic_request_to_responses(
            {
                "model": "m",
                "system": "Be concise.",
                "max_tokens": 256,
                "temperature": 0.5,
                "top_p": 0.9,
                "messages": [{"role": "user", "content": "Hello"}],
            }
        )
        assert params.instructions == "Be concise."
        assert params.model == "m"
        assert params.max_output_tokens == 256
        assert params.temperature == 0.5
        assert params.top_p == 0.9
        assert len(params.input) == 1
        assert params.input[0].role == "user"
        assert params.input[0].content == "Hello"

    @pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
    def test_forwarded_output_config_effort_becomes_the_reasoning_effort(self, effort: str) -> None:
        body = {"model": "m", "max_tokens": 8, "messages": [], "output_config": {"effort": effort}}
        forwarded = _converter().anthropic_request_to_responses(body, forward_reasoning_effort=True)
        dropped = _converter().anthropic_request_to_responses(body)
        assert forwarded.reasoning == {"effort": effort}
        assert "reasoning" not in dropped.model_dump(exclude_unset=True)

    @pytest.mark.parametrize("output_config", ["high", ["effort"], 3])
    def test_output_config_is_not_read_when_the_effort_is_dropped(self, output_config: object) -> None:
        params = _converter().anthropic_request_to_responses(
            {"model": "m", "max_tokens": 8, "messages": [], "output_config": output_config}
        )
        assert "reasoning" not in params.model_dump(exclude_unset=True)

    @pytest.mark.parametrize("output_config", [None, {}, {"effort": None}, {"format": {"type": "json_schema"}}])
    def test_request_without_an_effort_leaves_reasoning_unset(self, output_config: object) -> None:
        params = _converter().anthropic_request_to_responses(
            {"model": "m", "max_tokens": 8, "messages": [], "output_config": output_config},
            forward_reasoning_effort=True,
        )
        assert "reasoning" not in params.model_dump(exclude_unset=True)

    def test_system_block_list_is_joined(self) -> None:
        params = _converter().anthropic_request_to_responses(
            {
                "system": [
                    {"type": "text", "text": "Answer concisely."},
                    {"type": "text", "text": "Use JSON."},
                ],
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        assert params.instructions == "Answer concisely.\nUse JSON."

    def test_no_system_leaves_instructions_unset(self) -> None:
        params = _converter().anthropic_request_to_responses(
            {"max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}
        )
        assert params.instructions is None

    def test_system_list_without_text_leaves_instructions_unset(self) -> None:
        # A system list that contributes no usable text (empty-text blocks) yields no instructions.
        params = _converter().anthropic_request_to_responses(
            {
                "system": [{"type": "text", "text": ""}],
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        assert params.instructions is None

    def test_system_role_message_passes_through(self) -> None:
        # Anthropic allows a "system" role inside messages (distinct from the top-level system
        # param); it is forwarded as a system input item rather than dropped or merged.
        params = _converter().anthropic_request_to_responses(
            {
                "max_tokens": 10,
                "messages": [
                    {"role": "system", "content": "stay terse"},
                    {"role": "user", "content": "hi"},
                ],
            }
        )
        assert params.input[0].role == "system"
        assert params.input[0].content == "stay terse"
        assert params.input[1].role == "user"

    def test_nonleading_system_message_becomes_a_user_message_with_the_note(self) -> None:
        body = {
            "max_tokens": 10,
            "messages": [
                {"role": "system", "content": "stay terse"},
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "the environment"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "call", "name": "run", "input": {}}]},
                {"role": "system", "content": [{"type": "text", "text": "a reminder"}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call", "content": "done"}]},
            ],
        }
        params = _converter().anthropic_request_to_responses(body, nonleading_system_note="An operator wrote:")
        items = [item.model_dump(exclude_none=True) for item in params.input]

        # The system message that opens the conversation keeps its role, and the two nonleading ones become user
        # messages. The second of them follows the tool result that it preceded.
        assert [(item.get("role"), item["type"]) for item in items] == [
            ("system", "message"),
            ("user", "message"),
            ("user", "message"),
            (None, "function_call"),
            (None, "function_call_output"),
            ("user", "message"),
        ]
        note = {"type": "input_text", "text": "An operator wrote:"}
        assert items[2]["content"] == [note, {"type": "input_text", "text": "the environment"}]
        assert items[5]["content"] == [note, {"type": "input_text", "text": "a reminder"}]
        # Without the note every system message keeps its role and its place.
        unchanged = _converter().anthropic_request_to_responses(body).input
        assert [getattr(item, "role", None) for item in unchanged] == [
            "system",
            "user",
            "system",
            None,
            "system",
            None,
        ]

    @pytest.mark.parametrize("separate", [True, False], ids=["results in separate messages", "results in one message"])
    def test_nonleading_system_message_follows_every_result_of_parallel_tool_calls(self, separate: bool) -> None:
        calls = [{"type": "tool_use", "id": call, "name": "run", "input": {}} for call in ("a", "b")]
        results = [{"type": "tool_result", "tool_use_id": call, "content": "done"} for call in ("a", "b")]
        if separate:
            result_messages = [{"role": "user", "content": [result]} for result in results]
        else:
            result_messages = [{"role": "user", "content": results}]
        body = {
            "max_tokens": 10,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": calls},
                {"role": "system", "content": "a reminder"},
                *result_messages,
            ],
        }
        params = _converter().anthropic_request_to_responses(body, nonleading_system_note="An operator wrote:")
        items = [item.model_dump(exclude_none=True) for item in params.input]

        # The converted message follows the last result, so no message separates a result from its tool call.
        assert [(item["type"], item.get("call_id") or item.get("role")) for item in items] == [
            ("message", "user"),
            ("function_call", "a"),
            ("function_call", "b"),
            ("function_call_output", "a"),
            ("function_call_output", "b"),
            ("message", "user"),
        ]
        assert items[-1]["content"][0] == {"type": "input_text", "text": "An operator wrote:"}

    def test_nonleading_system_message_precedes_the_user_text_behind_tool_results(self) -> None:
        result = {"type": "tool_result", "tool_use_id": "a", "content": "done"}
        layouts = {
            "one message": [{"role": "user", "content": [result, {"type": "text", "text": "NEXT"}]}],
            "two messages": [{"role": "user", "content": [result]}, {"role": "user", "content": "NEXT"}],
        }
        converted = {}
        for layout, user_messages in layouts.items():
            body = {
                "max_tokens": 10,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "run", "input": {}}]},
                    {"role": "system", "content": "NOTICE"},
                    *user_messages,
                ],
            }
            params = _converter().anthropic_request_to_responses(body, nonleading_system_note="An operator wrote:")
            converted[layout] = [item.model_dump(exclude_none=True) for item in params.input]

        # The converted message follows the tool result and precedes the user text in both layouts.
        assert converted["one message"] == converted["two messages"]
        assert [item.get("call_id") or item["content"] for item in converted["one message"]] == [
            "hi",
            "a",
            "a",
            [{"type": "input_text", "text": "An operator wrote:"}, {"type": "input_text", "text": "NOTICE"}],
            "NEXT",
        ]

    def test_note_precedes_the_text_that_a_mid_conv_system_block_wraps(self) -> None:
        wrapped = [{"type": "text", "text": "the environment"}, {"type": "text", "text": "a rule"}]
        system_content = [{"type": "mid_conv_system", "content": wrapped}, {"type": "text", "text": "a reminder"}]
        body = {
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}, {"role": "system", "content": system_content}],
        }
        params = _converter().anthropic_request_to_responses(body, nonleading_system_note="An operator wrote:")

        # The text blocks of the mid_conv_system block take its place, in their order.
        assert params.input[1].role == "user"
        assert [part["text"] for part in params.input[1].content] == [
            "An operator wrote:",
            "the environment",
            "a rule",
            "a reminder",
        ]

    def test_nonleading_system_message_without_a_block_adds_no_user_message(self) -> None:
        contents = {"no block": [], "an empty mid_conv_system block": [{"type": "mid_conv_system", "content": []}]}
        converted = {}
        for form, content in contents.items():
            body = {
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "hi"}, {"role": "system", "content": content}],
            }
            params = _converter().anthropic_request_to_responses(body, nonleading_system_note="An operator wrote:")
            converted[form] = [item.model_dump(exclude_none=True) for item in params.input]

        # No user message holds the note alone.
        assert converted == dict.fromkeys(contents, [{"role": "user", "content": "hi", "type": "message"}])

    @pytest.mark.parametrize(
        ("first", "malformed"),
        [
            ("hi", {"role": "system", "content": None}),
            ("hi", {"role": "system", "content": ["text"]}),
            ("hi", {"role": "system", "content": [{"type": "mid_conv_system", "content": "text"}]}),
            ("hi", {"role": "user", "content": ["text"]}),
            ("hi", {"content": "no role"}),
            # The conversion refuses the first message before it reaches the block that is no mapping.
            ([{"type": "document"}], {"role": "user", "content": ["text"]}),
        ],
        ids=[
            "no content",
            "a system block that is no mapping",
            "a mid_conv_system block whose content is no list",
            "a user block that is no mapping",
            "no role",
            "a user block that is no mapping behind a refused block",
        ],
    )
    def test_note_leaves_malformed_content_to_the_conversion(self, first: str | list, malformed: dict) -> None:
        body = {"max_tokens": 10, "messages": [{"role": "user", "content": first}, malformed]}
        with pytest.raises(Exception) as without_note:
            _converter().anthropic_request_to_responses(body)
        with pytest.raises(type(without_note.value), match=re.escape(str(without_note.value))):
            _converter().anthropic_request_to_responses(body, nonleading_system_note="An operator wrote:")

    def test_document_block_becomes_a_text_block_with_the_note(self) -> None:
        document = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}}
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBO"}}
        body = {
            "max_tokens": 10,
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "stay terse"}, document]},
                {"role": "user", "content": "read report.pdf"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "call", "name": "Read", "input": {}}]},
                # The Claude Code CLI attaches a PDF that its Read tool read whole after the tool result.
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "call", "content": "PDF file read: report.pdf"},
                        document,
                    ],
                },
                {"role": "assistant", "content": [{"type": "tool_use", "id": "next", "name": "Read", "input": {}}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "next",
                            "content": [{"type": "text", "text": "attached:"}, document, image],
                        },
                        {"type": "text", "text": "and another"},
                        document,
                        image,
                    ],
                },
            ],
        }
        sent = copy.deepcopy(body)
        params = _converter().anthropic_request_to_responses(body, document_note="The file was not read.")
        items = [item.model_dump(exclude_none=True) for item in params.input]
        note = {"type": "input_text", "text": "The file was not read."}
        picture = {"type": "input_image", "image_url": "data:image/png;base64,iVBO", "detail": "auto"}

        assert [(item.get("role"), item["type"]) for item in items] == [
            ("system", "message"),
            ("user", "message"),
            (None, "function_call"),
            (None, "function_call_output"),
            ("user", "message"),
            (None, "function_call"),
            (None, "function_call_output"),
            ("user", "message"),
        ]
        assert items[0]["content"] == [{"type": "input_text", "text": "stay terse"}, note]
        assert items[3]["output"] == "PDF file read: report.pdf"
        assert items[4]["content"] == "The file was not read."
        # A document among the content blocks of a tool result is replaced there, and the image beside it is kept.
        assert items[6]["output"] == [{"type": "input_text", "text": "attached:"}, note, picture]
        assert items[7]["content"] == [{"type": "input_text", "text": "and another"}, note, picture]
        # The request is left as it was, down to the blocks of a tool result.
        assert body == sent

    def test_document_block_of_a_nonleading_system_message_is_replaced_with_both_notes(self) -> None:
        document = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}}
        wrapped = {"type": "mid_conv_system", "content": [{"type": "text", "text": "the environment"}, document]}
        body = {
            "max_tokens": 10,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": [wrapped]},
                {"role": "system", "content": [document]},
            ],
        }
        params = _converter().anthropic_request_to_responses(
            body, nonleading_system_note="An operator wrote:", document_note="The file was not read."
        )
        items = [item.model_dump(exclude_none=True) for item in params.input]

        assert [item["role"] for item in items] == ["user", "user", "user"]
        assert [part["text"] for part in items[1]["content"]] == [
            "An operator wrote:",
            "the environment",
            "The file was not read.",
        ]
        assert [part["text"] for part in items[2]["content"]] == ["An operator wrote:", "The file was not read."]

    @pytest.mark.parametrize("in_tool_result", [False, True])
    def test_document_block_raises_without_a_note(self, in_tool_result: bool) -> None:
        document = {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}}
        result = {"type": "tool_result", "tool_use_id": "call", "content": [document] if in_tool_result else "read"}
        body = {
            "max_tokens": 10,
            "messages": [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "call", "name": "Read", "input": {}}]},
                {"role": "user", "content": [result] if in_tool_result else [result, document]},
            ],
        }
        with pytest.raises(NotImplementedError, match="document"):
            _converter().anthropic_request_to_responses(body)
        params = _converter().anthropic_request_to_responses(body, document_note="The file was not read.")
        items = [item.model_dump(exclude_none=True) for item in params.input]
        if in_tool_result:
            assert [item["type"] for item in items] == ["function_call", "function_call_output"]
            assert items[1]["output"] == "The file was not read."
        else:
            assert [item["type"] for item in items] == ["function_call", "function_call_output", "message"]
            assert (items[1]["output"], items[2]["content"]) == ("read", "The file was not read.")

    def test_document_note_leaves_a_request_without_a_document_unchanged(self) -> None:
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBO"}}
        body = {
            "max_tokens": 10,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}, image]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "call", "name": "run", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call"}]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "next", "name": "run", "input": {}}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "next",
                            "content": [{"type": "text", "text": "a"}, image],
                        }
                    ],
                },
                {"role": "user", "content": "thanks"},
            ],
        }
        with_note = _converter().anthropic_request_to_responses(body, document_note="The file was not read.")
        assert with_note == _converter().anthropic_request_to_responses(body)

    def test_user_text_and_image_blocks(self) -> None:
        params = _converter().anthropic_request_to_responses(
            {
                "max_tokens": 10,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What is this?"},
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="},
                            },
                        ],
                    }
                ],
            }
        )
        content = params.input[0].content
        assert content[0] == {"type": "input_text", "text": "What is this?"}
        assert content[1]["type"] == "input_image"
        assert content[1]["image_url"] == PNG_DATA_URL

    def test_assistant_tool_use_becomes_function_call(self) -> None:
        params = _converter().anthropic_request_to_responses(
            {
                "max_tokens": 10,
                "messages": [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "calling"},
                            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"city": "Paris"}},
                        ],
                    }
                ],
            }
        )
        # text message, then function_call
        assert params.input[0].role == "assistant"
        assert params.input[0].content == "calling"
        fc = params.input[1]
        assert fc.type == "function_call"
        assert fc.call_id == "toolu_1"
        assert fc.name == "lookup"
        assert json.loads(fc.arguments) == {"city": "Paris"}

    def test_tool_result_becomes_function_call_output(self) -> None:
        params = _converter().anthropic_request_to_responses(
            {
                "max_tokens": 10,
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny"}],
                    }
                ],
            }
        )
        out = params.input[0]
        assert out.type == "function_call_output"
        assert out.call_id == "toolu_1"
        assert out.output == "Sunny"

    def test_tool_result_block_list_content_is_flattened(self) -> None:
        params = _converter().anthropic_request_to_responses(
            {
                "max_tokens": 10,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
                            }
                        ],
                    }
                ],
            }
        )
        assert params.input[0].output == "a\nb"

    def test_thinking_block_becomes_reasoning_item(self) -> None:
        params = _converter().anthropic_request_to_responses(
            {
                "max_tokens": 10,
                "messages": [
                    {
                        "role": "assistant",
                        "content": [{"type": "thinking", "thinking": "hmm", "signature": "sig-1"}],
                    }
                ],
            }
        )
        item = params.input[0]
        assert item.type == "reasoning"
        assert item.summary[0].text == "hmm"
        assert item.encrypted_content is None

    def test_tools_and_tool_choice_variants(self) -> None:
        conv = _converter()
        params = conv.anthropic_request_to_responses(
            {
                "max_tokens": 10,
                "messages": [{"role": "user", "content": "x"}],
                "tools": [{"name": "f", "description": "d", "input_schema": {"type": "object", "properties": {}}}],
                "tool_choice": {"type": "any"},
            }
        )
        assert params.tools[0]["type"] == "function"
        assert params.tools[0]["name"] == "f"
        assert params.tools[0]["parameters"] == {"type": "object", "properties": {}}
        assert params.tool_choice == "required"

        assert conv._anthropic_tool_choice_to_responses({"type": "auto"}) == "auto"
        assert conv._anthropic_tool_choice_to_responses({"type": "none"}) == "none"
        assert conv._anthropic_tool_choice_to_responses({"type": "tool", "name": "f"}) == {
            "type": "function",
            "name": "f",
        }
        assert conv._anthropic_tool_choice_to_responses(None) is None

    def test_unsupported_block_raises(self) -> None:
        import pytest

        with pytest.raises(NotImplementedError):
            _converter().anthropic_request_to_responses(
                {
                    "max_tokens": 10,
                    "messages": [{"role": "user", "content": [{"type": "video", "data": "x"}]}],
                }
            )

    def test_unsupported_tool_choice_raises(self) -> None:
        import pytest

        with pytest.raises(NotImplementedError):
            _converter()._anthropic_tool_choice_to_responses({"type": "weird"})

    def test_unsupported_image_source_raises(self) -> None:
        import pytest

        with pytest.raises(NotImplementedError):
            _converter()._anthropic_image_to_input_part({"source": {"type": "url", "url": "http://x"}})

    def test_unsupported_image_media_type_raises(self) -> None:
        import pytest

        with pytest.raises(ValueError):
            _converter()._anthropic_image_to_input_part(
                {"source": {"type": "base64", "media_type": "image/tiff", "data": "x"}}
            )

    def test_tool_result_image_content_is_preserved(self) -> None:
        params = _converter().anthropic_request_to_responses(
            {
                "max_tokens": 10,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [
                                    {"type": "text", "text": "chart"},
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": "image/png",
                                            "data": "aGVsbG8=",
                                        },
                                    },
                                ],
                            }
                        ],
                    }
                ],
            }
        )

        assert params.input[0].output == [
            {"type": "input_text", "text": "chart"},
            {"type": "input_image", "image_url": PNG_DATA_URL, "detail": "auto"},
        ]


class TestResponsesToAnthropicResponse:
    def _response_from_anthropic(self, anthropic_response: dict):
        conv = _converter()
        request_body = NeMoGymResponseCreateParamsNonStreaming(input="hi")
        return conv, conv.anthropic_to_responses(anthropic_response, request_body=request_body, model="m")

    @pytest.mark.parametrize(
        ("stop_reason", "metadata"),
        [
            ("end_turn", {"native_finish_reason": "repetition"}),
            ("end_turn", {"native_stop_reason": "repetition_detected"}),
            ("end_turn", {"native_stop_reason": 0}),
            ("end_turn", {"native_stop_reason": 11}),
            ("end_turn", {"native_finish_reason": ""}),
            ("end_turn", {"native_finish_reason": "stop", "native_stop_reason": "stop_sequence"}),
            ("end_turn", {}),
            ("end_turn", {"native_finish_reason": None, "native_stop_reason": None}),
            ("tool_use", {"native_finish_reason": "repetition", "native_stop_reason": "repetition_detected"}),
            ("max_tokens", {"native_finish_reason": "repetition", "native_stop_reason": "repetition_detected"}),
            ("refusal", {"native_finish_reason": "repetition", "native_stop_reason": "repetition_detected"}),
        ],
    )
    def test_preserves_provider_termination_without_replacing_anthropic_stop(
        self, stop_reason: str, metadata: dict[str, str | int | None]
    ) -> None:
        content = [{"type": "text", "text": "Retained answer."}]
        if stop_reason == "tool_use":
            content.append({"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"city": "Paris"}})
        usage = {"input_tokens": 3, "output_tokens": 5}
        conv, response = self._response_from_anthropic(
            {"content": content, "stop_reason": stop_reason, "usage": usage}
        )
        response = NeMoGymResponse.model_validate_json(response.model_copy(update=metadata).model_dump_json())
        original = response.model_dump_json()

        result = conv.responses_to_anthropic_response(response, model="m")

        assert result["stop_reason"] == stop_reason
        assert result["content"] == content
        assert result["usage"] == usage
        retained = {
            field: result[field] for field in ("native_finish_reason", "native_stop_reason") if field in result
        }
        assert retained == {field: value for field, value in metadata.items() if value is not None}
        message = Message.model_validate_json(json.dumps(result))
        for field, value in retained.items():
            assert getattr(message, field) == value
            assert type(getattr(message, field)) is type(value)
        assert message.stop_reason == stop_reason
        assert response.model_dump_json() == original

    def test_text_and_tool_use_and_stop_reason(self) -> None:
        conv, resp = self._response_from_anthropic(
            {
                "content": [
                    {"type": "text", "text": "Hello"},
                    {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"a": 1}},
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 5, "output_tokens": 7},
            }
        )
        out = conv.responses_to_anthropic_response(resp, model="m")
        assert out["role"] == "assistant"
        assert out["model"] == "m"
        assert out["content"][0] == {"type": "text", "text": "Hello"}
        tool_use = out["content"][1]
        assert tool_use["type"] == "tool_use"
        assert tool_use["id"] == "toolu_1"
        assert tool_use["input"] == {"a": 1}
        assert out["stop_reason"] == "tool_use"
        assert out["usage"] == {"input_tokens": 5, "output_tokens": 7}

    def test_token_metadata_is_dropped_from_the_anthropic_response(self) -> None:
        conv, resp = self._response_from_anthropic(
            {
                "content": [
                    {"type": "thinking", "thinking": "step", "signature": "sig"},
                    {"type": "text", "text": "Hello"},
                    {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"a": 1}},
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 5, "output_tokens": 7},
            }
        )
        tokens = {
            "prompt_token_ids": [1, 2],
            "generation_token_ids": [3],
            "generation_log_probs": [-0.5],
            "routed_experts": [[[0]]],
        }
        # Served responses carry token metadata on training variants of their output items.
        training_resp = NeMoGymResponse.model_validate(
            {**resp.model_dump(), "output": [{**item.model_dump(), **tokens} for item in resp.output]}
        )
        assert all(item.prompt_token_ids == [1, 2] for item in training_resp.output)

        out = conv.responses_to_anthropic_response(training_resp, model="m")

        assert out == conv.responses_to_anthropic_response(resp, model="m")
        assert not any(field in json.dumps(out) for field in tokens)
        # The mapping ignores token fields either way; the item dumps skip them so the lists are not copied.
        assert not any(field in item for item in conv._iter_output_dicts(training_resp) for field in tokens)

    def test_reasoning_becomes_thinking_block(self) -> None:
        conv, resp = self._response_from_anthropic(
            {
                "content": [
                    {"type": "thinking", "thinking": "step", "signature": "sig"},
                    {"type": "text", "text": "ok"},
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 2},
            }
        )
        out = conv.responses_to_anthropic_response(resp, model="m")
        thinking = out["content"][0]
        assert thinking["type"] == "thinking"
        assert thinking["thinking"] == "step"
        assert thinking["signature"] == "nemo_gym_responses_reasoning:sig"
        assert out["stop_reason"] == "end_turn"

    def test_max_tokens_stop_reason(self) -> None:
        conv, resp = self._response_from_anthropic(
            {
                "content": [{"type": "text", "text": "x"}],
                "stop_reason": "max_tokens",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        )
        out = conv.responses_to_anthropic_response(resp, model="m")
        assert out["stop_reason"] == "max_tokens"

    def test_refusal_stop_reason(self) -> None:
        conv, resp = self._response_from_anthropic(
            {
                "content": [{"type": "text", "text": "x"}],
                "stop_reason": "refusal",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        )
        out = conv.responses_to_anthropic_response(resp, model="m")
        assert out["stop_reason"] == "refusal"

    def test_missing_usage_defaults_to_zero(self) -> None:
        conv = _converter()
        request_body = NeMoGymResponseCreateParamsNonStreaming(input="hi")
        resp = conv.anthropic_to_responses(
            {"content": [{"type": "text", "text": "x"}], "stop_reason": "end_turn"},
            request_body=request_body,
            model="m",
        )
        out = conv.responses_to_anthropic_response(resp, model="m")
        assert out["usage"] == {"input_tokens": 0, "output_tokens": 0}

    def test_reasoning_without_signature_defaults_to_empty(self) -> None:
        # Open-model reasoning carries no Anthropic signature, but the typed Message build
        # requires one — default it to "" rather than dropping the block or crashing.
        conv, resp = self._response_from_anthropic(
            {
                "content": [{"type": "thinking", "thinking": "step"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        )
        out = conv.responses_to_anthropic_response(resp, model="m")
        assert out["content"][0] == {"type": "thinking", "thinking": "step", "signature": ""}

    def test_output_validates_as_anthropic_message(self) -> None:
        # Regression guard: the builder must emit an object the Anthropic SDK accepts as a Message
        # (this is what the internal Message.model_validate enforces on every response).
        conv, resp = self._response_from_anthropic(
            {
                "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"a": 1}},
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 2, "output_tokens": 3},
            }
        )
        out = conv.responses_to_anthropic_response(resp, model="m")
        message = Message.model_validate(out)  # raises if our output drifts from the SDK schema
        assert message.stop_reason == "tool_use"
        assert message.content[1].input == {"a": 1}

    @pytest.mark.parametrize("blank", ["", " ", "\n\t"])
    def test_mixed_response_preserves_blank_text_and_other_blocks(self, blank):
        content = [
            {"type": "thinking", "thinking": "keep reasoning", "signature": ""},
            {"type": "text", "text": blank},
            {"type": "text", "text": "  keep this text\n"},
            {"type": "tool_use", "id": "call-1", "name": "check", "input": {}},
        ]
        conv, response = self._response_from_anthropic({"content": content, "stop_reason": "tool_use"})
        # Build distinct Responses text parts: the inverse converter coalesces
        # adjacent Anthropic text blocks before this serialization boundary.
        payload = response.model_dump(mode="json")
        for item in payload["output"]:
            if item["type"] == "message":
                item["content"] = [
                    {"type": "output_text", "text": block["text"], "annotations": []} for block in content[1:3]
                ]
        response = type(response).model_validate(payload)
        served = conv.responses_to_anthropic_response(response, model="m")
        assert served["content"] == content
        assert served["stop_reason"] == "tool_use"

    def test_empty_output_yields_empty_content(self) -> None:
        # Defensive: a downstream response carrying no output items maps to empty content,
        # which is still a valid Anthropic Message. (Realistic empty responses arrive as an
        # empty message item and are rendered as a single empty text block instead — see
        # TestSharedHelperBranches.test_empty_anthropic_content_yields_empty_message.)
        conv, resp = self._response_from_anthropic(
            {
                "content": [{"type": "text", "text": "x"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 0},
            }
        )
        resp = resp.model_copy(update={"output": []})
        out = conv.responses_to_anthropic_response(resp, model="m")
        assert out["content"] == []
        assert out["stop_reason"] == "end_turn"
        Message.model_validate(out)  # empty content is still a valid Message


class TestAnthropicResponseToSSE:
    def _events(self, anthropic_response: dict):
        raw = list(_converter().anthropic_response_to_sse(anthropic_response))
        parsed = []
        for chunk in raw:
            lines = chunk.strip().split("\n")
            event_type = lines[0].removeprefix("event: ")
            data = json.loads(lines[1].removeprefix("data: "))
            parsed.append((event_type, data))
        return parsed

    def test_event_ordering_and_framing(self) -> None:
        events = self._events(
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"a": 1}},
                ],
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "usage": {"input_tokens": 3, "output_tokens": 4, "cache_read_input_tokens": 2},
            }
        )
        types = [t for t, _ in events]
        assert types == [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
        # message_start carries an empty content list
        assert events[0][1]["message"]["content"] == []
        assert events[0][1]["message"]["stop_reason"] is None
        assert events[0][1]["message"]["usage"] == {
            "input_tokens": 3,
            "output_tokens": 0,
            "cache_read_input_tokens": 2,
        }
        # text delta
        assert events[2][1]["delta"] == {"type": "text_delta", "text": "hi"}
        # tool_use input arrives as input_json_delta
        assert events[5][1]["delta"]["type"] == "input_json_delta"
        assert json.loads(events[5][1]["delta"]["partial_json"]) == {"a": 1}
        # message_delta carries stop_reason + output usage
        assert events[7][1]["delta"]["stop_reason"] == "tool_use"
        assert events[7][1]["usage"] == {"output_tokens": 4}

    def test_missing_usage_stays_absent(self) -> None:
        events = self._events({"content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn"})
        assert "usage" not in events[0][1]["message"]
        assert "usage" not in events[-2][1]
        assert events[-2][1]["delta"]["stop_reason"] == "end_turn"

    def test_thinking_block_delta(self) -> None:
        events = self._events(
            {
                "id": "msg_1",
                "role": "assistant",
                "model": "m",
                "content": [{"type": "thinking", "thinking": "ponder", "signature": "s"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        )
        delta_events = [d for t, d in events if t == "content_block_delta"]
        assert delta_events[0]["delta"] == {"type": "thinking_delta", "thinking": "ponder"}

    def test_unsupported_block_for_sse_raises(self) -> None:
        import pytest

        with pytest.raises(NotImplementedError):
            list(_converter().anthropic_response_to_sse({"content": [{"type": "image"}], "usage": {}}))


class TestRoundTrips:
    def test_request_round_trip_preserves_messages_system_tools(self) -> None:
        conv = _converter()
        original = {
            "model": "claude-sonnet-4-6",
            "system": "Be helpful.",
            "max_tokens": 100,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "weather?"}]},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"city": "Paris"}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny"}]},
            ],
            "tools": [
                {
                    "name": "lookup",
                    "description": "Look up weather.",
                    "input_schema": {"type": "object", "properties": {}},
                }
            ],
            "tool_choice": {"type": "auto"},
        }
        params = conv.anthropic_request_to_responses(original)
        rebuilt = conv.responses_to_anthropic(
            body=params,
            model="claude-sonnet-4-6",
            max_tokens=100,
            thinking=None,
            thinking_budget_tokens=None,
            extra_body={},
        )
        assert rebuilt["system"] == [{"type": "text", "text": "Be helpful."}]
        assert rebuilt["messages"] == original["messages"]
        assert rebuilt["tools"] == [
            {"name": "lookup", "description": "Look up weather.", "input_schema": {"type": "object", "properties": {}}}
        ]
        assert rebuilt["tool_choice"] == {"type": "auto"}

    def test_response_round_trip_preserves_content(self) -> None:
        conv = _converter()
        request_body = NeMoGymResponseCreateParamsNonStreaming(input="hi")
        anthropic_response = {
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"a": 1}},
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 5, "output_tokens": 7},
        }
        resp = conv.anthropic_to_responses(anthropic_response, request_body=request_body, model="m")
        rebuilt = conv.responses_to_anthropic_response(resp, model="m")
        assert rebuilt["content"] == anthropic_response["content"]
        assert rebuilt["stop_reason"] == "tool_use"


class TestSharedHelperBranches:
    """Cover egress/shared helper branches now owned by this module."""

    def test_empty_anthropic_content_yields_empty_message(self) -> None:
        conv = _converter()
        request_body = NeMoGymResponseCreateParamsNonStreaming(input="hi")
        resp = conv.anthropic_to_responses(
            {"content": [], "usage": {"input_tokens": 1, "output_tokens": 0}}, request_body, "m"
        )
        out = conv.responses_to_anthropic_response(resp, model="m")
        assert out["content"] == [{"type": "text", "text": ""}]
        assert out["stop_reason"] == "end_turn"

    def test_output_message_refusal_becomes_text_block(self) -> None:
        blocks = _converter()._output_message_to_anthropic_blocks({"content": [{"type": "refusal", "refusal": "no"}]})
        assert blocks == [{"type": "text", "text": "no"}]

    def test_output_message_unsupported_part_raises(self) -> None:
        import pytest

        with pytest.raises(NotImplementedError):
            _converter()._output_message_to_anthropic_blocks({"content": [{"type": "weird"}]})

    def test_egress_assistant_refusal_block(self) -> None:
        blocks = _converter()._content_to_anthropic_blocks([{"type": "refusal", "refusal": "no"}], "assistant")
        assert blocks == [{"type": "text", "text": "no"}]

    def test_egress_image_url_dict_form(self) -> None:
        block = _converter()._input_image_to_anthropic_block(
            {"type": "input_image", "image_url": {"url": PNG_DATA_URL}}
        )
        assert block["source"]["media_type"] == "image/png"
        assert block["source"]["data"] == "aGVsbG8="

    def test_egress_image_url_non_string_raises(self) -> None:
        import pytest

        with pytest.raises(ValueError):
            _converter()._input_image_to_anthropic_block({"type": "input_image", "image_url": 123})

    def test_parse_image_data_url_jpg_normalized_and_validations(self) -> None:
        import pytest

        conv = _converter()
        media_type, data = conv._parse_image_data_url("data:image/jpg;base64,aGVsbG8=")
        assert media_type == "image/jpeg" and data == "aGVsbG8="

        with pytest.raises(ValueError):  # no base64 data
            conv._parse_image_data_url("data:image/png;base64,")
        with pytest.raises(ValueError):  # not declared base64
            conv._parse_image_data_url("data:image/png,aGVsbG8=")
        with pytest.raises(ValueError):  # unsupported media type
            conv._parse_image_data_url("data:image/tiff;base64,aGVsbG8=")
        with pytest.raises(ValueError):  # invalid base64 payload
            conv._parse_image_data_url("data:image/png;base64,!!!notb64!!!")

    def test_content_to_text_list_and_unsupported(self) -> None:
        import pytest

        conv = _converter()
        assert conv._content_to_text([{"type": "input_text", "text": "a"}, {"type": "text", "text": "b"}]) == "a\nb"
        with pytest.raises(NotImplementedError):
            conv._content_to_text([{"type": "input_image", "image_url": "x"}])

    def test_json_object_from_arguments_rejects_non_object(self) -> None:
        import pytest

        with pytest.raises(ValueError):
            _converter()._json_object_from_arguments("[1, 2]")

    def test_copy_tool_choice_required_maps_to_any(self) -> None:
        conv = _converter()
        anthropic_body: dict = {}
        conv._copy_tool_choice({"tool_choice": "required"}, anthropic_body)
        assert anthropic_body["tool_choice"] == {"type": "any"}


class TestCacheUsage:
    """Anthropic reports cache reads and writes apart from ``input_tokens``; Responses counts them inside it."""

    def _served(self, usage: dict):
        return _converter().anthropic_to_responses(
            {"content": [{"type": "text", "text": "x"}], "stop_reason": "end_turn", "usage": usage},
            request_body=NeMoGymResponseCreateParamsNonStreaming(input="hi"),
            model="m",
        )

    def test_anthropic_cache_reads_and_writes_join_the_responses_input(self) -> None:
        usage = self._served(
            {
                "input_tokens": 200,
                "cache_creation_input_tokens": 100,
                "cache_read_input_tokens": 800,
                "output_tokens": 50,
            }
        ).usage
        assert (usage.input_tokens, usage.input_tokens_details.cached_tokens, usage.output_tokens) == (1100, 800, 50)
        assert usage.input_tokens_details.cache_write_tokens == 100
        assert usage.total_tokens == 1150
        assert usage.output_tokens_details.reasoning_tokens is None

    def test_anthropic_usage_without_cache_counts_reports_none_cached(self) -> None:
        usage = self._served({"input_tokens": 5, "output_tokens": 7}).usage
        assert (usage.input_tokens, usage.input_tokens_details.cached_tokens, usage.total_tokens) == (5, None, 12)

    def test_responses_cached_input_becomes_anthropic_cache_reads(self) -> None:
        conv = _converter()
        response = self._served({"input_tokens": 1, "output_tokens": 1})
        response.usage = NeMoGymResponseUsage(
            input_tokens=1000,
            input_tokens_details=NeMoGymResponseInputTokensDetails(cached_tokens=800),
            output_tokens=50,
            output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=None),
            total_tokens=1050,
        )
        out = conv.responses_to_anthropic_response(response, model="m")
        assert out["usage"] == {"input_tokens": 200, "cache_read_input_tokens": 800, "output_tokens": 50}
        events = [
            json.loads(line.split("data: ", 1)[1]) for line in conv.anthropic_response_to_sse(out) if "data: " in line
        ]
        start = next(event for event in events if event["type"] == "message_start")
        delta = next(event for event in events if event["type"] == "message_delta")
        # The split arrives with message_start; message_delta adds only the output, as Anthropic streams it.
        assert start["message"]["usage"] == {**out["usage"], "output_tokens": 0}
        assert delta["usage"] == {"output_tokens": 50}

    def test_responses_usage_without_a_cache_count_has_no_cache_reads(self) -> None:
        response = self._served({"input_tokens": 5, "output_tokens": 7})
        assert _converter().responses_to_anthropic_response(response, model="m")["usage"] == {
            "input_tokens": 5,
            "output_tokens": 7,
        }

    @pytest.mark.parametrize(
        "usage",
        [
            {"input_tokens": 200, "cache_read_input_tokens": 800, "output_tokens": 50},
            {"input_tokens": 200, "cache_read_input_tokens": 0, "output_tokens": 50},
            {
                "input_tokens": 200,
                "cache_creation_input_tokens": 100,
                "cache_read_input_tokens": 800,
                "output_tokens": 50,
            },
            {"input_tokens": 200, "cache_creation_input_tokens": 100, "output_tokens": 50},
            {"input_tokens": 5, "output_tokens": 7},
        ],
    )
    def test_round_trip_keeps_the_input_without_double_counting_cache_tokens(self, usage: dict) -> None:
        conv = _converter()
        served = self._served(usage)
        rebuilt = conv.responses_to_anthropic_response(served, model="m")
        assert rebuilt["usage"] == usage
        again = self._served(rebuilt["usage"]).usage
        details, served_details = again.input_tokens_details, served.usage.input_tokens_details
        assert (again.input_tokens, details.cached_tokens, details.cache_write_tokens) == (
            served.usage.input_tokens,
            served_details.cached_tokens,
            served_details.cache_write_tokens,
        )


@pytest.mark.parametrize("count", [None, 0, 7])
def test_anthropic_cache_creation_usage_preserves_reported_counts(count: int | None) -> None:
    usage = {"input_tokens": 11, "output_tokens": 3}
    if count is not None:
        usage["cache_creation_input_tokens"] = count

    result = _converter()._usage_to_responses_usage(usage)

    assert result.input_tokens_details.cache_write_tokens == count
    # Responses counts the cache writes inside input_tokens.
    written = count or 0
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (11 + written, 3, 14 + written)
