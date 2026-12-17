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
from typing import Any

from nemo_gym.models.chat_via_responses import chat_request_to_responses_request, responses_reply_to_chat_completion


def _reasoning(tag: str) -> dict[str, Any]:
    return {"id": f"rs_{tag}", "type": "reasoning", "summary": [], "content": [], "encrypted_content": f"blob-{tag}"}


def _message(text: str, phase: str) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": phase,
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _function_call(call_id: str) -> dict[str, Any]:
    return {
        "id": f"fc_{call_id}",
        "type": "function_call",
        "status": "completed",
        "call_id": call_id,
        "name": "bash",
        "arguments": '{"command":"ls"}',
    }


def _reply(*output: dict[str, Any], **fields: Any) -> dict[str, Any]:
    return {
        "id": "resp_1",
        "created_at": 1700000000,
        "model": "m",
        "status": "completed",
        "output": list(output),
        "usage": {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 30, "audio_tokens": None},
            "output_tokens": 50,
            "output_tokens_details": {"reasoning_tokens": 40, "text_tokens": None},
            "total_tokens": 150,
        },
        **fields,
    }


TOOLS = [
    {
        "type": "function",
        "function": {"name": "bash", "description": "Run a command.", "parameters": {"type": "object"}},
    }
]


class TestReplyAsChatCompletion:
    def test_a_tool_turn_keeps_every_reasoning_item_and_message_in_the_order_written(self) -> None:
        reply = _reply(
            _reasoning("a"),
            _message("I will list the files.", "commentary"),
            _reasoning("b"),
            _function_call("call_1"),
            _function_call("call_2"),
        )

        completion = responses_reply_to_chat_completion(reply)

        choice = completion["choices"][0]
        message = choice["message"]
        assert choice["finish_reason"] == "tool_calls"
        assert message["content"] == "I will list the files."
        assert [call["id"] for call in message["tool_calls"]] == ["call_1", "call_2"]
        assert message["tool_calls"][0]["function"] == {"name": "bash", "arguments": '{"command":"ls"}'}
        kept = message["reasoning_items"]
        assert [item["type"] for item in kept] == ["reasoning", "message", "reasoning"]
        assert [kept[0]["encrypted_content"], kept[2]["encrypted_content"]] == ["blob-a", "blob-b"]
        assert kept[1]["phase"] == "commentary"
        assert "id" not in kept[1] and "status" not in kept[1]

    def test_usage_counts_cached_and_cache_write_tokens_as_the_chat_route_names_them(self) -> None:
        usage = responses_reply_to_chat_completion(_reply(_message("done", "final_answer")))["usage"]

        assert usage["prompt_tokens"] == 100
        assert usage["completion_tokens"] == 50
        assert usage["total_tokens"] == 150
        assert usage["prompt_tokens_details"] == {"cached_tokens": 60, "cache_write_tokens": 30}
        assert usage["completion_tokens_details"] == {"reasoning_tokens": 40}

    def test_a_final_answer_stops_and_a_cut_reply_reports_its_limit(self) -> None:
        final = responses_reply_to_chat_completion(_reply(_reasoning("a"), _message("done", "final_answer")))
        cut = responses_reply_to_chat_completion(
            _reply(_reasoning("a"), status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        )
        filtered = responses_reply_to_chat_completion(
            _reply(status="incomplete", incomplete_details={"reason": "content_filter"})
        )

        assert final["choices"][0]["finish_reason"] == "stop"
        assert final["choices"][0]["message"]["content"] == "done"
        assert cut["choices"][0]["finish_reason"] == "length"
        assert cut["choices"][0]["message"]["content"] is None
        assert filtered["choices"][0]["finish_reason"] == "content_filter"

    def test_a_reasoning_summary_is_the_readable_reasoning_and_a_custom_tool_call_keeps_its_input(self) -> None:
        summarized = {**_reasoning("a"), "summary": [{"type": "summary_text", "text": "Looked at the tests."}]}
        patch = {"type": "custom_tool_call", "call_id": "call_9", "name": "apply_patch", "input": "*** Begin Patch"}

        message = responses_reply_to_chat_completion(_reply(summarized, patch))["choices"][0]["message"]

        assert message["reasoning_content"] == "Looked at the tests."
        assert message["tool_calls"] == [
            {"id": "call_9", "type": "custom", "custom": {"name": "apply_patch", "input": "*** Begin Patch"}}
        ]


class TestRequestForTheResponsesRoute:
    def test_a_conversation_becomes_input_items_with_the_same_roles_calls_and_outputs(self) -> None:
        body = {
            "model": "m",
            "messages": [
                {"role": "system", "content": "You fix tests."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "fix it"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": "Listing.",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
                        {"id": "call_2", "type": "custom", "custom": {"name": "apply_patch", "input": "*** Begin"}},
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "a.py"},
                {"role": "tool", "tool_call_id": "call_2", "content": [{"type": "text", "text": "patched"}]},
            ],
        }

        items = chat_request_to_responses_request(body)["input"]

        assert items == [
            {"role": "system", "content": "You fix tests."},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "fix it"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "auto"},
                ],
            },
            {"role": "assistant", "content": "Listing."},
            {"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": "{}"},
            {"type": "custom_tool_call", "call_id": "call_2", "name": "apply_patch", "input": "*** Begin"},
            {"type": "function_call_output", "call_id": "call_1", "output": "a.py"},
            {
                "type": "custom_tool_call_output",
                "call_id": "call_2",
                "output": [{"type": "input_text", "text": "patched"}],
            },
        ]

    def test_request_fields_take_their_responses_names_and_chat_only_fields_are_left_out(self) -> None:
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": TOOLS,
            "tool_choice": {"type": "function", "function": {"name": "bash"}},
            "max_completion_tokens": 128000,
            "max_tokens": 4096,
            "reasoning_effort": "high",
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": {"type": "object"}, "strict": True},
            },
            "verbosity": "low",
            "temperature": 1.0,
            "timeout": 1800,
            "stream": True,
            "stream_options": {"include_usage": True},
            "n": 1,
            "stop": ["END"],
            "store": True,
        }

        request = chat_request_to_responses_request(body)

        assert request["tools"] == [
            {"type": "function", "name": "bash", "description": "Run a command.", "parameters": {"type": "object"}}
        ]
        assert request["tool_choice"] == {"type": "function", "name": "bash"}
        assert request["max_output_tokens"] == 128000
        assert request["reasoning"] == {"effort": "high"}
        assert request["text"] == {
            "format": {"type": "json_schema", "name": "answer", "schema": {"type": "object"}, "strict": True},
            "verbosity": "low",
        }
        assert request["temperature"] == 1.0
        assert request["timeout"] == 1800
        # Nothing is kept at the endpoint, so the reply has to hold the reasoning a later request carries.
        assert request["store"] is False
        assert request["include"] == ["reasoning.encrypted_content"]
        for chat_only in (
            "messages",
            "max_tokens",
            "max_completion_tokens",
            "reasoning_effort",
            "stream",
            "n",
            "stop",
        ):
            assert chat_only not in request

    def test_a_reply_read_as_chat_and_carried_back_is_sent_as_the_items_the_model_wrote(self) -> None:
        reply = _reply(
            _reasoning("a"),
            _message("I will list the files.", "commentary"),
            _reasoning("b"),
            _function_call("call_1"),
        )
        message = responses_reply_to_chat_completion(reply)["choices"][0]["message"]
        history = [
            {"role": "user", "content": "fix it"},
            message,
            {"role": "tool", "tool_call_id": "call_1", "content": "a.py"},
        ]

        items = chat_request_to_responses_request({"model": "m", "messages": history})["input"]

        assert [item.get("type", item.get("role")) for item in items] == [
            "user",
            "reasoning",
            "message",
            "reasoning",
            "function_call",
            "function_call_output",
        ]
        assert items[1]["encrypted_content"] == "blob-a"
        assert items[2]["phase"] == "commentary"
        assert items[2]["content"][0]["text"] == "I will list the files."
        assert items[3]["encrypted_content"] == "blob-b"

    def test_text_a_harness_changed_or_dropped_is_sent_as_the_request_has_it(self) -> None:
        reply = _reply(_reasoning("a"), _message("I will list the files.", "commentary"), _function_call("call_1"))
        message = responses_reply_to_chat_completion(reply)["choices"][0]["message"]

        edited = chat_request_to_responses_request(
            {"model": "m", "messages": [{**message, "content": "Listing files (shortened)."}]}
        )["input"]
        dropped = chat_request_to_responses_request({"model": "m", "messages": [{**message, "content": None}]})[
            "input"
        ]

        assert [item.get("type", item.get("role")) for item in edited] == ["reasoning", "assistant", "function_call"]
        assert edited[1] == {"role": "assistant", "content": "Listing files (shortened)."}
        assert [item["type"] for item in dropped] == ["reasoning", "function_call"]

    def test_an_assistant_turn_without_kept_items_is_its_text_and_its_calls(self) -> None:
        turn = {
            "role": "assistant",
            "content": [{"type": "text", "text": "Listing."}],
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": ""}}],
        }

        items = chat_request_to_responses_request({"model": "m", "messages": [turn]})["input"]

        assert items == [
            {"role": "assistant", "content": "Listing."},
            {"type": "function_call", "call_id": "call_1", "name": "bash", "arguments": "{}"},
        ]
