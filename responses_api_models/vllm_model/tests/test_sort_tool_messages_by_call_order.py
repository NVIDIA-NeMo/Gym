# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import MagicMock

from fastapi import Request

from nemo_gym.server_utils import ServerClient
from responses_api_models.vllm_model.app import VLLMModel, VLLMModelConfig


def make_model(**overrides):
    return VLLMModel(
        config=VLLMModelConfig(
            host="127.0.0.1",
            port=12345,
            entrypoint="app.py",
            name="test",
            base_url="http://unused/v1",
            api_key="dummy",  # pragma: allowlist secret
            model="test",
            return_token_id_information=False,
            uses_reasoning_parser=True,
            **overrides,
        ),
        server_client=MagicMock(spec=ServerClient),
    )


def call(call_id):
    return {"id": call_id, "type": "function", "function": {"name": "read", "arguments": "{}"}}


def result(call_id, content=None):
    return {"role": "tool", "tool_call_id": call_id, "content": content or f"result of {call_id}"}


def image(name):
    return [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{name}"}}]


def preprocess(model, messages):
    body = {"model": "test", "messages": messages}
    return model._preprocess_chat_completion_create_params(Request({"type": "http", "headers": []}), body)


def order(body):
    return [message.get("tool_call_id") or message["role"] for message in body["messages"]]


def test_tool_messages_keep_the_order_of_the_request_by_default():
    messages = [{"role": "assistant", "content": None, "tool_calls": [call("a"), call("b")]}, result("b"), result("a")]

    assert order(preprocess(make_model(), messages)) == ["assistant", "b", "a"]


def test_results_follow_the_order_of_their_calls_and_keep_their_content():
    messages = [
        {"role": "user", "content": "look at the drawings"},
        {"role": "assistant", "content": None, "tool_calls": [call(i) for i in "abcde"]},
        *(result(i, image(i)) for i in "adecb"),
        {"role": "user", "content": "go on"},
    ]

    body = preprocess(make_model(sort_tool_messages_by_call_order=True), messages)

    assert order(body) == ["user", "assistant", "a", "b", "c", "d", "e", "user"]
    assert [m["content"] for m in body["messages"][2:7]] == [image(i) for i in "abcde"]


def test_each_run_is_sorted_by_its_own_assistant_message():
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [call("a"), call("b")]},
        result("b"),
        result("a"),
        {"role": "assistant", "content": None, "tool_calls": [call("c"), call("d")]},
        result("d"),
        {"role": "user", "content": "interrupted"},
        result("c"),
    ]

    body = preprocess(make_model(sort_tool_messages_by_call_order=True), messages)

    # The second run ends at the user message: the result after it is not moved across.
    assert order(body) == ["assistant", "a", "b", "assistant", "d", "user", "c"]


def test_a_result_without_a_call_goes_last_and_equal_results_keep_their_order():
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [call("a"), call("b")]},
        result("x", "first stray"),
        result("b"),
        result("y", "second stray"),
        result("a"),
    ]

    body = preprocess(make_model(sort_tool_messages_by_call_order=True), messages)

    assert order(body) == ["assistant", "a", "b", "x", "y"]


def test_the_order_follows_the_ids_the_mistral_remap_wrote():
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [call("toolu_01first"), call("toolu_02second")]},
        result("toolu_02second", "second"),
        result("toolu_01first", "first"),
    ]

    body = preprocess(make_model(mistral_tool_call_ids=True, sort_tool_messages_by_call_order=True), messages)

    calls = [c["id"] for c in body["messages"][0]["tool_calls"]]
    assert [m["tool_call_id"] for m in body["messages"][1:]] == calls
    assert [m["content"] for m in body["messages"][1:]] == ["first", "second"]
