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
"""Send a Chat Completions request to an endpoint's /v1/responses and read the reply as a chat completion.

An endpoint that serves a reasoning model on both routes can return less on /v1/chat/completions: a reply's
encrypted reasoning arrives there as one item, while /v1/responses returns every item, each message's ``phase`` and
the order of the two. These two functions let a model server keep its Chat Completions path (request preparation,
capture, streaming to the harness) and make only the endpoint call on /v1/responses.

The reply's reasoning and message items go on the chat message as ``reasoning_items``, in the order the model wrote
them. A request whose assistant message carries them again gets them back as the same input items.
"""

import time
from typing import Any

from nemo_gym.core.responses_api_types import chat_content_part_to_responses
from nemo_gym.models.reasoning_items_store import REASONING_ITEMS_KEY, reasoning_items_of


# Chat Completions fields /v1/responses has no counterpart for, and the ones converted below.
_NOT_FORWARDED = frozenset(
    {
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "reasoning_effort",
        "response_format",
        "verbosity",
        "tools",
        "tool_choice",
        "stream",
        "stream_options",
        "n",
        "stop",
        "seed",
        "logprobs",
        "logit_bias",
        "functions",
        "function_call",
        "modalities",
        "audio",
        "prediction",
        "web_search_options",
    }
)
_ENCRYPTED_REASONING = "reasoning.encrypted_content"


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text") or "" for part in content if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _input_content(content: Any) -> Any:
    if isinstance(content, list):
        return [chat_content_part_to_responses(part) if isinstance(part, dict) else part for part in content]
    return "" if content is None else content


def _output_text_of(item: dict[str, Any]) -> str:
    return "".join(
        part.get("text") or ""
        for part in item.get("content") or []
        if isinstance(part, dict) and part.get("type") == "output_text"
    )


def _assistant_items(message: dict[str, Any], custom_call_ids: set[str]) -> list[dict[str, Any]]:
    kept = [item for item in reasoning_items_of(message) or [] if isinstance(item, dict)]
    text = _text_of(message.get("content"))
    kept_messages = [item for item in kept if item.get("type") == "message"]
    # The kept message items stand in for the text only when they are that text: a harness may have edited or
    # dropped it, and then the request's own text is what the model is shown.
    replay_messages = bool(text.strip()) and "\n\n".join(map(_output_text_of, kept_messages)).strip() == text.strip()
    items = [item for item in kept if item.get("type") == "reasoning" or (replay_messages and item in kept_messages)]
    if text and not replay_messages:
        items.append({"role": "assistant", "content": text})
    for call in message.get("tool_calls") or []:
        if call.get("type") == "custom":
            custom = call.get("custom") or {}
            custom_call_ids.add(call["id"])
            items.append(
                {
                    "type": "custom_tool_call",
                    "call_id": call["id"],
                    "name": custom.get("name"),
                    "input": custom.get("input") or "",
                }
            )
        else:
            function = call.get("function") or {}
            items.append(
                {
                    "type": "function_call",
                    "call_id": call["id"],
                    "name": function.get("name"),
                    "arguments": function.get("arguments") or "{}",
                }
            )
    return items


def _tools(tools: list[Any]) -> list[Any]:
    converted = []
    for tool in tools:
        if isinstance(tool, dict) and tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            converted.append({"type": "function", **tool["function"]})
        elif isinstance(tool, dict) and tool.get("type") == "custom" and isinstance(tool.get("custom"), dict):
            converted.append({"type": "custom", **tool["custom"]})
        else:
            converted.append(tool)
    return converted


def _tool_choice(choice: Any) -> Any:
    if isinstance(choice, dict) and choice.get("type") in ("function", "custom"):
        named = choice.get(choice["type"])
        if isinstance(named, dict):
            return {"type": choice["type"], "name": named.get("name")}
    return choice


def _text_format(response_format: Any) -> dict[str, Any] | None:
    if not isinstance(response_format, dict) or response_format.get("type") in (None, "text"):
        return None
    if response_format.get("type") == "json_schema" and isinstance(response_format.get("json_schema"), dict):
        return {"type": "json_schema", **response_format["json_schema"]}
    return response_format


def chat_request_to_responses_request(body: dict[str, Any]) -> dict[str, Any]:
    """The /v1/responses request that asks for the same generation as a Chat Completions request body.

    Encrypted reasoning is always requested and nothing is stored at the endpoint (``store: false``), so the reply
    holds everything a later request needs to carry.
    """
    request = {key: value for key, value in body.items() if key not in _NOT_FORWARDED}
    custom_call_ids: set[str] = set()
    items: list[dict[str, Any]] = []
    for message in body.get("messages") or []:
        role = message.get("role")
        if role == "assistant":
            items.extend(_assistant_items(message, custom_call_ids))
        elif role == "tool":
            call_id = message.get("tool_call_id")
            output_type = "custom_tool_call_output" if call_id in custom_call_ids else "function_call_output"
            items.append({"type": output_type, "call_id": call_id, "output": _input_content(message.get("content"))})
        elif role in ("system", "developer", "user"):
            items.append({"role": role, "content": _input_content(message.get("content"))})
    request["input"] = items
    request["store"] = False
    request["include"] = sorted({*(body.get("include") or []), _ENCRYPTED_REASONING})
    output_limit = body.get("max_completion_tokens") or body.get("max_tokens")
    if output_limit is not None:
        request["max_output_tokens"] = output_limit
    if body.get("reasoning_effort") is not None:
        request["reasoning"] = {**(body.get("reasoning") or {}), "effort": body["reasoning_effort"]}
    text = {**(body.get("text") or {})}
    text_format = _text_format(body.get("response_format"))
    if text_format is not None:
        text["format"] = text_format
    if body.get("verbosity") is not None:
        text["verbosity"] = body["verbosity"]
    if text:
        request["text"] = text
    if body.get("tools"):
        request["tools"] = _tools(body["tools"])
        if body.get("tool_choice") is not None:
            request["tool_choice"] = _tool_choice(body["tool_choice"])
    return request


def _token_details(details: Any) -> dict[str, int]:
    return {key: value for key, value in (details or {}).items() if type(value) is int}


def _finish_reason(reply: dict[str, Any], has_tool_calls: bool) -> str:
    if reply.get("status") == "incomplete":
        reason = (reply.get("incomplete_details") or {}).get("reason")
        if reason == "content_filter":
            return "content_filter"
        return "length"
    return "tool_calls" if has_tool_calls else "stop"


def responses_reply_to_chat_completion(reply: dict[str, Any]) -> dict[str, Any]:
    """The chat completion that says what a /v1/responses reply says.

    The reply's reasoning and message items go on the message as ``reasoning_items``, in their order, for
    :func:`chat_request_to_responses_request` to put back.
    """
    texts: list[str] = []
    summaries: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []
    refusal = None
    for item in reply.get("output") or []:
        kind = item.get("type")
        if kind == "reasoning":
            kept.append({key: value for key, value in item.items() if key != "status"})
            summaries.extend(part.get("text") or "" for part in item.get("summary") or [] if isinstance(part, dict))
        elif kind == "message":
            texts.append(_output_text_of(item))
            for part in item.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "refusal":
                    refusal = part.get("refusal")
            # The endpoint stores nothing, so the item's ID names nothing it could look up.
            kept.append({key: value for key, value in item.items() if key not in ("id", "status")})
        elif kind == "function_call":
            tool_calls.append(
                {
                    "id": item["call_id"],
                    "type": "function",
                    "function": {"name": item["name"], "arguments": item.get("arguments") or "{}"},
                }
            )
        elif kind == "custom_tool_call":
            tool_calls.append(
                {
                    "id": item["call_id"],
                    "type": "custom",
                    "custom": {"name": item["name"], "input": item.get("input") or ""},
                }
            )
    text = "\n\n".join(part for part in texts if part)
    message: dict[str, Any] = {"role": "assistant", "content": text or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    if refusal:
        message["refusal"] = refusal
    if any(summaries):
        message["reasoning_content"] = "\n\n".join(part for part in summaries if part)
    if kept:
        message[REASONING_ITEMS_KEY] = kept
    usage = reply.get("usage") or {}
    prompt_tokens = usage.get("input_tokens") or 0
    completion_tokens = usage.get("output_tokens") or 0
    return {
        "id": reply.get("id"),
        "object": "chat.completion",
        "created": int(reply.get("created_at") or time.time()),
        "model": reply.get("model"),
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": _finish_reason(reply, bool(tool_calls)),
                "logprobs": None,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": usage.get("total_tokens") or prompt_tokens + completion_tokens,
            "prompt_tokens_details": _token_details(usage.get("input_tokens_details")),
            "completion_tokens_details": _token_details(usage.get("output_tokens_details")),
        },
    }
