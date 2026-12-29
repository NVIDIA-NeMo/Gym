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
"""Shared Responses API ↔ Chat Completions converter.

This module contains the translation logic between OpenAI's Responses API format
and the Chat Completions API format. It is used by model servers that need to
convert between the two formats (e.g. vllm_model, inference_provider).
"""

import base64
import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any, ClassVar, Collection, Dict, List, Literal, Optional, Tuple
from uuid import uuid4

from openai.types.completion_usage import CompletionUsage
from openai.types.responses.response_create_params import ToolParam
from pydantic import BaseModel, Field

from nemo_gym._moved_paths import moved_names_getattr
from nemo_gym.core.responses_api_types import (
    TOKEN_METADATA_FIELDS,
    NeMoGymChatCompletion,
    NeMoGymChatCompletionAssistantMessageForTrainingParam,
    NeMoGymChatCompletionAssistantMessageParam,
    NeMoGymChatCompletionContentPartImageParam,
    NeMoGymChatCompletionContentPartVideoUrlParam,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymChatCompletionDeveloperMessageParam,
    NeMoGymChatCompletionMessageParam,
    NeMoGymChatCompletionMessageToolCallFunctionParam,
    NeMoGymChatCompletionMessageToolCallParam,
    NeMoGymChatCompletionSystemMessageParam,
    NeMoGymChatCompletionToolMessageParam,
    NeMoGymChatCompletionToolParam,
    NeMoGymChatCompletionToolUnionParam,
    NeMoGymChatCompletionUserMessageParam,
    NeMoGymChoice,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymFunctionDefinition,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseCustomToolCall,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseInputTokensDetails,
    NeMoGymResponseOutputItem,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseOutputRefusal,
    NeMoGymResponseOutputText,
    NeMoGymResponseOutputTokensDetails,
    NeMoGymResponseReasoningItem,
    NeMoGymResponseUsage,
    NeMoGymSummary,
    Reasoning,
    TokenIDLogProbMixin,
    _validate_atomic_token_metadata,
    chat_content_part_to_responses,
    training_variant_of,
)
from nemo_gym.trajectory.model_call_record import extract_cache_write_tokens


logger = logging.getLogger(__name__)

# Chat tool messages carry text only; with `drop_unrepresentable_request_fields` an image a tool
# returned becomes this text instead of failing the conversion. The wording is neutral on purpose:
# it replaces part of the prompt, and it must not teach the model anything about its own inputs.
_IMAGE_OUTPUT_PLACEHOLDER = "[image omitted from tool output]"

# Responses reasoning fields that only select what the provider reports back (a reasoning
# summary, under its current and its deprecated name), so a Chat Completions backend answers the
# request faithfully without them. With `drop_unrepresentable_request_fields` these are removed
# from the request rather than refused.
_REPORTING_ONLY_REASONING_FIELDS = ("summary", "generate_summary")

# The `reasoning.context` values the conversion already behaves as. The field tells the provider
# which earlier reasoning items to render back to the model. The conversion passes every reasoning
# item the request carries to the backend and leaves what is rendered to its chat template, which
# is what `all_turns` (render them all) and `auto` (the provider's choice) ask for, so with
# `drop_unrepresentable_request_fields` these values are dropped. `current_turn` asks for the
# earlier turns' reasoning to be left out, which the conversion does not do, so it stays refused.
# The Codex CLI sends `all_turns` when its model catalog enables reasoning context.
_DROPPABLE_REASONING_CONTEXTS = ("auto", "all_turns")


def message_content_to_text(content: Any) -> str:
    """Plain text of a chat message content (a string, or a list of text parts)."""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content or [] if isinstance(part, dict))


def leading_message_text(content: Any) -> str:
    """Return the text of a leading system or developer message: its non-empty text parts joined by a newline."""
    if isinstance(content, str):
        return content
    return "\n".join(
        part["text"]
        for part in content or []
        if isinstance(part, dict) and part.get("type") in ("input_text", "output_text", "text") and part.get("text")
    )


def _keep_prompt_cache_breakpoint(part: dict[str, Any], converted: dict[str, Any]) -> dict[str, Any]:
    """The converted Chat Completions part, carrying the Responses part's prompt-cache breakpoint if it has one.

    ``prompt_cache_options`` is forwarded as is, so a request in explicit mode keeps the breakpoints it names.
    """
    if part.get("prompt_cache_breakpoint") is not None:
        converted["prompt_cache_breakpoint"] = part["prompt_cache_breakpoint"]
    return converted


def _chat_text_part(part: dict[str, Any]) -> dict[str, Any]:
    """A Chat Completions text part for a Responses ``input_text`` part, keeping its prompt-cache breakpoint."""
    return _keep_prompt_cache_breakpoint(part, {"type": "text", "text": part["text"]})


def _image_placeholder_part(part: dict[str, Any]) -> dict[str, Any]:
    """The text part that stands in for an image a chat tool message cannot carry, keeping its breakpoint."""
    return _keep_prompt_cache_breakpoint(part, {"type": "text", "text": _IMAGE_OUTPUT_PLACEHOLDER})


def _last_prompt_cache_breakpoint(content: Any) -> dict[str, Any] | None:
    """The prompt-cache breakpoint of the last marked text part of a converted message content, if any."""
    marks = [
        part["prompt_cache_breakpoint"]
        for part in (content if isinstance(content, list) else [])
        if isinstance(part, dict) and part.get("prompt_cache_breakpoint") is not None
    ]
    return marks[-1] if marks else None


def _optional_token_count(value: Any) -> Optional[int]:
    """Return a provider-reported token count without coercing missing/invalid values to zero."""
    return value if type(value) is int and value >= 0 else None


def _usage_detail(usage: Any, detail_group: str, detail_name: str, *top_level_aliases: str) -> Optional[int]:
    """Read one canonical nested token detail, then named provider aliases."""
    details = usage.get(detail_group) if isinstance(usage, dict) else getattr(usage, detail_group, None)
    value = details.get(detail_name) if isinstance(details, dict) else getattr(details, detail_name, None)
    value = _optional_token_count(value)
    if value is not None:
        return value
    for name in top_level_aliases:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        value = _optional_token_count(value)
        if value is not None:
            return value
    return None


def chat_completion_usage_to_response_usage(usage: Optional[CompletionUsage]) -> Optional[NeMoGymResponseUsage]:
    """Convert one Chat Completions ``usage`` block to Responses usage; ``None`` when the provider reported none.

    Agents that make several chat calls per rollout sum these with ``accumulate_response_usage``.
    """
    if not usage:
        return None
    cached_tokens = _usage_detail(
        usage,
        "prompt_tokens_details",
        "cached_tokens",
        "cached_input_tokens",
        "cache_read_input_tokens",
    )
    reasoning_tokens = _usage_detail(
        usage,
        "completion_tokens_details",
        "reasoning_tokens",
        "reasoning_output_tokens",
    )
    return NeMoGymResponseUsage(
        input_tokens=usage.prompt_tokens,
        input_tokens_details=NeMoGymResponseInputTokensDetails(
            cached_tokens=cached_tokens,
            # The model-call record's lookup, so the raw call and its converted usage record the same count.
            cache_write_tokens=extract_cache_write_tokens(usage.model_dump()),
        ),
        output_tokens=usage.completion_tokens,
        output_tokens_details=NeMoGymResponseOutputTokensDetails(reasoning_tokens=reasoning_tokens),
        # Provider totals can use accounting that differs from prompt + completion.
        total_tokens=usage.total_tokens,
    )


@dataclass
class ChatCompletionsConverterState:
    """Buffers of one request conversion.

    A plain dataclass: the converter updates these buffers once or more per input item, and every
    field holds values the converter built itself, so validated assignment would only add cost.
    """

    return_token_id_information: bool

    messages: List[NeMoGymChatCompletionMessageParam] = field(default_factory=list)

    content_buffer: str = ""
    # The latest prompt-cache breakpoint on the buffered assistant text; the flushed message carries it.
    content_cache_breakpoint: Optional[Dict[str, Any]] = None
    refusal_buffer: str = ""
    tool_calls_buffer: List[NeMoGymChatCompletionMessageToolCallParam] = field(default_factory=list)
    # Provider-signed thinking blocks replayed onto the next assistant message (preserve_thinking_blocks).
    thinking_blocks_buffer: List[Dict[str, Any]] = field(default_factory=list)
    assistant_item_buffered: bool = False

    token_information: Optional[TokenIDLogProbMixin] = None

    def flush_assistant(self) -> None:
        if not (self.assistant_item_buffered or self.content_buffer or self.refusal_buffer or self.tool_calls_buffer):
            self.token_information = None
            return

        content: Any = self.content_buffer or None
        if content is not None and self.content_cache_breakpoint is not None:
            # One text part renders as the string does and keeps the breakpoint at the end of the message.
            content = [{"type": "text", "text": content, "prompt_cache_breakpoint": self.content_cache_breakpoint}]
        shared_params = dict(
            content=content,
            role="assistant",
        )
        # Omit rather than send `tool_calls: []` — OpenAI rejects empty arrays.
        if self.tool_calls_buffer:
            shared_params["tool_calls"] = self.tool_calls_buffer
        if self.refusal_buffer:
            shared_params["refusal"] = self.refusal_buffer
        if self.thinking_blocks_buffer:
            shared_params["thinking_blocks"] = self.thinking_blocks_buffer

        if self.return_token_id_information and self.token_information is not None:
            message = NeMoGymChatCompletionAssistantMessageForTrainingParam(
                **shared_params,
                **_token_metadata_fields(self.token_information),
            )
        else:
            message = NeMoGymChatCompletionAssistantMessageParam(**shared_params)

        self.messages.append(message)

        self.content_buffer = ""
        self.content_cache_breakpoint = None
        self.refusal_buffer = ""
        self.tool_calls_buffer = []
        self.thinking_blocks_buffer = []
        self.assistant_item_buffered = False
        self.token_information = None


def _token_information_from_mapping(value: Dict[str, Any]) -> Optional[TokenIDLogProbMixin]:
    """Return validated token metadata when the mapping contains it."""
    _validate_atomic_token_metadata(value)
    if "prompt_token_ids" not in value:
        return None
    return TokenIDLogProbMixin.model_validate(value)


def _token_metadata_fields(token_information: TokenIDLogProbMixin) -> Dict[str, Any]:
    """The set token metadata fields, as ``model_dump(exclude_none=True)`` would give them, without copying.

    The values are the validated lists themselves. On the request side the final
    ``NeMoGymChatCompletionCreateParamsNonStreaming`` validation copies them; on the reply side the
    training variant's validation does. Neither result shares lists with the converter's input.
    """
    fields = {name: getattr(token_information, name, None) for name in TokenIDLogProbMixin.model_fields}
    return {name: value for name, value in fields.items() if value is not None}


def _attach_token_information(
    response_output: List[NeMoGymResponseOutputItem], token_information: TokenIDLogProbMixin
) -> None:
    """Replace the last lifted item with its training variant carrying ``token_information``."""
    last_response_output_item = response_output[-1]
    train_cls = training_variant_of(last_response_output_item.__class__)
    response_output[-1] = train_cls(
        **last_response_output_item.model_dump(),
        **_token_metadata_fields(token_information),
    )


def _input_item_token_information(item: Any) -> Optional[TokenIDLogProbMixin]:
    """The token metadata a Responses input item carries, without dumping the item.

    A training variant was validated with its metadata, so it is returned as is. An item type without
    a training variant can still carry the fields as extras; ``model_dump(exclude_none=True)`` would
    drop null extras, so they are dropped here too before validation. A raw dict placed in ``input``
    after the request was validated is dumped as is, null values included, so it is validated whole.
    """
    if isinstance(item, TokenIDLogProbMixin):
        return item
    if isinstance(item, BaseModel):
        extras = item.model_extra or {}
        return _token_information_from_mapping({key: value for key, value in extras.items() if value is not None})
    if isinstance(item, dict):
        return _token_information_from_mapping(item)
    return None


def _chat_logprobs_to_responses(logprobs: Any) -> Optional[List[Dict[str, Any]]]:
    """Chat choice logprobs in the shape ``ResponseOutputText.logprobs`` expects.

    Same field names on both sides; the Responses models require ``bytes`` to be
    iterable where chat allows null.
    """
    content = getattr(logprobs, "content", None)
    if not content:
        return None

    def _one(entry: Any) -> Dict[str, Any]:
        out = entry.model_dump()
        out["bytes"] = out.get("bytes") or []
        out["top_logprobs"] = [{**alt, "bytes": alt.get("bytes") or []} for alt in (out.get("top_logprobs") or [])]
        return out

    return [_one(entry) for entry in content]


def _align_logprobs_to_text(
    logprobs: Optional[List[Dict[str, Any]]], original: str, removed: List[Tuple[int, int]]
) -> Optional[List[Dict[str, Any]]]:
    """Keep the token entries that survive removing the ``removed`` character spans.

    Reasoning extraction shortens the output text; its logprobs must shrink with it or
    they describe different text. The kept positions come from the removal itself, never
    from searching for the answer text, which may also occur inside the reasoning. If the
    tokens do not reconstruct ``original`` the alignment is unknowable and the logprobs
    are dropped rather than misattributed.
    """
    if not logprobs or not removed:
        return logprobs
    if "".join(e.get("token") or "" for e in logprobs) != original:
        return None
    kept, offset = [], 0
    for entry in logprobs:
        token_end = offset + len(entry.get("token") or "")
        inside_removed = any(start <= offset and token_end <= end for start, end in removed)
        if token_end > offset and not inside_removed:
            kept.append(entry)
        offset = token_end
    return kept or None


# The single parameter of a function-bridged custom tool. It is declared
# exactly `"type": "string"`: schema coercion returns a string-typed value
# byte-verbatim. How the payload crosses the engine depends on the backend's
# tool parser: an XML-style parser (`qwen3_coder`, `nemotron_v3`) carries the
# string value as raw text in its markup, while a JSON-format parser
# (`hermes`, `llama3_json`, `mistral`) makes the model emit the whole
# arguments object as JSON, so the model must JSON-escape the payload and an
# escaping mistake surfaces as plain text with no tool call.
_CUSTOM_TOOL_BRIDGE_PARAMETER = "input"

# One strategy type shared by this converter and the model-server config
# (`BaseResponsesAPIModelConfig.custom_tool_strategy`), so a value added to one
# cannot be rejected by the other.
CustomToolStrategy = Literal["passthrough", "function_bridge"]

# Custom tools whose grammar `format` was already reported dropped at the
# function-bridge lowering. The transcript is reconverted on every model call,
# so an unguarded warning would repeat each turn.
_BRIDGE_GRAMMAR_DROP_WARNED: set = set()

# The JSON types that `tool_parameter_types` can name for a tool parameter.
ToolParameterType = Literal["integer", "boolean"]


def _retype_tool_arguments(arguments: Any, parameter_types: Optional[Dict[str, ToolParameterType]]) -> Any:
    """Convert string parameters of one tool call to the JSON types in `parameter_types`.

    `arguments` is the JSON text of the call's arguments, and `parameter_types`
    maps a parameter name to its type. A parameter is converted only when its
    value is a string that spells a whole number of at most 18 ASCII digits,
    which every 64-bit integer type holds (for `integer`), or `true` or `false`
    in any letter case (for `boolean`). Whitespace and quote characters around
    the value are ignored, because a model also writes `"1000"` or `False`.
    Every other value is kept, and arguments that are not the text of a JSON
    object are returned unchanged. When nothing was converted the same text is
    returned, so a call that the backend already typed is not rewritten.
    """
    if not parameter_types or not isinstance(arguments, str):
        return arguments
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return arguments
    if not isinstance(parsed, dict):
        return arguments
    changed = False
    for key, kind in parameter_types.items():
        value = parsed.get(key)
        if not isinstance(value, str):
            continue
        text = value.strip().strip("\"'").strip()
        if kind == "integer" and re.fullmatch(r"-?[0-9]{1,18}", text):
            parsed[key] = int(text)
            changed = True
        elif kind == "boolean" and text.lower() in ("true", "false"):
            parsed[key] = text.lower() == "true"
            changed = True
    return json.dumps(parsed) if changed else arguments


def _input_items_with_video_results(items: list[dict]) -> Iterator[tuple[dict, bool]]:
    """Keep screenshots returned beside a video, including from a sibling parallel call in the same turn."""
    for is_tool_result, group in groupby(items, key=lambda item: item.get("type") == "function_call_output"):
        if is_tool_result:
            group = list(group)
            has_video = any(
                isinstance(item["output"], list) and any(part["type"] == "input_video" for part in item["output"])
                for item in group
            )
        else:
            has_video = False
        for item in group:
            yield item, has_video


class ChatCompletionsConverter(BaseModel):
    """Converts between OpenAI Responses API and Chat Completions API formats."""

    return_token_id_information: bool
    uses_reasoning_parser: bool = True
    # Carry a Chat Completions provider's signed thinking blocks (LiteLLM's `thinking_blocks` for Anthropic models)
    # through the Responses side: they ride in the reasoning item's encrypted_content, which a Responses client
    # (Codex) returns verbatim, and go back on the next assistant message, so the model sees its own earlier thinking.
    preserve_thinking_blocks: bool = False
    # How a Responses `custom` (free-form) tool crosses a Chat Completions
    # backend that admits function tools only (vLLM's chat schema).
    # "passthrough" keeps the historical behavior: the definition converts to a
    # Chat custom tool and the backend's own validation decides, while replayed
    # `custom_tool_call` history items refuse the conversion. "function_bridge"
    # lowers each custom tool to a function tool with one required plain-string
    # parameter (_CUSTOM_TOOL_BRIDGE_PARAMETER), replays custom-tool history in
    # that lowered form, and the response lift turns a returned call whose name
    # the request declared as custom back into a `custom_tool_call` item.
    custom_tool_strategy: CustomToolStrategy = "passthrough"
    # Keep each ``input_image`` part of a tool call output (e.g. the Codex CLI's view_image) as an
    # ``image_url`` part of the chat tool message, which engines such as vLLM accept and a vision model
    # then sees inside the tool result. Detail "original", which chat lacks, is sent as "high". Off by
    # default: OpenAI's chat tool messages carry text only, so such an output fails the conversion, or
    # becomes a text placeholder with ``drop_unrepresentable_request_fields``.
    inline_tool_output_images: bool = False
    # The JSON type of tool parameters, by tool name and then parameter name.
    # A backend's tool parser types a parameter from the schema that the
    # request declares, so it returns every parameter of a tool that the
    # request did not declare as a string. A harness that runs such a call all
    # the same needs the types back: a returned function call to a tool named
    # here has the listed parameters converted (`_retype_tool_arguments`).
    # Empty leaves every call as the backend returned it.
    tool_parameter_types: Dict[str, Dict[str, ToolParameterType]] = Field(default_factory=dict)

    THINK_TAG_PATTERN: ClassVar = re.compile(r"<think>(.*?)</think>", re.DOTALL)
    THINKING_BLOCKS_PREFIX: ClassVar[str] = "gym.thinking_blocks.v1:"

    @classmethod
    def encode_thinking_blocks(cls, blocks: List[Dict[str, Any]]) -> str:
        return cls.THINKING_BLOCKS_PREFIX + base64.urlsafe_b64encode(json.dumps(blocks).encode()).decode()

    @classmethod
    def decode_thinking_blocks(cls, encrypted_content: Any) -> Optional[List[Dict[str, Any]]]:
        if not isinstance(encrypted_content, str) or not encrypted_content.startswith(cls.THINKING_BLOCKS_PREFIX):
            return None
        return json.loads(base64.urlsafe_b64decode(encrypted_content[len(cls.THINKING_BLOCKS_PREFIX) :]))

    @staticmethod
    def _wrap_reasoning_in_think_tags(texts: List[str]) -> str:
        return "".join(f"<think>{t}</think>" for t in texts if t)

    @classmethod
    def _parse_think_tags(cls, content: str) -> Tuple[List[str], str]:
        matches = cls.THINK_TAG_PATTERN.findall(content)
        cleaned = cls.THINK_TAG_PATTERN.sub("", content)
        return matches, cleaned

    # =======================================================
    # Response create params to Chat Completion create params
    # =======================================================

    def responses_to_chat_completion_create_params(
        self,
        responses_create_params: NeMoGymResponseCreateParamsNonStreaming,
        *,
        drop_unrepresentable_request_fields: bool = False,
    ) -> NeMoGymChatCompletionCreateParamsNonStreaming:
        """Convert Responses create params into Chat Completions create params.

        A Responses field with no Chat Completions representation raises ``NotImplementedError``,
        so the caller can route the request to a server that serves Responses natively. With
        ``drop_unrepresentable_request_fields`` the reporting-only fields are removed from the
        request instead and the conversion proceeds: a non-empty ``include`` (every value; an
        empty one is already treated as absent), ``reasoning.summary`` and
        ``reasoning.generate_summary``, a ``reasoning.context`` of ``auto`` or ``all_turns`` (see
        ``_DROPPABLE_REASONING_CONTEXTS``), and a message ``phase``. An image part in a tool's output
        becomes the text placeholder ``_IMAGE_OUTPUT_PLACEHOLDER``, which does replace that part
        of the prompt, unless ``inline_tool_output_images`` keeps it as an image. A tool result
        batch containing a video retains its media in the corresponding tool messages. Every other
        unrepresentable field, a ``current_turn`` reasoning context included, is still refused.
        """
        # Token metadata is the bulk of a long training transcript, and validating the request already
        # checked it. The dump leaves it out and the loop below reads it from the input models.
        # The exclusion itself slows the dump, so it applies only when an item carries the metadata.
        input_models = responses_create_params.input
        carries_token_metadata = not isinstance(input_models, str) and any(
            isinstance(item, TokenIDLogProbMixin) for item in input_models
        )
        responses_create_params = responses_create_params.model_dump(
            exclude_none=True,
            exclude_unset=True,
            exclude={"input": {"__all__": TOKEN_METADATA_FIELDS}} if carries_token_metadata else None,
        )
        if responses_create_params.get("include") == []:
            del responses_create_params["include"]

        # Codex serializes include=[] even when no additional fields are requested.
        # Only the empty list is equivalent to omission; nonempty includes still require Responses.
        if responses_create_params.get("include") == []:
            responses_create_params.pop("include")

        # `include` selects extra fields on the response object (for example
        # `reasoning.encrypted_content`); it does not change what the model generates.
        if drop_unrepresentable_request_fields:
            dropped_include = responses_create_params.pop("include", None)
            if dropped_include:
                logger.debug(
                    "Dropping Responses `include` %r: a chat backend returns no such fields.", dropped_include
                )

        unsupported_fields = sorted(
            {
                "background",
                "context_management",
                "conversation",
                "include",
                "max_tool_calls",
                "previous_response_id",
                "prompt",
                "truncation",
            }
            & responses_create_params.keys()
        )
        if unsupported_fields:
            raise NotImplementedError(
                f"Responses request field(s) {unsupported_fields} have no Chat Completions "
                "representation, so this request cannot be downconverted. Route it to a model "
                "server that passes Responses through."
            )

        state = ChatCompletionsConverterState(return_token_id_information=self.return_token_id_information)

        response_input = responses_create_params.pop("input")
        if isinstance(response_input, str):
            wrapped_input = {
                "content": [
                    {
                        "text": response_input,
                        "type": "input_text",
                    }
                ],
                "role": "user",
                "type": "message",
            }
            input_messages = [wrapped_input]
        else:
            input_messages = response_input
            # Local tools often construct their result with the default discriminator.
            # exclude_unset omits it even though the input union already identified the item.
            for item, wire in zip(input_models, input_messages):
                if isinstance(item, NeMoGymFunctionCallOutput):
                    wire.setdefault("type", "function_call_output")

        for index, (m, video_results) in enumerate(_input_items_with_video_results(input_messages)):
            if not m.get("type") and m.get("role"):
                m["type"] = "message"

            match m["type"]:
                case "message":
                    self._format_message(
                        m, state, drop_unrepresentable_request_fields=drop_unrepresentable_request_fields
                    )
                case "reasoning":
                    self._format_reasoning(m, state)
                case "function_call":
                    self._format_function_call(m, state)
                case "function_call_output":
                    self._format_function_call_output(
                        m,
                        state,
                        inline_images=self.inline_tool_output_images or video_results,
                        drop_unrepresentable_request_fields=drop_unrepresentable_request_fields,
                    )
                case "custom_tool_call" if self.custom_tool_strategy == "function_bridge":
                    self._format_custom_tool_call(m, state)
                case "custom_tool_call_output" if self.custom_tool_strategy == "function_bridge":
                    # The wire shape matches a function result: a call_id plus a
                    # string or structured-content output.
                    self._format_function_call_output(
                        m,
                        state,
                        drop_unrepresentable_request_fields=drop_unrepresentable_request_fields,
                    )
                case _:
                    # This fires mid-rollout, on whichever model server downconverts.
                    # Most types that reach it are Responses-only by design.
                    # They are not an omission here.
                    # The item itself is left out of the message.
                    # A compaction record carries an opaque blob, and the tag is what identifies the problem.
                    raise NotImplementedError(
                        f"{m['type']!r} has no Chat Completions representation, so this rollout "
                        f"cannot be downconverted. Route it to a model server that passes "
                        f"Responses through (nemo_gym serves these unconverted), or add a "
                        f"`case {m['type']!r}` here if the type does have a chat equivalent."
                    )

            if self.return_token_id_information:
                token_information = (
                    None if isinstance(input_models, str) else _input_item_token_information(input_models[index])
                )
                if token_information is not None:
                    state.token_information = token_information

        state.flush_assistant()

        # The Responses API inserts `instructions` as a system message at the start of the model's
        # context. Chat Completions has no such parameter, so map it explicitly — otherwise it is
        # silently dropped when the remaining params are passed through (extra fields are ignored).
        # The leading run of system/developer messages is folded into the same single system
        # message: chat backends commonly admit only one system message, at position 0 (harnesses
        # like the Codex CLI send instructions plus a leading developer message).
        instructions = responses_create_params.pop("instructions", None)
        if instructions:
            leading_parts = [instructions]
            breakpoint_mark = None
            while state.messages and state.messages[0]["role"] in ("system", "developer"):
                content = state.messages.pop(0)["content"]
                leading_parts.append(leading_message_text(content))
                breakpoint_mark = _last_prompt_cache_breakpoint(content) or breakpoint_mark
            folded = "\n\n".join(leading_parts)
            state.messages.insert(
                0,
                NeMoGymChatCompletionSystemMessageParam(
                    # One text part renders as the joined string does; it carries the folded run's latest
                    # breakpoint, which then marks the end of the system message.
                    content=[{"type": "text", "text": folded, "prompt_cache_breakpoint": breakpoint_mark}]
                    if breakpoint_mark is not None
                    else folded,
                    role="system",
                ),
            )

        model = responses_create_params.pop("model", None)
        if model is not None:
            responses_create_params["model"] = model

        max_output_tokens = responses_create_params.pop("max_output_tokens", None)
        if max_output_tokens is not None:
            responses_create_params["max_tokens"] = max_output_tokens

        reasoning = responses_create_params.pop("reasoning", None)
        if reasoning is not None:
            # A chat completion carries only the effort. The summary fields select what the provider
            # reports back and are dropped when configured. `context` is an instruction about the
            # prompt, dropped when configured only for the values the conversion already behaves as.
            representable_fields = {"effort"}
            if drop_unrepresentable_request_fields:
                representable_fields.update(_REPORTING_ONLY_REASONING_FIELDS)
                if reasoning.get("context") in _DROPPABLE_REASONING_CONTEXTS:
                    representable_fields.add("context")
                dropped_reasoning_fields = [
                    field
                    for field in (*_REPORTING_ONLY_REASONING_FIELDS, "context")
                    if field in representable_fields and reasoning.get(field) is not None
                ]
                if dropped_reasoning_fields:
                    logger.debug(
                        "Dropping Responses reasoning field(s) %s: chat completions carry only the effort.",
                        dropped_reasoning_fields,
                    )
            unsupported_reasoning_fields = sorted(
                field for field, value in reasoning.items() if field not in representable_fields and value is not None
            )
            if unsupported_reasoning_fields:
                raise NotImplementedError(
                    "Responses reasoning field(s) "
                    f"{unsupported_reasoning_fields} have no Chat Completions representation."
                )
            if reasoning.get("effort") is not None:
                responses_create_params["reasoning_effort"] = reasoning["effort"]

        text = responses_create_params.pop("text", None)
        if text is not None:
            text_format = text.get("format")
            if text_format is not None:
                format_type = text_format.get("type")
                if format_type == "json_schema":
                    json_schema = {"name": text_format["name"], "schema": text_format["schema"]}
                    for key in ("strict", "description"):
                        if text_format.get(key) is not None:
                            json_schema[key] = text_format[key]
                    responses_create_params["response_format"] = {
                        "type": "json_schema",
                        "json_schema": json_schema,
                    }
                elif format_type == "json_object":
                    responses_create_params["response_format"] = {"type": "json_object"}
                elif format_type != "text":
                    raise NotImplementedError(f"Unsupported Responses text format type {format_type!r}.")
            if text.get("verbosity") is not None:
                responses_create_params["verbosity"] = text["verbosity"]

        tool_choice = self._responses_to_chat_tool_choice(responses_create_params.pop("tool_choice", None))
        tools = responses_create_params.pop("tools", None)
        if tools and self.custom_tool_strategy == "function_bridge":
            declared_kinds: Dict[str, set] = {}
            for tool_dict in tools:
                if tool_dict.get("type") in {"function", "custom"} and tool_dict.get("name"):
                    declared_kinds.setdefault(str(tool_dict["name"]), set()).add(tool_dict["type"])
            collisions = sorted(name for name, kinds in declared_kinds.items() if len(kinds) == 2)
            if collisions:
                raise ValueError(
                    f"Tools {collisions} are declared both as a function tool and as a custom tool. The "
                    "function bridge lowers each custom tool to a function tool with the same name, so a "
                    "returned call could not be attributed to one of the two. Rename one of them."
                )
        if tools:
            responses_create_params["tools"] = []
            for tool_dict in tools:
                tool_type = tool_dict.get("type")
                if tool_dict.get("allowed_callers") is not None:
                    raise NotImplementedError(
                        "Responses tool caller eligibility has no Chat Completions representation."
                    )
                if tool_dict.get("output_schema") is not None:
                    raise NotImplementedError("Responses tool output schema has no Chat Completions representation.")
                if tool_type not in {"function", "custom"}:
                    raise NotImplementedError(
                        f"Responses tool type {tool_type!r} has no implemented Chat Completions conversion."
                    )
                if tool_dict.get("defer_loading"):
                    raise NotImplementedError(
                        f"Responses {tool_type} tools with defer_loading enabled "
                        "have no Chat Completions representation."
                    )
                tool_dict = tool_dict.copy()
                tool_dict.pop("type", None)
                tool_dict.pop("defer_loading", None)
                if tool_type == "function":
                    tool_dict = {key: value for key, value in tool_dict.items() if value is not None}
                    converted_tool = NeMoGymChatCompletionToolParam(
                        type="function",
                        function=NeMoGymFunctionDefinition(**tool_dict),
                    )
                elif self.custom_tool_strategy == "function_bridge":
                    converted_tool = NeMoGymChatCompletionToolParam(
                        type="function",
                        function=self._custom_tool_to_bridged_function(tool_dict),
                    )
                else:
                    converted_tool = {
                        "type": "custom",
                        "custom": self._responses_custom_tool_to_chat(tool_dict),
                    }
                responses_create_params["tools"].append(converted_tool)
            if tool_choice is not None:
                responses_create_params["tool_choice"] = tool_choice
        else:
            if tool_choice not in (None, "auto", "none"):
                raise ValueError(f"tool_choice={tool_choice!r} requires at least one tool")

            responses_create_params.pop("parallel_tool_calls", None)

        chat_completion_create_params = NeMoGymChatCompletionCreateParamsNonStreaming(
            messages=state.messages,
            **responses_create_params,
        )

        return chat_completion_create_params

    def _format_function_call_output(
        self,
        m: dict,
        state: ChatCompletionsConverterState,
        *,
        inline_images: bool | None = None,
        drop_unrepresentable_request_fields: bool = False,
    ) -> None:
        if (m.get("caller") or {}).get("type", "direct") != "direct":
            raise NotImplementedError("Responses function caller metadata has no Chat Completions representation.")
        state.flush_assistant()

        assert "call_id" in m
        output = m["output"]
        if isinstance(output, str):
            content = output
        elif isinstance(output, list):
            if inline_images is None:
                inline_images = self.inline_tool_output_images
            representable_types = {"input_text", "input_video"}
            if inline_images or drop_unrepresentable_request_fields:
                representable_types.add("input_image")
            unsupported_types = sorted(
                {part.get("type", "<missing>") for part in output if part.get("type") not in representable_types}
            )
            if unsupported_types:
                raise NotImplementedError(
                    f"Cannot convert Responses {m['type']} "
                    f"for call {m['call_id']!r} to a Chat Completions tool message: "
                    "Chat tool messages cannot represent content part type(s) "
                    f"{', '.join(repr(part_type) for part_type in unsupported_types)}"
                )
            if not inline_images and any(part["type"] == "input_image" for part in output):
                # Debug, like the other drops: the conversion re-converts the whole transcript on
                # every later turn, so one returned image would otherwise warn on every turn after it.
                logger.debug(
                    "Rendering the image output of call %r as a text placeholder: chat tool messages carry text only.",
                    m["call_id"],
                )
            content = []
            for part in output:
                match part["type"]:
                    case "input_text":
                        content.append(_chat_text_part(part))
                    case "input_video":
                        content.append(self._input_video_to_chat(part))
                    case "input_image":
                        if inline_images:
                            content.append(
                                self._tool_output_image_to_chat(
                                    part, drop_unrepresentable_request_fields=drop_unrepresentable_request_fields
                                )
                            )
                        else:
                            content.append(_image_placeholder_part(part))
        else:  # pragma: no cover - guarded by NeMoGymFunctionCallOutput validation
            raise TypeError(
                "Responses function_call_output must be a string or a list of structured content parts, "
                f"got {type(output).__name__}"
            )

        converted = NeMoGymChatCompletionToolMessageParam(
            content=content,
            role="tool",
            tool_call_id=m["call_id"],
        )
        state.messages.append(converted)

    def _tool_output_image_to_chat(self, part: dict, *, drop_unrepresentable_request_fields: bool) -> dict:
        """What the chat tool message carries for an ``input_image`` part of a tool call output."""
        image_url = part.get("image_url")
        if isinstance(image_url, dict):
            image_url = image_url.get("url")
        if not image_url and drop_unrepresentable_request_fields:
            # A file_id or an empty URL has nothing to inline. Dropping keeps its place as the placeholder;
            # raising would fail every later turn too, since the whole transcript is converted each turn.
            return _image_placeholder_part(part)
        if part.get("detail") == "original":
            # Chat has no "original" detail (full resolution). The Codex CLI sends it when the model
            # asks view_image for it; "high" is the closest chat level.
            part = {**part, "detail": "high"}
        return self._input_image_to_chat(part)

    @staticmethod
    def _input_video_to_chat(part: dict) -> NeMoGymChatCompletionContentPartVideoUrlParam:
        source_key = "video_url" if "video_url" in part else "video"
        source = part[source_key]
        url = source.get("url") if isinstance(source, dict) else source
        if not url:
            raise ValueError(f"input_video.{source_key} requires a non-empty URL")
        return {"type": "video_url", "video_url": {"url": url}}

    @staticmethod
    def _input_image_to_chat(part_param: dict) -> NeMoGymChatCompletionContentPartImageParam:
        image_url = part_param.get("image_url")
        if image_url is None:
            raise NotImplementedError(
                "Responses input images referenced by file_id have no Chat Completions representation."
            )
        if isinstance(image_url, dict):
            image_url = image_url.get("url", "")
        if not image_url:
            raise ValueError(f"{part_param['type']} requires a non-empty image_url")
        detail = part_param.get("detail", "auto")
        if detail == "original":
            raise NotImplementedError(
                "Responses input image detail 'original' has no Chat Completions representation."
            )
        return _keep_prompt_cache_breakpoint(
            part_param, {"type": "image_url", "image_url": {"url": image_url, "detail": detail}}
        )

    def _format_message(
        self,
        m: dict,
        state: ChatCompletionsConverterState,
        *,
        drop_unrepresentable_request_fields: bool = False,
    ) -> None:
        # Tool-call-only assistant turns may omit `content` entirely, not just null it.
        content = m.get("content")
        # A message `phase` labels the message rather than changing its content, and Chat
        # Completions messages have no field for it.
        if m.get("phase") is not None:
            if not drop_unrepresentable_request_fields:
                raise NotImplementedError("Responses message phase has no Chat Completions representation.")
            logger.debug("Dropping Responses message phase %r: chat messages carry no such label.", m["phase"])

        if isinstance(content, list) and m["role"] != "assistant":
            converted_parts = []
            for part_param in content:
                match part_param["type"]:
                    case "input_text":
                        converted_parts.append(_chat_text_part(part_param))
                    case "input_image":
                        converted_parts.append(self._input_image_to_chat(part_param))
                    case "input_video":
                        converted_parts.append(self._input_video_to_chat(part_param))
                    case "text" | "image_url" | "video_url" if m["role"] == "tool":
                        converted_parts.append(part_param)
                    case _:
                        raise NotImplementedError(f"Unsupported part param type: {part_param['type']}")
            content = converted_parts
            m["content"] = content

        match m["role"]:
            case "assistant":
                state.assistant_item_buffered = True
                final_content = ""
                if content is None:
                    # Tool-call only turns have "None" according to the official API spec.
                    pass
                elif isinstance(content, list):
                    text_parts: list[str] = []
                    refusal_parts: list[str] = []
                    for part in content:
                        text = part.get("text")
                        refusal = part.get("refusal")
                        if isinstance(text, str):
                            text_parts.append(text)
                            if part.get("prompt_cache_breakpoint") is not None:
                                state.content_cache_breakpoint = part["prompt_cache_breakpoint"]
                        if isinstance(refusal, str):
                            refusal_parts.append(refusal)
                        if not isinstance(text, str) and not isinstance(refusal, str):
                            raise NotImplementedError(f"Unsupported assistant content part: {part!r}")
                    final_content += "".join(text_parts)
                    state.refusal_buffer += "".join(refusal_parts)
                elif isinstance(content, str):
                    final_content += content
                else:
                    raise NotImplementedError(
                        f"Expected m['content'] to be str or list[dict], but got {type(content).__name__!r}: {content!r}"
                    )

                converted = []
                state.content_buffer += final_content
                # Chat-shaped turns carry tool calls inline, not as separate `function_call` items.
                for tool_call in m.get("tool_calls") or []:
                    if tool_call.get("type") == "custom":
                        if self.custom_tool_strategy != "function_bridge":
                            raise NotImplementedError(
                                "A chat-shaped custom tool call has no function-only Chat Completions "
                                "representation. Route it to a backend with free-form tool support, or "
                                "serve it with custom_tool_strategy=function_bridge."
                            )
                        custom_call = tool_call["custom"]
                        state.tool_calls_buffer.append(
                            NeMoGymChatCompletionMessageToolCallParam(
                                id=tool_call["id"],
                                function=NeMoGymChatCompletionMessageToolCallFunctionParam(
                                    arguments=self._encode_bridged_input(custom_call.get("input") or ""),
                                    name=custom_call["name"],
                                ),
                                type="function",
                            )
                        )
                        continue
                    state.tool_calls_buffer.append(
                        NeMoGymChatCompletionMessageToolCallParam(
                            id=tool_call["id"],
                            function=NeMoGymChatCompletionMessageToolCallFunctionParam(
                                arguments=tool_call["function"]["arguments"],
                                name=tool_call["function"]["name"],
                            ),
                            type="function",
                        )
                    )
            case "tool":
                # Chat-shaped tool result — the `function_call_output` equivalent.
                state.flush_assistant()
                converted = [
                    NeMoGymChatCompletionToolMessageParam(
                        content=content,
                        role="tool",
                        tool_call_id=m["tool_call_id"],
                    )
                ]
            case "user":
                state.flush_assistant()
                converted = [
                    NeMoGymChatCompletionUserMessageParam(
                        content=content,
                        role="user",
                    )
                ]
            case "system":
                state.flush_assistant()
                converted = [
                    NeMoGymChatCompletionSystemMessageParam(
                        content=content,
                        role="system",
                    )
                ]
            case "developer":
                state.flush_assistant()
                converted = [
                    NeMoGymChatCompletionDeveloperMessageParam(
                        content=content,
                        role="developer",
                    )
                ]
            case _:  # pragma: no cover
                raise NotImplementedError(f"Unrecognized role for message: `{m['role']}`")

        state.messages.extend(converted)

    def _format_reasoning(
        self,
        m: dict,
        state: ChatCompletionsConverterState,
    ) -> None:
        """
        Collects text from 'reasoning' messages in responses api and appends it to a buffer.

        This is done to group together one (or multiple) reasoning message(s) into a single,
        cohesive block, later prepending it to a subsequent assistant message.
        See: https://docs.nvidia.com/nemo/gym/main/infrastructure/engineering-notes/responses-api-evolution
        for background on reasoning in the Responses API.
        """
        blocks = self.decode_thinking_blocks(m.get("encrypted_content")) if self.preserve_thinking_blocks else None
        if blocks is not None and not m.get("content"):
            # The signed blocks carry the thinking; the summary is their readable copy and is not replayed.
            state.assistant_item_buffered = True
            state.thinking_blocks_buffer.extend(blocks)
            return
        if m.get("encrypted_content") or m.get("content"):
            raise NotImplementedError(
                "Responses reasoning content/encrypted_content cannot be preserved by this Chat Completions "
                "conversion; route the request to a model server that passes Responses through."
            )
        state.assistant_item_buffered = True
        if "summary" in m and m["summary"]:
            texts = [s["text"] for s in m["summary"]]
            state.content_buffer += self._wrap_reasoning_in_think_tags(texts)

    def _format_function_call(
        self,
        m: dict,
        state: ChatCompletionsConverterState,
    ) -> None:
        if (m.get("caller") or {}).get("type", "direct") != "direct":
            raise NotImplementedError("Responses function caller metadata has no Chat Completions representation.")
        state.assistant_item_buffered = True
        assert "call_id" in m
        if m.get("namespace") is not None:
            raise NotImplementedError("Responses function call namespace has no Chat Completions representation.")
        tool_call = NeMoGymChatCompletionMessageToolCallParam(
            id=m["call_id"],
            function=NeMoGymChatCompletionMessageToolCallFunctionParam(
                arguments=m["arguments"],
                name=m["name"],
            ),
            type="function",
        )
        state.tool_calls_buffer.append(tool_call)

    def _format_custom_tool_call(
        self,
        m: dict,
        state: ChatCompletionsConverterState,
    ) -> None:
        """Replay a custom tool call in its function-bridged form.

        The bridged arguments re-encode the item's free-form input as the
        one-parameter object rather than echoing the byte string the engine
        produced. vLLM parses a replayed call's arguments into an object before
        rendering the chat template, so a well-formed call re-renders to the
        same parsed object even when the byte encodings differ. A malformed
        call is the limit: its raw-text lift re-encodes here as
        ``{"input": "<raw text>"}``, a different object from the one the model
        generated.
        """
        if (m.get("caller") or {}).get("type", "direct") != "direct":
            raise NotImplementedError("Responses custom tool caller metadata has no Chat Completions representation.")
        state.assistant_item_buffered = True
        assert "call_id" in m
        if m.get("namespace") is not None:
            # The streaming sanitizer folds a namespaced call into its flattened
            # name before the conversion, exactly like a function call's.
            raise NotImplementedError("Responses custom tool call namespace has no Chat Completions representation.")
        tool_call = NeMoGymChatCompletionMessageToolCallParam(
            id=m["call_id"],
            function=NeMoGymChatCompletionMessageToolCallFunctionParam(
                arguments=self._encode_bridged_input(m.get("input") or ""),
                name=m["name"],
            ),
            type="function",
        )
        state.tool_calls_buffer.append(tool_call)

    # =======================================================
    # Chat Completion create params to Response create params
    # =======================================================

    @staticmethod
    def _tool_reference_to_responses(tool: dict) -> dict:
        tool_type = tool.get("type")
        if tool_type not in {"function", "custom"}:
            raise NotImplementedError(f"Chat tool reference type {tool_type!r} has no Responses representation.")
        return {"type": tool_type, **tool[tool_type]}

    @staticmethod
    def _tool_reference_to_chat(tool: dict) -> dict:
        tool_type = tool.get("type")
        if tool_type not in {"function", "custom"}:
            raise NotImplementedError(f"Responses tool reference type {tool_type!r} has no Chat representation.")
        return {"type": tool_type, tool_type: {key: value for key, value in tool.items() if key != "type"}}

    @staticmethod
    def _chat_custom_tool_to_responses(tool: dict) -> dict:
        converted = dict(tool)
        tool_format = converted.get("format")
        if tool_format is not None and tool_format["type"] == "grammar":
            converted["format"] = {"type": "grammar", **tool_format["grammar"]}
        return converted

    @staticmethod
    def _responses_custom_tool_to_chat(tool: dict) -> dict:
        converted = dict(tool)
        tool_format = converted.get("format")
        if tool_format is not None and tool_format["type"] == "grammar":
            converted["format"] = {
                "type": "grammar",
                "grammar": {key: value for key, value in tool_format.items() if key != "type"},
            }
        return converted

    @staticmethod
    def _custom_tool_to_bridged_function(tool_dict: dict) -> NeMoGymFunctionDefinition:
        """The function-tool lowering of a Responses custom tool definition.

        The free-form payload becomes the one required string parameter.
        ``description`` is optional on a custom tool and is carried only when
        present. A grammar ``format`` is dropped, with a warning once per tool
        name: no vLLM tool parser enforces a grammar through function calling,
        so the constraint falls back to the model's own behavior, the same as a
        hosted model that ignores the grammar.
        """
        name = tool_dict["name"]
        if tool_dict.get("format") is not None and name not in _BRIDGE_GRAMMAR_DROP_WARNED:
            _BRIDGE_GRAMMAR_DROP_WARNED.add(name)
            logger.warning(
                "Custom tool %r carries a grammar format; the function-bridge lowering drops it, so the "
                "grammar no longer constrains the model's payload.",
                name,
            )
        description = tool_dict.get("description")
        return NeMoGymFunctionDefinition(
            name=name,
            **({"description": description} if description else {}),
            parameters={
                "type": "object",
                "properties": {
                    _CUSTOM_TOOL_BRIDGE_PARAMETER: {
                        "type": "string",
                        "description": "The raw text payload of this free-form tool.",
                    }
                },
                "required": [_CUSTOM_TOOL_BRIDGE_PARAMETER],
            },
        )

    @staticmethod
    def _encode_bridged_input(input_value: str) -> str:
        """Encode a custom tool call's free-form input as bridged function arguments."""
        return json.dumps({_CUSTOM_TOOL_BRIDGE_PARAMETER: input_value or ""}, ensure_ascii=False)

    @staticmethod
    def _decode_bridged_input(arguments: Optional[str], *, tool_name: str = "", call_id: str = "") -> str:
        """Recover the free-form input from bridged function arguments.

        Malformed arguments, not JSON or not the expected one-parameter object,
        return the raw string: the model's payload is better delivered unwrapped
        than lost, and the harness then sees exactly what was generated. Every
        malformed shape, and any dropped extra key, is logged with the tool name
        and call id, because the harness then runs something other than a clean
        bridged payload while the rollout record looks like a normal call.
        """
        if not arguments:
            return ""
        try:
            parsed = json.loads(arguments)
        except (TypeError, ValueError):
            logger.warning(
                "Bridged custom tool call %s (tool %r): arguments are not JSON; delivering the raw string.",
                call_id,
                tool_name,
            )
            return arguments
        if isinstance(parsed, dict) and isinstance(parsed.get(_CUSTOM_TOOL_BRIDGE_PARAMETER), str):
            extra_keys = sorted(set(parsed) - {_CUSTOM_TOOL_BRIDGE_PARAMETER})
            if extra_keys:
                logger.warning(
                    "Bridged custom tool call %s (tool %r): extra argument keys %s are dropped; only the "
                    "%r payload is delivered.",
                    call_id,
                    tool_name,
                    extra_keys,
                    _CUSTOM_TOOL_BRIDGE_PARAMETER,
                )
            return parsed[_CUSTOM_TOOL_BRIDGE_PARAMETER]
        logger.warning(
            "Bridged custom tool call %s (tool %r): arguments are not the expected one-parameter object; "
            "delivering the raw string.",
            call_id,
            tool_name,
        )
        return arguments

    def _chat_to_responses_tool_choice(self, tool_choice: Any) -> Any:
        if tool_choice is None or isinstance(tool_choice, str):
            return tool_choice

        tool_type = tool_choice.get("type")
        if tool_type in {"function", "custom"}:
            return self._tool_reference_to_responses(tool_choice)
        if tool_type == "allowed_tools":
            allowed_tools = tool_choice["allowed_tools"]
            return {
                "type": "allowed_tools",
                "mode": allowed_tools["mode"],
                "tools": [self._tool_reference_to_responses(tool) for tool in allowed_tools["tools"]],
            }
        raise NotImplementedError(f"Chat tool choice type {tool_type!r} has no Responses representation.")

    def _tool_reference_to_chat_lowered(self, tool: dict) -> dict:
        """A Responses tool reference in Chat form, following the bridge's lowering.

        Under ``function_bridge`` the request declares a referenced custom tool
        as a function tool, and vLLM's named tool choice admits ``type:
        "function"`` only, so the reference is rewritten to the function form.
        """
        if self.custom_tool_strategy == "function_bridge" and tool.get("type") == "custom":
            return {"type": "function", "function": {"name": tool["name"]}}
        return self._tool_reference_to_chat(tool)

    def _responses_to_chat_tool_choice(self, tool_choice: Any) -> Any:
        if tool_choice is None or isinstance(tool_choice, str):
            return tool_choice

        tool_type = tool_choice.get("type")
        if tool_type in {"function", "custom"}:
            return self._tool_reference_to_chat_lowered(tool_choice)
        if tool_type == "allowed_tools":
            return {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": tool_choice["mode"],
                    "tools": [self._tool_reference_to_chat_lowered(tool) for tool in tool_choice["tools"]],
                },
            }
        raise NotImplementedError(f"Responses tool choice type {tool_type!r} has no Chat representation.")

    def _chat_completion_to_responses_tools(
        self, chat_completions_tools: Optional[List[NeMoGymChatCompletionToolUnionParam]]
    ) -> List[ToolParam]:
        if chat_completions_tools is None:
            return []

        converted_tools = []
        for tool in chat_completions_tools:
            tool_type = tool["type"]
            tool_definition = dict(tool[tool_type])
            if tool_type == "function":
                tool_definition.setdefault("parameters", None)
                tool_definition.setdefault("strict", None)
            else:
                tool_definition = self._chat_custom_tool_to_responses(tool_definition)
            converted_tools.append({"type": tool_type, **tool_definition})
        return converted_tools

    def chat_completion_to_responses_create_params(
        self,
        chat_completion_create_params: NeMoGymChatCompletionCreateParamsNonStreaming,
    ) -> NeMoGymResponseCreateParamsNonStreaming:
        return NeMoGymResponseCreateParamsNonStreaming(
            input=self.chat_completions_messages_to_responses_items(chat_completion_create_params.messages),
            max_output_tokens=chat_completion_create_params.max_completion_tokens,
            metadata=chat_completion_create_params.metadata,
            model=chat_completion_create_params.model,
            moderation=chat_completion_create_params.moderation,
            parallel_tool_calls=chat_completion_create_params.parallel_tool_calls,
            prompt_cache_key=chat_completion_create_params.prompt_cache_key,
            prompt_cache_retention=chat_completion_create_params.prompt_cache_retention,
            prompt_cache_options=chat_completion_create_params.prompt_cache_options,
            reasoning=Reasoning(effort=chat_completion_create_params.reasoning_effort)
            if chat_completion_create_params.reasoning_effort is not None
            else None,
            safety_identifier=chat_completion_create_params.safety_identifier,
            service_tier=chat_completion_create_params.service_tier,
            store=chat_completion_create_params.store,
            temperature=chat_completion_create_params.temperature,
            text={"verbosity": chat_completion_create_params.verbosity}
            if chat_completion_create_params.verbosity is not None
            else None,
            tool_choice=self._chat_to_responses_tool_choice(chat_completion_create_params.tool_choice)
            if chat_completion_create_params.tool_choice is not None
            else "auto",
            tools=self._chat_completion_to_responses_tools(chat_completion_create_params.tools),
            top_logprobs=chat_completion_create_params.top_logprobs,
            top_p=chat_completion_create_params.top_p,
            user=chat_completion_create_params.user,
            stream=chat_completion_create_params.stream,
        )

    # =======================================================
    # Chat Completion to Response
    # =======================================================

    def postprocess_chat_response(
        self, choice: NeMoGymChoice, *, custom_tool_names: Collection[str] = (), structured_output: bool = False
    ) -> List[NeMoGymResponseOutputItem]:
        """Lift a chat choice; structured output permits only leading reasoning blocks."""
        message = choice.message
        if not isinstance(message, TokenIDLogProbMixin):
            return self.postprocess_assistant_message_dict(
                message.model_dump(exclude_none=True),
                logprobs=_chat_logprobs_to_responses(choice.logprobs),
                custom_tool_names=custom_tool_names,
                structured_output=structured_output,
            )
        # Validating the choice already checked the message's token metadata. The lift reads it
        # from the model instead of dumping it and validating the dump again.
        response_output = self._lift_assistant_message(
            message.model_dump(exclude_none=True, exclude=TOKEN_METADATA_FIELDS),
            logprobs=_chat_logprobs_to_responses(choice.logprobs),
            custom_tool_names=custom_tool_names,
            structured_output=structured_output,
        )
        if self.return_token_id_information:
            _attach_token_information(response_output, message)
        return response_output

    def postprocess_assistant_message_dict(
        self,
        message_dict: Dict[str, Any],
        *,
        logprobs: Any = None,
        custom_tool_names: Collection[str] = (),
        structured_output: bool = False,
    ) -> List[NeMoGymResponseOutputItem]:
        """Lift assistant content without interpreting tags inside a structured final answer.

        ``postprocess_chat_response`` calls this for a reply without token metadata only. A reply that
        carries token metadata was already validated, so it goes to ``_lift_assistant_message`` and
        ``_attach_token_information`` directly; an override of this method does not see it.
        """
        response_output = self._lift_assistant_message(
            message_dict,
            logprobs=logprobs,
            custom_tool_names=custom_tool_names,
            structured_output=structured_output,
        )
        token_information = _token_information_from_mapping(message_dict) if self.return_token_id_information else None
        if token_information is not None:
            _attach_token_information(response_output, token_information)
        return response_output

    def _lift_assistant_message(
        self,
        message_dict: Dict[str, Any],
        *,
        logprobs: Any,
        custom_tool_names: Collection[str],
        structured_output: bool,
    ) -> List[NeMoGymResponseOutputItem]:
        response_output = []

        content = message_dict.get("content") or ""
        refusal = message_dict.get("refusal") or ""
        if self.uses_reasoning_parser:
            if structured_output:
                # A JSON string can contain literal think tags. Only completed
                # leading blocks are reasoning; never rewrite the JSON payload,
                # including malformed/truncated JSON that the caller must reject.
                matches = []
                offset = 0
                while True:
                    while offset < len(content) and content[offset].isspace():
                        offset += 1
                    match = self.THINK_TAG_PATTERN.match(content, offset)
                    if match is None:
                        break
                    matches.append(match)
                    offset = match.end()
                removed = [match.span() for match in matches]
                reasoning_matches = [match.group(1) for match in matches]
                for start, end in reversed(removed):
                    content = content[:start] + content[end:]
            else:
                reasoning_matches, content = self._extract_reasoning_from_content(content)
                removed = [m.span() for m in self.THINK_TAG_PATTERN.finditer(message_dict.get("content") or "")]
            if reasoning_matches:
                original = message_dict.get("content") or ""
                logprobs = _align_logprobs_to_text(logprobs, original, removed)
        else:
            reasoning_matches = []
        thinking_blocks = None
        if self.preserve_thinking_blocks:
            thinking_blocks = message_dict.get("thinking_blocks") or (
                message_dict.get("provider_specific_fields") or {}
            ).get("thinking_blocks")
        if reasoning_matches or thinking_blocks:
            reasoning_item = NeMoGymResponseReasoningItem(
                id=f"rs_{uuid4().hex}",
                type="reasoning",
                summary=[
                    NeMoGymSummary(text=reasoning_text, type="summary_text") for reasoning_text in reasoning_matches
                ],
                encrypted_content=self.encode_thinking_blocks(thinking_blocks) if thinking_blocks else None,
                status="completed",
            )
            response_output.append(reasoning_item)

        tool_calls_raw = message_dict.get("tool_calls", []) or []
        has_empty_output = not (response_output or tool_calls_raw or refusal)

        if content or refusal or has_empty_output:
            message_content = []
            if content or has_empty_output:
                message_content.append(
                    NeMoGymResponseOutputText(
                        type="output_text",
                        text=content,
                        annotations=[],
                        logprobs=logprobs,
                    )
                )
            if refusal:
                message_content.append(
                    NeMoGymResponseOutputRefusal(
                        type="refusal",
                        refusal=str(refusal),
                    )
                )
            response_output.append(
                NeMoGymResponseOutputMessage(
                    id=f"msg_{uuid4().hex}",
                    role=message_dict.get("role"),
                    content=message_content,
                    status="completed",
                    type="message",
                )
            )

        for tc in tool_calls_raw:
            assert "id" in tc
            if tc.get("type") == "custom":
                # A backend with free-form tool support returns the chat custom
                # tool call shape; lift it regardless of the bridge.
                custom_call = tc.get("custom") or {}
                response_output.append(
                    NeMoGymResponseCustomToolCall(
                        name=custom_call.get("name") or "",
                        input=custom_call.get("input") or "",
                        call_id=tc["id"],
                        type="custom_tool_call",
                        status="completed",
                        id=tc["id"],
                    )
                )
            elif tc["function"]["name"] in custom_tool_names:
                # The request declared this name as a custom tool, so the call
                # is the function bridge's lowering; lift it back.
                response_output.append(
                    NeMoGymResponseCustomToolCall(
                        name=tc["function"]["name"],
                        input=self._decode_bridged_input(
                            tc["function"].get("arguments"),
                            tool_name=tc["function"]["name"],
                            call_id=tc["id"],
                        ),
                        call_id=tc["id"],
                        type="custom_tool_call",
                        status="completed",
                        id=tc["id"],
                    )
                )
            else:
                response_output.append(
                    NeMoGymResponseFunctionToolCall(
                        name=tc["function"]["name"],
                        arguments=_retype_tool_arguments(
                            tc["function"]["arguments"], self.tool_parameter_types.get(tc["function"]["name"])
                        ),
                        call_id=tc["id"],
                        type="function_call",
                        status="completed",
                        id=tc["id"],
                    )
                )

        return response_output

    def _extract_reasoning_from_content(self, content: str) -> Tuple[List[str], str]:
        return self._parse_think_tags(content)

    def chat_completions_messages_to_responses_items(
        self, messages: List[Dict[str, Any]]
    ) -> List[NeMoGymResponseOutputItem]:
        output_items = []

        for message in messages:
            role = message["role"]
            if role in ("user", "system", "developer"):
                content = message["content"]
                if isinstance(content, list):
                    message = {**message, "content": [chat_content_part_to_responses(part) for part in content]}
                elif content is None:
                    message = {**message, "content": ""}
                output_items.append(NeMoGymEasyInputMessage.model_validate(message))
            elif role == "assistant":
                output_items.extend(self.postprocess_assistant_message_dict(message))
            elif role == "tool":
                content = message["content"]
                if isinstance(content, list):
                    content = [chat_content_part_to_responses(part) for part in content]
                output_items.append(
                    NeMoGymFunctionCallOutput(
                        call_id=message["tool_call_id"],
                        output=content,
                        type="function_call_output",
                        status="completed",
                    )
                )
            else:
                raise NotImplementedError(f"Unrecognized role: {role}!")

        return output_items

    def chat_completion_to_response(
        self,
        responses_create_params: NeMoGymResponseCreateParamsNonStreaming,
        chat_completion: NeMoGymChatCompletion,
        *,
        preserve_envelope_id: bool = False,
    ) -> NeMoGymResponse:
        choice = chat_completion.choices[0]

        custom_tool_names: frozenset[str] = frozenset()
        if self.custom_tool_strategy == "function_bridge":
            custom_tool_names = frozenset(
                str(tool.get("name"))
                for tool in (responses_create_params.tools or [])
                if isinstance(tool, dict) and tool.get("type") == "custom" and tool.get("name")
            )
        text_format = (responses_create_params.text or {}).get("format") or {}
        response_output = self.postprocess_chat_response(
            choice,
            custom_tool_names=custom_tool_names,
            structured_output=text_format.get("type") in {"json_schema", "json_object"},
        )
        # The lifted items are validated models, so the response takes them as they are. Every field is
        # marked set, as rebuilding the items from their full dump did, so a later ``exclude_unset``
        # dump (request replay, for one) keeps the null fields it has always carried.
        for item in response_output:
            item.__pydantic_fields_set__ = set(type(item).model_fields)

        usage = chat_completion_usage_to_response_usage(chat_completion.usage)

        incomplete_details = None
        if choice.finish_reason == "length":
            incomplete_details = {"reason": "max_output_tokens"}
        elif choice.finish_reason == "content_filter":
            incomplete_details = {"reason": "content_filter"}

        native_finish_reason = getattr(choice, "native_finish_reason", None)
        provider_metadata = (
            {"native_finish_reason": str(native_finish_reason)} if native_finish_reason is not None else {}
        )
        native_stop_reason = getattr(choice, "stop_reason", None)
        if native_stop_reason is not None:
            provider_metadata["native_stop_reason"] = native_stop_reason

        # Chat Completion -> Response
        return NeMoGymResponse(
            # Under external token capture the chat completion's envelope id is
            # reused instead of minting one: capture records the id of the served
            # payload, and the id the client keeps must match it for terminal
            # attribution to join the scored response back to its captured call.
            # Everywhere else Gym mints the id, keeping the resp_* format and
            # uniqueness independent of the backend.
            id=(str(getattr(chat_completion, "id", "") or "") if preserve_envelope_id else "")
            or f"resp_{uuid4().hex}",
            created_at=chat_completion.created,
            model=responses_create_params.model,
            object="response",
            output=response_output,
            tool_choice=responses_create_params.tool_choice
            if responses_create_params.tool_choice is not None
            else "auto",
            parallel_tool_calls=responses_create_params.parallel_tool_calls,
            tools=responses_create_params.tools,
            temperature=responses_create_params.temperature,
            top_p=responses_create_params.top_p,
            background=responses_create_params.background,
            max_output_tokens=responses_create_params.max_output_tokens,
            max_tool_calls=responses_create_params.max_tool_calls,
            previous_response_id=responses_create_params.previous_response_id,
            prompt=responses_create_params.prompt,
            reasoning=responses_create_params.reasoning,
            service_tier=chat_completion.service_tier or responses_create_params.service_tier,
            text=responses_create_params.text,
            top_logprobs=responses_create_params.top_logprobs,
            truncation=responses_create_params.truncation,
            metadata=responses_create_params.metadata,
            instructions=responses_create_params.instructions,
            user=responses_create_params.user,
            status="incomplete" if incomplete_details is not None else "completed",
            incomplete_details=incomplete_details,
            usage=usage,
            metrics=chat_completion.metrics,
            **provider_metadata,
        )


# Responses output-item types that mark the start of the model's own generation.
# split_responses_input_output_items cuts at the first item of one of these types.
# Everything before it is replayed prompt.
# Everything after is the segment carrying sampled tokens.
#
# "message" is absent because the role == "assistant" check below already covers an assistant message.
# A user, system or developer message must not open the segment.
_RESPONSE_OUTPUT_BOUNDARY_TYPES = frozenset(
    {
        "code_interpreter_call",
        "program",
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
        "apply_patch_call",
        "shell_call",
        "tool_search_call",
    }
)

# These item types are not model-generated.
# They include client-supplied tool results, approvals, and context-management data.
# Excluding them from the boundary set prevents tool results from starting the sampled segment.
#
# The SDK unions do not distinguish generated items from client-supplied items.
_RESPONSE_NON_BOUNDARY_TYPES: frozenset[str] = frozenset(
    {
        "additional_tools",
        "apply_patch_call_output",
        "compaction",
        "compaction_trigger",
        "computer_call_output",
        "custom_tool_call_output",
        "function_call_output",
        "program_output",
        "local_shell_call_output",
        "mcp_approval_response",
        "shell_call_output",
        "tool_search_output",
    }
)


def split_responses_input_output_items(
    items: List[NeMoGymResponseOutputItem],
) -> Tuple[List[NeMoGymResponseOutputItem], List[NeMoGymResponseOutputItem]]:
    if not items:
        return [], []

    split_at = len(items)
    for i, item in enumerate(items):
        # The role shortcut is for assistant messages only.
        # Applied to any item carrying a role, it outranks the type set below and decides the split
        # on its own, so a non-message item that happens to have role == "assistant" would open the
        # trained segment however it is classified.
        # Every item type with a role is a message at the pinned SDK, so this is the same behaviour
        # here, stated in a way later versions cannot subvert.
        item_type = getattr(item, "type", None)
        is_assistant_message = item_type == "message" and getattr(item, "role", None) == "assistant"
        if is_assistant_message or item_type in _RESPONSE_OUTPUT_BOUNDARY_TYPES:
            split_at = i
            break

    return items[:split_at], items[split_at:]


# Names this module had before the converter was renamed ChatCompletionsConverter, with a warning.
__getattr__ = moved_names_getattr(__name__)
