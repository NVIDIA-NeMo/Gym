# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stirrup-specific helpers shared across all task strategies.

These functions deal with Stirrup message types and history format —
nothing task-specific lives here.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import uuid
from typing import TYPE_CHECKING, Any, ClassVar, List, Optional, Tuple, cast

from pydantic import BaseModel, ConfigDict, PrivateAttr, create_model
from stirrup.clients.utils import to_openai_messages
from stirrup.core.models import (
    AssistantMessage,
    ChatMessage,
    ImageContentBlock,
    SystemMessage,
    ToolMessage,
    UserMessage,
)

from responses_api_agents.stirrup_agent.nemo_agent import NeMoUserMessage


if TYPE_CHECKING:
    from nemo_gym.core import NeMoGymChatCompletionMessageParam


LOGGER = logging.getLogger(__name__)


class RemoteParams(BaseModel):
    """Publish the tool's exact JSON schema, leaving validation to the server."""

    model_config = ConfigDict(extra="allow")
    schema_: ClassVar[dict[str, Any]]

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return cls.schema_


def remote_parameters(schema: dict[str, Any]) -> type[RemoteParams]:
    """Create a separate parameters model for each remote tool."""
    params = create_model(schema.get("title", "Params"), __base__=RemoteParams)
    params.schema_ = schema
    return params


class EncodedImage(ImageContentBlock):
    """An image block that encodes its data URL once.

    Stirrup serializes the whole conversation for every model request, and the response's output items are built from
    it again, so an image kept in the conversation would be decoded and re-encoded as a PNG for each of them. This
    block keeps the URL of its first encoding for each size limit, and every later call returns the same string.
    """

    _urls: dict[Any, str] = PrivateAttr(default_factory=dict)

    def to_base64_url(self, *args: Any, **kwargs: Any) -> str:
        key = (args, tuple(sorted(kwargs.items())))
        if key not in self._urls:
            self._urls[key] = super().to_base64_url(*args, **kwargs)
        return self._urls[key]


# A provider parser can occasionally leave an otherwise valid tool invocation in
# assistant ``content`` instead of returning it through ``tool_calls``. Feeding
# that raw block back on the next turn teaches the model to repeat the malformed
# format. Strip it only from the provider-bound copy; the original Stirrup
# history remains untouched for debugging and trajectory export.
_UNPARSED_TOOL_BLOCKS = (
    re.compile(r"<tool_call\b[^>]*>.*?(?:</tool_call>|$)", re.IGNORECASE | re.DOTALL),
    re.compile(r"<function=[^>]*>.*?(?:</function>|$)", re.IGNORECASE | re.DOTALL),
)


def _strip_unparsed_tool_blocks(content: str) -> str:
    cleaned = content
    for pattern in _UNPARSED_TOOL_BLOCKS:
        cleaned = pattern.sub("", cleaned)
    if cleaned == content:
        return content
    # History is serialized again on every model turn. Keep this at debug so a
    # malformed turn does not emit the same warning hundreds of times as the
    # immutable history grows; trajectory export still preserves the evidence.
    LOGGER.debug(
        "Stripped an unparsed tool-call block from provider-bound assistant history; "
        "the original trajectory remains unchanged."
    )
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def restore_tool_messages_for_model(
    messages: list[ChatMessage], *, strip_unparsed_tool_blocks: bool = True
) -> list[ChatMessage]:
    """Return provider-valid history for OpenAI-compatible model calls.

    NeMoUserMessage intentionally presents tool results to the agent as user
    turns during normal execution. OpenAI-compatible chat completions APIs,
    however, require assistant messages with tool_calls to be followed by
    matching tool-role messages, so provider-bound serialization must restore
    those tool results first.

    With ``strip_unparsed_tool_blocks`` off, assistant turns go back as the model
    wrote them: training on recorded tokens needs each call to continue the
    previous one exactly.
    """
    pending_tool_call_ids: set[str] = set()
    restored: list[ChatMessage] = []

    for message in messages:
        if isinstance(message, AssistantMessage):
            pending_tool_call_ids = {tc.tool_call_id for tc in message.tool_calls if tc.tool_call_id}
            provider_message = message
            if strip_unparsed_tool_blocks and not message.tool_calls and isinstance(message.content, str):
                cleaned = _strip_unparsed_tool_blocks(message.content)
                if cleaned != message.content:
                    provider_message = message.model_copy(update={"content": cleaned})
            restored.append(provider_message)
            continue

        if isinstance(message, NeMoUserMessage) and message.tool_call_id in pending_tool_call_ids:
            restored.append(
                ToolMessage(
                    content=message.content,
                    name=message.name,
                    success=message.success,
                    args_was_valid=message.args_was_valid,
                    tool_call_id=message.tool_call_id,
                    tool_start_time=message.tool_start_time,
                    tool_end_time=message.tool_end_time,
                )
            )
            pending_tool_call_ids.discard(message.tool_call_id)
            continue

        restored.append(message)

    return restored


# Stirrup's ``to_openai_messages`` leaks internal fields onto the wire:
# ``ToolCall.model_dump()`` (``tool_call_id``/``name``/``arguments``/``signature``)
# beside the canonical ``{id, type, function}`` envelope, ``name`` on tool-role
# messages, and ``metadata`` on the assistant message. Gym's chat request schema
# is ``extra="forbid"``, so a replayed history carrying those fields is rejected
# with 422. Keep only the schema-accepted keys below (including reasoning fields
# so earlier-turn thinking is replayed through ``openai_model``).
_PROVIDER_ASSISTANT_KEYS = frozenset(
    {"role", "content", "tool_calls", "reasoning_content", "reasoning", "thinking_blocks"}
)
_PROVIDER_TOOL_CALL_KEYS = frozenset({"id", "type", "function"})
_PROVIDER_TOOL_MESSAGE_KEYS = frozenset({"role", "content", "tool_call_id"})


def _canonical_tool_call(tool_call: dict[str, Any]) -> dict[str, Any]:
    function = tool_call.get("function") or {}
    # The flat duplicates come from the same ToolCall object as the canonical
    # envelope, so a disagreement means the serializer changed underneath us;
    # dropping the alias would then hide which value the model actually saw.
    for alias, canonical in (
        (tool_call.get("tool_call_id"), tool_call.get("id")),
        (tool_call.get("name"), function.get("name")),
        (tool_call.get("arguments"), function.get("arguments")),
    ):
        if alias is not None and canonical is not None and alias != canonical:
            raise ValueError(f"tool call alias disagrees with its canonical field: {alias!r} != {canonical!r}")
    return {key: value for key, value in tool_call.items() if key in _PROVIDER_TOOL_CALL_KEYS}


def _canonical_provider_message(message: dict[str, Any]) -> dict[str, Any]:
    role = message.get("role")
    if role == "assistant":
        canonical = {key: value for key, value in message.items() if key in _PROVIDER_ASSISTANT_KEYS}
        if canonical.get("tool_calls"):
            canonical["tool_calls"] = [_canonical_tool_call(tool_call) for tool_call in canonical["tool_calls"]]
        return canonical
    if role == "tool":
        return {key: value for key, value in message.items() if key in _PROVIDER_TOOL_MESSAGE_KEYS}
    return message


def to_provider_openai_messages(
    messages: list[ChatMessage], *, strip_unparsed_tool_blocks: bool = True
) -> list[NeMoGymChatCompletionMessageParam]:
    """Serialize Stirrup history for an OpenAI-compatible provider."""
    restored = restore_tool_messages_for_model(messages, strip_unparsed_tool_blocks=strip_unparsed_tool_blocks)
    serialized = to_openai_messages(restored)
    return cast("list[NeMoGymChatCompletionMessageParam]", [_canonical_provider_message(m) for m in serialized])


def _has_image(content: Any) -> bool:
    return isinstance(content, list) and any(isinstance(block, ImageContentBlock) for block in content)


def _image_parts(content: list[Any]) -> list[dict[str, Any]]:
    """Message content that holds an image, as Responses input parts in the order the model got them.

    Each image is the data URL the model was sent (``ImageContentBlock.to_base64_url``, the same call Stirrup's
    serializer makes, so the same PNG bytes), and empty text parts are left out, as the serializer leaves them out.
    """
    parts: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, ImageContentBlock):
            parts.append({"type": "input_image", "image_url": block.to_base64_url(), "detail": "auto"})
        elif isinstance(block, str):
            if block:
                parts.append({"type": "input_text", "text": block})
        else:
            # Video and audio blocks have no part type in a function call output or here; keep a trace of them.
            parts.append({"type": "input_text", "text": str(block)})
    return parts


def _tool_output(content: Any) -> Any:
    """A tool result's content as a function_call_output's ``output``: text stays text (a list of text blocks
    joined by newlines), and content with an image is a list of input parts that keeps it."""
    if isinstance(content, str):
        return content
    if _has_image(content):
        return _image_parts(content)
    if isinstance(content, list) and all(isinstance(block, str) for block in content):
        return "\n".join(block for block in content if block)
    return str(content)


def _user_content(content: Any) -> Any:
    """A user message's content: text as before, content with an image as input parts that keep it."""
    if isinstance(content, str):
        return content
    if _has_image(content):
        return _image_parts(content)
    if isinstance(content, list):
        return " ".join(part.text if hasattr(part, "text") else str(part) for part in content)
    return str(content)


def convert_stirrup_history_to_output_items(
    history: List[List[Any]],
) -> Tuple[List, List]:
    """Convert Stirrup message history into NeMoGym input/output items, as JSON objects.

    Returns ``(input_items, output_items)`` where *input_items* are the system message and the user messages before
    the model's first turn, and *output_items* are everything after, in order: assistant reasoning and messages, tool
    calls and their results, and the user messages Stirrup adds during the run (an image a tool returned, which
    Stirrup sends as a user message after the tool's text answer; a turn warning). An image stays an image: an
    ``input_image`` part with the data URL the model was sent. Each message list of the history counts on its own: a
    compaction starts a new one, whose leading user messages (the task and the summary) are input items, so a
    summary is never part of the run's output.
    """
    input_items: list = []
    output_items: list = []

    # Some serving layers mint tool_call_id per turn (e.g. "code_exec:0"), so the same id
    # recurs every turn and a trajectory ends up with many function_call / function_call_output
    # pairs sharing one call_id. Anything that later pairs them by id -- replay, training,
    # trajectory analysis -- then silently attributes the wrong output to a call. Disambiguate
    # by occurrence: the nth call and the nth output for a given raw id get the same suffix, so
    # pairing is preserved while ids become unique within the response. The first occurrence
    # keeps the raw id, so a trajectory that never repeats one is unchanged.
    call_seq: dict[str, int] = {}
    output_seq: dict[str, int] = {}
    occurrence_ids: dict[tuple[str, int], str] = {}
    used_ids: set[str] = set()

    def _disambiguate(raw: str, seen: dict[str, int]) -> str:
        seen[raw] = seen.get(raw, 0) + 1
        occurrence = seen[raw]
        key = (raw, occurrence)
        if key in occurrence_ids:
            return occurrence_ids[key]

        preferred = raw if occurrence == 1 else f"{raw}#{occurrence}"
        candidate = preferred
        collision_index = 2
        while candidate in used_ids:
            candidate = f"{preferred}#{collision_index}"
            collision_index += 1

        occurrence_ids[key] = candidate
        used_ids.add(candidate)
        return candidate

    for turn in history:
        started = False  # whether the model has taken a turn in this list: later user messages are part of the run
        for msg in turn:
            if isinstance(msg, SystemMessage):
                input_items.append(
                    {
                        "role": "system",
                        "content": msg.content if isinstance(msg.content, str) else str(msg.content),
                        "type": "message",
                    }
                )

            elif isinstance(msg, NeMoUserMessage) and msg.tool_call_id:
                output_items.append(
                    {
                        "call_id": _disambiguate(msg.tool_call_id, output_seq),
                        "output": _tool_output(msg.content),
                        "type": "function_call_output",
                    }
                )

            elif isinstance(msg, UserMessage):
                item = {"role": "user", "content": _user_content(msg.content), "type": "message"}
                (output_items if started else input_items).append(item)

            elif isinstance(msg, AssistantMessage):
                started = True
                # A server that returns reasoning in its own field (openai_model) leaves it in msg.reasoning, which the
                # text below does not carry; keep it as a reasoning item ahead of the turn it led to. A model without
                # reasoning, or one that writes it inline as <think> in the content (vllm_model), adds nothing here.
                if msg.reasoning is not None and msg.reasoning.content:
                    output_items.append(
                        {
                            "id": f"rs-{uuid.uuid4().hex[:8]}",
                            "summary": [{"type": "summary_text", "text": msg.reasoning.content}],
                            "type": "reasoning",
                        }
                    )

                content_text = msg.content if isinstance(msg.content, str) else ""
                if content_text:
                    output_items.append(
                        {
                            "id": f"msg-{uuid.uuid4().hex[:8]}",
                            "content": [{"type": "output_text", "text": content_text, "annotations": []}],
                            "role": "assistant",
                            "status": "completed",
                            "type": "message",
                        }
                    )

                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        call_id = (
                            getattr(tc, "tool_call_id", None)
                            or getattr(tc, "id", None)
                            or f"call-{uuid.uuid4().hex[:8]}"
                        )
                        output_items.append(
                            {
                                "id": f"fc-{uuid.uuid4().hex[:8]}",
                                "arguments": tc.arguments
                                if isinstance(tc.arguments, str)
                                else json.dumps(tc.arguments),
                                "call_id": _disambiguate(call_id, call_seq),
                                "name": tc.name,
                                "type": "function_call",
                                "status": "completed",
                            }
                        )

            elif isinstance(msg, ToolMessage):
                call_id = msg.tool_call_id or f"call-{uuid.uuid4().hex[:8]}"
                output_items.append(
                    {
                        "call_id": _disambiguate(call_id, output_seq),
                        "output": _tool_output(msg.content),
                        "type": "function_call_output",
                    }
                )

    return input_items, output_items


def extract_deliverable_text(history: List[List[Any]], finish_params: Any) -> str:
    """Extract the final deliverable text from a Stirrup agent run.

    Combines the ``finish_params.reason`` (if present) with the last
    assistant message in *history*.
    """
    parts: list[str] = []

    if finish_params and hasattr(finish_params, "reason") and finish_params.reason:
        parts.append(finish_params.reason)

    for turn in reversed(history):
        for msg in reversed(turn):
            if isinstance(msg, AssistantMessage):
                content = msg.content if isinstance(msg.content, str) else ""
                if content and content not in parts:
                    parts.append(content)
                    break
        if len(parts) > 1:
            break

    return "\n\n".join(parts) if parts else ""


_BASE64_DATA_URL_PREFIX = re.compile(r"^data:[^;,]*;base64,")
_MEDIA_URL_EXAMPLES = {
    "input_image": '{"image_url": "data:image/png;base64,..."}',
    "input_video": '{"video_url": {"url": "data:video/mp4;base64,..."}}',
}


def _abbreviate(value: Any, keep: int = 40) -> str:
    text = json.dumps(value, default=str)
    return text if len(text) <= 2 * keep + 5 else f"{text[:keep]} ... {text[-keep:]}"


def _media_bytes(source: Any, part_type: str) -> bytes:
    url = source.get("url") if isinstance(source, dict) else source
    match = _BASE64_DATA_URL_PREFIX.match(url) if isinstance(url, str) else None
    if match is None or not isinstance(url, str):
        raise ValueError(
            f"Stirrup expects {part_type} as a base64 data URL, e.g. {_MEDIA_URL_EXAMPLES[part_type]}, "
            f"but {_abbreviate(source)} was given"
        )
    return base64.b64decode(url[match.end() :])


def _stirrup_content(content: Any) -> Any:
    """Convert Responses message content into Stirrup ``Content``."""
    from stirrup.core.models import VideoContentBlock

    if isinstance(content, str):
        return content
    blocks: list[Any] = []
    for part in content or []:
        match part.get("type"):
            case "input_text":
                blocks.append(part["text"])
            case "input_image":
                blocks.append(EncodedImage(data=_media_bytes(part.get("image_url"), "input_image")))
            case "input_video":
                source = part.get("video_url", part.get("video"))
                blocks.append(VideoContentBlock(data=_media_bytes(source, "input_video")))
            case _:
                raise ValueError(
                    "Stirrup expects input_text, input_image or input_video content parts, "
                    f"but {_abbreviate(part)} was given"
                )
    return blocks


def _text_content(content: Any, role: str) -> str:
    blocks = _stirrup_content(content)
    if isinstance(blocks, str):
        return blocks
    if not all(isinstance(block, str) for block in blocks):
        raise ValueError(f"Stirrup expects text-only {role} messages, but {_abbreviate(content)} was given")
    return "".join(blocks)


def messages_from_input(input: Any, instructions: Optional[str]) -> tuple[Optional[str], list[Any]]:
    """Convert Responses API input into Stirrup's system prompt and initial messages.

    ``instructions`` and the leading system/developer messages form the system prompt, which Stirrup appends
    to its own base system prompt.
    """
    from stirrup.core.models import UserMessage

    items = [{"type": "message", "role": "user", "content": input}] if isinstance(input, str) else input
    system_parts = [instructions] if instructions else []
    messages: list[Any] = []
    for index, item in enumerate(items):
        item = item if isinstance(item, dict) else item.model_dump()
        item_type, role = item.get("type", "message"), item.get("role")
        if item_type != "message":
            raise ValueError(f"Stirrup expects message items, but input[{index}] is {_abbreviate(item)}")
        if role in ("system", "developer"):
            if messages:
                raise ValueError(
                    f"Stirrup expects {role} messages before the first user message, "
                    f"but input[{index}] is {_abbreviate(item)}"
                )
            system_parts.append(_text_content(item.get("content"), role))
        elif role == "user":
            messages.append(UserMessage(content=_stirrup_content(item.get("content"))))
        elif role == "assistant":
            raise NotImplementedError("Multi-turn input with assistant messages is not supported by Stirrup yet")
        else:
            raise ValueError(
                f"Stirrup expects system, developer or user messages, but input[{index}] is {_abbreviate(item)}"
            )
    if not messages:
        raise ValueError("Stirrup requires a user message in responses_create_params.input")
    return "\n\n".join(system_parts) or None, messages
