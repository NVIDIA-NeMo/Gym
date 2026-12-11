# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fingerprint conversation content across serving dialects.

These are pure functions over message lists.
They hold no state and read no store.
Any server may import them.
Lineage state stays confined to the capture locus and the finalizer.

``assistant_fingerprint`` hashes only model-authored turns.
It identifies the call that produced the last model-authored turn.
``conversation_digest`` hashes every conversation turn, including tool results.
A parent resolver uses it to verify context before reusing tokens.
Harness instruction items (``system`` / ``developer``) count by position only:
harnesses regenerate them per request with volatile fields (OpenCode's system
prompt carries today's date), and hashing their content poisoned every rollout
that crossed a UTC day boundary. Version 3 of the digest skips their content.

Chat, Responses, and Anthropic shapes normalize to the same hash input.
The hash layout is tagged and length-delimited.
No concatenation of fields can collide with another field boundary.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from nemo_gym.utils import json_codec


# Increment when fingerprint canonicalization or hash layout changes.
# Resolvers ignore entries stamped with a different version.
# 4: custom_tool_call items are assistant-authored tool calls and
#    custom_tool_call_output items are tool results.
FINGERPRINT_VERSION = 4

_FINGERPRINT_DOMAIN = b"nemo-gym-lineage"
_CONTEXT_DOMAIN = b"nemo-gym-lineage-context"
_TOOL_CALL_TURN_DOMAIN = b"nemo-gym-tool-call-turn"
_INSTRUCTION_ROLES = frozenset({"system", "developer"})
# The tool OpenCode substitutes, in the history it sends back, for a call to a tool it does not offer.
_UNAVAILABLE_TOOL_PLACEHOLDER = "invalid"
# A lookup reads each placeholder-shaped call in an echoed turn either way, which is 2**n keys for n such calls.
# Beyond this many, the whole-turn fallback abstains instead of deciding from an incomplete set of readings.
_MAX_INDEPENDENT_PLACEHOLDERS = 6


def assistant_fingerprint(messages: list[dict]) -> str:
    """Fingerprint the model-authored turns of a request, in order.

    The fingerprint identifies the call that produced the last model-authored turn.
    User and tool content is excluded from the lookup key.
    Dialect-specific tool-call shapes normalize to the same hash input.
    """
    fields = bytearray()
    count = 0
    for message in messages or []:
        if not isinstance(message, dict):
            raise ValueError(f"request item is not an object: {type(message).__name__}")
        if not _is_assistant_authored(message):
            continue
        count += 1
        for content_type, payload in _content_of(message.get("content")):
            _add_field(fields, b"\x00", content_type)
            _add_field(fields, b"\x01", payload)
        for call_id, name, arguments in _tools_of(message):
            _add_field(fields, b"\x02", call_id)
            _add_field(fields, b"\x03", name)
            _add_field(fields, b"\x04", arguments)
    if count == 0:
        return ""
    return _digest(_FINGERPRINT_DOMAIN, fields)


def conversation_digest(messages: list[dict]) -> str:
    """Hash every turn of a conversation, model-authored or not.

    ``assistant_fingerprint`` ignores user and tool content.
    This digest covers that omitted context.
    A mismatch rejects the parent before its tokens are reused.

    Instruction items (``system`` / ``developer`` roles) contribute their role
    and position but not their content: the harness owns them and may rewrite
    volatile fields between calls (a date, a clock), which is not a rewritten
    conversation. Reusing the parent's tokens then serves the instruction text
    the model actually saw, which is what training needs.
    """
    fields = bytearray()
    for message in messages or []:
        if not isinstance(message, dict):
            raise ValueError(f"request item is not an object: {type(message).__name__}")
        role = str(message.get("role") or message.get("type") or "")
        _add_field(fields, b"\x00", role)
        if _is_instruction_item(message):
            continue
        for content_type, payload in _content_of(message.get("content")):
            _add_field(fields, b"\x01", content_type)
            _add_field(fields, b"\x02", payload)
        for call_id, name, arguments in _tools_of(message):
            _add_field(fields, b"\x03", call_id)
            _add_field(fields, b"\x04", name)
            _add_field(fields, b"\x05", arguments)
        # Include tool results.
        # Summarizing, redacting, or truncating a result changes the request context.
        for call_id, output in _tool_results_of(message):
            _add_field(fields, b"\x06", call_id)
            _add_field(fields, b"\x07", output)
    return _digest(_CONTEXT_DOMAIN, fields)


def canonicalize_tool_arguments(value: Any) -> str:
    """Normalize a tool call's arguments for comparison only.

    Harnesses can reserialize tool-call arguments between turns.
    Comparison uses sorted-key JSON with normalized separators.
    The record retains the model's original string.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return value.strip()
    else:
        parsed = value
    return _canonical_json(parsed)


def _is_instruction_item(message: dict) -> bool:
    """Return whether the harness, not the conversation, authored this item."""
    return message.get("role") in _INSTRUCTION_ROLES


def _is_assistant_authored(message: dict) -> bool:
    """Return whether the model produced this item.

    Chat and Anthropic use the ``assistant`` role.
    Responses tool calls are roleless ``function_call`` items.
    """
    if message.get("role") == "assistant":
        return True
    # Reasoning is deliberately excluded.
    # A harness need not echo standalone reasoning items.
    # Including reasoning would make fingerprints depend on the dialect and echo behavior.
    # Reasoning-only collisions resolve as ambiguous and fall back.
    return message.get("type") in ("function_call", "custom_tool_call")


def _content_of(content: Any) -> list[tuple[str, str]]:
    """Return typed content parts without discarding prompt-shaping blocks.

    Tool calls are normalized separately by ``_tools_of``.
    Tool results are normalized separately by ``_tool_results_of``.
    """
    if content is None:
        return []
    if isinstance(content, str):
        return [("text", content)] if content else []
    if not isinstance(content, list):
        raise ValueError(f"unsupported message content: {type(content).__name__}")
    parts: list[tuple[str, str]] = []
    for block in content:
        if isinstance(block, str):
            if block:
                parts.append(("text", block))
            continue
        if not isinstance(block, dict):
            raise ValueError(f"unsupported content block: {type(block).__name__}")
        block_type = str(block.get("type") or "")
        if block_type in {"tool_use", "tool_result"}:
            continue
        if isinstance(block.get("text"), str) and block_type in {
            "",
            "text",
            "input_text",
            "output_text",
        }:
            if block["text"]:
                parts.append(("text", block["text"]))
            continue
        if not block_type:
            raise ValueError("content block has no supported type")
        parts.append((block_type, _canonical_json(block)))
    return parts


def _tools_of(message: dict) -> list[tuple[str, str, str]]:
    """Return tool calls as ``(id, name, canonical arguments)`` tuples.

    Chat stores calls in the message's ``tool_calls`` field.
    Anthropic stores calls in ``tool_use`` content blocks.
    Responses stores each call as a standalone ``function_call`` item,
    and a free-form call as a ``custom_tool_call`` item whose payload is
    its ``input`` string.
    """
    tools: list[tuple[str, str, str]] = []
    # A Responses item is the tool call.
    if message.get("type") in ("function_call", "custom_tool_call"):
        name = str(message.get("name", ""))
        if message.get("namespace"):
            # SSE separates these fields; the backend and echoed request sanitizer join them.
            # Preserve the namespace so different tools with the same short name cannot match.
            name = f"{message['namespace']}__{name}"
        payload = message.get("input") if message.get("type") == "custom_tool_call" else message.get("arguments")
        tools.append(
            (
                str(message.get("call_id") or message.get("id") or ""),
                name,
                canonicalize_tool_arguments(payload),
            )
        )
    content = message.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                tools.append(
                    (
                        str(block.get("id") or ""),
                        str(block.get("name", "")),
                        canonicalize_tool_arguments(block.get("input")),
                    )
                )
    for call in message.get("tool_calls") or []:
        function = (call or {}).get("function") or {}
        tools.append(
            (
                str((call or {}).get("id") or ""),
                str(function.get("name", "")),
                canonicalize_tool_arguments(function.get("arguments")),
            )
        )
    return tools


def _tool_results_of(message: dict) -> list[tuple[str, str]]:
    """Return tool result identities and payloads across dialects.

    Responses stores results in standalone ``function_call_output`` items
    (``custom_tool_call_output`` for a free-form call, same shape).
    Anthropic stores results in ``tool_result`` content blocks.
    Chat stores results as plain message content.
    """
    parts: list[tuple[str, str]] = []
    if message.get("type") in ("function_call_output", "custom_tool_call_output"):
        output = message.get("output")
        parts.append(
            (
                str(message.get("call_id") or message.get("id") or ""),
                output if isinstance(output, str) else _canonical_json(output),
            )
        )
    elif message.get("role") == "tool":
        content = message.get("content")
        parts.append(
            (
                str(message.get("tool_call_id") or ""),
                content if isinstance(content, str) else _canonical_json(content),
            )
        )
    content = message.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                inner = block.get("content")
                payload = inner if isinstance(inner, str) else _canonical_json(inner)
                parts.append((str(block.get("tool_use_id") or block.get("id") or ""), payload))
    return parts


def _canonical_json(value: Any) -> str:
    """Serialize JSON-compatible prompt content without losing structure."""
    try:
        return json_codec.dumps(value, option=json_codec.OPT_SORT_KEYS).decode("utf-8")
    except (TypeError, json_codec.JSONEncodeError):
        pass
    # Valid JSON can contain integers beyond json_codec's 64-bit range. Keep
    # the fast path unchanged, but do not let the fallback coerce object
    # keys (e.g. 1 and "1") into the same fingerprint.
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                if any(not isinstance(key, str) for key in item):
                    raise ValueError("JSON object keys must be strings")
                pending.extend(item.values())
            elif isinstance(item, (list, tuple)):
                pending.extend(item)
        return encoded
    except (TypeError, ValueError) as error:
        raise ValueError(f"unsupported prompt content: {type(value).__name__}") from error


def _add_field(fields: bytearray, tag: bytes, value: str) -> None:
    """Append one tagged, length-delimited UTF-8 field to a digest's input."""
    encoded = value.encode("utf-8")
    fields += tag
    fields += len(encoded).to_bytes(8, "big")
    fields += encoded


def _digest(domain: bytes, fields: bytearray) -> str:
    """SHA-256 of the domain and every field, hashed in a single update.

    On Python 3.13 and 3.14, a hash object's first update of 2 KiB or more makes it release the GIL.
    From then on it releases the GIL on every update.
    That holds even for updates of a single byte.
    Hashing field by field calls update three times per field: tag, length and value.
    After the first large field, each of those calls gives up the GIL.
    The event loop and other threads can run while it is released.
    Taking it back can then wait up to the interpreter's switch interval, 5 ms by default.
    A long conversation has hundreds of fields, so one digest could wait that long hundreds of times.
    One update over a single buffer gives up the GIL at most once, and not at all for a buffer under 2 KiB.
    The digest is the same as hashing the same bytes field by field.

    One case is slower than field-by-field hashing, and it is expected.
    When every field is under 2 KiB, hashing field by field never releases the GIL.
    The single buffer still releases it once when the fields add up to 2 KiB or more.
    With another thread busy, that digest can wait up to one switch interval.
    """
    hasher = hashlib.sha256(domain)
    hasher.update(fields)
    return hasher.hexdigest()


def _served_tool_name(name: str, arguments: str) -> str:
    """Return the tool name the model was served, undoing OpenCode's unavailable-tool placeholder.

    OpenCode echoes a call to a tool it does not offer as a call to its ``invalid`` tool with the
    same ID and ``{"tool": <the served name>, "error": <message>}`` as arguments. Any other call
    keeps its name, so a renamed call still cannot match.
    """
    if name != _UNAVAILABLE_TOOL_PLACEHOLDER:
        return name
    try:
        payload = json.loads(arguments)
    except (TypeError, ValueError):
        return name
    if not isinstance(payload, dict) or set(payload) != {"tool", "error"}:
        return name
    served = payload["tool"]
    return served if isinstance(served, str) and served and isinstance(payload["error"], str) else name


def tool_call_turn_fingerprint(items: list[dict], *, read_placeholders: frozenset[str] = frozenset()) -> str:
    """Fingerprint a complete model turn while tolerating rewritten tool arguments.

    Every tool ID and name, their order, and all non-tool assistant content must
    agree. Missing/duplicate IDs abstain; they cannot identify a served call.
    Chat/Anthropic bundled turns and Responses items use the same canonical
    fields as the strict fingerprint. Empty assistant items remain accounted for.
    This fallback key supplements the versioned content fingerprint and the
    request-context digest in both in-memory and durable lineage indexes.

    Tool names are compared without case: OpenCode renames a call whose lowercase name is a
    known tool to that lowercase name, and echoes it that way in every later request. The
    call IDs, their order, the content and the request-context digest still have to agree.

    ``read_placeholders`` names the tool-call IDs whose call, if it has the shape of
    OpenCode's unavailable-tool placeholder, counts as the call the model was served
    (``_served_tool_name``). Only a lookup of a harness's echoed history sets it
    (``echoed_tool_call_turn_fingerprints``). Keys of served output never set it.

    Stored keys lowercase the served names too. A key that an older Gym stored, before names
    were lowercased, still matches when the turn's served names had no capital letters; a turn
    served with a capitalized name then resolves only through the strict fingerprint.
    """
    fields = bytearray()
    seen_ids: set[str] = set()
    for item in items or []:
        if not isinstance(item, dict):
            raise ValueError(f"request item is not an object: {type(item).__name__}")
        if not _is_assistant_authored(item):
            continue
        content = _content_of(item.get("content"))
        tools = _tools_of(item)
        if not content and not tools:
            _add_field(fields, b"\x05", "empty-assistant")
        for content_type, payload in content:
            _add_field(fields, b"\x00", content_type)
            _add_field(fields, b"\x01", payload)
        for call_id, name, arguments in tools:
            if not call_id or not name or call_id in seen_ids:
                return ""
            seen_ids.add(call_id)
            _add_field(fields, b"\x02", call_id)
            served = _served_tool_name(name, arguments) if call_id in read_placeholders else name
            # Without case: OpenCode renames a call whose lowercase name is a known tool to that name.
            _add_field(fields, b"\x03", served.lower())
    return _digest(_TOOL_CALL_TURN_DOMAIN, fields) if seen_ids else ""


def echoed_tool_call_turn_fingerprints(items: list[dict]) -> list[str]:
    """The fallback keys an echoed model turn can match, the turn as echoed first.

    Each placeholder-shaped call is read both ways, independently: OpenCode's rewrite of an
    unavailable tool and a call the model itself made to ``invalid`` look the same, and one
    turn can hold both. A lookup pools the candidates of every key before it decides
    uniqueness, so the keys must cover every reading. A turn with more than
    ``_MAX_INDEPENDENT_PLACEHOLDERS`` such calls gets no keys: the fallback abstains, and the
    request can resolve only through the strict fingerprint.
    """
    placeholder_ids = [
        call_id
        for item in items or []
        if isinstance(item, dict) and _is_assistant_authored(item)
        for call_id, name, arguments in _tools_of(item)
        if call_id and _served_tool_name(name, arguments) != name
    ]
    if len(placeholder_ids) > _MAX_INDEPENDENT_PLACEHOLDERS:
        return []
    keys: list[str] = []
    for mask in range(1 << len(placeholder_ids)):
        read_placeholders = frozenset(call_id for bit, call_id in enumerate(placeholder_ids) if mask >> bit & 1)
        key = tool_call_turn_fingerprint(items, read_placeholders=read_placeholders)
        if key and key not in keys:
            keys.append(key)
    return keys


def trailing_assistant_turn(messages: list[dict]) -> list[dict]:
    """Return the last model turn, skipping trailing user/tool results.

    Standalone reasoning belongs to the turn even though fingerprints omit it.
    It must not split interleaved text and tool calls into different turns.
    """
    items = [m for m in messages or [] if isinstance(m, dict)]
    end = len(items)
    while end > 0 and not (_is_assistant_authored(items[end - 1]) or items[end - 1].get("type") == "reasoning"):
        end -= 1
    start = end
    while start > 0 and (_is_assistant_authored(items[start - 1]) or items[start - 1].get("type") == "reasoning"):
        start -= 1
    return items[start:end]
