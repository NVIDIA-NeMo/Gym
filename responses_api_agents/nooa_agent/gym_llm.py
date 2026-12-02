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

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import aiohttp
from nooa.agents.summarization import summary_fork_active
from nooa.unifiedllm import (
    AssistantPart,
    AssistantReasoning,
    AssistantText,
    CacheBoundary,
    LLMResponse,
    Tool,
    ToolCall,
    UnifiedLLM,
)
from nooa.unifiedllm.limits import REPLY_CAP_KEYS, ContextLimits
from pydantic import BaseModel

from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import TOKEN_CAPTURE_PATH_SEGMENT, ModelServerRef
from nemo_gym.core import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseReasoningItem,
)
from nemo_gym.models.token_capture import FRAGMENT_ROOT_HEADER, assistant_fingerprint
from nemo_gym.trajectory import ModelCallRef, ObservationGap
from responses_api_agents.nooa_agent.windows import WindowRecorder


class GymModelClient(Protocol):
    """Model transport usable in the agent server or a sandbox process."""

    async def post(
        self,
        *,
        server_name: str,
        url_path: str,
        json: NeMoGymResponseCreateParamsNonStreaming,
        cookies: dict[str, str],
        headers: dict[str, str],
    ) -> aiohttp.ClientResponse: ...


class PolicyCallBudgetExceeded(RuntimeError):
    """Raised when one rollout exceeds its configured policy-call budget."""


class OutputTokenLimitExceeded(RuntimeError):
    """A recorded model response stopped at its output-token limit."""


class InvalidPolicyOutputError(ValueError):
    """A successful model request whose output does not satisfy the method contract."""


class ModelCallTimeout(RuntimeError):
    """No model reply within ``call_timeout_secs`` on any attempt; the episode ends (graded)."""


# vLLM: "Prompt length of N ... fills or exceeds" and "maximum context length is N tokens".
_CONTEXT_FULL_RE = re.compile(r"prompt length|fills or exceeds|context length", re.IGNORECASE)


class PolicyContextFull(RuntimeError):
    """The append-only prompt no longer fits the model (model server 400).

    The message avoids NOOA's context-window markers on purpose: NOOA would otherwise
    archive history and retry, which rewrites the token chain. The episode ends instead.
    """

    def __init__(self, detail: str) -> None:
        super().__init__("policy prompt exceeds the model's token limit")
        self.detail = detail


# RL mode output cap: max_output_tokens <= max context - prompt - CONTEXT_MARGIN_TOKENS
# (vLLM rejects prompt + max_tokens > max context). Below MIN_OUTPUT_TOKENS the context is full.
CONTEXT_MARGIN_TOKENS = 256
MIN_OUTPUT_TOKENS = 1024
CHARS_PER_TOKEN = 3  # conservative estimate (tool output and code run 3.5-4 chars per token)


def _estimate_tokens(value: Any) -> int:
    return -(-len(json.dumps(value, ensure_ascii=False)) // CHARS_PER_TOKEN)


def _release(http_response: Any) -> None:
    """Drop a timed-out reply's connection, so a stalled body does not hold it."""
    close = getattr(http_response, "close", None)
    if callable(close):
        close()


def is_context_full_error(error: BaseException) -> bool:
    """A model-server 400 saying the prompt no longer fits the context window."""
    return isinstance(error, PolicyContextFull) or (
        isinstance(error, aiohttp.ClientResponseError)
        and error.status == 400
        and _CONTEXT_FULL_RE.search(error.message or "") is not None
    )


@dataclass(slots=True)
class GymModelCall:
    """Exact Gym request/response evidence for one NOOA policy call."""

    model_ref: ModelServerRef
    request: NeMoGymResponseCreateParamsNonStreaming
    response: NeMoGymResponse | None = None
    invocation_id: str | None = None


@dataclass(slots=True)
class FragmentRoot:
    """A policy call that starts a new token chain because its request extends no earlier call."""

    call_index: int
    reason: str


@dataclass(slots=True)
class RolloutLLMState:
    """Gym-owned budget and exact model evidence shared by this rollout's clients."""

    max_policy_calls: int | None
    fatal_error: Exception | None = None
    used: int = 0
    calls: list[GymModelCall] = field(default_factory=list)
    gaps: list[ObservationGap] = field(default_factory=list)
    fragment_roots: list[FragmentRoot] = field(default_factory=list)

    def charge(self) -> None:
        # No await between check and increment: atomic for the async rollout task tree.
        if self.max_policy_calls is not None and self.used >= self.max_policy_calls:
            raise PolicyCallBudgetExceeded(f"NOOA policy call budget exhausted after {self.max_policy_calls} calls")
        self.used += 1

    @property
    def model_calls(self) -> list[ModelCallRef]:
        return [
            ModelCallRef(model_ref=call.model_ref, response_id=call.response.id)
            for call in self.calls
            if call.response is not None
        ]


def _dump(value: Any) -> Any:
    return value.model_dump(mode="json", exclude_none=True) if isinstance(value, BaseModel) else value


_GYM_REPLAY_SCOPE = "nemo-gym/responses/v1:"
_UNSUPPORTED_CLIENT_CALLS = {"custom_tool_call", "local_shell_call", "shell_call", "apply_patch_call", "computer_call"}


def _reject_unsupported_client_call(item_type: object) -> None:
    if isinstance(item_type, str) and item_type in _UNSUPPORTED_CLIENT_CALLS:
        raise InvalidPolicyOutputError(f"NOOA cannot execute the client tool output type {item_type!r}")


def _record_gap(gaps: list[ObservationGap] | None, *, code: str, detail: str) -> None:
    if gaps is not None:
        gap = ObservationGap(code=code, detail=detail)
        if gap not in gaps:
            gaps.append(gap)


def _native_matches_public(part: AssistantPart) -> bool:
    """An archive rebuild can bypass NOOA's normal edit-time native invalidation."""
    native = part.native
    if native is None:
        return False
    kind = native.get("type")
    _reject_unsupported_client_call(kind)
    if isinstance(part, ToolCall):
        return kind == "function_call" and all(
            native.get(key) == value
            for key, value in (("call_id", part.id), ("name", part.name), ("arguments", part.arguments))
        )
    if isinstance(part, AssistantReasoning):
        if kind != "reasoning":
            return False
        groups = (native.get("content") or (), native.get("summary") or ())
        separator = "\n"
    elif kind == "message":
        content = native.get("content")
        if native.get("role") != "assistant" or isinstance(content, str):
            # Gym can also return request-shaped messages in a trajectory. Capture
            # keeps those opaque, with no public AssistantText to compare.
            return part.text == ""
        if isinstance(content, (list, tuple)) and content and isinstance(content[0], Mapping):
            if content[0].get("type") not in {"output_text", "refusal"}:
                return part.text == ""
        groups = (content,)
        separator = ""
    else:
        # Captured hosted items have no public text. They must remain opaque.
        return isinstance(kind, str) and kind not in {"function_call", "reasoning"} and part.text == ""
    for blocks in groups:
        if not isinstance(blocks, (list, tuple)):
            return False
        texts = []
        for block in blocks:
            if not isinstance(block, Mapping):
                return False
            text = block.get("refusal" if block.get("type") == "refusal" else "text")
            if not isinstance(text, str):
                return False
            texts.append(text)
        text = separator.join(texts)
        if text:
            return part.text == text
    return part.text == ""


def _assistant_parts(response: NeMoGymResponse) -> tuple[AssistantPart, ...]:
    """Keep readable NOOA history and the exact Gym wire items in the same order."""
    parts: list[AssistantPart] = []
    for item in response.output:
        _reject_unsupported_client_call(item.type)
        # NOOA freezes provider metadata JSON, persists it, and strips it on public edits.
        # Keeping the complete item deliberately duplicates readable text so Gym
        # can preserve block boundaries, opaque reasoning, and training metadata.
        provider_metadata = item.model_dump(mode="json", exclude_none=True)
        if isinstance(item, NeMoGymResponseFunctionToolCall):
            parts.append(ToolCall(id=item.call_id, name=item.name, arguments=item.arguments, native=provider_metadata))
        elif isinstance(item, NeMoGymResponseReasoningItem):
            text = "\n".join(block.text for block in item.content or [])
            if not text:
                text = "\n".join(block.text for block in item.summary)
            parts.append(AssistantReasoning(text=text, native=provider_metadata))
        elif isinstance(item, NeMoGymResponseOutputMessage):
            text = "".join(block.text if block.type == "output_text" else block.refusal for block in item.content)
            parts.append(AssistantText(text=text, native=provider_metadata))
        else:
            # NOOA has no public part for hosted-tool/other opaque output items.
            # Retain them for exact Gym replay without making them executable.
            parts.append(AssistantText(text="", native=provider_metadata))
    return tuple(parts)


def _portable_assistant_items(response: LLMResponse) -> list[dict[str, Any]]:
    """Replay ordered public parts without another client's opaque state."""
    items: list[dict[str, Any]] = []
    for part in response.parts:
        if isinstance(part, ToolCall):
            items.append({"type": "function_call", "call_id": part.id, "name": part.name, "arguments": part.arguments})
        elif part.text:
            # Like NOOA's portable projection, readable reasoning becomes text;
            # provider reasoning IDs/signatures cannot be invented across routes.
            items.append({"role": "assistant", "content": part.text})
    return items


def _responses_input(
    messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
    gaps: list[ObservationGap] | None = None,
    *,
    replay_scope: str,
) -> tuple[list[dict[str, Any]], str | None]:
    instructions: list[str] = []
    result: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, CacheBoundary):
            # Stable-prefix marker, never a model input.
            continue
        if isinstance(message, LLMResponse):
            if (
                message.replay_scope is not None
                and message.replay_scope.startswith(_GYM_REPLAY_SCOPE)
                and message.replay_scope == replay_scope
                and all(_native_matches_public(part) for part in message.parts)
            ):
                result.extend(part.model_dump(mode="json", include={"native"})["native"] for part in message.parts)
                continue
            # Foreign/edited turns and old archives have only portable authority.
            # A live raw_response may predate public edits and cannot authorize replay.
            # Preserve readable parts, but do not guess opaque/training metadata.
            _record_gap(
                gaps,
                code="foreign_turn_projected_portable",
                detail=(
                    "An LLMResponse without compatible Gym replay state was projected from its portable "
                    "public fields; training metadata was not guessed."
                ),
            )
            result.extend(_portable_assistant_items(message))
            continue
        if message.get("role") == "system":
            if content := message.get("content"):
                instructions.append(str(content))
            continue
        if "type" in message:
            result.append(_dump(message))
            continue
        if message.get("role") == "tool":
            result.append(
                {
                    "type": "function_call_output",
                    "call_id": message["tool_call_id"],
                    "output": message.get("content", ""),
                }
            )
            continue
        if message.get("role") == "assistant":
            _record_gap(
                gaps,
                code="public_assistant_metadata_unavailable",
                detail=(
                    "A public assistant dictionary has no native replay metadata or provenance; it may be an "
                    "edited policy turn or a caller-authored example. Training metadata was not guessed."
                ),
            )
        if message.get("role") == "assistant" and (message.get("tool_calls") or message.get("reasoning_content")):
            # NOOA renders edited turns as public dictionaries. Match its portable
            # Responses projection without restoring stale provider/training state.
            reasoning = message.get("reasoning_content")
            if reasoning is not None and not isinstance(reasoning, str):
                raise ValueError("Assistant reasoning_content must be a string.")
            if reasoning:
                result.append({"role": "assistant", "content": reasoning})
            if message.get("content"):
                result.append({"role": "assistant", "content": message["content"]})
            for call in message.get("tool_calls") or []:
                function = call.get("function", {})
                result.append(
                    {
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": function.get("name", ""),
                        "arguments": function.get("arguments", ""),
                    }
                )
            continue
        result.append(_dump(message))
    return result, "\n\n".join(instructions) or None


def _is_user_message(item: dict[str, Any]) -> bool:
    return item.get("role") == "user" and item.get("type", "message") == "message"


def _first_line(item: dict[str, Any]) -> str:
    content = item.get("content")
    text = content if isinstance(content, str) else json.dumps(content, sort_keys=True)
    return text.split("\n", 1)[0]


def _new_items(sent: list[dict[str, Any]], items: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Items to append to ``sent`` (a request plus its reply) so it carries everything new in ``items``.

    ``items`` must contain ``sent`` in order, except user messages it dropped or moved.
    Returns None when ``items`` drops or changes anything else. A moved user message that
    is unchanged since it was last sent (same first line) is not sent again.
    """
    position = 0
    moved: dict[str, dict[str, Any]] = {}
    for item in sent:
        if position < len(items) and items[position] == item:
            position += 1
        elif _is_user_message(item):
            moved[_first_line(item)] = item
        else:
            return None
    return [item for item in items[position:] if not (_is_user_message(item) and moved.get(_first_line(item)) == item)]


@dataclass(slots=True)
class _Conversation:
    items: list[dict[str, Any]]  # the last request's input followed by its reply
    instructions: str | None
    tools: list[dict[str, Any]]
    tokens: int | None = None  # exact token count of ``items`` (the call's usage: prompt + output)


@dataclass(slots=True)
class _Projection:
    items: list[dict[str, Any]]
    conversation: _Conversation | None
    fragment_reason: str | None = None


class AppendOnlyHistory:
    """Make each policy request extend an earlier request plus its exact reply.

    Token capture links call n to call n-1 only when request n starts with request n-1
    plus the reply. NOOA rebuilds its message list for every call: it moves dynamic user
    blocks (``<context><state>``) to the end and may archive or edit history.

    - A request continues the most recent conversation whose items it contains in order
      (user messages it dropped or moved stay where they were sent) and whose
      instructions and tools are unchanged. Its new items are appended; they must not
      contain model output, which the capture gate could not link to this conversation.
    - A request with no model output in it starts a new conversation (a normal root).
    - Any other request is sent as NOOA built it and starts a fragment root: the model
      server receives ``FRAGMENT_ROOT_HEADER`` with the reason and starts a new chain.
      Reasons: ``instructions_changed``, ``tools_changed``, ``history_rewritten`` (an
      earlier conversation was edited) and ``new_conversation`` (for example a nested
      NOOA method whose first request carries its prefill call).
    """

    def __init__(self) -> None:
        self._conversations: list[_Conversation] = []

    def project(
        self, items: list[dict[str, Any]], instructions: str | None, tools: list[dict[str, Any]]
    ) -> _Projection:
        reason = None
        for conversation in reversed(self._conversations):
            new = _new_items(conversation.items, items)
            if new is None or assistant_fingerprint(new):
                continue
            if instructions != conversation.instructions:
                reason = reason or "instructions_changed"
            elif tools != conversation.tools:
                reason = reason or "tools_changed"
            else:
                return _Projection(conversation.items + new, conversation)
        if not self._conversations or not assistant_fingerprint(items):
            return _Projection(list(items), None)
        if reason is None:
            edited = any(items[:1] == conversation.items[:1] for conversation in self._conversations)
            reason = "history_rewritten" if edited else "new_conversation"
        return _Projection(list(items), None, reason)

    def state_dict(self) -> list[dict[str, Any]]:
        """JSON-able state, so a resumed episode keeps extending the same conversations."""
        return [
            {"items": c.items, "instructions": c.instructions, "tools": c.tools, "tokens": c.tokens}
            for c in self._conversations
        ]

    def load_state_dict(self, conversations: list[dict[str, Any]]) -> None:
        self._conversations = [_Conversation(**conversation) for conversation in conversations]

    def commit(
        self,
        projection: _Projection,
        instructions: str | None,
        tools: list[dict[str, Any]],
        output: list[dict[str, Any]],
        tokens: int | None = None,
    ) -> None:
        if projection.conversation is not None:
            self._conversations.remove(projection.conversation)
        self._conversations.append(_Conversation(projection.items + output, instructions, tools, tokens))


@dataclass(slots=True)
class _ChainNode:
    response: NeMoGymResponse
    conversation: list[dict[str, Any]]  # the request's items as NOOA built them, then the exact reply
    anchor: int = -1  # a candidate: index in StrictChain.committed of the call it extends (-1: none)

    def next_turn(self, items: list[dict[str, Any]]) -> bool:
        """``items`` extend this call's request and exact reply with the reply's observation."""
        new = _new_items(self.conversation, items)
        if new is None or assistant_fingerprint(new):
            return False
        ids = {item.call_id for item in self.response.output if isinstance(item, NeMoGymResponseFunctionToolCall)}
        if not ids:
            return bool(new)  # a text reply: NOOA appends a message before its next turn
        return ids <= {item.get("call_id") for item in new if item.get("type") == "function_call_output"}

    def to_json(self) -> dict[str, Any]:
        return {
            "response": self.response.model_dump(mode="json"),
            "conversation": self.conversation,
            "anchor": self.anchor,
        }

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> "_ChainNode":
        return cls(NeMoGymResponse.model_validate(value["response"]), value["conversation"], value["anchor"])


class StrictChain:
    """RL mode: train on one chain of calls per episode, at most one call per NOOA turn.

    NOOA's main loop is sequential: call, run the reply's tool (a cell), then the next call,
    whose request is the previous request plus the exact reply plus the tool's output (the
    observation). Code in a cell runs inside the worker and can call the model too, so a single
    call does not show who made it; what NOOA continues does. Each call is matched against the
    request items as NOOA built them:

    - A call that extends a committed call (the tip, or one of the ``KEEP`` before it) with its
      observation is a candidate for the open turn. Two or more candidates mean more than one
      call in the turn.
    - A call that extends a candidate with that candidate's observation shows which candidate
      NOOA continued: that one is committed (trained; windows record it) and the others are
      dropped (``relay_call_offchain``, not trained). If the winner extends an earlier committed
      call, the calls committed after that one were a branch NOOA did not continue: the chain
      switches back (they were already recorded, so they stay trained).
    - Any other call (a new conversation, an edited history, a call without the observation) is
      served but never trained (``relay_call_offchain``). A changed instructions or tools block
      is allowed on a turn call (NOOA's own fragment roots).
    - Mid-episode (resume) a single candidate on the tip is committed; at the end the same, and
      every other open call is dropped.

    A cell call that copies NOOA's next request exactly is only a candidate: NOOA continues its
    own reply, not the copy's.
    """

    KEEP = 4

    def __init__(self) -> None:
        self.committed: list[_ChainNode] = []  # the last KEEP committed calls; the tip is last
        self.candidates: list[_ChainNode] = []

    def classify(self, items: list[dict[str, Any]]) -> tuple[_ChainNode | None, int | None]:
        """(the candidate this call continues, None) or (None, anchor of a new candidate); both None: off chain."""
        for candidate in self.candidates:
            if candidate.next_turn(items):
                return candidate, None
        if not self.committed:
            return None, (-1 if not self.candidates else None)
        for index in range(len(self.committed) - 1, -1, -1):
            if self.committed[index].next_turn(items):
                return None, index
        return None, None

    def commit(self, winner: _ChainNode) -> tuple[list[_ChainNode], list[_ChainNode]]:
        """Commit ``winner``; returns (abandoned committed calls, dropped candidates)."""
        abandoned = self.committed[winner.anchor + 1 :]
        dropped = [candidate for candidate in self.candidates if candidate is not winner]
        winner.anchor = -1
        self.committed = [*self.committed[: len(self.committed) - len(abandoned)], winner][-self.KEEP :]
        self.candidates = []
        return abandoned, dropped

    def state_dict(self) -> dict[str, Any]:
        return {
            "committed": [node.to_json() for node in self.committed],
            "candidates": [candidate.to_json() for candidate in self.candidates],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.committed = [_ChainNode.from_json(node) for node in state["committed"]]
        self.candidates = [_ChainNode.from_json(candidate) for candidate in state["candidates"]]


def _responses_tool_schema(tool: Tool) -> dict[str, Any]:
    schema = tool.get_parameter_schema(strict=True)
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": schema,
        "strict": _schema_is_strict(schema),
    }


def _schema_is_strict(value: Any, root: dict[str, Any] | None = None) -> bool:
    if not isinstance(value, dict):
        return True
    root = root or value
    reference = value.get("$ref")
    if isinstance(reference, str) and reference.startswith("#/$defs/"):
        definition = root.get("$defs", {}).get(reference.removeprefix("#/$defs/"))
        return _schema_is_strict(definition, root) if isinstance(definition, dict) else False
    if value.get("type") == "object":
        properties = value.get("properties", {})
        if value.get("additionalProperties") is not False or set(value.get("required", [])) != set(properties):
            return False
        return all(_schema_is_strict(child, root) for child in properties.values())
    if value.get("type") == "array":
        return _schema_is_strict(value.get("items", {}), root)
    return all(_schema_is_strict(child, root) for child in value.values() if isinstance(child, dict))


def _finish_reason(response: NeMoGymResponse) -> Literal["stop", "length", "error"]:
    if response.incomplete_details is None:
        return "stop"
    if response.incomplete_details.reason == "max_output_tokens":
        return "length"
    return "error"


class GymResponsesLLM(UnifiedLLM):
    """NOOA LLM implementation backed exclusively by a Gym Responses model server."""

    def __init__(
        self,
        *,
        server_client: GymModelClient,
        model_server_name: str,
        model_url_path: str,
        state: RolloutLLMState,
        cookies: dict[str, str],
        model: str = "gym-policy",
        on_call: Callable[[GymModelCall], None] | None = None,
        on_response: Callable[[], None] | None = None,
        sampling_overrides: dict[str, Any] | None = None,
        context_window: int | None = None,
        windows: WindowRecorder | None = None,
        call_timeout_secs: float | None = None,
        call_retries: int = 0,
        append_only: bool | None = None,
        max_context_tokens: int | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        super().__init__(model=model, context_window=context_window)
        self._server_client = server_client
        self._model_server_name = model_server_name
        self._model_url_path = model_url_path
        self._state = state
        self._on_call = on_call
        self._on_response = on_response
        self._sampling_overrides = dict(sampling_overrides or {})
        # Rollout IDs in model_url_path change across restores; the configured
        # model server and alias identify the compatible inference route.
        self._gym_replay_scope = _GYM_REPLAY_SCOPE + json.dumps([model_server_name, model])
        self._cookies = cookies
        self._windows = windows
        # Client-side limit per model request: a reply the server sent but this client never
        # read must not hang the episode. A timed-out request is sent again call_retries times.
        self._call_timeout_secs = call_timeout_secs
        self._call_retries = call_retries
        # Token capture needs append-only requests; it is on whenever the model path captures tokens.
        if append_only is None:
            append_only = f"/{TOKEN_CAPTURE_PATH_SEGMENT}/" in model_url_path
        self._history = AppendOnlyHistory() if append_only else None
        # RL mode (append-only): cap each call's output to the room left in the context.
        self._max_context_tokens = max_context_tokens
        # Reply cap per call (NOOA's max_tokens): applies even when the trainer's
        # max_output_tokens override is larger. Output = min(this, trainer's value, room).
        self._max_output_tokens = max_output_tokens
        self._context_full: PolicyContextFull | None = None
        # RL mode (windows): only one strict chain of calls is trained; see StrictChain.
        self._chain = StrictChain() if windows is not None else None
        if windows is not None:
            windows.add_settle_hook(self.settle_chain)
        self._calls = 0
        self._lock = asyncio.Lock()

    def get_context_limits(
        self, overrides: dict[str, Any] | None = None, *, fallback_reserve: int = 0
    ) -> ContextLimits:
        """Reserve the same reply cap that the Gym request will actually send."""
        params = dict(overrides or {})
        cap = self._sampling_overrides.get("max_output_tokens")
        if cap is not None:
            params = {key: value for key, value in params.items() if key not in REPLY_CAP_KEYS}
            if params.get("extra_body"):
                params["extra_body"] = {
                    key: value for key, value in params["extra_body"].items() if key not in REPLY_CAP_KEYS
                }
            params["max_tokens"] = cap
        return super().get_context_limits(params, fallback_reserve=fallback_reserve)

    @property
    def calls(self) -> int:
        return self._calls

    def resume_state(self) -> dict[str, Any]:
        """Call count and append-only history; with ``load_resume_state`` a later process continues the chain."""
        return {
            "calls": self._calls,
            "history": None if self._history is None else self._history.state_dict(),
            "chain": None if self._chain is None else self._chain.state_dict(),
        }

    def load_resume_state(self, state: dict[str, Any]) -> None:
        self._calls = int(state["calls"])
        if self._history is not None and state.get("history") is not None:
            self._history.load_state_dict(state["history"])
        if self._chain is not None and state.get("chain") is not None:
            self._chain.load_state_dict(state["chain"])

    @staticmethod
    def _prompt_tokens(projection: _Projection, request: dict[str, Any]) -> int:
        """Prompt tokens of ``request``: exact for the part it extends, estimated for the rest.

        The extended conversation's count is the earlier call's usage (prompt + output tokens,
        which equals the capture ledger's cum_len for that call). New items, and a request that
        extends nothing, are estimated at CHARS_PER_TOKEN.
        """
        conversation = projection.conversation
        if conversation is not None and conversation.tokens is not None:
            return conversation.tokens + _estimate_tokens(request["input"][len(conversation.items) :])
        return _estimate_tokens([request["input"], request.get("instructions"), request.get("tools")])

    def _offchain(self, detail: str) -> None:
        self._state.gaps.append(ObservationGap(code="relay_call_offchain", detail=detail))

    def _commit(self, winner: _ChainNode) -> None:
        """The candidate NOOA continued is trained; the turn's other calls are not."""
        abandoned, dropped = self._chain.commit(winner)
        if abandoned:
            self._offchain(
                f"Response {winner.response.id} extends an earlier call: the chain switched back. The calls "
                f"{[node.response.id for node in abandoned]} after it were a branch NOOA did not continue "
                "(already recorded, so trained)."
            )
        self._windows.record_call(winner.response)
        for node in dropped:
            self._offchain(f"Response {node.response.id}: another call of its turn was continued; it is not trained.")

    def settle_chain(self, final: bool) -> None:
        """Record the open turn's call: before a resume re-grade (``final`` False) and at the end.

        Only a single candidate on the tip is committed. At the end, every other open call is dropped.
        """
        tip = len(self._chain.committed) - 1
        on_tip = [candidate for candidate in self._chain.candidates if candidate.anchor == tip]
        if len(on_tip) == 1 and (final or len(self._chain.candidates) == 1):
            self._commit(on_tip[0])
        elif final and self._chain.candidates:
            for node in self._chain.candidates:
                self._offchain(f"Response {node.response.id}: the episode ended with its turn undecided; not trained.")
            self._chain.candidates = []

    def stored_reply(self, response: NeMoGymResponse) -> LLMResponse:
        """A reply this client returned earlier, rebuilt from its Gym response so it replays exactly."""
        function_calls = any(isinstance(item, NeMoGymResponseFunctionToolCall) for item in response.output)
        return LLMResponse(
            raw_response=response,
            parts=_assistant_parts(response),
            replay_scope=self._gym_replay_scope,
            finish_reason="tool_calls" if function_calls else _finish_reason(response),
        )

    def call(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        raise RuntimeError("GymResponsesLLM supports async NOOA entrypoints only")

    async def acall(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        async with self._lock, self._windows.calling() if self._windows is not None else nullcontext():
            return await self._acall(messages, tools, output_model, **kwargs)

    async def _acall(
        self,
        messages: list[dict[str, Any] | LLMResponse | CacheBoundary],
        tools: list[Tool] | None = None,
        output_model: type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        if self._context_full is not None:
            # The context stays full: NOOA would only resend the same request.
            raise PolicyContextFull(self._context_full.detail)
        context_full: PolicyContextFull | None = None
        try:
            limits = self.get_context_limits(kwargs)
            input_items, instructions = _responses_input(
                messages, gaps=self._state.gaps, replay_scope=self._gym_replay_scope
            )
            tool_schemas = [_responses_tool_schema(tool) for tool in tools or []]
            anchor = None
            new_turn = self._windows is not None
            if self._chain is not None:
                winner, anchor = self._chain.classify(input_items)
                if winner is not None:
                    self._commit(winner)
                    anchor = len(self._chain.committed) - 1
                new_turn = winner is not None or anchor == -1  # the first call, or NOOA's next turn
            if new_turn:
                # The previous turn's tools have run: close a window if they changed the file.
                await self._windows.before_call()
            raw_items = input_items
            projection = None
            if self._history is not None:
                projection = self._history.project(input_items, instructions, tool_schemas)
                input_items = projection.items
            request: dict[str, Any] = {
                "input": input_items,
                "instructions": instructions,
                "model": None,
                "parallel_tool_calls": False,
                "tools": tool_schemas,
            }
            if output_model is not None:
                output_schema = output_model.model_json_schema()
                request["text"] = {
                    "format": {
                        "type": "json_schema",
                        "name": output_model.__name__,
                        "schema": output_schema,
                        "strict": _schema_is_strict(output_schema),
                    }
                }

            supported = set(NeMoGymResponseCreateParamsNonStreaming.model_fields) - {"model"}
            for name, value in kwargs.items():
                if name not in REPLY_CAP_KEYS and name in supported and value is not None:
                    request[name] = value

            # Explicit Gym rollout controls take precedence over NOOA's per-call settings.
            request.update(self._sampling_overrides)
            if limits.reserve_is_fallback:
                request.pop("max_output_tokens", None)
            else:
                request["max_output_tokens"] = limits.reserved_output_tokens
            if self._max_output_tokens is not None:
                asked = request.get("max_output_tokens") or self._max_output_tokens
                request["max_output_tokens"] = min(asked, self._max_output_tokens)
            if self._max_context_tokens is not None and projection is not None:
                prompt = self._prompt_tokens(projection, request)
                room = self._max_context_tokens - prompt - CONTEXT_MARGIN_TOKENS
                if room < MIN_OUTPUT_TOKENS:
                    context_full = self._context_full = PolicyContextFull(
                        f"prompt ~{prompt} tokens leaves {room} output tokens of {self._max_context_tokens}"
                    )
                else:
                    request["max_output_tokens"] = min(request.get("max_output_tokens") or room, room)
            body = NeMoGymResponseCreateParamsNonStreaming.model_validate(request)
        except Exception as error:
            if not summary_fork_active():
                self._state.fatal_error = error
            raise

        # Preparation failures are recorded but never consume a policy request.
        self._state.charge()
        self._calls += 1
        if self._chain is not None and anchor is None:
            self._offchain(f"Policy call {self._calls} continues no call of the chain; it is served, not trained.")
        if context_full is not None:
            # A policy end, not a model failure: it stays out of fatal_error.
            raise context_full
        call = GymModelCall(
            model_ref=ModelServerRef(name=self._model_server_name, type="responses_api_models"),
            request=body.model_copy(deep=True),
        )
        self._state.calls.append(call)
        if self._on_call is not None:
            self._on_call(call)
        headers = {"x-session-id": call.invocation_id} if call.invocation_id is not None else {}
        if projection is not None and projection.fragment_reason is not None:
            headers[FRAGMENT_ROOT_HEADER] = projection.fragment_reason
        try:
            # CodeAct rebuilds context after an LLM error. Retry throttling here
            # so every wire attempt retains this logical call's exact request.
            throttled = 0
            timeouts = 0
            while True:
                http_response = None
                try:
                    # Client-side limit per attempt (call_timeout_secs), over the whole reply: headers,
                    # status and body. A reply the server never finishes must not hang the episode.
                    async with asyncio.timeout(self._call_timeout_secs) as deadline:
                        http_response = await self._server_client.post(
                            server_name=self._model_server_name,
                            url_path=self._model_url_path,
                            json=body,
                            cookies=self._cookies,
                            headers=headers,
                        )
                        await raise_for_status(http_response)
                        raw = await get_response_json(http_response)
                except TimeoutError:
                    if not deadline.expired():
                        raise
                    _release(http_response)
                    timeouts += 1
                    if timeouts > self._call_retries:
                        raise ModelCallTimeout(
                            f"no model reply within {self._call_timeout_secs}s ({self._call_retries + 1} attempts)"
                        ) from None
                    continue
                except aiohttp.ClientResponseError as error:
                    if error.status == 429 and throttled < 2:
                        await asyncio.sleep(2**throttled)
                        throttled += 1
                        continue
                    # Expose the response body for NOOA context-overflow detection.
                    content = getattr(error, "response_content", b"")
                    if content:
                        if isinstance(content, bytes):
                            content = content.decode(errors="replace")
                        error.message = f"{error.message}: {content}"
                    if self._history is None or not is_context_full_error(error):
                        raise
                    context_full = self._context_full = PolicyContextFull(error.message)
                break
            if context_full is None:
                response = NeMoGymResponse.model_validate(raw)
                call.response = response
                self._cookies.update({name: morsel.value for name, morsel in http_response.cookies.items()})
        except Exception as error:
            # Summary forks contain their own errors; their optional model calls
            # must neither poison nor clear the main invocation's failure state.
            if not summary_fork_active():
                self._state.fatal_error = error
            raise
        if context_full is not None:
            # Raised outside the except blocks so NOOA's cause walk cannot find the 400, and the
            # policy end stays out of fatal_error.
            raise context_full
        if not summary_fork_active():
            # A recovered model call no longer vetoes successful completion.
            # Earlier requests and responses remain in the rollout evidence.
            self._state.fatal_error = None
        if projection is not None:
            usage = response.usage
            tokens = None if usage is None else usage.input_tokens + usage.output_tokens
            self._history.commit(
                projection, instructions, tool_schemas, [_dump(item) for item in response.output], tokens
            )
            if projection.fragment_reason is not None:
                self._state.fragment_roots.append(FragmentRoot(self._calls, projection.fragment_reason))
                self._state.gaps.append(
                    ObservationGap(
                        code="capture_fragment_root",
                        detail=f"Policy call {self._calls} started a new token chain: {projection.fragment_reason}.",
                    )
                )
        if self._chain is not None:
            if anchor is not None:
                conversation = raw_items + [_dump(item) for item in response.output]
                self._chain.candidates.append(_ChainNode(response, conversation, anchor))
        elif self._windows is not None:
            self._windows.record_call(response)
        if self._on_response is not None:
            self._on_response()

        # Capture the upstream response first, but never hand a truncated tool
        # call to NOOA for execution. Its retry loop may recover with a later call.
        if response.incomplete_details is not None and response.incomplete_details.reason == "max_output_tokens":
            raise OutputTokenLimitExceeded("Gym model response exhausted max_output_tokens before completion")

        parts = _assistant_parts(response)
        function_calls = [item for item in response.output if isinstance(item, NeMoGymResponseFunctionToolCall)]
        usage = response.usage.model_dump(mode="json") if response.usage is not None else None
        parsed: BaseModel | None = None
        if output_model is not None and not function_calls:
            if any(
                block.type == "refusal"
                for item in response.output
                if isinstance(item, NeMoGymResponseOutputMessage)
                for block in item.content
            ):
                raise InvalidPolicyOutputError(f"Gym model refused to produce {output_model.__name__}")
            # NOOA excludes parsed from persistence; restored callers parse content.
            text = "".join(part.text for part in parts if isinstance(part, AssistantText))
            try:
                parsed = output_model.model_validate(json.loads(text))
            except (json.JSONDecodeError, ValueError, TypeError) as error:
                raise InvalidPolicyOutputError(f"Gym model returned invalid {output_model.__name__} JSON") from error

        return LLMResponse(
            raw_response=response,
            parts=parts,
            replay_scope=self._gym_replay_scope,
            parsed=parsed,
            finish_reason="tool_calls" if function_calls else _finish_reason(response),
            usage=usage,
        )
