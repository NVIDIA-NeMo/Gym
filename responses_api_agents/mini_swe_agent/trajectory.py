# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert mini-SWE 3.1.0's native trajectory into Gym response output and agent observations.

mini-SWE saves each model response (``object: response``) with its parsed bash actions, then one
``function_call_output`` per action. A submission saves no output: its exit message carries the command's timing.
A response rejected for its format is kept in the next message's ``extra.response``; it counts as a model call but
mini-SWE does not replay it, and its function calls, which never ran, are left out of the response output. MCP calls
that a bash command made through the task-local CLI come from ``mcp_calls.jsonl`` and are placed after the bash call
that made them. A replacement user message stores its summary request and reply under ``extra.compaction``.
The summary is a billed model call, but only the replacement message enters the next policy request.
"""

import base64
import binascii
import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from pydantic import TypeAdapter

from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseInputItem,
    NeMoGymResponseUsage,
)
from nemo_gym.trajectory import (
    AgentInvocation,
    ContextCompactionObservation,
    ModelCallRef,
    ObservationGap,
    ToolCallObservation,
)


LOG = logging.getLogger(__name__)
_INPUT_ITEMS = TypeAdapter(list[NeMoGymResponseInputItem])


def original_response_id(response_id: str) -> str:
    """Undo LiteLLM's routing envelope so references join Gym's captured response IDs."""
    if response_id.startswith("resp_"):
        try:
            decoded = base64.b64decode(response_id[5:], validate=True).decode()
            if decoded.startswith("litellm:custom_llm_provider:") and ";response_id:" in decoded:
                return decoded.split(";response_id:", 1)[1]
        except (ValueError, UnicodeDecodeError, binascii.Error):
            pass
    return response_id


def mcp_tool_name(server: str, tool: str) -> str:
    """Gym's name for an MCP tool, which verifiers strip back to the tool's own name."""
    return f"mcp__{server}__{tool}"


@dataclass
class NativeToolCall:
    """One bash action and, once mini-SWE saved it, its observation."""

    tool_call_id: str
    model_index: int
    output: str | None = None
    started_at: float | None = None
    completed_at: float | None = None
    duration_ms: float | None = None
    status: str = "incomplete"
    error_type: str | None = None


@dataclass
class Projection:
    """The model calls and tool calls a saved trajectory records, in order."""

    history: list[dict] = field(default_factory=list)
    # Keep the whole transcript for close, even across changes to the model's active context.
    conversation: list[dict] = field(default_factory=list)
    responses: list[NeMoGymResponse] = field(default_factory=list)
    # Summary text keyed by the 1-based position of its model call in responses.
    compactions: dict[int, str | None] = field(default_factory=dict)
    # Summary requests the Model Server refused as longer than the context window: how many responses came before each,
    # and when it was refused.
    refused_compactions: list[tuple[int, float]] = field(default_factory=list)
    tools: list[NativeToolCall] = field(default_factory=list)
    mcp_calls: list[dict] = field(default_factory=list)
    # The 1-based positions in ``responses`` of responses mini-SWE rejected for their format; their calls never ran.
    rejected: set[int] = field(default_factory=set)
    # A saved model response that is not a valid Responses API object; projection stops before it.
    invalid_response: bool = False
    # The model calls mini-SWE started, counted before each call; ``None`` when the trajectory does not say.
    model_calls: int | None = None

    @property
    def usage(self) -> NeMoGymResponseUsage | None:
        """Total usage, only when every model call reported its own; a subtotal would undercount.

        A call that a stop or a failure interrupted is counted by mini-SWE but saved no response, so it has no usage.
        A summary request refused for its length generated nothing and is left out.
        """
        if not self.responses or any(response.usage is None for response in self.responses):
            return None
        if self.model_calls is not None and self.model_calls > len(self.responses) + len(self.refused_compactions):
            return None
        return NeMoGymResponseUsage.sum_from_list([response.usage for response in self.responses])

    def output(self) -> list:
        """Response output: each model response, then for each of its bash calls the MCP calls it made and its result.

        A response mini-SWE rejected for its format keeps its other items but not its function calls, which never ran.
        An MCP call whose bash call is not in the projection, such as one from a background process, comes last.
        """
        owners = {tool.tool_call_id for tool in self.tools}
        items = []
        for index, response in enumerate(self.responses, start=1):
            if index in self.compactions:
                continue
            if index in self.rejected:
                items.extend(item for item in response.output if item.type != "function_call")
                continue
            items.extend(response.output)
            for tool in self.tools:
                if tool.model_index != index:
                    continue
                items.extend(self._mcp_items(lambda call: call.get("tool_call_id") == tool.tool_call_id))
                if tool.output is not None:
                    items.append(
                        NeMoGymFunctionCallOutput(
                            type="function_call_output", call_id=tool.tool_call_id, output=tool.output
                        )
                    )
        items.extend(self._mcp_items(lambda call: call.get("tool_call_id") not in owners))
        return items

    @property
    def last_response_id(self) -> str | None:
        """The id of the last model call whose text or tool call is in ``output()``, or of the last call when none is.

        Token capture ignores reasoning when it matches the end of ``output()`` to a call, so it does not count here.
        A run that ends on a reply mini-SWE rejected without text therefore ends, for training, on the call before it.
        """
        ids = [
            response.id
            for index, response in enumerate(self.responses, start=1)
            if index not in self.compactions
            and any(
                item.type != "reasoning" and (index not in self.rejected or item.type != "function_call")
                for item in response.output
            )
        ] or [response.id for response in self.responses]
        return ids[-1] if ids else None

    def _mcp_items(self, selected: Callable[[dict], bool]) -> list:
        items = []
        for number, call in enumerate(self.mcp_calls):
            if not selected(call):
                continue
            call_id = mcp_call_id(number, call)
            items.append(
                NeMoGymResponseFunctionToolCall(
                    type="function_call",
                    id=call_id,
                    call_id=call_id,
                    name=mcp_tool_name(call["server"], call["tool"]),
                    arguments=json.dumps(call.get("arguments") or {}),
                    status="completed",
                )
            )
            items.append(
                NeMoGymFunctionCallOutput(type="function_call_output", call_id=call_id, output=call["output"])
            )
        return items


def mcp_call_id(number: int, call: dict) -> str:
    """A call ID for the ``number``-th MCP call, derived from the bash call that made it."""
    return f"{call.get('tool_call_id') or 'mcp'}-mcp-{number}"


def _messages(messages: list[dict]) -> Iterator[tuple[dict, dict | None]]:
    """Each saved message, then the summary attempts after it that mini-SWE billed but that gave no complete summary."""
    for message in messages:
        yield message, None
        for attempt in (message.get("extra") or {}).get("incomplete_compactions", []):
            yield {}, attempt


def project(trajectory: dict | None, mcp_calls: list[dict]) -> Projection:
    """Project saved decisions and observations without inventing timings."""
    model_calls = (((trajectory or {}).get("info") or {}).get("model_stats") or {}).get("api_calls")
    projection = Projection(
        mcp_calls=list(mcp_calls), model_calls=model_calls if isinstance(model_calls, int) else None
    )
    conversation = projection.conversation
    # CompactContext always retains the system and task messages. Its replacement range uses
    # mini-SWE message indices, whereas one Responses API reply can expand to several items here.
    active_start = 2
    message_starts: list[int] = []
    last_request_end = 0
    for message, incomplete in _messages((trajectory or {}).get("messages", [])):
        if incomplete is not None and incomplete["response"] is None:
            projection.refused_compactions.append((len(projection.responses), incomplete["timestamp"]))
            continue
        extra = message.get("extra") or {}
        compaction = incomplete or extra.get("compaction")
        if incomplete is None:
            message_starts.append(len(conversation))
        response = message if message.get("object") == "response" else extra.get("response")
        if compaction is not None or (isinstance(response, dict) and response.get("object") == "response"):
            last_request_end = request_end = len(conversation)
            timestamp = extra.get("timestamp")
            try:
                if compaction is not None:
                    reply = compaction["response"]
                    summary = None if incomplete else reply["content"].strip() or None
                    _, end = compaction["summarized_messages" if incomplete else "replaced_messages"]
                    # A second request ends before the steps it keeps.
                    request_end = message_starts[end] if end < len(message_starts) else request_end
                    response = reply["extra"]["response"]
                    timestamp = reply["extra"].get("timestamp")
                response = dict(response, id=original_response_id(response.get("id", "")))
                validated = NeMoGymResponse.model_validate({k: v for k, v in response.items() if k != "extra"})
            except (AttributeError, KeyError, TypeError, ValueError):
                LOG.exception("Unable to project a malformed mini-SWE model response")
                projection.invalid_response = True
                break
            request = conversation[:2] + conversation[active_start:request_end]
            if compaction is not None:
                request.append({k: v for k, v in compaction["request"].items() if k != "extra"})
            projection.responses.append(validated)
            projection.history.append(
                {"input": request, "timestamp": timestamp if timestamp is not None else validated.created_at}
            )
            if compaction is not None:
                projection.compactions[len(projection.responses)] = summary
                if summary:
                    active_start = request_end
            elif message.get("object") != "response":
                # Format errors are billed, but their output is never replayed.
                projection.rejected.add(len(projection.responses))
            else:
                conversation.extend(response.get("output", []))
                for action in extra.get("actions", []):
                    projection.tools.append(
                        NativeToolCall(tool_call_id=action["tool_call_id"], model_index=len(projection.responses))
                    )
        if message.get("type") == "function_call_output":
            conversation.append({k: v for k, v in message.items() if k != "extra"})
            tool = _find(projection.tools, message.get("call_id"))
            if tool is not None:
                error = extra.get("exception_type")
                tool.output = message.get("output")
                tool.started_at = extra.get("started_at")
                # The command's own end time; artifacts without it keep the observation's save time.
                tool.completed_at = extra.get("completed_at", extra.get("timestamp"))
                tool.duration_ms = extra.get("duration_ms")
                tool.status = (
                    "timeout" if error == "TimeoutExpired" else "failed" if extra.get("returncode") else "completed"
                )
                tool.error_type = error
        elif message.get("role") in {"system", "user", "assistant"}:
            conversation.append({k: v for k, v in message.items() if k != "extra"})
        elif message.get("role") == "exit" and extra.get("exit_status") == "Submitted" and extra.get("tool_call_id"):
            # mini-SWE submits only after the command exited 0 and saves no observation; the runner's exit message
            # carries the command's output and timing. The model never sees that output: the run ends there.
            tool = _find(projection.tools, extra["tool_call_id"])
            if tool is not None:
                tool.output = extra.get("output")
                tool.started_at = extra.get("started_at")
                tool.completed_at = extra.get("completed_at")
                tool.duration_ms = extra.get("duration_ms")
                tool.status = "completed"
                if tool.output is not None:
                    conversation.append(
                        {"type": "function_call_output", "call_id": tool.tool_call_id, "output": tool.output}
                    )
    if len(projection.responses) in projection.rejected:
        # Preserve the final reply instead of a correction prompt that was never sent.
        conversation[last_request_end:] = [item.model_dump() for item in projection.responses[-1].output]
    return projection


def _find(tools: list[NativeToolCall], tool_call_id: object) -> NativeToolCall | None:
    return next((tool for tool in reversed(tools) if tool.tool_call_id == tool_call_id), None)


def observation_records(
    projection: Projection,
    *,
    invocation: AgentInvocation,
    model_server: ModelServerRef,
    sandbox_id: str | None,
    stopped: str | None,
) -> tuple[list, list[ObservationGap]]:
    """Fill ``invocation`` with the projected conversation and model calls; return tool records and gaps.

    ``stopped`` is ``timeout`` or ``cancelled`` when Gym stopped the run, which also ends a tool call mini-SWE had
    started but not saved. An MCP call is part of the bash call that made it, which the model requested, so it is not
    a tool call record of its own; the response carries it for verifiers.
    """
    gaps: list[ObservationGap] = []
    if projection.responses:
        invocation.conversation = _INPUT_ITEMS.validate_python(projection.conversation)
    refs: dict[int, ModelCallRef] = {}
    for index, response in enumerate(projection.responses, start=1):
        if response.id:
            refs[index] = ModelCallRef(model_ref=model_server, response_id=response.id)
            invocation.model_calls.append(refs[index])
        else:
            gaps.append(
                ObservationGap(
                    code="model_call_reference_unavailable",
                    invocation_id=invocation.invocation_id,
                    detail=f"turn:{index}",
                )
            )
    # A refused request has no response to join; it sorts before a repeat that followed the same response.
    compactions = [(before, None, None, refused_at) for before, refused_at in projection.refused_compactions]
    for index, summary in projection.compactions.items():
        compactions.append((index - 1, index, summary, projection.history[index - 1]["timestamp"]))
    records: list[ContextCompactionObservation | ToolCallObservation] = [
        ContextCompactionObservation(
            invocation_id=invocation.invocation_id,
            trigger="automatic",
            outcome="completed" if summary else "failed",
            summary=summary,
            observed_at=observed_at,
            before_model_call=refs.get(before),
            model_calls=[refs[index]] if index in refs else [],
            after_model_call=refs.get((index or before) + 1),
        )
        for before, index, summary, observed_at in sorted(compactions, key=lambda compaction: compaction[0])
    ]
    for tool in projection.tools:
        status, error_type = tool.status, tool.error_type
        if status == "incomplete" and stopped is not None:
            status, error_type = stopped, f"invocation_{stopped}"
        if tool.duration_ms is None:
            gaps.append(
                ObservationGap(
                    code="tool_timing_unavailable", invocation_id=invocation.invocation_id, detail=tool.tool_call_id
                )
            )
        records.append(
            ToolCallObservation(
                invocation_id=invocation.invocation_id,
                tool_call_id=tool.tool_call_id,
                model_call_ref=refs.get(tool.model_index),
                sandbox_id=sandbox_id,
                tool_name="bash",
                started_at=tool.started_at,
                completed_at=tool.completed_at,
                duration_ms=tool.duration_ms,
                timing_source="artifact",
                status=status,
                error_type=error_type,
            )
        )
    return records, gaps
