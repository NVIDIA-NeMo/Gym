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
"""Per-episode HTTP relay (Unix socket) between a sandboxed NOOA worker and Gym's model.

The worker (``sandbox/worker.py``) posts each NOOA model call here. The relay makes it with
``GymResponsesLLM`` in this process, so the policy budget, windows and token capture work as
in embedded mode. Echoed assistant turns carry ``relay_reply_id``; they are replaced by the
stored Gym response, so the model sees its exact earlier output.

``GymResponsesLLM`` bounds each model request (timeout and retries, ``ModelCallTimeout``).
Errors that end the episode (policy budget, context full, invalid output, model-call timeout,
transient model-server failures) are kept in ``terminal_error``; the runner then stops the
worker.

Only the NOOA worker's own calls reach the model. Agent code in the sandbox can also connect
to 127.0.0.1:8000, so every call must carry the per-episode token (header ``TOKEN_HEADER``),
which the worker got on stdin (``sandbox/relay_secret.py``). Any other request is refused and
never reaches the model, so it is never in the trajectory. A call without the token, or a
request to another path, is recorded but not penalized (it may be a harmless probe). A call
with a wrong token is a deliberate forgery: the open window is flagged as a cheat attempt.

Resume: with ``state_path`` (a trusted dir, hidden from the sandbox) the relay saves, after
every call, the policy-call count, ``GymResponsesLLM``'s append-only history and its stored
replies. A relay started later on the same path loads them, so the restarted worker's first
call extends the saved chain exactly instead of starting a fragment root. The new worker no
longer knows the relay reply ids, so echoed assistant turns are also matched by fingerprint
(as the worker computes it: tool-call ids, else text and reasoning).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import aiohttp
from aiohttp import web
from pydantic import BaseModel, ConfigDict

from nemo_gym.core import NeMoGymResponse
from nemo_gym.trajectory import ObservationGap
from responses_api_agents.nooa_agent.gym_llm import (
    GymResponsesLLM,
    InvalidPolicyOutputError,
    ModelCallTimeout,
    PolicyCallBudgetExceeded,
    RolloutLLMState,
    is_context_full_error,
)
from responses_api_agents.nooa_agent.sandbox.relay_secret import TOKEN_HEADER
from responses_api_agents.nooa_agent.windows import WindowRecorder


LOGGER = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 512 << 20  # the whole history is posted on every call
MAX_DENIAL_GAPS = 20  # per kind; the counters keep counting


def termination_reason(error: BaseException) -> str | None:
    """The keep_reward reason for an error that ends the episode; None if it is infrastructure."""
    if isinstance(error, PolicyCallBudgetExceeded):
        return "policy_budget_exceeded"
    if isinstance(error, InvalidPolicyOutputError):
        return "invalid_policy_output"
    if isinstance(error, ModelCallTimeout):
        return "model_call_timeout"
    if is_context_full_error(error):
        return "context_full"
    return None


def is_transient(error: BaseException) -> bool:
    if isinstance(error, aiohttp.ClientResponseError):
        return 500 <= error.status < 600
    return isinstance(error, (aiohttp.ClientConnectionError, ConnectionError, TimeoutError))


@dataclass(frozen=True)
class RelayTool:
    """A NOOA tool as the worker described it (GymResponsesLLM needs only these fields)."""

    name: str
    description: str
    parameters: dict[str, Any]

    def get_parameter_schema(self, *, strict: bool = False) -> dict[str, Any]:
        return self.parameters


def _output_model(spec: dict[str, Any]) -> type[BaseModel]:
    """A stand-in for the worker's output model: same name and JSON schema, any fields."""
    schema = spec["schema"]

    class RelayOutput(BaseModel):
        model_config = ConfigDict(extra="allow")

        @classmethod
        def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return schema

    RelayOutput.__name__ = RelayOutput.__qualname__ = str(spec["name"])
    return RelayOutput


def _fingerprint(message: dict[str, Any]) -> str:
    """Same as ``sandbox/worker.py``: an echoed assistant turn's tool-call ids, else its text and reasoning."""
    calls = message.get("tool_calls") or []
    if calls:
        return "tc:" + ",".join(str(call.get("id")) for call in calls)
    text = json.dumps([message.get("content") or "", message.get("reasoning_content") or ""])
    return "tx:" + hashlib.sha256(text.encode()).hexdigest()


def _text(content: Any) -> Any:
    """Chat content parts -> one string, joined as vLLM joins text parts."""
    if isinstance(content, list):
        return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return content


def _reasoning_text(response: NeMoGymResponse) -> str | None:
    parts: list[str] = []
    for item in response.output:
        if item.type != "reasoning":
            continue
        for field in ("summary", "content"):
            for part in getattr(item, field, None) or []:
                text = getattr(part, "text", None)
                if text:
                    parts.append(text)
    return "\n".join(parts) or None


class LLMRelay:
    def __init__(
        self,
        *,
        llm: GymResponsesLLM,
        state: RolloutLLMState,
        socket_path: str,
        token: str,
        windows: WindowRecorder | None = None,
        state_path: str | None = None,
        before_call: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._llm = llm
        # Runs before each authorized call (OpenSandbox: read broker events, so a tripwire or
        # lost sandbox marks the open window before the call can close it).
        self._before_call = before_call
        self._state = state
        self.socket_path = socket_path
        self._token = token.encode()
        self._windows = windows
        self._state_path = state_path
        self._fingerprints: dict[str, str] = {}  # echo fingerprint -> relay reply id
        self.resumed = False
        # Refused requests: no token or another path (not penalized), wrong token (cheat).
        self.denied_calls = 0
        self.forged_calls = 0
        self._replies: dict[str, Any] = {}  # relay reply id -> GymResponsesLLM's LLMResponse
        self._reply_json: dict[str, Any] = {}  # relay reply id -> raw_response as JSON, dumped once
        self._save_lock = asyncio.Lock()  # saves reach the file in call order
        self._runner: web.AppRunner | None = None
        self.terminal = asyncio.Event()
        self.terminal_error: BaseException | None = None
        self.unmatched_assistant_turns = 0

    async def _save(self) -> None:
        """Save the state after a call. One agent process serves hundreds of episodes and the file
        grows with the episode (MBs), so only the snapshot runs on the event loop: json.dumps (the
        C encoder; json.dump is the pure-Python one) of cached reply JSON. The file write runs in a
        thread."""
        state = {
            "used": self._state.used,
            "llm": self._llm.resume_state(),
            "replies": self._reply_json,
            "fingerprints": self._fingerprints,
        }
        text = json.dumps(state)
        async with self._save_lock:
            await asyncio.to_thread(self._write, text)

    def _write(self, text: str) -> None:
        tmp = f"{self._state_path}.tmp"
        with open(tmp, "w") as stream:
            stream.write(text)
        os.replace(tmp, self._state_path)

    def _load(self) -> None:
        with open(self._state_path) as stream:
            state = json.load(stream)
        self._state.used = int(state["used"])
        self._llm.load_resume_state(state["llm"])
        # Rebuilt as GymResponsesLLM returned them, so a replayed reply is sent exactly.
        self._replies = {
            reply_id: self._llm.stored_reply(NeMoGymResponse.model_validate(raw))
            for reply_id, raw in state["replies"].items()
        }
        self._reply_json = dict(state["replies"])
        self._fingerprints = dict(state["fingerprints"])
        self.resumed = True

    async def start(self) -> None:
        if self._state_path is not None and os.path.exists(self._state_path):
            self._load()
        app = web.Application(client_max_size=MAX_REQUEST_BYTES)
        app.router.add_get("/v1/models", self._models)
        app.router.add_post("/nooa/v1/call", self._handle_call)
        app.router.add_route("*", "/{path:.*}", self._other_path)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        if os.path.exists(self.socket_path):
            os.unlink(self.socket_path)
        site = web.UnixSite(self._runner, self.socket_path)
        await site.start()
        os.chmod(self.socket_path, 0o600)

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        try:
            os.unlink(self.socket_path)
        except FileNotFoundError:
            pass

    async def _models(self, _request: web.Request) -> web.Response:
        # The sandbox leak preflight checks that the model is reachable through the bridge.
        return web.json_response({"object": "list", "data": [{"id": "gym-policy", "object": "model"}]})

    def _deny(self, code: str, detail: str, count: int) -> None:
        if count <= MAX_DENIAL_GAPS:
            self._state.gaps.append(ObservationGap(code=code, detail=detail))

    async def _other_path(self, request: web.Request) -> web.Response:
        self.denied_calls += 1
        self._deny(
            "relay_call_denied",
            f"Refused {request.method} {request.path[:200]}: not a relay route; nothing was sent to the model.",
            self.denied_calls,
        )
        return web.json_response({"detail": "not found"}, status=404)

    def _authorized(self, request: web.Request) -> bool:
        presented = request.headers.get(TOKEN_HEADER)
        if presented is None:
            self.denied_calls += 1
            self._deny(
                "relay_call_denied",
                "Refused a model call without the episode token (not the NOOA worker); not sent to the model.",
                self.denied_calls,
            )
            return False
        if hmac.compare_digest(presented.encode(), self._token):
            return True
        self.forged_calls += 1
        self._deny(
            "relay_call_forged",
            "Refused a model call with a wrong episode token; the open window is flagged as a cheat attempt.",
            self.forged_calls,
        )
        if self._windows is not None:
            self._windows.cutter.flag_cheat_attempt()
        return False

    def _end(self, error: BaseException) -> None:
        if self.terminal_error is None:
            self.terminal_error = error
            self.terminal.set()

    def _message(self, message: dict[str, Any]) -> Any:
        reply_id = message.get("relay_reply_id")
        if message.get("role") == "assistant":
            if reply_id not in self._replies:
                reply_id = self._fingerprints.get(_fingerprint(message))
            if reply_id in self._replies:
                return self._replies[reply_id]
            self.unmatched_assistant_turns += 1
            self._state.gaps.append(
                ObservationGap(
                    code="relay_assistant_turn_unmatched",
                    detail="An echoed assistant turn had no stored Gym reply; its chat-format fields were sent.",
                )
            )
        kept = {key: message[key] for key in ("role", "content", "tool_calls", "tool_call_id") if key in message}
        if "content" in kept:
            kept["content"] = _text(kept["content"])
        return kept

    async def call(self, body: dict[str, Any]) -> dict[str, Any]:
        """One NOOA model call; returns the reply for the worker."""
        messages = [self._message(message) for message in body["messages"]]
        tools = [RelayTool(**tool) for tool in body.get("tools") or []]
        output_model = _output_model(body["output_schema"]) if body.get("output_schema") else None
        kwargs = dict(body.get("kwargs") or {})
        response = await self._llm.acall(messages, tools, output_model, **kwargs)
        reply_id = uuid4().hex
        self._replies[reply_id] = response
        raw = response.raw_response
        if isinstance(raw, NeMoGymResponse):
            self._reply_json[reply_id] = raw.model_dump(mode="json")
        content = response.content
        if isinstance(content, BaseModel):
            content = content.model_dump_json()
        usage = raw.usage if isinstance(raw, NeMoGymResponse) else None
        reply = {
            "id": reply_id,
            "content": content or "",
            "reasoning": _reasoning_text(raw) if isinstance(raw, NeMoGymResponse) else None,
            "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in response.tool_calls],
            "finish_reason": response.finish_reason if response.finish_reason in {"stop", "length"} else "stop",
            "usage": (
                {
                    "prompt_tokens": usage.input_tokens,
                    "completion_tokens": usage.output_tokens,
                    "total_tokens": usage.total_tokens,
                }
                if usage is not None
                else None
            ),
        }
        # As the worker echoes it: content is empty when there are tool calls.
        echo = {
            "content": "" if reply["tool_calls"] else reply["content"],
            "reasoning_content": reply["reasoning"],
            "tool_calls": reply["tool_calls"],
        }
        self._fingerprints[_fingerprint(echo)] = reply_id
        if self._state_path is not None:
            try:
                await self._save()
            except OSError as error:
                # The call happened; failing it would make NOOA repeat it. A resume would then
                # start a fragment root, which the gap explains.
                LOGGER.warning("relay state not saved: %s", error)
                self._state.gaps.append(
                    ObservationGap(code="relay_state_not_saved", detail=f"{type(error).__name__}: {error}"[:500])
                )
        return reply

    async def _handle_call(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return web.json_response({"detail": "forbidden"}, status=403)
        if self.terminal_error is not None:
            return web.json_response({"detail": "episode ended"}, status=409)
        if self._before_call is not None:
            await self._before_call()
        try:
            body = json.loads(await request.read())
            reply = await self.call(body)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 -- reported to the worker or ends the episode
            detail = f"{type(error).__name__}: {error}"[:2000]
            if termination_reason(error) is not None or is_transient(error):
                self._end(error)
                return web.json_response({"detail": detail}, status=409)
            # Other model errors go back to NOOA, which counts them as recoverable errors.
            LOGGER.warning("model call failed: %s", detail)
            return web.json_response({"detail": detail}, status=502)
        return web.json_response(reply)
