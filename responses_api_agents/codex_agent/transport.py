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

"""Bounded rate-limit retries for Codex providers, which disable native 429 retries, and served response identities."""

import asyncio
import json
import socket
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager

from aiohttp import web
from pydantic import JsonValue

from nemo_gym.client import request
from nemo_gym.core import StreamFailureReportReader


# Adapter-chosen memory cap on one SSE event read for the served response's identity, as in the sandbox launcher.
_MAX_SERVED_EVENT_BYTES = 8 * 1024 * 1024
# The terminal events of a Responses stream, with the status each one reports when its response states none.
_TERMINAL_EVENT_STATUS = {
    "response.completed": "completed",
    "response.incomplete": "incomplete",
    "response.failed": "failed",
}


class ServedResponseReader:
    """Read which response a Responses SSE stream served, one event at a time, without changing the stream.

    Keep this reading identical to the sandbox launcher's ``servedResponseReader``. ``result`` gives
    ``{"response_id": ..., "status": ...}`` when every event that names a response names the same id and exactly one
    terminal event ends the stream; otherwise ``None``. Only the current event is held, up to 8 MiB; a larger event
    is skipped, so a stream ended by one names nothing, and ``skipped_oversized_event`` says one was skipped.
    """

    def __init__(self) -> None:
        self._ids: set[str] = set()
        self._statuses: list[str] = []
        self._parts: list[bytes] = []
        self._size = 0
        self._ends_with_newline = False
        self._after_carriage_return = False
        self._skipping = False
        self.skipped_oversized_event = False

    def feed(self, chunk: bytes) -> None:
        # A CRLF split across chunks: its CR already ended the line.
        if self._after_carriage_return and chunk.startswith(b"\n"):
            chunk = chunk[1:]
        if chunk:
            self._after_carriage_return = chunk.endswith(b"\r")
        text = chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        start = 0
        ended = False
        if self._ends_with_newline and text.startswith(b"\n"):
            self._finish(b"")
            start = 1
            ended = True
        while (end := text.find(b"\n\n", start)) != -1:
            self._finish(text[start:end])
            start = end + 2
            ended = True
        rest = text[start:]
        if ended:
            self._ends_with_newline = False
        if not rest:
            return
        self._ends_with_newline = rest.endswith(b"\n")
        if self._skipping:
            return
        self._parts.append(rest)
        self._size += len(rest)
        if self._size > _MAX_SERVED_EVENT_BYTES:
            self._parts = []
            self._size = 0
            self._skipping = True
            self.skipped_oversized_event = True

    def _finish(self, tail: bytes) -> None:
        frame = b"".join(self._parts) + tail
        self._parts = []
        self._size = 0
        oversized = self._skipping or len(frame) > _MAX_SERVED_EVENT_BYTES
        self._skipping = False
        if oversized:
            self.skipped_oversized_event = True
        else:
            self._read(frame)

    def _read(self, frame: bytes) -> None:
        data = b"\n".join(line[5:].lstrip(b" ") for line in frame.split(b"\n") if line.startswith(b"data:"))
        try:
            event = json.loads(data)
        except (ValueError, RecursionError):
            return
        response = event.get("response") if isinstance(event, dict) else None
        if not isinstance(response, dict):
            return
        if isinstance(response.get("id"), str) and response["id"]:
            self._ids.add(response["id"])
        if event.get("type") in _TERMINAL_EVENT_STATUS:
            status = response.get("status")
            self._statuses.append(status if isinstance(status, str) else _TERMINAL_EVENT_STATUS[event["type"]])

    def result(self) -> dict[str, str] | None:
        if len(self._ids) != 1 or len(self._statuses) != 1:
            return None
        return {"response_id": next(iter(self._ids)), "status": self._statuses[0]}


def served_terminal_response_id(attempts: Sequence[Mapping[str, JsonValue]], invocation_id: str) -> str | None:
    """The served response id of the root thread's last model call, or ``None`` when the attempts name none.

    ``attempts`` are the forwarder's records in request order (the sandbox launcher's ``model_attempts.jsonl``).
    Only a ``turn`` request of the root thread whose stream completed and named one completed or incomplete
    response counts. A compaction request is skipped: after a compaction the scored call is the root thread's last
    call after the summary. A child thread's calls are skipped too, since they belong to another chain. A root
    ``turn`` call whose stream named nothing because an event was too large to read ends the search with ``None``:
    that event may have named the scored call, so an earlier call would be the wrong one.
    """
    for attempt in reversed(attempts):
        if not (
            attempt.get("status") == 200
            and not attempt.get("transport_error")
            and attempt.get("invocation_id") == invocation_id
            and attempt.get("request_kind") == "turn"
        ):
            continue
        served = attempt.get("served_response")
        if (
            isinstance(served, Mapping)
            and served.get("status") in ("completed", "incomplete")
            and isinstance(served.get("response_id"), str)
            and served["response_id"]
        ):
            return served["response_id"]
        if attempt.get("served_event_oversized") is True:
            return None
    return None


def _request_kind(body: bytes) -> str | None:
    # Keep this reading identical to the sandbox launcher's requestKind.
    try:
        payload = json.loads(body)
        metadata = payload.get("client_metadata") if isinstance(payload, dict) else None
        turn = metadata.get("x-codex-turn-metadata") if isinstance(metadata, dict) else None
        kind = json.loads(turn).get("request_kind") if isinstance(turn, str) else None
    except (ValueError, AttributeError, RecursionError):
        return None
    return kind if isinstance(kind, str) else None


def _invocation_for_request(body: bytes, invocation_id: str) -> str:
    # Keep this mapping identical to the sandbox launcher's invocationForRequest.
    try:
        payload = json.loads(body)
        metadata = payload.get("client_metadata") if isinstance(payload, dict) else None
        if not isinstance(metadata, dict):
            return f"{invocation_id}.unattributed"
        thread, session = metadata.get("thread_id"), metadata.get("session_id")
        if not isinstance(thread, str) or not thread or not isinstance(session, str) or not session:
            return f"{invocation_id}.unattributed"
        return invocation_id if thread == session else f"{invocation_id}.{thread}"
    except ValueError:
        return f"{invocation_id}.unattributed"


@asynccontextmanager
async def rate_limit_proxy(
    base_url: str,
    invocation_id: str,
    *,
    max_retries: int = 2,
    attempts: list[dict[str, JsonValue]] | None = None,
) -> AsyncIterator[str]:
    """Forward Responses requests, retaining every attempt at the Gym capture endpoint.

    ``attempts``, when given, receives one record per relayed response in the sandbox launcher's attempt form:
    its HTTP status, the request's invocation ID and Codex request kind, and the response its stream served, or
    ``served_event_oversized`` when it named none and an event was too large to read.
    """

    async def forward(incoming: web.Request) -> web.StreamResponse:
        body = await incoming.read()
        headers = {
            k: v
            for k, v in incoming.headers.items()
            if k.lower() not in {"host", "content-length", "connection", "x-session-id"}
        }
        headers["x-session-id"] = _invocation_for_request(body, invocation_id)
        kind = _request_kind(body)
        for attempt in range(max_retries + 1):
            upstream = await request("POST", f"{base_url}/responses", data=body, headers=headers)
            try:
                if upstream.status == 429 and attempt < max_retries:
                    await upstream.read()
                    try:
                        delay = float(upstream.headers.get("Retry-After", 2**attempt))
                    except ValueError:
                        delay = 2**attempt
                    await asyncio.sleep(min(max(delay, 0), 30))
                    continue
                response = web.StreamResponse(
                    status=upstream.status,
                    headers={
                        k: v
                        for k, v in upstream.headers.items()
                        if k.lower() not in {"content-length", "transfer-encoding", "connection", "content-encoding"}
                    },
                )
                await response.prepare(incoming)
                # The model's report rides the stream's terminal event when its headers went out first.
                reader = StreamFailureReportReader()
                served = ServedResponseReader() if upstream.status == 200 else None
                try:
                    async for chunk in upstream.content.iter_any():
                        reader.feed(chunk)
                        await response.write(chunk)
                        # Only an event Codex was sent can name the call Codex used.
                        if served is not None:
                            served.feed(chunk)
                    await response.write_eof()
                finally:
                    # A disconnect mid-stream still keeps what the stream reported so far.
                    reader.observe()
                    # Codex hangs up once it reads the terminal event, so a later write can fail: record the attempt.
                    if attempts is not None:
                        record: dict[str, JsonValue] = {
                            "status": upstream.status,
                            "invocation_id": headers["x-session-id"],
                        }
                        if kind is not None:
                            record["request_kind"] = kind
                        served_response = served.result() if served is not None else None
                        if served_response is not None:
                            record["served_response"] = served_response
                        elif served is not None and served.skipped_oversized_event:
                            record["served_event_oversized"] = True
                        attempts.append(record)
                return response
            finally:
                upstream.release()
        raise AssertionError("retry loop exhausted without returning a response")

    app = web.Application(client_max_size=128 * 1024 * 1024)
    app.router.add_post("/responses", forward)
    runner = web.AppRunner(app, shutdown_timeout=1)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        await runner.setup()
        try:
            await web.SockSite(runner, sock).start()
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            await runner.cleanup()
