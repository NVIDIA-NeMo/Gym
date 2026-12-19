# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A local OpenAI-compatible model endpoint with canned answers, for tests and stub runs of the Inspect server.

An answer depends only on the request's user text, so the same prompt gets the same answer whichever path sent it:
a worker, Gym's Model Server, or plain ``inspect eval``. That is what makes scores comparable across paths.

Run it on its own for an end-to-end stub run::

    python environment_servers/inspect/tests/stub_model_server.py --port 8765

``POST /__config`` sets ``fault`` (see ``FAULTS``), ``fault_model`` (only requests whose model contains it fail) and
``latency``; ``fault_text`` on the object narrows the fault to requests whose user text contains it; ``GET /__dump`` returns the recorded requests and ``GET /__dump?reset=1`` also clears them.
"""

import argparse
import asyncio
import hashlib
import json
import re
import threading
import time
from typing import Any

from aiohttp import web


# fault -> (HTTP status, error type, error code, message), in the OpenAI error shape.
FAULTS: dict[str, tuple[int, str, str | None, str]] = {
    "401": (401, "invalid_request_error", "invalid_api_key", "Incorrect API key provided."),
    # Some endpoints refuse an unknown model id with a 403 and no body at all.
    "403empty": (403, "", None, ""),
    "429": (429, "rate_limit_error", "rate_limit_exceeded", "stub: rate limited"),
    "500": (500, "server_error", None, "stub: server error"),
    "503": (503, "server_error", None, "stub: overloaded"),
    "400ctx": (
        400,
        "invalid_request_error",
        "context_length_exceeded",
        "This model's maximum context length is 8192 tokens. However, your messages resulted in 9001 tokens. "
        "Please reduce the length of the messages.",
    ),
}


# A grading prompt that holds this text gets a reply with no grade for about one prompt in three.
UNREADABLE_AT_TIMES = "no grade at times"


def user_text(body: dict[str, Any]) -> str:
    """The user-authored text of a Chat Completions or Responses request."""
    parts: list[str] = []
    items = body.get("messages") or body.get("input") or []
    if isinstance(items, str):
        return items
    for item in items:
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        content = item.get("content")
        if isinstance(content, str):
            parts.append(content)
        else:
            parts.extend(part.get("text", "") for part in content or [] if isinstance(part, dict))
    return "\n".join(parts)


def canned_answer(text: str, salt: str = "") -> str:
    """The reply to a prompt: a rubric verdict, a grade, a multiple-choice letter, or a short free-text answer.

    ``salt`` gives another set of answers to the same prompts, as a second run of a model would.
    """
    if UNREADABLE_AT_TIMES in text:
        # Inspect's grading prompt marks its sections with a random token per call; without it the same submission
        # gets the same reply in every run, so a run by Inspect alone can be compared with one through the server.
        text = re.sub(r"\([0-9a-f]{8}\)", "", text)
    digest = hashlib.sha256((salt + text).encode("utf-8")).hexdigest()
    pick = int(digest[:8], 16)
    if "criteria_met" in text:
        return "```json\n" + json.dumps({"explanation": "canned", "criteria_met": pick % 3 != 0}) + "\n```"
    if UNREADABLE_AT_TIMES in text and pick % 3 == 0:
        # A judge's reply that holds no grade.
        return "I cannot decide."
    if "GRADE:" in text:
        return f"Reasoning: canned.\nGRADE: {'C' if pick % 3 else 'I'}"
    if "ANSWER: $LETTER" in text or "ANSWER: LETTER" in text:
        return f"ANSWER: {'ABC'[pick % 3]}"
    return f"{'output' if pick % 4 else 'nope'} tok-{digest[:12]}"


def first_tool_call(body: dict[str, Any]) -> dict[str, Any] | None:
    """A call of the request's first tool, until the conversation holds a tool result; then the model answers."""
    tools = body.get("tools") or []
    messages = body.get("messages") or []
    if not tools or any(isinstance(item, dict) and item.get("role") == "tool" for item in messages):
        return None
    function = tools[0]["function"]
    properties = (function.get("parameters") or {}).get("properties") or {}
    arguments = {
        name: 2 if spec.get("type") in ("integer", "number") else "canned" for name, spec in properties.items()
    }
    return {
        "id": "call_stub_1",
        "type": "function",
        "function": {"name": function["name"], "arguments": json.dumps(arguments)},
    }


class StubModelServer:
    """The endpoint and what it saw. ``start()`` serves it on a background thread; ``stop()`` ends it."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.fault: str | None = None
        self.fault_model = ""
        self.fault_text = ""
        self.latency = 0.0
        self.salt = ""
        # A request whose user text contains ``slow_text`` waits ``slow_seconds`` before it is answered.
        self.slow_text = ""
        self.slow_seconds = 0.0
        self.port = 0
        self._count = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._runner: web.AppRunner | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_get("/__dump", self._dump)
        app.router.add_post("/__config", self._config)
        app.router.add_post("/{path:.*}", self._model_call)
        return app

    async def _dump(self, request: web.Request) -> web.Response:
        body = {"requests": self.requests}
        if request.query.get("reset"):
            self.requests = []
        return web.json_response(body)

    async def _config(self, request: web.Request) -> web.Response:
        settings = await request.json()
        self.fault = settings.get("fault", self.fault)
        self.fault_model = settings.get("fault_model", self.fault_model)
        self.latency = float(settings.get("latency", self.latency))
        return web.json_response({"ok": True})

    async def _model_call(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        model = str(body.get("model", ""))
        self._count += 1
        request_id = f"stub-{self._count}"
        text = user_text(body)
        fault = self.fault if self.fault and self.fault_model in model and self.fault_text in text else None
        self.requests.append(
            {
                "id": request_id,
                "path": request.path,
                "model": model,
                "session": request.headers.get("x-session-id"),
                "fault": fault,
                "text": text[-200:],
                "keys": sorted(body),
                "time": time.time(),
            }
        )
        if fault == "reset":
            request.transport.abort()
            return web.Response(status=500)
        if self.latency:
            await asyncio.sleep(self.latency)
        if self.slow_text and self.slow_text in text:
            await asyncio.sleep(self.slow_seconds)
        headers = {"x-request-id": request_id}
        if fault in FAULTS:
            status, kind, code, message = FAULTS[fault]
            if not message:
                return web.Response(status=status, headers=headers)
            error = {"message": message, "type": kind, "param": None, "code": code}
            return web.json_response({"error": error}, status=status, headers=headers)
        answer = canned_answer(text, self.salt)
        tool_call = first_tool_call(body) if request.path.endswith("/chat/completions") else None
        if request.path.endswith("/responses"):
            reply: dict[str, Any] = {
                "id": f"resp_{request_id}",
                "object": "response",
                "created_at": int(time.time()),
                "status": "completed",
                "model": model,
                "output": [
                    {
                        "type": "message",
                        "id": f"msg_{request_id}",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": answer, "annotations": []}],
                    }
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
                "usage": {
                    "input_tokens": 5,
                    "output_tokens": 3,
                    "total_tokens": 8,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
            }
        elif request.path.endswith("/chat/completions"):
            reply = {
                "id": request_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls" if tool_call else "stop",
                        "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]}
                        if tool_call
                        else {"role": "assistant", "content": answer},
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            }
        else:
            error = {"message": "stub: no such route", "type": "invalid_request_error"}
            return web.json_response({"error": error}, status=404, headers=headers)
        return web.json_response(reply, headers=headers)

    def start(self, port: int = 0) -> "StubModelServer":
        started = threading.Event()

        def serve() -> None:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._runner = web.AppRunner(self.app())
            self._loop.run_until_complete(self._runner.setup())
            site = web.TCPSite(self._runner, "127.0.0.1", port)
            self._loop.run_until_complete(site.start())
            self.port = self._runner.addresses[0][1]
            started.set()
            self._loop.run_forever()
            self._loop.run_until_complete(self._runner.cleanup())

        self._thread = threading.Thread(target=serve, daemon=True)
        self._thread.start()
        started.wait(10)
        return self

    def stop(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    arguments = parser.parse_args()
    web.run_app(StubModelServer().app(), host="127.0.0.1", port=arguments.port, print=None)
