# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A fake inference engine that returns token ids, behind Gym's real vLLM model server.

The conformance probe scripts the model's replies. Here it answers chat-completions requests the
way a vLLM engine does for training, with one token per message, so that a prompt extends the
previous prompt plus the previous generation only when the harness echoes its history exactly.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import socket
from dataclasses import dataclass, field

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from scripts.harness_conformance.nooa_thin import AtomProbe
from scripts.harness_conformance.probes import Probe


def _token(*parts: object) -> int:
    text = json.dumps(parts, sort_keys=True, default=str)
    return int(hashlib.sha256(text.encode()).hexdigest()[:7], 16)


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return "" if content is None else str(content)


def _args(raw: object) -> str:
    try:
        return json.dumps(json.loads(raw) if isinstance(raw, str) else raw, sort_keys=True)
    except ValueError:
        return str(raw)


def message_token(message: dict) -> int:
    """One token for one chat message: its role, text and tool calls (never ids)."""
    calls = [
        (call.get("function", {}).get("name"), _args(call.get("function", {}).get("arguments")))
        for call in message.get("tool_calls") or []
    ]
    return _token(message.get("role"), _text(message.get("content")), calls)


def prompt_tokens(body: dict) -> list[int]:
    tools = [tool.get("function", tool).get("name") for tool in body.get("tools") or []]
    return [_token("tools", tools)] + [message_token(m) for m in body.get("messages") or []]


class _EngineMixin:
    """Serve the probe's scripted replies as an engine, and put Gym's vLLM model server in front."""

    engine_requests: list
    engine_server: uvicorn.Server | None

    def _observe_tool_results(self, body: dict) -> None:
        if "messages" in body and "input" not in body:
            body = {**body, "input": _as_responses_input(body["messages"])}
        super()._observe_tool_results(body)

    async def engine(self, request: Request) -> JSONResponse:
        body = await request.json()
        response = await self.model(request)
        payload = json.loads(response.body)
        if response.status_code == 200 and "choices" in payload:
            message = payload["choices"][0]["message"]
            prompt = prompt_tokens(body)
            generation = [message_token(message)]
            message["prompt_token_ids"] = prompt
            message["generation_token_ids"] = generation
            message["generation_log_probs"] = [-0.5] * len(generation)
            self.engine_requests.append(
                {
                    "n_messages": len(body.get("messages") or []),
                    "prompt": prompt,
                    "generation": generation,
                    "roles": [m.get("role") for m in body.get("messages") or []],
                    "stream": bool(body.get("stream")),
                }
            )
        return JSONResponse(payload, status_code=response.status_code, headers={"Retry-After": "0"})

    def model_app(self, *, assistant_message_header: bytes | None = None) -> FastAPI:
        from nemo_gym.client import setup_server_client
        from responses_api_models.vllm_model.app import VLLMModel, VLLMModelConfig

        engine = FastAPI()
        engine.post("/v1/chat/completions", response_model=None)(self.engine)

        @engine.post("/tokenize")
        @engine.post("/v1/tokenize")
        async def tokenize(request: Request) -> dict:
            body = await request.json()
            tokens = prompt_tokens(body)
            return {"tokens": tokens, "count": len(tokens)}

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.engine_server = uvicorn.Server(uvicorn.Config(engine, log_level="warning"))
        self.engine_server.capture_signals = _no_signals  # type: ignore[method-assign]
        self.engine_task = asyncio.get_running_loop().create_task(self.engine_server.serve(sockets=[sock]))
        server = VLLMModel(
            config=VLLMModelConfig(
                host="127.0.0.1",
                port=0,
                entrypoint="app.py",
                name="policy_model",
                base_url=f"http://127.0.0.1:{sock.getsockname()[1]}/v1",
                api_key="none",
                model="conformance-model",
                return_token_id_information=True,
                uses_reasoning_parser=True,
            ),
            server_client=setup_server_client(),
        )
        return server.setup_webserver()


def _no_signals():
    from contextlib import nullcontext

    return nullcontext()


def _as_responses_input(messages: list) -> list:
    items = []
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            if _text(message.get("content")):
                items.append({"role": "assistant", "content": _text(message.get("content"))})
            for call in message.get("tool_calls") or []:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.get("id"),
                        "id": call.get("id"),
                        "name": call["function"]["name"],
                        "arguments": call["function"].get("arguments"),
                    }
                )
        elif role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id"),
                    "output": _text(message.get("content")),
                }
            )
        else:
            items.append({"role": role, "content": _text(message.get("content"))})
    return items


@dataclass
class TokenShellProbe(_EngineMixin, Probe):
    engine_requests: list = field(default_factory=list, init=False)
    engine_server: uvicorn.Server | None = field(default=None, init=False)


@dataclass
class TokenAtomProbe(_EngineMixin, AtomProbe):
    engine_requests: list = field(default_factory=list, init=False)
    engine_server: uvicorn.Server | None = field(default=None, init=False)
