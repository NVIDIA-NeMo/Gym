# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipe messages and model construction shared with the Python 3.10 author workers.

The model is supplied by https://github.com/zelaix/VS-Bench (MIT), revision
2c3531cdf91d1b620b4a9015126a242eb305a4d0. This module has no Gym dependencies.
"""

import asyncio
import json
import os
import struct
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO


async def read_frame(reader: asyncio.StreamReader) -> dict:
    """Read one complete JSON frame from an asynchronous pipe."""
    length = struct.unpack("!I", await reader.readexactly(4))[0]
    return json.loads(await reader.readexactly(length))


async def write_frame(writer: asyncio.StreamWriter, value: dict) -> None:
    """Write one frame without allowing nonfinite JSON numbers."""
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
    writer.write(struct.pack("!I", len(payload)) + payload)
    await writer.drain()


def send(stream: BinaryIO, value: dict) -> None:
    """Flush a frame from an author worker's synchronous output pipe."""
    data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
    stream.write(struct.pack("!I", len(data)) + data)
    stream.flush()


def chat_response(reply: dict) -> SimpleNamespace:
    """Present the author's expected chat shape, including explicitly unknown usage."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(finish_reason=reply["finish_reason"], message=SimpleNamespace(content=reply["content"]))
        ],
        usage=SimpleNamespace(
            prompt_tokens=reply.get("prompt_tokens"), completion_tokens=reply.get("completion_tokens")
        ),
    )


def author_model(model_class: type, task: dict, create: Callable) -> object:
    """Configure the author's model with the bridge client and unchanged retry budgets."""
    model = object.__new__(model_class)
    model.name = "vs-bench-gym-policy"
    model.version = "policy_model"
    model.reasoning_model = task["reasoning_model"]
    model.stream = False
    model.temperature = task["temperature"]
    model.response_tokens = 8192
    model.reasoning_tokens = 16000
    model.max_response_tokens = task["max_response_tokens"]
    model.max_reasoning_tokens = task["max_reasoning_tokens"]
    model.input_price_per_1M_tokens = 0.0
    model.output_price_per_1M_tokens = 0.0
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return model


def model_request(payload: dict, author_call: dict) -> dict:
    """Keep row overrides while using the author's prompts and per-attempt budget."""
    messages = []
    for message in author_call["messages"]:
        parts = []
        for item in message["content"]:
            if item["type"] == "text":
                parts.append({"type": "input_text", "text": item["text"]})
            elif item["type"] == "image_url":
                image = item["image_url"]
                parts.append({"type": "input_image", "image_url": image["url"], "detail": image["detail"]})
            else:
                raise ValueError("Unexpected author prompt content")
        messages.append({"role": message["role"], "content": parts})
    return {
        **payload,
        "input": messages,
        "temperature": payload.get("temperature", author_call["temperature"]),
        "max_output_tokens": min(author_call["max_completion_tokens"], payload.get("max_output_tokens", float("inf"))),
    }


@asynccontextmanager
async def author_process(*, python: str, root: str, worker: str) -> AsyncIterator[asyncio.subprocess.Process]:
    """Run one isolated author interpreter and reap it on every exit path."""
    process = await asyncio.create_subprocess_exec(
        python,
        str(Path(__file__).with_name(worker)),
        root,
        cwd=root,
        env={
            "PATH": os.defpath,
            "PYGAME_HIDE_SUPPORT_PROMPT": "1",
            "MPLBACKEND": "Agg",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        },
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        yield process
    finally:
        if process.returncode is None:
            process.kill()
            await process.communicate()
