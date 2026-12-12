# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the author's unmodified reasoning agent over a framed model-call bridge.

External source: https://github.com/zelaix/VS-Bench, MIT, revision
2c3531cdf91d1b620b4a9015126a242eb305a4d0. This bridge invokes the authors'
``agents/prompt_agent.py``, ``models/openai.py`` and game modules directly.
The parent owns model transport and receives every model call over the pipe.
"""

import asyncio
import importlib
import json
import struct
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType

from author_transport import author_model, chat_response, send
from reference_reasoning import GAMES


def receive(stream):
    header = stream.read(4)
    if len(header) != 4:
        raise EOFError("Missing model bridge frame")
    length = struct.unpack("!I", header)[0]
    data = stream.read(length)
    if len(data) != length:
        raise EOFError("Incomplete model bridge frame")
    return json.loads(data)


async def run(author_root, task, incoming, outgoing):
    if task["game"] not in GAMES:
        raise ValueError("Unknown game")
    for name in ("agents", "envs", "models"):
        package = ModuleType(name)
        package.__path__ = [str(author_root / name)]
        sys.modules[name] = package
    sys.path.insert(0, str(author_root))
    from agents.prompt_agent import PromptAgent
    from envs.base_env import BaseEnv
    from models.openai import OpenAIModel

    importlib.import_module("envs." + task["game"])
    environment = object.__new__(BaseEnv._registry[task["game"]])
    calls = 0
    transport_errors = 0

    async def create(**kwargs):
        nonlocal calls, transport_errors
        calls += 1
        send(outgoing, {"type": "model_request", "request": kwargs})
        reply = receive(incoming)
        if reply.get("type") != "model_response":
            transport_errors += 1
            raise RuntimeError("Model bridge did not return a response")
        return chat_response(reply)

    model = author_model(OpenAIModel, task, create)
    agent = object.__new__(PromptAgent)
    agent.env_name = task["game"]
    agent.model = model
    agent.visual_obs = True
    agent.max_errors = task["max_errors"]
    if task.get("track", "reasoning") == "reasoning":
        action, info = await agent.predict(task["dataset_row"], environment.regex_patterns)
        failures = list(info["exception"].values())
        exhausted = action == -99999999 and bool(failures) and failures[-1]["type"] != "ValueError"
        result = {"action": action, "exhausted": exhausted}
    elif task["track"] == "perception":
        response, info = await agent.perception(task["dataset_row"]["prompt"], environment.schema)
        result = {"answer": response, "exhausted": response is None}
    else:
        raise ValueError("Unknown benchmark track")
    return {
        "type": "complete",
        **result,
        "model_calls": calls,
        "transport_errors": transport_errors,
        "exception_types": [item["type"] for item in info["exception"].values()],
    }


if __name__ == "__main__":
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    try:
        with redirect_stdout(sys.stderr):
            task = receive(incoming)
            result = asyncio.run(run(Path(sys.argv[1]).resolve(), task, incoming, outgoing))
        send(outgoing, result)
    except Exception as exc:
        send(outgoing, {"type": "error", "error_type": type(exc).__name__})
        raise SystemExit(1) from None
