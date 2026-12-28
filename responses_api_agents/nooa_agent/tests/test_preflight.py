# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pre-flight: every request the NOOA harness puts on the wire must survive Gym's model servers.

A chat-backed policy server (``vllm_model`` without Responses passthrough) downconverts each
Responses request to Chat Completions and refuses fields it cannot represent. Catching that
here costs seconds; catching it in a cluster canary costs a 35-minute cycle (it did, twice:
``prompt_cache_options`` and ``truncation``).
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.models import ChatCompletionsConverter as ResponsesConverter


nooa_gym = pytest.importorskip("nooa_bench.gym", reason="NOOA harness not installed in this venv")
nooa_harness = pytest.importorskip("nooa_bench.harness", reason="this NOOA has no harness protocol")


def _call(name: str, **arguments) -> dict:
    return {"type": "function_call", "name": name, "arguments": json.dumps(arguments)}


def _message(text: str) -> dict:
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


SHELL_SCRIPT = [[_call("shell", command="echo hi")], [_message("DONE")]]

# Atom: a reasoning item plus a python_cell, then the cell that ends the task. The second request
# therefore replays reasoning, function calls and their outputs: the richest shape Atom produces.
ATOM_SCRIPT = [
    [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Write the file, then verify."}]},
        _call("python_cell", code="from pathlib import Path\nPath('hello.txt').write_text('hello gym')\nprint('ok')"),
    ],
    [
        _call(
            "python_cell",
            code="return_result(TaskResult("
            "solution_description='Created hello.txt', evidence='print ok', how_to_verify='cat hello.txt', "
            "report='hello.txt written'))",
        )
    ],
]


def _policy_app(bodies: list[dict], script: list[list[dict]]) -> FastAPI:
    """Answer request N with script[N], recording every request body."""
    app = FastAPI()
    state = {"n": 0}

    @app.post("/ng-rollout/{rollout_id}/v1/responses")
    async def responses(rollout_id: str, request: Request):
        bodies.append(await request.json())
        state["n"] += 1
        if state["n"] > len(script):
            return JSONResponse(
                {"error": {"message": "script exhausted", "type": "test", "code": "409"}}, status_code=409
            )
        output = []
        for index, item in enumerate(script[state["n"] - 1]):
            item = {"id": f"item_{state['n']}_{index}", "status": "completed", **item}
            if item["type"] == "function_call":
                item.setdefault("call_id", f"call_{state['n']}_{index}")
            output.append(item)
        return JSONResponse(
            {
                "id": f"resp_{state['n']}",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "error": None,
                "incomplete_details": None,
                "model": "gym-policy",
                "output": output,
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            }
        )

    return app


async def _serve(app: FastAPI):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.01)
    return server, task, sock.getsockname()[1]


async def _harness_requests(agent_factory, invoke, script, **episode_kwargs) -> tuple[list[dict], object]:
    bodies: list[dict] = []
    server, task, port = await _serve(_policy_app(bodies, script))
    try:
        episode = await nooa_gym.run_gym_episode(
            agent_factory,
            invoke,
            model_url=f"http://127.0.0.1:{port}/ng-rollout/preflight/v1",
            max_policy_calls=len(script) + 1,
            **episode_kwargs,
        )
    finally:
        server.should_exit = True
        await task
    assert episode.stop_reason == "completed", episode.error
    assert len(bodies) == len(script)
    return bodies, episode


def _downconvert_all(bodies: list[dict]) -> list:
    """Strict mode: what a vllm_model with drop_unrepresentable_request_fields=false does."""
    converter = ResponsesConverter(return_token_id_information=False)
    converted = []
    for body in bodies:
        chat = converter.responses_to_chat_completion_create_params(NeMoGymResponseCreateParamsNonStreaming(**body))
        assert chat.messages, "downconversion produced no chat messages"
        converted.append(chat)
    return converted


def _atom_harness(llm, tmp_path, workdir):
    """AtomHarness as NOOA's worker builds it: the task's set-up, then the run's settings.

    The settings are the benchmark-policy ones an Atom config ships; without them the episode is refused.
    The workspace, the session folder and the receipt path belong to the set-up, not to the settings.
    """
    from nooa_atom.benchmark_policy import POLICY
    from nooa_atom.gym import AtomHarness

    setup = nooa_harness.TaskSetup(
        workdir=str(workdir),
        sessions_dir=str(tmp_path / "sessions"),
        policy_receipt_path=str(tmp_path / "result.json.atom-policy.json"),
    )
    return AtomHarness(
        llm,
        setup,
        turn_method="handle_batch",
        benchmark_policy=POLICY,
        experimental_done_reflection=False,
        benchmark_allow_session_titles=False,
    )


def _roles(chat) -> list[str]:
    return [m["role"] if isinstance(m, dict) else m.role for m in chat.messages]


def test_shell_loop_requests_downconvert_to_chat_completions(tmp_path):
    # A plain agent runs through NOOA's default harness and opens its own shell in the task's workspace.
    shell_harness = nooa_harness.DefaultHarness.for_agent(nooa_gym.ShellAgent)
    bodies, _ = asyncio.run(
        _harness_requests(
            lambda llm, tools: shell_harness(llm, nooa_harness.TaskSetup(workdir=str(tmp_path), tools=tuple(tools))),
            lambda harness: harness.solve("say hi"),
            SHELL_SCRIPT,
        )
    )
    first, second = _downconvert_all(bodies)
    # The second request replays the tool call and its output; both must become chat messages.
    assert "tool" in _roles(second) and "assistant" in _roles(second)


def test_atom_requests_downconvert_to_chat_completions(tmp_path, monkeypatch):
    pytest.importorskip("nooa_atom.gym", reason="nooa-atom not installed in this venv")
    workdir = tmp_path / "task"
    workdir.mkdir()
    monkeypatch.chdir(workdir)  # the worker runs with cwd = task dir; Atom's cells resolve paths against it
    bodies, episode = asyncio.run(
        _harness_requests(
            lambda llm, tools: _atom_harness(llm, tmp_path, workdir),
            lambda harness: harness.solve("Create hello.txt containing 'hello gym', then finish."),
            ATOM_SCRIPT,
            policy_required=True,
            policy_path=tmp_path / "result.json.atom-policy.json",
        )
    )
    converted = _downconvert_all(bodies)
    # Atom's second request replays two python_cell rounds. The policy's reasoning item is not
    # replayed (run_gym_episode default), matching the thick nooa_agent; the strict downconversion
    # below is what a chat-backed vllm_model applies to the shape that does go out.
    types = [item.get("type") or item.get("role") for item in bodies[1]["input"]]
    assert "reasoning" not in types and types.count("function_call") >= 2, types
    assert "tool" in _roles(converted[1]) and "assistant" in _roles(converted[1])
    assert (workdir / "hello.txt").read_text() == "hello gym"
    # Every executed cell is a tool record; the finishing one is also recorded as return_result.
    names = {t.name for t in episode.tool_calls}
    assert names == {"python_cell"}, names  # return_result is validated inside its cell, not a tool call


# A 1x1 PNG. Atom's show() attaches it to the cell's output; the next request must carry it.
PNG_1X1 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="
IMAGE_SCRIPT = [
    [
        _call(
            "python_cell",
            code="import base64\nfrom nooa.media import Image\n"
            f"show(Image.from_bytes(base64.b64decode('{PNG_1X1}'), media_type='image/png'))\nprint('shown')",
        )
    ],
    [
        _call(
            "python_cell",
            code="return_result(TaskResult(solution_description='x', evidence='x', how_to_verify='x', report='x'))",
        )
    ],
]


def _image_parts(chat) -> list[dict]:
    parts = []
    for m in chat.messages:
        content = m["content"] if isinstance(m, dict) else m.content
        if isinstance(content, list):
            parts.extend(p for p in content if (p["type"] if isinstance(p, dict) else p.type) == "image_url")
    return parts


@pytest.mark.parametrize("media_inputs", [("image",), ()])
def test_atom_show_images_downconvert_to_chat_completions(tmp_path, monkeypatch, media_inputs):
    """With media on, the image rides a user turn as input_image (with the detail Gym's schema requires)
    and becomes a chat image_url part; off, NOOA replaces it with a note. Tool outputs stay text either
    way: a chat-backed vllm_model in strict mode refuses image parts there."""
    pytest.importorskip("nooa_atom.gym", reason="nooa-atom not installed in this venv")
    workdir = tmp_path / "task"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    bodies, _ = asyncio.run(
        _harness_requests(
            lambda llm, tools: _atom_harness(llm, tmp_path, workdir),
            lambda harness: harness.solve("Show the image, then finish."),
            IMAGE_SCRIPT,
            policy_required=True,
            policy_path=tmp_path / "result.json.atom-policy.json",
            media_inputs=media_inputs,
        )
    )
    second = bodies[1]
    images = [
        part
        for item in second["input"]
        if item.get("role") == "user" and isinstance(item.get("content"), list)
        for part in item["content"]
        if part["type"] == "input_image"
    ]
    for item in second["input"]:
        if item.get("type") == "function_call_output" and isinstance(item["output"], list):
            # Never an image in a tool output: chat tool messages carry text only.
            assert all(part["type"] == "input_text" for part in item["output"]), item
    converted = _downconvert_all(bodies)  # strict: raises if anything is unrepresentable
    if media_inputs:
        assert (
            len(images) == 1 and images[0]["detail"] == "auto" and images[0]["image_url"].startswith("data:image/png")
        )
        (part,) = _image_parts(converted[1])
        assert part["image_url"]["url"].startswith("data:image/png") and part["image_url"]["detail"] == "auto"
    else:
        assert not images and not _image_parts(converted[1])
        assert any("image" in json.dumps(item).lower() for item in second["input"] if item.get("role") == "user")


@pytest.mark.skipif(sys.platform != "linux", reason="agent sessions run on Linux only")
def test_a_tasks_image_reaches_the_model_in_the_first_request(tmp_path, monkeypatch):
    """End to end, in a sandbox of Gym's local provider: the request's image is decoded, written into the
    sandbox, handed to NOOA's worker as a file, and arrives at the model server as an input_image part of
    the first request, with the task's text."""
    from responses_api_agents.nooa_agent import app as app_module
    from responses_api_agents.nooa_agent.app import NOOAAgent, _task
    from responses_api_agents.nooa_agent.tests.test_app import _agent, _image_part, _params, _seed_request
    from responses_api_agents.nooa_agent.tests.test_budget_stop import QUIET_TRACING

    for key, value in QUIET_TRACING.items():
        monkeypatch.setenv(key, value)
    agent = _agent()
    agent.config.agent = "nooa_bench.gym:ShellAgent"
    agent.config.media_inputs = ("image",)
    agent.config.runtime_python = sys.executable  # the sandbox is this host
    agent.config.artifacts_dir = None
    agent.config.sandbox_provider = "task_sandbox"
    agent.config.sandbox_config = {"workdir": str(tmp_path)}
    monkeypatch.setattr(app_module, "get_global_config_dict", lambda: {"task_sandbox": {"local": {}}})
    monkeypatch.setattr(NOOAAgent, "effective_tool_accesses", lambda self, body: [])
    body = _params(
        input=[{"role": "user", "content": [{"type": "input_text", "text": "What is in the picture?"}, _image_part()]}]
    )
    task, media = _task(body)
    agent._check_media(media)

    async def run() -> tuple[list[dict], object]:
        bodies: list[dict] = []
        server, serving, port = await _serve(_policy_app(bodies, SHELL_SCRIPT))
        monkeypatch.setattr(
            NOOAAgent, "resolve_model_base_url", lambda self, name, **kwargs: f"http://127.0.0.1:{port}/v1"
        )
        try:
            state = await agent._seed_agent_session_state(_seed_request(borrowed=False))
            try:
                state.task_media = media
                model_url = f"http://127.0.0.1:{port}/ng-rollout/r1/v1"
                episode = await agent._run_sandboxed(state, task, model_url, 120, body)
            finally:
                await agent._close_agent_session_state(state)
        finally:
            server.should_exit = True
            await serving
        return bodies, episode

    bodies, episode = asyncio.run(run())
    assert episode.stop_reason == "completed", episode.error
    images = [
        part
        for item in bodies[0]["input"]
        if isinstance(item.get("content"), list)
        for part in item["content"]
        if part["type"] == "input_image"
    ]
    assert len(images) == 1 and images[0]["image_url"] == _image_part()["image_url"]
    assert "What is in the picture?" in json.dumps(bodies[0]["input"])
