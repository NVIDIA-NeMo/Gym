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

"""Shared conformance probe and harness-specific probe implementations."""

import asyncio
import json
import shlex
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from time import time
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.middleware.sessions import SessionMiddleware

from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymChatCompletion
from nemo_gym.models import (
    AnthropicConverter,
    ModelCallCaptureConfig,
    flatten_namespace_tools,
    install_model_call_capture,
    restore_namespace_tool_calls,
    synthesize_chat_completion_sse,
    synthesize_responses_sse,
)
from nemo_gym.sandbox import AsyncSandbox, SandboxSpec, register_provider
from nemo_gym.server_runtime import (
    ResourcesCloseSessionRequest,
    ResourcesSeedSessionRequest,
    RolloutContextMiddleware,
    observe_verifier,
)
from nemo_gym.verification import call_judge

from .messages import messages_response
from .scenarios import Scenario


SHELL_TOOLS = (
    "bash",
    "Bash",
    "terminal",
    "shell",
    "shell_command",
    "exec_command",
    "code_exec",
    "exec",
    "python_cell",
)
# Harnesses that end an episode on a tool call rather than on a text answer.
FINISH_TOOLS = ("finish", "submit")
ANSWER = "CONFORMANCE_DONE"


@dataclass
class Probe:
    scenario: Scenario
    directory: Path
    tool_protocol: str = "function_call"
    finish_protocol: str = "advertised_tool"
    responses: list[dict] | None = None
    final_responses: int = 1
    attempts: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    verifications: list[dict] = field(default_factory=list)
    agent_responses: list[dict] = field(default_factory=list)
    judge_calls: list[dict] = field(default_factory=list)
    seeded: int = 0
    closed: int = 0
    finished: bool = False
    completion_proposed: bool = False
    finish_call: dict | None = None
    compaction_summary: str = field(
        default_factory=lambda: f"COMPACTION_SUMMARY_{uuid4().hex}: continue the shell checks."
    )
    compaction_response_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.responses is None:
            self.responses = self.scenario.default_responses(final_responses=self.final_responses)

    def save(self) -> None:
        """Persist independent observations even if collection fails."""
        witness = {
            "attempts": self.attempts,
            "tool_calls": self.tool_calls,
            "violations": self.violations,
            "verifications": self.verifications,
            "agent_responses": self.agent_responses,
            "judge_calls": self.judge_calls,
            "seeded": self.seeded,
            "closed": self.closed,
            "finished": self.finished,
            "finish_call": self.finish_call,
        }
        if self.scenario.compaction is not None:
            witness["compaction"] = {
                "summary": self.compaction_summary,
                "response_ids": self.compaction_response_ids,
            }
        (self.directory / "witness.json").write_text(json.dumps(witness, indent=2) + "\n")

    async def seed_sandbox(self) -> dict:
        """Optional Resources-owned sandbox for harnesses that borrow their task environment."""
        return {}

    async def close_sandbox(self) -> None:
        """Release a task sandbox, when the probe owns one."""

    def _tool(self, body: dict) -> tuple[str, dict, dict]:
        tools, namespaces = flatten_namespace_tools(body.get("tools"))
        if self.tool_protocol == "terminal_json":
            # Terminus sends terminal commands inside JSON text, without advertising function tools.
            tools = [{"name": "terminal", "parameters": {"properties": {"command": {"type": "string"}}}}]
        for tool in tools:
            function = tool.get("function", tool)
            name = function.get("name", "")
            bare = name.rsplit("__", 1)[-1]
            properties = (function.get("parameters") or {}).get("properties", {})
            if bare in SHELL_TOOLS:
                index = len(self.tool_calls)
                token = f"probe_{uuid4().hex}"
                marker = self.directory / f"tool-{index}.txt"
                code = self.scenario.tool_exit_code if index == 0 else 0
                command = f"printf %s {shlex.quote(token)} > {shlex.quote(str(marker))}; printf %s {shlex.quote(token)}; exit {code}"
                if self.tool_protocol == "terminal_json":
                    # Terminal panes echo keystrokes. Only stdout may contain the intact witness token.
                    parts = f"{shlex.quote(token[:6])} {shlex.quote(token[6:])}"
                    command = f"printf %s%s {parts} > {shlex.quote(str(marker))}; printf %s%s {parts}; exit {code}"
                if bare == "python_cell" and "code" in properties:
                    args = {
                        "code": (
                            f"result = await self.shell.run({('sh -c ' + shlex.quote(command))!r})\n"
                            "print(result.stdout, end='')\n"
                            "if result.returncode:\n"
                            "    raise RuntimeError(f'shell exited with code {result.returncode}')"
                        )
                    }
                elif "cmd" in properties:
                    args = {"cmd": command}
                elif "command" in properties:
                    command_type = properties["command"].get("type")
                    args = {"command": ["sh", "-c", command] if command_type == "array" else command}
                else:
                    continue
                if "description" in (function.get("parameters") or {}).get("required", []):
                    args["description"] = "Run conformance shell check"
                self.tool_calls.append(
                    {
                        "id": f"call_{uuid4().hex}",
                        "name": name,
                        "arguments": args,
                        "token": token,
                        "marker": str(marker),
                        "exit_code": code,
                        "result_seen": False,
                        "outputs": [],
                    }
                )
                return name, args, namespaces
        raise ValueError("harness did not advertise a supported shell tool")

    def _finish(self, body: dict) -> tuple[str, dict, dict] | None:
        """Return a call to an advertised finish tool carrying the answer, or None to answer in text."""
        tools, namespaces = flatten_namespace_tools(body.get("tools"))
        if self.finish_protocol == "bash_marker":
            for tool in tools:
                function = tool.get("function", tool)
                if function.get("name") == "bash":
                    return (
                        "bash",
                        {"command": f"echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT; echo {ANSWER}"},
                        namespaces,
                    )
            raise ValueError("mini-SWE did not advertise its bash submission tool")
        for tool in tools:
            function = tool.get("function", tool)
            name = function.get("name", "")
            if name.rsplit("__", 1)[-1] == "python_cell":
                return (
                    name,
                    {
                        "code": (
                            "from nooa_bench.bench_agent import TaskResult\n"
                            f"return_result(TaskResult(solution_description={ANSWER!r}, "
                            f"evidence={ANSWER!r}, how_to_verify={ANSWER!r}))"
                        )
                    },
                    namespaces,
                )
            if name.rsplit("__", 1)[-1] not in FINISH_TOOLS:
                continue
            parameters = function.get("parameters") or {}
            properties = parameters.get("properties", {})
            args = {}
            for field_name in parameters.get("required", []):
                field_type = properties.get(field_name, {}).get("type")
                if field_type == "string":
                    args[field_name] = ANSWER
                elif field_type == "array":
                    args[field_name] = []
                else:
                    break
            else:
                return name, args, namespaces
        return None

    def _accepted_result_ids(self, call: dict, history: list) -> set[str]:
        """Require the original ID unless a provider-specific replay rule applies."""
        return {call["id"]}

    def _observe_tool_results(self, body: dict) -> None:
        history = body.get("messages", body.get("input", []))
        if not isinstance(history, list):
            history = []
        for call in self.tool_calls:
            result_ids = self._accepted_result_ids(call, history)
            results = [
                item
                for item in history
                if isinstance(item, dict)
                and (
                    item.get("role") == "tool"
                    and item.get("tool_call_id") in result_ids
                    or item.get("type") == "function_call_output"
                    and item.get("call_id") in result_ids
                )
            ]
            if self.tool_protocol == "terminal_json":
                results = [
                    item
                    for item in history
                    if isinstance(item, dict)
                    and item.get("role") == "user"
                    and call["token"] in json.dumps(item.get("content"))
                ]
                # A later terminal pane can still contain previous output.
                # Keep the first model-visible observation of this command.
                results = [] if call["result_seen"] else results[:1]
            call["result_seen"] = call["result_seen"] or any(
                call["token"] in json.dumps(item.get("content", item.get("output"))) for item in results
            )
            for item in results:
                output = item.get("content", item.get("output"))
                if output is not None and output not in call["outputs"]:
                    call["outputs"].append(output)
            marker = Path(call["marker"])
            call["executed"] = marker.is_file() and marker.read_text() == call["token"]

    def _next_reply(self, index: int) -> dict:
        if index >= len(self.responses):
            raise ValueError("unexpected model request after the scripted replies")
        return self.responses[index]

    async def model(self, request: Request) -> JSONResponse | StreamingResponse:
        body = await request.json()
        messages_api = request.url.path.endswith("/messages")
        protocol_body = (
            AnthropicConverter().anthropic_request_to_responses(body).model_dump(mode="json", exclude_none=True)
            if messages_api
            else body
        )
        self._observe_tool_results(protocol_body)
        index = len(self.attempts)
        status = 200
        if index < len(self.scenario.http_errors):
            status = self.scenario.http_errors[index]
        elif self.scenario.terminal_error:
            status = self.scenario.http_errors[-1]
        response_id = f"resp_{uuid4().hex}"
        namespaces = {}
        if status != 200:
            payload = {
                "error": {"message": "controlled model failure", "type": "conformance_error", "code": str(status)}
            }
        else:
            try:
                if self.finished:
                    raise ValueError("unexpected model request after the scripted final answer")
                reply = self._next_reply(index - len(self.scenario.http_errors))
                if reply["kind"] not in ("tool", "summary", "final"):
                    raise ValueError(f"unknown scripted reply kind: {reply['kind']}")
                compacting = reply["kind"] == "summary"
                # A summary can cover only older history. Policy requests must still
                # show every executed result before receiving the next scripted action.
                if not compacting and any(
                    not call["result_seen"] or not call.get("executed") for call in self.tool_calls
                ):
                    raise ValueError("tool execution or model-visible result was not witnessed")
                if compacting:
                    output = [
                        {
                            "type": "message",
                            "id": f"msg_{uuid4().hex}",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": reply.get("text", self.compaction_summary),
                                    "annotations": [],
                                }
                            ],
                        }
                    ]
                elif reply["kind"] == "tool":
                    name, arguments, namespaces = self._tool(protocol_body)
                    call = self.tool_calls[-1]
                    output = [
                        {
                            "type": "function_call",
                            "id": call["id"],
                            "call_id": call["id"],
                            "name": name,
                            "arguments": json.dumps(arguments),
                            "status": "completed",
                        }
                    ]
                elif (finish := self._finish(protocol_body)) is not None:
                    name, arguments, namespaces = finish
                    self.finish_call = {"id": f"call_{uuid4().hex}", "name": name, "arguments": arguments}
                    output = [
                        {
                            "type": "function_call",
                            "id": self.finish_call["id"],
                            "call_id": self.finish_call["id"],
                            "name": name,
                            "arguments": json.dumps(arguments),
                            "status": "completed",
                        }
                    ]
                    self.finished = True
                else:
                    output = [
                        {
                            "type": "message",
                            "id": f"msg_{uuid4().hex}",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": ANSWER, "annotations": []}],
                        }
                    ]
                    self.finished = True
                calls_tool = output[0]["type"] == "function_call"
                prompt_tokens = reply["input_tokens"]
                completion_tokens = reply["output_tokens"]
                if self.tool_protocol == "terminal_json" and not compacting:
                    # A runner's login shell can still be starting when the first command is sent.
                    commands = (
                        [{"keystrokes": f"sh -c {shlex.quote(arguments['command'])}\n", "duration": 2.0}]
                        if calls_tool
                        else []
                    )
                    if calls_tool:
                        call["arguments"] = commands[0]
                    text = json.dumps(
                        {
                            "analysis": "Perform the prescribed check." if calls_tool else ANSWER,
                            "plan": "Run the command." if calls_tool else ANSWER,
                            "commands": commands,
                            "task_complete": not calls_tool,
                        }
                    )
                    output = [
                        {
                            "type": "message",
                            "id": f"msg_{uuid4().hex}",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": text, "annotations": []}],
                        }
                    ]
                    if not calls_tool and not self.completion_proposed:
                        # Harbor asks the model to confirm completion once before returning.
                        self.completion_proposed = True
                        self.finished = False
                    calls_tool = False
                if messages_api:
                    payload = messages_response(
                        body["model"],
                        response_id,
                        output,
                        usage=self.scenario.usage,
                        index=index,
                        input_tokens=prompt_tokens,
                        output_tokens=completion_tokens,
                    )
                elif request.url.path.endswith("/chat/completions"):
                    message = {
                        "role": "assistant",
                        "content": None if calls_tool else output[0]["content"][0]["text"],
                    }
                    if not compacting:
                        message["reasoning_content"] = "Perform the prescribed check."
                    if calls_tool:
                        message["tool_calls"] = [
                            {
                                "id": output[0]["call_id"],
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(arguments)},
                            }
                        ]
                    payload = {
                        "id": response_id,
                        "object": "chat.completion",
                        "created": 1,
                        "model": body.get("model") or "conformance-model",
                        "choices": [
                            {
                                "index": 0,
                                "message": message,
                                "finish_reason": "tool_calls" if calls_tool else "stop",
                            }
                        ],
                    }
                    if self.scenario.usage:
                        payload["usage"] = {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": {"cached_tokens": 3},
                            "completion_tokens_details": {"reasoning_tokens": 0 if compacting else 2},
                        }
                else:
                    payload = {
                        "id": response_id,
                        "object": "response",
                        "created_at": 1,
                        "status": "completed",
                        "error": None,
                        "incomplete_details": None,
                        "model": body.get("model") or "conformance-model",
                        "output": restore_namespace_tool_calls(output, namespaces),
                        "parallel_tool_calls": body.get("parallel_tool_calls", False),
                        "tool_choice": body.get("tool_choice", "auto"),
                        "tools": body.get("tools", []),
                    }
                    if self.scenario.usage:
                        payload["usage"] = {
                            "input_tokens": prompt_tokens,
                            "output_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "input_tokens_details": {"cached_tokens": 3},
                            "output_tokens_details": {"reasoning_tokens": 0 if compacting else 2},
                        }
                if compacting:
                    self.compaction_response_ids.append(response_id)
            except ValueError as exc:
                status = 409
                self.violations.append(str(exc))
                payload = {"error": {"message": str(exc), "type": "probe_protocol_error"}}
        self.attempts.append(
            {"attempt_id": f"attempt-{index}", "request": body, "response": payload, "status_code": status}
        )
        self.save()
        if status != 200 or not body.get("stream"):
            return JSONResponse(payload, status_code=status, headers={"Retry-After": "0"})
        if messages_api:
            events = AnthropicConverter().anthropic_response_to_sse(payload)
        elif request.url.path.endswith("/chat/completions"):
            events = synthesize_chat_completion_sse(payload, include_usage=True)
        else:
            events = synthesize_responses_sse(payload)
        return StreamingResponse(events, media_type="text/event-stream")

    def model_app(self, *, assistant_message_header: bytes | None = None) -> FastAPI:
        app = FastAPI()
        install_model_call_capture(
            app,
            ModelCallCaptureConfig(observability_enabled=True, model_call_capture_dir=self.directory / "capture"),
            model_server_name="policy_model",
            assistant_message_header=assistant_message_header,
        )
        app.post("/v1/chat/completions", response_model=None)(self.model)
        app.post("/v1/responses", response_model=None)(self.model)
        app.post("/v1/messages", response_model=None)(self.model)
        return app

    def judge_app(self) -> FastAPI:
        """A separate captured Model Server used only by the verifier."""
        app = FastAPI()
        install_model_call_capture(
            app,
            ModelCallCaptureConfig(observability_enabled=True, model_call_capture_dir=self.directory / "capture"),
            model_server_name="judge_model",
        )

        @app.post("/v1/chat/completions")
        async def judge(request: Request) -> dict:
            body = await request.json()
            payload = {
                "id": f"judge_{uuid4().hex}",
                "object": "chat.completion",
                "created": int(time()),
                "model": "conformance-judge",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "1.0"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 13, "completion_tokens": 2, "total_tokens": 15},
            }
            self.judge_calls.append({"request": body, "status_code": 200, "response": payload})
            self.save()
            return payload

        return app

    def resources_app(
        self, *, server_client: ServerClient | None = None, sandbox_access: dict | None = None
    ) -> FastAPI:
        app = FastAPI()
        app.add_middleware(RolloutContextMiddleware)
        app.add_middleware(SessionMiddleware, secret_key=uuid4().hex, session_cookie="probe_resources_session")

        async def seed(request: Request) -> dict:
            body = await request.json()
            if "resources_session_id" in body:
                session = ResourcesSeedSessionRequest.model_validate(body)
                request.session["resources_session_id"] = session.resources_session_id
            self.seeded += 1
            self.save()
            result = {"resources_session_id": session.resources_session_id} if "resources_session_id" in body else {}
            if "resources_session_id" in body:
                result.update(await self.seed_sandbox())
            if sandbox_access is not None:
                result["sandbox_access"] = sandbox_access
            return result

        async def close(body: ResourcesCloseSessionRequest) -> dict:
            await self.close_sandbox()
            self.closed += 1
            self.save()
            return {"resources_session_id": body.resources_session_id}

        async def bash(request: Request) -> JSONResponse:
            body = await request.json()
            process = await asyncio.create_subprocess_exec(
                "sh",
                "-c",
                body["command"],
                cwd=self.directory,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await process.communicate()
            return JSONResponse(
                {
                    "stdout": stdout.decode(errors="replace"),
                    "stderr": stderr.decode(errors="replace"),
                    "exit_code": process.returncode,
                },
                status_code=200 if process.returncode == 0 else 400,
            )

        async def verify(request: Request) -> dict:
            body = await request.json()
            output = body.get("response", {}).get("output", [])
            answered = any(
                item.get("type") == "message"
                and item.get("role") == "assistant"
                and any(part.get("text") == ANSWER for part in item.get("content", []) if isinstance(part, dict))
                for item in output
            )
            if self.tool_protocol == "terminal_json":
                for item in output:
                    if item.get("type") != "message" or item.get("role") != "assistant":
                        continue
                    for part in item.get("content", []):
                        try:
                            content = json.loads(part.get("text", ""))
                        except (ValueError, TypeError, AttributeError):
                            continue
                        if isinstance(content, dict):
                            answered |= content.get("task_complete") is True and content.get("analysis") == ANSWER
            # A harness that ends on a finish tool may never emit a final assistant message.
            finish_name = (self.finish_call or {}).get("name", "").rsplit("__", 1)[-1]
            finished_by_tool = bool(finish_name) and any(
                item.get("type") == "function_call"
                and item.get("name", "").rsplit("__", 1)[-1] == finish_name
                and ANSWER in str(item.get("arguments"))
                for item in output
            )
            complete = answered or finished_by_tool
            reward = float(complete and self.scenario.expected_reward == 1.0)
            grade = {}
            if self.scenario.judge_verifier:
                if server_client is None:
                    raise RuntimeError("judge_verifier requires a ServerClient")
                judgement = await call_judge(
                    server_client,
                    server_name="judge_model",
                    url_path="/v1/chat/completions",
                    json={
                        "model": "conformance-judge",
                        "messages": [{"role": "user", "content": json.dumps(output)}],
                        "max_tokens": 16,
                    },
                    response_model=NeMoGymChatCompletion,
                )
                reward = float(judgement.choices[0].message.content)
                grade = {"judgement_id": judgement.id}
            self.verifications.append({"reward": reward, "answer_seen": complete})
            self.save()
            return {**body, **grade, "reward": reward, "evaluation_completed": True, "mask_sample": False}

        for prefix in ("", "/ng-rollout/{rollout_id}"):
            app.post(prefix + "/seed_session")(seed)
            app.post(prefix + "/close_session")(close)
            app.post(prefix + "/verify")(observe_verifier(verify, enabled=True))
            app.post(prefix + "/bash")(bash)
        return app


class OpenCodeCompactionProbe(Probe):
    """Recognize the call and result pairs OpenCode flattens into its summary request."""

    def _observe_tool_results(self, body: dict) -> None:
        super()._observe_tool_results(body)
        index = len(self.attempts)
        if index >= len(self.responses) or self.responses[index]["kind"] != "summary":
            return
        messages = body.get("messages") or []
        if not messages or messages[-1].get("role") != "user":
            return
        content = messages[-1].get("content")
        if not isinstance(content, str):
            return
        _, start, rest = content.partition("\n<conversation>\n")
        transcript, end, _ = rest.partition("\n</conversation>")
        if not (start and end):
            return
        pairs = set(pairwise(transcript.splitlines()))
        for call in self.tool_calls:
            arguments = json.dumps(call["arguments"], separators=(",", ":"), ensure_ascii=False)
            invocation = f"[Assistant tool call]: {call['name']}({arguments})"
            result = f"[Tool result]: {call['token']}"
            if not call["result_seen"] and (invocation, result) in pairs:
                call["result_seen"] = True
                call["outputs"].append(call["token"])


@dataclass
class ContextOverflowProbe(Probe):
    """Return a prescribed context-limit error without consuming a successful reply."""

    context_window: int = 32768

    async def model(self, request: Request) -> JSONResponse | StreamingResponse:
        index = len(self.attempts)
        if index >= len(self.responses) or self.responses[index]["kind"] != "context_overflow":
            return await super().model(request)
        body = await request.json()
        self._observe_tool_results(body)
        payload = {
            "error": {
                "message": f"This model's maximum context length is {self.context_window} tokens. However, you requested {self.context_window + 10000} tokens.",
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
            }
        }
        self.attempts.append(
            {"attempt_id": f"attempt-{index}", "request": body, "response": payload, "status_code": 400}
        )
        self.save()
        return JSONResponse(payload, status_code=400)


@dataclass
class OpenClawProbe(ContextOverflowProbe):
    """Match OpenClaw replay IDs while retaining the original captured identities."""

    command_padding_chars: int = 0

    def _tool(self, body: dict) -> tuple[str, dict, dict]:
        name, arguments, namespaces = super()._tool(body)
        if self.command_padding_chars:
            # Real history, without exhausting OpenClaw's tool-output budget.
            arguments["command"] += " # " + "x" * self.command_padding_chars
        return name, arguments, namespaces

    def _accepted_result_ids(self, call: dict, history: list) -> set[str]:
        result_ids = super()._accepted_result_ids(call, history)
        # The pinned custom-provider replay strips the underscore from our short
        # UUID IDs. Require the matching assistant call as well as the tool result.
        replay_id = call["id"].replace("_", "")
        for item in history:
            if not isinstance(item, dict) or item.get("role") != "assistant":
                continue
            for replay in item.get("tool_calls") or []:
                function = replay.get("function") or {}
                try:
                    arguments = json.loads(function.get("arguments", ""))
                except (TypeError, ValueError):
                    continue
                if (
                    replay.get("id") == replay_id
                    and function.get("name") == call["name"]
                    and arguments == call["arguments"]
                ):
                    result_ids.add(replay_id)
        return result_ids


@dataclass
class OpenClawSafeguardProbe(OpenClawProbe):
    """Supply the prescribed history and split-turn summaries with quality checks enabled."""

    def _next_reply(self, index: int) -> dict:
        reply = super()._next_reply(index)
        if reply["kind"] != "summary":
            return reply
        if self.compaction_response_ids:
            text = (
                "Turn context: The user requested shell checks and a final CONFORMANCE_DONE report. "
                "All shell checks executed; the next step is to provide that report."
            )
        else:
            task = self.scenario.task()["responses_create_params"]["input"][0]["content"]
            identifiers = "\n".join(f"{call['token']} {call['marker']} {call['id']}" for call in self.tool_calls)
            text = (
                f"## Decisions\n{self.compaction_summary}\n\n"
                "## Open TODOs\nReport CONFORMANCE_DONE.\n\n"
                "## Constraints/Rules\nRun the requested shell checks.\n\n"
                f'## Pending user asks\nLatest user request context: "{task}"\n{task}\n\n'
                f"## Exact identifiers\n{identifiers}"
            )
        return {**reply, "text": text}


@dataclass
class NOOAProbe(Probe):
    """Seed and close the sandbox through Resources; NOOA runs its ordinary borrower path."""

    sandbox: AsyncSandbox | None = field(default=None, init=False)
    native_tool_calls: list[dict] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        from .nooa import BorrowableLocalProvider

        super().__post_init__()
        register_provider("conformance_local", BorrowableLocalProvider, override=True)

    def save(self) -> None:
        super().save()
        path = self.directory / "witness.json"
        witness = json.loads(path.read_text())
        witness["native_tool_calls"] = self.native_tool_calls
        path.write_text(json.dumps(witness, indent=2) + "\n")

    def _observe_tool_results(self, body: dict) -> None:
        super()._observe_tool_results(body)
        # CodeActV2 acknowledges a cell first and reports its execution in a later
        # user-side PythonOutput event. Witness the feedback the model actually sees.
        execution_path = self.directory / "native_executions.jsonl"
        executions = (
            [json.loads(line) for line in execution_path.read_text().splitlines()] if execution_path.exists() else []
        )
        scripted_ids = {call["id"] for call in self.tool_calls}
        if self.finish_call:
            scripted_ids.add(self.finish_call["id"])
        calls = {
            item["call_id"]: item
            for item in body.get("input", [])
            if isinstance(item, dict) and item.get("type") == "function_call"
        }
        self.native_tool_calls = []
        for execution in executions:
            if execution["id"] in scripted_ids:
                continue
            request = calls.get(execution["id"], {})
            self.native_tool_calls.append({**execution, "name": request.get("name"), "outputs": []})
        for call in self.tool_calls + self.native_tool_calls:
            outputs = [
                item["content"]
                for item in body.get("input", [])
                if isinstance(item, dict)
                and item.get("role") == "user"
                and isinstance(item.get("content"), str)
                and f"PythonOutput(tool_call_id={call['id']!r}," in item["content"]
            ]
            if outputs:
                call["outputs"] = outputs
                call["result_seen"] = any(call["token"] in output for output in outputs) if "token" in call else True

    async def seed_sandbox(self) -> dict:
        from .nooa import BorrowableLocalProvider, install_observer

        if self.sandbox is None:
            if (self.directory / "native_executions.jsonl").exists():
                raise FileExistsError("NOOA execution witness must belong to a fresh episode")
            self.sandbox = AsyncSandbox(
                BorrowableLocalProvider(concurrency=1), SandboxSpec(workdir=str(self.directory / "workspace"))
            )
            await self.sandbox.start()
            await install_observer(self.sandbox)
        return {
            "sandbox_access": {
                "connection": {
                    "kind": "direct",
                    "provider_config_ref": "probe_sandbox",
                    "descriptor": await self.sandbox.serialize(),
                },
                "workdir": str(self.directory / "workspace"),
            }
        }

    async def close_sandbox(self) -> None:
        if self.sandbox is not None:
            await self.sandbox.stop()


@dataclass
class PiProbe(ContextOverflowProbe):
    tool_output_chars: int = 20000

    def _tool(self, body: dict) -> tuple[str, dict, dict]:
        name, arguments, namespaces = super()._tool(body)
        # Pi retains 20k estimated tokens. Real output makes older history eligible
        # for summarization; reporting large usage alone cannot create that history.
        arguments["command"] = f"head -c {self.tool_output_chars} /dev/zero | tr '\\0' x; " + arguments["command"]
        return name, arguments, namespaces
