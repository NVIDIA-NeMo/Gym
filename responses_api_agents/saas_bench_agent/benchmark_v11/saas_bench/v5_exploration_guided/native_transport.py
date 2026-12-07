# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/native_transport.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/native_transport.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Tool-preserving OpenCode proxy; full requests, provider replies and buffered SSE."""

from __future__ import annotations

import copy
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from saas_bench.opencode.protocol import native_message

from .common import diagnostic, require, write
from .models import BrowserModelBridge, ModelError, post_json, redact, to_native


def actor_request(request, profile, max_tokens):
    """Translate native tool histories without treating actions as prose/schema JSON."""
    style = profile["style"]
    require(style in ["responses", "chat/completions"], "OpenCode actors require Responses or Chat Completions")
    tokens = min(int(request.get("max_tokens") or request.get("max_completion_tokens") or max_tokens), max_tokens)
    if style == "chat/completions":
        payload = {
            k: copy.deepcopy(request[k])
            for k in ["messages", "tools", "tool_choice", "parallel_tool_calls"]
            if k in request
        }
        payload.update(model=profile["model"], max_tokens=tokens, stream=False)
        if "temperature" in profile:
            payload["temperature"] = profile["temperature"]
        for key in ["top_p", "frequency_penalty", "chat_template_kwargs"]:
            if key in profile:
                if key == "chat_template_kwargs":
                    require(isinstance(profile[key], dict), "chat_template_kwargs must be an object")
                payload[key] = copy.deepcopy(profile[key])
        if "reasoning_effort" in profile:
            payload["reasoning_effort"] = profile["reasoning_effort"]
        elif "kimi" in profile["model"].lower():
            payload["reasoning_effort"] = "high"
        return payload
    items = []
    for message in request["messages"]:
        role = message["role"]
        if role == "tool":
            require(isinstance(message.get("tool_call_id"), str), "tool output missing call ID")
            output = message.get("content")
            require(isinstance(output, (str, list)), "unsupported tool output content")
            # Non-text tool result parts must not be silently stringified or dropped.
            if isinstance(output, list):
                require(
                    all(x.get("type") == "text" for x in output),
                    "non-text tool output must be supplied as a user image message",
                )
                output = "\n".join(x["text"] for x in output)
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": output})
            continue
        text = message.get("content")
        if text:
            converted = to_native({"messages": [{"role": role, "content": text}]}, profile, tokens)["input"]
            items.extend(converted)
        for call in message.get("tool_calls") or []:
            require(role == "assistant" and call.get("type") == "function", "unsupported tool call type")
            items.append(
                {
                    "type": "function_call",
                    "call_id": call["id"],
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                }
            )
    payload = {
        "model": profile["model"],
        "input": items,
        "max_output_tokens": tokens,
        "reasoning": {"effort": profile.get("reasoning_effort", "low")},
    }
    if "temperature" in profile:
        payload["temperature"] = profile["temperature"]
    if request.get("tools"):
        require(all(t.get("type") == "function" for t in request["tools"]), "unsupported actor tool schema")
        payload["tools"] = [{"type": "function", **t["function"]} for t in request["tools"]]
    choice = request.get("tool_choice")
    if choice is not None:
        payload["tool_choice"] = (
            {"type": "function", "name": choice["function"]["name"]} if isinstance(choice, dict) else choice
        )
    if "parallel_tool_calls" in request:
        payload["parallel_tool_calls"] = request["parallel_tool_calls"]
    return payload


def actor_response(body, style, model):
    require(isinstance(body, dict) and not body.get("error"), "provider returned an error")
    if style == "chat/completions":
        for choice in body.get("choices", []):
            if choice.get("message", {}).get("refusal") or choice.get("finish_reason") == "content_filter":
                raise ModelError("provider_refusal")
        return copy.deepcopy(body)
    require(body.get("status") not in ["failed", "cancelled"], "Responses actor failed")
    calls, text, reasoning = [], [], []
    for item in body.get("output", []):
        if item.get("type") == "function_call":
            calls.append(
                {
                    "id": item["call_id"],
                    "type": "function",
                    "function": {"name": item["name"], "arguments": item["arguments"]},
                }
            )
        elif item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "refusal":
                    raise ModelError("provider_refusal")
                if part.get("type") == "output_text":
                    text.append(part["text"])
        elif item.get("type") == "reasoning":
            reasoning.extend(p["text"] for p in item.get("summary", []) if p.get("text"))
    message = {"role": "assistant", "content": "\n".join(text) or body.get("output_text") or None}
    if calls:
        message["tool_calls"] = calls
    if reasoning:
        message["reasoning_content"] = "\n".join(reasoning)
    usage = body.get("usage") or {}
    return {
        "id": body.get("id", "native-response"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "length" if body.get("status") == "incomplete" else "tool_calls" if calls else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
            "total_tokens": usage.get("total_tokens"),
        },
    }


def sse_chunks(completion):
    """Return a lossless buffered Chat Completions stream to the native CLI."""
    base = {k: completion[k] for k in ["id", "model", "created"] if k in completion}
    base["object"] = "chat.completion.chunk"
    for choice in completion["choices"]:
        message = dict(choice["message"])
        calls = message.pop("tool_calls", None)
        if calls:
            message["tool_calls"] = [{"index": i, **call} for i, call in enumerate(calls)]
        yield {**base, "choices": [{"index": choice.get("index", 0), "delta": message, "finish_reason": None}]}
        yield {
            **base,
            "choices": [
                {"index": choice.get("index", 0), "delta": {}, "finish_reason": choice.get("finish_reason", "stop")}
            ],
        }
    if completion.get("usage"):
        yield {**base, "choices": [], "usage": completion["usage"]}


def enforce_image_limit(payload, profile):
    """Expose a configured provider image cap through native overflow recovery.

    Never drop or rewrite media. OpenCode's own compactor summarizes the intact
    history with its normal text-only summary request, then refreshes browser state.
    The limit is a provider capability, not a model-name allowlist.
    """
    limit = profile.get("max_request_images")
    if limit is None:
        return
    require(type(limit) is int and limit > 0, "max_request_images must be a positive integer")
    # Only actual message attachments consume the provider image allowance.
    # Tool schemas and tool-call arguments can contain a property named type,
    # union arrays and image-like examples; they are not media attachments.
    items = payload.get("messages", payload.get("input", []))
    images = 0
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        content = item.get("content", [])
        for part in content if isinstance(content, list) else []:
            if isinstance(part, dict) and isinstance(part.get("type"), str):
                images += part["type"] in {"image_url", "input_image"}
    if images > limit:
        raise ModelError(
            "provider_media_limit",
            400,
            {
                "context_overflow": True,
                "constraint": "max_request_images",
                "image_occurrences": images,
                "max_request_images": limit,
                "upstream_request_sent": False,
            },
        )


class OpenCodeModelBridge(BrowserModelBridge):
    """Uses the existing rate limiter/image ledger, preserving native structured tools."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.protocol_failures = {}
        self.actor_iterations = 0
        self.max_actor_iterations = None

    def capture_view(self, value):
        result = redact(value, self.secrets)
        # Trajectory schemas are public source-defined grammar, not credential
        # values. A short seed password such as 'pass' must not corrupt them.
        if (
            self.config.get("stage") in {"trajectory", "verifier_reference"}
            and self.config.get("observation_contract") == "benchmark_opencode_2_1_1"
            and isinstance(value, dict)
            and isinstance(value.get("tools"), list)
        ):
            result["tools"] = copy.deepcopy(value["tools"])
        return result

    def defer_images(self, value):
        if (
            isinstance(value, dict)
            and value.get("type") == "file"
            and isinstance(value.get("url"), str)
            and value["url"].startswith("data:image/")
        ):
            ref = super().defer_images({"type": "image_url", "image_url": {"url": value["url"]}})
            return {**value, "url": ref}
        if isinstance(value, dict) and value.get("type") in ["image_url", "input_image"]:
            if value["type"] == "input_image":
                url = value["image_url"]
                original = {**value, "image_url": None}
            else:
                url = value["image_url"]["url"]
                original = {**value, "image_url": {**value["image_url"], "url": None}}
            ref = super().defer_images({"type": "image_url", "image_url": {"url": url}})
            # Preserve detail/other transport attributes, unlike the historical logger.
            return {**ref, "original_part": original}
        return super().defer_images(value)

    def complete(self, request):
        from .common import digest

        with self.lock:
            request = copy.deepcopy(request)
            finalizing = False
            if self.max_actor_iterations and request.get("tools"):
                self.actor_iterations += 1
                remaining = max(0, self.max_actor_iterations - self.actor_iterations)
                reserve = min(5, max(1, self.max_actor_iterations // 5))
                report_tools = [
                    t
                    for t in request["tools"]
                    if t.get("function", {}).get("name") == "saas_browser_submit_object_report"
                ]
                if report_tools:
                    finalizing = remaining < reserve
                    if finalizing:
                        request["tools"] = report_tools
                        request["tool_choice"] = "auto"
                    request["messages"].append(
                        {
                            "role": "user",
                            "content": "Harness iteration budget: %d model calls remain after this call. " % remaining
                            + (
                                "Finalization phase: browser tools are disabled. Submit/correct the concise typed report from already captured evidence; after recorded:true finish."
                                if finalizing
                                else "Reserve the final %d calls for typed report submission and correction. Stop after persisted readback."
                                % reserve
                            ),
                        }
                    )
            index = len(self.calls)
            profile = self.config["models"]["executor"]
            record = {
                "call_index": index,
                "input": self.capture_view(self.defer_images(request)),
                "provider": copy.deepcopy(profile),
                "status": "running",
                "upstream_request_sent": False,
                "transport_mode": "buffered_sse" if request.get("stream") else "json",
            }
            self.calls.append(record)
            write(self.directory / "model_calls.json", self.calls)
            try:
                if self.terminal_error is not None:
                    raise self.terminal_error
                payload = actor_request(request, profile, self.config["max_tokens"])
                record["provider_input"] = self.capture_view(self.defer_images(payload))
                enforce_image_limit(payload, profile)
                record["upstream_request_sent"] = True
                body = post_json(self.config, profile["style"], payload)
                record["provider_response"] = self.capture_view(body)
                completion = actor_response(body, profile["style"], profile["model"])
                message = native_message(
                    completion["choices"][0]["message"], tools_available=bool(request.get("tools"))
                )
                require(len(message.get("tool_calls") or []) <= 32, "native tool batch exceeds 32 calls")
                if finalizing:
                    require(
                        all(
                            t["function"]["name"] == "saas_browser_submit_object_report"
                            for t in message.get("tool_calls") or []
                        ),
                        "finalization phase rejected non-report tool; no calls from this response were executed",
                    )
                completion["choices"][0]["message"] = message
                record.update(status="complete", output=self.capture_view(completion))
                self.protocol_failures.pop(digest(request), None)
                return completion
            except Exception as exc:
                if isinstance(exc, ModelError) and exc.code == "provider_refusal":
                    self.terminal_error = exc
                key = digest(request)
                self.protocol_failures[key] = self.protocol_failures.get(key, 0) + 1
                record.update(status="error", error=diagnostic(exc), protocol_attempt=self.protocol_failures[key])
                raise
            finally:
                write(self.directory / "model_calls.json", self.calls)

    def __enter__(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                raw = json.dumps(
                    {
                        "object": "list",
                        "data": [{"id": owner.config["models"]["executor"]["model"], "object": "model"}],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                if self.headers.get("Authorization") != "Bearer " + owner.local_key:
                    self.send_error(401)
                    return
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                request = {}
                try:
                    request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    value = owner.complete(request)
                except Exception as exc:
                    from .common import digest

                    status = 422 if owner.protocol_failures.get(digest(request), 0) >= 3 else 502
                    if isinstance(exc, ModelError) and exc.code == "provider_refusal":
                        status = 400
                    message = getattr(exc, "code", "native_model_protocol_error")
                    # Evidence persistence can fail before complete() records a
                    # call. A retryable 502 here made the CLI back off indefinitely.
                    if isinstance(exc, OSError) and exc.errno in {28, 122}:
                        status = 400
                        message = "evidence_storage_unavailable"
                    provider_code = str(getattr(exc, "diagnostics", {}).get("provider_code") or "").lower()
                    if (
                        isinstance(exc, ModelError)
                        and exc.status == 400
                        and (
                            getattr(exc, "diagnostics", {}).get("context_overflow")
                            or any(x in provider_code for x in ["context", "token_limit"])
                        )
                    ):
                        status = 400
                        message = "maximum context length exceeded; reduce the input"
                    raw = json.dumps({"error": {"message": message, "type": type(exc).__name__}}).encode()
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if request.get("stream"):
                    raw = (
                        "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in sse_chunks(value)).encode()
                        + b"data: [DONE]\n\n"
                    )
                    content_type = "text/event-stream"
                else:
                    raw = json.dumps(value).encode()
                    content_type = "application/json"
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = "http://127.0.0.1:%d/v1" % self.server.server_port
        return self


def actor_preflight(config, role, directory):
    """Authenticate text+vision+native tools with the actor's exact API profile."""
    import base64
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack("!I", len(data)) + kind + data + struct.pack("!I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack("!2I5B", 64, 64, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress((b"\x00" + b"\xff\xff\xff" * 64) * 64)) + chunk(b"IEND", b"")
    request = {
        "model": config["models"][role]["model"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Vision and structured-tool preflight. The image is a plain white square. Call v5_probe with ok=true, then stop.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()},
                    },
                ],
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "v5_probe",
                    "description": "Acknowledge transport readiness; no external action.",
                    "parameters": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
    }
    from pydantic import create_model

    from .native_reporting import Report

    arguments = create_model("ReportSubmissionArguments", report=(Report, ...)).model_json_schema()
    request["tools"].append(
        {
            "type": "function",
            "function": {
                "name": "saas_browser_submit_object_report",
                "description": "Schema compatibility probe only; do not call this report tool during preflight.",
                "parameters": arguments,
            },
        }
    )
    local = copy.deepcopy(config)
    local["models"]["executor"] = local["models"][role]
    probe_budget = config.get("actor_preflight_max_tokens", 2048)
    require(type(probe_budget) is int and probe_budget > 0, "invalid actor preflight token budget")
    local["max_tokens"] = min(config["max_tokens"], probe_budget)
    bridge = OpenCodeModelBridge(local, directory)
    response = bridge.complete(request)
    tools = response["choices"][0]["message"].get("tool_calls") or []
    require(
        len(tools) == 1
        and tools[0]["function"]["name"] == "v5_probe"
        and json.loads(tools[0]["function"]["arguments"]) == {"ok": True},
        "actor did not return the required native tool call",
    )
    return {
        "passed": True,
        "model": local["models"]["executor"],
        "vision": True,
        "native_tool_calls": True,
        "evidence_directory": str(directory),
    }
