# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/models.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/models.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Native frontier transports plus a loopback bridge for the unchanged benchmark runner."""

from __future__ import annotations

import base64
import contextlib
import fcntl
import hashlib
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .common import digest, require, write


DEFAULT_MODELS = {
    "gpt": {
        "model": os.environ.get("SAAS_EXPLORATION_MODEL", ""),
        "style": "responses",
        "temperature": 0.9,
        "reasoning_effort": "low",
    },
    "astra": {
        "model": os.environ.get("SAAS_RUBRIC_DESIGNER_MODEL", ""),
        "style": "chat/completions",
        "temperature": 0.9,
    },
    "goal_writer": {
        "model": os.environ.get("SAAS_RUBRIC_DESIGNER_MODEL", ""),
        "style": "chat/completions",
        "temperature": 0.9,
    },
    "executor": {
        "model": os.environ.get("SAAS_WORKFLOW_EXECUTOR_MODEL", ""),
        "style": "chat/completions",
        "reasoning_effort": "high",
    },
    "judge": {"model": os.environ.get("SAAS_RUBRIC_JUDGE_MODEL", ""), "style": "chat/completions"},
}


class ModelError(RuntimeError):
    def __init__(self, code, status=None, diagnostics=None):
        self.code, self.status, self.diagnostics = code, status, diagnostics or {}
        super().__init__(code)


def configuration():
    return {
        "base_url": os.environ.get("SAAS_MODEL_BASE_URL", ""),
        "api_key_env": os.environ.get("SAAS_MODEL_API_KEY_ENV", "SAAS_MODEL_API_KEY"),
        "models": __import__("copy").deepcopy(DEFAULT_MODELS),
        "timeout_seconds": 240,
        "max_tokens": 12000,
        "judge_max_chars": 8_000_000,
        "judge_max_images": 2000,
        "llm_judge_response_format": "binary_scores_v1",
        "sampling_compatibility": {
            "gpt": "Reasoning low; provider rejected none. Temperature is configurable.",
            "astra": "Chat completions with configurable temperature; no reasoning override is sent.",
        },
    }


@contextlib.contextmanager
def request_slot(config):
    """Shared-filesystem advisory locks cap simultaneous requests across nodes."""
    root = config.get("request_limit_directory")
    if not root:
        yield
        return
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + config.get("request_queue_timeout_seconds", 900)
    fd = None
    while fd is None:
        for index in range(config.get("max_provider_concurrent", 4)):
            candidate = open(root / ("slot_%02d.lock" % index), "a+")
            try:
                fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fd = candidate
                break
            except BlockingIOError:
                candidate.close()
        if fd is None:
            if time.monotonic() >= deadline:
                raise ModelError("provider_queue_timeout")
            time.sleep(0.2 + random.random() * 0.3)
    try:
        with open(root / "start.lock", "a+") as pacing:
            fcntl.flock(pacing, fcntl.LOCK_EX)
            pacing.seek(0)
            last = float(pacing.read() or 0)
            time.sleep(max(0, last + config.get("request_min_interval_seconds", 0.5) - time.time()))
            pacing.seek(0)
            pacing.truncate()
            pacing.write(str(time.time()))
            pacing.flush()
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        fd.close()


def safe_token(value):
    # Never persist raw provider text, URLs, headers, prompts or credentials.
    value = str(value or "")
    return value if re.fullmatch(r"[A-Za-z0-9_.:/-]{1,100}", value) else None


def post_json(config, style, payload):
    key = os.environ.get(config["api_key_env"])
    if not key:
        raise ModelError("api_key_missing")
    request = urllib.request.Request(
        config["base_url"].rstrip("/") + "/" + style,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    attempts = config.get("transport_attempts", 4)
    for attempt in range(attempts):
        retry_after = None
        try:
            with request_slot(config):
                with urllib.request.urlopen(request, timeout=config["timeout_seconds"]) as response:
                    return json.load(response)
        except urllib.error.HTTPError as exc:
            raw = exc.read(16384)
            details = {
                "attempt": attempt + 1,
                "style": style,
                "model": payload.get("model"),
                "response_bytes_read": len(raw),
                "response_sha256": hashlib.sha256(raw).hexdigest(),
                "request_id": safe_token(exc.headers.get("x-request-id") or exc.headers.get("request-id")),
            }
            try:
                body = json.loads(raw)
                error = body.get("error", {})
                if isinstance(error, dict):
                    details["provider_code"] = safe_token(error.get("code"))
                    details["provider_type"] = safe_token(error.get("type"))
                    message = str(error.get("message") or "").lower()
                    details["context_overflow"] = exc.code == 400 and any(
                        term in message
                        for term in [
                            "maximum context length",
                            "context window",
                            "context_length_exceeded",
                            "too many input tokens",
                        ]
                    )
            except (ValueError, AttributeError):
                pass
            after = exc.headers.get("Retry-After")
            if after:
                try:
                    retry_after = float(after)
                except ValueError:
                    try:
                        retry_after = parsedate_to_datetime(after).timestamp() - time.time()
                    except (ValueError, TypeError):
                        pass
            if exc.code not in [408, 429, 500, 502, 503, 504] or attempt == attempts - 1:
                raise ModelError("upstream_http_error", exc.code, details) from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == attempts - 1:
                raise ModelError(
                    "upstream_transport_error",
                    diagnostics={"attempts": attempts, "style": style, "model": payload.get("model")},
                ) from None
        except (ValueError, UnicodeError):
            raise ModelError("upstream_invalid_json") from None
        time.sleep(
            min(120, max(0, retry_after)) if retry_after is not None else min(45, 2 ** (attempt + 1)) + random.random()
        )


def to_native(request, profile, max_tokens):
    """Translate text/image messages only; fail rather than silently dropping tools."""
    require(not request.get("tools") and not request.get("stream"), "tools/stream transport unsupported")
    style = profile["style"]
    messages = []
    for message in request["messages"]:
        require(message["role"] in ["system", "developer", "user", "assistant"], "unsupported message role")
        require(not message.get("tool_calls"), "tool call messages unsupported")
        content = message.get("content", "")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        require(isinstance(parts, list), "message content must be text or parts")
        converted = []
        for part in parts:
            if part["type"] == "text":
                kind = (
                    ("output_text" if message["role"] == "assistant" else "input_text")
                    if style == "responses"
                    else "text"
                )
                converted.append({"type": kind, "text": part["text"]})
            elif part["type"] == "image_url":
                url = part["image_url"]["url"]
                if style == "responses":
                    converted.append(
                        {
                            "type": "input_image",
                            "image_url": url,
                            **({"detail": part["image_url"]["detail"]} if "detail" in part["image_url"] else {}),
                        }
                    )
                elif style == "messages":
                    require(
                        url.startswith("data:image/") and ";base64," in url,
                        "Messages transport requires inline screenshot bytes",
                    )
                    mime, encoded = url[5:].split(";base64,", 1)
                    converted.append(
                        {"type": "image", "source": {"type": "base64", "media_type": mime, "data": encoded}}
                    )
                else:
                    converted.append(part)
            else:
                raise ValueError("unsupported content part: " + str(part["type"]))
        messages.append({"role": message["role"], "content": converted})
    tokens = min(int(request.get("max_completion_tokens") or request.get("max_tokens") or max_tokens), max_tokens)
    sampling = {"temperature": profile["temperature"]} if "temperature" in profile else {}
    if style == "responses":
        return {
            **sampling,
            "model": profile["model"],
            "input": messages,
            "max_output_tokens": tokens,
            "reasoning": {"effort": profile.get("reasoning_effort", "medium")},
        }
    if style == "messages":
        systems = [
            p["text"]
            for m in messages
            if m["role"] in ["system", "developer"]
            for p in m["content"]
            if p["type"] == "text"
        ]
        require(
            all(p["type"] == "text" for m in messages if m["role"] in ["system", "developer"] for p in m["content"]),
            "system images unsupported",
        )
        return {
            **sampling,
            "model": profile["model"],
            **({"system": "\n".join(systems)} if any(s.strip() for s in systems) else {}),
            "messages": [m for m in messages if m["role"] not in ["system", "developer"]],
            "max_tokens": tokens,
        }
    require(style == "chat/completions", "unknown API style")
    return {
        **sampling,
        "model": profile["model"],
        "messages": messages,
        "max_tokens": tokens,
        **({"reasoning_effort": profile.get("reasoning_effort", "low")} if "kimi" in profile["model"].lower() else {}),
    }


def from_native(body, style, model):
    require(isinstance(body, dict) and not body.get("error"), "provider failure")
    if body.get("stop_reason") == "refusal":
        raise ModelError("provider_refusal", diagnostics={"stop_reason": "refusal"})
    if style == "chat/completions":
        return body
    if style == "responses":
        text = "\n".join(
            p["text"]
            for m in body.get("output", [])
            if m.get("type") == "message"
            for p in m.get("content", [])
            if p.get("type") == "output_text"
        ) or body.get("output_text", "")
        finish = "length" if body.get("status") == "incomplete" else "stop"
        require(body.get("status") != "failed", "provider failed")
        usage = body.get("usage", {})
    else:
        text = "\n".join(p["text"] for p in body.get("content", []) if p.get("type") == "text")
        finish = "length" if body.get("stop_reason") == "max_tokens" else "stop"
        usage = body.get("usage", {})
    require(isinstance(text, str) and text.strip(), "provider returned no visible text")
    return {
        "id": body.get("id") or "gg-" + digest(text)[:16],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
        },
    }


def decode_json(completion):
    choice = completion["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ModelError("completion_truncated")
    text = choice["message"]["content"].strip()
    if text.startswith("```json\n") and text.endswith("\n```"):
        text = text[8:-4]
    try:
        result = json.loads(text)
    except (ValueError, TypeError):
        raise ModelError("completion_invalid_json") from None
    require(isinstance(result, dict), "completion must be an object")
    return result


class ModelClient:
    def __init__(self, config):
        self.config = config

    def __call__(self, *, role, prompt, images):
        parts = [{"type": "text", "text": prompt}]
        for path in images:
            raw = Path(path).read_bytes()
            mime = (
                "image/jpeg"
                if raw.startswith(b"\xff\xd8")
                else "image/webp"
                if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP"
                else "image/png"
            )
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": "data:" + mime + ";base64," + base64.b64encode(raw).decode()},
                }
            )
        profile = self.config["models"][role]
        native = to_native({"messages": [{"role": "user", "content": parts}]}, profile, self.config["max_tokens"])
        return decode_json(
            from_native(post_json(self.config, profile["style"], native), profile["style"], profile["model"])
        )


def redact(value, secrets):
    if isinstance(value, str):
        ordered = sorted(set(s for s in secrets if s), key=lambda s: (-len(s), s))
        if not ordered:
            return value
        tokens = {secret: "<credential-redacted:%d>" % (i + 1) for i, secret in enumerate(ordered)}
        # Distinct opaque ordinals preserve change/equality relationships without
        # retaining credentials or guessable hashes. Never reprocess replacements.
        pattern = r"(?P<masked><credential-redacted(?::[0-9]+)?>)|" + "|".join(re.escape(s) for s in ordered)
        return re.sub(pattern, lambda m: m[0] if m.group("masked") else tokens[m[0]], value)
    if isinstance(value, dict):
        # Hash-addressed evidence identity must remain resolvable even if a
        # short app password happens to occur inside its hexadecimal hash.
        result = {}
        for k, v in value.items():
            if k == "arguments" and isinstance(v, str):
                # Tool arguments are JSON, not prose: redact values without
                # changing keys, numeric literals or JSON escaping.
                try:
                    parsed = json.loads(v)
                except ValueError:
                    result[k] = redact(v, secrets)  # retain rejected partial JSON
                else:
                    result[k] = json.dumps(redact(parsed, secrets), ensure_ascii=False)
            else:
                result[k] = (
                    v if k in {"sha256", "path", "relative_path"} or k.endswith("_sha256") else redact(v, secrets)
                )
        return result
    if isinstance(value, list):
        return [redact(v, secrets) for v in value]
    return value


class BrowserModelBridge:
    """Provider-only adapter; actions still run in saas_bench.agent/browser-use.

    All incoming calls, including parse-recovery calls, are retained with their
    complete contexts and image references. No context/image sampling occurs.
    """

    def __init__(self, config, directory, secrets=()):
        self.config, self.directory, self.secrets = config, Path(directory), secrets
        self.directory.mkdir(parents=True, exist_ok=True)
        self.calls = []
        self.lock = threading.Lock()
        self.terminal_error = None
        self.terminal_error_call_index = None
        self.local_key = __import__("secrets").token_hex(24)

    def defer_images(self, value):
        if isinstance(value, dict) and value.get("type") == "image_url":
            url = value["image_url"]["url"]
            require(url.startswith("data:image/") and ";base64," in url, "browser screenshots must be inline")
            raw = base64.b64decode(url.split(";base64,", 1)[1], validate=True)
            mime = url[5:].split(";", 1)[0]
            require(mime in ["image/png", "image/jpeg", "image/webp"], "unsupported screenshot MIME type")
            extension = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}[mime]
            sha = hashlib.sha256(raw).hexdigest()
            path = self.directory / "images" / (sha + extension)
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                path.write_bytes(raw)
            return {"type": "image_reference", "path": str(path.resolve()), "sha256": sha}
        if isinstance(value, dict):
            return {k: self.defer_images(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.defer_images(v) for v in value]
        return value

    def complete(self, request):
        with self.lock:
            index = len(self.calls)
            record = {
                "call_index": index,
                "input": redact(self.defer_images(request), self.secrets),
                "status": "running",
            }
            self.calls.append(record)
            write(self.directory / "model_calls.json", self.calls)
            try:
                profile = self.config["models"]["executor"]
                record["provider"] = __import__("copy").deepcopy(profile)
                record["upstream_request_sent"] = False
                if self.terminal_error is not None:
                    record["terminal_error_call_index"] = self.terminal_error_call_index
                    raise self.terminal_error
                native = to_native(request, profile, self.config["max_tokens"])
                record["native_request_metadata"] = {
                    k: v for k, v in native.items() if k not in ["messages", "input", "system"]
                }
                record["upstream_request_sent"] = True
                body = post_json(self.config, profile["style"], native)
                # Retain the provider response even if conversion fails. This
                # also preserves thinking blocks and provider usage metadata.
                record["provider_response"] = redact(body, self.secrets)
                completion = from_native(body, profile["style"], profile["model"])
                record.update(status="complete", output=redact(completion, self.secrets), provider=profile)
                return completion
            except Exception as exc:
                if isinstance(exc, ModelError) and exc.code == "provider_refusal" and self.terminal_error is None:
                    self.terminal_error = exc
                    self.terminal_error_call_index = index
                record.update(
                    status="error", error=__import__(__package__ + ".common", fromlist=["diagnostic"]).diagnostic(exc)
                )
                raise
            finally:
                write(self.directory / "model_calls.json", self.calls)

    def __enter__(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.headers.get("Authorization") != "Bearer " + owner.local_key:
                    self.send_error(401)
                    return
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                try:
                    request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    value = owner.complete(request)
                    status = 200
                except Exception as exc:
                    status = 400 if isinstance(exc, ModelError) and exc.code == "provider_refusal" else 502
                    value = {
                        "error": {"message": getattr(exc, "code", "model_bridge_error"), "type": type(exc).__name__}
                    }
                raw = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = "http://127.0.0.1:%d/v1" % self.server.server_port
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
