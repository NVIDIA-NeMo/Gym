# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the selected Sol scoring profile and preserve its assessment receipts."""

import asyncio
import json
import os
import shutil
from itertools import count
from pathlib import Path

import jsonschema
from aiohttp import ClientConnectorError, ClientError, ClientTimeout, ConnectionTimeoutError

from benchmarks.non_agentic_if.prepare import private_directory, records, write_private_bytes
from nemo_gym.client import request
from nemo_gym.core import JUDGE_FAILED

from .delivery import POLICIES, PROTOCOL, canonical_bytes, canonical_hash
from .scoring import validate_review


MODEL = "gpt-6.2-sol"
DIRECT_CODEX_PROFILE = "direct_codex_v1"
INFERENCE_HUB_PROFILE = "inference_hub_v1"
HUB_ENDPOINT = "https://inference-api.nvidia.com/v1/chat/completions"
HUB_MODEL = "openai/openai/gpt-6.2-sol"
HUB_KEY_ENV = "NON_AGENTIC_IF_JUDGE_API_KEY"
REASONING = "medium"
MAX_REVIEW_ATTEMPTS = 4
MAX_REQUESTS_PER_INVOCATION = 4
HUB_ACCESS_ERRORS = {401, 403, 404}
HUB_RETRYABLE_CLIENT_ERRORS = HUB_ACCESS_ERRORS | {408, 429}
DISABLED_FEATURES = (
    "shell_tool",
    "multi_agent",
    "sleep_tool",
    "skill_search",
    "skill_mcp_dependency_install",
    "memories",
    "apps",
    "plugins",
)


class DeferredJudgeError(RuntimeError):
    """A receipted transport failure can be retried from the saved policy answer."""

    failure_kind = JUDGE_FAILED


def judge_settings(profile: str) -> dict[str, str]:
    """Identify the judge independently of the credential used to access it."""
    if profile == DIRECT_CODEX_PROFILE:
        return {"profile": profile, "model": MODEL, "reasoning_effort": REASONING, "verbosity": "low"}
    if profile == INFERENCE_HUB_PROFILE:
        return {"profile": profile, "model": HUB_MODEL, "reasoning_effort": REASONING, "endpoint": HUB_ENDPOINT}
    raise ValueError(f"Unknown Non-Agentic IF judge profile: {profile}")


def check_judge_configuration(profile: str) -> dict[str, str]:
    """Check the selected transport before generating policy responses."""
    settings = judge_settings(profile)
    if profile == DIRECT_CODEX_PROFILE:
        if shutil.which("codex") is None:
            raise ValueError("Direct GPT-6.2 Sol grading requires the Codex CLI")
    elif os.getenv("NON_AGENTIC_IF_JUDGE_ENDPOINT", HUB_ENDPOINT) != HUB_ENDPOINT or not os.getenv(HUB_KEY_ENV):
        raise ValueError(f"Inference Hub grading requires the approved endpoint and {HUB_KEY_ENV}")
    return settings


async def check_judge_access(profile: str) -> None:
    """Check judge access before spending a policy generation."""
    if profile == DIRECT_CODEX_PROFILE:
        process = await asyncio.create_subprocess_exec(
            "codex", "login", "status", stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
        )
        try:
            exit_code = await asyncio.wait_for(process.wait(), timeout=30)
        except (TimeoutError, asyncio.CancelledError):
            if process.returncode is None:
                process.kill()
                await process.wait()
            raise
        if exit_code:
            raise ValueError("Direct GPT-6.2 Sol grading requires an authenticated Codex CLI")
        return
    response = await request(
        "GET",
        HUB_ENDPOINT.removesuffix("/chat/completions") + "/models",
        headers={"Authorization": "Bearer " + os.environ[HUB_KEY_ENV]},
        timeout=ClientTimeout(total=30),
        allow_redirects=False,
        _max_num_tries=1,
        _resend_after_disconnect=False,
    )
    async with response:
        if response.status != 200:
            raise ValueError(f"Inference Hub model access check returned HTTP {response.status}")
        models = json.loads(await response.read())["data"]
    if not any(model.get("id") == HUB_MODEL for model in models):
        raise ValueError("The configured Inference Hub credential cannot access GPT-6.2 Sol")


def _spent_quota(status: int | None, attempt: Path) -> bool:
    if status not in {422, 429}:
        return False
    try:
        body = json.loads((attempt / "hub-response.json").read_bytes())
    except (ValueError, FileNotFoundError):
        return False
    error = body.get("error") if isinstance(body, dict) else None
    return isinstance(error, dict) and any(
        error.get(key) in ("budget_exceeded", "insufficient_quota") for key in ("code", "type")
    )


async def _hub_review(prompt: str, schema: dict, attempt: Path) -> dict:
    body = {
        "model": HUB_MODEL,
        "reasoning_effort": REASONING,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "non_agentic_if_strict_review", "strict": True, "schema": schema},
        },
    }
    response = await request(
        "POST",
        HUB_ENDPOINT,
        headers={"Authorization": "Bearer " + os.environ[HUB_KEY_ENV]},
        json=body,
        timeout=ClientTimeout(total=1800, connect=60),
        allow_redirects=False,
        _max_num_tries=1,
        _resend_after_disconnect=False,
    )
    async with response:
        status = response.status
        write_private_bytes(attempt / "http-status", f"{status}\n".encode())
        try:
            raw = await response.read()
        except (ClientError, TimeoutError) as error:
            # Error headers establish non-delivery even if the error body was truncated.
            if 300 <= status < 600:
                raise ValueError(f"Inference Hub returned HTTP {status}") from error
            raise
    write_private_bytes(attempt / "hub-response.json", raw)
    if status != 200:
        raise ValueError(f"Inference Hub returned HTTP {status}")
    return _hub_response(raw)


def _hub_response(raw: bytes) -> dict:
    completion = json.loads(raw)
    if completion["model"] != HUB_MODEL:
        raise ValueError("Inference Hub returned an unexpected judge model")
    (choice,) = completion["choices"]
    message = choice["message"]
    if (
        choice["finish_reason"] != "stop"
        or choice.get("native_finish_reason") == "repetition"
        or choice.get("stop_reason") == "repetition_detected"
        or message["role"] != "assistant"
        or any(message.get(field) for field in ("refusal", "tool_calls", "function_call"))
    ):
        raise ValueError("Incomplete or unsupported judge response")
    return json.loads(message["content"])


def _judge_command(schema: Path, output: Path) -> list[str]:
    command = [
        "codex",
        "exec",
        "--ephemeral",
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--ignore-rules",
        "--model",
        MODEL,
        "-c",
        'model_reasoning_effort="medium"',
        "-c",
        'model_verbosity="low"',
        "-c",
        'web_search="disabled"',
        "-c",
        "model_context_window=1050000",
        "-c",
        "model_auto_compact_token_limit=1040000",
    ]
    command.extend(option for feature in DISABLED_FEATURES for option in ("--disable", feature))
    return [
        *command,
        "--enable",
        "skip_host_skill_discovery",
        "--sandbox",
        "read-only",
        "--output-schema",
        str(schema),
        "--output-last-message",
        str(output),
        "--json",
        "--color",
        "never",
        "-",
    ]


def _validated_event_log(path: Path) -> None:
    turns = {"turn.started": 0, "turn.completed": 0}
    for event in records(path):
        kind = event["type"]
        item = event.get("item", {}).get("type")
        if kind in turns:
            turns[kind] += 1
        if kind == "item.completed" and item == "error" and turns["turn.started"] == 0:
            warning = event["item"].get("message", "")
            if warning.startswith("Under-development features enabled: skip_host_skill_discovery."):
                continue
        if "compact" in kind or item not in (None, "reasoning", "agent_message") or kind in {"error", "turn.failed"}:
            raise ValueError("Unusable judge event log")
    if set(turns.values()) != {1}:
        raise ValueError("Judge must complete one tool-free turn")


async def _codex_review(prompt: str, schema_path: Path, response_path: Path) -> dict:
    attempt = response_path.parent
    neutral = attempt / "cwd"
    neutral.mkdir(mode=0o700)
    events_path = attempt / "events.jsonl"
    with events_path.open("xb") as events, (attempt / "stderr.log").open("xb") as errors:
        process = await asyncio.create_subprocess_exec(
            *_judge_command(schema_path, response_path),
            cwd=neutral,
            stdin=asyncio.subprocess.PIPE,
            stdout=events,
            stderr=errors,
        )
        try:
            await asyncio.wait_for(process.communicate(prompt.encode()), timeout=1800)
        except (TimeoutError, asyncio.CancelledError):
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
    if process.returncode != 0:
        raise ValueError("Judge command failed")
    _validated_event_log(events_path)
    return json.loads(response_path.read_bytes())


async def assess(
    payload: dict, asset_directory: Path, evidence_directory: Path, *, profile: str = DIRECT_CODEX_PROFILE
) -> dict:
    """Return an assessed grade or an explicit unscored result, including on interrupted resume."""
    rubric_name, schema_name, _, _ = POLICIES[payload["policy_version"].removeprefix(PROTOCOL)]
    schema_path = asset_directory / schema_name
    schema = json.loads(schema_path.read_bytes())
    prompt = (asset_directory / rubric_name).read_text() + "\nUNTRUSTED EVALUATION PAYLOAD:\n"
    prompt += json.dumps(payload, ensure_ascii=False)
    root = private_directory(evidence_directory)
    binding = {
        "payload_sha256": canonical_hash(payload),
        "prompt_sha256": canonical_hash(prompt),
        **judge_settings(profile),
    }
    result_file = root / "result.json"
    # Replay the attempt receipts even if the summary was written before an interruption.
    cached = json.loads(result_file.read_bytes()) if result_file.exists() else None
    if result_file.exists() and (not isinstance(cached, dict) or cached.get("binding") != binding):
        raise ValueError("Saved judge result has a different input binding")

    attempts = {path.name for path in root.glob("attempt-*")}
    if attempts != {f"attempt-{n + 1}" for n in range(len(attempts))}:
        raise RuntimeError("Saved judge attempt sequence has a gap")
    reviews = requests = 0
    for number in count(1):
        if reviews >= MAX_REVIEW_ATTEMPTS:
            result = {"binding": binding, "grade": None, "status": "technical_attempts_exhausted"}
            break
        attempt = root / f"attempt-{number}"
        response_path = attempt / "response.json"
        saved = attempt / "binding.json"
        status_path = attempt / "http-status"
        recovering = False
        if cached is not None and not attempt.is_dir():
            raise RuntimeError("Saved judge result is missing its attempt")
        if requests >= MAX_REQUESTS_PER_INVOCATION:
            raise DeferredJudgeError("Judge request retry budget reached. Resume to grade the saved policy response.")
        try:
            attempt.mkdir(mode=0o700)
        except FileExistsError:
            # An interrupted request may have reached the judge. Keep its receipts for recovery.
            if not saved.is_file():
                return {"binding": binding, "grade": None, "status": "interrupted_assessment"}
            if json.loads(saved.read_bytes()) != binding:
                raise ValueError("Existing judge attempt has a different input binding")
            status = int(status_path.read_text()) if status_path.is_file() else None
            if profile == INFERENCE_HUB_PROFILE and response_path.exists() and status != 200:
                raise RuntimeError("Saved judge response has no successful HTTP receipt")
            if _spent_quota(status, attempt):
                continue
            if status is not None and 300 <= status < 500 and status not in HUB_RETRYABLE_CLIENT_ERRORS:
                result = {"binding": binding, "grade": None, "status": "judge_rejected_request", "attempt": number}
                break
            if (attempt / "not-dispatched").exists():
                continue
            if (attempt / "technical-failure").exists() or (status is not None and status != 200):
                if status is None or 200 <= status < 300:
                    reviews += 1
                continue
            if not response_path.is_file():
                return {"binding": binding, "grade": None, "status": "interrupted_assessment"}
            recovering = True
        else:
            requests += 1
            write_private_bytes(saved, canonical_bytes(binding) + b"\n")
        try:
            if recovering:
                if profile == DIRECT_CODEX_PROFILE:
                    _validated_event_log(attempt / "events.jsonl")
                response = json.loads(response_path.read_bytes())
                if profile == INFERENCE_HUB_PROFILE and response != _hub_response(
                    (attempt / "hub-response.json").read_bytes()
                ):
                    raise RuntimeError("Saved judge response differs from the Hub receipt")
            elif profile == INFERENCE_HUB_PROFILE:
                try:
                    response = await _hub_review(prompt, schema, attempt)
                except (ClientConnectorError, ConnectionTimeoutError) as error:
                    (attempt / "not-dispatched").touch()
                    raise DeferredJudgeError(
                        "Judge connection failed before dispatch. Resume the saved answer."
                    ) from error
                except (ClientError, TimeoutError):
                    return {"binding": binding, "grade": None, "status": "interrupted_assessment"}
                write_private_bytes(response_path, canonical_bytes(response) + b"\n")
            else:
                response = await _codex_review(prompt, schema_path, response_path)
            validated = validate_review(response, payload, schema)
        except (OSError, TimeoutError, TypeError, ValueError, KeyError, jsonschema.ValidationError):
            if recovering:
                return {"binding": binding, "grade": None, "status": "interrupted_assessment"}
            (attempt / "technical-failure").touch(exist_ok=False)
            if status_path.is_file():
                status = int(status_path.read_text())
                if _spent_quota(status, attempt):
                    raise RuntimeError("Inference Hub judge quota exhausted. Resume when quota is available.")
                if status in HUB_ACCESS_ERRORS:
                    raise RuntimeError(
                        "Inference Hub denied judge access. Verify the credential and model access, then resume."
                    )
                if 300 <= status < 500 and status not in HUB_RETRYABLE_CLIENT_ERRORS:
                    result = {"binding": binding, "grade": None, "status": "judge_rejected_request", "attempt": number}
                    break
                if status == 429:
                    if requests >= MAX_REQUESTS_PER_INVOCATION:
                        raise RuntimeError("Inference Hub rate limit persisted. Resume when quota is available.")
                    await asyncio.sleep(65)
                if 200 <= status < 300:
                    reviews += 1
            else:
                reviews += 1
        else:
            if validated["status"] == "validation_error":
                (attempt / "technical-failure").touch(exist_ok=False)
                reviews += 1
                continue
            result = {
                "binding": binding,
                "grade": validated["grade"],
                "response": response,
                "attempt": number,
                "status": validated["status"],
            }
            break
    if cached is not None:
        if cached != result:
            raise RuntimeError("Saved judge result differs from its verified attempt")
    else:
        write_private_bytes(result_file, canonical_bytes(result) + b"\n")
    return result
