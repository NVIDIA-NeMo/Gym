# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""LiteLLM proxy model server.

Startup verifies the proxy version through ``GET /health/readiness/details``. Virtual keys
scoped to ``llm_api_routes`` get 401/403 there, so the fallback reads the proxy's
``x-litellm-version`` response header from a one-token ``POST /v1/responses`` against the
configured model. ``GET /v1/models`` is not usable for this: real deployments answer it
without the header (only LLM-call responses carry it). ``POST /v1/chat/completions`` is not
used either: its error path omits the header (LiteLLM 1.105.x), so a model-side 4xx would
block startup even on a safe proxy, whereas the Responses API error path keeps it. The probe
is a billed one-token call; operators who object to it can instead grant the key the health
route.
"""

import asyncio
import logging
import re
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional
from uuid import uuid4

from fastapi import FastAPI

from nemo_gym.client import request
from nemo_gym.core import (
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.models import Body, ChatCompletionsConverter
from nemo_gym.models.chat_completions_converter import _usage_detail
from nemo_gym.trajectory import extract_cache_write_tokens
from responses_api_models.openai_model.app import SimpleModelServer, SimpleModelServerConfig


logger = logging.getLogger(__name__)

_SENSITIVE_HEADER_RE = re.compile(r"('(?:Authorization|x-litellm-key)': ')[^']*(')", re.IGNORECASE)
_SENSITIVE_COOKIE_RE = re.compile(r"('(?:Set-)?Cookie': ')[^']*(')", re.IGNORECASE)
_PROXY_CHECK_TIMEOUT_SECONDS = 5.0
_CHAT_COMPLETION_CONVERTER = ChatCompletionsConverter(
    return_token_id_information=False,
    uses_reasoning_parser=False,
)


def _sanitize_error(e: Exception) -> str:
    """Strip sensitive headers (API keys, cookies) from error repr for safe logging."""
    msg = repr(e)
    msg = _SENSITIVE_HEADER_RE.sub(r"\1[REDACTED]\2", msg)
    msg = _SENSITIVE_COOKIE_RE.sub(r"\1[REDACTED]\2", msg)
    return msg


def _input_tokens_details(cached_tokens: Optional[int], cache_write_tokens: Optional[int]) -> Dict[str, Any]:
    # A cache-write count is added only when reported, so other providers' usage stays as it was.
    details: Dict[str, Any] = {"cached_tokens": cached_tokens}
    if cache_write_tokens is not None:
        details["cache_write_tokens"] = cache_write_tokens
    return details


def _normalize_to_response(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a LiteLLM proxy response to the Responses API format.

    LiteLLM proxies have known quirks when proxying /v1/responses:
    1. They may return ``reasoning.effort = "none"`` (string) instead of ``null``.
    2. In native responses, LiteLLM may return null/missing ``input_tokens_details``
       and ``output_tokens_details`` in usage, missing ``summary`` on reasoning items,
       or ``type="output_text"`` instead of ``"reasoning_text"`` in reasoning content.
    3. They may downgrade the call to chat completions internally and return
       ``object="chat.completion"`` instead of ``"response"``.
    """
    # Fix fields that cause validation errors even in native response format.
    reasoning = data.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort") == "none":
        reasoning["effort"] = None

    usage = data.get("usage")
    if isinstance(usage, dict):
        if "input_tokens" not in usage and "prompt_tokens" in usage:
            usage["input_tokens"] = usage["prompt_tokens"]
        if "output_tokens" not in usage and "completion_tokens" in usage:
            usage["output_tokens"] = usage["completion_tokens"]
        if "total_tokens" not in usage and ("input_tokens" in usage or "output_tokens" in usage):
            usage["total_tokens"] = (usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0)

        cache_write_tokens = extract_cache_write_tokens(usage)
        if not isinstance(usage.get("input_tokens_details"), dict):
            cached_tokens = _usage_detail(
                usage,
                "prompt_tokens_details",
                "cached_tokens",
                "cached_input_tokens",
                "cache_read_input_tokens",
            )
            usage["input_tokens_details"] = _input_tokens_details(cached_tokens, cache_write_tokens)
        else:
            details = usage["input_tokens_details"]
            details.setdefault("cached_tokens", None)
            # The model-call record reads this payload with the same lookup; serve the count it records.
            if cache_write_tokens is not None or "cache_write_tokens" in details:
                details["cache_write_tokens"] = cache_write_tokens

        if not isinstance(usage.get("output_tokens_details"), dict):
            reasoning_tokens = _usage_detail(
                usage,
                "completion_tokens_details",
                "reasoning_tokens",
                "reasoning_output_tokens",
            )
            usage["output_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
        elif "reasoning_tokens" not in usage["output_tokens_details"]:
            usage["output_tokens_details"]["reasoning_tokens"] = None

    output = data.get("output")
    if isinstance(output, list):
        for item in output:
            if isinstance(item, dict) and item.get("type") == "reasoning":
                if item.get("summary") is None:
                    item["summary"] = []
                content = item.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "output_text":
                            part["type"] = "reasoning_text"

    if data.get("object") != "chat.completion":
        return data

    logger.info("Normalizing chat.completion response to Responses API format")

    usage = data.get("usage", {}) or {}
    input_tokens = usage.get("input_tokens", 0) or usage.get("prompt_tokens", 0)
    output_tokens = usage.get("output_tokens", 0) or usage.get("completion_tokens", 0)
    total_tokens = usage.get("total_tokens", 0) or (input_tokens + output_tokens)
    cached_tokens = _usage_detail(
        usage,
        "prompt_tokens_details",
        "cached_tokens",
        "cached_input_tokens",
        "cache_read_input_tokens",
    )
    if cached_tokens is None:
        cached_tokens = _usage_detail(usage, "input_tokens_details", "cached_tokens")
    reasoning_tokens = _usage_detail(
        usage,
        "completion_tokens_details",
        "reasoning_tokens",
        "reasoning_output_tokens",
    )

    selected_choice: Optional[Dict[str, Any]] = None
    output = data.get("output")
    if not isinstance(output, list) or not output:
        output = None
        for choice in data.get("choices", []):
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if not isinstance(message, dict):
                continue
            selected_choice = choice
            output = [
                item.model_dump(exclude_none=True)
                for item in _CHAT_COMPLETION_CONVERTER.postprocess_assistant_message_dict(message)
            ]
            if output:
                break

    if output is None:
        output = [
            {
                "id": f"msg_{uuid4().hex}",
                "content": [{"annotations": [], "text": "", "type": "output_text", "logprobs": None}],
                "role": "assistant",
                "status": "completed",
                "type": "message",
            }
        ]

    status = data.get("status")
    incomplete_details = data.get("incomplete_details")
    if status is None and incomplete_details is None:
        finish_reason = selected_choice.get("finish_reason") if selected_choice is not None else None
        if finish_reason == "length":
            incomplete_details = {"reason": "max_output_tokens"}
        elif finish_reason == "content_filter":
            incomplete_details = {"reason": "content_filter"}
        status = "incomplete" if incomplete_details is not None else "completed"

    return {
        "id": data.get("id", ""),
        "created_at": data.get("created_at", data.get("created", 0)),
        "model": data.get("model", ""),
        "object": "response",
        "output": output,
        "status": status,
        "incomplete_details": incomplete_details,
        "parallel_tool_calls": data.get("parallel_tool_calls", False),
        "tool_choice": data.get("tool_choice", "auto"),
        "tools": data.get("tools", []),
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "input_tokens_details": _input_tokens_details(cached_tokens, extract_cache_write_tokens(usage)),
            "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


# Versions with credential-harvesting malware (supply chain incident, March 2026).
# https://docs.litellm.ai/blog/security-update-march-2026
_COMPROMISED_VERSIONS = frozenset({"1.82.7", "1.82.8"})
_MIN_SAFE_VERSION = "1.83.0"
_MIN_SAFE_VERSION_TUPLE = (1, 83, 0)
_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(.*)$")
# Virtual keys scoped to ``llm_api_routes`` cannot call the health route; fall back to the
# ``x-litellm-version`` response header that the proxy attaches to LLM-call responses. Non-LLM
# routes such as ``/v1/models`` answer without it, so the probe is a one-token LLM call. It goes
# to ``/v1/responses`` rather than ``/v1/chat/completions``: the chat-completion exception path
# drops the header (LiteLLM 1.105.x), the Responses API exception path keeps it.
_HEALTH_FORBIDDEN_STATUSES = frozenset({401, 403})
_VERSION_HEADER = "x-litellm-version"
_ALLOWED_VERSION_SUFFIX_RE = re.compile(r"^(?:|-stable(?:\.patch\.\d+)?|\.post\d+)$")


def _parse_litellm_version(version: str) -> tuple[int, int, int]:
    version = version.strip()
    match = _VERSION_RE.match(version)
    if not match:
        raise ValueError(f"Unsupported LiteLLM version format: {version!r}")

    suffix = match.group(4)
    if not _ALLOWED_VERSION_SUFFIX_RE.match(suffix):
        raise ValueError(f"Unsupported LiteLLM version suffix: {suffix!r}")

    return tuple(int(part) for part in match.groups()[:3])


class LiteLLMModelServerConfig(SimpleModelServerConfig):
    pass


class LiteLLMModelServer(SimpleModelServer):
    config: LiteLLMModelServerConfig

    async def _version_from_probe_header(self, base_url: str, headers: Dict[str, str]) -> str:
        """Read ``x-litellm-version`` from a one-token ``POST /v1/responses`` when the health route is forbidden.

        LiteLLM virtual keys scoped to ``llm_api_routes`` get 401/403 on
        ``/health/readiness/details``. The proxy attaches ``x-litellm-version`` to LLM-call
        responses only (``GET /v1/models`` answers without it), so probe the configured model
        with the cheapest possible Responses API call. The header is read whatever the HTTP
        status is: a model-side 4xx (for example a thinking model rejecting a one-token budget)
        still carries the proxy header on this route. Only a missing header or a transport
        failure fails closed.

        Chat completions is deliberately not used. In LiteLLM 1.105.x the chat-completion
        exception path omits the version argument to the error handler, so a model-side 4xx on
        ``POST /v1/chat/completions`` answers without ``x-litellm-version`` and would block
        startup even when the proxy version is safe. The ``/v1/responses`` exception path passes
        the version, so its error responses keep the header.
        """
        probe_url = f"{base_url}/v1/responses"
        probe_body = {
            "model": self.config.openai_model,
            "input": "ping",
            "max_output_tokens": 1,
        }
        logger.warning(
            "LiteLLM proxy health route is forbidden for this key; sending a billed one-token POST /v1/responses "
            "probe (%s, model=%s, max_output_tokens=1) to read the %s header. "
            "Grant the key the health route to avoid it.",
            probe_url,
            self.config.openai_model,
            _VERSION_HEADER,
        )
        resp = await asyncio.wait_for(
            request("POST", probe_url, _internal=True, headers=dict(headers), json=probe_body),
            timeout=_PROXY_CHECK_TIMEOUT_SECONDS,
        )
        version = resp.headers.get(_VERSION_HEADER, "")
        if not version:
            raise RuntimeError(
                f"fallback POST {probe_url} answered status={resp.status} with no {_VERSION_HEADER} header. "
                f"Cannot enforce minimum safe version >= {_MIN_SAFE_VERSION}."
            )
        logger.info(
            "LiteLLM proxy version %s read from the %s header of the one-token POST /v1/responses probe "
            "(status=%s) because the health route is forbidden for this key",
            version,
            _VERSION_HEADER,
            resp.status,
        )
        return version

    async def _check_proxy_version(self) -> None:
        """Verify the LiteLLM proxy is running a known-safe version."""
        base_url = re.sub(r"/v1/?$", "", self.config.openai_base_url.rstrip("/"))
        health_url = f"{base_url}/health/readiness/details"
        auth_header = self._client.current_api_key
        if not auth_header.lower().startswith("bearer "):
            auth_header = f"Bearer {auth_header}"
        raw_api_key = auth_header.removeprefix("Bearer ").strip()
        headers = {"Authorization": auth_header, "x-litellm-key": raw_api_key}

        try:
            resp = await asyncio.wait_for(
                request("GET", health_url, _internal=True, headers=headers),
                timeout=_PROXY_CHECK_TIMEOUT_SECONDS,
            )
            if resp.status in _HEALTH_FORBIDDEN_STATUSES:
                version = await self._version_from_probe_header(base_url, headers)
            elif not resp.ok:
                raise RuntimeError(f"status={resp.status}")
            else:
                data = await resp.json(content_type=None)
                version = data.get("litellm_version", "")
        except Exception as e:
            raise RuntimeError(f"Could not verify LiteLLM proxy version at {health_url}: {_sanitize_error(e)}") from e

        if not version:
            raise RuntimeError(
                f"LiteLLM proxy at {health_url} did not report litellm_version. "
                f"Cannot enforce minimum safe version >= {_MIN_SAFE_VERSION}."
            )

        try:
            version_tuple = _parse_litellm_version(version)
        except ValueError as e:
            raise RuntimeError(
                f"LiteLLM proxy reported an unsupported version ({version!r}). "
                f"Cannot enforce minimum safe version >= {_MIN_SAFE_VERSION}."
            ) from e

        normalized_version = ".".join(str(part) for part in version_tuple)
        if normalized_version in _COMPROMISED_VERSIONS:
            raise RuntimeError(
                f"LiteLLM proxy is running a compromised version ({version}). "
                f"Versions {sorted(_COMPROMISED_VERSIONS)} contain credential-harvesting malware "
                f"(supply chain incident, March 2026 — see https://docs.litellm.ai/blog/security-update-march-2026). "
                f"Upgrade the proxy to >= {_MIN_SAFE_VERSION}."
            )

        if version_tuple < _MIN_SAFE_VERSION_TUPLE:
            raise RuntimeError(
                f"LiteLLM proxy version {version} is below the minimum safe version {_MIN_SAFE_VERSION}. "
                f"Upgrade the proxy before starting this model server."
            )

        logger.info("LiteLLM proxy version check passed (version=%s)", version or "unknown")

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()

        main_lifespan = app.router.lifespan_context
        server = self

        @asynccontextmanager
        async def lifespan_with_version_check(app):
            await server._check_proxy_version()
            async with main_lifespan(app) as state:
                yield state

        app.router.lifespan_context = lifespan_with_version_check
        return app

    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming = Body()) -> NeMoGymResponse:
        body_dict = self._upstream_body(body)

        async def create_and_validate() -> NeMoGymResponse:
            try:
                openai_response_dict = await self._client.create_response(**body_dict)
            except Exception as e:
                logger.error("LiteLLM API call failed: %s", _sanitize_error(e))
                raise
            return NeMoGymResponse.model_validate(_normalize_to_response(openai_response_dict))

        # Apply the inherited upstream retry policy, pool timeout, and status propagation.
        return await self._call_upstream(create_and_validate)


if __name__ == "__main__":
    LiteLLMModelServer.run_webserver()
