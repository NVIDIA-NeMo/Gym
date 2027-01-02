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
"""The OpenAI-compatible client that Gym servers use to call model endpoints, with retries.

The Responses API and Chat Completions types it sends and receives live in `nemo_gym.core.responses_api_types`.
"""

import asyncio
import json
import logging
import math
import os
import random
import re
import time
import uuid
from asyncio import sleep
from collections.abc import Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from time import monotonic
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
)

import orjson
from aiohttp import ClientError, ClientPayloadError, ClientResponseError, ClientTimeout, ConnectionTimeoutError
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    model_validator,
)

from nemo_gym._moved_paths import moved_names_getattr
from nemo_gym.client.http_client import (
    MAX_NUM_TRIES,
    ClientResponse,
    ConnectionRetryWindow,
    get_response_json,
    is_global_aiohttp_client_request_debug_enabled,
    raise_for_status,
    request,
)
from nemo_gym.core.episode_context import current_rollout_id, current_session_key, note_verifier_model_request
from nemo_gym.core.failure_kinds import MODEL_REQUEST_ERROR
from nemo_gym.core.failure_records import FailureBoundary, ModelFailureDetails, SdkErrorDetails
from nemo_gym.core.failure_transport import FailureHeader, observe_failure, observe_model_operation
from nemo_gym.core.typed_exceptions import NgFailureEvent, rebuild_failure, sdk_error_details


# See https://platform.openai.com/docs/guides/error-codes/api-errors
# 404 can be a transient model-routing failure; retries remain bounded.
# 408 is a request timeout.
# 500 is internal server error, which may sporadically occur
# 502 is Bad gateway (when the endpoint is overloaded)
# 504 is Gateway timeout (when the endpoint config has too low of a gateway timeout setting for the model to finish generating)
RATE_LIMIT_ERROR_CODES = [429, 502, 503, 504, 520]
RETRY_ERROR_CODES = RATE_LIMIT_ERROR_CODES + [404, 408, 500]
# 429 is usually a transient rate limit. Match only these spent-key codes/types;
# generic "quota exceeded" wording is used by per-minute limits that recover.
PERMANENT_QUOTA_CODES = ("budget_exceeded", "insufficient_quota")
PERMANENT_AUTH_CODES = ("invalid_api_key", "invalid_api_token", "authentication_error")
# A provider that says it is busy is waited out on a time budget, not a count of tries.
WAIT_OUT_ERROR_CODES = (429, 503)
# The most of an error answer's body kept for a retry decision and on the final error: enough for the JSON error
# ``code`` and ``type``, bounded so a provider's huge error page is not retained per attempt.
ERROR_BODY_PREFIX_BYTES = 64 * 1024
# OpenAI's error code for a prompt that does not fit the context window; the same value as
# ``nemo_gym.models.token_capture.records.CONTEXT_LENGTH_EXCEEDED_ERROR_CODE``, which this lower package cannot import.
CONTEXT_LENGTH_EXCEEDED_ERROR_CODE = "context_length_exceeded"
RETRY_BACKOFF_BASE_SECONDS = 1.0
RETRY_BACKOFF_MAX_SECONDS = 60.0
# 2**6 = 64 s already passes the cap, so larger exponents only risk a float overflow on very long retry runs.
RETRY_BACKOFF_MAX_EXPONENT = 6


def _retry_after_seconds(response: ClientResponse) -> Optional[float]:
    """Seconds a Retry-After header asks for, as a number or an HTTP date; None without a usable one."""
    value = (getattr(response, "headers", None) or {}).get("Retry-After")
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        pass
    try:
        retry_at = parsedate_to_datetime(value)
    except ValueError:
        return None
    return (retry_at.replace(tzinfo=retry_at.tzinfo or timezone.utc) - datetime.now(timezone.utc)).total_seconds()


MODEL_RESPONSE_TIMEOUT_REASON = "Model request timed out waiting for the response"
"""The ``failure_reason`` of a model attempt that was sent and whose response did not arrive in time."""


def _timed_out_waiting_for_response(error: BaseException) -> bool:
    """Whether the traceback places a timeout in aiohttp response processing.

    This alone does not establish a completed upload; the caller must require that evidence separately.

    With only a total timeout, aiohttp raises the same ``TimeoutError`` while connecting or waiting for a pooled
    connection, so where it fired decides. Any other shape is not a response timeout.
    """
    if not isinstance(error, TimeoutError) or isinstance(error, ConnectionTimeoutError):
        return False
    for raised in (error, error.__cause__):
        traceback = getattr(raised, "__traceback__", None)
        while traceback is not None:
            if traceback.tb_frame.f_code is ClientResponse.start.__code__:
                return True
            traceback = traceback.tb_next
    return False


_LOG = logging.getLogger(__name__)

# How long a timed-out attempt waits to read the server's queue metrics before it is recorded without them.
_QUEUE_METRICS_TIMEOUT_S = 2.0

# One sample line of the two queue gauges: the exact name, optional labels, a value, an optional timestamp.
_QUEUE_METRIC_LINE = re.compile(
    r"(?P<name>vllm:num_requests_(?:waiting|running))(?:\{[^}]*\})?[ ]+(?P<value>\S+)(?:[ ]+-?\d+)?[ ]*$"
)


def _vllm_queue_counts(metrics_text: str) -> tuple[int, int] | None:
    """Requests waiting and running in a vLLM server's Prometheus metrics, summed over its engines, or None.

    Only the exact metric names count, bare or with labels. Labelled variants such as
    ``vllm:num_requests_waiting_by_reason`` are other series and are not summed in.
    """
    waiting = running = None
    for line in metrics_text.splitlines():
        match = _QUEUE_METRIC_LINE.match(line)
        if match is None:
            continue
        if match["name"] == "vllm:num_requests_waiting":
            waiting = (waiting or 0.0) + float(match["value"])
        else:
            running = (running or 0.0) + float(match["value"])
    if waiting is None or running is None:
        return None
    return int(waiting), int(running)


async def _server_queue(metrics_url: str) -> tuple[int, int] | None:
    """The server's queue as its metrics report it now, or None when they cannot be read in time.

    The read goes through the shared HTTP client, so on a heavily loaded client it can itself wait for a connection
    and time out. The timeout then keeps its ordinary handling, and the missing reading is logged at debug level.
    """
    response = None
    try:
        response = await request(
            "GET", metrics_url, _max_num_tries=1, timeout=ClientTimeout(total=_QUEUE_METRICS_TIMEOUT_S)
        )
        if response.status != 200:
            _LOG.debug("Server queue not read: %s answered HTTP %s", metrics_url, response.status)
            return None
        return _vllm_queue_counts(await response.text())
    except Exception as error:
        _LOG.debug("Server queue not read from %s: %s", metrics_url, type(error).__name__)
        return None
    finally:
        # An unread or partly read body would keep its connection acquired in the shared pool, so every exit
        # (non-200, read error, timeout, cancellation) closes the response. After a full read this is a no-op.
        if response is not None:
            response.close()


def _model_attempt_failure(
    reason: str,
    *,
    operation_id: str,
    attempt_id: str,
    http_status: Optional[int] = None,
    foreign_error: Optional[SdkErrorDetails] = None,
    request_upload_complete: bool | None = None,
    server_queue: tuple[int, int] | None = None,
) -> NgFailureEvent:
    """The model boundary's failure for one HTTP attempt of a model call (``operation_id``)."""
    return NgFailureEvent(
        boundary=FailureBoundary.MODEL,
        failure_kind=MODEL_REQUEST_ERROR,
        failure_reason=reason,
        operation="model_request",
        operation_id=operation_id,
        attempt_id=attempt_id,
        http_status=http_status,
        details=ModelFailureDetails(
            request_upload_complete=request_upload_complete,
            server_requests_waiting=server_queue[0] if server_queue is not None else None,
            server_requests_running=server_queue[1] if server_queue is not None else None,
        ),
        foreign_error=foreign_error,
    )


async def _raise_exhausted(
    response: ClientResponse, content: Optional[bytes], last_failure: Optional[NgFailureEvent]
) -> None:
    """``raise_for_status`` for the last attempt; its error's explicit cause is that attempt's observed failure.

    A cause ``raise_for_status`` set itself (a Gym server's rebuilt failure) is kept.
    """
    if last_failure is not None and last_failure.operation_id and response.status >= 400:
        observe_model_operation(
            operation_id=last_failure.operation_id,
            outcome="failed",
            final_attempt_id=last_failure.attempt_id,
            failure_id=last_failure.event_id,
        )
    try:
        await raise_for_status(response, content)
    except ClientResponseError as error:
        if last_failure is None or error.__cause__ is not None:
            raise
        raise error from last_failure
    except (ClientError, TimeoutError) as error:
        # raise_for_status read the error body itself; a failed read names the attempt that returned it.
        cause = _body_read_cause(response, last_failure)
        if cause is None:
            raise
        raise error from cause


def _body_read_cause(response: ClientResponse, failure: Optional[NgFailureEvent]) -> Optional[NgFailureEvent]:
    """The failure an error reply's failed body read is linked to: its observed attempt or the forwarded failure.

    A forwarded Gym failure keeps its original ids; no local attempt is added for it.
    """
    if failure is None:
        forwarded = FailureHeader.decode(getattr(response, "headers", None))
        if forwarded is not None and forwarded.failure_id is not None:
            return rebuild_failure(forwarded)
    return failure


async def _read_error_body(response: ClientResponse, failure: Optional[NgFailureEvent]) -> bytes:
    """Read an error reply's complete body once.

    Callers classify the complete body (a permanent-quota, invalid-key or context-overflow code can sit anywhere
    in it), then keep only its first ``ERROR_BODY_PREFIX_BYTES`` for diagnostics and the final error, so
    truncation never changes retry classification. A failed read names the attempt that returned it as its
    explicit cause.
    """
    try:
        return await response.content.read()
    except (ClientError, TimeoutError) as error:
        cause = _body_read_cause(response, failure)
        if cause is None:
            raise
        raise error from cause


def _retry_wait_seconds(tries: int, response: ClientResponse) -> float:
    """Full-jitter exponential backoff, or the provider's Retry-After, both capped."""
    retry_after = _retry_after_seconds(response)
    # A zero wait would spend none of max_rate_limit_wait_seconds, so it falls back to backoff.
    if retry_after is not None and retry_after > 0:
        return min(retry_after, RETRY_BACKOFF_MAX_SECONDS)
    exponent = min(tries - 1, RETRY_BACKOFF_MAX_EXPONENT)
    return random.uniform(0, min(RETRY_BACKOFF_MAX_SECONDS, RETRY_BACKOFF_BASE_SECONDS * 2**exponent))


def _decode_error_text(content: bytes | str) -> str:
    return content.decode("utf-8", errors="replace") if isinstance(content, bytes) else content


def _error_envelope(payload: object) -> Optional[dict]:
    """The dict that holds ``error`` in an OpenAI-style error payload, or None when it has none."""
    if not isinstance(payload, dict):
        return None
    if "error" not in payload and isinstance(payload.get("detail"), dict):
        # A NeMo Gym model server returns a propagated provider error body as FastAPI's `detail`.
        return payload["detail"]
    return payload


def _parsed_error_codes(content: bytes | str) -> list[str]:
    """error.code / error.type tokens from an OpenAI-style error body."""
    text = _decode_error_text(content)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return []
    envelope = _error_envelope(payload)
    error = envelope.get("error") if envelope is not None else None
    if isinstance(error, str):
        return [error]
    if not isinstance(error, dict):
        return []
    return [str(error[key]) for key in ("code", "type") if error.get(key) is not None]


def _bounded_error_body(body: bytes) -> bytes:
    """An error body of at most ``ERROR_BODY_PREFIX_BYTES`` that still names the same error codes.

    A small body is returned unchanged. An oversized JSON error is rebuilt with its ``code`` and ``type`` intact
    and its long text cut, so the next client that reads it (a Gym model server forwards this body) classifies it
    as the first one did. Anything else keeps its raw prefix: there is no code to preserve.
    """
    if len(body) <= ERROR_BODY_PREFIX_BYTES:
        return body
    prefix = body[:ERROR_BODY_PREFIX_BYTES]
    try:
        payload = json.loads(body)
    except ValueError:
        return prefix
    envelope = _error_envelope(payload)
    error = envelope.get("error") if envelope is not None else None
    if isinstance(error, str):
        kept: object = error[:1024]
    elif isinstance(error, dict):
        kept = {key: error[key] for key in ("code", "type", "param") if isinstance(error.get(key), (str, int))}
        if isinstance(error.get("message"), str):
            # Cut to the cap first so the loop below only trims escapes and framing, not a huge message.
            kept["message"] = error["message"][:ERROR_BODY_PREFIX_BYTES]
    else:
        return prefix
    # Cut the message until the rebuilt body fits; code/type are short strings, so this converges quickly.
    while True:
        rebuilt = {"error": kept}
        if envelope is not payload:
            rebuilt = {"detail": rebuilt}
        encoded = json.dumps(rebuilt, ensure_ascii=False).encode("utf-8")
        if len(encoded) <= ERROR_BODY_PREFIX_BYTES or not isinstance(kept, dict) or not kept.get("message"):
            return encoded if len(encoded) <= ERROR_BODY_PREFIX_BYTES else prefix
        # A character encodes to at most 4 bytes (or 6 as a JSON escape), so this never over-cuts by much.
        overflow = len(encoded) - ERROR_BODY_PREFIX_BYTES
        kept["message"] = kept["message"][: max(0, len(kept["message"]) - max(1, overflow // 6))]


def _error_body_is_permanent_quota(content: bytes | str) -> bool:
    """True when an error body names a spent key, not a transient rate limit."""
    codes = {token.lower() for token in _parsed_error_codes(content)}
    return any(code in codes for code in PERMANENT_QUOTA_CODES)


def _error_body_is_context_overflow(content: bytes | str) -> bool:
    """True when an error body is a propagated context-length overflow, which no retry can fix."""
    return CONTEXT_LENGTH_EXCEEDED_ERROR_CODE in {token.lower() for token in _parsed_error_codes(content)}


def _error_body_is_permanent_auth(content: bytes | str) -> bool:
    """True when a 401/403 body is a revoked or invalid key, not a one-off denial."""
    codes = {token.lower() for token in _parsed_error_codes(content)}
    if any(code in codes for code in PERMANENT_AUTH_CODES):
        return True
    lowered = _decode_error_text(content).lower()
    return "invalid api key" in lowered or "incorrect api key" in lowered


class PermanentEndpointError(ClientResponseError):
    """The upstream key is spent or unauthorized; further calls on this client skip the wire."""


REQUEST_ID_HEADER = "X-Request-Id"


def _merge_headers(*layers: Mapping[str, str]) -> Dict[str, str]:
    """Merge header layers so a later layer replaces an earlier one's header of any spelling.

    HTTP header names are case-insensitive, so `x-session` in a later layer replaces `X-Session` in an earlier one,
    rather than both being sent. The result keeps the spelling and value of the last layer that names a header.
    """
    last_of_each_name = {name.lower(): (name, value) for layer in layers for name, value in layer.items()}
    return dict(last_of_each_name.values())


def _rollout_request_id(headers: Mapping[str, str]) -> Optional[str]:
    """A request id that names the rollout, for calls made inside a rollout context.

    vLLM takes its request id from ``X-Request-Id`` and records it as ``gen_ai.request.id`` on
    the request's span and in its request log, so an engine span or log line can be matched to a
    rollout without walking the trace. The suffix keeps every call distinct, including across
    server workers that cannot share a counter. A caller's own header wins.
    """
    if any(key.lower() == REQUEST_ID_HEADER.lower() for key in headers):
        return None
    rollout_id = current_rollout_id()
    if not rollout_id:
        return None
    return f"{rollout_id}-{uuid.uuid4().hex[:8]}"


API_COST_LOG_ENV_VAR_NAME = "NEMO_GYM_API_COST_LOG"


def log_api_cost(endpoint: str, request: Dict[str, Any], headers: Any, body: Any) -> None:
    """Append one line per successful upstream call to $NEMO_GYM_API_COST_LOG (unset: nothing): the endpoint's
    billed-cost headers (LiteLLM's x-litellm-response-cost*), the usage, the model and the prompt_cache_key (Codex's
    per-conversation id), for pricing a run per call. Never request or response content, never auth headers."""
    path = os.environ.get(API_COST_LOG_ENV_VAR_NAME)
    if not path:
        return
    try:
        cost = {
            k.lower(): v for k, v in dict(headers or {}).items() if k.lower().startswith("x-litellm-response-cost")
        }
        record = {
            "ts": time.time(),
            "pid": os.getpid(),
            "endpoint": endpoint,
            "model": request.get("model"),
            "prompt_cache_key": request.get("prompt_cache_key"),
            "cost": cost,
            "usage": body.get("usage") if isinstance(body, dict) else None,
        }
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")
    except Exception:  # accounting must never fail a model call
        logging.getLogger(__name__).warning("could not write %s", path, exc_info=True)


async def alog_api_cost(endpoint: str, request: Dict[str, Any], headers: Any, body: Any) -> None:
    """``log_api_cost`` off the event loop: nothing when the log is off, else the append runs in a worker thread so
    a slow (e.g. shared) filesystem never stalls other requests."""
    if not os.environ.get(API_COST_LOG_ENV_VAR_NAME):
        return
    await asyncio.to_thread(log_api_cost, endpoint, request, headers, body)


REPORTED_COST_HEADER = "x-litellm-response-cost"


def with_reported_cost(body: Any, headers: Any) -> Any:
    """Copy a cost the endpoint reports only in a response header (LiteLLM proxies) into ``usage.cost``.

    A caller that reaches the endpoint through a Gym model server gets that server's headers, not the
    endpoint's, so a header-only cost would stop here. A cost the body reports itself is kept.
    """
    usage = body.get("usage") if isinstance(body, dict) else None
    if not isinstance(usage, dict) or usage.get("cost") is not None:
        return body
    reported = next((v for k, v in dict(headers or {}).items() if k.lower() == REPORTED_COST_HEADER), None)
    try:
        cost = float(reported)
    except (TypeError, ValueError):
        return body
    if not math.isfinite(cost) or cost < 0:
        return body
    return {**body, "usage": {**usage, "cost": cost}}


async def _read_chat_stream(response: ClientResponse) -> Dict[str, Any]:
    """Assemble a streamed chat completion into the ``chat.completion`` a non-streaming call returns."""
    if response.content_type != "text/event-stream":
        return await get_response_json(response)  # The endpoint answered without streaming.
    completion: Dict[str, Any] = {}
    choices: Dict[int, Dict[str, Any]] = {}
    buffer, done = bytearray(), False
    try:
        # Whole chunks, not lines: aiohttp's line reader raises LineTooLong, which is not a ClientError.
        async for data in response.content.iter_any():
            # Search only the new bytes for the separator (from one byte back, since it can straddle the
            # boundary); splitting the whole buffer again each read makes one large event quadratic.
            search_from = max(len(buffer) - 1, 0)
            buffer += data.replace(b"\r", b"")
            start = 0
            while (end := buffer.find(b"\n\n", search_from)) != -1:
                event, start, search_from = buffer[start:end], end + 2, end + 2
                payload = b"\n".join(line[5:].strip() for line in event.split(b"\n") if line.startswith(b"data:"))
                if payload == b"[DONE]":
                    done = True
                    break
                if payload:
                    try:
                        chunk = orjson.loads(payload)
                    except orjson.JSONDecodeError as error:
                        raise ClientPayloadError("Chat completion stream sent an event that is not JSON") from error
                    if not isinstance(chunk, dict):
                        raise ClientPayloadError("Chat completion stream sent an event that is not a JSON object")
                    _add_chat_chunk(completion, choices, chunk)
            if done:
                break  # [DONE] ends the reply: an endpoint that holds the body open after it is not waited for.
            if start:
                del buffer[:start]
    finally:
        # A no-op once the body has ended. A body still open, after [DONE] or a failure, drops its connection
        # instead of returning it to the pool half-read.
        response.close()
    if not done or not choices or any(c["fields"].get("finish_reason") is None for c in choices.values()):
        # aiohttp's error for a cut-off body, so the failure is recorded like a body cut off mid-read.
        raise ClientPayloadError("Chat completion stream ended before it finished")
    completion["object"] = "chat.completion"
    completion["choices"] = []
    for _, choice in sorted(choices.items()):
        texts = {key: "".join(parts) for key, parts in choice["text"].items()}
        message = {"role": "assistant", "content": None, **texts}
        if choice["calls"]:
            message["tool_calls"] = [
                {
                    "id": c.get("id"),
                    "type": c["type"],
                    "function": {"name": "".join(c["name"]) or None, "arguments": "".join(c["args"])},
                }
                for _, c in sorted(choice["calls"].items())
            ]
        logprobs = {"logprobs": {"content": choice["logprobs"]}} if choice["logprobs"] else {}
        completion["choices"].append({**choice["fields"], **logprobs, "message": message})
    return completion


def _add_chat_chunk(completion: Dict[str, Any], choices: Dict[int, Dict[str, Any]], chunk: Dict[str, Any]) -> None:
    """Fold one ``chat.completion.chunk`` into the reply being assembled. Text pieces are joined at the end."""
    if chunk.get("error"):
        # An endpoint can report a failure inside the stream, after the 200 status.
        raise ClientPayloadError(f"Chat completion stream failed: {chunk['error']}")
    completion.update((k, v) for k, v in chunk.items() if k not in ("object", "choices") and v is not None)
    for part in chunk.get("choices") or []:
        choice = choices.setdefault(part.get("index", 0), {"fields": {}, "text": {}, "calls": {}, "logprobs": []})
        choice["fields"].update((k, v) for k, v in part.items() if k not in ("delta", "logprobs") and v is not None)
        choice["logprobs"] += (part.get("logprobs") or {}).get("content") or []
        for key, value in (part.get("delta") or {}).items():
            if key == "tool_calls":
                for call in value or []:
                    slot = choice["calls"].setdefault(
                        call.get("index", 0), {"type": "function", "name": [], "args": []}
                    )
                    function = call.get("function") or {}
                    named = (("id", call.get("id")), ("type", call.get("type")))
                    slot.update((k, v) for k, v in named if v)
                    # The name, like the arguments, can arrive in pieces; the id and type are taken whole.
                    slot["name"].append(function.get("name") or "")
                    slot["args"].append(function.get("arguments") or "")
            elif key != "role" and isinstance(value, str) and value:
                choice["text"].setdefault(key, []).append(value)


class NeMoGymAsyncOpenAI(BaseModel):  # pragma: no cover
    """This is just a stub class that wraps around aiohttp"""

    base_url: str
    api_key: str | list[str] = Field(
        repr=False,
        description=(
            "API key, or a list of keys used in order: the next key replaces the current one once it is spent "
            "(a 422 or 429 with a budget_exceeded or insufficient_quota code) or rejected (an invalid-key 401/403), "
            "and the failed request is resent at once. The client trips only after the last key fails the same way."
        ),
    )

    internal: bool = Field(
        default=False,
        description=(
            "Set this to true for internal NeMo Gym servers. Their transport retries connection errors "
            "without a try limit, and they wait out 429, 502, 503, 504 and 520 answers until "
            "max_rate_limit_wait_seconds is spent (max_http_attempts when that is 0), like external 429/503."
        ),
    )

    max_connection_retries: Optional[int] = Field(
        default=None,
        description=(
            "How many connection-error retries per request; None retries forever. "
            "Allows callers that can resolve a moved endpoint to avoid stalling forever."
        ),
    )

    connection_retry_timeout_s: Optional[float] = Field(
        default=None,
        gt=0,
        description=(
            "Wall-clock seconds one call may spend retrying connection errors, counted from the first one, "
            "before that error is raised. Any answer from the server closes the window. "
            "None retries connection errors without a time limit."
        ),
    )

    max_http_attempts: int = Field(default=MAX_NUM_TRIES, ge=1)

    max_rate_limit_wait_seconds: float = Field(
        default=3600.0,
        ge=0,
        description=(
            "Seconds one call may spend, counted from its start and including provider response time, waiting out "
            "429 and 503 answers instead of max_http_attempts tries; the request fails once the elapsed time "
            "plus the next wait would pass it. 0 keeps 429 and 503 "
            "on the max_http_attempts count. Internal NeMo Gym servers wait out every 429, 502, 503, 504 and 520 "
            "answer on this budget."
        ),
    )

    default_headers: Dict[str, str] = Field(
        default_factory=dict,
        description="Extra headers to include in every request.",
    )

    session_key_headers: List[str] = Field(
        default_factory=list,
        description=(
            "Headers that carry the current session key (`current_session_key()`) on every request made for a "
            "rollout, e.g. for session-affinity routing upstream. Requests outside a rollout do not get them."
        ),
    )

    max_num_tries: Optional[Literal[1]] = Field(
        default=None,
        description=(
            "Set to 1 to disable both inner transport and HTTP-status retry "
            "layers when a caller owns the complete retry schedule; this overrides "
            "max_http_attempts and the transport's generic-error retry limit. None "
            "preserves NeMo Gym's default behavior."
        ),
    )

    request_timeout_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description=(
            "Total time limit for each HTTP attempt (aiohttp ClientTimeout.total), "
            "not a deadline for the whole retry schedule. None means no limit."
        ),
    )
    connect_timeout_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description=(
            "Time limit for each HTTP attempt to obtain a connection, including "
            "waiting for a free aiohttp connection-pool slot (ClientTimeout.connect). "
            "Requires request_timeout_seconds."
        ),
    )

    record_server_queue: bool = Field(
        default=False,
        description=(
            "When an attempt times out waiting for the response, read the server's vLLM queue metrics "
            "(requests waiting and running, from /metrics beside the API) and record them on the attempt's failure."
        ),
    )

    @model_validator(mode="after")
    def validate_timeout_pair(self) -> "NeMoGymAsyncOpenAI":
        if self.connect_timeout_seconds is not None and self.request_timeout_seconds is None:
            raise ValueError("connect_timeout_seconds requires request_timeout_seconds")
        if self.api_key == []:
            raise ValueError("api_key needs at least one key")
        return self

    # Spent-key/auth trip: (status, body, url). Later calls raise a fresh exception.
    _permanent_trip: Optional[tuple[int, bytes, str]] = PrivateAttr(default=None)
    # Index of the key in use when api_key is a list.
    _api_key_index: int = PrivateAttr(default=0)

    @property
    def current_api_key(self) -> str:
        """The key requests are sent with now."""
        return self.api_key if isinstance(self.api_key, str) else self.api_key[self._api_key_index]

    def _switch_to_next_api_key(self, failed_authorization: Optional[str]) -> bool:
        """Retire the key a request failed with; True when a key not yet failed is now current.

        Concurrent requests that failed on an already-retired key just resend with the current one.
        """
        if failed_authorization not in (None, f"Bearer {self.current_api_key}"):
            return True
        if isinstance(self.api_key, str) or self._api_key_index + 1 >= len(self.api_key):
            return False
        self._api_key_index += 1
        print(
            f"[model_key_failover base_url={self.base_url} keys_left={len(self.api_key) - self._api_key_index - 1}]",
            flush=True,
        )
        return True

    def _authorize(self, request_kwargs: Dict[str, Any]) -> None:
        """Send the current key, which a later key may have replaced since the request was built."""
        if isinstance(self.api_key, list) and "headers" in request_kwargs:
            request_kwargs["headers"] = _merge_headers(
                request_kwargs["headers"], {"Authorization": f"Bearer {self.current_api_key}"}
            )

    def _raise_permanent_error(self, cause: Optional[NgFailureEvent] = None) -> None:
        assert self._permanent_trip is not None
        status, body, url = self._permanent_trip
        snippet = body.decode("utf-8", errors="replace")[:200]
        error = PermanentEndpointError(
            request_info=None,
            history=(),
            status=status,
            message=(
                f"Skipping further requests to {self.base_url}: HTTP {status} is permanent "
                f"(url={url} error_msg={snippet})"
            ),
            headers=None,
        )
        error.response_content = body
        if cause is not None:
            if cause.operation_id:
                observe_model_operation(
                    operation_id=cause.operation_id,
                    outcome="failed",
                    final_attempt_id=cause.attempt_id,
                    failure_id=cause.event_id,
                )
            if cause.http_status not in (None, status):
                # The selected failure must state the status the caller gets; the provider's own reply is its cause.
                stated = NgFailureEvent(
                    boundary=FailureBoundary.MODEL,
                    failure_kind=MODEL_REQUEST_ERROR,
                    failure_reason=f"HTTP {status}: the key is spent (the provider answered HTTP {cause.http_status})",
                    operation="model_request",
                    operation_id=cause.operation_id,
                    http_status=status,
                )
                stated.__cause__ = cause
                cause = stated
            raise error from cause
        raise error

    def _trip_permanent_error(
        self, status: int, content: bytes | str, url: Any, cause: Optional[NgFailureEvent] = None
    ) -> None:
        body = content if isinstance(content, bytes) else content.encode("utf-8", errors="replace")
        # A spent key is raised as 429, which callers treat as exhausted quota; a 422 would be graded as the model's.
        self._permanent_trip = (429 if _error_body_is_permanent_quota(body) else status, body, str(url))
        print(
            f"[model_retry_stop url={url} status={status} error_msg={body.decode('utf-8', errors='replace')[:200]}]",
            flush=True,
        )
        # Only the attempt that tripped it is the cause; later calls raise without one (no attempt was made).
        self._raise_permanent_error(cause)

    def _session_headers(self) -> Dict[str, str]:
        session_key = current_session_key()
        if session_key is None:
            return {}
        return {name: session_key for name in self.session_key_headers}

    async def _request(self, **request_kwargs: Dict) -> ClientResponse:
        if self._permanent_trip is not None:
            self._raise_permanent_error()
        # A judge request inside a verify execution is a model request: that grading is not model-free.
        note_verifier_model_request(self.base_url)
        request_headers = request_kwargs.pop("headers", {})
        connection_retries = self.max_connection_retries
        if connection_retries is None and request_kwargs.get("_resend_after_disconnect") is False:
            connection_retries = MAX_NUM_TRIES
        headers = _merge_headers(
            self.default_headers,
            self._session_headers(),
            request_headers,
            {"Authorization": f"Bearer {self.current_api_key}"},
        )
        request_id = _rollout_request_id(headers)
        if request_id is not None:
            headers["X-Request-Id"] = request_id
        request_kwargs = request_kwargs | {
            "headers": headers,
            "_internal": self.internal,
            "_max_num_tries": self.max_num_tries,
            "_max_connection_retries": connection_retries,
        }
        if self.request_timeout_seconds is not None:
            request_kwargs["timeout"] = ClientTimeout(
                total=self.request_timeout_seconds,
                connect=self.connect_timeout_seconds,
            )
        if self.connection_retry_timeout_s is not None:
            request_kwargs["_connection_retry_window"] = ConnectionRetryWindow(self.connection_retry_timeout_s)
        return await self._request_with_retry(**request_kwargs)

    async def _request_with_retry(self, **request_kwargs: Dict) -> ClientResponse:
        if self._permanent_trip is not None:
            self._raise_permanent_error()
        resend = request_kwargs.get("_resend_after_disconnect", True)
        # A status response may follow generation too. Keep permanent-error detection,
        # but do not resend it; safe connection setup retries remain in the transport.
        max_num_tries = (self.max_num_tries or self.max_http_attempts) if resend else 1
        request_started = monotonic()
        tries = 0
        waited = 0.0
        # One logical model call; each HTTP attempt of it is observed under its own attempt id.
        operation_id = uuid.uuid4().hex
        transport_failures = 0
        # Sends resent at once with the next key: each still counts as an HTTP attempt, but not against the retry
        # allowance or the backoff.
        key_switches = 0
        last_transport_failure: tuple[Exception, NgFailureEvent] | None = None
        # Response timeouts whose server queue is being read; each is recorded once its read returns.
        queue_reads: list[tuple[Exception, str, asyncio.Task]] = []
        latest_transport_error: Exception | None = None

        def observe_terminal(*, operation_id, outcome, final_attempt_id, failure_id=None) -> None:
            # HTTP retry-loop observations, including time spent waiting; not inferred token usage.
            observe_model_operation(
                operation_id=operation_id,
                outcome=outcome,
                final_attempt_id=final_attempt_id,
                failure_id=failure_id,
                http_attempts=tries,
                transport_failures=transport_failures,
                retry_wait_s=waited,
                request_elapsed_ms=(monotonic() - request_started) * 1000,
            )

        def observe_transport_failure(error: Exception, upload_complete: bool | None) -> None:
            nonlocal transport_failures, last_transport_failure, latest_transport_error
            transport_failures += 1
            latest_transport_error = error
            if self.record_server_queue and upload_complete is True and _timed_out_waiting_for_response(error):
                # The queue is read now, at the timeout, and the attempt is recorded once the read returns.
                # The metrics page is assumed to sit beside ``/v1``, on the host that serves the request. Behind a
                # router or load balancer it reaches one replica, which may not be the one that timed out.
                metrics_url = re.sub(r"/v1/?$", "", self.base_url.rstrip("/")) + "/metrics"
                read = asyncio.get_running_loop().create_task(_server_queue(metrics_url))
                queue_reads.append((error, f"{operation_id}-transport-{transport_failures}", read))
                return
            failure = _model_attempt_failure(
                MODEL_RESPONSE_TIMEOUT_REASON
                if upload_complete is True and _timed_out_waiting_for_response(error)
                else "Model request transport failed",
                operation_id=operation_id,
                attempt_id=f"{operation_id}-transport-{transport_failures}",
                request_upload_complete=upload_complete,
                # The transport error is recorded by type only; its text may hold request data.
                foreign_error=sdk_error_details(error),
            )
            last_transport_failure = (error, failure)
            observe_failure(failure)

        async def record_queue_reads() -> None:
            nonlocal last_transport_failure
            while queue_reads:
                error, attempt_id, read = queue_reads.pop(0)
                failure = _model_attempt_failure(
                    MODEL_RESPONSE_TIMEOUT_REASON,
                    operation_id=operation_id,
                    attempt_id=attempt_id,
                    request_upload_complete=True,
                    foreign_error=sdk_error_details(error),
                    server_queue=await read,
                )
                if error is latest_transport_error:
                    last_transport_failure = (error, failure)
                observe_failure(failure)

        def observe_http_failure(response: ClientResponse) -> Optional[NgFailureEvent]:
            # A Gym server's reply already forwards its own record; it is not recorded twice.
            forwarded = FailureHeader.decode(getattr(response, "headers", None))
            if forwarded is not None and forwarded.failure_id is not None:
                return rebuild_failure(forwarded)
            failure = _model_attempt_failure(
                f"HTTP {response.status} from the model server",
                operation_id=operation_id,
                attempt_id=f"{operation_id}-{tries}",
                http_status=response.status,
            )
            observe_failure(failure)
            # Kept on this response, so the error a caller raises for it names this attempt as its cause.
            response._ng_attempt_failure = failure
            return failure

        while tries < max_num_tries:
            if self._permanent_trip is not None:
                self._raise_permanent_error()
            tries += 1
            self._authorize(request_kwargs)
            sent_authorization = (request_kwargs.get("headers") or {}).get("Authorization")
            try:
                response = await request(_on_transport_failure=observe_transport_failure, **request_kwargs)
            except BaseException as error:
                if not isinstance(error, Exception):
                    for _, _, read in queue_reads:
                        read.cancel()
                    raise
                await record_queue_reads()
                # As in _raise_exhausted, the raised error's explicit cause is the attempt it ended on.
                if last_transport_failure is not None and last_transport_failure[0] is error:
                    failed = last_transport_failure[1]
                    observe_terminal(
                        operation_id=operation_id,
                        outcome="failed",
                        final_attempt_id=failed.attempt_id,
                        failure_id=failed.event_id,
                    )
                    raise error from failed
                raise

            # A response timeout the transport recovered from is recorded like any other.
            await record_queue_reads()

            # The body is consumed by the public API method after headers arrive. Keep
            # that read attached to this attempt, without replaying a delivered request.
            def observe_body_failure(error: Exception, response=response, attempt=tries) -> NgFailureEvent:
                failure = getattr(response, "_ng_attempt_failure", None)
                if failure is None:
                    failure = _model_attempt_failure(
                        "Model response body read failed",
                        operation_id=operation_id,
                        attempt_id=f"{operation_id}-{attempt}",
                        http_status=response.status,
                        foreign_error=sdk_error_details(error),
                    )
                    response._ng_attempt_failure = failure
                    observe_failure(failure)
                observe_terminal(
                    operation_id=operation_id,
                    outcome="failed",
                    final_attempt_id=f"{operation_id}-{attempt}",
                    failure_id=failure.event_id,
                )
                return failure

            response._ng_observe_body_failure = observe_body_failure
            if response.status in (401, 403, 422):
                failure = observe_http_failure(response)
                try:
                    body = await _read_error_body(response, failure)
                except Exception:
                    observe_terminal(
                        operation_id=operation_id,
                        outcome="failed",
                        final_attempt_id=f"{operation_id}-{tries}",
                        failure_id=failure.event_id if failure is not None else None,
                    )
                    raise
                # A LiteLLM proxy reports a spent key as 422. A 400 budget_exceeded can be a short pause that resets,
                # so it stays a per-call error.
                permanent = _error_body_is_permanent_quota(body) or (
                    response.status != 422 and _error_body_is_permanent_auth(body)
                )
                content = _bounded_error_body(body)
                del body
                if permanent and self._switch_to_next_api_key(sent_authorization):
                    # The provider never ran the request, so it is resent with the next key at once.
                    key_switches += 1
                    max_num_tries += 1
                    continue
                if permanent:
                    observe_terminal(
                        operation_id=operation_id,
                        outcome="failed",
                        final_attempt_id=f"{operation_id}-{tries}",
                        failure_id=failure.event_id if failure else None,
                    )
                    self._trip_permanent_error(response.status, content, request_kwargs.get("url"), failure)
                observe_terminal(
                    operation_id=operation_id,
                    outcome="failed",
                    final_attempt_id=f"{operation_id}-{tries}",
                    failure_id=failure.event_id if failure is not None else None,
                )
                # The body is read once; the caller's error takes it from here.
                response._ng_error_body = content
                return response

            if response.status not in RETRY_ERROR_CODES:
                if response.status >= 400:
                    # The caller raises or handles it; the status is still this call's last observed attempt.
                    failure = observe_http_failure(response)
                else:
                    failure = None
                observe_terminal(
                    operation_id=operation_id,
                    outcome="failed" if response.status >= 400 else "completed",
                    final_attempt_id=f"{operation_id}-{tries}",
                    failure_id=failure.event_id if failure is not None else None,
                )
                return response

            # Observed before this loop or a caller's own retry policy decides, so a later success still forwards
            # the failed attempt. A Gym server's reply already forwards its own record; it is not recorded twice.
            last_failure = observe_http_failure(response)
            body = await _read_error_body(response, last_failure)
            permanent_quota = response.status == 429 and _error_body_is_permanent_quota(body)
            context_overflow = _error_body_is_context_overflow(body)
            content = _bounded_error_body(body)
            del body
            if permanent_quota and self._switch_to_next_api_key(sent_authorization):
                key_switches += 1
                max_num_tries += 1
                continue
            if permanent_quota:
                observe_terminal(
                    operation_id=operation_id,
                    outcome="failed",
                    final_attempt_id=f"{operation_id}-{tries}",
                    failure_id=last_failure.event_id if last_failure else None,
                )
                self._trip_permanent_error(response.status, content, request_kwargs.get("url"), last_failure)

            if context_overflow:
                # The prompt does not fit; resending it cannot succeed, whatever status a server re-emitted it with.
                observe_terminal(
                    operation_id=operation_id,
                    outcome="failed",
                    final_attempt_id=last_failure.attempt_id if last_failure else f"{operation_id}-{tries}",
                    failure_id=last_failure.event_id if last_failure else None,
                )
                await _raise_exhausted(response, content, last_failure)

            wait = _retry_wait_seconds(tries - key_switches, response)
            # One counter (``tries``) and one elapsed budget (time since the call started, response time included) cover every retryable status, so a changing
            # status sequence never resets them. A busy provider is waited out until max_rate_limit_wait_seconds is
            # spent: a positive budget ends the request even when max_http_attempts allows more tries, and 0 leaves
            # the busy statuses on the max_http_attempts count. Internal NeMo Gym servers wait out every
            # rate-limit/transient status this way; external providers only 429 and 503. Neither extends its
            # attempt cap without that budget.
            wait_out_codes = RATE_LIMIT_ERROR_CODES if self.internal else WAIT_OUT_ERROR_CODES
            if (
                resend
                and self.max_num_tries is None
                and response.status in wait_out_codes
                and self.max_rate_limit_wait_seconds > 0
            ):
                if monotonic() - request_started + wait > self.max_rate_limit_wait_seconds:
                    observe_terminal(
                        operation_id=operation_id,
                        outcome="failed",
                        final_attempt_id=last_failure.attempt_id if last_failure else f"{operation_id}-{tries}",
                        failure_id=last_failure.event_id if last_failure else None,
                    )
                    await _raise_exhausted(response, content, last_failure)
                max_num_tries = max(max_num_tries, tries + 1)

            # Preserve the final error body for raise_for_status and avoid sleeping
            # after the last attempt. Reading intermediate bodies releases sockets.
            if tries >= max_num_tries:
                observe_terminal(
                    operation_id=operation_id,
                    outcome="failed",
                    final_attempt_id=last_failure.attempt_id if last_failure else f"{operation_id}-{tries}",
                    failure_id=last_failure.event_id if last_failure else None,
                )
                await _raise_exhausted(response, content, last_failure)

            kind = "rate_limit" if response.status in RATE_LIMIT_ERROR_CODES else "http_error"
            print(
                f"[model_retry url={request_kwargs.get('url')} status={response.status} kind={kind} try={tries} max_tries={max_num_tries} wait_s={wait:.1f} error_msg={content.decode('utf-8', errors='replace')[:200]}]",
                flush=True,
            )
            waited += wait
            await sleep(wait)

        await raise_for_status(response)

    async def _raise_for_status(self, response: ClientResponse, request_kwargs: Dict[str, Any]) -> None:
        if not response.ok and is_global_aiohttp_client_request_debug_enabled():
            print(f"Request kwargs: {json.dumps(request_kwargs)}")

        await _raise_exhausted(
            response, getattr(response, "_ng_error_body", None), getattr(response, "_ng_attempt_failure", None)
        )

    async def _read_response_json(
        self, response: ClientResponse, read: Optional[Callable[[ClientResponse], Awaitable[Any]]] = None
    ) -> Dict[str, Any]:
        try:
            return await (read or get_response_json)(response)
        except (ClientError, TimeoutError) as error:
            observer = getattr(response, "_ng_observe_body_failure", None)
            if observer is not None:
                raise error from observer(error)
            raise

    async def create_models(self):
        request_kwargs = dict(url=f"{self.base_url}/models")
        response = await self._request(method="GET", **request_kwargs)

        await self._raise_for_status(response, request_kwargs)
        return await self._read_response_json(response)

    async def create_chat_completion(
        self,
        *,
        _resend_after_disconnect: bool = True,
        _headers: Optional[Dict[str, str]] = None,
        _stream: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        if _stream:
            # Tokens keep the connection busy, so a gateway that cuts silent requests lets a long answer finish.
            kwargs |= {"stream": True, "stream_options": {"include_usage": True}}
        request_kwargs = dict(
            url=f"{self.base_url}/chat/completions",
            json=kwargs,
        )
        if not _resend_after_disconnect:
            request_kwargs["_resend_after_disconnect"] = False
        if _headers:
            request_kwargs["headers"] = _headers
        response = await self._request(method="POST", **request_kwargs)

        await self._raise_for_status(response, request_kwargs)
        body = await self._read_response_json(response, _read_chat_stream if _stream else None)
        await alog_api_cost("/chat/completions", kwargs, getattr(response, "headers", None), body)
        return with_reported_cost(body, getattr(response, "headers", None))

    async def create_completion(self, **kwargs):
        request_kwargs = dict(
            url=f"{self.base_url}/completions",
            json=kwargs,
        )
        response = await self._request(method="POST", **request_kwargs)

        await self._raise_for_status(response, request_kwargs)
        return await self._read_response_json(response)

    async def create_response(self, **kwargs):
        request_kwargs = dict(
            url=f"{self.base_url}/responses",
            json=kwargs,
        )
        response = await self._request(method="POST", **request_kwargs)

        await self._raise_for_status(response, request_kwargs)
        body = await self._read_response_json(response)
        await alog_api_cost("/responses", kwargs, getattr(response, "headers", None), body)
        return body

    async def create_tokenize(self, **kwargs):
        base_url = self.base_url.removesuffix("/v1")
        request_kwargs = dict(
            url=f"{base_url}/tokenize",
            json=kwargs,
        )
        response = await self._request(method="POST", **request_kwargs)

        await self._raise_for_status(response, request_kwargs)
        return await self._read_response_json(response)

    async def create_embeddings(self, **kwargs):
        """POST ``{base_url}/embeddings`` with ``kwargs`` as the JSON body and return the parsed response dict."""
        request_kwargs = dict(
            url=f"{self.base_url}/embeddings",
            json=kwargs,
        )
        response = await self._request(method="POST", **request_kwargs)

        await self._raise_for_status(response, request_kwargs)
        return await self._read_response_json(response)


# Names that moved to other modules stay importable from here until their removal release; see nemo_gym/_moved_paths.py.
__getattr__ = moved_names_getattr(__name__)
