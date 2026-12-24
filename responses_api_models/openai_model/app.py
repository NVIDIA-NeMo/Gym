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
import asyncio
import logging
import random
from contextlib import asynccontextmanager, nullcontext
from copy import deepcopy
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, TypeVar

from aiohttp import ClientResponseError
from openai.types.shared import ReasoningEffort
from pydantic import BaseModel, Field, model_validator

from nemo_gym.client import MAX_NUM_TRIES, NeMoGymAsyncOpenAI, PermanentEndpointError
from nemo_gym.config import FORWARD_CONFIGURATION_REFUSALS_KEY_NAME
from nemo_gym.core import (
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    is_configuration_refusal,
)
from nemo_gym.models import BaseResponsesAPIModelConfig, Body, SimpleResponsesAPIModel
from nemo_gym.telemetry import MeteredSemaphore
from responses_api_models.openai_model.provider_refusals import (
    provider_refusal,
    refusal_chat_completion,
    refusal_response,
)


LOG = logging.getLogger(__name__)
ResponseT = TypeVar("ResponseT")


def _normalize_reasoning_content(response: Any) -> Any:
    """Correct known provider reasoning-item shapes before strict response validation.

    Fills a missing or null ``summary`` with ``[]`` and relabels plain ``output_text`` reasoning content as
    ``reasoning_text``. Other shapes are left for validation unchanged.
    """
    if not isinstance(response, dict) or not isinstance(response.get("output"), list):
        return response
    output = response["output"]
    corrected_output = None
    for item_index, item in enumerate(output):
        if not isinstance(item, dict) or item.get("type") != "reasoning":
            continue
        corrected_item = item
        if item.get("summary") is None:
            corrected_item = corrected_item | {"summary": []}
        content = item.get("content")
        if isinstance(content, list):
            corrected_content = None
            for part_index, part in enumerate(content):
                if not isinstance(part, dict) or part.get("type") != "output_text":
                    continue
                if not isinstance(part.get("text"), str) or set(part) not in (
                    {"type", "text"},
                    {"type", "text", "annotations"},
                ):
                    continue
                if "annotations" in part and part["annotations"] != []:
                    continue
                if corrected_content is None:
                    corrected_content = content.copy()
                corrected_content[part_index] = part | {"type": "reasoning_text"}
            if corrected_content is not None:
                corrected_item = corrected_item | {"content": corrected_content}
        if corrected_item is not item:
            if corrected_output is None:
                corrected_output = output.copy()
            corrected_output[item_index] = corrected_item
    return response if corrected_output is None else response | {"output": corrected_output}


class UpstreamRetriesExhaustedError(RuntimeError):
    """An upstream retry policy ran out of attempts.

    Keeps the final provider error's HTTP status and body, which model-call capture reads from
    the raised exception; the error still reaches callers as HTTP 500.
    """

    def __init__(self, attempts: int, last_error: Optional[Exception]) -> None:
        super().__init__(f"Upstream provider request failed after {attempts} attempts")
        self.status = getattr(last_error, "status", None)
        self.response_content = getattr(last_error, "response_content", None)


class UpstreamRetryPolicy(BaseModel):
    """Retry policy for one logical request to the upstream provider."""

    max_attempts: int = Field(
        default=1,
        ge=1,
        description="Total provider attempts, including the first attempt.",
    )
    pre_request_jitter_seconds: Optional[tuple[float, float]] = Field(
        default=None,
        description=("Optional uniform sleep range sampled before every provider attempt, including the first."),
    )
    backoff_initial_seconds: float = Field(
        default=1.0,
        ge=0,
        description="Base delay after the first failed attempt.",
    )
    backoff_multiplier: float = Field(
        default=2.0,
        gt=0,
        description="Multiplier applied to the base delay after each failure.",
    )
    backoff_jitter_fraction: float = Field(
        default=0.0,
        ge=0,
        description=("Uniform additive jitter from zero through this fraction of the current base delay."),
    )
    terminal_http_status_codes: frozenset[int] = Field(
        default_factory=frozenset,
        description="Upstream HTTP statuses that must fail without retrying.",
    )

    @model_validator(mode="after")
    def validate_pre_request_jitter(self) -> "UpstreamRetryPolicy":
        if self.pre_request_jitter_seconds is None:
            return self

        lower, upper = self.pre_request_jitter_seconds
        if lower < 0 or upper < lower:
            raise ValueError("pre_request_jitter_seconds must be a nonnegative, ordered two-value range")
        return self


class SimpleModelServerConfig(BaseResponsesAPIModelConfig):
    openai_base_url: str
    openai_api_key: str | list[str] = Field(
        description=(
            "API key, or a list of keys used in order: the next key replaces one that is spent "
            "(budget_exceeded or insufficient_quota) or rejected as invalid."
        ),
    )
    openai_model: str

    extra_body: Dict[str, Any] = Field(default_factory=dict)
    provider_refusal_codes: frozenset[Literal["bio_policy", "content_filter", "content_policy_violation"]] = Field(
        default_factory=frozenset,
        description=(
            "Opt-in HTTP 400 policy-refusal codes. On the Responses and chat completions routes, a matching error "
            "is returned as a refusal with no content, unknown usage and the error evidence in "
            "metrics.provider_http_refusal. A chat completion has finish_reason content_filter. A judge that "
            "calls this model server must treat such a reply as no verdict, not as a wrong answer."
        ),
    )
    openai_default_headers: Dict[str, str] = Field(default_factory=dict)
    session_key_headers: List[str] = Field(
        default_factory=list,
        description=(
            "Headers that carry the session key to the upstream endpoint, e.g. for session-affinity routing. "
            "The key reaches this server only when agents add the rollout prefix: set rollout_correlation, "
            "observability_enabled or token capture."
        ),
    )
    max_http_attempts: int = Field(default=MAX_NUM_TRIES, ge=1)
    max_rate_limit_wait_seconds: float = Field(default=3600.0, ge=0)

    reasoning_effort_none_replacement: Optional[ReasoningEffort] = Field(
        default=None,
        description=(
            "Opt-in stand-in for a response's reasoning.effort 'none', for callers "
            "that cannot accept 'none' (some providers, e.g. NVIDIA's "
            "Responses-compatible endpoint, return it). Null, the default, reports "
            "the provider's value unchanged."
        ),
    )

    max_concurrent_requests: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Cap on in-flight upstream requests from this server (per-process "
            "asyncio.Semaphore). Set on rate-limited endpoints (e.g. Gemini) "
            "to stay under quota; None = unlimited."
        ),
    )
    upstream_max_num_tries: Optional[Literal[1]] = Field(
        default=None,
        description=(
            "Set to 1 so each provider call makes exactly one HTTP attempt. This "
            "disables the outbound client's transport and HTTP-status retry layers, "
            "replacing their generic-error and max_http_attempts limits. Required "
            "by an upstream_retry_policy with multiple attempts. None preserves "
            "existing behavior."
        ),
    )
    upstream_request_timeout_seconds: Optional[float] = Field(
        default=1800.0,
        gt=0,
        description=(
            "Total time limit for each provider attempt, not a deadline for the "
            "whole retry schedule. None means no limit."
        ),
    )
    upstream_connect_timeout_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description=(
            "Time limit for each provider attempt to obtain a connection, including "
            "waiting for a free aiohttp connection-pool slot. Requires "
            "upstream_request_timeout_seconds."
        ),
    )
    upstream_pool_timeout_seconds: Optional[float] = Field(
        default=None,
        gt=0,
        description=(
            "Time limit for each attempt to wait for one of this server's "
            "max_concurrent_requests slots, like a provider client's pool-acquire "
            "timeout. It does not time the provider call itself."
        ),
    )
    propagate_upstream_http_status_codes: frozenset[int] = Field(
        default_factory=lambda: frozenset({401, 403, 429}),
        description=(
            "Upstream HTTP error statuses returned to the caller with that status "
            "and the provider's error body, instead of HTTP 500. A status that "
            "upstream_retry_policy retries until it is exhausted still returns "
            "HTTP 500. The default forwards a rejected credential (401, 403) and a rate limit (429), "
            "so a caller names the real cause; an empty set keeps the historical generic exception behavior."
        ),
    )
    upstream_retry_policy: UpstreamRetryPolicy = Field(
        default_factory=UpstreamRetryPolicy,
        description=(
            "Optional model-server retry layer around provider calls. The "
            "default policy makes one call with no added delay. Each retry "
            "attempt reacquires the upstream concurrency slot."
        ),
    )

    @model_validator(mode="after")
    def validate_upstream_controls(self) -> "SimpleModelServerConfig":
        if self.upstream_retry_policy.max_attempts > 1 and self.upstream_max_num_tries != 1:
            raise ValueError(
                "An upstream retry policy with multiple attempts requires "
                "upstream_max_num_tries=1 so no inner retry layer can add "
                "provider attempts"
            )
        if self.upstream_pool_timeout_seconds is not None and self.max_concurrent_requests is None:
            raise ValueError("upstream_pool_timeout_seconds requires max_concurrent_requests")
        if self.upstream_connect_timeout_seconds is not None and self.upstream_request_timeout_seconds is None:
            raise ValueError("upstream_connect_timeout_seconds requires upstream_request_timeout_seconds")
        invalid_status_codes = sorted(
            status for status in self.propagate_upstream_http_status_codes if status < 400 or status > 599
        )
        if invalid_status_codes:
            raise ValueError(
                "propagate_upstream_http_status_codes must contain HTTP error "
                f"statuses in [400, 599], received {invalid_status_codes}"
            )
        return self

    drop_input_reasoning_items: bool = Field(
        default=False,
        description=(
            "Strip type=reasoning items from the Responses API input before the "
            "upstream call. Workaround for endpoints (e.g. NVIDIA-hosted gpt-oss) "
            "that 500 with KeyError 'content' on their own content-less reasoning "
            "items when echoed back across tool-use turns."
        ),
    )

    request_overrides: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Top-level fields forced onto every upstream /v1/responses and /v1/chat/completions request, over "
            "what the caller sent (extra_body only fills fields the caller left unset). A value replaces the "
            "caller's top-level field whole (`reasoning: {effort: high}` drops a caller's `reasoning.summary`). "
            "Not applied to /v1/embeddings. `model`, `input`, `messages` and `stream` are refused. For harnesses "
            "that cannot set these fields, e.g. the Codex CLI with a placeholder model name sends no `reasoning` "
            "or `include`."
        ),
    )

    drop_request_fields: list[str] = Field(
        default_factory=list,
        description=(
            "Top-level fields removed from every upstream /v1/responses and /v1/chat/completions request after "
            "extra_body, the caller's fields and request_overrides are merged. For providers that reject a field a "
            "harness always sends, e.g. a Claude endpoint refusing the vLLM-only `chat_template_kwargs` that the "
            "Stirrup agent sets. Not applied to /v1/embeddings. `model`, `input` and `messages` are refused, as is a field "
            "request_overrides also sets."
        ),
    )

    @model_validator(mode="after")
    def _validate_request_overrides(self) -> "SimpleModelServerConfig":
        # The model is always the configured one, and the payload and streaming mode are the caller's.
        refused = sorted({"model", "input", "messages", "stream"} & set(self.request_overrides))
        if refused:
            raise ValueError(f"request_overrides cannot set {refused}")
        refused = sorted({"model", "input", "messages"} & set(self.drop_request_fields))
        if refused:
            raise ValueError(f"drop_request_fields cannot drop {refused}")
        both = sorted(set(self.request_overrides) & set(self.drop_request_fields))
        if both:
            raise ValueError(f"request_overrides sets fields that drop_request_fields drops: {both}")
        return self


class SimpleModelServer(SimpleResponsesAPIModel):
    config: SimpleModelServerConfig

    def _hoists_carrier_custom_tools(self) -> bool:
        # Responses backends receive custom tools as declared; explicit drop policies still apply.
        return True

    def _upstream_body(self, body: BaseModel) -> Dict[str, Any]:
        """extra_body, then the caller's fields, then request_overrides, less drop_request_fields.

        The model is always the configured one.
        """
        body_dict = (
            self.config.extra_body | body.model_dump(exclude_unset=True) | deepcopy(self.config.request_overrides)
        )
        body_dict["model"] = self.config.openai_model
        for field in self.config.drop_request_fields:
            if field not in body_dict:
                continue
            body_dict.pop(field)
            if field not in self._logged_dropped_fields:
                self._logged_dropped_fields.add(field)
                LOG.warning(
                    "NeMo Gym server `%s`: dropping the request field %r (drop_request_fields). Logged once per field.",
                    self.config.name,
                    field,
                )
        return body_dict

    def _should_propagate_upstream_http_error(self, error: ClientResponseError) -> bool:
        # OpenAI and subclasses such as LiteLLM retain their opt-in HTTP policy.
        if error.status in self.config.propagate_upstream_http_status_codes:
            return True
        # A task-folder run whose harness reports a refusal of invalid run settings as a rejected request asks for
        # that 400 with the provider's reason; every other 400 stays the historical 500.
        global_config = getattr(self.server_client, "global_config_dict", None) or {}
        if error.status != 400 or not global_config.get(FORWARD_CONFIGURATION_REFUSALS_KEY_NAME):
            return False
        content = getattr(error, "response_content", None)
        return is_configuration_refusal(
            content.decode(errors="replace") if isinstance(content, bytes) else str(content or error.message)
        )

    def model_post_init(self, context):
        self._logged_dropped_fields: set[str] = set()
        self._client = NeMoGymAsyncOpenAI(
            base_url=self.config.openai_base_url,
            api_key=self.config.openai_api_key,
            default_headers=self.config.openai_default_headers,
            # An outside provider, never a NeMo Gym server: its busy answers are waited out on a time budget.
            internal=False,
            session_key_headers=self.config.session_key_headers,
            max_num_tries=self.config.upstream_max_num_tries,
            # A provider that refuses connections fails the call after max_http_attempts tries, like an HTTP
            # error; left unset, the transport would retry the connection forever.
            max_connection_retries=self.config.max_http_attempts,
            request_timeout_seconds=self.config.upstream_request_timeout_seconds,
            connect_timeout_seconds=self.config.upstream_connect_timeout_seconds,
            max_http_attempts=self.config.max_http_attempts,
            max_rate_limit_wait_seconds=self.config.max_rate_limit_wait_seconds,
        )
        self._semaphore = (
            MeteredSemaphore(
                self.config.max_concurrent_requests,
                component="model_server",
                limit_name="upstream_requests",
                server_name=self.config.name,
                admission_timeout_s=self.config.upstream_pool_timeout_seconds,
            )
            if self.config.max_concurrent_requests is not None
            else nullcontext()
        )

        return super().model_post_init(context)

    @asynccontextmanager
    async def _upstream_request_slot(self):
        """Hold one of this server's provider slots for a single attempt.

        ``upstream_pool_timeout_seconds`` bounds only the wait for a free slot,
        like a provider client's pool-acquire timeout; the provider call itself
        is bounded per attempt by ``upstream_request_timeout_seconds``. An
        acquired slot is always released here.
        """

        if self.config.max_concurrent_requests is None or self.config.upstream_pool_timeout_seconds is None:
            async with self._semaphore:
                yield
            return

        try:
            # The semaphore applies upstream_pool_timeout_seconds and counts the timeout.
            await self._semaphore.acquire()
        except TimeoutError as exc:
            raise TimeoutError(
                "Timed out acquiring an upstream provider slot after "
                f"{self.config.upstream_pool_timeout_seconds:g} seconds"
            ) from exc

        try:
            yield
        finally:
            self._semaphore.release()

    async def _call_upstream(
        self,
        operation: Callable[[], Awaitable[ResponseT]],
    ) -> ResponseT:
        retry_policy = self.config.upstream_retry_policy
        if retry_policy.max_attempts == 1:
            # Preserve the ordinary model server's historical behavior: one
            # request owns its concurrency slot until its one client call has
            # returned (including any retries performed inside that client).
            if retry_policy.pre_request_jitter_seconds is not None:
                await asyncio.sleep(random.uniform(*retry_policy.pre_request_jitter_seconds))
            async with self._upstream_request_slot():
                return await operation()

        last_error: Exception | None = None
        for attempt in range(retry_policy.max_attempts):
            if retry_policy.pre_request_jitter_seconds is not None:
                await asyncio.sleep(random.uniform(*retry_policy.pre_request_jitter_seconds))
            try:
                # Acquire per attempt so a failure releases its provider slot
                # before retry backoff instead of monopolizing capacity for
                # the full retry loop.
                async with self._upstream_request_slot():
                    return await operation()
            except PermanentEndpointError:
                # The client has stopped calling a spent or unauthorized endpoint,
                # so every later attempt would fail without reaching the provider.
                raise
            except ClientResponseError as exc:
                if exc.status in retry_policy.terminal_http_status_codes:
                    raise
                last_error = exc
            except Exception as exc:
                last_error = exc

            if attempt + 1 >= retry_policy.max_attempts:
                break

            base_backoff = retry_policy.backoff_initial_seconds * retry_policy.backoff_multiplier**attempt
            retry_wait = base_backoff + random.uniform(
                0.0,
                base_backoff * retry_policy.backoff_jitter_fraction,
            )
            LOG.warning(
                "Upstream provider request failed (%d/%d); retrying after %.1f seconds: %s",
                attempt + 1,
                retry_policy.max_attempts,
                retry_wait,
                last_error,
            )
            await asyncio.sleep(retry_wait)

        raise UpstreamRetriesExhaustedError(retry_policy.max_attempts, last_error) from last_error

    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming = Body()) -> NeMoGymResponse:
        body_dict = self._upstream_body(body)
        if self.config.drop_input_reasoning_items:
            input_items = body_dict.get("input")
            if isinstance(input_items, list):
                body_dict["input"] = [
                    item for item in input_items if not (isinstance(item, dict) and item.get("type") == "reasoning")
                ]

        async def create_and_validate() -> NeMoGymResponse:
            try:
                response_dict = await self._client.create_response(**body_dict)
            except ClientResponseError as error:
                raw_body = getattr(error, "response_content", None)
                refusal = provider_refusal(error.status, raw_body, self.config.provider_refusal_codes)
                if refusal is None:
                    raise
                return NeMoGymResponse.model_validate(
                    refusal_response(self.config.openai_model, refusal, raw_body, request=body_dict)
                )
            response_dict = _normalize_reasoning_content(response_dict)
            reasoning = response_dict.get("reasoning") if isinstance(response_dict, dict) else None
            if (
                self.config.reasoning_effort_none_replacement is not None
                and isinstance(reasoning, dict)
                and reasoning.get("effort") == "none"
            ):
                response_dict = dict(response_dict)
                response_dict["reasoning"] = {
                    **reasoning,
                    "effort": self.config.reasoning_effort_none_replacement,
                }
            return NeMoGymResponse.model_validate(response_dict)

        return await self._call_upstream(create_and_validate)

    async def chat_completions(
        self, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()
    ) -> NeMoGymChatCompletion:
        body_dict = self._upstream_body(body)

        async def create_and_validate() -> NeMoGymChatCompletion:
            try:
                response_dict = await self._client.create_chat_completion(**body_dict)
            except ClientResponseError as error:
                raw_body = getattr(error, "response_content", None)
                refusal = provider_refusal(error.status, raw_body, self.config.provider_refusal_codes)
                if refusal is None:
                    raise
                return NeMoGymChatCompletion.model_validate(
                    refusal_chat_completion(self.config.openai_model, refusal, raw_body)
                )
            return NeMoGymChatCompletion.model_validate(response_dict)

        return await self._call_upstream(create_and_validate)

    async def embeddings(self, body: dict = Body()) -> dict:
        """Pass an OpenAI-compatible embeddings request through to the provider; the configured model replaces the request's model."""
        body_dict = self.config.extra_body | body | {"model": self.config.openai_model}
        return await self._call_upstream(lambda: self._client.create_embeddings(**body_dict))


if __name__ == "__main__":
    SimpleModelServer.run_webserver()
