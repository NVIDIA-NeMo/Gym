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
# The sandbox runner imports this module with only Harbor installed, so it imports nemo_gym lazily.
import json
import re
from typing import Any, cast

import httpx
from harbor.llms.base import (
    BaseLLM,
    ContextLengthExceededError,
    LLMResponse,
    OutputLengthExceededError,
)
from harbor.models.metric import UsageInfo
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential


_RoutedExperts = list[list[list[int]]] | str
_RolloutDetailsKey = tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...] | None]

_RETRYABLE_STATUS_CODES = frozenset({408, 425, 429})

# Sent again: a request the model server never received in full, a connection that dropped (the model server cancels
# the request of a client that disconnects), or a reply that is not JSON. A read timeout is not: unless every hop to
# the engine passes the disconnect on, the first generation may still be running, and a resend could wait its whole
# timeout again. The run ends with model_transport_error, and the Environment Server's outcome policy decides whether
# to run the episode again.
_RESENDABLE_ERRORS = (
    httpx.ConnectTimeout,
    httpx.WriteTimeout,
    httpx.PoolTimeout,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
    json.JSONDecodeError,
)


def _is_transient_model_error(exc: BaseException) -> bool:
    """Whether a failed model call may succeed when sent again: HTTP 408, 425, 429 or 5xx, or a resendable error.

    Any other 4xx (400, 401, 403, 404, 413, 422, ...) fails the same way on every attempt. A read timeout is raised
    on the first attempt (see ``_RESENDABLE_ERRORS``).
    """
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code
        return status_code in _RETRYABLE_STATUS_CODES or 500 <= status_code < 600
    return isinstance(exc, _RESENDABLE_ERRORS)


_CONTEXT_LENGTH_ERROR_PHRASES = (
    "context length exceeded",
    "context_length_exceeded",
    "maximum context length",
    "model's context length",
    "`inputs` tokens + `max_new_tokens`",
)

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def chat_completion_params(
    responses_create_params: dict[str, Any], *, collect_rollout_details: bool = False
) -> dict[str, Any]:
    """The Chat Completions fields, other than messages, that Gym's Chat Completions converter derives."""
    if not responses_create_params:
        return {}

    from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
    from nemo_gym.models import ChatCompletionsConverter

    params_for_conversion = {key: value for key, value in responses_create_params.items() if key != "input"}
    params_for_conversion["input"] = []
    responses_params = NeMoGymResponseCreateParamsNonStreaming.model_validate(params_for_conversion)

    converter = ChatCompletionsConverter(
        return_token_id_information=collect_rollout_details,
    )
    chat_params = converter.responses_to_chat_completion_create_params(responses_params).model_dump(exclude_unset=True)

    chat_params.pop("messages", None)
    return chat_params


class NemoGymLLM(BaseLLM):
    """LLM backend that calls NeMo Gym model servers via chat completions."""

    def __init__(
        self,
        model_name: str,
        api_base: str,
        collect_rollout_details: bool = False,
        model_info: dict[str, Any] | None = None,
        responses_create_params: dict[str, Any] | None = None,
        timeout_sec: float = 600.0,
        *,
        chat_params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        """``chat_params`` replaces the conversion of ``responses_create_params`` where nemo_gym is not installed.

        ``headers`` go on every model request, for example an ``x-session-id`` that model-call capture joins on.
        """
        super().__init__(**kwargs)
        self._model_name = model_name
        self._api_base = api_base.rstrip("/")
        self._collect_rollout_details = collect_rollout_details
        self._model_info = model_info or {}
        self._timeout_sec = timeout_sec
        self._headers = dict(headers or {})

        # Reuse the session cookie so every turn reaches the same vLLM engine and
        # retains prefix-cache locality.
        self._http_client: httpx.AsyncClient | None = None

        # The next turn sends these back for vLLM on-policy correction.
        self._last_prompt_token_ids: list[int] | None = None
        self._last_completion_token_ids: list[int] | None = None
        self._last_logprobs: list[float] | None = None
        self._last_routed_experts: _RoutedExperts | None = None
        self._routed_experts_by_rollout_details: dict[_RolloutDetailsKey, _RoutedExperts] = {}
        self._ambiguous_routed_expert_keys: set[_RolloutDetailsKey] = set()

        self.context_length_exceeded = False
        self.last_response_id: str | None = None
        # Every answered call, in order; pending or unaccounted attempts keep aggregate usage unknown.
        self.response_ids: list[str] = []
        self.calls_without_usage = 0
        self.cached_usage_known = True
        self._extra_chat_params = (
            dict(chat_params)
            if chat_params is not None
            else chat_completion_params(
                responses_create_params or {}, collect_rollout_details=self._collect_rollout_details
            )
        )

    # The only retry layer for Terminus-2's model calls (StandaloneTerminus2 drops Harbor's): at most 3 attempts with
    # at most 15 s between them, so a call waits at most 30 s beyond its request timeouts. A read timeout is raised on
    # the first attempt, so a call waits at most one read timeout for its reply.
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=15),
        retry=retry_if_exception(_is_transient_model_error),
        reraise=True,
    )
    async def call(
        self,
        prompt: str,
        message_history: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        if message_history is None:
            message_history = []
        messages = message_history + [{"role": "user", "content": prompt}]

        # Attach the prior generation metadata used by vLLM to replace prefix tokens.
        if self._last_prompt_token_ids is not None:
            for msg in reversed(messages):
                if msg.get("role") == "assistant":
                    msg["prompt_token_ids"] = self._last_prompt_token_ids
                    msg["generation_token_ids"] = self._last_completion_token_ids or []
                    msg["generation_log_probs"] = self._last_logprobs or []
                    if self._last_routed_experts is not None:
                        msg["routed_experts"] = self._last_routed_experts
                    break

        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": messages,
        }
        payload.update(self._extra_chat_params)

        # The signal handler snapshots this counter before cancellation unwinds the await.
        # Keep failed/retried attempts unknown too; only a fully accounted response clears its entry.
        self.calls_without_usage += 1
        response_dict = await self._post_chat_completions(payload)

        # Gym's proxy uses this sentinel when it turns a vLLM context error into HTTP 200.
        if response_dict.get("id") == "chtcmpl-123":
            self.context_length_exceeded = True
            raise ContextLengthExceededError(
                f"Model {self._model_name} context length exceeded (detected fake response id='chtcmpl-123')"
            )
        response_id = response_dict.get("id")
        if isinstance(response_id, str) and response_id:
            self.last_response_id = response_id
            self.response_ids.append(response_id)

        choices = response_dict.get("choices", [])
        choice = choices[0] if isinstance(choices, list) and choices else {}
        message = choice.get("message", {}) if isinstance(choice, dict) else {}
        content = message.get("content", "") if isinstance(message, dict) else ""
        if content is None:
            content = ""
        reasoning_content = message.get("reasoning_content") if isinstance(message, dict) else None

        # Preserve server-supplied reasoning; otherwise parse complete tags or an
        # unmatched close tag whose opener came from the generation prompt.
        if reasoning_content is None and isinstance(content, str):
            if _THINK_OPEN in content:
                matches = _THINK_PATTERN.findall(content)
                remaining = _THINK_PATTERN.sub("", content)
                if matches:
                    if remaining:
                        reasoning_content = matches[0]
                        content = remaining
                    else:
                        # Keep reasoning-only output actionable without inventing tokens.
                        content = matches[0]
                        reasoning_content = None
            elif _THINK_CLOSE in content:
                parts = content.split(_THINK_CLOSE, 1)
                reasoning_content = parts[0]
                content = parts[1] if len(parts) > 1 else ""

        if isinstance(choice, dict) and choice.get("finish_reason") == "length":
            raise OutputLengthExceededError(
                f"Model {self._model_name} hit max_tokens limit. "
                "Response was truncated. Consider increasing max_tokens if possible.",
                truncated_response=content,
            )

        usage = self._extract_usage_info(response_dict)
        prompt_token_ids = None
        completion_token_ids = None
        logprobs = None
        if self._collect_rollout_details:
            prompt_token_ids, completion_token_ids = self._extract_token_ids(response_dict)
            logprobs = self._extract_logprobs(response_dict)
            routed_experts = self._extract_routed_experts(response_dict)
            self._last_prompt_token_ids = prompt_token_ids
            self._last_completion_token_ids = completion_token_ids
            self._last_logprobs = logprobs
            self._last_routed_experts = routed_experts
            self._store_routed_experts_for_rollout_details(
                prompt_token_ids,
                completion_token_ids,
                logprobs,
                routed_experts,
            )

        result = LLMResponse(
            content=content,
            reasoning_content=reasoning_content,
            usage=usage,
            prompt_token_ids=prompt_token_ids,
            completion_token_ids=completion_token_ids,
            logprobs=logprobs,
        )
        if usage is not None:
            self.calls_without_usage -= 1
        return result

    def get_model_context_limit(self) -> int:
        fallback_context_limit = 1000000

        try:
            max_input_tokens = self._model_info.get("max_input_tokens")
            if max_input_tokens is None:
                max_input_tokens = self._model_info.get("max_tokens")

            if isinstance(max_input_tokens, int) and max_input_tokens > 0:
                return max_input_tokens

            self._logger.warning(
                f"Model '{self._model_name}' info found but missing context limit fields. "
                f"Using fallback context limit: {fallback_context_limit}"
            )
        except Exception as e:
            self._logger.warning(
                f"Failed to retrieve model info for '{self._model_name}': {e}. "
                f"Using fallback context limit: {fallback_context_limit}"
            )

        return fallback_context_limit

    def get_model_output_limit(self) -> int | None:
        try:
            max_output_tokens = self._model_info.get("max_output_tokens")

            if max_output_tokens is None:
                self._logger.debug(f"Model '{self._model_name}' info found but missing max_output_tokens field.")

            if isinstance(max_output_tokens, int) and max_output_tokens > 0:
                return max_output_tokens

            return None
        except Exception as e:
            self._logger.debug(f"Failed to retrieve model info for '{self._model_name}': {e}.")
            return None

    async def _post_chat_completions(
        self, payload: dict[str, Any], timeout_sec: float | None = None
    ) -> dict[str, Any]:
        endpoint = self._chat_completions_endpoint()
        timeout = timeout_sec if timeout_sec is not None else self._timeout_sec
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=timeout, headers=self._headers)
        response = await self._http_client.post(endpoint, json=payload, timeout=timeout)

        if response.status_code >= 400:
            error_text = response.text.lower()
            if any(phrase in error_text for phrase in _CONTEXT_LENGTH_ERROR_PHRASES):
                self.context_length_exceeded = True
                raise ContextLengthExceededError(f"Model {self._model_name} context length exceeded: {response.text}")
            response.raise_for_status()

        return response.json()

    async def aclose(self) -> None:
        """Close the episode's persistent HTTP client."""
        if self._http_client is not None:
            try:
                await self._http_client.aclose()
            finally:
                self._http_client = None

    def _chat_completions_endpoint(self) -> str:
        if self._api_base.endswith("/v1"):
            return f"{self._api_base}/chat/completions"
        return f"{self._api_base}/v1/chat/completions"

    def _extract_token_ids(self, response: dict[str, Any]) -> tuple[list[int] | None, list[int] | None]:
        choices = response.get("choices", [])
        choice = choices[0] if isinstance(choices, list) and choices else {}
        message = choice.get("message", {}) if isinstance(choice, dict) else {}

        prompt_token_ids = message.get("prompt_token_ids") if isinstance(message, dict) else None
        if prompt_token_ids is None:
            prompt_token_ids = response.get("prompt_token_ids")

        completion_token_ids = message.get("generation_token_ids") if isinstance(message, dict) else None

        return (
            self._normalize_token_ids(prompt_token_ids),
            self._normalize_token_ids(completion_token_ids),
        )

    def _extract_logprobs(self, response: dict[str, Any]) -> list[float] | None:
        choices = response.get("choices", [])
        if not isinstance(choices, list) or not choices:
            return None

        choice = choices[0]
        if not isinstance(choice, dict):
            return None

        message = choice.get("message", {})
        if isinstance(message, dict):
            generation_log_probs = message.get("generation_log_probs")
            if isinstance(generation_log_probs, list):
                return [float(lp) for lp in generation_log_probs if isinstance(lp, (int, float))] or None

        logprobs_data = choice.get("logprobs")
        if isinstance(logprobs_data, dict):
            content = logprobs_data.get("content", [])
            extracted = [
                token_data["logprob"]
                for token_data in content
                if isinstance(token_data, dict) and "logprob" in token_data
            ]
            if extracted:
                return extracted

        return None

    def _extract_routed_experts(self, response: dict[str, Any]) -> _RoutedExperts | None:
        choices = response.get("choices", [])
        choice = choices[0] if isinstance(choices, list) and choices else {}
        message = choice.get("message", {}) if isinstance(choice, dict) else {}
        routed_experts = message.get("routed_experts") if isinstance(message, dict) else None
        if routed_experts is None:
            routed_experts = response.get("routed_experts")
        if not isinstance(routed_experts, (list, str)):
            return None
        return cast(_RoutedExperts, routed_experts)

    def _store_routed_experts_for_rollout_details(
        self,
        prompt_token_ids: list[int] | None,
        completion_token_ids: list[int] | None,
        logprobs: list[float] | None,
        routed_experts: _RoutedExperts | None,
    ) -> None:
        if routed_experts is None:
            return

        key = self._rollout_details_key(prompt_token_ids, completion_token_ids, logprobs)
        if key is None:
            return

        if key in self._routed_experts_by_rollout_details:
            self._ambiguous_routed_expert_keys.add(key)
            self._routed_experts_by_rollout_details.pop(key, None)
            return

        if key not in self._ambiguous_routed_expert_keys:
            self._routed_experts_by_rollout_details[key] = routed_experts

    def pop_routed_experts_for_rollout_details(
        self,
        prompt_token_ids: list[int] | None,
        completion_token_ids: list[int] | None,
        logprobs: list[float] | None,
    ) -> _RoutedExperts | None:
        key = self._rollout_details_key(prompt_token_ids, completion_token_ids, logprobs)
        if key is None or key in self._ambiguous_routed_expert_keys:
            return None
        return self._routed_experts_by_rollout_details.pop(key, None)

    @staticmethod
    def _rollout_details_key(
        prompt_token_ids: list[int] | None,
        completion_token_ids: list[int] | None,
        logprobs: list[float] | None,
    ) -> _RolloutDetailsKey | None:
        if prompt_token_ids is None or completion_token_ids is None:
            return None

        logprobs_key = tuple(logprobs) if logprobs is not None else None
        return (tuple(prompt_token_ids), tuple(completion_token_ids), logprobs_key)

    def _extract_usage_info(self, response: dict[str, Any]) -> UsageInfo | None:
        usage = response.get("usage")
        if not isinstance(usage, dict) or not all(
            type(usage.get(key)) is int and usage[key] >= 0 for key in ("prompt_tokens", "completion_tokens")
        ):
            return None

        prompt_tokens = usage["prompt_tokens"]
        completion_tokens = usage["completion_tokens"]
        prompt_tokens_details = usage.get("prompt_tokens_details") or {}
        cache_tokens = prompt_tokens_details.get("cached_tokens") if isinstance(prompt_tokens_details, dict) else None
        if type(cache_tokens) is not int or cache_tokens < 0:
            self.cached_usage_known = False
            # Harbor's UsageInfo requires a number; keep the missing detail separately for the Gym response.
            cache_tokens = 0

        return UsageInfo(
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            cache_tokens=int(cache_tokens),
            cost_usd=0.0,
        )

    def _normalize_token_ids(self, token_ids: Any) -> list[int] | None:
        if not isinstance(token_ids, list):
            return None

        normalized: list[int] = []
        for token_id in token_ids:
            if isinstance(token_id, int):
                normalized.append(token_id)
                continue
            if isinstance(token_id, str):
                stripped = token_id.removeprefix("token_id:")
                if stripped.isdigit():
                    normalized.append(int(stripped))
                    continue
            return None

        return normalized or None
