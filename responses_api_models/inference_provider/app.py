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
"""Server for any hosted inference provider that exposes an OpenAI-compatible /v1/chat/completions endpoint.

Supports: Fireworks, Together.ai, Baseten, DeepInfra, Nebius, Friendli,
OpenRouter, HF Inference, Gemini and any other OpenAI-compatible provider.

For training workloads that require token IDs, use vllm_model instead.
"""

from asyncio import Semaphore
from time import time
from typing import Any, Dict, List, Optional

from fastapi import Request
from pydantic import Field, PositiveFloat, PositiveInt

from nemo_gym.client import NeMoGymAsyncOpenAI
from nemo_gym.core import (
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    current_rollout_id,
)
from nemo_gym.models import BaseResponsesAPIModelConfig, Body, ChatCompletionsConverter, SimpleResponsesAPIModel
from nemo_gym.models.model_call_capture import note_finish_reason
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


def _reasoning_to_fields(messages: List[Dict[str, Any]], *, interleaved: bool) -> None:
    """Move replayed assistant reasoning into the provider's reasoning fields.

    Responses history is converted to Chat Completions with reasoning represented as
    ``<think>`` tags. Providers that run a reasoning parser need the prior reasoning
    in their structured fields to preserve the model's working state across turns.
    """
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue

        reasoning: Optional[str] = None
        content = message.get("content")
        if isinstance(content, str):
            matches, remaining_content = ChatCompletionsConverter._parse_think_tags(content)
            message["content"] = remaining_content
            if matches:
                reasoning = matches[0]
        elif isinstance(content, list):
            for content_item in content:
                if not isinstance(content_item, dict) or not isinstance(content_item.get("text"), str):
                    continue
                matches, remaining_content = ChatCompletionsConverter._parse_think_tags(content_item["text"])
                content_item["text"] = remaining_content
                if matches and reasoning is None:
                    reasoning = matches[0]

        if reasoning and interleaved:
            message["reasoning_content"] = reasoning
            message["reasoning"] = reasoning


class InferenceProviderConfig(BaseResponsesAPIModelConfig):
    base_url: str
    api_key: str
    model: str

    uses_reasoning_parser: bool = False
    # Replay prior assistant reasoning in the provider's structured fields, matching vllm_model.
    # Disable this for providers that reject reasoning_content/reasoning on assistant messages.
    uses_interleaved_reasoning: bool = True
    num_concurrent_requests: int = 1000
    extra_body: Dict[str, Any] = Field(default_factory=dict)

    # Optional bounds on a call to the provider. Each defaults to None, which keeps the client's unbounded behaviour.
    request_timeout_seconds: Optional[PositiveFloat] = None
    """Total time limit for each HTTP attempt to the provider, not for the whole call. A timed-out attempt is retried
    like any other transport error. None means no limit."""
    max_connection_retries: Optional[PositiveInt] = None
    """Connection-error attempts before raising: N allows N attempts, so 1 means no retry.
    Also caps the timeout/error retry path, not the separate HTTP-status retry loop.
    None adds no caller-specified cap."""
    connection_retry_timeout_s: Optional[PositiveFloat] = None
    """Wall-clock seconds one call may spend retrying connection errors before raising the first one. Any answer from
    the provider closes the window. None retries without a time limit."""

    correlate_via_user_field: bool = False
    """Forward the current rollout id (see ``nemo_gym.core.episode_context``) as
    the outbound request's standard OpenAI ``user`` field, so a downstream
    provider that inspects it can correlate per-turn calls back to the same
    rollout. A no-op for any provider that ignores ``user``. Never overrides
    an explicit ``user`` already present on the request."""


class InferenceProvider(SimpleResponsesAPIModel):
    config: InferenceProviderConfig

    def model_post_init(self, context):
        self._client = NeMoGymAsyncOpenAI(
            base_url=self.config.base_url,
            api_key=self.config.api_key,
            # An outside provider, never a NeMo Gym server: its busy answers are waited out on a time budget.
            internal=False,
            request_timeout_seconds=self.config.request_timeout_seconds,
            max_connection_retries=self.config.max_connection_retries,
            connection_retry_timeout_s=self.config.connection_retry_timeout_s,
        )
        self._converter = ChatCompletionsConverter(
            return_token_id_information=False,
            uses_reasoning_parser=self.config.uses_reasoning_parser,
            custom_tool_strategy=self.config.custom_tool_strategy,
        )
        self._semaphore = Semaphore(self.config.num_concurrent_requests)
        return super().model_post_init(context)

    def _mints_response_ids(self) -> bool:
        # responses() builds each response from a chat completion.
        return True

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        chat_completion_create_params = self._converter.responses_to_chat_completion_create_params(body)
        body.model = self.config.model

        chat_completion_response = await self.chat_completions(request, chat_completion_create_params)

        response = self._converter.chat_completion_to_response(
            responses_create_params=body,
            chat_completion=chat_completion_response,
        )
        note_finish_reason(request, chat_completion_response.choices[0].finish_reason)
        return response.model_copy(update={"created_at": int(time())})

    async def chat_completions(
        self, request: Request, body: NeMoGymChatCompletionCreateParamsNonStreaming = Body()
    ) -> NeMoGymChatCompletion:
        body_dict = body.model_dump(exclude_unset=True)
        body_dict["model"] = self.config.model

        if self.config.extra_body:
            body_dict = self.config.extra_body | body_dict

        if self.config.correlate_via_user_field and "user" not in body_dict:
            rollout_id = current_rollout_id()
            if rollout_id is not None:
                body_dict["user"] = rollout_id

        if self.config.uses_reasoning_parser:
            _reasoning_to_fields(body_dict.get("messages", []), interleaved=self.config.uses_interleaved_reasoning)

        async with self._semaphore:
            chat_completion_dict = await self._client.create_chat_completion(**body_dict)

        choice_dict = chat_completion_dict["choices"][0]
        if self.config.uses_reasoning_parser:
            reasoning_content = choice_dict["message"].get("reasoning_content") or choice_dict["message"].get(
                "reasoning"
            )
            if reasoning_content:
                choice_dict["message"].pop("reasoning_content", None)
                choice_dict["message"].pop("reasoning", None)
                choice_dict["message"]["content"] = self._converter._wrap_reasoning_in_think_tags(
                    [reasoning_content]
                ) + (choice_dict["message"].get("content") or "")

        return NeMoGymChatCompletion.model_validate(chat_completion_dict)

    async def embeddings(self, body: dict = Body()) -> dict:
        """Pass an OpenAI-compatible embeddings request through to the provider; the configured model replaces the request's model."""
        body_dict = self.config.extra_body | body | {"model": self.config.model}
        async with self._semaphore:
            return await self._client.create_embeddings(**body_dict)


if __name__ == "__main__":
    InferenceProvider.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = InferenceProvider.run_webserver()  # noqa: F401
