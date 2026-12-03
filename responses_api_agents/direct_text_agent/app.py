# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One text-only model call per agent session."""

import asyncio
from dataclasses import dataclass, field

from fastapi import Body, Request
from pydantic import BaseModel, Field

from nemo_gym.agents import (
    AGENT_TIMEOUT_METADATA_KEY,
    ActivationConflictError,
    AgentCloseSessionResponse,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    OrderedOperationLedger,
    SimpleResponsesAPIAgent,
    resolve_agent_timeout,
)
from nemo_gym.client import get_response_json, raise_boundary_failure
from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    current_model_sampling_segment,
)
from nemo_gym.models import ChatCompletionsConverter
from nemo_gym.trajectory import AgentObservationBundle, ObservationGap
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


class DirectTextAgentConfig(BaseResponsesAPIAgentConfig):
    model_server: ModelServerRef
    max_output_tokens: int = Field(default=4096, gt=0)
    request_timeout_sec: float = Field(default=600, gt=0, allow_inf_nan=False)


class _ActivationRequest(BaseModel):
    chat: NeMoGymChatCompletionCreateParamsNonStreaming
    timeout: float
    sampling_segment: str | None


@dataclass
class DirectTextSession(AgentSessionState):
    activation: OrderedOperationLedger[NeMoGymResponse] = field(default_factory=OrderedOperationLedger)


class DirectTextAgent(SimpleResponsesAPIAgent):
    """Answer a single text instruction and return the model response to the environment server."""

    config: DirectTextAgentConfig
    ray_enabled = False

    async def _seed_agent_session_state(self, body: AgentSeedSessionRequest) -> DirectTextSession:
        if self.effective_tool_accesses(body):
            raise AgentSeedRejectedError("Direct text does not accept tool grants")
        # The environment server owns the task sandbox. Inference needs only the instruction.
        return DirectTextSession(request=body)

    async def _close_agent_session_state(self, state: DirectTextSession) -> AgentCloseSessionResponse:
        await state.activation.close(timeout=self.config.session_close_timeout_seconds)
        return AgentCloseSessionResponse(
            agent_session_id=state.request.agent_session_id,
            agent_observations=AgentObservationBundle(
                source="direct_text", gaps=[ObservationGap(code="observation_capture_failed")]
            ),
        )

    async def responses(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming = Body()
    ) -> NeMoGymResponse:
        """Make one tool-free Chat Completions request for this seeded session."""
        session_id = self._agent_session_id_from_request(request)
        if session_id is None:
            raise AgentSessionConflictError("Seed a direct text session before inference")
        state = self._require_agent_session(session_id)
        if not isinstance(state, DirectTextSession):
            raise TypeError("Expected a direct text session")
        rollout_id = request.path_params.get("rollout_id")
        if rollout_id is not None and rollout_id != state.request.episode_id.capture_key:
            raise AgentSessionConflictError("Activation rollout does not match the seeded session")

        _validate_controls(body)
        instruction = _instruction(body)
        ceiling = self.config.request_timeout_sec
        if state.request.agent_timeout_sec is not None:
            ceiling = min(ceiling, state.request.agent_timeout_sec)
        activation = _ActivationRequest(
            chat=NeMoGymChatCompletionCreateParamsNonStreaming(
                model=body.model or self.config.model_server.name,
                messages=[{"role": "user", "content": instruction}],
                stream=False,
                tool_choice="none",
                max_completion_tokens=body.max_output_tokens or self.config.max_output_tokens,
                temperature=body.temperature,
                top_p=body.top_p,
            ),
            timeout=resolve_agent_timeout(body.metadata, ceiling=ceiling),
            sampling_segment=current_model_sampling_segment(),
        )
        try:
            return await state.activation.execute(
                index=1, request=activation, operation=lambda: self._infer(request, activation, instruction)
            )
        except ActivationConflictError as error:
            raise AgentSessionConflictError(str(error)) from error
        except asyncio.CancelledError as error:
            if not asyncio.current_task().cancelling():
                raise AgentSessionConflictError("Agent session closed during inference") from error
            raise

    async def _infer(self, request: Request, activation: _ActivationRequest, instruction: str) -> NeMoGymResponse:
        chat = activation.chat
        async with asyncio.timeout(activation.timeout):
            return await self._complete(request, chat, instruction, timeout=activation.timeout)

    async def _complete(
        self,
        request: Request,
        chat: NeMoGymChatCompletionCreateParamsNonStreaming,
        instruction: str,
        *,
        timeout: float,
    ) -> NeMoGymResponse:
        http_response = await self.server_client.post(
            server_name=self.config.model_server.name,
            url_path=self.url_path_for_request("/v1/chat/completions", request),
            json=chat.model_dump(exclude_none=True, exclude_unset=True),
            cookies=request.cookies,
            timeout=timeout,
        )
        await raise_boundary_failure(http_response)
        completion = NeMoGymChatCompletion.model_validate(await get_response_json(http_response))
        if any(choice.message.tool_calls or choice.message.function_call for choice in completion.choices):
            raise ValueError("Policy returned a tool call in a no-tool evaluation")
        public_request = NeMoGymResponseCreateParamsNonStreaming(
            input=instruction,
            model=chat.model,
            tool_choice="none",
            max_output_tokens=chat.max_completion_tokens,
            temperature=chat.temperature,
            top_p=chat.top_p,
        )
        return ChatCompletionsConverter(return_token_id_information=False).chat_completion_to_response(
            public_request, completion
        )


def _validate_controls(body: NeMoGymResponseCreateParamsNonStreaming) -> None:
    if body.tools or body.tool_choice not in ("auto", "none"):
        raise AgentSeedRejectedError("Direct text does not accept model tools")
    if body.max_output_tokens is not None and body.max_output_tokens <= 0:
        raise AgentSeedRejectedError("max_output_tokens must be positive")
    if (body.metadata or {}).keys() - {AGENT_TIMEOUT_METADATA_KEY}:
        raise AgentSeedRejectedError(f"Direct text metadata supports only {AGENT_TIMEOUT_METADATA_KEY}")
    unsupported = body.model_dump(
        exclude_defaults=True,
        exclude_none=True,
        exclude={
            "input",
            "model",
            "max_output_tokens",
            "temperature",
            "top_p",
            "metadata",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "stream",
        },
    )
    if unsupported.get("background") is False:
        del unsupported["background"]
    if unsupported:
        raise AgentSeedRejectedError(f"Unsupported direct text request controls: {', '.join(sorted(unsupported))}")


def _instruction(body: NeMoGymResponseCreateParamsNonStreaming) -> str:
    inputs = body.input
    if isinstance(inputs, str) and inputs.strip():
        return inputs
    if not isinstance(inputs, str) and len(inputs) == 1:
        message = inputs[0]
        if (
            isinstance(message, NeMoGymEasyInputMessage)
            and message.role == "user"
            and isinstance(message.content, str)
            and message.content.strip()
        ):
            return message.content
    raise AgentSeedRejectedError("Direct text requires one nonempty user instruction")


if __name__ == "__main__":
    DirectTextAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = DirectTextAgent.run_webserver()
