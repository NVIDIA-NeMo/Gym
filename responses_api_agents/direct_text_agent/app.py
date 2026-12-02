# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One text-only model call per agent session."""

import asyncio
from dataclasses import dataclass, field

from fastapi import Body, Request
from pydantic import Field

from nemo_gym.agents import (
    AgentCloseSessionResponse,
    AgentSeedRejectedError,
    AgentSeedSessionRequest,
    AgentSessionConflictError,
    AgentSessionState,
    BaseResponsesAPIAgentConfig,
    SimpleResponsesAPIAgent,
)
from nemo_gym.client import get_response_json, raise_boundary_failure
from nemo_gym.config import ModelServerRef
from nemo_gym.core import (
    NeMoGymChatCompletion,
    NeMoGymChatCompletionCreateParamsNonStreaming,
    NeMoGymEasyInputMessage,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
)
from nemo_gym.models import ChatCompletionsConverter
from nemo_gym.trajectory import AgentObservationBundle, ObservationGap
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


class DirectTextAgentConfig(BaseResponsesAPIAgentConfig):
    model_server: ModelServerRef
    max_output_tokens: int = Field(default=4096, gt=0)
    request_timeout_sec: float = Field(default=600, gt=0)


@dataclass
class DirectTextSession(AgentSessionState):
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    response: NeMoGymResponse | None = None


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
        async with state.lock:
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
        if body.tools:
            raise AgentSeedRejectedError("Direct text does not accept model tools")
        instruction = _instruction(body)
        async with state.lock:
            if state.response is None:
                state.response = await self._infer(request, body, instruction)
            return state.response

    async def _infer(
        self, request: Request, body: NeMoGymResponseCreateParamsNonStreaming, instruction: str
    ) -> NeMoGymResponse:
        chat = NeMoGymChatCompletionCreateParamsNonStreaming(
            model=body.model or self.config.model_server.name,
            messages=[{"role": "user", "content": instruction}],
            stream=False,
            tool_choice="none",
            max_completion_tokens=body.max_output_tokens or self.config.max_output_tokens,
            temperature=body.temperature,
            top_p=body.top_p,
        )
        http_response = await self.server_client.post(
            server_name=self.config.model_server.name,
            url_path=self.url_path_for_request("/v1/chat/completions", request),
            json=chat.model_dump(exclude_none=True, exclude_unset=True),
            cookies=request.cookies,
            timeout=self.config.request_timeout_sec,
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
