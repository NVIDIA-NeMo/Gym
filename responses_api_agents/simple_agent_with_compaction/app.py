# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The simple-agent loop with opt-in shared semantic context management."""

import json
from typing import Any

from fastapi import Request, Response
from pydantic import ConfigDict, Field, ValidationError

from nemo_gym.agents import BaseResponsesAPIAgentConfig, Body, SimpleResponsesAPIAgent
from nemo_gym.agents.context_management import ContextHistoryConfig, ContextManagedResponsesClient
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import (
    TOKEN_CAPTURE_BLOCK,
    AggregateMetrics,
    AggregateMetricsRequest,
    ModelServerRef,
    ResourcesServerRef,
)
from nemo_gym.core import (
    AGENT_LIMIT,
    FailureBoundary,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    accumulate_response_usage,
    observe_scored_despite_failure,
)
from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyRequest, BaseVerifyResponse
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.simple_agent.app import mark_missing_assistant_output


class SimpleAgentWithCompactionConfig(BaseResponsesAPIAgentConfig):
    resources_server: ResourcesServerRef
    model_server: ModelServerRef
    max_steps: int = Field(default=256, ge=1)
    token_id_capture: bool = True
    context_history: ContextHistoryConfig = Field(default_factory=ContextHistoryConfig)

    def model_post_init(self, context: Any) -> None:
        if self.max_steps > self.context_history.max_model_calls:
            raise ValueError("max_steps must not exceed context_history.max_model_calls")


class SimpleAgentWithCompactionRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")


class SimpleAgentWithCompactionVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")


class SimpleAgentWithCompactionVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")


def _without_raw_images(items: list[dict] | str) -> list[dict] | str:
    """Keep the semantic skeleton; raw media is already captured by the framework."""
    if isinstance(items, str):
        return items
    projected_items = []
    for item in items:
        projected = dict(item)
        if isinstance(projected.get("content"), list):
            projected["content"] = [
                part
                for part in projected["content"]
                if not (isinstance(part, dict) and part.get("type") in {"input_image", "image", "image_url"})
            ]
        projected_items.append(projected)
    return projected_items


class SimpleAgentWithCompaction(SimpleResponsesAPIAgent):
    config: SimpleAgentWithCompactionConfig

    async def _tool_response_items(self, output: str, call_id: str) -> list:
        """Agent-specific observation decoding; manufactured/image agents may override."""
        return [NeMoGymFunctionCallOutput(type="function_call_output", call_id=call_id, output=output)]

    async def _seed_session_response_messages(self, seed_session_response) -> list[NeMoGymEasyInputMessage]:
        return []

    async def _create_episode(
        self,
        body: NeMoGymResponseCreateParamsNonStreaming,
        *,
        logical_rollout_id: str,
        resources_server_cookies: Any = None,
        seed_observations: list | None = None,
    ) -> tuple[NeMoGymResponse, dict]:
        client = ContextManagedResponsesClient(
            server_client=self.server_client,
            model_server=self.config.model_server,
            logical_rollout_id=logical_rollout_id,
            config=self.config.context_history,
            initial_request=body,
            seed_observations=seed_observations or (),
        )
        cookies = dict(resources_server_cookies or {})
        usage = None
        for _ in range(self.config.max_steps):
            model_response = await client.create()
            usage = accumulate_response_usage(usage, model_response.usage)
            if model_response.error is not None or model_response.status == "failed":
                break
            if model_response.incomplete_details:
                break
            calls = [item for item in model_response.output if item.type == "function_call"]
            if not calls:
                if not any(item.type == "message" and item.role == "assistant" for item in model_response.output):
                    mark_missing_assistant_output(model_response)
                break
            for call in calls:
                try:
                    arguments = json.loads(call.arguments)
                except (json.JSONDecodeError, TypeError) as exc:
                    tool_output = json.dumps({"error": f"Invalid tool call arguments: {exc!r}"})
                else:
                    # Definite HTTP errors are model-visible observations, as in simple_agent.
                    # Transport/read errors propagate: replaying a mutating tool is unsafe.
                    tool_response = await self.server_client.post(
                        server_name=self.config.resources_server.name,
                        url_path=f"/{call.name}",
                        json=arguments,
                        cookies=cookies,
                        # The model named this path: without the run's token it reaches no route that requires it.
                        send_run_token=False,
                        _resend_after_disconnect=False,
                    )
                    tool_output = (await tool_response.content.read()).decode()
                    cookies.update(tool_response.cookies)
                try:
                    observations = await self._tool_response_items(tool_output, call.call_id)
                except ValidationError as exc:
                    observations = [
                        NeMoGymFunctionCallOutput(
                            type="function_call_output",
                            call_id=call.call_id,
                            output=json.dumps({"error": f"Invalid tool envelope: {exc!r}"}),
                        )
                    ]
                client.append_observation(observations)
        else:
            # The reward and the response sent to verification are unchanged; the cap is recorded as a limit that
            # ended the run, so the rollout is not mistaken for one that finished.
            observe_scored_despite_failure(
                boundary=FailureBoundary.AGENT,
                failure_kind=AGENT_LIMIT,
                failure_reason=f"The run reached max_steps ({self.config.max_steps}) with tool calls still pending",
                stage="agent",
            )
        # ID still identifies the last selected action while output accumulates the
        # ordinary semantic conversation for verification.
        client.finish(model_response)
        response = NeMoGymResponse.model_validate(
            model_response.model_dump() | {"output": client.output_items, "usage": usage}
        )
        cookies.update(client.cookies)
        return response, cookies

    def _require_capture(self, logical_rollout_id: str | None) -> str:
        if not self._token_id_capture_enabled() or not logical_rollout_id or "/" in logical_rollout_id:
            raise ValueError("This agent requires training token capture and a framework logical rollout ID")
        history = self.config.context_history
        rewrites = history.enabled and history.policy.type != "identity"
        capture = self.server_client.global_config_dict.get(TOKEN_CAPTURE_BLOCK) or {}
        if (rewrites or history.guards.max_total_tokens is not None) and capture.get(
            "parent_resolution"
        ) != "source_history":
            raise ValueError(
                "A rewriting context_history policy or a token guard requires "
                "token_id_capture.parent_resolution=source_history"
            )
        return logical_rollout_id

    async def responses(
        self,
        request: Request,
        response: Response,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        owner = self._require_capture(request.path_params.get("rollout_id"))
        model_response, cookies = await self._create_episode(
            body, logical_rollout_id=owner, resources_server_cookies=request.cookies
        )
        for key, value in cookies.items():
            response.set_cookie(key, value)
        return model_response

    async def run(
        self, request: Request, body: SimpleAgentWithCompactionRunRequest
    ) -> SimpleAgentWithCompactionVerifyResponse:
        owner = self._require_capture(self.rollout_id_from_run(body))
        cookies = dict(request.cookies)
        seed_response = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/seed_session",
            json=body.model_dump(),
            cookies=cookies,
            _resend_after_disconnect=False,
        )
        await raise_for_status(seed_response)
        seed_cookies = self._cookie_values(seed_response.cookies)
        cookies = self._cookie_values(cookies) | seed_cookies
        resources_session_id = self._resources_session_id_from_seed_sync(seed_response, cookies=seed_cookies)
        needs_close = True
        try:
            if resources_session_id is None:
                resources_session_id = await self.resources_session_id_from_seed(seed_response, cookies=seed_cookies)
            seed_observations = await self._seed_session_response_messages(seed_response)
            model_response, cookies = await self._create_episode(
                body.responses_create_params,
                logical_rollout_id=owner,
                resources_server_cookies=cookies,
                seed_observations=seed_observations,
            )
            payload = body.model_dump() | {"response": model_response.model_dump()}
            if self.config.skip_verification:
                verified = payload | {
                    "reward": float(self.config.skip_verification_reward),
                    "verification_skipped": True,
                }
            else:
                payload["response"]["output"] = [
                    *(item.model_dump() for item in seed_observations),
                    *payload["response"]["output"],
                ]
                verify_response = await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path="/verify",
                    json=SimpleAgentWithCompactionVerifyRequest.model_validate(payload).model_dump(),
                    cookies=cookies,
                    _resend_after_disconnect=False,
                )
                await raise_for_status(verify_response)
                verified = await get_response_json(verify_response)
                needs_close = False
            # Reward belongs to the ordinary verifier; this metadata never grants validity.
            # Project only after verification: the framework already captures processed media,
            # while the verifier above still sees every observation occurrence.
            # Preserve verifier annotations, just as simple_agent does. Only the media
            # transport projection is ours; capture evidence remains in shared capture.
            transport_response = dict(verified["response"])
            transport_response["output"] = _without_raw_images(transport_response["output"])
            input_echo = dict(verified["responses_create_params"])
            input_echo["input"] = _without_raw_images(input_echo["input"])
            return SimpleAgentWithCompactionVerifyResponse.model_validate(
                verified
                | {
                    "response": transport_response,
                    "responses_create_params": input_echo,
                }
            )
        finally:
            if needs_close:
                await self.close_resources_session_for_run(
                    resources_server_name=self.config.resources_server.name,
                    body=body,
                    cookies=cookies,
                    resources_session_id=resources_session_id,
                    extra_post_kwargs={"_resend_after_disconnect": False},
                )

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        if self.config.skip_verification:
            return await super().aggregate_metrics(body)
        response = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/aggregate_metrics",
            json=body,
            _resend_after_disconnect=False,
        )
        await raise_for_status(response)
        return AggregateMetrics.model_validate(await get_response_json(response))


if __name__ == "__main__":
    SimpleAgentWithCompaction.run_webserver()

elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level app.
    app = SimpleAgentWithCompaction.run_webserver()  # noqa: F401
