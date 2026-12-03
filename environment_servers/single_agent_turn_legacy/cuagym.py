# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUA browser wire adapter for the shared seed → agent → close → verify lifecycle."""

import asyncio

import aiohttp

from environment_servers.single_agent_turn.app import SessionHandles
from environment_servers.single_agent_turn_legacy.app import SingleAgentTurnLegacyEnvironmentServer
from nemo_gym.agents import AgentSeedSessionRequest, AgentSeedSessionResponse
from nemo_gym.client import get_response_json, raise_boundary_failure, raise_for_status
from nemo_gym.config import get_first_server_config_dict
from nemo_gym.core import NeMoGymResponse
from nemo_gym.server_runtime import (
    AgentContext,
    DirectHTTPToolAccess,
    ResourcesSeedSessionResponse,
    SingleAgentTurnRequest,
    SingleAgentTurnResult,
    dependency_failure,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from resources_servers.cuagym.schemas import (
    WebArenaAgentRunRequest,
    WebArenaFinalizeResponse,
    WebArenaResponseCreateParams,
    WebArenaSeedSessionResponse,
)
from responses_api_agents.webarena_agent.app import (
    _MASKED_REASONS,
    WebAgent,
    WebArenaTerminationMetadata,
    _without_raw_images,
)


class CuaGymEnvironmentServer(SingleAgentTurnLegacyEnvironmentServer):
    """Keep shared admission, failure, checkpoint and shutdown cleanup behavior."""

    def checkpoint_mode_in_effect(self):
        # A running browser lease cannot be exported or resumed after replacement.
        return "restart_only"

    async def _browser_seed(
        self, request: SingleAgentTurnRequest, handles: SessionHandles
    ) -> WebArenaSeedSessionResponse:
        row = request.task.task_input.task_data | {
            "responses_create_params": request.task.task_input.responses_create_params.model_dump(mode="json")
        }
        body = WebArenaAgentRunRequest.model_validate(row)
        raw = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/seed_session",
            json={"request_id": handles.resources_session_id, "task": body.task_payload.model_dump(mode="json")},
        )
        await raise_boundary_failure(raw)
        handles.resources_cookies = {key: getattr(value, "value", value) for key, value in raw.cookies.items()}
        seed = WebArenaSeedSessionResponse.model_validate(await get_response_json(raw))
        handles.observation = seed.model_dump_json()
        if not seed.obs:
            raise ValueError("CUA resources seed returned no observation")
        return seed

    async def _seed_resources(self, request, handles):
        await self._browser_seed(request, handles)
        # The CUA protocol uses env_id rather than a session cookie. The adapter retains its wire reply.
        return ResourcesSeedSessionResponse(resources_session_id=handles.resources_session_id)

    async def _seed_agent(self, request, handles, seed, tool_server_accesses=(), *, sandbox_access=None):
        browser = WebArenaSeedSessionResponse.model_validate_json(handles.observation)
        if sandbox_access is not None or tool_server_accesses:
            raise ValueError("CUA episodes grant the browser protocol, not task sandboxes or additional tools")
        if request.task.task_input.agent_seed_context is not None:
            raise ValueError("CUA environment owns the browser episode context")
        grant = DirectHTTPToolAccess(
            name=f"{self.config.resources_server.name}.direct_http",
            required=True,
            base_url=self.server_client._resolve_base_url(self.config.resources_server.name),
            cookies=handles.resources_cookies,
        )
        raw = await self.server_client.post(
            server_name=self.config.agent_server.name,
            url_path="/v1/agent_sessions",
            json=AgentSeedSessionRequest(
                agent_session_id=handles.agent_session_id,
                episode_id=request.episode_id,
                task_id=request.task.task_id,
                tool_accesses=[grant],
                agent_context=AgentContext(
                    values={
                        "env_id": browser.env_id,
                        "group_id": request.task.task_id.task_id,
                        "seed_obs_count": len(browser.obs),
                    }
                ),
            ).model_dump(mode="json"),
        )
        await raise_boundary_failure(raw)
        result = AgentSeedSessionResponse.model_validate(await get_response_json(raw))
        if result.agent_session_id != handles.agent_session_id:
            raise ValueError("Agent seed returned a different agent_session_id")
        handles.agent_cookies = {key: getattr(value, "value", value) for key, value in raw.cookies.items()}

    async def _invoke_agent(self, request, handles) -> NeMoGymResponse:
        browser = WebArenaSeedSessionResponse.model_validate_json(handles.observation)
        params = request.task.task_input.responses_create_params
        items = params.input
        if isinstance(items, str):
            items = [{"role": "user", "content": items}] if items else []
        params = WebArenaResponseCreateParams.model_validate(
            params.model_dump(mode="python", exclude_unset=True)
            | {"input": [*items, *browser.obs], "tools": browser.tools}
        )
        return await self._activate_agent(request, handles, params, activation=1)

    async def _close_resources(self, request, handles) -> None:
        # If a seed acknowledgement was lost, recover the same idempotent seed before releasing it.
        browser = (
            WebArenaSeedSessionResponse.model_validate_json(handles.observation)
            if handles.observation is not None
            else await self._browser_seed(request, handles)
        )
        raw = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/close",
            cookies=handles.resources_cookies,
            json={"env_id": browser.env_id, "close_request_id": f"{handles.resources_session_id}-close"},
        )
        await raise_boundary_failure(raw)
        if not (await get_response_json(raw))["success"]:
            raise RuntimeError("CUA browser cleanup was not confirmed")

    async def _finalize_browser(self, browser, handles):
        agent_config = get_first_server_config_dict(
            self.server_client.global_config_dict, self.config.agent_server.name
        )
        reserve = float(agent_config.get("finalization_reserve_seconds", 360)) - 30
        request_timeout = float(agent_config.get("resource_request_timeout_seconds", 180))
        deadline = asyncio.get_running_loop().time() + reserve
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError("CUA finalization deadline exceeded")
            try:
                async with asyncio.timeout(min(request_timeout, remaining, max(1.0, remaining / 2))):
                    raw = await self.server_client.post(
                        server_name=self.config.resources_server.name,
                        url_path="/finalize",
                        cookies=handles.resources_cookies,
                        json={
                            "env_id": browser.env_id,
                            "finalize_request_id": f"{handles.resources_session_id}-finalize",
                        },
                    )
                    await raise_for_status(raw)
                    result = WebArenaFinalizeResponse.model_validate(await get_response_json(raw))
                    if (
                        result.env_id != browser.env_id
                        or result.finalize_request_id != f"{handles.resources_session_id}-finalize"
                    ):
                        raise ValueError("CUA finalize response identity did not match the request")
                    return result
            except (aiohttp.ClientConnectionError, TimeoutError):
                # Finalization is server-owned. A lost reply joins the same operation, never a new reward run.
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise
                await asyncio.sleep(min(1.0, remaining))

    async def _verify(self, request, handles, agent_response, observations, trajectory=None) -> SingleAgentTurnResult:
        browser = WebArenaSeedSessionResponse.model_validate_json(handles.observation)
        try:
            termination_json = (agent_response.metadata or {}).get("webarena_termination")
            termination = (
                WebArenaTerminationMetadata.model_validate_json(termination_json) if termination_json else None
            )
            try:
                result = await self._finalize_browser(browser, handles)
            except (aiohttp.ClientError, TimeoutError):
                if termination is None or termination.reason not in _MASKED_REASONS:
                    raise
                # A failed step can already retire its browser. Preserve the masked partial rollout.
                result = WebArenaFinalizeResponse(
                    env_id=browser.env_id,
                    finalize_request_id=f"{handles.resources_session_id}-finalize",
                    reward=0.0,
                )
            if result.env_id != browser.env_id:
                raise ValueError("CUA finalize returned a different env_id")
            merged = self._verify_body(request, agent_response) | result.model_dump(mode="json")
            merged["verify_request_id"] = result.finalize_request_id
            if termination is not None:
                WebAgent._apply_termination_outcome(merged, termination)
            # Token capture owns the original media. Keep the trainer-facing context payload bounded.
            agent_config = self.server_client.global_config_dict.get(self.config.agent_server.name, {})
            if (
                agent_config.get("responses_api_agents", {})
                .get("webarena_agent", {})
                .get("context_history", {})
                .get("enabled")
            ):
                for field in ("output", "seed_obs"):
                    if field in merged["response"]:
                        merged["response"][field] = _without_raw_images(merged["response"][field])
            return SingleAgentTurnResult.model_validate(merged)
        except Exception as error:
            raise dependency_failure(
                error,
                stage="verification",
                partial_response=agent_response,
                agent_observations=observations,
                trajectory=trajectory,
            ) from error


if __name__ == "__main__":
    CuaGymEnvironmentServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = CuaGymEnvironmentServer.run_webserver()
