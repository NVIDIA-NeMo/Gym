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


"""Public CVDP agent for direct model calls and environment-hosted harness trials."""

import json
from collections.abc import Mapping
from time import time
from typing import Any, List, Optional

from fastapi import Request, Response
from pydantic import ValidationError

from nemo_gym.agents import (
    BaseResponsesAPIAgentConfig,
    Body,
)
from nemo_gym.agents.workspace_trial import WorkspaceTrialAgent
from nemo_gym.client import get_response_json, raise_for_status
from nemo_gym.config import (
    TASK_INDEX_KEY_NAME,
    AggregateMetrics,
    AggregateMetricsRequest,
    EnvironmentServerRef,
    ModelServerRef,
    ResourcesServerRef,
)
from nemo_gym.core import (
    AGENT_LIMIT,
    AGENT_ROUTE_FAILED,
    FailureBoundary,
    NeMoGymEasyInputMessage,
    NeMoGymFunctionCallOutput,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseFunctionToolCall,
    NeMoGymResponseOutputMessage,
    NeMoGymResponseUsage,
    NgFailureEvent,
    RequestFailureLog,
    accumulate_response_usage,
    observe_scored_despite_failure,
)
from nemo_gym.data.task_materialization import TASK_ID_FIELDS
from nemo_gym.trajectory import (
    AgentInvocation,
    ModelCallRef,
    ObservationGap,
    TrajectoryRecord,
    TrajectoryTurn,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from responses_api_agents.cvdp_agent.models import CVDPAgentRunRequest, CVDPAgentVerifyRequest, CVDPAgentVerifyResponse


_INTERNAL_TRAJECTORY_KEY = "_ng_trajectory"
# False on a /v1/responses reply whose usage is a partial sum over its calls; /run removes it before /verify.
_INTERNAL_USAGE_COMPLETE_KEY = "_ng_usage_complete"


def _agent_route_failed(reason: str, operation: str) -> NgFailureEvent:
    return NgFailureEvent(
        boundary="agent",
        failure_kind=AGENT_ROUTE_FAILED,
        failure_reason=reason,
        operation=operation,
        stage="agent",
    )


class CVDPAgentConfig(BaseResponsesAPIAgentConfig):
    """Configuration for simple or agentic CVDP execution."""

    # flavor selector: simple (model emits code directly) vs agentic (harness in a sandbox).
    simple_agent: bool = False

    resources_server: ResourcesServerRef
    # required for the simple flavor; optional for agentic (a harness may bring its own model
    # endpoint, e.g. claude_code via anthropic_base_url/api_key in agent_kwargs). When set for
    # agentic, its URL is passed into the sandbox as NV_MODEL_URL.
    model_server: Optional[ModelServerRef] = None

    # --- simple flavor ---
    max_steps: Optional[int] = None
    llm_parse_retries: int = 3  # Retry model+verify on parse failure or model error (mirrors CVDP LLM_RETRY_COUNT)

    workspace_environment: EnvironmentServerRef | None = None


class CVDPAgent(WorkspaceTrialAgent):
    config: CVDPAgentConfig

    async def run(self, request: Request, body: CVDPAgentRunRequest) -> CVDPAgentVerifyResponse:
        if self.config.simple_agent:
            return await self._run_simple(request, body)
        if self.config.workspace_environment is None:
            raise RuntimeError("Agentic CVDP requires its workspace Environment Server")
        return await self.forward_trial(
            request, "run", CVDPAgentVerifyResponse, capture_tokens=self._run_captures(body)
        )

    async def aggregate_metrics(self, body: AggregateMetricsRequest = Body()) -> AggregateMetrics:
        """Proxy aggregate_metrics to the resources server, which owns the CVDP metrics."""
        if self.config.skip_verification:
            return await super().aggregate_metrics(body)
        response = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/aggregate_metrics",
            json=body,
        )
        await raise_for_status(response)
        return AggregateMetrics.model_validate(await get_response_json(response))

    async def responses(
        self,
        request: Request,
        response: Response,
        body: NeMoGymResponseCreateParamsNonStreaming = Body(),
    ) -> NeMoGymResponse:
        # the simple flavor drives the model directly; the agentic flavor never calls this
        # (its run() boots a harness whose own responses() does the work).
        if not self.config.simple_agent:
            raise NotImplementedError("agentic CVDPAgent is driven via /run, not /responses")
        if self.config.model_server is None:
            raise RuntimeError("simple_agent mode requires model_server to be configured")

        body = body.model_copy(deep=True)

        if isinstance(body.input, str):
            body.input = [NeMoGymEasyInputMessage(role="user", content=body.input)]

        path_params = getattr(request, "path_params", None)
        rollout_id = path_params.get("rollout_id") if isinstance(path_params, Mapping) else None
        collect_trajectory = self._model_call_capture_enabled() and isinstance(rollout_id, str)
        turns: list[TrajectoryTurn] = []
        gaps: list[ObservationGap] = []

        new_outputs = []
        usage = None
        usage_complete = True
        step = 0
        stop_reason = None
        model_server_cookies = None  # update the cookies on every model response
        resources_server_cookies = request.cookies  # update the cookies on every resources server response

        while True:
            step += 1
            new_body = body.model_copy(update={"input": body.input + new_outputs})

            turn_timestamp = time()
            model_response = await self.server_client.post(
                server_name=self.config.model_server.name,
                url_path=self.url_path_for_request("/v1/responses", request),
                json=new_body,
                cookies=model_server_cookies,
            )
            # We raise for status here since we expect model calls to always work.
            await raise_for_status(model_response)
            model_response_json = await get_response_json(model_response)
            model_server_cookies = model_response.cookies
            try:
                model_response = NeMoGymResponse.model_validate(model_response_json)
            except ValidationError as e:
                raise RuntimeError(
                    f"Received an invalid response from model server: {json.dumps(model_response_json)}"
                ) from e

            output = model_response.output
            new_outputs.extend(output)
            if collect_trajectory:
                try:
                    # The id the model server returned is the call this agent made; a call without one stays unowned.
                    refs = (
                        [ModelCallRef(model_ref=self.config.model_server, response_id=model_response.id)]
                        if model_response.id
                        else []
                    )
                    if not refs:
                        gaps.append(
                            ObservationGap(
                                code="model_call_reference_unavailable", invocation_id="root", detail=f"turn:{step}"
                            )
                        )
                    turns.append(
                        TrajectoryTurn(
                            invocation_id="root",
                            task_id="unscoped",
                            rollout_id=rollout_id,
                            turn_no=step,
                            timestamp=turn_timestamp,
                            question=new_body.input,
                            answer=[item for item in output if item.type != "reasoning"],
                            reasoning_content=[
                                item.model_dump(mode="json") for item in output if item.type == "reasoning"
                            ]
                            or None,
                            step_count=step,
                            model_calls=refs,
                        )
                    )
                except Exception as error:
                    # Evidence never changes the episode: an unrecordable turn is a gap, not a failed call.
                    gaps.append(
                        ObservationGap(
                            code="agent_observations_invalid",
                            invocation_id="root",
                            detail=f"turn:{step}:{type(error).__name__}",
                        )
                    )

            usage_complete = usage_complete and model_response.usage is not None
            usage = accumulate_response_usage(usage, model_response.usage)

            if model_response.incomplete_details and model_response.incomplete_details.reason == "max_output_tokens":
                stop_reason = "max_output_tokens"
                break

            all_fn_calls: List[NeMoGymResponseFunctionToolCall] = [o for o in output if o.type == "function_call"]
            all_output_messages: List[NeMoGymResponseOutputMessage] = [
                o for o in output if o.type == "message" and o.role == "assistant"
            ]
            if not all_fn_calls and all_output_messages:
                break

            if collect_trajectory and all_fn_calls:
                gaps.append(
                    ObservationGap(code="tool_timing_unavailable", invocation_id="root", detail=f"turn:{step}")
                )
            for output_function_call in all_fn_calls:
                api_response = await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path=f"/{output_function_call.name}",
                    json=json.loads(output_function_call.arguments),
                    cookies=resources_server_cookies,
                )
                # We don't raise for status here since it's a valid return for the API to error e.g. if the model outputs an invalid call or something.
                resources_server_cookies = api_response.cookies

                tool_response = NeMoGymFunctionCallOutput(
                    type="function_call_output",
                    call_id=output_function_call.call_id,
                    output=(await api_response.content.read()).decode(),
                )
                new_outputs.append(tool_response)

            # Check if max steps is not None and if we have exhausted it.
            if self.config.max_steps and step >= self.config.max_steps:
                stop_reason = "max_iterations"
                # The reward and the response sent to verification are unchanged; the cap is recorded as a limit that
                # ended the run, so the rollout is not mistaken for one that finished.
                observe_scored_despite_failure(
                    boundary=FailureBoundary.AGENT,
                    failure_kind=AGENT_LIMIT,
                    failure_reason=f"The run reached max_steps ({self.config.max_steps}) with tool calls still pending",
                    stage="agent",
                )
                break

        # Propogate any extra cookies necessary for downstream verification
        for k, v in (*resources_server_cookies.items(), *model_server_cookies.items()):
            response.set_cookie(k, v)

        model_response.output = new_outputs
        model_response.usage = usage
        evidence = {}
        if usage is not None and not usage_complete:
            # Only a partial sum needs the flag; a reply without usage already reports it as unknown.
            evidence[_INTERNAL_USAGE_COMPLETE_KEY] = False
        if collect_trajectory:
            # Record why this invocation ended without changing the model response sent to verification.
            if model_response.status == "failed" or model_response.error:
                status = "failed"
            elif stop_reason or model_response.incomplete_details or model_response.status == "incomplete":
                status = "incomplete"
            else:
                status = "completed" if model_response.status in (None, "completed") else "unknown"
            if stop_reason is None and model_response.incomplete_details:
                stop_reason = model_response.incomplete_details.reason
            evidence[_INTERNAL_TRAJECTORY_KEY] = TrajectoryRecord(
                task_id="unscoped",
                rollout_id=rollout_id,
                invocations=[AgentInvocation(invocation_id="root", status=status, stop_reason=stop_reason)],
                turns=turns,
                gaps=gaps,
            ).model_dump(mode="json")
        return model_response.model_copy(update=evidence) if evidence else model_response

    async def _run_simple(self, request: Request, body: CVDPAgentRunRequest) -> CVDPAgentVerifyResponse:
        cookies = request.cookies

        seed_session_response = await self.server_client.post(
            server_name=self.config.resources_server.name,
            url_path="/seed_session",
            json=body.model_dump(),
            cookies=cookies,
        )
        await raise_for_status(seed_session_response)
        cookies = seed_session_response.cookies

        # Retry loop — mirrors CVDP's LLM_RETRY_COUNT in dataset_processor.py.
        # Re-calls the model and re-verifies on:
        #   1. Parse failure (resource server returns parse_failed=True)
        #   2. Model call exception (vllm/network error)
        task_id = (
            (body.verifier_metadata or {}).get("task_id")
            if isinstance(body.verifier_metadata, dict)
            else getattr(body.verifier_metadata, "task_id", None)
        )
        retries_left = self.config.llm_parse_retries
        # Evidence of every attempt, so the record owns the calls of retried attempts as well as the last one.
        rollout_id = self.rollout_id_from_run(body)
        collect_trajectory = self._model_call_capture_enabled() and rollout_id is not None
        turns: list[TrajectoryTurn] = []
        gaps: list[ObservationGap] = []
        attempt_usages: list[Optional[NeMoGymResponseUsage]] = []
        invocation: Optional[AgentInvocation] = None
        attempt = 0
        failure_log = RequestFailureLog.current()
        while True:
            attempt += 1
            replied = False
            # What this attempt swallows is told apart from what earlier attempts left in the request's log.
            known_events = set(failure_log.report.events) if failure_log is not None else set()
            try:
                response = await self.server_client.post(
                    server_name=self.config.name,
                    url_path=self.url_path_for_run("/v1/responses", body),
                    json=body.responses_create_params,
                    cookies=cookies,
                )
                await raise_for_status(response)
                cookies = response.cookies

                response_json = await get_response_json(response)
                # Removed before /verify, so the verifier receives the bytes it received without evidence.
                raw_trajectory = response_json.pop(_INTERNAL_TRAJECTORY_KEY, None)
                usage_complete = response_json.pop(_INTERNAL_USAGE_COMPLETE_KEY, True) is not False
                replied = True
                invocation = self._record_attempt(
                    attempt,
                    response_json.get("usage") if usage_complete else None,
                    raw_trajectory if collect_trajectory else None,
                    turns=turns,
                    gaps=gaps,
                    attempt_usages=attempt_usages,
                    collect_trajectory=collect_trajectory,
                )

                verify_request = CVDPAgentVerifyRequest.model_validate(body.model_dump() | {"response": response_json})

                verify_response = await self.server_client.post(
                    server_name=self.config.resources_server.name,
                    url_path="/verify",
                    json=verify_request.model_dump(),
                    cookies=cookies,
                )
                await raise_for_status(verify_response)
                result = CVDPAgentVerifyResponse.model_validate(await get_response_json(verify_response))

                # Check for parse failure — resource server signals this when the
                # model produced output but RTL/code extraction failed.
                if getattr(result, "parse_failed", False) and retries_left > 0:
                    retries_left -= 1
                    print(f"[RETRY] parse_failed for task_id={task_id}, retries_left={retries_left}")
                    # This attempt's result is discarded, so what it swallowed (a step limit) must not mark the
                    # result of the attempt that is scored.
                    if failure_log is not None:
                        failure_log.discard_scored_despite_failures(known_events)
                    continue

                # Accounted outside the retry handler, so recording evidence can never start another attempt.
                break

            except Exception as e:
                if collect_trajectory and not replied:
                    gaps.append(
                        ObservationGap(
                            code="model_call_reference_unavailable", invocation_id="root", detail=f"attempt:{attempt}"
                        )
                    )
                if retries_left > 0:
                    retries_left -= 1
                    print(f"[RETRY] exception for task_id={task_id}, retries_left={retries_left}, error={e}")
                    if failure_log is not None:
                        failure_log.discard_scored_despite_failures(known_events)
                    continue
                raise
        return self._with_attempt_evidence(result, body, rollout_id, turns, gaps, attempt_usages, invocation)

    @staticmethod
    def _record_attempt(
        attempt: int,
        usage_json: Any,
        raw_trajectory: Any,
        *,
        turns: list[TrajectoryTurn],
        gaps: list[ObservationGap],
        attempt_usages: list[Optional[NeMoGymResponseUsage]],
        collect_trajectory: bool,
    ) -> Optional[AgentInvocation]:
        """Keep one replied attempt's usage and turns, and return its observed invocation outcome."""
        try:
            attempt_usages.append(NeMoGymResponseUsage.model_validate(usage_json) if usage_json is not None else None)
        except Exception:
            attempt_usages.append(None)
        if not collect_trajectory:
            return
        if not isinstance(raw_trajectory, dict):
            gaps.append(
                ObservationGap(
                    code="model_call_reference_unavailable", invocation_id="root", detail=f"attempt:{attempt}"
                )
            )
            return
        try:
            attempt_trajectory = TrajectoryRecord.model_validate(raw_trajectory)
        except Exception as error:
            gaps.append(
                ObservationGap(
                    code="agent_observations_invalid",
                    invocation_id="root",
                    detail=f"attempt:{attempt}:{type(error).__name__}",
                )
            )
            return
        offset = len(turns)
        turns.extend(
            turn.model_copy(update={"turn_no": offset + n, "step_count": offset + n})
            for n, turn in enumerate(attempt_trajectory.turns, start=1)
        )
        gaps.extend(attempt_trajectory.gaps)
        return next((item for item in attempt_trajectory.invocations if item.invocation_id == "root"), None)

    def _with_attempt_evidence(
        self,
        result: CVDPAgentVerifyResponse,
        body: CVDPAgentRunRequest,
        rollout_id: Optional[str],
        turns: list[TrajectoryTurn],
        gaps: list[ObservationGap],
        attempt_usages: list[Optional[NeMoGymResponseUsage]],
        invocation: Optional[AgentInvocation],
    ) -> CVDPAgentVerifyResponse:
        """Account the verified result for every attempt that reached a reply, after verification ran.

        The response stays the last attempt's. With retries, its usage becomes the episode total that rollout health
        compares against the owned calls; it is unknown when any finished call's usage is missing.
        """
        if len(attempt_usages) > 1 or None in attempt_usages:
            total: Optional[NeMoGymResponseUsage] = None
            if None not in attempt_usages:
                for usage in attempt_usages:
                    total = accumulate_response_usage(total, usage)
            result.response.usage = total
        if rollout_id is None or not self._model_call_capture_enabled():
            return result
        try:
            return result.model_copy(
                update={
                    "ng_trajectory": self._trajectory(body, rollout_id, invocation, turns, gaps).model_dump(
                        mode="json"
                    )
                }
            )
        except Exception:
            # Without a valid trajectory the record keeps no ownership evidence, as before this agent reported any.
            return result

    @staticmethod
    def _trajectory(
        body: CVDPAgentRunRequest,
        rollout_id: str,
        invocation: Optional[AgentInvocation],
        turns: list[TrajectoryTurn],
        gaps: list[ObservationGap],
    ) -> TrajectoryRecord:
        fields = body.model_dump()
        task_id = next(
            (str(fields[key]) for key in TASK_ID_FIELDS if fields.get(key) is not None),
            str(fields.get(TASK_INDEX_KEY_NAME, "unknown")),
        )
        invocation = (invocation or AgentInvocation(invocation_id="root")).model_copy(
            update={"model_calls": [ref for turn in turns for ref in turn.model_calls]}
        )
        return TrajectoryRecord(
            task_id=task_id,
            rollout_id=rollout_id,
            invocations=[invocation],
            turns=[turn.model_copy(update={"task_id": task_id, "rollout_id": rollout_id}) for turn in turns],
            gaps=gaps,
        )


if __name__ == "__main__":
    CVDPAgent.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = CVDPAgent.run_webserver()  # noqa: F401
