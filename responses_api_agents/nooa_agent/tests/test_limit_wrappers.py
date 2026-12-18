# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Keep actual CodeAct limits gradable without hiding outer failures."""

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import AsyncMock

import pytest
from nooa import Agent, CodeActStrategy, strategy
from nooa.config import CodeActConfig, PredictConfig
from nooa.errors import GenerationError, IterationLimitExceeded
from nooa.runtime.execution_namespace import ExecutionNamespace
from nooa.strategies import codeact
from nooa.strategies.current_call import CurrentCall
from nooa.strategies.predict import PredictStrategy

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming, NeMoGymResponseFunctionToolCall
from responses_api_agents.nooa_agent.gym_llm import (
    InvalidPolicyOutputError,
    OutputTokenLimitExceeded,
    PolicyCallBudgetExceeded,
)
from responses_api_agents.nooa_agent.runner import NOOARunFailure, NOOARunRequest
from responses_api_agents.nooa_agent.termination import NOOATerminationReason
from responses_api_agents.nooa_agent.tests.test_gym_llm import FakeHTTPResponse, model_response
from responses_api_agents.nooa_agent.tests.test_runner import invoke_policy, policy_runner


class CustomGenerationError(GenerationError):
    pass


class OneIterationAgent(Agent):
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=1, max_retries=1)))
    async def analyze(self, text: str) -> str:
        """Make progress using execute_python before returning the answer."""
        ...


class TwoIterationAgent(Agent):
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=2, max_retries=1)))
    async def analyze(self, text: str) -> str:
        """Make progress using execute_python before returning the answer."""
        ...


def _limit_runner(scenario: str):
    runner, _ = policy_runner()
    runner._agent_class = TwoIterationAgent if scenario == "policy_calls" else OneIterationAgent
    runner._max_policy_calls = 1
    response = model_response(
        NeMoGymResponseFunctionToolCall(
            id="partial", call_id="partial-call", name="execute_python", arguments='{"code":"print(42)"}'
        )
    )
    if scenario == "output_tokens":
        response.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
    runner._server_client.post = AsyncMock(return_value=FakeHTTPResponse(response))
    return runner


def fail_codeact_cleanup(monkeypatch: pytest.MonkeyPatch, failure: Exception) -> list[CurrentCall]:
    """Fail CodeAct's per-call cleanup, which is leaving the call's namespace; return the calls cleaned up."""
    cleaned: list[CurrentCall] = []
    enter_call_namespace = codeact.enter_call_namespace

    @contextmanager
    def enter(agent: Agent, call: CurrentCall) -> Iterator[ExecutionNamespace]:
        with enter_call_namespace(agent, call) as namespace:
            try:
                yield namespace
            finally:
                cleaned.append(call)
                raise failure

    monkeypatch.setattr(codeact, "enter_call_namespace", enter)
    return cleaned


def _request() -> NOOARunRequest:
    return NOOARunRequest(
        responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="work on this task"),
        model_url_path="/v1/responses",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "reason", "error_type", "cause_type"),
    [
        ("iterations", NOOATerminationReason.MAX_ITERATIONS_EXCEEDED, IterationLimitExceeded, type(None)),
        ("output_tokens", NOOATerminationReason.MAX_OUTPUT_TOKENS_EXCEEDED, GenerationError, OutputTokenLimitExceeded),
        ("policy_calls", NOOATerminationReason.POLICY_BUDGET_EXCEEDED, GenerationError, PolicyCallBudgetExceeded),
    ],
)
async def test_actual_codeact_limit_wrappers_remain_gradable(
    scenario: str, reason: NOOATerminationReason, error_type: type[GenerationError], cause_type: type
) -> None:
    runner = _limit_runner(scenario)
    raised: list[GenerationError] = []

    async def capture(agent: Agent, request: NeMoGymResponseCreateParamsNonStreaming) -> object:
        try:
            return await invoke_policy(agent, request)
        except GenerationError as error:
            raised.append(error)
            raise

    runner._invocation_adapter = capture
    result = await runner.run(_request())

    assert len(raised) == 1
    assert type(raised[0]) is error_type
    assert type(raised[0].__cause__) is cause_type
    assert result.termination_reason is reason
    if reason is NOOATerminationReason.POLICY_BUDGET_EXCEEDED:
        assert all(inv.status == "incomplete" for inv in result.trajectory.invocations)
    assert result.episode.response.output
    assert len(result.trajectory.turns) == runner._server_client.post.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapper_type", [ConnectionError, GenerationError, CustomGenerationError])
@pytest.mark.parametrize("explicit_cause", [False, True])
async def test_arbitrary_wrapper_does_not_make_an_earlier_iteration_limit_gradable(
    wrapper_type: type[Exception], explicit_cause: bool
) -> None:
    runner = _limit_runner("iterations")
    outer_failure = wrapper_type("failure after iteration exhaustion")

    async def fail_after_limit(agent: Agent, request: NeMoGymResponseCreateParamsNonStreaming) -> object:
        try:
            return await invoke_policy(agent, request)
        except GenerationError as error:
            if explicit_cause:
                raise outer_failure from error
            raise outer_failure

    runner._invocation_adapter = fail_after_limit
    with pytest.raises(NOOARunFailure) as caught:
        await runner.run(_request())

    assert isinstance(outer_failure.__context__, GenerationError)
    assert (outer_failure.__cause__ is not None) is explicit_cause
    assert caught.value.__cause__ is outer_failure
    assert caught.value.result.termination_reason is None
    assert caught.value.result.termination_error is None
    assert caught.value.result.episode.response.output
    assert runner._server_client.post.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["iterations", "output_tokens", "policy_calls"])
async def test_codeact_cleanup_failure_preserves_outer_error_after_a_limit(
    scenario: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _limit_runner(scenario)
    cleanup_failure = ConnectionError("sandbox cleanup connection lost")
    cleaned = fail_codeact_cleanup(monkeypatch, cleanup_failure)

    with pytest.raises(NOOARunFailure) as caught:
        await runner.run(_request())

    assert len(cleaned) == 1
    assert isinstance(cleanup_failure.__context__, GenerationError)
    assert caught.value.__cause__ is cleanup_failure
    assert caught.value.result.termination_reason is None
    assert caught.value.result.termination_error is None
    assert caught.value.result.episode.response.output
    assert runner._server_client.post.await_count == 1


class StructuredRetryAgent(Agent):
    @strategy(PredictStrategy(config=PredictConfig(max_retries=1)))
    async def analyze(self, text: str) -> str:
        """Return a structured answer for the supplied text."""
        ...


@pytest.mark.asyncio
async def test_actual_predict_validation_wrapper_remains_gradable() -> None:
    runner, _ = policy_runner()
    runner._agent_class = StructuredRetryAgent
    response = model_response(
        {
            "id": "invalid",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "not json", "annotations": []}],
        }
    )
    runner._server_client.post = AsyncMock(return_value=FakeHTTPResponse(response))
    raised: list[GenerationError] = []

    async def capture(agent: Agent, request: NeMoGymResponseCreateParamsNonStreaming) -> object:
        try:
            return await invoke_policy(agent, request)
        except GenerationError as error:
            raised.append(error)
            raise

    runner._invocation_adapter = capture
    result = await runner.run(_request())

    assert len(raised) == 1
    assert type(raised[0]) is GenerationError
    assert isinstance(raised[0].__cause__, InvalidPolicyOutputError)
    assert result.termination_reason is NOOATerminationReason.INVALID_POLICY_OUTPUT
    assert all(inv.status == "incomplete" for inv in result.trajectory.invocations)
    assert result.episode.response.output
    assert len(result.trajectory.turns) == runner._server_client.post.await_count == 1
