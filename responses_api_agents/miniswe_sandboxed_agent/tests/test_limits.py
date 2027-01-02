# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import ClientResponseError

from nemo_gym.core import FailureReportRow, NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.sandbox import SandboxExecResult
from responses_api_agents.miniswe_sandboxed_agent.harness import HarnessContext, MiniSWEConfig


async def make_harness(tmp_path, query, runner_factory):
    harness = await runner_factory(
        context=HarnessContext(session_id="limit-test", instruction="Inspect and submit"),
        config=MiniSWEConfig(),
        params=NeMoGymResponseCreateParamsNonStreaming(input=[]),
        query=query,
        model_name="model",
        directory=tmp_path,
        observability_enabled=True,
    )
    return harness


@pytest.mark.parametrize("cap", [None, 8, 16, 128])
async def test_native_runner_preserves_output_token_cap(tmp_path, runner_factory, cap):
    requests = []

    async def query(params):
        requests.append(params)
        return NeMoGymResponse(
            id="submitted",
            created_at=0,
            object="response",
            model="model",
            tools=[],
            tool_choice="auto",
            parallel_tool_calls=False,
            output=[
                {
                    "type": "function_call",
                    "call_id": "submit",
                    "name": "bash",
                    "arguments": json.dumps({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}),
                }
            ],
        )

    params = NeMoGymResponseCreateParamsNonStreaming(input=[], max_output_tokens=cap)
    harness = await runner_factory(
        context=HarnessContext(session_id="token-cap", instruction="Submit"),
        config=MiniSWEConfig(step_limit=1),
        params=params,
        query=query,
        model_name="model",
        directory=tmp_path / "artifacts",
    )
    _, outcome, _ = await harness.execute(30)
    assert outcome.reason == "completed"
    assert len(requests) == 1
    if cap is None:
        assert "max_output_tokens" not in requests[0]
    else:
        assert requests[0]["max_output_tokens"] == cap
    assert params.max_output_tokens == cap


@pytest.mark.parametrize("recover", [True, False])
@pytest.mark.parametrize("length_limited", [True, False])
@pytest.mark.parametrize("malformed_call", [True, False])
async def test_length_limit_recovery_and_terminal_classification(
    tmp_path, runner_factory, recover, length_limited, malformed_call
):
    requests = []

    async def query(params):
        requests.append(params)
        submit = recover and len(requests) == 2
        output = []
        if submit or malformed_call:
            output = [
                {
                    "type": "function_call",
                    "call_id": f"call-{len(requests)}",
                    "name": "bash",
                    "arguments": json.dumps({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})
                    if submit
                    else "{}",
                }
            ]
        return NeMoGymResponse(
            id=f"response-{len(requests)}",
            created_at=0,
            object="response",
            model="model",
            tools=[],
            tool_choice="auto",
            parallel_tool_calls=False,
            status="incomplete" if length_limited and not submit else "completed",
            incomplete_details={"reason": "max_output_tokens"} if length_limited and not submit else None,
            output=output,
        )

    harness = await make_harness(tmp_path, query, runner_factory)
    _, outcome, extra = await harness.execute(30)
    assert len(requests) == (2 if recover else 3)
    recovery_prompt = requests[1]["input"][-1]["content"][0]["text"]
    assert ("output token limit" in recovery_prompt) == length_limited
    assert ("Respond more concisely" in recovery_prompt) == length_limited
    expected = "Submitted" if recover else "RepeatedFormatError"
    assert extra["mini_swe_trajectory"]["info"]["exit_status"] == expected
    assert json.loads((tmp_path / "trajectory.json").read_text())["info"]["exit_status"] == expected
    assert outcome.reason == ("completed" if recover else "nonzero_exit")
    if not recover:
        assert outcome.detail == expected
    assert len(extra["ng_trajectory"]["turns"]) == len(requests)


@pytest.mark.parametrize(
    "status,message,is_context_overflow",
    [
        (400, "This model's maximum context length is 262144 tokens", True),
        (400, "max_tokens is too large: input length and max_tokens exceed the context", True),
        (400, "context_length_exceeded", True),
        (400, "max_tokens must be positive", False),
        (400, "Invalid tool schema", False),
        (503, "context length service unavailable", False),
    ],
)
async def test_context_overflow_stops_without_format_retries(
    tmp_path, runner_factory, status, message, is_context_overflow
):
    error = ClientResponseError(MagicMock(real_url="http://model/v1/responses"), (), status=status)
    error.response_content = json.dumps({"error": {"message": message}}).encode()
    query = AsyncMock(side_effect=error)
    harness = await make_harness(tmp_path, query, runner_factory)
    _, outcome, extra = await harness.execute(30)
    query.assert_awaited_once()
    assert outcome.reason == ("nonzero_exit" if is_context_overflow else "infrastructure_error")
    expected = (
        "ContextWindowExceededError"
        if "maximum context length" in message
        else "BadRequestError"
        if status == 400
        else "ServiceUnavailableError"
    )
    assert extra["mini_swe_trajectory"]["info"]["exit_status"] == expected
    assert json.loads((tmp_path / "trajectory.json").read_text())["info"]["exit_status"] == expected
    if is_context_overflow:
        assert outcome.detail == "ContextWindowExceededError"


@pytest.mark.parametrize("saved_steps", [1, 0])
async def test_a_runner_killed_mid_run_is_reported_only_from_a_saved_trajectory(tmp_path, runner_factory, saved_steps):
    """mini-SWE records an exit status whenever its loop ends, so a saved trajectory without one means the process
    was killed. Without a saved step there is no evidence that the run got going, and the failure stays
    infrastructure."""
    commands = ["echo working"] * saved_steps + ["kill -9 $PPID"]

    async def query(params):
        return NeMoGymResponse(
            id=f"response-{len(commands)}",
            created_at=0,
            object="response",
            model="model",
            tools=[],
            tool_choice="auto",
            parallel_tool_calls=False,
            output=[
                {
                    "type": "function_call",
                    "call_id": f"call-{len(commands)}",
                    "name": "bash",
                    "arguments": json.dumps({"command": commands.pop(0)}),
                }
            ],
        )

    harness = await make_harness(tmp_path, query, runner_factory)
    _, outcome, extra = await harness.execute(30)
    assert commands == []
    if saved_steps:
        assert (outcome.reason, outcome.exit_code) == ("killed", -9)
        assert outcome.detail.startswith("mini-SWE command exited -9")
        assert extra["mini_swe_trajectory"]["info"]["exit_status"] == ""
        gaps = {gap["code"] for gap in extra["ng_trajectory"]["gaps"]}
        assert {"native_trajectory_partial", "turn_model_call_scope_incomplete"} <= gaps
    else:
        assert (outcome.reason, outcome.detail) == ("infrastructure_error", "mini-SWE produced no trajectory")
        assert "mini_swe_trajectory" not in extra


@pytest.mark.parametrize(
    "error_type,elapsed,reason",
    [
        ("timeout", 0.5, "timeout"),
        # Reported before the budget ran out: the provider's own failure, not the agent's time.
        ("timeout", 0, "infrastructure_error"),
        ("sandbox", 0.5, "infrastructure_error"),
        # Raised, not returned: a request of the provider's failed, even when that happens at the budget.
        (TimeoutError("status request timed out"), 0.5, "infrastructure_error"),
    ],
)
async def test_a_command_stopped_at_the_agent_budget_is_the_agents_timeout(
    tmp_path, runner_factory, error_type, elapsed, reason
):
    harness = await make_harness(tmp_path, AsyncMock(), runner_factory)
    run = harness.sandbox.exec

    async def exec_(command, **kwargs):
        if command.startswith("setsid --fork --wait"):
            await asyncio.sleep(elapsed)
            if isinstance(error_type, Exception):
                raise error_type
            return SandboxExecResult(None, "stopped", 124, error_type=error_type)
        return await run(command, **kwargs)

    harness.sandbox.exec = exec_
    _, outcome, extra = await harness.execute(0.5)
    assert outcome.reason == reason
    assert (FailureReportRow.FAILURE_ID in extra) is (reason == "infrastructure_error")
