# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from datetime import UTC, datetime, timedelta

import orjson
import pytest
from pydantic import ValidationError

from environment_servers.single_agent_turn.app import SingleAgentTurnEnvironmentServerConfig
from environment_servers.single_agent_turn_legacy.app import SingleAgentTurnLegacyEnvironmentServer
from nemo_gym.core.responses_api_types import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.trajectory.trajectory_record import AgentObservationBundle, TrajectoryRecord
from tests.helpers.single_agent_turn import _environment_server, _request, _Response


def test_policy_deadline_prompt_requires_a_duration() -> None:
    environment, _ = _environment_server()
    settings = environment.config.model_dump() | {"policy_deadline_prompt": "Time limit"}

    with pytest.raises(ValidationError, match="policy_deadline_prompt requires policy_deadline_seconds"):
        SingleAgentTurnEnvironmentServerConfig.model_validate(settings)


async def test_policy_deadline_defaults_to_disabled() -> None:
    environment, client = _environment_server()
    assert environment.config.policy_deadline_seconds is None
    assert environment.config.policy_deadline_prompt is None
    assert environment.checkpoint_mode_in_effect() == "exported"

    reply = await environment.run_request(_request())

    assert reply.result.reward == 1.0 and reply.failure is None
    assert client.calls[2][2]["json"]["input"] == "task"


@pytest.mark.parametrize(
    ("original_input", "solver_input"),
    [
        ("Task", "Task\n\nTime limit"),
        (
            [{"role": "user", "content": [{"type": "input_text", "text": "Task"}]}],
            [
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Task"}, {"type": "input_text", "text": "Time limit"}],
                }
            ],
        ),
        (
            [{"role": "system", "content": "Task"}],
            [{"role": "system", "content": "Task"}, {"role": "user", "content": "Time limit"}],
        ),
    ],
    ids=["text", "content-parts", "system-only"],
)
async def test_policy_deadline_notice_preserves_prompt_shape(
    original_input: str | list[dict[str, object]], solver_input: str | list[dict[str, object]]
) -> None:
    environment, client = _environment_server()
    environment.config.policy_deadline_seconds = 60
    environment.config.policy_deadline_prompt = "Time limit"
    request = _request()
    request.task.task_input.responses_create_params = NeMoGymResponseCreateParamsNonStreaming.model_validate(
        {"input": original_input}
    )

    reply = await environment.run_request(request)

    assert reply.failure is None and reply.result.reward == 1.0
    calls = {path: kwargs["json"] for _, path, kwargs in client.calls}
    assert calls["/ng-rollout/rollout-a2/v1/responses"]["input"] == solver_input
    assert calls["/verify"]["responses_create_params"]["input"] == original_input


@pytest.mark.parametrize("outcome", ["policy_deadline", "judge_slow", "seed_slow", "transport_timeout"])
async def test_policy_deadline_only_bounds_the_solver(outcome: str) -> None:
    environment, client = _environment_server()
    environment.config.policy_deadline_seconds = 0.1
    environment.config.policy_deadline_prompt = "Start: {run_started_at}\nDeadline: {run_deadline_at}"
    request = _request()
    original_input = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Solve this problem."},
    ]
    request.task.task_input.responses_create_params = NeMoGymResponseCreateParamsNonStreaming(input=original_input)
    if outcome == "policy_deadline":
        client.slow_path = "/ng-rollout/rollout-a2/v1/responses"
        observations = AgentObservationBundle(source="codex")
        trajectory = TrajectoryRecord(task_id="task", rollout_id="rollout", turns=[])
        close_body = orjson.loads(client.responses[3].body)
        client.responses[3] = _Response(
            close_body
            | {
                "agent_observations": observations.model_dump(mode="json"),
                "trajectory": trajectory.model_dump(mode="json"),
            }
        )
    elif outcome == "transport_timeout":
        client.fail_path = "/ng-rollout/rollout-a2/v1/responses"
    elif outcome == "seed_slow":
        client.slow_path = "/seed_session"
    else:
        client.slow_path = "/verify"
    if outcome in ("policy_deadline", "transport_timeout"):
        del client.responses[4]
        del client.responses[2]

    reply = await environment.run_request(request)
    calls = {path: kwargs["json"] for _, path, kwargs in client.calls}
    system_message, user_message = calls["/ng-rollout/rollout-a2/v1/responses"]["input"]
    assert system_message["content"] == "System prompt"
    problem, timing = user_message["content"].split("\n\n", 1)
    start_line, deadline_line = timing.splitlines()
    assert problem == "Solve this problem."
    start = datetime.fromisoformat(start_line.removeprefix("Start: "))
    deadline = datetime.fromisoformat(deadline_line.removeprefix("Deadline: "))
    assert start.tzinfo == deadline.tzinfo == UTC
    assert timedelta() <= deadline - start <= timedelta(seconds=1)
    assert request.task.task_input.responses_create_params.input[1].content == "Solve this problem."
    assert "/v1/agent_sessions/close" in calls and "/close_session" in calls
    if outcome in ("judge_slow", "seed_slow"):
        assert reply.result.reward == 1.0
        assert calls["/verify"]["responses_create_params"]["input"][1]["content"] == "Solve this problem."
    else:
        assert "/verify" not in calls
        assert reply.failure.counts_as_zero is (outcome == "policy_deadline")
        adapter = SingleAgentTurnLegacyEnvironmentServer(config=environment.config, server_client=client)
        flat = adapter._legacy_result(reply)
        if outcome == "policy_deadline":
            assert reply.failure.failure_kind == "agent_timeout"
            assert reply.failure.terminal
            event = reply.failure_report.events[reply.failure_report.failure_id]
            assert event.failure_kind == "agent_timeout"
            assert event.details.policy_deadline_seconds == environment.config.policy_deadline_seconds
            assert flat["_ng_failure_counts_as_zero"] is True
            assert flat["_ng_failure_events"][flat["_ng_failure_id"]]["details"] == {"policy_deadline_seconds": 0.1}
            assert reply.failure.agent_observations == observations
            assert reply.failure.trajectory == trajectory
            assert flat["ng_agent_observations"] == observations.model_dump(mode="json")
            assert flat["ng_trajectory"] == trajectory.model_dump(mode="json")
        else:
            assert "counts_as_zero" not in reply.failure.model_dump()
            assert "_ng_failure_counts_as_zero" not in flat


async def test_waiting_for_admission_does_not_spend_the_policy_deadline() -> None:
    environment, client = _environment_server()
    policy_deadline_seconds = 0.05
    environment = SingleAgentTurnLegacyEnvironmentServer(
        config=environment.config.model_copy(
            update={
                "max_concurrent_episodes": 1,
                "queue_timeout_seconds": 5,
                "policy_deadline_seconds": policy_deadline_seconds,
            }
        ),
        server_client=client,
    )

    async with asyncio.TaskGroup() as tasks:
        async with environment._admission:
            queued = tasks.create_task(environment.run_request(_request()))
            await asyncio.sleep(2 * policy_deadline_seconds)
            assert not queued.done()
            assert client.calls == []

    result = queued.result()
    assert result.failure is None
    assert result.result.reward == 1.0
