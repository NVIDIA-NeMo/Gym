# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import ClientResponseError
from fastapi.testclient import TestClient

from environment_servers.swe_together import app, evaluation
from environment_servers.swe_together.app import Episode, SWETConfig, SWETEnvironmentServer, memory_mib
from environment_servers.swe_together.schemas import CandidateTurn, SWETRequest, UserTurn, episode_response
from environment_servers.swe_together.simulator import UserAgent
from environment_servers.swe_together.task import TaskData
from nemo_gym.core import (
    FailureBoundary,
    FailureEvent,
    FailureReport,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NeMoGymResponseUsage,
    current_verifier_invocation_id,
)
from nemo_gym.rollouts.rollout_collection import _episode_record
from nemo_gym.sandbox import PLACEMENT_GROUP_KEY
from nemo_gym.trajectory import NG_AGENT_SANDBOX_OBSERVATION_KEY, SandboxObservation, TrajectoryRecord
from tests.helpers.event_loop_clock import run_on_clock_ahead_loop


def activation(index=0, **kwargs):
    return CandidateTurn(
        activation_id=index + 1,
        response=NeMoGymResponse(
            id="r",
            object="response",
            created_at=1,
            model="test",
            output=[],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
            status="completed",
        ),
        **kwargs,
    )


def request():
    task = TaskData(task_id="task", image="image", image_digest="sha256:" + "1" * 64)
    return SWETRequest(
        episode_id={"rollout_id": "one"},
        task={"task_id": {"taskset": "swet", "task_id": "task"}, "task_input": {"task_data": task}},
    )


def test_episode_usage_covers_all_activations_and_preserves_unknown_counts():
    turns = [activation(index) for index in range(2)]
    for index, turn in enumerate(turns):
        turn.response.usage = NeMoGymResponseUsage(
            input_tokens=10 + index,
            output_tokens=2,
            total_tokens=12 + index,
            input_tokens_details={"cached_tokens": None if index else 1},
            output_tokens_details={"reasoning_tokens": 1},
        )
    combined = episode_response(turns)
    assert combined.usage.input_tokens == 21
    assert combined.usage.output_tokens == 4
    assert combined.usage.total_tokens == 25
    assert combined.usage.input_tokens_details.cached_tokens is None
    assert turns[-1].response.usage.input_tokens == 11
    turns[-1].response.usage = None
    assert episode_response(turns).usage is None


def server(tmp_path, **updates):
    config = SWETConfig(
        name="swet",
        host="localhost",
        port=1234,
        entrypoint="app.py",
        asset_root=str(tmp_path),
        artifact_root=str(tmp_path),
        runtime_manifest_path="unused",
        agent_server={"type": "responses_api_agents", "name": "policy"},
        judge_agent={"type": "responses_api_agents", "name": "judge"},
        simulator_model={"type": "responses_api_models", "name": "sim"},
        interaction_model={"type": "responses_api_models", "name": "metrics"},
        **updates,
    )
    return SWETEnvironmentServer.model_construct(config=config)


@pytest.mark.parametrize("context", [None, {}, {"agent": {"values": {"tag": "figure"}}}])
@pytest.mark.parametrize("nested", [False, True], ids=["flat", "task_data"])
def test_run_rejects_unsupported_agent_context_before_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, context: object, nested: bool
) -> None:
    environment = server(tmp_path)
    environment.server_client = SimpleNamespace(global_config_dict={})
    run = AsyncMock()
    monkeypatch.setattr(SWETEnvironmentServer, "run", run)
    body = request().model_dump(mode="json")
    task_input = body["task"]["task_input"]
    target = task_input["task_data"] if nested else task_input
    target["agent_context"] = context

    with TestClient(environment.setup_webserver()) as client:
        response = client.post("/run", json=body)

    assert response.status_code == 422, response.text
    location = ["body", "task", "task_input", *(["task_data"] if nested else []), "agent_context"]
    assert any(error["loc"] == location and error["type"] == "extra_forbidden" for error in response.json()["detail"])
    run.assert_not_awaited()


@pytest.mark.parametrize(
    ("skip_token_capture", "activation_path"),
    [
        (False, "/ng-rollout/one/training-token-capture/v1/responses"),
        (True, "/ng-rollout/one/v1/responses"),
    ],
)
def test_an_episode_that_skips_token_capture_activates_the_candidate_without_the_training_tag(
    tmp_path, skip_token_capture, activation_path
):
    env = server(tmp_path)
    env.server_client = SimpleNamespace(
        global_config_dict={
            "token_id_capture": {"enabled": True, "all_agents": True},
            "policy": {"responses_api_agents": {"codex_agent": {}}},
        }
    )

    assert (
        env._activation_path(request().model_copy(update={"skip_token_capture": skip_token_capture}))
        == activation_path
    )


def state(tmp_path, decisions):
    req = request()
    value = Episode(req, req.task.task_input.task_data, tmp_path, tmp_path)
    value.snapshots = SimpleNamespace(capture=AsyncMock(return_value="diff"))
    llm = SimpleNamespace(
        call=AsyncMock(
            side_effect=[
                SimpleNamespace(
                    content="", tool_calls=[{"function": {"name": action, "arguments": json.dumps({"content": text})}}]
                )
                for action, text in decisions
            ]
        )
    )
    value.simulator = UserAgent(llm, original_user_messages=["original"])
    value.simulator_model = SimpleNamespace(calls=[])
    value.interaction_started = monotonic()
    value.interaction_deadline = monotonic() + 30
    return value, llm


@pytest.mark.parametrize(
    ("value", "expected"), [("4G", 4096), ("8GiB", 8192), ("512M", 512), ("1.5G", 1536), ("1024K", 1)]
)
def test_memory_declarations(value, expected):
    assert memory_mib(value) == expected


@pytest.mark.parametrize("value", ["large", "0G", "-1G", "4", "4P"])
def test_invalid_memory_is_not_silently_changed(value):
    with pytest.raises(ValueError):
        memory_mib(value)


@pytest.mark.asyncio
async def test_simulator_one_call_even_on_noop_text(tmp_path):
    value, llm = state(tmp_path, [])
    llm.call.side_effect = None
    llm.call.return_value = SimpleNamespace(content="no-op", tool_calls=[])
    result = await server(tmp_path)._next_user_turn(value, activation())
    assert result.synthetic and result.responses_create_params.input[0].content == "continue"
    assert llm.call.await_count == 1


@pytest.mark.asyncio
async def test_simulator_turn_artifact_keeps_upstream_status(tmp_path):
    value, llm = state(tmp_path, [])
    upstream = ClientResponseError(
        SimpleNamespace(real_url="https://model.example/v1/chat/completions"),
        (),
        status=408,
        message="gateway timeout",
    )
    upstream.response_content = b"provider request timed out"

    llm.call.side_effect = upstream
    with pytest.raises(RuntimeError, match="User simulator request failed"):
        await server(tmp_path)._next_user_turn(value, activation())

    artifact = json.loads((tmp_path / "turn-0-simulator.json").read_text())
    detail = artifact["error_detail"]
    assert detail["message"] == "User simulator request failed"
    assert detail["cause"].startswith("ClientResponseError: 408")
    assert detail["status_code"] == 408
    assert detail["body"] == "provider request timed out"


@pytest.mark.asyncio
async def test_accepted_feedback_and_noop_stop(tmp_path):
    value, llm = state(tmp_path, [("redirect", "Fix tests")] + [("no-op", "")] * 4)
    environment = server(tmp_path)
    results = [await environment._next_user_turn(value, activation(i)) for i in range(5)]
    assert results[-1].stop_reason == "consecutive_noops"
    assert value.messages == [{"trial_idx": 1, "turn": 1, "action": "redirect", "text": "Fix tests"}]
    assert value.simulator.get_stats()["ground_truth_consumed"] == 1 and llm.call.await_count == 5


@pytest.mark.asyncio
async def test_already_expired_budget_stops_without_snapshot_or_simulator(tmp_path):
    value, llm = state(tmp_path, [])
    value.interaction_started = monotonic() - 60
    value.interaction_deadline = monotonic() - 1
    result = await server(tmp_path)._next_user_turn(value, activation())
    assert result.kind == "stop" and result.stop_reason == "session_budget_exhausted"
    value.snapshots.capture.assert_not_awaited()
    llm.call.assert_not_awaited()
    assert value.messages == []


@pytest.mark.asyncio
async def test_context_limit_stops_without_snapshot_or_simulator(tmp_path):
    value, llm = state(tmp_path, [])
    turn = activation()
    turn.response = turn.response.model_copy(
        update={
            "status": "incomplete",
            "_ng_agent_observations": {
                "records": [{"kind": "agent_invocation", "status": "incomplete", "error_type": "context_limit"}]
            },
        }
    )
    result = await server(tmp_path)._next_user_turn(value, turn)
    assert result.kind == "stop" and result.stop_reason == "context_limit"
    value.snapshots.capture.assert_not_awaited()
    llm.call.assert_not_awaited()


def stopped_at_time_limit(turn, *, states_limit=True, **invocation):
    """The reply of a candidate whose activation timed out: at its own time limit unless ``states_limit`` is off."""
    record = {"kind": "agent_invocation", "status": "incomplete", "error_type": "timeout"} | invocation
    outcome = {"ng_agent_outcome": json.dumps({"failure_kind": "agent_timeout"})} if states_limit else {}
    turn.response = turn.response.model_copy(
        update={
            "status": "incomplete",
            "metadata": outcome,
            "_ng_agent_observations": {"records": [record]},
        }
    )
    return turn


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("timed_out", "remaining", "budget_stop"),
    [
        # The candidate stopped at its time limit inside the reply reserve: the budget gave it that limit.
        ({}, 5, True),
        # The same stop, on a run whose invocation also names an error: the agent outcome decides.
        ({"stop_reason": "server_error"}, 5, True),
        # The time limit ran out before the candidate started, while it waited for a worker: the reply has no output.
        ({"stop_reason": "timeout"}, 5, True),
        # A step that timed out before the time limit states no limit: budget is left, so the user is consulted.
        ({"stop_reason": "timeout", "states_limit": False}, 5, False),
        # It stopped at the activation timeout with budget to spare, so the user is consulted as before.
        ({}, 30, False),
        # A reply that is not a time-limit stop is never a budget stop while budget is left.
        (None, 5, False),
    ],
)
async def test_a_time_limit_stop_inside_the_reply_reserve_ends_on_the_budget(
    tmp_path, timed_out, remaining, budget_stop
):
    value, llm = state(tmp_path, [("redirect", "Fix tests")])
    value.interaction_deadline = monotonic() + remaining
    turn = activation() if timed_out is None else stopped_at_time_limit(activation(), **timed_out)
    result = await server(tmp_path, activation_reply_reserve_seconds=10)._next_user_turn(value, turn)
    if budget_stop:
        assert result.kind == "stop" and result.stop_reason == "session_budget_exhausted"
        value.snapshots.capture.assert_not_awaited()
        llm.call.assert_not_awaited()
    else:
        assert result.kind == "continue"
        llm.call.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("budget_set_time_limit", "states_limit", "budget_stop"),
    [
        # The budget set the candidate's time limit, and the candidate saw it a few milliseconds early.
        (True, True, True),
        # The activation timeout set the time limit: the boundary is exact, so the user is consulted.
        (False, True, False),
        # A step that timed out before the time limit states no limit, however close to the reserve it ended.
        (True, False, False),
    ],
)
async def test_a_time_limit_seen_just_before_the_reply_reserve_ends_on_the_budget(
    tmp_path, monkeypatch, budget_set_time_limit, states_limit, budget_stop
):
    value, llm = state(tmp_path, [("redirect", "Fix tests")])
    now = monotonic()
    monkeypatch.setattr(app, "monotonic", lambda: now)
    value.interaction_deadline = now + 10.007
    value.budget_set_time_limit = budget_set_time_limit
    turn = stopped_at_time_limit(activation(), stop_reason="timeout", states_limit=states_limit)
    result = await server(tmp_path, activation_reply_reserve_seconds=10)._next_user_turn(value, turn)
    if budget_stop:
        assert result.kind == "stop" and result.stop_reason == "session_budget_exhausted"
        value.snapshots.capture.assert_not_awaited()
        llm.call.assert_not_awaited()
    else:
        assert result.kind == "continue"
        llm.call.assert_awaited_once()


@pytest.mark.asyncio
async def test_provider_timeout_is_not_an_interaction_budget_stop(tmp_path):
    value, _ = state(tmp_path, [])
    value.snapshots.capture.side_effect = TimeoutError("command status GET exceeded 10s")
    with pytest.raises(TimeoutError, match="status GET"):
        await server(tmp_path)._next_user_turn(value, activation())


@pytest.mark.asyncio
async def test_late_simulator_message_is_discarded(tmp_path):
    value, llm = state(tmp_path, [])
    value.interaction_started = monotonic()
    value.interaction_deadline = monotonic() + 0.03

    async def delayed(**kwargs):
        await asyncio.sleep(0.1)
        return SimpleNamespace(content="late feedback", tool_calls=[])

    llm.call.side_effect = delayed
    result = await server(tmp_path)._next_user_turn(value, activation())
    assert result.stop_reason == "session_budget_exhausted" and value.messages == []
    assert value.simulator._messages == []
    assert json.loads((tmp_path / "turn-0-simulator.json").read_text())["discarded"]


@pytest.mark.asyncio
@pytest.mark.parametrize("has_structured_error", [True, False])
async def test_refusal_preserves_semantic_outcome_and_close_before_verdict(
    tmp_path, monkeypatch, has_structured_error
):
    monkeypatch.setattr(evaluation, "uuid4", lambda: SimpleNamespace(hex="test"))
    monkeypatch.setattr(evaluation, "stage_judge", AsyncMock(return_value="judge"))
    monkeypatch.setattr(evaluation, "raise_for_status", AsyncMock())
    monkeypatch.setattr(
        evaluation,
        "get_response_json",
        AsyncMock(
            side_effect=[
                {},
                {
                    "status": "failed",
                    "error": {"message": "Usage Policy refusal"} if has_structured_error else None,
                    "metadata": {"stop_reason": "refusal"} if has_structured_error else None,
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "Reading the rubric."}],
                        },
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "Usage Policy refusal"}],
                        },
                    ],
                },
                {
                    "agent_session_id": "judge-test",
                    "agent_observations": {"source": "claude_code"},
                    "cleanup_confirmed": True,
                },
            ]
        ),
    )
    read = AsyncMock(side_effect=FileNotFoundError("no verdict"))
    monkeypatch.setattr(evaluation, "read_text", read)
    client = SimpleNamespace(post=AsyncMock(return_value=SimpleNamespace(cookies={})))
    evidence = {}
    req = request()
    with pytest.raises(RuntimeError, match="Usage Policy refusal"):
        await evaluation.run_judge(
            client=client,
            agent=SimpleNamespace(name="judge"),
            sandbox=SimpleNamespace(serialize=AsyncMock(return_value={})),
            provider="sandbox",
            task_dir=tmp_path,
            patch="patch",
            workdir="/workspace",
            episode=req.episode_id,
            task_id=req.task.task_id,
            timeout=100,
            cookies={},
            artifact_dir=tmp_path,
            evidence=evidence,
        )
    read.assert_awaited_once()
    seed = client.post.await_args_list[0].kwargs["json"]
    assert seed.sandbox_access.workdir == "/tmp/judge_inputs"
    assert evidence["judge_close"]["agent_observations"]["source"] == "claude_code"
    assert evidence["judge_close"]["cleanup_confirmed"] is True
    assert evidence["judge_outcome"]["metadata"] == ({"stop_reason": "refusal"} if has_structured_error else None)
    assert evidence["judge_outcome"]["terminal_text"] == "Usage Policy refusal"
    assert (tmp_path / "judge-close.json").exists()


ABSENT = SimpleNamespace(return_code=1, error_type=None)


async def run_closed_judge(
    tmp_path, monkeypatch, *, status, error_type, verdict_text=None, probe=ABSENT, evidence=None
):
    monkeypatch.setattr(evaluation, "uuid4", lambda: SimpleNamespace(hex="test"))
    monkeypatch.setattr(evaluation, "stage_judge", AsyncMock(return_value="judge"))
    monkeypatch.setattr(evaluation, "raise_for_status", AsyncMock())
    root = {"kind": "agent_invocation", "invocation_id": "root", "status": status, "error_type": error_type}
    child = {
        "kind": "agent_invocation",
        "invocation_id": "sub",
        "parent_invocation_id": "root",
        "error_type": "refusal",
    }
    close = {
        "agent_session_id": "judge-test",
        "agent_observations": {"source": "claude_code", "records": [child, root]},
        "cleanup_confirmed": True,
    }
    transcript = {"status": status, "output": [{"type": "message", "content": []}]}
    monkeypatch.setattr(evaluation, "get_response_json", AsyncMock(side_effect=[{}, transcript, close]))
    reader = (
        AsyncMock(return_value=verdict_text) if verdict_text else AsyncMock(side_effect=OSError("download failed"))
    )
    monkeypatch.setattr(evaluation, "read_text", reader)
    (tmp_path / "canonical_goals.json").write_text(json.dumps({"completeness_goals": [{"id": "goal", "weight": 1}]}))
    req = request()
    return await evaluation.run_judge(
        client=SimpleNamespace(post=AsyncMock(return_value=SimpleNamespace(cookies={}))),
        agent=SimpleNamespace(name="judge"),
        sandbox=SimpleNamespace(
            serialize=AsyncMock(return_value={}),
            exec=AsyncMock(side_effect=probe) if isinstance(probe, Exception) else AsyncMock(return_value=probe),
        ),
        provider="sandbox",
        task_dir=tmp_path,
        patch="patch",
        workdir="/workspace",
        episode=req.episode_id,
        task_id=req.task.task_id,
        timeout=100,
        cookies={},
        artifact_dir=tmp_path,
        evidence={} if evidence is None else evidence,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "error_type", "cause"),
    [
        ("failed", "refusal", "judge_refused"),  # 66-0, 75-0, 75-1: model stop_reason refusal
        ("incomplete", "error_max_turns", "judge_turn_limit"),  # 91-0: 50 turns, no verdict.json
        ("incomplete", "timeout", "judge_timeout"),
        ("completed", None, "judge_no_verdict"),
    ],
)
async def test_missing_verdict_names_the_judge_stop_cause(tmp_path, monkeypatch, status, error_type, cause):
    with pytest.raises(evaluation.JudgeMeasurementError, match="no readable verdict") as failure:
        await run_closed_judge(tmp_path, monkeypatch, status=status, error_type=error_type)
    assert failure.value.cause == cause


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "probe",
    [
        SimpleNamespace(return_code=0, error_type=None),  # verdict.json exists, so the download failed
        SimpleNamespace(return_code=124, error_type="timeout"),  # the sandbox could not answer
        OSError("sandbox gone"),
    ],
)
async def test_unconfirmed_missing_verdict_is_a_transfer_failure(tmp_path, monkeypatch, probe):
    # A refused judge with an unreadable verdict is not called a refusal unless the file is confirmed absent.
    evidence = {}
    with pytest.raises(evaluation.JudgeMeasurementError, match="read=OSError: download failed") as failure:
        await run_closed_judge(
            tmp_path, monkeypatch, status="failed", error_type="refusal", probe=probe, evidence=evidence
        )
    assert failure.value.cause == "judge_verdict_transfer_failed"
    assert evidence["judge_verdict_probe"]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ["{not json", "[]", json.dumps({"goal_results": [{"id": "other", "met": True}]})])
async def test_invalid_verdict_is_masked_and_raw_text_kept(tmp_path, monkeypatch, raw):
    with pytest.raises(evaluation.JudgeMeasurementError) as failure:
        await run_closed_judge(tmp_path, monkeypatch, status="completed", error_type=None, verdict_text=raw)
    assert failure.value.cause == "judge_verdict_invalid"
    assert (tmp_path / "judge-verdict-raw.json").read_text() == raw


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("patch", "error", "expected"),
    [
        ("x" * 100, evaluation.JudgeMeasurementError("submission_timeout", "freeze timed out"), "submission_timeout"),
        ("x" * 100, RuntimeError("unexpected"), "judge_error"),
        ("x" * 100, TimeoutError("provider poll deadline"), "judge_error"),
        ("short", None, None),
    ],
)
async def test_verify_keeps_judge_failure_cause_apart_from_valid_zero(tmp_path, monkeypatch, patch, error, expected):
    value, _ = state(tmp_path, [])
    value.snapshots = SimpleNamespace(capture=AsyncMock(), final_patch=patch, baseline=[])
    environment = server(tmp_path)
    environment.server_client = SimpleNamespace()
    monkeypatch.setattr(SWETEnvironmentServer, "_new_sandbox", AsyncMock())
    monkeypatch.setattr(app, "replicate_submission", AsyncMock(side_effect=error))
    monkeypatch.setattr(app, "interaction_metrics", AsyncMock(return_value={}))
    monkeypatch.setattr(app, "AuxiliaryModel", lambda *args, **kwargs: SimpleNamespace(calls=[]))
    initial = app.NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "task"}])
    result = await environment._verify(value, initial, [activation()])
    assert result.get("judge_failure_cause") == expected
    if expected is None:
        # The upstream short-patch rule is a measured zero, not a missing measurement.
        assert result["judge_score"] == 0.0 and not result.get("mask_sample")
        assert "_ng_failure_id" not in result
    else:
        assert result["mask_sample"] is True and result["judge_score"] is None
        # Judge-only recovery admits the saved failure by this ID; without it the row can never be judged again.
        event = result["_ng_failure_events"][result["_ng_failure_id"]]
        assert event["failure_kind"] == app.JUDGE_FAILED and event["boundary"] == "environment"


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_path", ["/v1/agent_sessions", "/ng-rollout/one-judge-test/v1/responses"])
@pytest.mark.parametrize("close_failure", [None, "unconfirmed", "request_error"])
async def test_verify_preserves_primary_judge_error_and_transport_classification(
    tmp_path, monkeypatch, failed_path, close_failure
):
    from aiohttp import ClientConnectionError

    from environment_servers.swe_together.tests.test_judge_errors import (
        CLOSE,
        CONFIRMED,
        UNCONFIRMED,
        http_error,
        run_judge,
    )

    value, _ = state(tmp_path, [])
    value.snapshots = SimpleNamespace(capture=AsyncMock(), final_patch="x" * 100, baseline=[])
    environment = server(tmp_path)
    environment.server_client = SimpleNamespace()
    primary = http_error(500)
    value.task_metadata = {"judge_timeout": 100}
    failures = {failed_path: primary}
    if close_failure == "request_error":
        failures[CLOSE] = ClientConnectionError("close lost")
    run, calls, evidence = await run_judge(
        tmp_path, monkeypatch, failures=failures, close=CONFIRMED if close_failure is None else UNCONFIRMED
    )

    async def grade(**kwargs):
        try:
            await run
        except Exception as error:
            assert error is primary
            raise
        finally:
            kwargs["evidence"].update(evidence)

    monkeypatch.setattr(app, "run_judge", grade)
    monkeypatch.setattr(SWETEnvironmentServer, "_new_sandbox", AsyncMock())
    monkeypatch.setattr(app, "replicate_submission", AsyncMock(return_value={}))
    monkeypatch.setattr(app, "interaction_metrics", AsyncMock(return_value={}))
    monkeypatch.setattr(app, "AuxiliaryModel", lambda *args, **kwargs: SimpleNamespace(calls=[]))
    initial = app.NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "task"}])
    result = await environment._verify(value, initial, [activation()])
    assert calls[-1] == CLOSE
    assert result["mask_sample"] is True and result["judge_score"] is None
    assert result["judge_failure_cause"] == "judge_transport_error"
    assert result["failure_reason"] == f"ClientResponseError: {primary}"
    assert ("judge_close_error" in result) is (close_failure is not None)


@pytest.mark.asyncio
async def test_verify_names_grading_timeout_only_when_its_own_deadline_expires(tmp_path, monkeypatch):
    value, _ = state(tmp_path, [])
    value.snapshots = SimpleNamespace(capture=AsyncMock(), final_patch="x" * 100, baseline=[])
    environment = server(tmp_path, grading_timeout_seconds=0.05)
    environment.server_client = SimpleNamespace()

    async def slow_transfer(*args, **kwargs):
        await asyncio.sleep(5)

    monkeypatch.setattr(SWETEnvironmentServer, "_new_sandbox", AsyncMock())
    monkeypatch.setattr(app, "replicate_submission", slow_transfer)
    monkeypatch.setattr(app, "interaction_metrics", AsyncMock(return_value={}))
    monkeypatch.setattr(app, "AuxiliaryModel", lambda *args, **kwargs: SimpleNamespace(calls=[]))
    initial = app.NeMoGymResponseCreateParamsNonStreaming(input=[{"role": "user", "content": "task"}])
    result = await environment._verify(value, initial, [activation()])
    assert result["judge_failure_cause"] == "grading_timeout" and result["mask_sample"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_phase", ["request", "response_body"])
async def test_saved_judge_verdict_survives_lost_response(tmp_path, monkeypatch, failure_phase):
    from aiohttp import ClientConnectionError

    monkeypatch.setattr(evaluation, "uuid4", lambda: SimpleNamespace(hex="test"))
    monkeypatch.setattr(evaluation, "stage_judge", AsyncMock(return_value="judge"))
    monkeypatch.setattr(evaluation, "raise_for_status", AsyncMock())
    lost_response = ClientConnectionError("judge response lost")
    close = {"agent_session_id": "judge-test", "cleanup_confirmed": True}
    response = SimpleNamespace(cookies={})
    post = AsyncMock(side_effect=[response, lost_response if failure_phase == "request" else response, response])
    payloads = [{}, close] if failure_phase == "request" else [{}, lost_response, close]
    monkeypatch.setattr(evaluation, "get_response_json", AsyncMock(side_effect=payloads))
    raw = json.dumps({"goal_results": [{"id": "goal", "met": False}]})

    async def read(sandbox, *, path):
        assert post.await_args_list[-1].args[1] == "/v1/agent_sessions/close"
        assert path == "/tmp/judge_inputs/verdict.json"
        return raw

    monkeypatch.setattr(evaluation, "read_text", read)
    monkeypatch.setattr(evaluation, "read_test_reward", AsyncMock(return_value={"test_reward_raw": None}))
    (tmp_path / "canonical_goals.json").write_text(json.dumps({"completeness_goals": [{"id": "goal", "weight": 1}]}))
    req = request()
    evidence = {}
    verdict = await evaluation.run_judge(
        client=SimpleNamespace(post=post),
        agent=SimpleNamespace(name="judge"),
        sandbox=SimpleNamespace(serialize=AsyncMock(return_value={})),
        provider="sandbox",
        task_dir=tmp_path,
        patch="patch",
        workdir="/workspace",
        episode=req.episode_id,
        task_id=req.task.task_id,
        timeout=100,
        cookies={},
        artifact_dir=tmp_path,
        evidence=evidence,
    )
    assert verdict["judge_score"] == 0
    assert verdict["judge_runtime"] is None
    assert verdict["judge_close"]["cleanup_confirmed"] is True
    assert evidence["judge_transport_error"] == "ClientConnectionError: judge response lost"
    assert (tmp_path / "judge-verdict-raw.json").read_text() == raw


@pytest.mark.asyncio
async def test_webserver_lifespan_closes_runtime_helper(tmp_path):
    environment = server(tmp_path)
    environment.server_client = SimpleNamespace(global_config_dict={})
    runtime = SimpleNamespace(close=AsyncMock())
    environment._runtime = runtime
    webserver = environment.setup_webserver()
    async with webserver.router.lifespan_context(webserver):
        runtime.close.assert_not_awaited()
    runtime.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_sandbox_config_metadata_reaches_only_the_configured_role(tmp_path, monkeypatch):
    policy = {"defaultAction": "deny", "egress": [{"action": "allow", "target": "10.0.0.1"}]}
    environment = server(
        tmp_path,
        dependency_proxy_url="http://10.0.0.3:3128",
        sandbox_config={
            "metadata": {"nemo.nvidia.com/oom-kill": "process", "role": "spoofed", PLACEMENT_GROUP_KEY: "wrong"},
            "provider_options": {"network_policy": policy},
        },
        judge_sandbox_config={"metadata": {}},
    )
    environment.server_client = SimpleNamespace(global_config_dict={})
    specs = {}

    class Sandbox:
        def __init__(self, provider):
            pass

        async def start(self, spec):
            specs[spec.metadata["role"]] = spec

        async def exec(self, command, **kwargs):
            return SimpleNamespace(return_code=0, error_type=None)

    monkeypatch.setattr(app, "AsyncSandbox", Sandbox)
    monkeypatch.setattr(app, "resolve_provider_config", lambda *_: object())
    monkeypatch.setattr(app, "install_trust_bundle", AsyncMock())
    episode = Episode(request(), request().task.task_input.task_data, tmp_path, tmp_path)
    episode.task_metadata = {"environment": {"memory": "4G"}}
    episode.runtime = SimpleNamespace(
        metadata=lambda overrides: {"placement": "shared"} | overrides | {PLACEMENT_GROUP_KEY: "runtime-group"},
        mount_options=lambda *_: {"volumes": []},
    )
    episode.dependency_access = SimpleNamespace(
        certificate=AsyncMock(return_value="cert"), sandbox_settings=lambda token, policy, cert: (policy, {}, {})
    )
    await environment._new_sandbox(episode)
    await environment._new_sandbox(episode, judge=True)
    candidate, judge = specs["candidate"].metadata, specs["judge"].metadata
    assert candidate["nemo.nvidia.com/oom-kill"] == "process"
    assert candidate["placement"] == "shared" and judge["placement"] == "shared"
    assert candidate[PLACEMENT_GROUP_KEY] == judge[PLACEMENT_GROUP_KEY] == "runtime-group"
    assert "nemo.nvidia.com/oom-kill" not in judge
    assert specs["candidate"].resources.memory_mib == 4096


@pytest.mark.asyncio
@pytest.mark.parametrize("activation_error,receipt_missing", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("trajectory_task_id", ["task", "wrong-task"])
async def test_local_lifecycle_closes_candidate_before_verification(
    tmp_path, monkeypatch, activation_error, receipt_missing, trajectory_task_id
):
    environment = server(tmp_path)
    order = []
    sandbox = SimpleNamespace(serialize=AsyncMock(return_value={}))
    candidate_trajectory = TrajectoryRecord.model_validate(
        {
            "task_id": trajectory_task_id,
            "rollout_id": "one",
            "turns": [
                {
                    "invocation_id": "root",
                    "task_id": trajectory_task_id,
                    "rollout_id": "one",
                    "turn_no": 1,
                    "timestamp": 1.0,
                    "step_count": 0,
                    "answer": "candidate decision",
                }
            ],
        }
    ).model_dump(mode="json")

    async def prepare(self, value):
        value.sandbox = sandbox
        value.task_metadata = {"agent_kwargs": {}}
        value.prompt = "first instruction"
        order.append("prepare")

    async def stop(self, value, role):
        order.append(role + " sandbox close")
        value.cleanup_receipts[role + "_sandbox"] = {"cleanup_confirmed": True}

    async def verify(self, value, initial, activations):
        assert current_verifier_invocation_id().startswith("verify-")
        assert order[-1] == "agent close"
        order.append("verify")
        model = {"type": "responses_api_models", "name": "judge-model"}
        (tmp_path / "explicit-child.capture.jsonl").write_text(
            json.dumps(
                {
                    "model_call_id": "judge-call",
                    "model_ref": model,
                    "status_code": 200,
                    "request": {"messages": []},
                    "response": {"id": "judge-response", "content": []},
                }
            )
            + "\n"
        )
        verification = {
            "responses_create_params": initial,
            "response": activations[-1].response,
            "reward": 1,
            "judge_score": 1,
            "task_id": "task",
            "evaluation_completed": True,
            "judge_capture_episode": "explicit-child",
            "judge_close": {
                "agent_session_id": "judge-session",
                "cleanup_confirmed": True,
                "agent_observations": {
                    "source": "claude_code",
                    "records": [
                        {
                            "kind": "agent_invocation",
                            "invocation_id": "judge-invocation",
                            "status": "completed",
                            "model_calls": [{"model_ref": model, "response_id": "judge-response"}],
                        }
                    ],
                },
            },
        }
        if receipt_missing:
            verification.pop("judge_close")
            verification.update(
                reward=0,
                judge_score=0,
                mask_sample=True,
                evaluation_completed=False,
                judge_close_error="connection lost",
                failure_kind=app.JUDGE_FAILED,
                failure_reason="Judge cleanup was not confirmed",
            )
        return verification

    async def post(name, path, *, json, cookies, headers=None, _control=False):
        if path == "/v1/agent_sessions":
            order.append("seed")
            data = {
                "agent_session_id": json.agent_session_id,
                "capabilities": {"mode": "resume_harness_session", "observations": ["trajectory", "timing"]},
            }
        elif path == "/v1/agent_sessions/close":
            assert _control
            order.append("agent close")
            data = {
                "agent_session_id": json.agent_session_id,
                "cleanup_confirmed": True,
                "trajectory": candidate_trajectory,
            }
        else:
            order.append("activate")
            if activation_error:
                raise RuntimeError("native startup failed before provider inference")
            data = activation().response.model_dump(mode="json")
            assert json.input[0].content == "first instruction"
            assert headers == {"x-ng-agent-activation": "1"}
            assert 0 < float(json.metadata["agent_timeout_sec"]) <= environment.config.activation_timeout_seconds
        return SimpleNamespace(cookies={"agent_session_id": SimpleNamespace(value="cookie")}, payload=data)

    monkeypatch.setattr(SWETEnvironmentServer, "_prepare", prepare)
    monkeypatch.setattr(SWETEnvironmentServer, "_stop_owned_sandbox", stop)
    monkeypatch.setattr(SWETEnvironmentServer, "_verify", verify)
    monkeypatch.setattr(SWETEnvironmentServer, "_activation_path", lambda self, req: "/v1/responses")
    monkeypatch.setattr(
        SWETEnvironmentServer, "_next_user_turn", AsyncMock(return_value=UserTurn(activation_id=0, kind="stop"))
    )
    monkeypatch.setattr(app, "raise_for_status", AsyncMock())

    async def payload(response):
        return response.payload

    monkeypatch.setattr(app, "get_response_json", payload)
    environment.server_client = SimpleNamespace(
        post=post,
        global_config_dict={
            "observability_enabled": True,
            "model_call_capture_dir": str(tmp_path),
        },
    )
    req = request()
    result = await environment.run_request(req)
    collected = _episode_record(result.model_dump(mode="json"))
    collector_task_id = trajectory_task_id
    assert collected["ng_trajectory"]["task_id"] == collector_task_id
    assert collected["ng_trajectory"]["turns"][0]["task_id"] == collector_task_id
    assert collected["ng_trajectory"]["turns"] == candidate_trajectory["turns"]
    raw_close = json.loads((tmp_path / "one" / "candidate-agent-close.json").read_text())
    assert raw_close["trajectory"] == candidate_trajectory
    if activation_error:
        assert result.result is None and result.failure.terminal
        assert result.failure.agent_close.cleanup_confirmed is True
        final = json.loads((tmp_path / "one" / "failure.json").read_text())
        assert final["agent_close"]["cleanup_confirmed"] is True
        assert final["agent_close"]["trajectory"] == candidate_trajectory
        assert final["trajectory"]["task_id"] == collector_task_id
        assert final["cleanup_receipts"]["candidate_sandbox"]["cleanup_confirmed"] is True
        assert collected["ng_trajectory"]["rollout_id"] == "one"
        assert (tmp_path / "one" / "candidate-agent-close.json").exists()
        return
    assert result.result and result.result.reward == (0 if receipt_missing else 1)
    assert collected["reward"] == (0 if receipt_missing else 1)
    if receipt_missing:
        assert collected["mask_sample"] is True and collected["evaluation_completed"] is False
        assert not collected["ng_trajectory"]["verifier_invocations"]
        assert "judge_receipt_unavailable" in {gap["code"] for gap in collected["ng_trajectory"]["gaps"]}
    else:
        assert collected["ng_trajectory"]["verifier_invocations"][0]["invocation_id"] == "judge-invocation"
    assert collected["ng_trajectory"]["model_calls"][0]["model_call_id"] == "judge-call"
    assert (tmp_path / "one" / "judge-model-calls.json").exists()
    assert result.result.ng_agent_close.trajectory.model_dump(mode="json") == candidate_trajectory
    assert result.result.ng_trajectory.rollout_id == "one"
    assert collected["ng_trajectory"]["rollout_id"] == "one"
    assert "ng_agent_observations" in collected
    assert order == [
        "prepare",
        "seed",
        "activate",
        "agent close",
        "verify",
        "judge sandbox close",
        "candidate sandbox close",
    ]
    assert result.result.cleanup_receipts["candidate_sandbox"]["cleanup_confirmed"]


@pytest.mark.asyncio
async def test_cleanup_timeout_after_verification_keeps_the_verdict(tmp_path, monkeypatch):
    environment = server(tmp_path, cleanup_timeout_seconds=0.05)
    releases = []

    async def release(session_id):
        releases.append(session_id)
        await asyncio.sleep(1)

    async def prepare(self, value):
        value.sandbox = SimpleNamespace(serialize=AsyncMock(return_value={}))
        value.runtime = SimpleNamespace(release=release)
        value.task_metadata = {"agent_kwargs": {}}
        value.prompt = "first instruction"

    async def stop(self, value, role):
        value.cleanup_receipts[role + "_sandbox"] = {"cleanup_confirmed": True}

    async def verify(self, value, initial, activations):
        return {
            "responses_create_params": initial,
            "response": activations[-1].response,
            "reward": 1,
            "judge_score": 0.9,
            "task_id": "task",
            "evaluation_completed": True,
        }

    async def post(name, path, *, json, cookies, headers=None, _control=False):
        if path == "/v1/agent_sessions":
            data = {
                "agent_session_id": json.agent_session_id,
                "capabilities": {"mode": "resume_harness_session", "observations": ["trajectory", "timing"]},
            }
        elif path == "/v1/agent_sessions/close":
            data = {
                "agent_session_id": json.agent_session_id,
                "cleanup_confirmed": True,
                "trajectory": {"task_id": "task", "rollout_id": "one", "turns": []},
            }
        else:
            data = activation().response.model_dump(mode="json")
        return SimpleNamespace(cookies={"agent_session_id": SimpleNamespace(value="cookie")}, payload=data)

    async def payload(response):
        return response.payload

    monkeypatch.setattr(SWETEnvironmentServer, "_prepare", prepare)
    monkeypatch.setattr(SWETEnvironmentServer, "_stop_owned_sandbox", stop)
    monkeypatch.setattr(SWETEnvironmentServer, "_verify", verify)
    monkeypatch.setattr(SWETEnvironmentServer, "_activation_path", lambda self, req: "/v1/responses")
    monkeypatch.setattr(
        SWETEnvironmentServer, "_next_user_turn", AsyncMock(return_value=UserTurn(activation_id=0, kind="stop"))
    )
    monkeypatch.setattr(app, "raise_for_status", AsyncMock())
    monkeypatch.setattr(app, "get_response_json", payload)
    environment.server_client = SimpleNamespace(post=post)

    result = await environment.run_request(request())

    assert result.failure is None
    assert result.result.reward == 1 and result.result.judge_score == 0.9
    assert result.result.cleanup_receipts["post_verification_error"] == "TimeoutError: "
    # The release timed out once in the protocol, and final cleanup tried it again.
    assert len(releases) == 2


@pytest.mark.asyncio
async def test_shutdown_releases_the_runtime_bundle_after_its_sandboxes_stop(tmp_path, monkeypatch):
    """The shutdown sweep starts every cleanup at once, so the bundle's release waits for the sandbox stops."""
    environment = server(tmp_path, cleanup_timeout_seconds=1)
    order = []
    activated = asyncio.Event()

    async def release(session_id):
        order.append("runtime released")

    async def prepare(self, value):
        value.sandbox = SimpleNamespace(serialize=AsyncMock(return_value={}))
        value.judge_sandbox = SimpleNamespace()
        value.runtime = SimpleNamespace(release=release)
        value.task_metadata = {"agent_kwargs": {}}
        value.prompt = "first instruction"

    async def stop(self, value, role):
        await asyncio.sleep(0.05)
        order.append(role + " sandbox stopped")

    async def post(name, path, *, json, cookies, headers=None, _control=False):
        if path == "/v1/agent_sessions":
            data = {
                "agent_session_id": json.agent_session_id,
                "capabilities": {"mode": "resume_harness_session", "observations": ["trajectory", "timing"]},
            }
        elif path == "/v1/agent_sessions/close":
            data = {"agent_session_id": json.agent_session_id, "cleanup_confirmed": True}
        else:
            activated.set()
            await asyncio.Event().wait()
        return SimpleNamespace(cookies={"agent_session_id": SimpleNamespace(value="cookie")}, payload=data)

    async def payload(response):
        return response.payload

    monkeypatch.setattr(SWETEnvironmentServer, "_prepare", prepare)
    monkeypatch.setattr(SWETEnvironmentServer, "_stop_owned_sandbox", stop)
    monkeypatch.setattr(SWETEnvironmentServer, "_activation_path", lambda self, req: "/v1/responses")
    monkeypatch.setattr(app, "raise_for_status", AsyncMock())
    monkeypatch.setattr(app, "get_response_json", payload)
    environment.server_client = SimpleNamespace(post=post)
    episode = asyncio.create_task(environment.run_request(request()))
    await asyncio.wait_for(activated.wait(), 5)

    await environment.finish_running_cleanups()
    episode.cancel()
    await asyncio.gather(episode, return_exceptions=True)

    assert sorted(order[:2]) == ["candidate sandbox stopped", "judge sandbox stopped"]
    assert order[2:] == ["runtime released"]


@pytest.mark.parametrize(
    "native_outcome,confirmed",
    [("interrupted", True), ("not_started", True), ("failed", True), ("interrupted", False)],
)
async def test_interaction_deadline_closes_remote_work_before_grading(
    tmp_path, monkeypatch, native_outcome, confirmed
):
    await _interaction_deadline_closes_remote_work_before_grading(tmp_path, monkeypatch, native_outcome, confirmed)


def test_interaction_deadline_holds_on_an_event_loop_clock_ahead_of_monotonic(tmp_path, monkeypatch):
    # On a loop clock ahead of monotonic, a monotonic deadline read as a loop time would expire before the activation
    # starts, so the candidate would never be asked to work.
    run_on_clock_ahead_loop(
        _interaction_deadline_closes_remote_work_before_grading(tmp_path, monkeypatch, "interrupted", True)
    )


async def _interaction_deadline_closes_remote_work_before_grading(tmp_path, monkeypatch, native_outcome, confirmed):
    # The deadline must fire while the activation is in flight: 0.5 s leaves a loaded runner time to start it,
    # and the remote work outlasts the deadline, so only the deadline close can end it.
    environment = server(tmp_path, interaction_timeout_seconds=0.5, cleanup_timeout_seconds=1)
    remote = None
    close_count = 0
    verified = False
    late_work = False

    async def work():
        nonlocal late_work
        await asyncio.sleep(5)
        late_work = True

    async def prepare(self, value):
        value.sandbox = SimpleNamespace(serialize=AsyncMock(return_value={}))
        value.prompt = "instruction"

    async def stop(self, value, role):
        value.cleanup_receipts[role + "_sandbox"] = {"cleanup_confirmed": True}

    async def verify(self, value, initial, activations):
        nonlocal verified
        verified = True
        assert close_count == 1 and remote.cancelled()
        turn = activations[-1]
        assert turn.response_source == "session_close"
        assert turn.response.status == "incomplete"
        assert turn.response.output == [] and turn.response.usage is None
        assert turn.response.metadata["harness_session_id"] == "native-one"
        return {
            "responses_create_params": initial,
            "response": turn.response,
            "reward": 0,
            "judge_score": 0,
            "task_id": "task",
            "evaluation_completed": True,
        }

    async def post(name, path, *, json, cookies, **kwargs):
        nonlocal remote, close_count
        if path == "/v1/agent_sessions":
            data = {
                "agent_session_id": json.agent_session_id,
                "capabilities": {"mode": "resume_harness_session", "observations": ["trajectory", "timing"]},
            }
        elif path == "/v1/agent_sessions/close":
            assert kwargs["_control"] is True
            close_count += 1
            remote.cancel()
            await asyncio.gather(remote, return_exceptions=True)
            records = (
                [
                    {
                        "kind": "agent_invocation",
                        "invocation_id": "native-one:1",
                        "activation_id": 1,
                        "harness_session_id": "native-one",
                        "status": "failed" if native_outcome == "failed" else "incomplete",
                        "error_type": "server_error" if native_outcome == "failed" else "cancelled",
                    }
                ]
                if native_outcome != "not_started"
                else []
            )
            data = {
                "agent_session_id": json.agent_session_id,
                "cleanup_confirmed": confirmed,
                "agent_observations": {"source": "opencode", "records": records},
            }
        else:
            # The real operation ledger keeps execution alive after an HTTP
            # waiter disconnects. Only explicit session close cancels that work.
            remote = asyncio.create_task(work())
            await asyncio.shield(remote)
            pytest.fail("A reply after the interaction deadline must not enter grading")
        return SimpleNamespace(cookies={"agent_session_id": SimpleNamespace(value="cookie")}, payload=data)

    monkeypatch.setattr(SWETEnvironmentServer, "_prepare", prepare)
    monkeypatch.setattr(SWETEnvironmentServer, "_stop_owned_sandbox", stop)
    monkeypatch.setattr(SWETEnvironmentServer, "_verify", verify)
    monkeypatch.setattr(SWETEnvironmentServer, "_activation_path", lambda self, req: "/v1/responses")
    simulator = AsyncMock()
    monkeypatch.setattr(SWETEnvironmentServer, "_next_user_turn", simulator)
    monkeypatch.setattr(app, "raise_for_status", AsyncMock())
    monkeypatch.setattr(app, "get_response_json", AsyncMock(side_effect=lambda response: response.payload))
    environment.server_client = SimpleNamespace(post=post)
    result = await environment.run_request(request())
    assert remote is not None, "the activation did not start before the interaction deadline"
    assert remote.cancelled() and not late_work
    simulator.assert_not_awaited()
    if native_outcome == "interrupted" and confirmed:
        assert verified and result.result.reward == 0
        assert result.result.ng_steps[-1].stop_reason == "session_budget_exhausted"
        assert close_count == 1
    else:
        assert not verified and result.failure.terminal and result.result is None


@pytest.mark.parametrize(
    ("budget", "activation_timeout", "reserve", "expected"),
    [
        # The interaction budget is the nearer limit: the candidate stops the reserve before the deadline.
        (4800, 6000, 60, 4740),
        # Less than twice the reserve is left: the candidate keeps half of it.
        (100, 6000, 60, 50),
        # The activation timeout ends the activation before the reserve starts.
        (4800, 1800, 60, 1800),
        # No reserve: the candidate is given the whole remaining budget.
        (4800, 6000, 0, 4800),
    ],
)
async def test_the_candidate_time_limit_leaves_the_reply_reserve_before_the_interaction_deadline(
    tmp_path, monkeypatch, budget, activation_timeout, reserve, expected
):
    environment = server(
        tmp_path,
        interaction_timeout_seconds=budget,
        activation_timeout_seconds=activation_timeout,
        activation_reply_reserve_seconds=reserve,
    )
    limits = []

    async def prepare(self, value):
        value.sandbox = SimpleNamespace(serialize=AsyncMock(return_value={}))
        value.prompt = "instruction"

    async def stop(self, value, role):
        value.cleanup_receipts[role + "_sandbox"] = {"cleanup_confirmed": True}

    async def verify(self, value, initial, activations):
        return {
            "responses_create_params": initial,
            "response": episode_response(activations),
            "reward": 1,
            "judge_score": 1,
            "task_id": "task",
            "evaluation_completed": True,
        }

    async def post(name, path, *, json, cookies, **kwargs):
        if path == "/v1/agent_sessions":
            data = {
                "agent_session_id": json.agent_session_id,
                "capabilities": {"mode": "resume_harness_session", "observations": ["trajectory", "timing"]},
            }
        elif path == "/v1/agent_sessions/close":
            data = {"agent_session_id": json.agent_session_id, "cleanup_confirmed": True}
        else:
            limits.append(float(json.metadata["agent_timeout_sec"]))
            data = activation().response.model_dump(mode="json")
        return SimpleNamespace(cookies={"agent_session_id": SimpleNamespace(value="cookie")}, payload=data)

    monkeypatch.setattr(SWETEnvironmentServer, "_prepare", prepare)
    monkeypatch.setattr(SWETEnvironmentServer, "_stop_owned_sandbox", stop)
    monkeypatch.setattr(SWETEnvironmentServer, "_verify", verify)
    monkeypatch.setattr(SWETEnvironmentServer, "_activation_path", lambda self, req: "/v1/responses")
    monkeypatch.setattr(
        SWETEnvironmentServer, "_next_user_turn", AsyncMock(return_value=UserTurn(activation_id=1, kind="stop"))
    )
    monkeypatch.setattr(app, "raise_for_status", AsyncMock())
    monkeypatch.setattr(app, "get_response_json", AsyncMock(side_effect=lambda response: response.payload))
    environment.server_client = SimpleNamespace(post=post)

    result = await environment.run_request(request())

    assert result.failure is None
    # The limit is counted from when the activation is sent, a moment after the interaction budget starts.
    assert limits == [pytest.approx(expected, abs=2)] and limits[0] <= expected


@pytest.mark.parametrize("seen_early", [0, 0.007])
async def test_a_candidate_that_stops_at_its_time_limit_before_the_deadline_reports_its_own_outcome(
    tmp_path, monkeypatch, seen_early
):
    # The candidate honors its time limit, which ends one second before the interaction deadline, so its reply is
    # collected and the deadline close is not needed. A candidate that sees the limit a few milliseconds early
    # replies just before the reserve starts, and the episode still ends on the budget.
    environment = server(tmp_path, interaction_timeout_seconds=2, activation_reply_reserve_seconds=1)
    close_count = 0
    usage = NeMoGymResponseUsage(
        input_tokens=7,
        output_tokens=3,
        total_tokens=10,
        input_tokens_details={"cached_tokens": 0},
        output_tokens_details={"reasoning_tokens": 0},
    )

    async def prepare(self, value):
        value.sandbox = SimpleNamespace(serialize=AsyncMock(return_value={}))
        value.prompt = "instruction"

    async def stop(self, value, role):
        value.cleanup_receipts[role + "_sandbox"] = {"cleanup_confirmed": True}

    async def verify(self, value, initial, activations):
        return {
            "responses_create_params": initial,
            "response": episode_response(activations),
            "reward": 0,
            "judge_score": 0,
            "task_id": "task",
            "evaluation_completed": True,
        }

    async def post(name, path, *, json, cookies, **kwargs):
        nonlocal close_count
        if path == "/v1/agent_sessions":
            data = {
                "agent_session_id": json.agent_session_id,
                "capabilities": {"mode": "resume_harness_session", "observations": ["trajectory", "timing"]},
            }
        elif path == "/v1/agent_sessions/close":
            close_count += 1
            data = {"agent_session_id": json.agent_session_id, "cleanup_confirmed": True}
        else:
            await asyncio.sleep(float(json.metadata["agent_timeout_sec"]) - seen_early)
            turn = stopped_at_time_limit(activation())
            turn.response.usage = usage
            data = turn.response.model_dump(mode="json")
        return SimpleNamespace(cookies={"agent_session_id": SimpleNamespace(value="cookie")}, payload=data)

    monkeypatch.setattr(SWETEnvironmentServer, "_prepare", prepare)
    monkeypatch.setattr(SWETEnvironmentServer, "_stop_owned_sandbox", stop)
    monkeypatch.setattr(SWETEnvironmentServer, "_verify", verify)
    monkeypatch.setattr(SWETEnvironmentServer, "_activation_path", lambda self, req: "/v1/responses")
    monkeypatch.setattr(app, "raise_for_status", AsyncMock())
    monkeypatch.setattr(app, "get_response_json", AsyncMock(side_effect=lambda response: response.payload))
    environment.server_client = SimpleNamespace(post=post)

    result = await environment.run_request(request())

    assert result.failure is None and close_count == 1
    [turn] = result.result.ng_activations
    assert turn.response_source == "agent"
    assert [(step.kind, step.stop_reason) for step in result.result.ng_steps] == [("stop", "session_budget_exhausted")]
    # The row's response is the candidate's own: it states the limit that ended the run, and its usage.
    response = _episode_record(result.model_dump(mode="json"))["response"]
    assert json.loads(response["metadata"]["ng_agent_outcome"]) == {"failure_kind": "agent_timeout"}
    assert response["usage"]["input_tokens"] == 7 and response["usage"]["output_tokens"] == 3


@pytest.mark.parametrize("transient", [True, False])
async def test_setup_failures_preserve_retry_classification_and_evidence(tmp_path, monkeypatch, transient):
    from aiohttp import ClientConnectionError

    environment = server(tmp_path)
    error = ClientConnectionError("transport unavailable") if transient else ValueError("asset digest mismatch")
    monkeypatch.setattr(SWETEnvironmentServer, "_prepare", AsyncMock(side_effect=error))
    result = await environment.run_request(request())
    assert result.result is None
    assert result.failure.terminal is (not transient)
    assert result.failure.dependency_error["message"] == str(error)
    saved = json.loads((tmp_path / "one" / "failure.json").read_text())
    assert saved["failure_reason"].endswith(str(error))


async def test_wrapped_simulator_failure_keeps_upstream_status_in_failure(tmp_path, monkeypatch):
    from aiohttp import ClientResponseError

    url = "http://127.0.0.1:1/ng-rollout/one/v1/chat/completions"
    request_info = SimpleNamespace(url=url, real_url=url, method="POST", headers={})
    upstream = ClientResponseError(request_info=request_info, history=(), status=408, message="Request Timeout")
    upstream.response_content = b'{"error":{"message":"litellm.Timeout: Timeout passed=360.0"}}'
    error = RuntimeError("User simulator request failed")
    error.__cause__ = upstream
    monkeypatch.setattr(SWETEnvironmentServer, "_prepare", AsyncMock(side_effect=error))
    result = await server(tmp_path).run_request(request())
    saved = json.loads((tmp_path / "one" / "failure.json").read_text())["dependency_error"]
    assert saved == result.failure.dependency_error
    assert saved["status_code"] == 408 and "Timeout passed=360.0" in saved["body"]
    assert saved["cause"].startswith("ClientResponseError: 408")


@pytest.mark.parametrize("activation_number", [1, 2])
@pytest.mark.parametrize("case", ["confirmed", "exit137", "verifier", "seed", "cleanup"])
async def test_only_confirmed_candidate_oom_completes_with_zero(tmp_path, monkeypatch, activation_number, case):
    environment = server(tmp_path)
    calls = []
    event = FailureEvent(boundary=FailureBoundary.SANDBOX, failure_kind="provider_oom_killed", stage="agent")
    observation = SandboxObservation(
        role="verifier" if case == "verifier" else "agent",
        outcome="oom",
        failure_id=event.event_id,
        stage="seed" if case == "seed" else "agent",
    )
    oom = activation().response.model_copy(
        update={
            "status": "failed",
            "metadata": {
                "ng_agent_outcome": json.dumps(
                    {"failure_kind": "unknown" if case == "exit137" else "provider_oom_killed"}
                ),
                NG_AGENT_SANDBOX_OBSERVATION_KEY: observation.model_dump_json(),
            },
            "failure_report": FailureReport(events={event.event_id: event}).model_dump(mode="json"),
        }
    )
    if case == "exit137":
        oom.metadata = {"exit_code": "137", "ng_agent_outcome": '{"failure_kind":"unknown"}'}

    async def prepare(self, state):
        state.sandbox = SimpleNamespace(serialize=AsyncMock(return_value={}))
        state.task_metadata = {"agent_kwargs": {}}
        state.prompt = "instruction"

    async def stop(self, state, role):
        state.cleanup_receipts[role + "_sandbox"] = {"cleanup_confirmed": True}

    async def post(name, path, *, json, cookies, **kwargs):
        calls.append(path)
        if path == "/v1/agent_sessions":
            data = {
                "agent_session_id": json.agent_session_id,
                "capabilities": {"mode": "resume_harness_session", "observations": ["trajectory", "timing"]},
            }
        elif path == "/v1/agent_sessions/close":
            data = {"agent_session_id": json.agent_session_id, "cleanup_confirmed": case != "cleanup"}
        else:
            data = (oom if calls.count(path) == activation_number else activation().response).model_dump(mode="json")
        return SimpleNamespace(cookies={"agent_session_id": SimpleNamespace(value="cookie")}, payload=data)

    verify = AsyncMock(side_effect=AssertionError("A dead candidate sandbox must not be sent to the judge"))
    simulator = AsyncMock(
        return_value=UserTurn(
            activation_id=1, kind="continue", responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input=[])
        )
    )
    monkeypatch.setattr(SWETEnvironmentServer, "_prepare", prepare)
    monkeypatch.setattr(SWETEnvironmentServer, "_stop_owned_sandbox", stop)
    monkeypatch.setattr(SWETEnvironmentServer, "_activation_path", lambda self, req: "/v1/responses")
    monkeypatch.setattr(SWETEnvironmentServer, "_verify", verify)
    monkeypatch.setattr(SWETEnvironmentServer, "_next_user_turn", simulator)
    monkeypatch.setattr(app, "raise_for_status", AsyncMock())
    monkeypatch.setattr(app, "get_response_json", AsyncMock(side_effect=lambda response: response.payload))
    environment.server_client = SimpleNamespace(post=post, global_config_dict={})

    result = await environment.run_request(request())

    verify.assert_not_awaited()
    assert simulator.await_count == activation_number - 1
    assert calls.count("/v1/responses") == activation_number
    assert "/v1/agent_sessions/close" in calls
    if case == "confirmed":
        row = _episode_record(result.model_dump(mode="json"))
        assert row["reward"] == 0.0 and row["evaluation_completed"] is True and row["mask_sample"] is False
        assert row["failure_kind"] == "provider_oom_killed"
        assert row["failure_outcome_action"] == "count_as_zero"
        assert row["failure_outcome_attribution"] == "model"
        assert len(result.result.ng_activations) == activation_number
        retained = result.result.ng_activations[-1].response
        assert (
            retained.model_extra["failure_report"]["events"][event.event_id]["failure_kind"] == "provider_oom_killed"
        )
        assert (
            json.loads((tmp_path / "one" / "verification.json").read_text())["failure_outcome_action"]
            == "count_as_zero"
        )
    else:
        assert result.result is None and result.failure.terminal
        assert not (tmp_path / "one" / "verification.json").exists()
