# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from nemo_gym.agents import SUPERVISOR_FILE, AgentCloseSessionRequest
from nemo_gym.client import ServerClient
from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.sandbox import SandboxExecResult
from responses_api_agents.nooa_agent import app as app_module
from responses_api_agents.nooa_agent.app import NOOAAgent
from responses_api_agents.nooa_agent.termination import NOOATerminationReason
from responses_api_agents.nooa_agent.tests.test_app import request, seed
from responses_api_agents.nooa_agent.tests.test_config import agent_config, invocation_config
from responses_api_agents.nooa_agent.tests.test_sandbox_runner import MemorySandbox, complete_files


def access() -> dict:
    return {
        "connection": {"kind": "direct", "provider_config_ref": "provider", "descriptor": {"id": "borrowed"}},
        "workdir": "/app",
    }


@pytest.fixture
def setup(monkeypatch):
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {"policy": {"responses_api_models": {"model": {"host": "model", "port": 8000}}}}
    client._build_server_base_url.return_value = "http://model:8000"
    instance = NOOAAgent(config=agent_config(nooa=invocation_config(execution_mode="sandboxed")), server_client=client)
    sandbox = MemorySandbox()
    connect = AsyncMock(return_value=sandbox)
    staging = AsyncMock(return_value="/opt/nooa/bin/python")
    monkeypatch.setattr(app_module.AsyncSandbox, "connect", connect)
    monkeypatch.setattr(app_module, "resolve_provider_config", MagicMock())
    monkeypatch.setattr(app_module, "create_provider", MagicMock())
    monkeypatch.setattr(app_module, "prepare_nooa_runtime", staging)
    return instance, sandbox, staging, connect


async def close(instance: NOOAAgent, session: str = "session"):
    return await instance.close_agent_session(
        request(session_id=session), AgentCloseSessionRequest(agent_session_id=session, episode_id=seed().episode_id)
    )


async def test_missing_resources_sandbox_is_rejected(setup) -> None:
    instance, sandbox, staging, connect = setup
    with pytest.raises(HTTPException, match="requires Resources-provided"):
        await instance.seed_agent_session(request(), seed())
    connect.assert_not_awaited()
    staging.assert_not_awaited()
    sandbox.stop.assert_not_awaited()


async def test_sandbox_model_root_has_no_trace_segment_while_traces_export(setup, monkeypatch) -> None:
    from nemo_gym.client import server_client
    from nemo_gym.core.correlation import parse_path

    # While traces export, a model URL built for a sandbox client gets the current span's trace segment.
    trace = "/ng-trace/00-5dd571d301f00f2079273eade02b8da6-6242bd0b7a1dfdad-03"
    monkeypatch.setattr(server_client, "trace_context_path_segment", lambda: trace)
    instance, _, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    runner = instance._require_agent_session("session").runner
    assert runner.model_base_url == "http://model:8000"
    # The worker posts to root + rollout route; a trace segment before the rollout segment is rejected as out of order.
    context, rest = parse_path(runner.model_base_url.removeprefix("http://model:8000") + "/ng-rollout/r1/v1/responses")
    assert (context.capture_key, context.trace_parent, rest) == ("r1", None, "/v1/responses")
    await close(instance)


async def test_sandbox_session_forwards_configured_context_window(setup) -> None:
    instance, sandbox, _, _ = setup
    instance.config.context_window = 262144
    instance.config.sandbox_runner_timeout_seconds = 60.5
    instance.config.session_close_timeout_seconds = 1.25
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    state = instance._require_agent_session("session")
    assert state.runner.context_window == 262144
    assert state.runner.timeout == 60.5
    assert state.runner.close_timeout == 1.25
    await close(instance)
    sandbox.disconnect.assert_awaited_once()


async def test_offline_runtime_failure_never_activates_or_destroys_borrowed_sandbox(setup) -> None:
    instance, sandbox, staging, connect = setup
    instance.config.runtime_wheelhouse = Path("/prepared/nooa")
    staging.side_effect = ValueError("Offline runtime source fingerprint mismatch")
    with pytest.raises(ValueError, match="source fingerprint mismatch"):
        await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    staging.assert_awaited_once_with(sandbox, wheelhouse_path=Path("/prepared/nooa"))
    connect.assert_awaited_once()
    sandbox.exec.assert_not_awaited()
    with pytest.raises(HTTPException, match="closing"):
        instance._require_agent_session("session")
    await close(instance)
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


async def test_runtime_staging_failure_keeps_borrowed_connection_for_close(setup) -> None:
    instance, sandbox, staging, _ = setup
    staging.side_effect = RuntimeError("unsupported runtime")
    with pytest.raises(RuntimeError, match="unsupported runtime"):
        await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    state = instance._session_records["session"].state
    assert state.runner.sandbox is sandbox
    await close(instance)
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()
    instance.server_client.post.assert_not_called()


@pytest.mark.parametrize("stage", ["runtime", "directory"])
@pytest.mark.parametrize("cancelled", [False, True])
async def test_failed_setup_cannot_be_retried_as_a_successful_seed(setup, stage: str, cancelled: bool) -> None:
    instance, sandbox, staging, connect = setup
    error = asyncio.CancelledError() if cancelled else RuntimeError("setup failed")
    if stage == "runtime":
        staging.side_effect = error
    else:
        sandbox.exec.side_effect = error
    body = seed(sandbox_access=access())
    with pytest.raises(type(error)) as caught:
        await instance.seed_agent_session(request(), body)
    assert caught.value is error
    record = instance._session_records["session"]
    assert record.state.runner.sandbox is sandbox
    assert record.closing is True
    with pytest.raises(HTTPException, match="closing"):
        await instance.seed_agent_session(request(), body)
    with pytest.raises(HTTPException, match="closing"):
        instance._require_agent_session("session")
    connect.assert_awaited_once()
    staging.assert_awaited_once()
    sandbox.disconnect.assert_not_awaited()
    sandbox.exec.side_effect = None
    receipt = await close(instance)
    assert await close(instance) == receipt
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


@pytest.mark.parametrize("grant", [False, True])
async def test_close_returns_sandbox_evidence_cookies_and_replays_the_saved_reply(setup, grant: bool) -> None:
    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(
        request(),
        seed(
            sandbox_access=access(),
            tool_accesses=[
                {"kind": "direct_http", "name": "tools", "required": True, "base_url": "http://resources:8000"}
            ]
            if grant
            else [],
        ),
    )
    state = instance._require_agent_session("session")
    complete_files(state.runner, sandbox)
    await instance.responses(request(session_id="session"), NeMoGymResponseCreateParamsNonStreaming(input="task"))
    receipt = await close(instance)
    assert receipt.agent_observations.gaps[0].code == "test"
    assert receipt.resources_cookies == ({"resource": "new"} if grant else None)
    assert set(receipt.model_dump()) == {"agent_session_id", "agent_observations", "resources_cookies"}
    assert await close(instance) == receipt
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()
    instance.server_client.post.assert_not_called()


async def test_missing_cleanup_receipt_requires_retry_before_disconnect(setup) -> None:
    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    state = instance._require_agent_session("session")
    state.runner.session.launch_started = True
    with pytest.raises(RuntimeError, match="cannot confirm termination"):
        await close(instance)
    sandbox.disconnect.assert_not_awaited()
    instance.server_client.post.assert_not_called()
    complete_files(state.runner, sandbox)
    receipt = await close(instance)
    assert receipt.resources_cookies is None
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


async def test_distinct_sessions_keep_connections_cookies_and_state_separate(setup) -> None:
    instance, first_sandbox, _, connect = setup
    second_sandbox = MemorySandbox()
    connect.side_effect = [first_sandbox, second_sandbox]
    for name in ["session", "second"]:
        await instance.seed_agent_session(
            request(),
            seed(
                agent_session_id=name,
                sandbox_access=access(),
                tool_accesses=[
                    {
                        "kind": "direct_http",
                        "name": "resources",
                        "required": True,
                        "base_url": "http://resources:8000",
                        "cookies": {"session": name},
                    }
                ],
            ),
        )
    first = instance._require_agent_session("session")
    second = instance._require_agent_session("second")
    assert first.runner.directory != second.runner.directory
    assert first.runner.sandbox is first_sandbox
    assert second.runner.sandbox is second_sandbox
    first.resources_cookies["extra"] = "private"
    assert second.resources_cookies == {"session": "second"}
    await close(instance)
    assert not second.closing
    second_sandbox.disconnect.assert_not_awaited()
    await close(instance, "second")
    second_sandbox.disconnect.assert_awaited_once()


async def test_negative_cleanup_receipt_releases_borrowed_connection_with_capture_gap(setup) -> None:
    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    state = instance._require_agent_session("session")
    state.runner.session.launch_started = True
    sandbox.files[state.runner.directory + "/cleanup.json"] = (
        '{"cleanup_confirmed":false,"return_code":null,"timed_out":false,"error":"children still running"}'
    )
    receipt = await close(instance)
    assert "sandbox_capture_failed" in {gap.code for gap in receipt.agent_observations.gaps}
    assert await close(instance) == receipt
    sandbox.disconnect.assert_awaited_once()
    sandbox.stop.assert_not_awaited()


async def test_active_shared_session_retries_unknown_cleanup_before_cancelling_provider_exec(setup) -> None:
    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(
        request(),
        seed(
            sandbox_access=access(),
            tool_accesses=[
                {"kind": "direct_http", "name": "resources", "required": True, "base_url": "http://resources"}
            ],
        ),
    )
    state = instance._require_agent_session("session")
    launched = asyncio.Event()
    confirmed = False
    events = []
    original_download = sandbox.download

    async def execute(command: str, **kwargs) -> SandboxExecResult:
        if f"/{SUPERVISOR_FILE}" in command:
            launched.set()
            try:
                await asyncio.Event().wait()
            finally:
                events.append("provider_cancel")
        if "touch " in command:
            events.append("stop")
            if confirmed:
                complete_files(state.runner, sandbox)
        return SandboxExecResult(stdout="", stderr="", return_code=0)

    async def download(source: str, destination: Path) -> None:
        if source.endswith("/result.json"):
            assert state.runner.session.cleanup["cleanup_confirmed"] is True
            events.append("capture")
        await original_download(source, destination)

    async def disconnect(**_) -> None:
        events.append("disconnect")

    sandbox.exec.side_effect = execute
    sandbox.download = download
    sandbox.disconnect.side_effect = disconnect
    activation = asyncio.create_task(
        instance.responses(request(session_id="session"), NeMoGymResponseCreateParamsNonStreaming(input="task"))
    )
    await asyncio.wait_for(launched.wait(), timeout=1)
    with pytest.raises(RuntimeError, match="cannot confirm termination"):
        await close(instance)
    assert events == ["stop"]
    assert not state.execution.done()
    assert instance._session_records["session"].state is state
    sandbox.disconnect.assert_not_awaited()
    confirmed = True
    receipt = await asyncio.wait_for(close(instance), timeout=1)
    with pytest.raises(HTTPException) as interrupted:
        await activation
    assert interrupted.value.status_code == 409
    assert events == ["stop", "stop", "capture", "provider_cancel", "disconnect"]
    assert NOOATerminationReason.CANCELLED in {gap.code for gap in receipt.agent_observations.gaps}
    assert receipt.resources_cookies == {"resource": "new"}
    assert state.execution.done()
    assert await close(instance) == receipt
    sandbox.stop.assert_not_awaited()


async def test_seed_wires_resolved_endpoint_runtime_and_limits_into_one_runner(setup) -> None:
    instance, sandbox, staging, connect = setup
    instance.config.sandbox_runner_timeout_seconds = 1234
    instance.config.session_close_timeout_seconds = 19
    instance.config.max_policy_calls = 7
    body = seed(sandbox_access={**access(), "workdir": "/task/repo"})
    await instance.seed_agent_session(request(), body)
    runner = instance._require_agent_session("session").runner
    assert runner.sandbox is sandbox
    assert runner.session.workdir == "/task/repo"
    assert runner.python == "/opt/nooa/bin/python"
    assert runner.model_base_url == "http://model:8000"
    assert runner.model_server_name == "policy"
    assert runner.timeout == 1234
    assert runner.close_timeout == 19
    assert runner.max_policy_calls == 7
    assert runner.invocation is instance.config.nooa
    instance.server_client._resolve_base_url.assert_not_called()
    instance.server_client._build_server_base_url.assert_called_once_with({"host": "model", "port": 8000})
    staging.assert_awaited_once_with(sandbox, wheelhouse_path=None)
    connect.assert_awaited_once()
    await instance.seed_agent_session(request(), body)
    assert instance._require_agent_session("session").runner is runner
    connect.assert_awaited_once()
    await close(instance)


async def test_failed_connect_closes_provider_without_retaining_seeded_state(setup) -> None:
    instance, sandbox, staging, connect = setup
    provider = app_module.create_provider.return_value
    provider.aclose = AsyncMock()
    connect.side_effect = ConnectionError("cannot attach sandbox")
    with pytest.raises(ConnectionError, match="cannot attach"):
        await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    provider.aclose.assert_awaited_once()
    assert "session" not in instance._session_records
    staging.assert_not_awaited()
    sandbox.disconnect.assert_not_awaited()


def reported_outcome(response) -> dict:
    """The cause a failed response carries for the environment's outcome policy."""
    import json

    from nemo_gym.agents import AGENT_OUTCOME_METADATA_KEY

    return json.loads(response.metadata[AGENT_OUTCOME_METADATA_KEY])


async def respond_with_failure_report(instance: NOOAAgent):
    """Activate the seeded session and return its response with the failure report its reply forwards."""
    from nemo_gym.core import FailureHeader, RequestFailureLog

    with RequestFailureLog.capture() as log:
        response = await instance.responses(
            request(session_id="session"), NeMoGymResponseCreateParamsNonStreaming(input="task")
        )
    # The report as the reply header carries it.
    return response, FailureHeader.decode(FailureHeader.encode(log.reply_report(None)))


@pytest.mark.parametrize("saved", [None, "checkpoint", "stopped-result"])
async def test_worker_stopped_at_its_budget_reports_its_limit_and_returns_the_saved_work(setup, saved) -> None:
    import json

    from nemo_gym.agents import AgentOutcomePolicyConfig, OutcomeAction, agent_outcome_policy
    from responses_api_agents.nooa_agent.tests.test_sandbox_runner import (
        artifact,
        checkpoint_artifact,
        cleanup_receipt,
        stopped_artifact,
    )

    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    runner = instance._require_agent_session("session").runner
    sandbox.files[runner.directory + "/cleanup.json"] = json.dumps(cleanup_receipt(timed_out=True))
    if saved == "checkpoint":
        sandbox.files[runner.directory + "/checkpoint.json"] = checkpoint_artifact().model_dump_json()
    elif saved == "stopped-result":
        sandbox.files[runner.directory + "/result.json"] = stopped_artifact().model_dump_json()
    # Not an HTTPException(503), and not an error either: the worker used its whole budget, so the response is
    # returned with the harness's own limit as its cause and the environment decides, saved work or not.
    response, report = await respond_with_failure_report(instance)
    assert response.status == "failed"
    assert "worker exceeded its execution deadline" in response.error.message
    assert response.output == ([] if saved is None else artifact().response.output)
    assert reported_outcome(response) == {"failure_kind": "agent_limit"}
    # The shared default grades a harness limit; a deployment that excludes timed-out work fails it instead.
    assert agent_outcome_policy(response, config=AgentOutcomePolicyConfig()) is OutcomeAction.VERIFY
    excluded = AgentOutcomePolicyConfig(by_failure_kind={"agent_limit": "fail"})
    assert agent_outcome_policy(response, config=excluded) is OutcomeAction.FAIL
    # The reply forwards the failure event of the deadline; it is an observation, not the reply's own failure.
    assert report.failure_id is None
    (event,) = report.events.values()
    assert event.model_dump(exclude_none=True, exclude={"event_id"}, mode="json") == {
        "boundary": "harness",
        "failure_kind": "agent_limit",
        "failure_reason": "NOOA sandbox worker exceeded its execution deadline",
        "operation": "harness.run",
        "stage": "agent",
    }
    # A repeated request joins the same activation and forwards the same event.
    repeated, repeated_report = await respond_with_failure_report(instance)
    assert repeated == response
    assert repeated_report == report
    receipt = await close(instance)
    codes = {gap.code for gap in receipt.agent_observations.gaps}
    if saved is not None:
        # The trajectory keeps the time limit as the reason the run ended.
        assert NOOATerminationReason.TIMEOUT_EXCEEDED in codes
        assert NOOATerminationReason.INFRASTRUCTURE_ERROR not in codes


@pytest.mark.parametrize("capture_error_type", [ConnectionError, TimeoutError])
@pytest.mark.parametrize("has_checkpoint", [False, True])
async def test_failed_capture_at_the_deadline_is_neither_a_limit_nor_graded(
    setup, capture_error_type: type[Exception], has_checkpoint: bool
) -> None:
    import json

    from responses_api_agents.nooa_agent.tests.test_sandbox_runner import checkpoint_artifact, cleanup_receipt

    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    runner = instance._require_agent_session("session").runner
    sandbox.files[runner.directory + "/cleanup.json"] = json.dumps(cleanup_receipt(timed_out=True))
    if has_checkpoint:
        sandbox.files[runner.directory + "/checkpoint.json"] = checkpoint_artifact().model_dump_json()
    download = sandbox.download

    async def failed_result_download(source: str, destination: Path) -> None:
        if source.endswith("/result.json") or (not has_checkpoint and source.endswith("/checkpoint.json")):
            raise capture_error_type("artifact transfer failed")
        await download(source, destination)

    sandbox.download = failed_result_download
    # Both attempts of the transfer failed, so what the worker saved is unknown: the request fails without a
    # response the environment could verify, whatever checkpoint an earlier read left behind.
    with pytest.raises(RuntimeError, match="worker exceeded its execution deadline") as caught:
        await instance.responses(request(session_id="session"), NeMoGymResponseCreateParamsNonStreaming(input="task"))
    assert not isinstance(caught.value, HTTPException)
    assert instance._require_agent_session("session").worker_failure_event is None
    await close(instance)


@pytest.mark.parametrize("has_response", [False, True])
async def test_outage_the_worker_published_before_the_deadline_stays_a_dependency_failure(
    setup, has_response: bool
) -> None:
    import json

    from responses_api_agents.nooa_agent.sandbox_entrypoint import RunnerError
    from responses_api_agents.nooa_agent.tests.test_sandbox_runner import artifact, cleanup_receipt

    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    runner = instance._require_agent_session("session").runner
    outage = artifact(RunnerError(kind="transient", message="ClientConnectionError: model server unreachable"))
    if not has_response:
        outage = outage.model_copy(update={"response": None})
    sandbox.files[runner.directory + "/result.json"] = outage.model_dump_json()
    # The worker publishes its result before it closes its clients, so closing can run into the deadline.
    sandbox.files[runner.directory + "/cleanup.json"] = json.dumps(cleanup_receipt(timed_out=True))
    with pytest.raises(HTTPException) as caught:
        await instance.responses(request(session_id="session"), NeMoGymResponseCreateParamsNonStreaming(input="task"))
    assert caught.value.status_code == 503
    state = instance._require_agent_session("session")
    assert state.worker_failure_event is None
    assert state.resources_cookies == {"resource": "new"}
    await close(instance)


@pytest.mark.parametrize("timed_out", [False, True])
async def test_model_rejection_published_before_the_deadline_keeps_its_outcome(setup, timed_out: bool) -> None:
    import json

    from nemo_gym.agents import AgentOutcomePolicyConfig, OutcomeAction, agent_outcome_policy
    from responses_api_agents.nooa_agent.tests.test_sandbox_runner import cleanup_receipt, rejected_artifact

    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    runner = instance._require_agent_session("session").runner
    sandbox.files[runner.directory + "/result.json"] = rejected_artifact().model_dump_json()
    sandbox.files[runner.directory + "/cleanup.json"] = json.dumps(cleanup_receipt(timed_out=timed_out))
    response, report = await respond_with_failure_report(instance)
    # The same published rejection gives the same response under both receipts.
    assert response.status == "failed"
    assert reported_outcome(response) == {"failure_kind": "model_request_error", "status_code": 401}
    assert agent_outcome_policy(response, config=AgentOutcomePolicyConfig()) is OutcomeAction.FAIL
    # The rejection is the model's, reported by the response itself: the deadline adds no failure event.
    assert report is None
    await close(instance)


@pytest.mark.parametrize("timed_out", [False, True])
@pytest.mark.parametrize("ending", ["completed", "own-limit"])
async def test_run_that_ended_before_closing_reached_the_deadline_keeps_its_outcome(
    setup, ending: str, timed_out: bool
) -> None:
    import json

    from nemo_gym.agents import (
        AGENT_OUTCOME_METADATA_KEY,
        AgentOutcomePolicyConfig,
        OutcomeAction,
        agent_outcome_policy,
    )
    from responses_api_agents.nooa_agent.tests.test_sandbox_runner import (
        artifact,
        cleanup_receipt,
        published_artifact,
    )

    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    runner = instance._require_agent_session("session").runner
    # The worker publishes its result before it closes its clients, so the supervisor's deadline can pass after
    # the run ended: the receipt says the worker was stopped, the result says what the run produced.
    sandbox.files[runner.directory + "/result.json"] = published_artifact(ending).model_dump_json()
    sandbox.files[runner.directory + "/cleanup.json"] = json.dumps(cleanup_receipt(timed_out=timed_out))
    response, report = await respond_with_failure_report(instance)
    # The same published result gives the same response under both receipts: the run's own ending, not a limit.
    assert response.status == ("completed" if ending == "completed" else "incomplete")
    assert response.error is None
    assert response.output == artifact().response.output
    # A run that ended on its own step limit names that limit, never the time limit.
    outcome = (response.metadata or {}).get(AGENT_OUTCOME_METADATA_KEY)
    assert (json.loads(outcome) if outcome else None) == (
        {"failure_kind": "agent_limit"} if ending == "own-limit" else None
    )
    # So a deployment that excludes runs stopped at their time limit still verifies it.
    excluded = AgentOutcomePolicyConfig(by_failure_kind={"agent_timeout": "fail"})
    for config in (AgentOutcomePolicyConfig(), excluded):
        assert agent_outcome_policy(response, config=config) is OutcomeAction.VERIFY
    assert report is None
    state = instance._require_agent_session("session")
    assert state.worker_failure_event is None
    assert state.resources_cookies == {"resource": "new"}
    receipt = await close(instance)
    codes = {gap.code for gap in receipt.agent_observations.gaps}
    assert NOOATerminationReason.TIMEOUT_EXCEEDED not in codes
    assert NOOATerminationReason.INFRASTRUCTURE_ERROR not in codes


@pytest.mark.parametrize("death", ["killed", "killed-without-saved-work", "crashed", "own-error"])
async def test_worker_that_ran_and_died_returns_a_failed_response_with_its_cause(setup, death: str) -> None:
    import json

    from nemo_gym.agents import AgentOutcomePolicyConfig, OutcomeAction, agent_outcome_policy
    from responses_api_agents.nooa_agent.sandbox_entrypoint import RunnerError
    from responses_api_agents.nooa_agent.tests.test_sandbox_runner import (
        artifact,
        checkpoint_artifact,
        cleanup_receipt,
    )

    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    runner = instance._require_agent_session("session").runner
    if death in ("killed", "killed-without-saved-work", "crashed"):
        # No result published. A kill (an exit code above 128) is reported with or without a checkpoint; any
        # other unsuccessful exit only with the checkpoint that shows the worker did work.
        code = 1 if death == "crashed" else 137
        sandbox.files[runner.directory + "/cleanup.json"] = json.dumps(cleanup_receipt(return_code=code))
        if death != "killed-without-saved-work":
            sandbox.files[runner.directory + "/checkpoint.json"] = checkpoint_artifact().model_dump_json()
        message = f"worker did not exit successfully (exit {code})"
    else:
        # The worker's own report of an error that is not a dependency outage, with the work it did.
        sandbox.files[runner.directory + "/cleanup.json"] = json.dumps(cleanup_receipt())
        errored = artifact(RunnerError(kind="fatal", message="Generation failed after 10 errors"))
        sandbox.files[runner.directory + "/result.json"] = errored.model_dump_json()
        message = "Generation failed after 10 errors"
    response, report = await respond_with_failure_report(instance)
    assert response.status == "failed"
    assert message in response.error.message
    (event,) = report.events.values()
    assert (event.boundary, event.stage, event.failure_kind) == ("harness", "agent", "agent_run_error")
    assert message in event.failure_reason
    if death == "killed-without-saved-work":
        assert not any(item.type == "function_call" for item in response.output)
    else:
        assert response.output == artifact().response.output
    assert reported_outcome(response) == {"failure_kind": "agent_run_error"}
    # The shared default neither grades nor repeats a harness run that broke; a deployment chooses otherwise.
    assert agent_outcome_policy(response, config=AgentOutcomePolicyConfig()) is OutcomeAction.FAIL
    graded = AgentOutcomePolicyConfig(by_failure_kind={"agent_run_error": "verify"})
    assert agent_outcome_policy(response, config=graded) is OutcomeAction.VERIFY
    receipt = await close(instance)
    assert NOOATerminationReason.INFRASTRUCTURE_ERROR in {gap.code for gap in receipt.agent_observations.gaps}


@pytest.mark.parametrize("death", ["crashed", "own-error"])
async def test_worker_that_ended_on_its_own_without_saved_work_stays_an_error(setup, death: str) -> None:
    """Without saved work and without a kill the worker may never have started its task: no outcome is reported."""
    import json

    from responses_api_agents.nooa_agent.sandbox_entrypoint import RunnerError
    from responses_api_agents.nooa_agent.tests.test_sandbox_runner import artifact, cleanup_receipt

    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    runner = instance._require_agent_session("session").runner
    if death == "crashed":
        sandbox.files[runner.directory + "/cleanup.json"] = json.dumps(cleanup_receipt(return_code=1))
        message = "worker did not exit successfully"
    else:
        sandbox.files[runner.directory + "/cleanup.json"] = json.dumps(cleanup_receipt())
        errored = artifact(RunnerError(kind="fatal", message="worker setup failed"))
        sandbox.files[runner.directory + "/result.json"] = errored.model_copy(
            update={"response": None}
        ).model_dump_json()
        message = "worker setup failed"
    with pytest.raises(RuntimeError, match=message) as caught:
        await instance.responses(request(session_id="session"), NeMoGymResponseCreateParamsNonStreaming(input="task"))
    assert not isinstance(caught.value, HTTPException)
    await close(instance)


async def test_cancelled_request_stays_cancelled_even_when_session_is_closing(setup) -> None:
    instance, sandbox, _, _ = setup
    await instance.seed_agent_session(request(), seed(sandbox_access=access()))
    state = instance._require_agent_session("session")
    active = asyncio.Event()

    async def run(body):
        active.set()
        await asyncio.Event().wait()

    state.runner.run = run
    activation = asyncio.create_task(
        instance.responses(request(session_id="session"), NeMoGymResponseCreateParamsNonStreaming(input="task"))
    )
    await asyncio.wait_for(active.wait(), timeout=1)
    state.closing = True
    activation.cancel("caller cancelled")
    with pytest.raises(asyncio.CancelledError, match="caller cancelled"):
        await activation
    assert not state.execution.done()
    await close(instance)
