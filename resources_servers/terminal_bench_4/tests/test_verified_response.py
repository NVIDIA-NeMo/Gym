# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from nemo_gym.core import (
    HARNESS_TERMINATION_UNCONFIRMED,
    PROVIDER_OOM_KILLED,
    PROVIDER_UNAVAILABLE,
    FailureBoundary,
    FailureReportRow,
    NeMoGymResponse,
    NeMoGymResponseCreateParamsNonStreaming,
    NgFailureEvent,
    is_policy_counted_zero,
    report_for_current_request,
)
from nemo_gym.sandbox import SandboxHandle, create_provider
from resources_servers.terminal_bench_4 import lifecycle
from resources_servers.terminal_bench_4.app import TerminalBench4ResourcesServer
from resources_servers.terminal_bench_4.models import AgentTermination, SandboxedVerifyRequest, SandboxedVerifyResponse
from resources_servers.terminal_bench_4.tests.test_resource_limits import (
    CONTAINER_EXIT_CLEANUP,
    LIFECYCLE_OOM_REPORT,
    MEMORY_LIMIT_CLEANUP,
    STORAGE_EVICTION_CLEANUP,
)


def _verified(tmp_path, result, termination, diagnostics=(), *, legacy=True, harness_metadata=None):
    session = SimpleNamespace(
        result=result,
        termination=termination,
        diagnostics=list(diagnostics),
        verify_body=SandboxedVerifyRequest(
            responses_create_params=NeMoGymResponseCreateParamsNonStreaming(input="hi"),
            response=NeMoGymResponse(
                id="resp-1",
                created_at=0,
                model="model",
                object="response",
                output=[],
                parallel_tool_calls=False,
                tool_choice="auto",
                tools=[],
            ),
            session_id="session-1",
            termination=termination,
        ),
        request=SimpleNamespace(task_name="task-1"),
        directory=tmp_path,
    )
    if not legacy:
        session.resources_request = SimpleNamespace(resources_session_id="resource-1")
    return TerminalBench4ResourcesServer._verified_response(None, session, harness_metadata or {}).model_dump()


def test_a_missing_reward_carries_the_exception_type(tmp_path):
    verified = _verified(
        tmp_path,
        {"exception_info": {"exception_type": "SandboxTimeoutException"}},
        AgentTermination(reason="completed"),
    )

    assert verified["mask_sample"] is True
    assert verified["failure_reason"] == "SandboxTimeoutException"
    assert "_ng_failure_class" not in verified


def _diagnostic(subphase, exception_type):
    return {"phase": "verifying", "subphase": subphase, "exception_type": exception_type, "exception_message": "x"}


@pytest.mark.parametrize(
    "exception_type",
    ["VerifierTimeoutError", "RewardFileNotFoundError", "RewardFileEmptyError", "VerifierOutputParseError"],
)
@pytest.mark.parametrize(
    "agent_exit,reason",
    [
        (None, "completed"),
        ("AgentTimeoutError", "timeout"),
        ("NonZeroAgentExitCodeError", "nonzero_exit"),
        (None, "cancelled"),
    ],
)
def test_a_verifier_outcome_terminal_bench_never_retries_scores_zero(tmp_path, exception_type, agent_exit, reason):
    """Terminal-Bench counts these as 0 without a retry, so the task stays in the pass-rate denominator. An agent
    exit recorded first does not hide the verifier's outcome."""
    first = agent_exit or exception_type
    diagnostics = [_diagnostic("quiesce", agent_exit)] if agent_exit else []
    diagnostics.append(_diagnostic("verifier_execution", exception_type))
    verified = _verified(
        tmp_path,
        {"exception_info": {"exception_type": first}},
        AgentTermination(reason=reason),
        diagnostics,
    )

    timed_out = exception_type == "VerifierTimeoutError"
    assert (
        verified["reward"],
        verified["partial_credit"],
        verified["evaluation_completed"],
        verified["mask_sample"],
    ) == (0.0, 0.0, timed_out, False)
    assert (verified["failure_kind"], verified["failure_reason"]) == (
        (None, None) if timed_out else ("verifier_error", exception_type)
    )
    assert is_policy_counted_zero(verified) is timed_out
    assert verified["verifier_diagnostics"] == diagnostics
    assert verified["infrastructure_error"] is None
    assert "_ng_failure_class" not in verified and "_ng_failure_type" not in verified


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    "exception_type",
    ["VerifierTimeoutError", "RewardFileNotFoundError", "RewardFileEmptyError", "VerifierOutputParseError"],
)
def test_an_agent_infrastructure_failure_stays_one_whatever_its_verifier_did(tmp_path, exception_type, legacy):
    """Harbor decides a retry from the trial's first exception, here the agent's infrastructure failure."""
    verified = _verified(
        tmp_path,
        {"exception_info": {"exception_type": "AgentInfrastructureError"}},
        AgentTermination(reason="infrastructure_error", detail="model provider unavailable"),
        [_diagnostic(None, "AgentInfrastructureError"), _diagnostic("verifier_execution", exception_type)],
        legacy=legacy,
    )

    assert verified["evaluation_completed"] is False
    assert verified["mask_sample"] is not legacy
    if legacy:
        assert verified["_ng_failure_class"] == "infrastructure_error"
        assert verified["_ng_failure_type"] == "AgentInfrastructureError"
    assert verified["infrastructure_error"] == "AgentInfrastructureError"
    assert verified["failure_kind"] == "infrastructure_error"


@pytest.mark.parametrize("subphase", ["verifier_setup", "quiesce", None])
def test_a_timeout_outside_verifier_execution_is_not_a_completed_zero(tmp_path, subphase):
    verified = _verified(
        tmp_path,
        {"exception_info": {"exception_type": "VerifierTimeoutError"}},
        AgentTermination(reason="completed"),
        [_diagnostic(subphase, "VerifierTimeoutError")],
        legacy=False,
    )
    assert verified["evaluation_completed"] is False
    assert verified["mask_sample"] is True
    assert verified["failure_kind"] == "verifier_error"


def test_a_native_verifier_timeout_keeps_diagnostics_without_selecting_a_failure(tmp_path):
    diagnostics = [_diagnostic("verifier_execution", "VerifierTimeoutError")]
    metadata = _cleanup_failure_metadata("cleanup observation after a task timeout")
    metadata.pop(FailureReportRow.FAILURE_ID)
    verified = _verified(
        tmp_path, {}, AgentTermination(reason="completed"), diagnostics, legacy=False, harness_metadata=metadata
    )
    assert verified["evaluation_completed"] is True
    assert verified["mask_sample"] is False
    assert verified["failure_kind"] is None
    assert verified["failure_reason"] is None
    assert FailureReportRow.FAILURE_ID not in verified
    assert verified[FailureReportRow.EVENTS] == metadata[FailureReportRow.EVENTS]
    assert verified["verifier_diagnostics"] == diagnostics


@pytest.mark.parametrize("legacy", [False, True])
def test_a_selected_harness_failure_survives_an_overwritten_agent_timeout(tmp_path, legacy):
    metadata = _cleanup_failure_metadata("process cleanup failed")
    verified = _verified(
        tmp_path,
        {"exception_info": {"exception_type": "AgentTimeoutError"}},
        AgentTermination(reason="timeout", detail="process cleanup failed"),
        [_diagnostic("verifier_execution", "VerifierTimeoutError")],
        legacy=legacy,
        harness_metadata=metadata,
    )
    assert verified["evaluation_completed"] is False
    assert verified["failure_kind"] == HARNESS_TERMINATION_UNCONFIRMED
    assert verified["failure_reason"] == "process cleanup failed"
    assert verified[FailureReportRow.FAILURE_ID] == metadata[FailureReportRow.FAILURE_ID]
    assert verified[FailureReportRow.EVENTS] == metadata[FailureReportRow.EVENTS]
    assert verified["mask_sample"] is not legacy
    if legacy:
        assert verified["_ng_failure_class"] == "infrastructure_error"


def test_a_sidecar_setup_failure_has_a_kind_recovery_can_retry(tmp_path):
    """A task environment that failed to start (here a Compose service) is routed to the failures sidecar; without a
    kind, recovery stops the run instead of retrying the rollout."""
    verified = _verified(
        tmp_path,
        {"exception_info": {"exception_type": "RuntimeError"}},
        AgentTermination(
            reason="infrastructure_error", detail="RuntimeError: Compose service 'loadgen' unhealthy: exit status 1"
        ),
    )

    assert verified["_ng_failure_class"] == "infrastructure_error"
    assert verified["mask_sample"] is False
    assert verified["failure_kind"] == "infrastructure_error"


@pytest.mark.parametrize("exception_type", ["TimeoutError", "RuntimeError", "VerifierStatusUnknownError"])
def test_a_verifier_that_failed_on_infrastructure_is_not_scored(tmp_path, exception_type):
    """What run_verifier raises when a provider call times out within its budget (TimeoutError) or the sandbox
    reports no command outcome (RuntimeError)."""
    verified = _verified(
        tmp_path,
        {"exception_info": {"exception_type": exception_type}},
        AgentTermination(reason="completed"),
        [_diagnostic("verifier_execution", exception_type)],
    )

    assert verified["mask_sample"] is True
    assert verified["failure_reason"] == exception_type
    assert "_ng_failure_class" not in verified
    assert verified["failure_kind"] == "verifier_error"


def test_a_verifier_that_did_not_start_stays_an_infrastructure_failure(tmp_path):
    verified = _verified(
        tmp_path,
        {"exception_info": {"exception_type": "VerifierStartTimeoutError"}},
        AgentTermination(reason="completed"),
        [_diagnostic("verifier_setup", "VerifierStartTimeoutError")],
    )

    assert verified["mask_sample"] is True
    assert verified["failure_reason"] == "VerifierStartTimeoutError"
    assert "_ng_failure_class" not in verified
    assert verified["failure_kind"] == "verifier_error"


def test_a_missing_reward_without_exception_info_names_the_missing_reward(tmp_path):
    verified = _verified(tmp_path, {}, AgentTermination(reason="completed"))

    assert verified["mask_sample"] is True
    assert verified["failure_reason"] == "MissingOfficialReward"


def test_a_free_text_infrastructure_detail_is_not_a_type(tmp_path):
    verified = _verified(
        tmp_path,
        {"verifier_result": {"rewards": {"reward": 0.0}}},
        AgentTermination(reason="infrastructure_error", detail="sandbox 10.0.0.7 went away after 3 retries"),
    )

    assert verified["_ng_failure_class"] == "infrastructure_error"
    assert verified["failure_reason"] == "sandbox 10.0.0.7 went away after 3 retries"
    assert "_ng_failure_type" not in verified


def test_a_masked_agent_infrastructure_failure_without_a_typed_kind_is_infrastructure_error(tmp_path):
    verified = _verified(
        tmp_path,
        {"exception_info": {"exception_type": "AgentInfrastructureError"}},
        AgentTermination(reason="infrastructure_error", detail="model provider unavailable"),
        legacy=False,
    )

    assert verified["mask_sample"] is True
    assert verified["failure_kind"] == "infrastructure_error"


def test_a_typed_termination_kind_wins_over_the_fallback(tmp_path):
    verified = _verified(
        tmp_path,
        {"exception_info": {"exception_type": "AgentInfrastructureError"}},
        AgentTermination(
            reason="infrastructure_error", detail="rejected", failure_kind="provider_credentials_rejected"
        ),
        legacy=False,
    )

    assert verified["mask_sample"] is True
    assert verified["failure_kind"] == "provider_credentials_rejected"


def test_a_missing_reward_on_a_masked_result_is_a_verifier_error(tmp_path):
    verified = _verified(tmp_path, {}, AgentTermination(reason="completed"), legacy=False)

    assert verified["mask_sample"] is True
    assert verified["failure_kind"] == "verifier_error"


def test_a_scored_trial_carries_no_failure(tmp_path):
    verified = _verified(
        tmp_path, {"verifier_result": {"rewards": {"reward": 1.0}}}, AgentTermination(reason="completed")
    )

    assert "_ng_failure_class" not in verified
    assert "_ng_failure_type" not in verified


def test_test_counts_survive_rollout_serialization_and_replay_with_zero_reward(tmp_path):
    counts = {"num_tests_passed": 95, "num_tests_total": 96, "num_tests_failed": 1, "num_tests_skipped": 0}
    verified = _verified(
        tmp_path,
        {"verifier_result": {"rewards": {"reward": 0.0}, **counts}},
        AgentTermination(reason="completed"),
    )
    replayed = SandboxedVerifyResponse.model_validate_json(
        SandboxedVerifyResponse.model_validate(verified).model_dump_json()
    ).model_dump()
    assert {key: replayed[key] for key in counts} == counts
    assert replayed["reward"] == 0.0
    assert replayed["evaluation_completed"] is True
    assert replayed["infrastructure_error"] is None


def test_historical_trial_without_test_report_has_null_counts(tmp_path):
    verified = _verified(
        tmp_path, {"verifier_result": {"rewards": {"reward": 1.0}}}, AgentTermination(reason="completed")
    )
    for key in ("num_tests_passed", "num_tests_total", "num_tests_failed", "num_tests_skipped"):
        assert verified[key] is None
    assert verified["reward"] == 1.0
    assert verified["evaluation_completed"] is True


def _counts(passed, total, skipped=0):
    return {
        "num_tests_passed": passed,
        "num_tests_total": total,
        "num_tests_failed": total - passed - skipped,
        "num_tests_skipped": skipped,
    }


@pytest.mark.parametrize(
    "verifier_result,partial_credit",
    [
        ({"rewards": {"reward": 0.0}, **_counts(3, 4)}, 0.75),
        ({"rewards": {"reward": 1.0}, **_counts(5, 5)}, 1.0),
        # pytest exits 0 with skipped tests; an official pass keeps full credit.
        ({"rewards": {"reward": 1.0}, **_counts(4, 5, skipped=1)}, 1.0),
        # Without usable counts the official reward is the finest signal.
        ({"rewards": {"reward": 1.0}}, 1.0),
        ({"rewards": {"reward": 0.0}}, 0.0),
        ({"rewards": {"reward": 0.0}, **_counts(0, 0)}, 0.0),
        # No official reward: the evaluation did not complete, and like the reward it scores 0.
        ({"num_tests_passed": 2, "num_tests_total": 2}, 0.0),
        (None, 0.0),
    ],
)
def test_partial_credit_is_the_passed_fraction_floored_at_the_official_reward(
    tmp_path, verifier_result, partial_credit
):
    result = {} if verifier_result is None else {"verifier_result": verifier_result}
    verified = _verified(tmp_path, result, AgentTermination(reason="completed"))
    assert verified["partial_credit"] == partial_credit
    assert verified["reward"] == (verifier_result or {}).get("rewards", {}).get("reward", 0.0)


async def test_a_killed_agent_scores_zero_without_its_verifier(tmp_path, monkeypatch):
    """A self-kill and a per-process OOM kill cannot be told apart once the agent is dead. Either ends the attempt,
    which counts as a zero in the pass-rate denominator rather than as an infrastructure failure."""
    for step in ("download_dir", "collect", "run_verifier", "cleanup"):
        monkeypatch.setattr(lifecycle, step, AsyncMock())
    termination = AgentTermination(reason="killed", exit_code=9, detail="mini-SWE command exited 9: ")
    environment = SimpleNamespace(main=object(), closed=False, quiesce_agent=AsyncMock(), stop=AsyncMock())
    session = SimpleNamespace(
        termination=termination,
        environment=environment,
        result={},
        diagnostics=[],
        phase="verifying",
        subphase=None,
        persist=lambda: None,
    )

    await lifecycle.finalize_session(session, grade=True)

    environment.quiesce_agent.assert_not_awaited()
    lifecycle.collect.assert_not_awaited()
    lifecycle.run_verifier.assert_not_awaited()
    lifecycle.cleanup.assert_awaited_once_with(session)
    assert session.result["verifier_result"] == {"rewards": {"reward": 0.0}, "source": "agent_killed"}
    assert session.result["exception_info"]["exception_type"] == "NonZeroAgentExitCodeError"
    verified = _verified(tmp_path, session.result, termination, session.diagnostics)
    assert (verified["reward"], verified["evaluation_completed"]) == (0.0, True)
    assert verified["infrastructure_error"] is None and verified["failure_reason"] is None
    assert "_ng_failure_class" not in verified


def _cleanup_failure_metadata(error):
    """The harness metadata mini-SWE returns when its process cleanup failed: the cleanup event, selected."""
    failure = NgFailureEvent(
        boundary=FailureBoundary.HARNESS,
        failure_kind=HARNESS_TERMINATION_UNCONFIRMED,
        failure_reason="mini-SWE harness termination was not confirmed",
        operation="harness.terminate",
    )
    failure.__cause__ = RuntimeError(error)
    return {"harness_version": "test", **FailureReportRow.fields(report_for_current_request(failure))}


@pytest.mark.parametrize(
    "detail",
    [STORAGE_EVICTION_CLEANUP, MEMORY_LIMIT_CLEANUP, CONTAINER_EXIT_CLEANUP],
    ids=["storage", "memory", "exit_143"],
)
async def test_a_resource_limit_found_by_process_cleanup_scores_zero_without_its_verifier(
    tmp_path, monkeypatch, detail
):
    """The agent's failed cleanup reports the sandbox's own resource limit: a graded zero, with the
    cleanup kept as an unselected observation. Without that limit evidence (exit 143) it stays the row's failure."""
    for step in ("download_dir", "collect", "run_verifier", "cleanup"):
        monkeypatch.setattr(lifecycle, step, AsyncMock())
    termination = AgentTermination(reason="infrastructure_error", detail=detail)
    # The sandbox is gone, so quiescing it fails with the provider's report of the loss.
    lost = RuntimeError(detail.removeprefix("Process cleanup failed: "))
    environment = SimpleNamespace(
        main=object(), closed=False, quiesce_agent=AsyncMock(side_effect=lost), stop=AsyncMock()
    )
    session = SimpleNamespace(
        termination=termination,
        environment=environment,
        result={},
        diagnostics=[],
        phase="verifying",
        subphase=None,
        persist=lambda: None,
        session_id="session-1",
    )
    metadata = _cleanup_failure_metadata(detail)

    await lifecycle.finalize_session(session, grade=True)
    verified = _verified(tmp_path, session.result, termination, session.diagnostics, harness_metadata=metadata)

    lifecycle.run_verifier.assert_not_awaited()
    lifecycle.collect.assert_not_awaited()
    lifecycle.cleanup.assert_awaited_once_with(session)
    assert "verifier" not in session.result
    # The harness's cleanup event stays on the row either way.
    assert verified[FailureReportRow.EVENTS] == metadata[FailureReportRow.EVENTS]
    assert verified["termination"] == termination.model_dump()
    if detail == CONTAINER_EXIT_CLEANUP:
        environment.quiesce_agent.assert_awaited_once()
        assert "verifier_result" not in session.result and verified["sandbox_resource_limit"] is None
        assert (verified["evaluation_completed"], verified["_ng_failure_class"]) == (False, "infrastructure_error")
        assert verified[FailureReportRow.FAILURE_ID] == metadata[FailureReportRow.FAILURE_ID]
        assert verified["failure_kind"] == HARNESS_TERMINATION_UNCONFIRMED
        return
    environment.quiesce_agent.assert_not_awaited()
    assert session.result["verifier_result"] == {"rewards": {"reward": 0.0}, "source": "sandbox_resource_limit"}
    assert verified["sandbox_resource_limit"] == {
        "resource": "memory" if detail == MEMORY_LIMIT_CLEANUP else "storage",
        "detail": detail,
    }
    assert (verified["reward"], verified["partial_credit"], verified["evaluation_completed"]) == (0.0, 0.0, True)
    assert verified["infrastructure_error"] is None and verified["failure_reason"] is None
    assert verified["failure_kind"] is None and verified["mask_sample"] is False
    assert "_ng_failure_class" not in verified and FailureReportRow.FAILURE_ID not in verified
    assert verified["num_tests_total"] is None


@pytest.mark.parametrize("case", ["current", "historical", "init", "sidecar", "wrong-id"])
async def test_cleanup_grading_preserves_provider_oom_confirmation(tmp_path, monkeypatch, case):
    """Only the provider's confirmed current-container OOM can turn failed cleanup into a grade."""
    report = LIFECYCLE_OOM_REPORT
    if case == "historical":
        report = "Last termination: " + report
    elif case == "init":
        report = report.replace("container sandbox", "init container sandbox")
    elif case == "sidecar":
        report = report.replace("container sandbox", "container egress")
    info = SimpleNamespace(
        id="another-sandbox" if case == "wrong-id" else "sandbox",
        status=SimpleNamespace(state="Failed", reason="FAILED", message=report),
    )
    raw = SimpleNamespace(
        commands=SimpleNamespace(run=AsyncMock(side_effect=ConnectionError("exec daemon unavailable"))),
        get_info=AsyncMock(return_value=info),
    )
    provider = create_provider({"opensandbox": {"operations": {"background_exec": False, "retries": 0}}})
    with pytest.raises(NgFailureEvent) as caught:
        await provider.exec(SandboxHandle("sandbox", "opensandbox", raw), "stop agent", timeout_s=30)
    confirmed = case == "current"
    assert caught.value.failure_kind == (PROVIDER_OOM_KILLED if confirmed else PROVIDER_UNAVAILABLE)
    raw.commands.run.assert_awaited_once()
    raw.get_info.assert_awaited_once()

    for step in ("download_dir", "collect", "run_verifier", "cleanup"):
        monkeypatch.setattr(lifecycle, step, AsyncMock())
    detail = f"Process cleanup failed: {caught.value}"
    termination = AgentTermination(reason="infrastructure_error", detail=detail)
    session = SimpleNamespace(
        termination=termination,
        environment=SimpleNamespace(
            main=object(), closed=False, quiesce_agent=AsyncMock(side_effect=caught.value), stop=AsyncMock()
        ),
        result={},
        diagnostics=[],
        phase="verifying",
        subphase=None,
        persist=lambda: None,
        session_id="session-1",
    )
    metadata = _cleanup_failure_metadata(detail)
    await lifecycle.finalize_session(session, grade=True)
    verified = _verified(
        tmp_path, session.result, termination, session.diagnostics, legacy=False, harness_metadata=metadata
    )
    assert verified["reward"] == 0.0
    assert verified["evaluation_completed"] is confirmed
    assert verified["mask_sample"] is not confirmed
    assert verified["failure_kind"] == (None if confirmed else HARNESS_TERMINATION_UNCONFIRMED)
    assert (FailureReportRow.FAILURE_ID not in verified) is confirmed
    assert verified[FailureReportRow.EVENTS] == metadata[FailureReportRow.EVENTS]
    assert (verified["sandbox_resource_limit"] is not None) is confirmed
    lifecycle.run_verifier.assert_not_awaited()
    lifecycle.cleanup.assert_awaited_once_with(session)


@pytest.mark.parametrize("status", [401, 403])
async def test_rejected_sandbox_credentials_at_setup_are_typed_and_reported_as_the_rows_kind(
    tmp_path, monkeypatch, status
):
    import asyncio

    from opensandbox.exceptions import SandboxApiException

    async def refuse(session, loader):
        raise SandboxApiException("Create sandbox failed: credentials are invalid", status_code=status)

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(lifecycle, "prepare_session", refuse)
    monkeypatch.setattr(lifecycle, "exception", lambda *args, **kwargs: None)
    monkeypatch.setattr(lifecycle, "cleanup", nothing)
    session = SimpleNamespace(
        session_id="session-1", started=asyncio.Event(), request=SimpleNamespace(capture_rollout_id=None)
    )

    await TerminalBench4ResourcesServer._prepare_session(SimpleNamespace(_loader=None), session)

    assert session.termination.reason == "infrastructure_error"
    assert session.termination.failure_kind == "provider_credentials_rejected"
    verified = _verified(tmp_path, {"exception_info": {"exception_type": "SandboxApiException"}}, session.termination)
    assert verified["failure_kind"] == "provider_credentials_rejected"


async def test_a_refused_sandbox_request_at_setup_is_typed_and_reported_as_the_rows_kind(tmp_path, monkeypatch):
    import asyncio

    from nemo_gym.sandbox import sandbox_failure

    async def refuse(session, loader):
        raise sandbox_failure(
            operation="create", failure_kind="provider_request_rejected", reason="no egress allow list"
        )

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(lifecycle, "prepare_session", refuse)
    monkeypatch.setattr(lifecycle, "exception", lambda *args, **kwargs: None)
    monkeypatch.setattr(lifecycle, "cleanup", nothing)
    session = SimpleNamespace(
        session_id="session-1", started=asyncio.Event(), request=SimpleNamespace(capture_rollout_id=None)
    )

    await TerminalBench4ResourcesServer._prepare_session(SimpleNamespace(_loader=None), session)

    assert session.termination.reason == "infrastructure_error"
    assert session.termination.failure_kind == "provider_request_rejected"
    verified = _verified(tmp_path, {"exception_info": {"exception_type": "NgFailureEvent"}}, session.termination)
    assert verified["failure_kind"] == "provider_request_rejected"


@pytest.mark.parametrize("status", [429, 500, None])
async def test_other_sandbox_setup_failures_keep_no_kind(monkeypatch, status):
    import asyncio

    from opensandbox.exceptions import SandboxApiException

    async def fail(session, loader):
        raise SandboxApiException("Create sandbox failed", status_code=status)

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(lifecycle, "prepare_session", fail)
    monkeypatch.setattr(lifecycle, "exception", lambda *args, **kwargs: None)
    monkeypatch.setattr(lifecycle, "cleanup", nothing)
    session = SimpleNamespace(
        session_id="session-1", started=asyncio.Event(), request=SimpleNamespace(capture_rollout_id=None)
    )

    await TerminalBench4ResourcesServer._prepare_session(SimpleNamespace(_loader=None), session)

    assert session.termination.reason == "infrastructure_error"
    assert session.termination.failure_kind is None


@pytest.mark.parametrize(
    "exception_type,detail",
    [
        ("RuntimeError", "RuntimeError: Compose service 'loadgen' unhealthy: exit status 1"),
        ("AgentInfrastructureError", "opencode harness termination was not confirmed"),
    ],
)
def test_an_agent_infrastructure_failure_reports_its_detail_as_the_reason(tmp_path, exception_type, detail):
    """The exception type still classifies the failure; the reason carries what happened, so a caller that sees only
    the reason (an in-process caller's TaskFailure) can find the cause."""
    verified = _verified(
        tmp_path,
        {"exception_info": {"exception_type": exception_type}},
        AgentTermination(reason="infrastructure_error", detail=detail),
        legacy=False,
    )

    assert verified["infrastructure_error"] == exception_type
    assert verified["failure_reason"] == detail
    assert verified["failure_kind"] == "infrastructure_error"


def test_an_agent_infrastructure_failure_reason_is_bounded(tmp_path):
    verified = _verified(
        tmp_path,
        {"exception_info": {"exception_type": "RuntimeError"}},
        AgentTermination(reason="infrastructure_error", detail="RuntimeError: " + "x" * 5000),
        legacy=False,
    )

    assert len(verified["failure_reason"]) == 2000
    assert verified["failure_reason"].startswith("RuntimeError: x")


def test_an_agent_infrastructure_failure_without_a_detail_keeps_the_type_as_the_reason(tmp_path):
    verified = _verified(
        tmp_path,
        {"exception_info": {"exception_type": "RuntimeError"}},
        AgentTermination(reason="infrastructure_error"),
        legacy=False,
    )

    assert verified["failure_reason"] == "RuntimeError"


def test_verifier_evidence_fields_round_trip_and_omit_when_absent(tmp_path):
    without = _verified(
        tmp_path,
        {"verifier_result": {"rewards": {"reward": 1.0}}},
        AgentTermination(reason="completed"),
    )
    assert "test_output" not in without
    assert "test_results" not in without

    with_evidence = _verified(
        tmp_path,
        {
            "verifier_result": {
                "rewards": {"reward": 0.0},
                "test_output": "FAILED test_x\n",
                "test_results": [{"name": "test_x", "status": "failed", "message": "bad"}],
            }
        },
        AgentTermination(reason="completed"),
    )
    assert with_evidence["test_output"] == "FAILED test_x\n"
    assert with_evidence["test_results"] == [{"name": "test_x", "status": "failed", "message": "bad"}]
