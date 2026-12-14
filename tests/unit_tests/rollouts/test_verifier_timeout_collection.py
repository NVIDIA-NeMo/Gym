# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collection preserves verifier timeout evidence and applies the rollout retry budget."""

import asyncio
import json

import pytest

from environment_servers.single_agent_turn_legacy.app import SingleAgentTurnLegacyEnvironmentServer
from nemo_gym.core.failure_kinds import VERIFIER_TIMEOUT
from nemo_gym.core.failure_records import VerifierTimeoutDetails
from nemo_gym.core.failure_transport import FailureReportRow, RequestFailureLog
from nemo_gym.core.outcome_policy import StageOutcomePolicyConfig
from nemo_gym.core.typed_exceptions import NgFailureEvent, failure_report_for
from nemo_gym.rollouts.health.timeouts import read_rollout_timing, summarize_timeouts
from nemo_gym.rollouts.rollout_collection import _episode_record
from nemo_gym.rollouts.rollout_health import run_health_checks
from nemo_gym.rollouts.rollout_recovery import RunManifest
from nemo_gym.rollouts.rollout_store import RolloutStore
from tests.helpers.single_agent_turn import _agent_response, _environment_server, _request, _Response


async def test_replayable_verification_retries_the_same_answer_and_keeps_the_first_timeout(monkeypatch):
    environment, client = _environment_server()
    environment.config.verifier_retries = 1
    environment.config.verifier_timeout_seconds = 0.01
    client.responses[0].headers["x-ng-checkpoint-verify"] = "replay"
    original_post = type(client).post
    bodies = []

    async def post(self, server_name, url_path, **kwargs):
        if url_path == "/verify":
            bodies.append(kwargs["json"])
            if len(bodies) == 1:
                await asyncio.sleep(10)
        return await original_post(self, server_name, url_path, **kwargs)

    monkeypatch.setattr(type(client), "post", post)
    with RequestFailureLog.capture() as log:
        episode = await environment.run_request(_request())
    assert len(bodies) == 2 and bodies[0]["response"] == bodies[1]["response"]
    assert episode.result.reward == 1 and episode.failure is None
    [origin] = [e for e in log.report.events.values() if e.is_verifier_timeout]
    assert origin.failure_kind == "verifier_timeout"
    assert episode.failure_report.failure_id is None
    row = _episode_record(episode.model_dump(mode="json"))
    assert origin.event_id in row["_ng_failure_events"]
    summary = summarize_timeouts([read_rollout_timing(row)])
    assert (summary.observed_events, summary.timed_out) == (1, 0)


async def test_counted_resources_timeout_reaches_collection_as_a_grade():
    environment, client = _environment_server()
    environment.config.outcome_policy = StageOutcomePolicyConfig(
        by_stage={"verification": {"by_failure_kind": {VERIFIER_TIMEOUT: "count_as_zero"}}}
    )
    timeout = NgFailureEvent(
        boundary="resources_server",
        stage="verification",
        operation="verify",
        failure_kind=VERIFIER_TIMEOUT,
        failure_reason="tests exceeded the limit",
    )
    report = failure_report_for(timeout)
    client.responses[4] = _Response(
        json.loads(client.responses[4].body)
        | {
            "reward": 0,
            "mask_sample": True,
            "evaluation_completed": False,
            "failure_kind": VERIFIER_TIMEOUT,
            "failure_outcome_action": "retry",
            "failure_outcome_attribution": "model",
            "_ng_failure_class": VERIFIER_TIMEOUT,
            "_ng_failure_stage": "verification",
            "_ng_failure_terminal": False,
            **FailureReportRow.fields(report),
            "failure_report": report.model_dump(mode="json"),
        }
    )
    episode = await environment.run_request(_request())
    row = _episode_record(episode.model_dump(mode="json"))
    assert row["reward"] == 0 and not row["mask_sample"] and row["evaluation_completed"]
    assert (row["failure_outcome_action"], row["failure_outcome_attribution"]) == ("count_as_zero", "evaluation")
    assert row["_ng_failure_id"] == timeout.event_id
    assert "_ng_failure_class" not in row


@pytest.mark.parametrize("final_action", ["success", "count_as_zero", "fail", "retry", "dependency_error"])
async def test_replayed_verify_keeps_invocation_evidence_and_respects_settled_outcomes(final_action):
    environment, client = _environment_server()
    client.responses[0].headers["x-ng-checkpoint-verify"] = "replay"
    base = json.loads(client.responses[4].body)

    def verify_reply(invocation_id, action):
        invocation = {
            "invocation_id": invocation_id,
            "status": "incomplete",
            "failure_kind": VERIFIER_TIMEOUT,
            "sandbox_observations": [{"role": "verifier", "sandbox_id": invocation_id, "outcome": "timeout"}],
        }
        if action == "success":
            return {**base, "ng_verifier_invocations": [{"invocation_id": invocation_id, "status": "completed"}]}
        timeout = NgFailureEvent(
            boundary="resources_server",
            stage="verification",
            operation="verify",
            operation_id=invocation_id,
            failure_kind=VERIFIER_TIMEOUT,
            failure_reason="limit expired",
        )
        return {
            **base,
            "reward": 0.0,
            "mask_sample": action != "count_as_zero",
            "evaluation_completed": action == "count_as_zero",
            "failure_kind": VERIFIER_TIMEOUT,
            "failure_outcome_action": action,
            "failure_outcome_attribution": "model",
            "failure_report": failure_report_for(timeout).model_dump(mode="json"),
            "ng_verifier_invocations": [invocation],
        }

    first = verify_reply("verify-first", "retry")
    client.responses[4] = _Response(first)
    if final_action == "dependency_error":
        client.responses.insert(5, RuntimeError("verifier unavailable"))
    else:
        last = verify_reply("verify-second", final_action)
        if final_action == "retry":
            # A verifier may repeat earlier evidence in its response.
            last["ng_verifier_invocations"] += first["ng_verifier_invocations"]
        client.responses.insert(5, _Response(last))

    episode = await environment.run_request(_request())
    row = _episode_record(episode.model_dump(mode="json"))
    invocations = row["ng_verifier_invocations"]
    ids = [invocation["invocation_id"] for invocation in invocations]
    assert ids == (["verify-first"] if final_action == "dependency_error" else ["verify-first", "verify-second"])
    assert invocations[0]["sandbox_observations"][0]["sandbox_id"] == "verify-first"
    if final_action == "success":
        assert row["reward"] == 1.0 and episode.failure is None
    elif final_action == "count_as_zero":
        assert row["reward"] == 0.0 and not row["mask_sample"] and row["evaluation_completed"]
        assert row["failure_outcome_attribution"] == "model" and episode.failure is None
    elif final_action == "fail":
        assert episode.failure.terminal and row["failure_outcome_action"] == "fail"
        assert row["failure_outcome_attribution"] == "model"
    elif final_action == "retry":
        assert not episode.failure.terminal and row["failure_outcome_action"] == "retry"
    else:
        assert episode.failure.stage == "verification"


async def test_exhausted_verification_reaches_the_rollout_budget_and_health(tmp_path):
    environment, client = _environment_server()
    kind = "verifier_timeout"
    event = NgFailureEvent(
        boundary="resources_server",
        stage="verification",
        operation="verify",
        failure_kind=kind,
        failure_reason="deadline",
        details=VerifierTimeoutDetails(limit="verifier_timeout_s", enforcer="deepswe"),
    )
    report = failure_report_for(event)
    client.responses[4] = _Response(
        {
            "responses_create_params": {"input": "task"},
            "response": _agent_response().model_dump(mode="json"),
            "reward": 0.0,
            "mask_sample": True,
            "evaluation_completed": False,
            "failure_kind": kind,
            "failure_report": report.model_dump(mode="json"),
        }
    )
    episode = await environment.run_request(_request())
    assert episode.failure.stage == "verification" and episode.failure.terminal is False
    legacy = SingleAgentTurnLegacyEnvironmentServer(config=environment.config, server_client=client)._legacy_result(
        episode
    )
    assert legacy["_ng_failure_class"] == episode.failure.failure_kind == kind
    assert event.event_id in legacy["_ng_failure_events"]
    identity = {"_ng_task_index": 0, "_ng_rollout_index": 0}
    source = tmp_path / "source.jsonl"
    source.write_text("{}\n")
    output = tmp_path / "rollouts.jsonl"
    manifest = RunManifest.create(source, [identity], {}, {}).model_copy(update={"max_rollout_attempts": 2})
    with RolloutStore.start_or_resume(output, lambda: ([identity], manifest), resume=False) as store:
        for attempt in range(2):
            [row] = store.pending(2)
            store.record_dispatch(row)
            store.record_outcome(row | legacy)
            health = run_health_checks(output, workers=1)
            assert health.summary["run"]["stats"]["timeouts"]["timed_out"] == 1
            if attempt == 0:
                assert health.rollouts == []
            else:
                assert store.pending(2) == []
                [digest] = health.rollouts
                assert digest.verdict == "unhealthy"
                assert [f.check for f in digest.findings] == ["rollout_verifier_timeout_exhausted"]
                assert digest.unobserved == []
                run = health.summary["run"]
                assert run["verdicts"]["unhealthy"] == 1
                assert run["artifacts"]["scored"] == run["artifacts"]["records"] == 0
                assert run["stats"]["responses"]["rollouts"] == 0
                assert run["artifacts"]["coverage"]["record_unreadable"]["evaluated"] == 0
                ignored = run_health_checks(output, workers=1, ignored_checks=["rollout_verifier_timeout_exhausted"])
                assert ignored.rollouts == []
