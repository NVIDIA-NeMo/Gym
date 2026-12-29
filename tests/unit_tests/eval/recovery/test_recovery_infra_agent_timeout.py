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
"""An agent timeout whose window held a recorded server-side fault is the evaluation's failure, not the model's.

The rows are mocked in the shapes collection saves: a failures-sidecar ``agent_timeout`` row (GDPVal-style) or a
Harbor graded zero in the results, each with its captured model calls under ``ng_model_call_capture.calls``.
"""

import json
import subprocess
import sys

import pytest

from nemo_gym.core.failure_kinds import AGENT_TIMEOUT_INFRASTRUCTURE, is_gate_derived
from nemo_gym.eval.recovery.decision import (
    IdentityState,
    RecoveryAction,
)
from nemo_gym.eval.recovery.evidence import (
    COLLECT_SCRIPT,
    CollectedEvidence,
)
from nemo_gym.eval.recovery.gate import failure_facts
from nemo_gym.eval.recovery.planner import decide_from_collected
from nemo_gym.eval.recovery.rows import decide_recovery
from nemo_gym.eval.recovery.trials import (
    fault_report,
    trial_faults,
)
from nemo_gym.rollouts.rollout_recovery import (
    is_answered_agent_deadline,
    is_infrastructure_agent_timeout,
    is_server_fault_call,
)
from tests.unit_tests.eval.recovery.test_eval_recovery_gate import OK_BUDGET, ident, inventory
from tests.unit_tests.eval.recovery.test_recovery_saved_generation import persist_producer_result, response


WINDOW_S = 600.0


def call(start: float, seconds: float, status: int | None = 200, **extra) -> dict:
    """One captured model call as the capture record saves it (payloads already stripped)."""
    return {
        "model_call_id": f"call-{start:g}",
        "started_at": 1000.0 + start,
        "completed_at": 1000.0 + start + seconds,
        "status_code": status,
        "latency_total_ms": seconds * 1000.0,
    } | extra


def answer() -> dict:
    message = {"id": "msg_draft", "type": "message", "role": "assistant", "status": "completed"}
    return response([message | {"content": [{"type": "output_text", "text": "draft", "annotations": []}]}])


def timeout_row(task: int, calls: list[dict], *, kept: bool = False, **extra) -> dict:
    row = ident(
        task,
        _ng_failure_class="agent_timeout",
        failure_kind="agent_timeout",
        _ng_failure_max_attempts=3,
        _ng_elapsed_s=WINDOW_S,
        ng_model_call_capture={"calls": calls},
        **extra,
    )
    if kept:
        row["response"] = answer()
    return row


def harbor_zero(task: int, calls: list[dict]) -> dict:
    """Harbor's graded outcome of an agent timeout: a result row in the pass-rate denominator."""
    return ident(
        task,
        reward=0.0,
        failure_kind="agent_timeout",
        evaluation_completed=True,
        mask_sample=False,
        response=answer(),
        ng_model_call_capture={"calls": calls},
    )


CLEAN = [call(0, 100), call(100, 400)]
LAST_503 = [call(0, 100), call(100, 30, 503, error_category="upstream_error")]
UPSTREAM_502 = [call(0, 100), call(100, 30, 200, upstream_status_code=502)]
# A 504 that the model server raised itself after its stream had opened with status 200.
LOCAL_504 = [call(0, 100), call(100, 30, 200, error_category="timeout", local_status_code=504)]
CONNECTION = [call(0, 100), call(100, 30, None, error_category="connection")]
PEER_DROP = [
    call(0, 100),
    call(
        100,
        30,
        None,
        error_category="exception",
        failure_report={"events": {"e": {"failure_kind": "transport_peer_drop", "http_status": None}}},
    ),
]
# A 5xx early in the window that a retry recovered: one second of a ten-minute window.
EARLY_RECOVERED = [call(0, 1, 503, error_category="upstream_error"), call(1, 500)]
# Faulted calls that took 200 of 600 seconds, though the agent's last call succeeded.
LONG_FAULTS = [call(0, 200, 500, error_category="upstream_error"), call(200, 300)]


@pytest.mark.parametrize(
    "calls,infra",
    [
        (CLEAN, False),
        (LAST_503, True),
        (UPSTREAM_502, True),
        (LOCAL_504, True),
        (CONNECTION, True),
        (PEER_DROP, True),
        (EARLY_RECOVERED, False),
        (LONG_FAULTS, True),
    ],
)
def test_the_predicate_reads_the_captured_calls_of_the_window(calls, infra) -> None:
    assert is_infrastructure_agent_timeout(timeout_row(0, calls)) is infra
    # Another kind is never reclassified, whatever its calls show.
    assert not is_infrastructure_agent_timeout(timeout_row(0, calls) | {"failure_kind": "agent_limit"})


@pytest.mark.parametrize(
    "excluded",
    [
        {"status_code": None, "error_category": "timeout"},
        {"status_code": None, "error_category": "cancelled"},
        {"status_code": 200, "error_category": "stream_truncated"},
        {"status_code": 429, "error_category": "rate_limit"},
        {"status_code": None, "failure_report": {"events": {"e": {"failure_kind": "transport_timeout"}}}},
    ],
)
def test_a_timeout_cancel_or_truncated_stream_is_no_server_fault(excluded) -> None:
    last = call(100, 30) | excluded
    assert not is_server_fault_call(last)
    assert not is_infrastructure_agent_timeout(timeout_row(0, [call(0, 100), last]))


def test_a_sandbox_or_tool_server_failure_event_in_the_row_is_infrastructure() -> None:
    events = {
        "t": {"event_id": "t", "boundary": "agent", "failure_kind": "agent_timeout", "cause_id": None},
        "s": {"event_id": "s", "boundary": "harness", "failure_kind": "provider_unavailable", "cause_id": None},
    }
    row = timeout_row(0, CLEAN, _ng_failure_id="t", _ng_failure_events=events)
    assert is_infrastructure_agent_timeout(row)
    tool = {
        "event_id": "s",
        "boundary": "resources_server",
        "operation": "tool",
        "failure_kind": "x",
        "http_status": 503,
    }
    assert is_infrastructure_agent_timeout(row | {"_ng_failure_events": events | {"s": tool}})
    # The model's own command exhausting the sandbox's memory, or a judge after the window, is no such fault.
    oom = events | {"s": events["s"] | {"failure_kind": "provider_oom_killed"}}
    assert not is_infrastructure_agent_timeout(row | {"_ng_failure_events": oom})
    judge = events | {"s": tool | {"operation": "verify"}}
    assert not is_infrastructure_agent_timeout(row | {"_ng_failure_events": judge})


def test_the_kind_is_gate_derived_and_evaluation_side() -> None:
    assert is_gate_derived(AGENT_TIMEOUT_INFRASTRUCTURE)


@pytest.mark.parametrize("calls", [LAST_503, CONNECTION, PEER_DROP, LONG_FAULTS])
def test_an_unanswered_timeout_with_server_faults_is_retried_as_infrastructure(calls) -> None:
    d = decide_recovery(materialized=inventory(1), results=[], failures=[timeout_row(0, calls)], budget=OK_BUDGET)
    assert d.counts == {IdentityState.RETRYABLE: 1} and d.action == RecoveryAction.RESUBMIT
    assert d.evidence[0].failure_kind == AGENT_TIMEOUT_INFRASTRUCTURE


@pytest.mark.parametrize("calls", [CLEAN, EARLY_RECOVERED])
def test_a_clean_answered_timeout_stays_the_models_final_result(calls) -> None:
    row = timeout_row(0, calls, kept=True)
    assert is_answered_agent_deadline(row)
    d = decide_recovery(materialized=inventory(1), results=[], failures=[row], budget=OK_BUDGET)
    assert d.counts == {IdentityState.MODEL_FINAL: 1} and d.action == RecoveryAction.NOOP
    assert d.evidence[0].failure_kind == "agent_timeout"
    # Unanswered, it keeps its kind (and the default retry), as before.
    d = decide_recovery(materialized=inventory(1), results=[], failures=[timeout_row(0, calls)], budget=OK_BUDGET)
    assert d.evidence[0].failure_kind == "agent_timeout"


def test_an_answered_timeout_with_server_faults_is_retryable_not_final() -> None:
    row = timeout_row(0, LAST_503, kept=True)
    assert not is_answered_agent_deadline(row)
    d = decide_recovery(materialized=inventory(1), results=[], failures=[row], budget=OK_BUDGET)
    assert d.counts == {IdentityState.RETRYABLE: 1} and d.action == RecoveryAction.RESUBMIT
    assert d.evidence[0].failure_kind == AGENT_TIMEOUT_INFRASTRUCTURE
    # Under the attempt cap only.
    capped = [timeout_row(0, LAST_503, kept=True, _line=i) for i in range(3)]
    d = decide_recovery(materialized=inventory(1), results=[], failures=capped, budget=OK_BUDGET)
    assert d.counts == {IdentityState.EXHAUSTED: 1}


def test_a_legacy_harbor_graded_zero_is_kept_and_its_server_faults_are_counted_evaluation_side() -> None:
    # Without a Store a resume cannot reopen a saved result: it stays scored, and the gate counts its fault.
    d = decide_recovery(
        materialized=inventory(2),
        results=[harbor_zero(0, LAST_503), harbor_zero(1, CLEAN)],
        failures=[],
        budget=OK_BUDGET,
    )
    assert d.counts == {IdentityState.SCORED: 2}
    collected = CollectedEvidence(
        materialized=inventory(2), results=[harbor_zero(0, LAST_503), harbor_zero(1, CLEAN)], failures=[]
    )
    kinds = trial_faults(d, collected)
    # The clean graded zero still counts its own agent_timeout once, as the model's (``_scored_fault``).
    assert kinds == {AGENT_TIMEOUT_INFRASTRUCTURE: 1, "agent_timeout": 1}
    report = fault_report(kinds, 2)
    assert report["evaluation"]["count"] == 1 and report["evaluation"]["server"] == 1
    assert report["model"]["count"] == 1 and report["model"]["kinds"] == {"agent_timeout": 1}
    facts = failure_facts(d, collected)
    assert facts["trial_failures"]["by_cause"]["timeout"] == {"count": 2, "rate": 1.0}


def test_the_collector_projects_the_failure_rows_calls_and_recovery_reclassifies_a_saved_run(tmp_path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "rollouts_materialized_inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inventory(3)))
    (artifacts / "rollouts.jsonl").write_text("")
    rows = [timeout_row(0, LAST_503, kept=True), timeout_row(1, CLEAN, kept=True), timeout_row(2, EARLY_RECOVERED)]
    (artifacts / "rollouts_failures.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    raw = subprocess.run(
        [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(tmp_path)], capture_output=True, text=True, check=True
    )
    assert "draft" not in raw.stdout
    collected = CollectedEvidence.model_validate_json(raw.stdout)
    projected = collected.failures[0]["_ng_collected_model_calls"]
    assert projected[-1] == {
        "status_code": 503,
        "upstream_status_code": None,
        "local_status_code": None,
        "error_category": "upstream_error",
        "failure_events": [],
        "started_at": 1100.0,
        "duration_ms": 30000.0,
    }
    d = decide_from_collected(collected, max_infra_retries=3, max_walltime_s=None, live_job=False)
    assert d.identities[IdentityState.RETRYABLE] == [(0, 0), (2, 0)]
    assert d.identities[IdentityState.MODEL_FINAL] == [(1, 0)]
    assert [e.failure_kind for e in d.evidence] == [AGENT_TIMEOUT_INFRASTRUCTURE, "agent_timeout", "agent_timeout"]
    assert d.action == RecoveryAction.RESUBMIT


def test_the_collector_projects_the_status_of_a_failure_that_the_model_server_raised(tmp_path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "rollouts_materialized_inputs.jsonl").write_text(json.dumps(inventory(1)[0]) + "\n")
    (artifacts / "rollouts.jsonl").write_text("")
    (artifacts / "rollouts_failures.jsonl").write_text(json.dumps(timeout_row(0, LOCAL_504, kept=True)) + "\n")
    raw = subprocess.run(
        [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(tmp_path)], capture_output=True, text=True, check=True
    )
    collected = CollectedEvidence.model_validate_json(raw.stdout)
    assert collected.failures[0]["_ng_collected_model_calls"][-1]["local_status_code"] == 504
    d = decide_from_collected(collected, max_infra_retries=3, max_walltime_s=None, live_job=False)
    assert [e.failure_kind for e in d.evidence] == [AGENT_TIMEOUT_INFRASTRUCTURE]


async def test_the_store_reruns_an_answered_timeout_with_server_faults(tmp_path, monkeypatch) -> None:
    result = {
        "_ng_failure_class": "agent_timeout",
        "failure_kind": "agent_timeout",
        "_ng_elapsed_s": WINDOW_S,
        "response": answer(),
        "ng_model_call_capture": {"calls": LAST_503},
    }
    decision, store, _ = await persist_producer_result(tmp_path, monkeypatch, result)
    assert len(store.pending()) == 1
    assert decision.counts == {IdentityState.RETRYABLE: 1} and decision.action == RecoveryAction.RESUBMIT
    assert decision.evidence[0].failure_kind == AGENT_TIMEOUT_INFRASTRUCTURE


@pytest.mark.parametrize("calls,reopened", [(LAST_503, True), (CLEAN, False)])
async def test_the_store_reopens_a_harbor_graded_zero_only_with_server_faults(
    tmp_path, monkeypatch, calls, reopened
) -> None:
    result = {
        "reward": 0.0,
        "failure_kind": "agent_timeout",
        "evaluation_completed": True,
        "mask_sample": False,
        "response": answer(),
        "ng_model_call_capture": {"calls": calls},
    }
    decision, store, _ = await persist_producer_result(tmp_path, monkeypatch, result)
    if reopened:
        # Not the model's result: out of the scored results, run again within the attempt cap.
        assert len(store.pending()) == 1 and store.selected("success") == []
        assert store.attempt_count(store.pending()[0]) == 1
        assert decision.counts == {IdentityState.RETRYABLE: 1} and decision.action == RecoveryAction.RESUBMIT
        assert decision.evidence[0].failure_kind == AGENT_TIMEOUT_INFRASTRUCTURE
    else:
        assert store.pending() == [] and len(store.selected("success")) == 1
        assert decision.counts == {IdentityState.SCORED: 1} and decision.action == RecoveryAction.NOOP


@pytest.mark.parametrize("stage,expected", [("agent", False), ("seed", True), ("verification", False), (None, False)])
def test_timeout_materiality_uses_shared_stage_class_for_sandbox_evidence(stage, expected):
    event = {"event_id": "oom", "boundary": "sandbox", "failure_kind": "provider_oom_killed", "stage": stage}
    row = timeout_row(0, CLEAN, _ng_failure_events={"oom": event})
    assert is_infrastructure_agent_timeout(row) is expected
    assert event["failure_kind"] == "provider_oom_killed"
    assert event["stage"] == stage


def test_unregistered_provider_prefix_is_not_infrastructure_evidence():
    event = {"event_id": "unknown", "boundary": "sandbox", "failure_kind": "provider_not_registered"}
    row = timeout_row(0, CLEAN, _ng_failure_events={"unknown": event})
    assert not is_infrastructure_agent_timeout(row)


def test_materiality_uses_configured_class_without_widening_timeout_eligibility():
    from nemo_gym.core.failure_kinds import FailureClassificationConfig

    config = FailureClassificationConfig(
        by_failure_kind={"model_server_error": "model", "model_policy_response_timeout": "evaluation"}
    )
    row = timeout_row(0, [call(0, 600, 503)])
    assert is_infrastructure_agent_timeout(row)
    assert not is_infrastructure_agent_timeout(row, classification=config)
    timeout = {"failure_kind": "model_policy_response_timeout", "stage": "agent"}
    assert not is_server_fault_call({"failure_events": [timeout]}, classification=config)


@pytest.mark.parametrize("action", ["count_as_zero", "fail"])
def test_applied_final_action_prevents_timeout_replay(action):
    row = timeout_row(0, [call(0, 600, 503)])
    row.update(failure_outcome_action=action, failure_outcome_attribution="evaluation")
    assert not is_infrastructure_agent_timeout(row)


# A 200 s call that a 503 slowed before its retry succeeded, then a clean call: a third of a 600 s window.
RETRIED_503 = [
    call(
        0,
        200,
        200,
        failure_report={
            "events": {
                "e": {"boundary": "model", "failure_kind": "model_request_error", "http_status": 503, "stage": "agent"}
            }
        },
    ),
    call(200, 100),
]


def harbor_deadline(task: int, calls: list[dict], *, reward: float = 0.0, **metadata) -> dict:
    """A graded Harbor result its agent's own deadline cut: a valid reward and no failure kind, and only the response
    (incomplete, no assistant text, ``stop_reason: wall_time``) tells the deadline ended the run."""
    answer = response([{"type": "reasoning", "id": "rs", "summary": []}])
    answer |= {"status": "incomplete", "metadata": {"stop_reason": "wall_time", **metadata}}
    return ident(
        task,
        reward=reward,
        evaluation_completed=True,
        mask_sample=False,
        _ng_result_type="harbor",
        _ng_elapsed_s=WINDOW_S,
        response=answer,
        ng_model_call_capture={"calls": calls},
    )


def test_the_stop_marker_is_the_agent_servers():
    from nemo_gym.agents.base_responses_api_agent import ROLLOUT_STOP_METADATA_KEY
    from nemo_gym.rollouts.rollout_recovery import ROLLOUT_STOP_MARKER

    assert ROLLOUT_STOP_MARKER == ROLLOUT_STOP_METADATA_KEY


@pytest.mark.parametrize(
    "calls,infra",
    [(RETRIED_503, True), (LONG_FAULTS, True), (LAST_503, True), (EARLY_RECOVERED, False), (CLEAN, False)],
)
@pytest.mark.parametrize("reward", [0.0, 1.0])
def test_a_graded_harbor_result_cut_at_its_deadline_reads_the_server_faults_of_its_window(calls, infra, reward):
    assert is_infrastructure_agent_timeout(harbor_deadline(0, calls, reward=reward)) is infra


@pytest.mark.parametrize(
    "change",
    [
        # An operator's rollout stop ends the run the same way, on purpose.
        lambda row: row["response"]["metadata"].update(ng_rollout_stop='{"reason":"budget"}'),
        lambda row: row["response"]["metadata"].update(stop_reason="terminated"),
        lambda row: row["response"].update(status="completed"),
        lambda row: row.update(_ng_result_type="single_agent_turn"),
        lambda row: row.update(mask_sample=True),
        lambda row: row.update(reward=None),
        lambda row: row.update(failure_kind="agent_limit"),
        lambda row: row.update(_ng_failure_id="missing"),
        lambda row: row.update(failure_outcome_action="count_as_zero", failure_outcome_attribution="evaluation"),
        # A multi-step episode's reward rolls up steps that each had their own time limit.
        lambda row: row.update(turn_reward_strategy="mean"),
        # An outcome naming more than the deadline is not the deadline alone.
        lambda row: row["response"].update(
            metadata={"ng_agent_outcome": '{"failure_kind":"agent_timeout","detail":"x"}'}
        ),
    ],
)
def test_only_an_unmasked_graded_harbor_result_the_agents_own_deadline_cut_is_read(change):
    row = harbor_deadline(0, RETRIED_503)
    change(row)
    assert not is_infrastructure_agent_timeout(row)


def test_a_deadline_reported_as_agent_outcome_reads_the_server_faults(tmp_path) -> None:
    # OpenCode, OpenClaw and Claude Code name their deadline in ``ng_agent_outcome``; an operator's stop is no deadline.
    row = harbor_deadline(0, RETRIED_503)
    row["response"]["metadata"] = {"ng_agent_outcome": '{"failure_kind":"agent_timeout"}'}
    stopped = json.loads(json.dumps(row)) | {"_ng_task_index": 1}
    stopped["response"]["metadata"]["ng_rollout_stop"] = '{"reason":"budget"}'
    assert [is_infrastructure_agent_timeout(r) for r in (row, stopped)] == [True, False]
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "rollouts_materialized_inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inventory(2)))
    (artifacts / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (row, stopped)))
    raw = subprocess.run(
        [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(tmp_path)], capture_output=True, text=True, check=True
    )
    collected = CollectedEvidence.model_validate_json(raw.stdout)
    assert [is_infrastructure_agent_timeout(r) for r in collected.results] == [True, False]


def test_a_run_without_a_store_counts_a_harbor_deadline_with_server_faults_once_as_infrastructure() -> None:
    results = [harbor_deadline(0, RETRIED_503), harbor_deadline(1, EARLY_RECOVERED, reward=1.0)]
    d = decide_recovery(materialized=inventory(2), results=results, failures=[], budget=OK_BUDGET)
    assert d.counts == {IdentityState.SCORED: 2} and d.action == RecoveryAction.NOOP
    kinds = trial_faults(d, CollectedEvidence(materialized=inventory(2), results=results, failures=[]))
    assert kinds[AGENT_TIMEOUT_INFRASTRUCTURE] == 1


def test_the_collector_keeps_the_deadline_and_result_type_of_a_harbor_row_without_a_trajectory(tmp_path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "rollouts_materialized_inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inventory(3)))
    stopped = harbor_deadline(1, RETRIED_503, ng_rollout_stop='{"reason":"budget"}')
    rows = [harbor_deadline(0, RETRIED_503, secret="kept on the host"), stopped, harbor_deadline(2, EARLY_RECOVERED)]
    (artifacts / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    raw = subprocess.run(
        [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(tmp_path)], capture_output=True, text=True, check=True
    )
    assert "kept on the host" not in raw.stdout and "budget" not in raw.stdout
    collected = CollectedEvidence.model_validate_json(raw.stdout)
    deadline, stop, early = collected.results
    assert deadline["_ng_result_type"] == "harbor" and "ng_trial_observations" not in deadline
    assert deadline["response"]["metadata"] == {"stop_reason": "wall_time"}
    # An operator's stop leaves no deadline in the projection.
    assert "metadata" not in stop["response"]
    assert [is_infrastructure_agent_timeout(row) for row in (deadline, stop, early)] == [True, False, False]
    d = decide_from_collected(collected, max_infra_retries=3, max_walltime_s=None, live_job=False)
    assert d.counts == {IdentityState.SCORED: 3}
    assert trial_faults(d, collected)[AGENT_TIMEOUT_INFRASTRUCTURE] == 1


@pytest.mark.parametrize("calls,reopened", [(RETRIED_503, True), (CLEAN, False)])
async def test_the_store_reopens_a_harbor_deadline_only_with_server_faults(tmp_path, monkeypatch, calls, reopened):
    # Collection stamps the row's type and its own elapsed time (a fraction of a second here, so the early-retry case
    # of a 600 s window is read above, from saved rows).
    result = {k: v for k, v in harbor_deadline(0, calls).items() if not k.startswith("_ng_")}
    decision, store, collected = await persist_producer_result(
        tmp_path, monkeypatch, result, environment_type="harbor"
    )
    [projected] = collected.results
    assert projected["_ng_result_type"] == "harbor" and projected["response"]["metadata"] == {
        "stop_reason": "wall_time"
    }
    if reopened:
        assert len(store.pending()) == 1 and store.selected("success") == []
        assert store.attempt_count(store.pending()[0]) == 1
        assert decision.counts == {IdentityState.RETRYABLE: 1} and decision.action == RecoveryAction.RESUBMIT
        assert decision.evidence[0].failure_kind == AGENT_TIMEOUT_INFRASTRUCTURE
    else:
        assert store.pending() == [] and len(store.selected("success")) == 1
        assert decision.counts == {IdentityState.SCORED: 1} and decision.action == RecoveryAction.NOOP


@pytest.mark.parametrize("exclude_none", [True, False])
@pytest.mark.parametrize("stopped", [False, True])
async def test_the_store_and_the_collector_read_an_agent_timeout_outcome_with_or_without_its_status_code(
    tmp_path, monkeypatch, exclude_none, stopped
):
    from nemo_gym.agents.agent_outcome import AgentOutcome

    # A harness may serialize the outcome with its unset status_code ("status_code": null) or without it.
    outcome = AgentOutcome(failure_kind="agent_timeout").model_dump_json(exclude_none=exclude_none)
    assert ('"status_code":null' in outcome) is not exclude_none
    result = {k: v for k, v in harbor_deadline(0, RETRIED_503).items() if not k.startswith("_ng_")}
    result["response"]["metadata"] = {"ng_agent_outcome": outcome}
    if stopped:
        result["response"]["metadata"]["ng_rollout_stop"] = '{"reason":"budget"}'
    decision, store, collected = await persist_producer_result(
        tmp_path, monkeypatch, result, environment_type="harbor"
    )
    [projected] = collected.results
    if stopped:
        # An operator's stop leaves no deadline in the projection, and the row stays graded.
        assert projected["response"]["metadata"] == {"ng_agent_outcome": None}
        assert store.pending() == [] and len(store.selected("success")) == 1
        assert decision.counts == {IdentityState.SCORED: 1} and decision.action == RecoveryAction.NOOP
    else:
        assert projected["response"]["metadata"] == {"ng_agent_outcome": '{"failure_kind": "agent_timeout"}'}
        assert len(store.pending()) == 1 and store.attempt_count(store.pending()[0]) == 1
        assert decision.counts == {IdentityState.RETRYABLE: 1} and decision.action == RecoveryAction.RESUBMIT
        assert decision.evidence[0].failure_kind == AGENT_TIMEOUT_INFRASTRUCTURE


@pytest.mark.parametrize(("strategy", "reward"), [("mean", 0.5), ("final", 0.0)])
async def test_the_store_keeps_a_multi_step_harbor_episode_graded_when_its_last_step_hit_its_deadline(
    tmp_path, monkeypatch, strategy, reward
):
    # An earlier step recovered from a 503; the last step then ran out of its own time limit with no fault of its own.
    # The roll-up stays the episode's score: its model calls span every step, not the last step's window. The
    # single-turn control is the RETRIED_503 case of the store test above, which resubmits.
    result = {k: v for k, v in harbor_deadline(0, RETRIED_503, reward=reward).items() if not k.startswith("_ng_")}
    result["turn_reward_strategy"] = strategy
    decision, store, collected = await persist_producer_result(
        tmp_path, monkeypatch, result, environment_type="harbor"
    )
    [projected] = collected.results
    assert projected["turn_reward_strategy"] == strategy
    assert store.pending() == [] and len(store.selected("success")) == 1
    assert decision.counts == {IdentityState.SCORED: 1} and decision.action == RecoveryAction.NOOP


def _collect(tmp_path, rows: list[dict]) -> CollectedEvidence:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "rollouts_materialized_inputs.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in inventory(len(rows)))
    )
    (artifacts / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    raw = subprocess.run(
        [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(tmp_path)], capture_output=True, text=True, check=True
    )
    return CollectedEvidence.model_validate_json(raw.stdout)


@pytest.mark.parametrize(
    ("limit", "counted"),
    [
        # The agent's own 600 s: the same faults count however long the verifier ran after the deadline.
        ("600.0", [True, True, True]),
        (600, [True, True, True]),
        # A row whose harness echoed no time limit, or no usable one, reads the episode's elapsed time as before.
        (None, [True, True, False]),
        ("nan", [True, True, False]),
        ("0", [True, True, False]),
        (True, [True, True, False]),
        ("ten minutes", [True, True, False]),
    ],
)
def test_a_harbor_deadline_reads_its_faults_against_the_agents_own_time_limit(tmp_path, limit, counted) -> None:
    # The same 200 s faulted call and clean last call each time; only the verification after the deadline grows.
    metadata = {} if limit is None else {"agent_timeout_sec": limit}
    rows = [
        harbor_deadline(task, RETRIED_503, **metadata) | {"_ng_elapsed_s": elapsed}
        for task, elapsed in enumerate((600.0, 800.0, 900.0))
    ]
    assert [is_infrastructure_agent_timeout(row) for row in rows] == counted
    collected = _collect(tmp_path, rows)
    assert [is_infrastructure_agent_timeout(row) for row in collected.results] == counted
    # Only a usable time limit leaves the host, as a number.
    assert {json.dumps(row["response"]["metadata"]) for row in collected.results} == {
        json.dumps({"stop_reason": "wall_time", **({"agent_timeout_sec": 600.0} if all(counted) else {})})
    }
    d = decide_from_collected(collected, max_infra_retries=3, max_walltime_s=None, live_job=False)
    assert trial_faults(d, collected)[AGENT_TIMEOUT_INFRASTRUCTURE] == sum(counted)


def test_the_collector_keeps_the_time_limit_beside_a_deadline_reported_as_agent_outcome(tmp_path) -> None:
    row = harbor_deadline(0, RETRIED_503) | {"_ng_elapsed_s": 900.0}
    row["response"]["metadata"] = {"ng_agent_outcome": '{"failure_kind":"agent_timeout"}', "agent_timeout_sec": "600"}
    # Without a deadline in the response, the time limit is not exported.
    plain = json.loads(json.dumps(row)) | {"_ng_task_index": 1}
    plain["response"]["metadata"] = {"agent_timeout_sec": "600"}
    deadline, other = _collect(tmp_path, [row, plain]).results
    assert deadline["response"]["metadata"] == {
        "ng_agent_outcome": '{"failure_kind": "agent_timeout"}',
        "agent_timeout_sec": 600.0,
    }
    assert "metadata" not in other["response"]
    assert is_infrastructure_agent_timeout(deadline)
