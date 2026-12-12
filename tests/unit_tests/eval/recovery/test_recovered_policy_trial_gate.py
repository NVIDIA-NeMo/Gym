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
"""The trial gate's treatment of recovered policy requests and of rollouts that ended on a failed policy request.

A policy request retried inside one completed operation (a timeout, then an answer) is a recovered attempt, not a
trial failure, when each failed attempt joins that operation. A scored row whose rollout ended on a failed policy
request and was scored zero is a settled trial failure, counted once in the trial family.
"""

from copy import deepcopy
from pathlib import Path

import pytest

from nemo_gym.eval.recovery.evidence import CollectedEvidence
from nemo_gym.eval.recovery.gate import (
    gate_summary_from_collected,
    trial_health,
    trial_verdict,
)
from nemo_gym.eval.recovery.planner import decide_from_collected
from nemo_gym.eval.recovery.trials import final_zero_trials
from nemo_gym.trajectory.trajectory_record import grading_result_binding


FIXTURE = Path(__file__).parent / "fixtures/cpu-grading-mcqa-healthy.json"
RECOVERED = {
    "observed_attempt_errors": 1,
    "observed_failed_operations": 1,
    "recovered_attempt_errors": 1,
    "recovered_operations": 1,
    "operations_without_terminal_observation": 0,
}


def _collected() -> CollectedEvidence:
    return CollectedEvidence.model_validate_json(FIXTURE.read_text())


def _policy_call(collected: CollectedEvidence) -> dict:
    [call] = collected.results[0]["ng_trial_observations"]["model_calls"]
    return call


def _recover_one_attempt(collected: CollectedEvidence, *, http_status: int | None = None) -> dict:
    """The policy request failed once (a timeout, or an HTTP error) and its retry answered in the same operation."""
    meta = _policy_call(collected)["response_metadata"]
    [operation] = meta["model_operations"]
    op = operation["operation_id"]
    if http_status is None:
        operation["transport_failures"] = 1
        attempt = f"{op}-transport-1"
    else:
        operation["http_attempts"], operation["final_attempt_id"] = 2, f"{op}-2"
        attempt = f"{op}-1"
    event = {
        "event_id": "attempt-failure-1",
        "boundary": "model",
        "operation": "model_request",
        "operation_id": op,
        "attempt_id": attempt,
        "cause_id": None,
        "failure_kind": "model_request_error",
        "http_status": http_status,
    }
    meta["failure_report"]["events"] = {event["event_id"]: event}
    saved = {k: v for k, v in event.items() if k != "cause_id"} | {"failure_reason": "timed out waiting"}
    collected.results[0]["_ng_failure_events"] = {event["event_id"]: saved}
    collected.quality["observed_upstream_recovery"] = dict(RECOVERED)
    return event


def _decide(collected: CollectedEvidence):
    return decide_from_collected(collected, max_infra_retries=1, max_walltime_s=None, live_job=False)


def test_the_unchanged_fixture_passes_the_trial_gate():
    collected = _collected()
    assert trial_health(_decide(collected), collected)[0] is True


@pytest.mark.parametrize("http_status", [None, 503])
def test_a_policy_attempt_retried_and_completed_in_the_same_operation_is_no_trial_failure(http_status):
    collected = _collected()
    _recover_one_attempt(collected, http_status=http_status)
    decision = _decide(collected)
    passed, reason = trial_health(decision, collected)
    assert passed is True, reason
    assert reason.startswith("trial: evaluation-side faults: 0 of 1 (0.00%) is below 2%; model faults: 0 of 1")
    assert "1 failed policy attempt(s) were retried and completed in the same operation" in reason
    task = gate_summary_from_collected(decision, collected, max_unhealthy_fraction=None)
    assert not [e for e in task["errors"] if "health" in e], task["errors"]
    assert any(
        w.startswith("health gate within the bounded failure policy: trial: evaluation-side faults: 0 of 1")
        for w in task["warnings"]
    )


def _counted_twice(collected, event):
    collected.quality["observed_upstream_recovery"]["recovered_attempt_errors"] = 2


def _foreign_operation(collected, event):
    event["operation_id"] = "another-operation"


def _unrecorded_attempt(collected, event):
    _policy_call(collected)["response_metadata"]["model_operations"][0]["transport_failures"] = 0


def _the_answer_is_the_failed_attempt(collected, event):
    event["attempt_id"] = _policy_call(collected)["response_metadata"]["model_operations"][0]["final_attempt_id"]


def _another_kind(collected, event):
    event["failure_kind"] = "model_context_limit"


def _the_row_saved_another_event(collected, event):
    collected.results[0]["_ng_failure_events"][event["event_id"]]["operation_id"] = "another-operation"


def _the_answer_failed(collected, event):
    _policy_call(collected)["response_metadata"]["model_operations"][0]["outcome"] = "failed"


@pytest.mark.parametrize(
    "break_join",
    [
        _counted_twice,
        _foreign_operation,
        _unrecorded_attempt,
        _the_answer_is_the_failed_attempt,
        _another_kind,
        _the_row_saved_another_event,
        _the_answer_failed,
    ],
)
def test_a_recovery_that_does_not_join_one_completed_policy_operation_stays_unknown(break_join):
    collected = _collected()
    event = _recover_one_attempt(collected)
    break_join(collected, event)
    passed, reason = trial_health(_decide(collected), collected)
    assert passed is None, reason
    assert "recovered attempts not joined" in reason


def _end_on_a_failed_request(collected: CollectedEvidence, *, reward: float = 0.0, recorded: bool = True) -> None:
    """The only policy request failed (HTTP 400) and the rollout ended there; the verifier scored the row."""
    meta = _policy_call(collected)["response_metadata"]
    [operation] = meta["model_operations"]
    operation["outcome"], operation["failure_id"] = "failed", "request-failure-1"
    meta["response_status"], meta["error_category"] = "incomplete", "context_length_exceeded"
    event = {
        "event_id": "request-failure-1",
        "boundary": "model",
        "operation": "model_request",
        "operation_id": operation["operation_id"],
        "attempt_id": operation["final_attempt_id"],
        "cause_id": None,
        "failure_kind": "model_request_error",
        "http_status": 400,
    }
    meta["failure_report"]["events"] = {event["event_id"]: event} if recorded else {}
    collected.results[0]["reward"] = reward
    collected.quality["observed_upstream_recovery"] = {
        "observed_attempt_errors": 1,
        "observed_failed_operations": 1,
        "recovered_attempt_errors": 0,
        "recovered_operations": 0,
        "operations_without_terminal_observation": 0,
    }


def test_a_rollout_that_ended_on_a_failed_policy_request_and_scored_zero_is_a_settled_trial_failure():
    collected = _collected()
    _end_on_a_failed_request(collected)
    decision = _decide(collected)
    assert decision.counts == {"scored": 1}  # the decision and the score are unchanged
    assert final_zero_trials(decision, collected) == {(0, 0): "model_context_limit"}
    passed, reason = trial_health(decision, collected)
    # A policy request the server refused at the context limit is the model's fault: counted and named, never a health
    # failure.
    assert passed is True
    assert reason.startswith(
        "trial: evaluation-side faults: 0 of 1 (0.00%) is below 2%; model faults: 1 of 1 (100.00%) "
        "(model_context_limit 1); exact count:"
    )
    task = gate_summary_from_collected(decision, collected, max_unhealthy_fraction=None)
    assert not any(e.startswith("response/trial health") for e in task["errors"]), task["errors"]
    assert task["failures"]["trial_failures"]["by_cause"]["context_limit"] == {"count": 1, "rate": 1.0}
    assert task["failures"]["trial_failures"]["by_cause"]["request"] == {"count": 0, "rate": 0.0}
    events = _policy_call(collected)["response_metadata"]["failure_report"]["events"]
    events["request-failure-1"]["failure_kind"] = "model_transport_error"
    passed, reason = trial_health(_decide(collected), collected)
    assert passed is False and "(server 1: model_transport_error 1)" in reason


def test_a_failed_last_request_without_its_event_is_not_counted():
    collected = _collected()
    _end_on_a_failed_request(collected, recorded=False)
    decision = _decide(collected)
    assert final_zero_trials(decision, collected) == {}
    passed, reason = trial_health(decision, collected)
    assert passed is None
    assert "known failures are a lower bound: evaluation-side faults: 0 of 1" in reason


def test_a_graded_row_that_ended_on_the_models_own_failed_request_is_a_model_result():
    # The verifier graded the state the model reached before its own context limit ended the rollout: a model result
    # at any reward, not a final zero and not an unaccounted failure.
    collected = _collected()
    _end_on_a_failed_request(collected, reward=1.0)
    decision = _decide(collected)
    assert final_zero_trials(decision, collected) == {}
    passed, reason = trial_health(decision, collected)
    assert passed is True, reason


def _graded_after_context_limit_refusals(*, namespace: str = "context") -> CollectedEvidence:
    collected = _collected()
    answered = deepcopy(_policy_call(collected))
    answered["started_at"] = 0.0
    _end_on_a_failed_request(collected, reward=1.0)
    row = collected.results[0]
    observed = row["ng_trial_observations"]
    [terminal] = observed["model_calls"]
    [invocation] = observed["invocations"]
    [verifier] = observed["verifier_invocations"]
    verifier["grading_operations"] = None
    verifier["grading_record"] = {
        "verifier": "mcqa",
        "verdict": "scored",
        "score": row["reward"],
        "result_binding_sha256": row["_ng_collected_grading_binding"],
    }
    policy = terminal["response_metadata"]["model_ref"]
    row["ng_policy_model_server"] = policy["name"]
    row["_ng_failure_events"] = {}
    calls = [deepcopy(terminal), deepcopy(terminal), terminal]
    references = list(invocation["model_calls"])
    for index, call in enumerate(calls, start=1):
        call_id = f"{namespace}-call-{index}"
        operation_id = f"{namespace}-request-{index}"
        attempt_id = f"{operation_id}-1"
        event_id = f"{namespace}-refusal-{index}"
        call.update(model_call_id=call_id, started_at=float(index), output_items=[])
        meta = call["response_metadata"]
        meta.update(status_code=400, upstream_status_code=400, response_id=None, response_status=None)
        [operation] = meta["model_operations"]
        operation.update(operation_id=operation_id, final_attempt_id=attempt_id, failure_id=event_id)
        [event] = meta["failure_report"]["events"].values()
        event.update(event_id=event_id, operation_id=operation_id, attempt_id=attempt_id, stage=None)
        meta["failure_report"].update(failure_id=event_id, events={event_id: event})
        row["_ng_failure_events"][event_id] = dict(event)
        references.append({"model_call_id": call_id, "response_id": meta["response_id"], "model_ref": policy})
    observed["model_calls"] = [answered, *calls]
    invocation.update(status="failed", error_type="ClientResponseError", model_calls=references)
    collected.quality["observed_upstream_recovery"].update(observed_attempt_errors=3, observed_failed_operations=3)
    return collected


def test_a_positive_grade_after_several_context_limit_refusals_has_exact_health():
    collected = _graded_after_context_limit_refusals()
    decision = _decide(collected)
    passed, reason, report = trial_verdict(decision, collected)
    assert passed is True, reason
    assert report["exact"] is True
    assert report["evaluation"]["count"] == 0
    assert decision.counts == {"scored": 1}
    assert final_zero_trials(decision, collected) == {}


def _two_graded_trials_after_context_limit_refusals() -> CollectedEvidence:
    collected = _graded_after_context_limit_refusals()
    second = _graded_after_context_limit_refusals(namespace="second-context")
    [row] = second.results
    row.update(_ng_task_index=1, _line=1)
    row["response"]["id"] = "second-answer"
    row["_ng_collected_grading_binding"] = grading_result_binding(row)
    observed = row["ng_trial_observations"]
    observed.update(task_id="1", rollout_id="1-0")
    [verifier] = observed["verifier_invocations"]
    verifier["invocation_id"] = "second-verifier"
    verifier["grading_record"]["result_binding_sha256"] = row["_ng_collected_grading_binding"]
    answered = observed["model_calls"][0]
    answered["model_call_id"] = "second-answered-call"
    meta = answered["response_metadata"]
    meta["response_id"] = row["response"]["id"]
    [operation] = meta["model_operations"]
    operation.update(operation_id="second-answered-operation", final_attempt_id="second-answered-attempt")
    observed["invocations"][0]["model_calls"][0]["response_id"] = meta["response_id"]
    [turn] = observed["turns"]
    turn.update(task_id=observed["task_id"], rollout_id=observed["rollout_id"])
    turn["model_calls"][0]["response_id"] = meta["response_id"]
    collected.materialized.append(second.materialized[0] | {"_ng_task_index": 1, "_ng_collected_task_id": "1"})
    collected.results.append(row)
    collected.quality["observed_upstream_recovery"].update(observed_attempt_errors=6, observed_failed_operations=6)
    return collected


@pytest.mark.parametrize("reused_id", [None, "call", "operation", "attempt", "event"])
def test_context_limit_refusals_must_use_distinct_ids_across_trials(reused_id: str | None):
    collected = _two_graded_trials_after_context_limit_refusals()
    first, second = [row["ng_trial_observations"]["model_calls"][1] for row in collected.results]
    first_meta, second_meta = first["response_metadata"], second["response_metadata"]
    [first_operation], [second_operation] = first_meta["model_operations"], second_meta["model_operations"]
    row = collected.results[1]
    report = second_meta["failure_report"]
    [(event_id, event)] = report["events"].items()
    saved = row["_ng_failure_events"]
    if reused_id == "call":
        [invocation] = row["ng_trial_observations"]["invocations"]
        second["model_call_id"] = invocation["model_calls"][1]["model_call_id"] = first["model_call_id"]
    elif reused_id == "operation":
        shared_operation_id = first_operation["operation_id"]
        second_operation["operation_id"] = event["operation_id"] = saved[event_id]["operation_id"] = (
            shared_operation_id
        )
    elif reused_id == "attempt":
        shared_attempt_id = first_operation["final_attempt_id"]
        second_operation["final_attempt_id"] = event["attempt_id"] = saved[event_id]["attempt_id"] = shared_attempt_id
    elif reused_id == "event":
        shared_event_id = first_operation["failure_id"]
        second_operation["failure_id"] = report["failure_id"] = event["event_id"] = shared_event_id
        report["events"] = {shared_event_id: event}
        saved.pop(event_id)
        saved[shared_event_id] = dict(event)

    decision = _decide(collected)
    assert decision.counts == {"scored": 2}
    passed, reason, health = trial_verdict(decision, collected)
    distinct_ids = reused_id is None
    assert passed is (True if distinct_ids else None), reason
    assert health["exact"] is distinct_ids
    assert health["evaluation"]["count"] == 0


@pytest.mark.parametrize("collision", ["captured_event", "failed_operation"])
def test_context_limit_evidence_cannot_cover_an_earlier_call_with_the_same_failure_id(collision):
    collected = _graded_after_context_limit_refusals()
    observed = collected.results[0]["ng_trial_observations"]
    answered, first_refusal, *_ = observed["model_calls"]
    [(event_id, event)] = first_refusal["response_metadata"]["failure_report"]["events"].items()
    # Each collision adds either an event or a failed operation to the observed counters.
    if collision == "captured_event":
        answered["response_metadata"]["failure_report"]["events"] = {
            event_id: event
            | {"operation_id": "server-error-request", "attempt_id": "server-error-attempt", "http_status": 503}
        }
        collected.quality["observed_upstream_recovery"]["observed_attempt_errors"] = 4
    else:
        failed = deepcopy(first_refusal)
        failed.update(model_call_id="server-error-call", started_at=0.5)
        meta = failed["response_metadata"]
        meta.update(status_code=503, upstream_status_code=503, error_category=None)
        [operation] = meta["model_operations"]
        operation.update(
            operation_id="server-error-request", final_attempt_id="server-error-attempt", failure_id=event_id
        )
        meta["failure_report"]["events"] = {}
        observed["model_calls"].insert(1, failed)
        observed["invocations"][0]["model_calls"].insert(
            1, {"model_call_id": failed["model_call_id"], "response_id": None, "model_ref": meta["model_ref"]}
        )
        collected.quality["observed_upstream_recovery"]["observed_failed_operations"] = 4

    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert report["status"] == "UNVERIFIED"
    assert report["exact"] is False


@pytest.mark.parametrize("shared_response_id", [None, "shared-response"])
def test_one_reference_without_a_call_id_cannot_bind_two_context_limit_refusals(shared_response_id):
    collected = _graded_after_context_limit_refusals()
    observed = collected.results[0]["ng_trial_observations"]
    first, second, terminal = [call["response_metadata"] for call in observed["model_calls"][1:]]
    first["response_id"] = second["response_id"] = shared_response_id
    terminal["response_id"] = "terminal-response"
    [invocation] = observed["invocations"]
    refs = invocation["model_calls"]
    refs[-1]["response_id"] = terminal["response_id"]
    refs[1:3] = [{"model_call_id": None, "response_id": shared_response_id, "model_ref": terminal["model_ref"]}]

    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert report["status"] == "UNVERIFIED"
    assert report["exact"] is False


@pytest.mark.parametrize(
    "defect",
    [
        "ordinary_http_400",
        "missing_upstream_status",
        "foreign_model",
        "missing_saved_event",
        "mismatched_event",
        "mismatched_attempt",
        "mismatched_grade",
    ],
)
def test_a_context_limit_does_not_explain_unbound_failures_or_grading(defect: str):
    collected = _graded_after_context_limit_refusals()
    row = collected.results[0]
    observed = row["ng_trial_observations"]
    meta = observed["model_calls"][1]["response_metadata"]
    [(event_id, event)] = meta["failure_report"]["events"].items()
    saved = row["_ng_failure_events"]
    if defect == "ordinary_http_400":
        meta["error_category"] = None
    elif defect == "missing_upstream_status":
        meta["upstream_status_code"] = None
    elif defect == "foreign_model":
        model_ref = meta["model_ref"] | {"name": "other-model"}
        meta["model_ref"] = model_ref
        observed["invocations"][0]["model_calls"][1]["model_ref"] = model_ref
    elif defect == "missing_saved_event":
        del saved[event_id]
    elif defect == "mismatched_event":
        saved[event_id]["operation_id"] = "other-request"
    elif defect == "mismatched_attempt":
        event["attempt_id"] = saved[event_id]["attempt_id"] = "other-attempt"
    else:
        observed["verifier_invocations"][0]["grading_record"]["result_binding_sha256"] = "0" * 64
    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert report["status"] == "UNVERIFIED"
    assert report["exact"] is False


def test_a_graded_row_that_ended_on_an_evaluation_side_failed_request_stays_unverified():
    collected = _collected()
    _end_on_a_failed_request(collected, reward=1.0)
    events = _policy_call(collected)["response_metadata"]["failure_report"]["events"]
    events["request-failure-1"]["failure_kind"] = "model_transport_error"
    passed, reason = trial_health(_decide(collected), collected)
    assert passed is None
    assert "known failures are a lower bound" in reason


@pytest.mark.parametrize(
    "attribution,expected", [("model", True), ("evaluation", False), ("unknown", None), (None, True)]
)
@pytest.mark.parametrize("own_status", [None, 503])
def test_saved_zero_kind_wins_over_last_request_503(attribution, expected, own_status):
    collected = _collected()
    _end_on_a_failed_request(collected)
    meta = _policy_call(collected)["response_metadata"]
    meta["error_category"] = "upstream_error"
    meta["failure_report"]["events"]["request-failure-1"]["http_status"] = 503
    row = collected.results[0]
    row.update(
        failure_kind="provider_oom_killed",
        failure_outcome_action="count_as_zero",
        failure_outcome_attribution=attribution,
        evaluation_completed=False,
        mask_sample=False,
        _ng_failure_stage="agent",
        _ng_failure_http_status=own_status,
    )
    collected = CollectedEvidence.model_validate_json(collected.model_dump_json())
    decision = _decide(collected)
    assert decision.counts == {"scored": 1}
    assert final_zero_trials(decision, collected) == {(0, 0): "provider_oom_killed"}
    passed, reason, report = trial_verdict(decision, collected)
    assert passed is expected, reason
    category = attribution or "model"
    assert report[category]["kinds"] == {"provider_oom_killed": 1}
    assert sum(report[key]["count"] for key in ("model", "evaluation", "unknown")) == 1


@pytest.mark.parametrize(
    "decision_fields",
    [
        {},
        {"failure_outcome_action": "retry"},
        {"failure_outcome_action": "count_as_zero", "failure_kind": "unregistered"},
    ],
)
def test_last_request_503_inference_remains_without_valid_saved_zero_kind(decision_fields):
    collected = _collected()
    _end_on_a_failed_request(collected)
    meta = _policy_call(collected)["response_metadata"]
    meta["error_category"] = "upstream_error"
    meta["failure_report"]["events"]["request-failure-1"]["http_status"] = 503
    collected.results[0].update({"failure_kind": "provider_oom_killed"} | decision_fields)
    decision = _decide(collected)
    assert final_zero_trials(decision, collected) == {(0, 0): "model_server_error"}
    passed, reason, report = trial_verdict(decision, collected)
    assert passed is False, reason
    assert report["evaluation"]["kinds"] == {"model_server_error": 1}
