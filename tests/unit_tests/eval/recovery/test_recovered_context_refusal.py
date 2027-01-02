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
"""A mid-run context-length refusal the agent recovered from is accounted for when a later policy call succeeds (#7860).

When an agent harness (for example ``opencode_agent`` on Harbor) hits an HTTP 4xx ``context_length_exceeded``
refusal mid-run, compacts its context, succeeds on later policy model calls, and finishes with a recorded grading
verdict, the recovered refusal is accounted for at any reward. A refusal the rollout ended on, a non-context error,
a non-policy refusal, or a refusal with colliding or inconsistent records stays counted or unverified.
"""

from copy import deepcopy

import pytest

from nemo_gym.core.failure_kinds import FailureClassificationConfig
from nemo_gym.eval.recovery.evidence import CollectedEvidence
from nemo_gym.eval.recovery.gate import trial_verdict
from nemo_gym.eval.recovery.trials import _observed_trial_operations, final_zero_trials
from nemo_gym.trajectory.trajectory_record import grading_result_binding
from tests.unit_tests.eval.recovery.test_harbor_verifier_record_coverage import HARBOR, _harbor_run
from tests.unit_tests.eval.recovery.test_recovered_policy_trial_gate import _collected, _decide, _policy_call


def _completed_policy_call(
    *,
    call_id: str,
    op_id: str,
    response_id: str,
    started_at: float,
    model_name: str = "model",
    dialect: str = "responses",
    finish_reason: str | None = None,
) -> dict:
    meta: dict = {
        "response_id": response_id,
        "status_code": 200,
        "response_status": None if dialect == "chat" else "completed",
        "error_category": None,
        "model_ref": {"type": "responses_api_models", "name": model_name},
        "model_operations": [
            {
                "operation_id": op_id,
                "outcome": "completed",
                "final_attempt_id": f"{op_id}-1",
                "failure_id": None,
                "http_attempts": 1,
                "transport_failures": 0,
            }
        ],
        "failure_report": {"failure_id": None, "omitted": False, "events": {}},
    }
    if dialect != "responses":
        meta["dialect"] = dialect
    if finish_reason is not None:
        meta["finish_reason"] = finish_reason
    return {
        "model_call_id": call_id,
        "started_at": started_at,
        "response_metadata": meta,
        "input_items": [{}],
        "output_items": [{"type": "message", "role": "assistant", "status": "completed"}],
    }


def _context_refusal_call(
    *,
    call_id: str,
    op_id: str,
    event_id: str,
    started_at: float,
    model_name: str = "model",
    status_code: int | None = 400,
    upstream_status_code: int | None = 400,
    error_category: str | None = "context_length_exceeded",
    local_response_reason: str | None = None,
) -> tuple[dict, dict]:
    attempt_id = f"{op_id}-1"
    event = {
        "event_id": event_id,
        "boundary": "model",
        "operation": "model_request",
        "operation_id": op_id,
        "attempt_id": attempt_id,
        "cause_id": None,
        "failure_kind": "model_request_error",
        "http_status": 400,
    }
    meta: dict = {
        "response_id": None,
        "status_code": status_code,
        "upstream_status_code": upstream_status_code,
        "response_status": None,
        "error_category": error_category,
        "local_response_reason": local_response_reason,
        "model_ref": {"type": "responses_api_models", "name": model_name},
        "model_operations": [
            {
                "operation_id": op_id,
                "outcome": "failed",
                "final_attempt_id": attempt_id,
                "failure_id": event_id,
                "http_attempts": 1,
                "transport_failures": 0,
            }
        ],
        "failure_report": {"failure_id": event_id, "omitted": False, "events": {event_id: event}},
    }
    call = {
        "model_call_id": call_id,
        "started_at": started_at,
        "response_metadata": meta,
        "input_items": [{}],
        "output_items": [],
    }
    return call, event


def _harbor_recovered_mid_run(
    *,
    reward: float = 0.0,
    namespace: str = "mid",
    refusal_count: int = 1,
    dialect: str = "responses",
    finish_reason: str | None = None,
    upstream_only: bool = False,
) -> CollectedEvidence:
    """Harbor trial whose agent hit context-length refusal(s) mid-run, compacted, finished on later calls, and was graded."""
    collected = _harbor_run("wrong" if reward == 0.0 else "repeats")
    collected.materialized = collected.materialized[:1]
    collected.results = collected.results[:1]
    [row] = collected.results
    row["reward"] = reward
    row["ng_policy_model_server"] = "model"
    row["response"]["id"] = f"{namespace}-final-resp"
    row["_ng_collected_grading_binding"] = grading_result_binding(row)
    observed = row["ng_trial_observations"]
    observed["invocations"] = [
        {"invocation_id": "opencode", "status": "completed", "in_session": False, "model_calls": []}
    ]
    [verifier] = observed["verifier_invocations"]
    verifier["grading_record"] = {
        "verifier": HARBOR,
        "score": reward,
        "verdict": "scored",
        "result_binding_sha256": row["_ng_collected_grading_binding"],
    }
    calls = [
        _completed_policy_call(
            call_id=f"{namespace}-call-1",
            op_id=f"{namespace}-op-1",
            response_id=f"{namespace}-resp-1",
            started_at=1.0,
            dialect=dialect,
            finish_reason=finish_reason,
        )
    ]
    failure_events = {}
    for index in range(1, refusal_count + 1):
        refusal, event = _context_refusal_call(
            call_id=f"{namespace}-refusal-call-{index}",
            op_id=f"{namespace}-refusal-op-{index}",
            event_id=f"{namespace}-refusal-event-{index}",
            started_at=1.0 + index,
            status_code=None if upstream_only else 400,
            upstream_status_code=400,
            error_category=None if upstream_only else "context_length_exceeded",
            local_response_reason="context_length_exceeded" if upstream_only else None,
        )
        calls.append(refusal)
        failure_events[event["event_id"]] = dict(event)
    calls.append(
        _completed_policy_call(
            call_id=f"{namespace}-call-final",
            op_id=f"{namespace}-op-final",
            response_id=row["response"]["id"],
            started_at=2.0 + refusal_count,
            dialect=dialect,
            finish_reason=finish_reason,
        )
    )
    observed["model_calls"] = calls
    row["_ng_failure_events"] = failure_events
    collected.quality["observed_upstream_recovery"] = {
        "observed_attempt_errors": refusal_count,
        "observed_failed_operations": refusal_count,
        "recovered_attempt_errors": 0,
        "recovered_operations": 0,
        "operations_without_terminal_observation": 0,
    }
    return collected


@pytest.mark.parametrize("reward", [0.0, 1.0])
def test_a_harbor_trial_that_recovered_from_a_mid_run_context_limit_refusal_passes_at_any_reward(reward: float):
    collected = _harbor_recovered_mid_run(reward=reward)
    decision = _decide(collected)
    assert final_zero_trials(decision, collected) == {}
    passed, reason, report = trial_verdict(decision, collected)
    assert passed is True, reason
    assert report["status"] == "PASS" and report["exact"] is True
    assert report["model"]["count"] == 0
    assert report["evaluation"]["count"] == 0


def test_a_mid_run_context_limit_refusal_recovered_in_chat_dialect_with_tool_calls_passes():
    collected = _harbor_recovered_mid_run(reward=0.0, dialect="chat", finish_reason="tool_calls", upstream_only=True)
    decision = _decide(collected)
    passed, reason, report = trial_verdict(decision, collected)
    assert passed is True, reason
    assert report["status"] == "PASS" and report["exact"] is True


def test_consecutive_mid_run_context_limit_refusals_before_compaction_pass():
    collected = _harbor_recovered_mid_run(reward=0.0, refusal_count=2)
    decision = _decide(collected)
    passed, reason, report = trial_verdict(decision, collected)
    assert passed is True, reason
    assert report["status"] == "PASS" and report["exact"] is True


def test_a_mid_run_context_limit_refusal_with_a_programmatic_grade_passes():
    collected = _collected()
    row = collected.results[0]
    row["ng_policy_model_server"] = "model"
    answered = deepcopy(_policy_call(collected))
    answered["started_at"] = 3.0
    refusal, event = _context_refusal_call(
        call_id="prog-refusal-call",
        op_id="prog-refusal-op",
        event_id="prog-refusal-event",
        started_at=2.0,
    )
    row["ng_trial_observations"]["model_calls"] = [refusal, answered]
    row["_ng_failure_events"] = {event["event_id"]: dict(event)}
    collected.quality["observed_upstream_recovery"] = {
        "observed_attempt_errors": 1,
        "observed_failed_operations": 1,
        "recovered_attempt_errors": 0,
        "recovered_operations": 0,
        "operations_without_terminal_observation": 0,
    }
    decision = _decide(collected)
    passed, reason, report = trial_verdict(decision, collected)
    assert passed is True, reason
    assert report["status"] == "PASS" and report["exact"] is True


def test_a_context_limit_refusal_the_rollout_ended_on_with_zero_reward_still_counts():
    collected = _harbor_recovered_mid_run(reward=0.0)
    row = collected.results[0]
    row["ng_trial_observations"]["model_calls"] = row["ng_trial_observations"]["model_calls"][:2]
    decision = _decide(collected)
    assert final_zero_trials(decision, collected) == {(0, 0): "model_context_limit"}
    passed, reason, report = trial_verdict(decision, collected)
    assert passed is True, reason
    assert report["model"]["kinds"] == {"model_context_limit": 1}


@pytest.mark.parametrize(
    "defect",
    [
        "later_call_503_not_completed",
        "non_policy_later_call_only",
        "later_call_started_earlier",
        "server_503_before_success",
        "ordinary_400_before_success",
        "invalid_output_budget_before_success",
        "invalid_request_parameter_before_success",
        "mismatched_saved_event",
        "omitted_failure_report",
        "two_attempts_in_refused_op",
    ],
)
def test_unrecovered_non_context_or_defective_mid_run_failures_stay_unverified(defect: str):
    collected = _harbor_recovered_mid_run(reward=1.0)
    row = collected.results[0]
    calls = row["ng_trial_observations"]["model_calls"]
    refusal = calls[1]
    refusal_meta = refusal["response_metadata"]
    [(event_id, event)] = refusal_meta["failure_report"]["events"].items()
    saved = row["_ng_failure_events"]
    if defect == "later_call_503_not_completed":
        calls[-1]["response_metadata"].update(status_code=503, error_category="upstream_error")
    elif defect == "non_policy_later_call_only":
        row.pop("ng_policy_model_server", None)
        calls[-1]["response_metadata"]["model_ref"]["name"] = "simulated_user"
    elif defect == "later_call_started_earlier":
        calls[-1]["started_at"] = 0.5
    elif defect == "server_503_before_success":
        refusal_meta.update(status_code=503, upstream_status_code=503, error_category=None)
        event["http_status"] = saved[event_id]["http_status"] = 503
    elif defect == "ordinary_400_before_success":
        refusal_meta["error_category"] = None
        refusal_meta["local_response_reason"] = None
    elif defect == "invalid_output_budget_before_success":
        refusal_meta["error_category"] = "invalid_output_token_parameter"
    elif defect == "invalid_request_parameter_before_success":
        refusal_meta["error_category"] = "invalid_request_parameter"
    elif defect == "mismatched_saved_event":
        saved[event_id]["operation_id"] = "other-op"
    elif defect == "omitted_failure_report":
        refusal_meta["failure_report"]["omitted"] = True
    elif defect == "two_attempts_in_refused_op":
        refusal_meta["model_operations"][0]["http_attempts"] = 2

    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert report["status"] == "UNVERIFIED" and report["exact"] is False


def test_reclassified_mid_run_context_refusal_stays_unverified():
    collected = _harbor_recovered_mid_run(reward=1.0)
    classification = FailureClassificationConfig.model_validate(
        {"by_failure_kind": {"model_context_limit": "evaluation"}}
    )
    assert not _observed_trial_operations(_decide(collected), collected, classification=classification)


@pytest.mark.parametrize("reused_id", [None, "call", "operation", "attempt", "event"])
def test_mid_run_context_refusals_must_use_distinct_ids_across_trials(reused_id: str | None):
    collected = _harbor_recovered_mid_run(reward=0.0, namespace="first")
    second = _harbor_recovered_mid_run(reward=0.0, namespace="second")
    [row2] = second.results
    row2.update(_ng_task_index=1, _line=1)
    row2["_ng_collected_grading_binding"] = grading_result_binding(row2)
    observed2 = row2["ng_trial_observations"]
    observed2.update(task_id="1", rollout_id="1-0")
    observed2["verifier_invocations"][0].update(
        invocation_id="second-verifier",
        grading_record={
            "verifier": HARBOR,
            "score": 0.0,
            "verdict": "scored",
            "result_binding_sha256": row2["_ng_collected_grading_binding"],
        },
    )
    ref1 = collected.results[0]["ng_trial_observations"]["model_calls"][1]
    ref2 = observed2["model_calls"][1]
    op1 = ref1["response_metadata"]["model_operations"][0]
    op2 = ref2["response_metadata"]["model_operations"][0]
    report2 = ref2["response_metadata"]["failure_report"]
    [(event_id2, event2)] = report2["events"].items()
    saved2 = row2["_ng_failure_events"]
    if reused_id == "call":
        ref2["model_call_id"] = ref1["model_call_id"]
    elif reused_id == "operation":
        op2["operation_id"] = event2["operation_id"] = saved2[event_id2]["operation_id"] = op1["operation_id"]
    elif reused_id == "attempt":
        op2["final_attempt_id"] = event2["attempt_id"] = saved2[event_id2]["attempt_id"] = op1["final_attempt_id"]
    elif reused_id == "event":
        shared = op1["failure_id"]
        op2["failure_id"] = report2["failure_id"] = event2["event_id"] = shared
        report2["events"] = {shared: event2}
        saved2.pop(event_id2)
        saved2[shared] = dict(event2)

    collected.materialized.append(second.materialized[0] | {"_ng_task_index": 1, "_ng_collected_task_id": "1"})
    collected.results.append(row2)
    collected.quality["observed_upstream_recovery"]["observed_attempt_errors"] = 2
    collected.quality["observed_upstream_recovery"]["observed_failed_operations"] = 2

    passed, reason, report = trial_verdict(_decide(collected), collected)
    distinct = reused_id is None
    assert passed is (True if distinct else None), reason
    assert report["exact"] is distinct


@pytest.mark.parametrize("collision", ["captured_event", "failed_operation"])
def test_mid_run_context_refusal_cannot_cover_an_earlier_call_with_the_same_failure_id(collision: str):
    collected = _harbor_recovered_mid_run(reward=1.0)
    calls = collected.results[0]["ng_trial_observations"]["model_calls"]
    first_completed, refusal = calls[0], calls[1]
    [(event_id, event)] = refusal["response_metadata"]["failure_report"]["events"].items()
    if collision == "captured_event":
        first_completed["response_metadata"]["failure_report"]["events"] = {
            event_id: event | {"operation_id": "other-req", "attempt_id": "other-att", "http_status": 503}
        }
        collected.quality["observed_upstream_recovery"]["observed_attempt_errors"] = 2
    else:
        failed = deepcopy(refusal)
        failed.update(model_call_id="server-error-call", started_at=0.5)
        meta = failed["response_metadata"]
        meta.update(status_code=503, upstream_status_code=503, error_category=None)
        [op] = meta["model_operations"]
        op.update(operation_id="server-error-op", final_attempt_id="server-error-att", failure_id=event_id)
        meta["failure_report"]["events"] = {}
        calls.insert(0, failed)
        collected.quality["observed_upstream_recovery"]["observed_failed_operations"] = 2

    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert report["status"] == "UNVERIFIED" and report["exact"] is False
