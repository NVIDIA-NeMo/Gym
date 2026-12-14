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
"""A model call whose output budget was refitted recovered its refused operation when the same call then answered.

The refusal and the successful resend are two model operations of one call: the refit records a lower applied
budget, and the failed operation's recorded failure event joins the completed operation that the call answered with.
A call whose resend failed, whose answer is in another call, or that kept no refit evidence leaves the refusal
unaccounted for, so the run cannot be verified from it.
"""

from pathlib import Path

from nemo_gym.eval.recovery.evidence import CollectedEvidence
from nemo_gym.eval.recovery.gate import trial_verdict
from nemo_gym.eval.recovery.planner import decide_from_collected
from nemo_gym.eval.recovery.trials import recovered_attempt_joins


FIXTURE = Path(__file__).parent / "fixtures/cpu-grading-mcqa-healthy.json"
REFIT = {"requested_max_tokens": 131072, "window": 8192, "applied_max_tokens": 8076}
EVENT_ID = "op-refit-400-event"
FAILED_OPERATION_ID = "op-refit-400"


def _collected() -> CollectedEvidence:
    return CollectedEvidence.model_validate_json(FIXTURE.read_text())


def _decide(collected: CollectedEvidence):
    return decide_from_collected(collected, max_infra_retries=1, max_walltime_s=None, live_job=False)


def _row(collected: CollectedEvidence) -> dict:
    return collected.results[0]


def _counted(collected: CollectedEvidence, *, attempts: int, operations: int) -> None:
    collected.quality["observed_upstream_recovery"] = {
        "observed_attempt_errors": attempts,
        "observed_failed_operations": operations,
        "recovered_attempt_errors": attempts,
        "recovered_operations": operations,
        "operations_without_terminal_observation": 0,
    }


def _failure_event() -> dict:
    return {
        "event_id": EVENT_ID,
        "boundary": "model",
        "operation": "model_request",
        "operation_id": FAILED_OPERATION_ID,
        "attempt_id": "op-refit-400-1",
        "cause_id": None,
        "failure_kind": "model_request_error",
        "http_status": 400,
    }


def _failed_operation() -> dict:
    return {
        "operation_id": FAILED_OPERATION_ID,
        "outcome": "failed",
        "final_attempt_id": "op-refit-400-1",
        "failure_id": EVENT_ID,
        "http_attempts": 1,
        "transport_failures": 0,
    }


def _completed_operation() -> dict:
    return {
        "operation_id": "op-refit-resend",
        "outcome": "completed",
        "final_attempt_id": "op-refit-resend-1",
        "failure_id": None,
        "http_attempts": 1,
        "transport_failures": 0,
    }


def _answer_after_refit(
    collected: CollectedEvidence,
    *,
    refit: dict | None = REFIT,
    resend_failed: bool = False,
    saved: bool = True,
) -> None:
    """The row's one call: a refused operation, the refit, then the completed resend (or a failed one)."""
    row = _row(collected)
    [call] = row["ng_trial_observations"]["model_calls"]
    meta = call["response_metadata"]
    event = _failure_event()
    failed = _failed_operation()
    resend = _completed_operation()
    if resend_failed:
        resend["outcome"] = "failed"
        resend["final_attempt_id"] = "op-refit-resend-1"
        resend["failure_id"] = "op-refit-resend-event"
        resend_event = {
            **event,
            "event_id": "op-refit-resend-event",
            "operation_id": "op-refit-resend",
            "attempt_id": "op-refit-resend-1",
        }
        meta["failure_report"] = {
            "failure_id": None,
            "omitted": False,
            "events": {event["event_id"]: event, resend_event["event_id"]: resend_event},
        }
    else:
        meta["failure_report"] = {"failure_id": None, "omitted": False, "events": {event["event_id"]: event}}
    meta["model_operations"] = [failed, resend]
    if refit is not None:
        meta["output_budget_refit"] = refit
    row["_ng_failure_events"] = (
        {
            event["event_id"]: {
                **{name: value for name, value in event.items() if name != "cause_id"},
                "failure_reason": "HTTP 400 from the model server",
            }
        }
        if saved
        else {}
    )


def _answer_in_another_call(collected: CollectedEvidence) -> None:
    """The refitted call kept only its refused operation; another call of the trial has the completed one."""
    row = _row(collected)
    [call] = row["ng_trial_observations"]["model_calls"]
    meta = call["response_metadata"]
    event = _failure_event()
    meta["output_budget_refit"] = REFIT
    meta["model_operations"] = [_failed_operation()]
    meta["failure_report"] = {"failure_id": None, "omitted": False, "events": {event["event_id"]: event}}
    row["_ng_failure_events"] = {
        event["event_id"]: {**{name: value for name, value in event.items() if name != "cause_id"}}
    }
    row["ng_trial_observations"]["model_calls"].append(
        {
            "model_call_id": "call-other",
            "response_metadata": {
                "response_id": "resp_other",
                "status_code": 200,
                "response_status": "completed",
                "error_category": None,
                "model_ref": {"type": "responses_api_models", "name": "model"},
                "model_operations": [_completed_operation()],
                "failure_report": {"failure_id": None, "omitted": False, "events": {}},
            },
            "output_items": [],
            "input_items": [],
        }
    )


def test_a_refit_recovered_operation_joins_and_the_run_passes():
    collected = _collected()
    _answer_after_refit(collected)
    _counted(collected, attempts=1, operations=1)
    decision = _decide(collected)
    assert recovered_attempt_joins(decision, collected) == {"attempts": 1, "operations": 1}
    passed, reason, _ = trial_verdict(decision, collected)
    assert passed is True, reason
    # The original event stays saved for diagnostics.
    assert list(_row(collected)["_ng_failure_events"]) == [EVENT_ID]


def test_a_refit_without_its_failure_event_does_not_join():
    collected = _collected()
    _answer_after_refit(collected)
    row = _row(collected)
    row["ng_trial_observations"]["model_calls"][0]["response_metadata"]["failure_report"]["events"] = {}
    row["_ng_failure_events"] = {}
    assert recovered_attempt_joins(_decide(collected), collected) == {"attempts": 0, "operations": 0}


def test_a_resend_that_failed_leaves_the_refusal_unaccounted_for():
    collected = _collected()
    _answer_after_refit(collected, resend_failed=True)
    assert recovered_attempt_joins(_decide(collected), collected) == {"attempts": 0, "operations": 0}


def test_an_answer_in_another_call_does_not_recover_the_refused_operation():
    collected = _collected()
    _answer_in_another_call(collected)
    assert recovered_attempt_joins(_decide(collected), collected) == {"attempts": 0, "operations": 0}


def test_a_call_without_refit_evidence_does_not_join():
    collected = _collected()
    _answer_after_refit(collected, refit=None)
    assert recovered_attempt_joins(_decide(collected), collected) == {"attempts": 0, "operations": 0}


def test_a_refit_that_did_not_lower_the_budget_does_not_join():
    collected = _collected()
    _answer_after_refit(collected, refit={"requested_max_tokens": 9000, "window": 8192, "applied_max_tokens": 9000})
    assert recovered_attempt_joins(_decide(collected), collected) == {"attempts": 0, "operations": 0}


def test_a_saved_copy_that_disagrees_with_the_call_does_not_join():
    collected = _collected()
    _answer_after_refit(collected)
    row = _row(collected)
    row["_ng_failure_events"][EVENT_ID]["http_status"] = 500
    assert recovered_attempt_joins(_decide(collected), collected) == {"attempts": 0, "operations": 0}
