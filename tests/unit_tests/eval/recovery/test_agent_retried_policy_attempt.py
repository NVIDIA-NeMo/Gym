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
"""The trial gate's treatment of a failed policy call that the agent retried as a new call with the same request.

The agent's model-call retry sends the same request again as a new call, and only the answering call is in the agent
invocation's ``model_calls``. The failed call is a recovered attempt only when the captured evidence proves that
relationship; any call it cannot prove stays an unaccounted failure, and every failure event stays in the row.
"""

import copy
from pathlib import Path

import pytest

from nemo_gym.eval.recovery.evidence import CollectedEvidence
from nemo_gym.eval.recovery.gate import trial_verdict
from nemo_gym.eval.recovery.planner import decide_from_collected


FIXTURE = Path(__file__).parent / "fixtures/cpu-grading-mcqa-healthy.json"
REQUEST = "a" * 64
OTHER_REQUEST = "b" * 64
EVENT = "event-1"


def _decide(collected: CollectedEvidence):
    return decide_from_collected(collected, max_infra_retries=1, max_walltime_s=None, live_job=False)


def _calls(collected: CollectedEvidence) -> list[dict]:
    return collected.results[0]["ng_trial_observations"]["model_calls"]


def _failed_call(*, number: int = 1, request: str = REQUEST, status: int | None = 500) -> dict:
    """A policy call that failed after one HTTP attempt, captured in the agent invocation's session."""
    operation = f"failed-operation-{number}"
    event_id = EVENT if number == 1 else f"event-{number}"
    event = {
        "event_id": event_id,
        "boundary": "model",
        "operation": "model_request",
        "operation_id": operation,
        "attempt_id": f"{operation}-1",
        "cause_id": None,
        "failure_kind": "model_request_error",
        "http_status": status,
        "stage": None,
    }
    return {
        "model_call_id": f"failed-call-{number}",
        "client_session_id": "root",
        "request_sha256": request,
        "started_at": 10.0 * number,
        "completed_at": 10.0 * number + 4.0,
        "response_metadata": {
            "response_id": None,
            "status_code": status,
            "response_status": None,
            "error_category": "upstream_error",
            "model_ref": {"type": "responses_api_models", "name": "model"},
            "model_operations": [
                {
                    "operation_id": operation,
                    "outcome": "failed",
                    "final_attempt_id": f"{operation}-1",
                    "failure_id": event_id,
                    "http_attempts": 1 if status is not None else 0,
                    "transport_failures": 0 if status is not None else 1,
                }
            ],
            "failure_report": {"failure_id": None, "omitted": False, "events": {event_id: event}},
        },
        "output_items": None,
        "input_items": [{}],
    }


def _retried(*failed: dict) -> CollectedEvidence:
    """The fixture's one answered trial, with each failed call captured before its answer and saved on the row."""
    collected = CollectedEvidence.model_validate_json(FIXTURE.read_text())
    [answer] = _calls(collected)
    answer.update(client_session_id="root", request_sha256=REQUEST, started_at=100.0, completed_at=110.0)
    collected.results[0]["ng_trial_observations"]["turns"][0]["timestamp"] = 5.0
    calls = [copy.deepcopy(call) for call in failed] or [_failed_call()]
    _calls(collected)[:0] = calls
    row = collected.results[0]
    row["_ng_failure_events"] = {
        key: {k: v for k, v in event.items() if k != "cause_id"} | {"failure_reason": "HTTP 500 from the model server"}
        for call in calls
        for key, event in call["response_metadata"]["failure_report"]["events"].items()
    }
    collected.quality["observed_upstream_recovery"] = {
        "observed_attempt_errors": len(calls),
        "observed_failed_operations": len(calls),
        "recovered_attempt_errors": 0,
        "recovered_operations": 0,
        "operations_without_terminal_observation": 0,
    }
    return collected


def _event(collected: CollectedEvidence, number: int = 0) -> dict:
    [event] = _calls(collected)[number]["response_metadata"]["failure_report"]["events"].values()
    return event


@pytest.mark.parametrize("status", [500, 503, 429])
def test_a_failed_policy_call_the_agent_retried_with_the_same_request_is_a_recovered_attempt(status):
    collected = _retried(_failed_call(status=status))
    saved = copy.deepcopy(collected.results[0])
    decision = _decide(collected)
    assert decision.counts == {"scored": 1}
    passed, reason, report = trial_verdict(decision, collected)
    assert passed is True, reason
    assert "failed policy calls the agent retried with the same request and recovered: 1" in reason
    assert report["facts"]["agent_retried_policy_attempts"] == 1
    # The answer's trajectory still lacks the failed call: that stays reported, and every failure event stays saved.
    assert report["trajectory_evidence"]
    assert collected.results[0] == saved


def test_two_retries_of_the_same_request_are_both_recovered():
    collected = _retried(_failed_call(), _failed_call(number=2))
    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is True, reason
    assert report["facts"]["agent_retried_policy_attempts"] == 2


def test_without_the_join_the_same_trial_is_unverified():
    collected = _retried()
    _calls(collected)[0]["request_sha256"] = OTHER_REQUEST
    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert "known failures are a lower bound" in reason
    assert "facts" not in report


def _set(path: tuple, value):
    def change(collected):
        target = _calls(collected)[path[0]]
        for key in path[1:-1]:
            target = target[key]
        target[path[-1]] = value

    return change


def _drop(path: tuple):
    def change(collected):
        target = _calls(collected)[path[0]]
        for key in path[1:-1]:
            target = target[key]
        del target[path[-1]]

    return change


def _event_field(key, value):
    def change(collected):
        _event(collected)[key] = value
        collected.results[0]["_ng_failure_events"][EVENT][key] = value

    return change


def _operation_field(key, value):
    return _set((0, "response_metadata", "model_operations", 0, key), value)


def _second_invocation(collected):
    observed = collected.results[0]["ng_trial_observations"]
    child = copy.deepcopy(observed["invocations"][0]) | {"invocation_id": "child", "model_calls": []}
    observed["invocations"].append(child)


def _the_answer_has_no_turn(collected):
    collected.results[0]["ng_trial_observations"]["turns"][0]["model_calls"] = []


def _a_verifier_owns_it(collected):
    observed = collected.results[0]["ng_trial_observations"]
    observed["verifier_invocations"][0]["model_calls"] = [{"model_call_id": "failed-call-1"}]


def _the_saved_copy_differs(collected):
    collected.results[0]["_ng_failure_events"][EVENT]["operation_id"] = "another-operation"


def _a_second_event(collected):
    events = _calls(collected)[0]["response_metadata"]["failure_report"]["events"]
    events["event-extra"] = _event(collected) | {"event_id": "event-extra"}


def _answer(key, value):
    return _set((1, "response_metadata", key), value)


def _answer_operation(key, value):
    return _set((1, "response_metadata", "model_operations", 0, key), value)


def _the_answer_reports_a_failure(collected):
    meta = _calls(collected)[1]["response_metadata"]
    meta["failure_report"]["events"] = {"event-answer": _event(collected) | {"event_id": "event-answer"}}


def _the_saved_answer_is_another_response(collected):
    collected.results[0]["response"]["id"] = "resp_other"


def _the_turn_records_another_response(collected):
    collected.results[0]["ng_trial_observations"]["turns"][0]["model_calls"][0]["response_id"] = "resp_other"


def _before_the_turn_started(collected):
    collected.results[0]["ng_trial_observations"]["turns"][0]["timestamp"] = 12.0


def _no_turn_start(collected):
    del collected.results[0]["ng_trial_observations"]["turns"][0]["timestamp"]


BROKEN = {
    "session_absent": _drop((0, "client_session_id")),
    "session_none": _set((0, "client_session_id"), None),
    "session_malformed": _set((0, "client_session_id"), ""),
    "another_session": _set((0, "client_session_id"), "child"),
    "answer_in_another_session": _set((1, "client_session_id"), "child"),
    "fingerprint_absent": _drop((0, "request_sha256")),
    "fingerprint_none_on_both": lambda c: [_set((n, "request_sha256"), None)(c) for n in (0, 1)],
    "fingerprint_malformed": _set((0, "request_sha256"), "A" * 64),
    "fingerprint_short": lambda c: [_set((n, "request_sha256"), "abc")(c) for n in (0, 1)],
    "changed_request": _set((0, "request_sha256"), OTHER_REQUEST),
    "another_model": _set((0, "response_metadata", "model_ref", "name"), "other_model"),
    "overlaps_the_answer": _set((0, "completed_at"), 101.0),
    "no_completion_time": _set((0, "completed_at"), None),
    "two_http_attempts": _operation_field("http_attempts", 2),
    "a_transport_failure": _operation_field("transport_failures", 1),
    "operation_names_another_failure": _operation_field("failure_id", "event-other"),
    "report_names_another_failure": _set((0, "response_metadata", "failure_report", "failure_id"), "event-other"),
    "report_omitted_events": _set((0, "response_metadata", "failure_report", "omitted"), True),
    "a_second_event": _a_second_event,
    "event_of_another_attempt": _event_field("attempt_id", "failed-operation-1-2"),
    "not_a_request_error": _event_field("failure_kind", "model_context_limit"),
    "non_retryable_status": _event_field("http_status", 400),
    "a_cause": _event_field("cause_id", "cause-1"),
    "the_saved_copy_differs": _the_saved_copy_differs,
    "cross_invocation": _second_invocation,
    "answer_not_recorded_by_a_turn": _the_answer_has_no_turn,
    "owned_by_the_verifier": _a_verifier_owns_it,
    # The answering call must itself be a complete, successful answer bound to the saved response.
    "answer_http_500": _answer("status_code", 500),
    "answer_incomplete": _answer("response_status", "incomplete"),
    "answer_error_category": _answer("error_category", "upstream_error"),
    "answer_operation_failed": _answer_operation("outcome", "failed"),
    "answer_operation_without_id": _answer_operation("operation_id", None),
    "answer_attempts_malformed": _answer_operation("http_attempts", "1"),
    "answer_attempts_unrecorded": _answer_operation("http_attempts", 2),
    "answer_report_omitted": _set((1, "response_metadata", "failure_report", "omitted"), True),
    "answer_report_names_a_failure": _set((1, "response_metadata", "failure_report", "failure_id"), EVENT),
    "answer_reports_a_failure": _the_answer_reports_a_failure,
    "saved_answer_mismatch": _the_saved_answer_is_another_response,
    "turn_records_another_response": _the_turn_records_another_response,
    # The failed call must lie inside the answer's own turn.
    "before_the_turn_started": _before_the_turn_started,
    "turn_start_unknown": _no_turn_start,
}


@pytest.mark.parametrize("break_join", BROKEN.values(), ids=BROKEN.keys())
def test_a_failed_call_the_evidence_does_not_tie_to_its_retry_stays_unverified(break_join):
    collected = _retried()
    break_join(collected)
    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert "agent retried" not in reason
    assert "agent_retried_policy_attempts" not in report.get("facts", {})


def test_an_unmatched_failure_beside_a_recovered_retry_stays_unverified():
    # One failed call joins its retry; another one, with a different request, joins nothing and is not hidden.
    collected = _retried(_failed_call(), _failed_call(number=2, request=OTHER_REQUEST))
    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert "known failures are a lower bound" in reason


@pytest.mark.parametrize(
    "other",
    [
        _failed_call(number=2, request=OTHER_REQUEST),
        _failed_call(number=2, status=400),
    ],
    ids=["a_different_request", "a_non_retryable_failure"],
)
def test_an_intervening_call_in_the_retry_window_stops_the_whole_window(other):
    collected = _retried(_failed_call(), other)
    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert "agent_retried_policy_attempts" not in report.get("facts", {})


def test_an_intervening_call_to_another_model_stops_the_whole_window():
    other = _failed_call(number=2)
    other["response_metadata"]["model_ref"] = {"type": "responses_api_models", "name": "other_model"}
    collected = _retried(_failed_call(), other)
    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert "agent_retried_policy_attempts" not in report.get("facts", {})


def test_overlapping_retries_are_no_chain():
    second = _failed_call(number=2)
    second["started_at"] = 12.0  # before the first failed call completed (14.0)
    collected = _retried(_failed_call(), second)
    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert "agent_retried_policy_attempts" not in report.get("facts", {})


TURN_ONE = "c" * 64


def _two_turns(collected: CollectedEvidence) -> None:
    """Turn one asks for a tool; the fixture's answer becomes turn two, which reads the tool's result."""
    observed = collected.results[0]["ng_trial_observations"]
    answer = _calls(collected)[-1]
    first = copy.deepcopy(answer)
    first["model_call_id"], first["request_sha256"] = "answer-1", TURN_ONE
    first["started_at"], first["completed_at"] = 50.0, 60.0
    first["response_metadata"]["response_id"] = "resp_turn_1"
    first["response_metadata"]["model_operations"][0] |= {"operation_id": "op-1", "final_attempt_id": "op-1-1"}
    first["output_items"] = [{"type": "function_call", "call_id": "tool-1", "name": "lookup"}]
    answer["input_items"] = [{"type": "function_call_output", "call_id": "tool-1"}]
    _calls(collected).insert(len(_calls(collected)) - 1, first)
    ref = copy.deepcopy(observed["invocations"][0]["model_calls"][0]) | {"response_id": "resp_turn_1"}
    observed["invocations"][0]["model_calls"].insert(0, copy.deepcopy(ref))
    second_turn = observed["turns"][0] | {"turn_no": 2, "timestamp": 61.0}
    observed["turns"] = [observed["turns"][0] | {"model_calls": [ref], "timestamp": 40.0}, second_turn]
    observed["tool_calls"] = [
        {"invocation_id": "root", "tool_call_id": "tool-1", "tool_name": "lookup", "status": "completed"}
        | {"error_type": None}
    ]
    observed["tool_call_count"] = 1


def _retry_in_turn(*, opened: float, request: str) -> CollectedEvidence:
    failed = _failed_call(request=request)
    failed["started_at"], failed["completed_at"] = opened, opened + 4.0
    collected = _retried(failed)
    _two_turns(collected)
    return collected


def test_a_retry_inside_the_later_turn_of_two_is_recovered():
    collected = _retry_in_turn(opened=70.0, request=REQUEST)
    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is True, reason
    assert report["facts"]["agent_retried_policy_attempts"] == 1


@pytest.mark.parametrize(
    "opened,fingerprint",
    [(70.0, TURN_ONE), (45.0, REQUEST), (55.0, REQUEST)],
    ids=["the_earlier_turns_request", "inside_the_earlier_turn", "while_the_earlier_answer_ran"],
)
def test_a_failed_call_outside_its_answers_turn_stays_unverified(opened, fingerprint):
    collected = _retry_in_turn(opened=opened, request=fingerprint)
    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert "agent_retried_policy_attempts" not in report.get("facts", {})


def _reuse(field: str):
    """A second retry of the same request that reuses one id of the first failed call."""

    def second() -> dict:
        call = _failed_call(number=2)
        meta, first = call["response_metadata"], _failed_call()
        [operation], [first_operation] = meta["model_operations"], first["response_metadata"]["model_operations"]
        [event] = meta["failure_report"]["events"].values()
        if field == "model_call_id":
            call["model_call_id"] = first["model_call_id"]
        elif field == "event_id":
            event["event_id"] = operation["failure_id"] = EVENT
            meta["failure_report"]["events"] = {EVENT: event}
        elif field == "operation_id":
            operation["operation_id"] = event["operation_id"] = first_operation["operation_id"]
        else:
            operation["final_attempt_id"] = event["attempt_id"] = first_operation["final_attempt_id"]
        return call

    return second


@pytest.mark.parametrize("field", ["model_call_id", "event_id", "operation_id", "attempt_id"])
def test_two_retries_that_share_an_id_are_ambiguous_and_neither_counts(field):
    collected = _retried(_failed_call(), _reuse(field)())
    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert "agent_retried_policy_attempts" not in report.get("facts", {})


@pytest.mark.parametrize("field", ["model_call_id", "operation_id", "attempt_id"])
def test_a_retry_that_shares_an_id_with_its_answer_does_not_count(field):
    collected = _retried()
    failed, answer = _calls(collected)
    [operation], [answered] = (call["response_metadata"]["model_operations"] for call in (failed, answer))
    [event] = failed["response_metadata"]["failure_report"]["events"].values()
    saved = collected.results[0]["_ng_failure_events"][EVENT]
    if field == "model_call_id":
        failed["model_call_id"] = answer["model_call_id"]
    elif field == "operation_id":
        operation["operation_id"] = event["operation_id"] = saved["operation_id"] = answered["operation_id"]
    else:
        operation["final_attempt_id"] = event["attempt_id"] = saved["attempt_id"] = answered["final_attempt_id"]
    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert "agent_retried_policy_attempts" not in report.get("facts", {})
