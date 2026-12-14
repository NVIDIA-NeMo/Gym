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
"""A context-length refusal the model server recovered by resending with a lower output budget (#7545).

The refusal is a recovered attempt, not an unaccounted trial failure, only when the same policy model call records the
refit and a completed resend after it.
"""

from copy import deepcopy

import pytest

from nemo_gym.eval.recovery.evidence import CollectedEvidence
from nemo_gym.eval.recovery.gate import trial_verdict
from nemo_gym.eval.recovery.trials import _observed_trial_operations, recovered_attempt_joins
from tests.unit_tests.eval.recovery.test_recovered_policy_trial_gate import _collected, _decide, _policy_call


EVENT_ID = "context-refusal"


def _refitted(*, counted_prompt: bool = False) -> CollectedEvidence:
    """The policy call's first request was refused (HTTP 400) and its resend under a lower budget answered."""
    collected = _collected()
    row = collected.results[0]
    row["ng_policy_model_server"] = "model"
    meta = _policy_call(collected)["response_metadata"]
    [answer] = meta["model_operations"]
    refusal = answer | {
        "operation_id": "refused-request",
        "final_attempt_id": "refused-request-1",
        "outcome": "failed",
        "failure_id": EVENT_ID,
    }
    count = answer | {"operation_id": "prompt-count", "final_attempt_id": "prompt-count-1"}
    meta["model_operations"] = [refusal, *([count] if counted_prompt else []), answer]
    event = {
        "event_id": EVENT_ID,
        "boundary": "model",
        "operation": "model_request",
        "operation_id": refusal["operation_id"],
        "attempt_id": refusal["final_attempt_id"],
        "cause_id": None,
        "failure_kind": "model_request_error",
        "http_status": 400,
    }
    meta["failure_report"]["events"] = {EVENT_ID: event}
    meta["output_budget_refit"] = {"requested_max_tokens": 65536, "window": 8192, "applied_max_tokens": 7176}
    row["_ng_failure_events"] = {EVENT_ID: event | {"failure_reason": "HTTP 400: context length exceeded"}}
    # The run's own counters: the refused operation failed and never completed, so nothing counts as recovered there.
    collected.quality["observed_upstream_recovery"] = {
        "observed_attempt_errors": 1,
        "observed_failed_operations": 1,
        "recovered_attempt_errors": 0,
        "recovered_operations": 0,
        "operations_without_terminal_observation": 0,
    }
    return collected


@pytest.mark.parametrize("counted_prompt", [False, True])
def test_a_refusal_recovered_by_an_output_budget_refit_is_no_trial_failure(counted_prompt):
    collected = _refitted(counted_prompt=counted_prompt)
    decision = _decide(collected)
    passed, reason, report = trial_verdict(decision, collected)
    assert passed is True, reason
    assert report["status"] == "PASS" and report["exact"] is True
    assert "1 failed policy attempt(s) were retried and completed" in reason
    policy: dict[str, int] = {}
    assert _observed_trial_operations(decision, collected, policy_recovery=policy)
    assert policy == {"policy_recovered_attempts": 1, "policy_recovered_operations": 1}
    assert recovered_attempt_joins(decision, collected) == {"attempts": 1, "operations": 1}
    # The refusal stays on the call and the row for diagnostics.
    assert EVENT_ID in _policy_call(collected)["response_metadata"]["failure_report"]["events"]
    assert EVENT_ID in collected.results[0]["_ng_failure_events"]


def _failed_resend(collected, meta):
    meta["model_operations"][-1]["outcome"] = "failed"


def _success_in_another_call(collected, meta):
    # The refused request is its own call; the answering call records the refit but no refusal.
    calls = collected.results[0]["ng_trial_observations"]["model_calls"]
    refused = deepcopy(calls[0])
    refused["model_call_id"] = "refused-call"
    refused_meta = refused["response_metadata"]
    refused_meta.update(
        status_code=400, response_status=None, response_id=None, error_category="context_length_exceeded"
    )
    refused_meta.pop("output_budget_refit")
    refused_meta["model_operations"] = refused_meta["model_operations"][:1]
    meta["model_operations"] = meta["model_operations"][-1:]
    meta["failure_report"]["events"] = {}
    calls.insert(0, refused)


def _missing_refit(collected, meta):
    meta.pop("output_budget_refit")


def _refit_not_lower(collected, meta):
    meta["output_budget_refit"]["applied_max_tokens"] = 65536


def _refit_beyond_window(collected, meta):
    meta["output_budget_refit"]["window"] = 4096


def _refit_to_nothing(collected, meta):
    meta["output_budget_refit"]["applied_max_tokens"] = 0


def _refit_not_counted(collected, meta):
    meta["output_budget_refit"]["applied_max_tokens"] = None


def _server_error(collected, meta):
    meta["failure_report"]["events"][EVENT_ID]["http_status"] = 503
    collected.results[0]["_ng_failure_events"][EVENT_ID]["http_status"] = 503


def _unexplained_event(collected, meta):
    stray = dict(meta["failure_report"]["events"][EVENT_ID]) | {"event_id": "stray", "attempt_id": "stray-1"}
    meta["failure_report"]["events"]["stray"] = stray
    collected.results[0]["_ng_failure_events"]["stray"] = dict(stray)


def _event_names_the_resend(collected, meta):
    answer = meta["model_operations"][-1]
    for event in (meta["failure_report"]["events"][EVENT_ID], collected.results[0]["_ng_failure_events"][EVENT_ID]):
        event.update(operation_id=answer["operation_id"], attempt_id=answer["final_attempt_id"])


def _resend_reuses_the_attempt(collected, meta):
    meta["model_operations"][-1]["final_attempt_id"] = meta["model_operations"][0]["final_attempt_id"]


def _resend_retried(collected, meta):
    meta["model_operations"][-1]["http_attempts"] = 2


def _another_model(collected, meta):
    collected.results[0]["ng_policy_model_server"] = "another-model"


@pytest.mark.parametrize(
    "break_recovery",
    [
        _failed_resend,
        _success_in_another_call,
        _missing_refit,
        _refit_not_lower,
        _refit_beyond_window,
        _refit_to_nothing,
        _refit_not_counted,
        _server_error,
        _unexplained_event,
        _event_names_the_resend,
        _resend_reuses_the_attempt,
        _resend_retried,
        _another_model,
    ],
)
def test_a_refusal_the_call_does_not_show_recovered_by_a_refit_stays_unverified(break_recovery):
    collected = _refitted()
    break_recovery(collected, _policy_call(collected)["response_metadata"])
    passed, reason, report = trial_verdict(_decide(collected), collected)
    assert passed is None, reason
    assert report["status"] == "UNVERIFIED" and report["exact"] is False
