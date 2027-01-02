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
"""The trial gate's observations: whether each expected trial was observed, and its counted failures."""

import math
from collections import Counter
from collections.abc import Mapping
from typing import Any, cast, get_args

from pydantic import ValidationError

from nemo_gym.core.failure_kinds import (
    AGENT_TIMEOUT_INFRASTRUCTURE,
    EMPTY_ANSWER,
    INVALID_OUTPUT_BUDGET,
    INVALID_REQUEST_PARAMETER,
    JUDGE_UNPARSEABLE,
    MALFORMED_ANSWER,
    MODEL_CONTEXT_LIMIT,
    MODEL_POLICY_RESPONSE_TIMEOUT,
    MODEL_REQUEST_ERROR,
    TRUNCATED_ANSWER,
    FailureClass,
    FailureClassificationConfig,
    FailureStage,
    classify_failure,
    is_server_failure,
    reporting_failure_kind,
)
from nemo_gym.core.failure_records import FailureBoundary, FailureEvent
from nemo_gym.core.outcome_policy import is_policy_counted_zero
from nemo_gym.data.tasks.harbor.materialize import ENVIRONMENT_SERVER_IMPL as HARBOR_ENVIRONMENT_SERVER
from nemo_gym.eval.recovery.decision import (
    FAILURE_CLASS,
    FAILURE_EVENTS,
    FAILURE_ID,
    SCORED_UNPARSEABLE_REASON,
    IdentityState,
    RecoveryDecision,
    _known_kind,
)
from nemo_gym.eval.recovery.evidence import (
    CollectedEvidence,
    Identity,
    _identity,
)
from nemo_gym.eval.recovery.grading import (
    _bound_answer,
    _empty_answer,
    _incomplete_answer,
    _judge_unparseable,
    _model_failure,
    _reward,
    _unknown_grading_outcome,
    _unparsed_judge_verdict,
    grading_artifact,
)
from nemo_gym.eval.recovery.policy import (
    _policy_evidence,
)
from nemo_gym.rollouts.health.checks import _is_failed
from nemo_gym.rollouts.rollout_recovery import applied_failure_class as _applied_class
from nemo_gym.rollouts.rollout_recovery import failure_stage as _policy_stage


def _percent(limit: float) -> str:
    return f"{limit * 100:g}%"


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _clip_text(quality: Mapping[str, Any]) -> str:
    counts = quality.get("context_window_exceeded")
    fields = ("true", "false", "absent")
    if isinstance(counts, dict) and all(_count(counts.get(k)) is not None for k in fields):
        return str({k: counts[k] for k in fields})
    return "not reported or malformed"


def trial_boundary(quality: Mapping[str, Any] | None) -> str:
    """Why trial failures outside the sidecar cannot be ruled out, from the run's own persisted facts.

    Every persisted value is type-checked: a malformed report is named as malformed, never read as a fact.
    """
    quality = quality if isinstance(quality, Mapping) else {}
    provenance = quality.get("provenance")
    servers = provenance.get("servers") if isinstance(provenance, dict) else None
    if not isinstance(provenance, dict) or provenance.get("resolved_config") != "read":
        state = provenance.get("resolved_config") if isinstance(provenance, dict) else "not reported"
        facts = f"run provenance {state if state in ('absent', 'unreadable', 'not reported') else 'malformed'}"
    elif not isinstance(servers, dict) or not all(isinstance(f, dict) for f in servers.values()):
        facts = "run provenance malformed"
    else:
        agents = {
            str(name): (fact.get("implementation"), fact.get("resources_server"), fact.get("skip_verification"))
            for name, fact in servers.items()
            if fact.get("kind") == "responses_api_agents"
        }
        environments = sorted(str(n) for n, f in servers.items() if f.get("kind") == "environment_servers")
        route = provenance.get("route_failures_to_sidecar")
        facts = (
            f"agents (implementation, resources server, skip_verification) {agents}, environment servers "
            f"{environments}, route_failures_to_sidecar {route if isinstance(route, bool) else None}"
        )
    runtime = quality.get("observed_runtime")
    runtime_count = _count(runtime.get("invocation_observations")) if isinstance(runtime, dict) else None
    runtime_valid = runtime_count is not None and all(
        isinstance(runtime.get(key), dict)
        and all(_count(runtime[key].get(k)) is not None for k in ("true", "false", "absent"))
        and sum(runtime[key][k] for k in ("true", "false", "absent")) == runtime_count
        for key in ("in_session", "verification_skipped")
    )
    if runtime_valid:
        session_text = f"observed invocation in_session {runtime['in_session']}; runtime verification_skipped {runtime['verification_skipped']}; these observations do not certify the full trial population"
    else:
        session_text = "agent session (in_session) runtime observations are absent or malformed, so it is unknown"
    ended = _count(quality.get("ended_on_failed_model_call"))
    skipped = quality.get("verification_skipped")
    fields = ("true", "false", "absent")
    if isinstance(skipped, dict) and all(_count(skipped.get(k)) is not None for k in fields):
        skipped_text = str({k: skipped[k] for k in fields})
    else:
        skipped_text = "not reported or malformed"
    # The producer sets ended_on_error only where the rollout's model calls were captured, so the count is a floor.
    ended_text = f"at least {ended} (counted where calls were captured)" if ended is not None else "unknown"
    return (
        f"{facts}, rollouts ended on a failed model call {ended_text}, rows by verification_skipped {skipped_text}, "
        f"rows whose step_usage records context_window_exceeded {_clip_text(quality)} (a signal from a best-effort "
        "error-text match or model metadata, not proof that the input was clipped); "
        f"{session_text}; model-generated "
        "code that fails, raises or times out is scored by the benchmark protocol, and whether it counts as a trial "
        "failure is open for the benchmark PIC"
    )


def _cut_judge_reply(call: Mapping[str, Any]) -> bool:
    """Whether a captured judge reply was cut short: an incomplete Responses reply, or a chat completion that stopped
    on its output cap or a content filter."""
    meta = call.get("response_metadata") if isinstance(call, Mapping) else None
    return isinstance(meta, Mapping) and (
        (meta.get("dialect") == "responses" and meta.get("response_status") == "incomplete")
        or (
            meta.get("dialect") == "chat"
            and meta.get("response_status") is None
            and meta.get("finish_reason") in ("length", "content_filter")
        )
    )


def _rejected_judge_replies(grade: Mapping[str, Any], count: int) -> set[int] | None:
    """The positions among a judge grade's ``count`` dependencies of the replies its verifier rejected and asked again,
    or None when the saved ``rejected_dependencies`` are malformed. A row saved without them rejected none, and a
    completed grade rests on at least one reply its verifier did not reject."""
    rejected = grade.get("rejected_dependencies")
    if rejected is None:
        return set()
    if (
        not isinstance(rejected, list)
        or not all(type(position) is int and 0 <= position < count for position in rejected)
        or len(set(rejected)) != len(rejected)
        or (grade.get("outcome") == "completed" and len(rejected) == count)
    ):
        return None
    return set(rejected)


# What a failed judge request that the verifier retried has to look like to count as a recovered grading attempt.
_HTTP_ERROR_STATUS_MIN = 400


_HTTP_ERROR_STATUS_MAX = 599


_FAILED_OPERATION_OUTCOME = "failed"


_COMPLETED_GRADE_OUTCOME = "completed"


_MODEL_REQUEST_OPERATION = "model_request"


def _observed_trial_operations(
    decision: RecoveryDecision,
    collected: CollectedEvidence | None,
    *,
    classification: FailureClassificationConfig | None = None,
    judge_recovery: dict[str, int] | None = None,
    grading_failures: list[str] | None = None,
    policy_recovery: dict[str, int] | None = None,
    verifier_recorded: list[Identity] | None = None,
    artifact_recorded: list[Identity] | None = None,
    trajectory_incomplete: dict[Identity, list[str]] | None = None,
    agent_failed_graded: list[Identity] | None = None,
) -> bool:
    """Whether every expected trial that is not a counted failure is observed: its saved answer is bound to its grading.

    Observed means a recorded grading bound to the saved answer and score: one completed verifier's grading operation
    bound to the row, its own grading record, a saved grading artifact (``GRADING_ARTIFACTS``) with the collector's
    binding, or the model's own failed answer. Only that decides coverage. Each trial's model/tool trajectory is
    joined too (its one agent invocation, turns, calls, tools and failure events), but that is observability
    evidence: a trial whose trajectory does not join is reported in ``trajectory_incomplete`` with the kinds of its
    missing evidence (``_trajectory_kinds``), and it is still observed.

    Join observed model/tool operations and the outer verifier invocation for every expected trial.

    A trial whose verifier recorded no grading operation and no grading record of its own is observed through a
    saved grading artifact (``GRADING_ARTIFACTS``) or through the model's own failed answer the benchmark's rule
    scored (``_model_failure``); those trials go to ``artifact_recorded``, and the verifier's captured calls are its
    own. An environment reward record stands in for a missing verifier invocation.

    A source-reviewed programmatic grading operation must bind the saved response and score. A verifier that
    recorded no grading operation and owns no model call is observed through its own grading record instead
    (``_verifier_recorded``); those trials go to ``verifier_recorded``. Empty captured model calls or a reward
    alone never establish grading coverage; old or uninstrumented verifiers remain unknown.
    Recovered grading attempts are reported separately and do not count toward the trial-health threshold;
    every failed attempt must join the same completed, result-bound grading dependency. A policy request retried
    inside one completed operation is recovered the same way (``policy_recovery`` receives its counts): each failed
    attempt is an event of that operation and of the row, and the answer is the final attempt's. So is a policy
    request refused for length and answered after an output-budget refit in the same call (``_refitted_refusal``),
    though it is not counted in ``policy_recovery``.
    """
    classification = decision_classification(decision, classification)
    decision = _health_view(decision)
    from nemo_gym.core.episode_context import maybe_rollout_id_from_run_body

    # A settled model failure (MODEL_FINAL) or a rollout that ended on a failed policy request is a counted trial
    # failure with its recorded kind; only the other trials need their operations and grading observed. A row an
    # accepted partial stage omitted is no trial (``trial_population``), so it needs no observation.
    if (
        collected is None
        or not collected.quality
        or collected.quality.get("source_matches") is not True
        or decision.counts.get(IdentityState.SCORED, 0) + decision.counts.get(IdentityState.MODEL_FINAL, 0)
        != trial_population(decision)
    ):
        return False
    excluded = set(decision.identities.get(IdentityState.EXCLUDED.value, []))
    rows = (
        [row for row in collected.results if _identity(row) not in excluded] if collected.results is not None else None
    )
    expected = set(decision.identities.get(IdentityState.SCORED.value, []))
    if rows is None or len(rows) != len(expected) or {_identity(row) for row in rows} != expected:
        return False
    final_zero = final_zero_trials(decision, collected)
    provenance = collected.quality.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("resolved_config") != "read":
        return False
    servers = provenance.get("servers")
    if not isinstance(servers, dict):
        return False
    input_task_ids = {_identity(item): item.get("_ng_collected_task_id") for item in collected.materialized or []}
    populations = (set(), set(), set(), set(), set())
    grading_ids = set()
    recovered = {
        "judge_recovered_attempts": 0,
        "judge_recovered_operations": 0,
        "observed_grading_attempt_errors": 0,
        "observed_grading_failed_operations": 0,
    }
    recovered_policy = {"policy_recovered_attempts": 0, "policy_recovered_operations": 0}
    recovered_events = {}
    context_refusal_event_ids = set()
    invalid_grades = []
    recorded_trials = []
    artifact_trials = []
    incomplete: dict[Identity, list[str]] = {}
    agent_failed: list[Identity] = []

    def nonempty(value):
        return isinstance(value, str) and bool(value.strip())

    def matches(ref, call):
        meta = call["response_metadata"]
        return (
            isinstance(ref, dict)
            and (
                ref.get("model_call_id") == call["model_call_id"]
                if ref.get("model_call_id")
                else ref.get("model_ref") == meta["model_ref"] and ref.get("response_id") == meta["response_id"]
            )
            and (ref.get("model_ref") is None or ref["model_ref"] == meta["model_ref"])
            and (ref.get("response_id") is None or ref["response_id"] == meta["response_id"])
        )

    def one_recorded_failure(meta, judge_ref):
        """The call is the judge model's and records exactly one operation with one event, nothing omitted."""
        operations, report = meta["model_operations"], meta["failure_report"]
        if meta.get("model_ref") != judge_ref:
            return False
        if not isinstance(operations, list) or len(operations) != 1:
            return False
        return isinstance(report["events"], dict) and len(report["events"]) == 1 and report["omitted"] is False

    def new_call_before(call, final_started):
        """The call id is not used yet and the call started before the completed reply grading rests on."""
        if not nonempty(call["model_call_id"]) or call["model_call_id"] in populations[0]:
            return False
        started = call.get("started_at")
        return isinstance(started, (int, float)) and started < final_started

    def exactly_one_attempt(operation, status):
        """The operation failed after one HTTP attempt, or after one terminal transport failure and no response.

        The client counts a transport failure inside the same retry-loop entry, so one recorded event is the whole
        operation. Any further attempt would be unrecorded.
        """
        if operation.get("outcome") != _FAILED_OPERATION_OUTCOME:
            return False
        http_attempts, transport_failures = operation.get("http_attempts"), operation.get("transport_failures")
        if type(http_attempts) is not int or type(transport_failures) is not int:
            return False
        return http_attempts == 1 and transport_failures == int(status is None)

    def ids_not_used(op_id, attempt_id):
        """The operation and attempt ids are set and no other call in the run already claimed them."""
        if not nonempty(op_id) or not nonempty(attempt_id):
            return False
        return op_id not in populations[2] and attempt_id not in populations[4]

    def event_already_registered(key):
        return key in recovered_events or key in context_refusal_event_ids

    def event_matches_operation(operation, report, key, event):
        """The operation, the report and the event name the same failure, and that event was not counted before."""
        if operation.get("failure_id") != key or report["failure_id"] != key:
            return False
        if not isinstance(event, dict) or key != event.get("event_id") or event_already_registered(key):
            return False
        if event.get("attempt_id") != operation.get("final_attempt_id"):
            return False
        return event.get("operation_id") == operation.get("operation_id")

    def is_http_error_status(status):
        """The status is an integer HTTP error status (client or server error)."""
        return type(status) is int and _HTTP_ERROR_STATUS_MIN <= status <= _HTTP_ERROR_STATUS_MAX

    def is_model_request_error(event, status):
        """The event is a failed model request with no cause, and its HTTP status (if any) is an error status."""
        is_model_request = (
            event.get("boundary") == FailureBoundary.MODEL
            and event.get("operation") == _MODEL_REQUEST_OPERATION
            and event.get("failure_kind") == MODEL_REQUEST_ERROR
        )
        return is_model_request and event.get("cause_id") is None and (status is None or is_http_error_status(status))

    def failed_judge_attempt(call, judge_ref, final_started):
        """Decide whether a failed judge request that the verifier retried counts as a recovered grading attempt.

        The verifier sent a request to the judge model, it failed, and the verifier sent it again; the grade rests on
        the later completed reply (started at ``final_started``). The failed request counts only when it is wholly
        recorded: one failed operation with one event, to the judge model, started before the completed reply, and
        sharing no id with another call in the run. Anything less could hide a retry we cannot vouch for.

        Returns ``(event_id, event, operation_id, attempt_id)`` for a counted attempt, otherwise None.
        """
        meta = call["response_metadata"]
        if not one_recorded_failure(meta, judge_ref) or not new_call_before(call, final_started):
            return None
        operation = meta["model_operations"][0]
        report = meta["failure_report"]
        ((key, event),) = report["events"].items()
        op_id, attempt_id = operation.get("operation_id"), operation.get("final_attempt_id")
        status = event.get("http_status") if isinstance(event, dict) else None
        if not exactly_one_attempt(operation, status) or not ids_not_used(op_id, attempt_id):
            return None
        if not event_matches_operation(operation, report, key, event) or not is_model_request_error(event, status):
            return None
        return key, event, op_id, attempt_id

    def recovered_judge_attempt(call, judge_calls):
        """Find the recovered attempt this retried call is, by trying each completed judge call as its successor.

        Only a completed call with a usable start time can order a retry. Timestamps are read here and nowhere
        else, so a grading without retries needs none. Returns what ``failed_judge_attempt`` returns, or None.
        """
        for judge in judge_calls:
            started = judge.get("started_at")
            if type(started) not in (int, float) or not math.isfinite(started):
                continue
            found = failed_judge_attempt(call, judge["response_metadata"]["model_ref"], started)
            if found is not None:
                return found
        return None

    def retried_judge_attempts(retried, judge_calls, calls):
        """Join each retried owned call to its captured call and its recovered attempt, or None if any cannot be."""
        claimed, attempts = list(judge_calls), []
        for ref in retried:
            hit = [call for call in calls if matches(ref, call)]
            if len(hit) != 1 or any(hit[0] is seen for seen in claimed):
                return None
            found = recovered_judge_attempt(hit[0], judge_calls)
            if found is None:
                return None
            claimed.append(hit[0])
            attempts.append((hit[0], *found))
        return attempts

    def is_already_registered(failed, key, op_id, attempt_id):
        """The failed call, its operation, its attempt or its event was already registered in this run."""
        return (
            failed["model_call_id"] in populations[0]
            or op_id in populations[2]
            or attempt_id in populations[4]
            or event_already_registered(key)
        )

    def terminal_context_refusals(row, calls, terminal):
        """Join the policy's contiguous context refusals leading to an independently graded terminal refusal."""
        observed = row["ng_trial_observations"]
        invocations = observed.get("invocations")
        policy = row.get("ng_policy_model_server")
        if (
            not isinstance(invocations, list)
            or len(invocations) != 1
            or not isinstance(calls, list)
            or len(calls) < 2
            or _last_captured_call(calls) is not terminal
            or not nonempty(policy)
            or not _policy_call(row, terminal)
        ):
            return {}
        invocation = invocations[0]
        if not isinstance(invocation, dict) or invocation.get("status") != "failed":
            return {}
        refs = invocation.get("model_calls")
        if not isinstance(refs, list) or not refs:
            return {}
        model = terminal["response_metadata"]["model_ref"]
        saved = row.get(FAILURE_EVENTS, {})
        refusals = {}
        call_ids, operation_ids, attempt_ids = set(), set(), set()
        next_start = math.inf
        for call in reversed(calls):
            meta = call.get("response_metadata") if isinstance(call, dict) else None
            if _length_refusal_kind(meta) != MODEL_CONTEXT_LIMIT:
                break
            start = call.get("started_at")
            call_id = call.get("model_call_id")
            if (
                type(start) not in (int, float)
                or not math.isfinite(start)
                or start >= next_start
                or not nonempty(call_id)
                or sum(
                    isinstance(ref, dict) and ref.get("model_call_id") == call_id and matches(ref, call)
                    for ref in refs
                )
                != 1
                or meta.get("status_code") != 400
                or meta.get("upstream_status_code") != 400
                or meta.get("model_ref") != model
            ):
                return {}
            operations, report = meta.get("model_operations"), meta.get("failure_report")
            events = report.get("events") if isinstance(report, dict) else None
            if (
                not isinstance(operations, list)
                or len(operations) != 1
                or not isinstance(events, dict)
                or len(events) != 1
                or report.get("omitted") is not False
            ):
                return {}
            (operation,) = operations
            if not isinstance(operation, dict):
                return {}
            ((event_id, event),) = events.items()
            op_id, attempt_id = operation.get("operation_id"), operation.get("final_attempt_id")
            http_status = event.get("http_status") if isinstance(event, dict) else None
            saved_event = saved.get(event_id)
            if (
                not nonempty(event_id)
                or not ids_not_used(op_id, attempt_id)
                or is_already_registered(call, event_id, op_id, attempt_id)
                or not exactly_one_attempt(operation, 400)
                or not event_matches_operation(operation, report, event_id, event)
                or not is_model_request_error(event, http_status)
                or http_status != 400
                or call_id in call_ids
                or event_id in refusals
                or op_id in operation_ids
                or attempt_id in attempt_ids
                or not isinstance(saved_event, dict)
                or any(saved_event.get(key) != value for key, value in event.items())
                or classify_failure(
                    failure_kind=MODEL_CONTEXT_LIMIT,
                    stage=cast(FailureStage, event.get("stage")),
                    http_status=400,
                    config=classification,
                )
                != FailureClass.MODEL
            ):
                return {}
            refusals[event_id] = event
            call_ids.add(call_id)
            operation_ids.add(op_id)
            attempt_ids.add(attempt_id)
            next_start = start
        if len(refusals) < 2:
            return {}
        return claim_context_refusals(calls[: -len(refusals)], refusals, call_ids, operation_ids, attempt_ids)

    def claim_context_refusals(other_calls, refusals, call_ids, operation_ids, attempt_ids):
        """Claim verified context-limit refusals once, provided no other captured call shares their identifiers."""
        for call in other_calls:
            if not isinstance(call, dict):
                continue
            meta = call.get("response_metadata")
            if call.get("model_call_id") in call_ids:
                return {}
            if not isinstance(meta, dict):
                continue
            report, operations = meta.get("failure_report"), meta.get("model_operations")
            events = report.get("events") if isinstance(report, dict) else None
            if isinstance(events, dict) and refusals.keys() & events.keys():
                return {}
            if isinstance(operations, list) and any(
                isinstance(operation, dict)
                and (
                    operation.get("failure_id") in refusals
                    or operation.get("operation_id") in operation_ids
                    or operation.get("final_attempt_id") in attempt_ids
                )
                for operation in operations
            ):
                return {}
        # Claim the calls only after the whole sequence has been verified.
        populations[0].update(call_ids)
        populations[2].update(operation_ids)
        populations[4].update(attempt_ids)
        context_refusal_event_ids.update(refusals)
        return refusals

    def recovered_context_refusals(row, calls, *, ended_call=None):
        """Join mid-run policy context-length refusals that a later completed call to the same policy model recovered."""
        if not isinstance(calls, list) or len(calls) < 2:
            return {}
        saved = row.get(FAILURE_EVENTS, {})
        if not isinstance(saved, dict):
            return {}
        refusals = {}
        call_ids, operation_ids, attempt_ids, claimed_indices = set(), set(), set(), set()
        for index, call in enumerate(calls):
            if not isinstance(call, dict) or call is ended_call or not _policy_call(row, call):
                continue
            meta = call.get("response_metadata")
            if _length_refusal_kind(meta) != MODEL_CONTEXT_LIMIT:
                continue
            model = meta.get("model_ref") if isinstance(meta, dict) else None
            if not isinstance(model, dict) or not nonempty(model.get("type")) or not nonempty(model.get("name")):
                return {}
            if not any(
                _is_completed_policy_call(row, later, model) and _later_call_followed(call, later)
                for later in calls[index + 1 :]
            ):
                return {}
            call_id = call.get("model_call_id")
            operations, report = meta.get("model_operations"), meta.get("failure_report")
            events = report.get("events") if isinstance(report, dict) else None
            if (
                not nonempty(call_id)
                or not isinstance(operations, list)
                or len(operations) != 1
                or not isinstance(events, dict)
                or len(events) != 1
                or report.get("omitted") is not False
            ):
                return {}
            (operation,) = operations
            if not isinstance(operation, dict):
                return {}
            ((event_id, event),) = events.items()
            op_id, attempt_id = operation.get("operation_id"), operation.get("final_attempt_id")
            http_status = event.get("http_status") if isinstance(event, dict) else None
            stage = event.get("stage") if isinstance(event, dict) else None
            saved_event = saved.get(event_id)
            if (
                not nonempty(event_id)
                or not ids_not_used(op_id, attempt_id)
                or is_already_registered(call, event_id, op_id, attempt_id)
                or not exactly_one_attempt(operation, http_status)
                or not event_matches_operation(operation, report, event_id, event)
                or not is_model_request_error(event, http_status)
                or type(http_status) is not int
                or not 400 <= http_status <= 499
                or call_id in call_ids
                or event_id in refusals
                or op_id in operation_ids
                or attempt_id in attempt_ids
                or (
                    event_id in saved
                    and (
                        not isinstance(saved_event, dict)
                        or any(saved_event.get(key) != value for key, value in event.items())
                    )
                )
                or classify_failure(
                    failure_kind=MODEL_CONTEXT_LIMIT,
                    stage=cast(FailureStage, stage) if stage in get_args(FailureStage) else None,
                    http_status=http_status,
                    config=classification,
                )
                != FailureClass.MODEL
            ):
                return {}
            refusals[event_id] = event
            call_ids.add(call_id)
            operation_ids.add(op_id)
            attempt_ids.add(attempt_id)
            claimed_indices.add(index)
        if not refusals:
            return {}
        other_calls = [other for index, other in enumerate(calls) if index not in claimed_indices]
        return claim_context_refusals(other_calls, refusals, call_ids, operation_ids, attempt_ids)

    def register_failed_attempts(failed_attempts, grade, cut_reply):
        """Register each recovered attempt once in the run's populations and count it, or False on a repeated id.

        The evidence must not contradict itself about one call, operation, attempt or event, so each attempt is
        checked against the completed dependencies and the failed calls registered before it.
        """
        for failed, key, event, op_id, attempt_id in failed_attempts:
            if is_already_registered(failed, key, op_id, attempt_id):
                return False
            populations[0].add(failed["model_call_id"])
            populations[2].add(op_id)
            populations[4].add(attempt_id)
            recovered_events[key] = event
            recovered["observed_grading_attempt_errors"] += 1
            recovered["observed_grading_failed_operations"] += 1
            if grade["outcome"] == _COMPLETED_GRADE_OUTCOME and not cut_reply:
                recovered["judge_recovered_attempts"] += 1
                recovered["judge_recovered_operations"] += 1
        return True

    def completed_once(call, *, judge=False, valid_grade=True, truncated=False, rejected=False):
        """One successful HTTP response with one completed physical attempt, ids unique in the run.

        ``truncated``: the policy's final answer that ran into its output cap (a length finish on an incomplete or
        chat response); the model answered, so it is a model fault the trial gate counts, not missing evidence.
        ``rejected``: a judge reply the verifier rejected and asked again; the grade does not rest on it, so it may be
        cut short.
        """
        meta = call["response_metadata"]
        operations, report = meta["model_operations"], meta["failure_report"]
        if truncated and not (
            meta.get("finish_reason") == "length"
            and meta.get("error_category") in (None, "incomplete")
            and (
                meta.get("response_status") == "incomplete"
                or (meta.get("dialect") == "chat" and meta.get("response_status") is None)
            )
        ):
            return False
        if (
            type(meta["status_code"]) is not int
            or not 200 <= meta["status_code"] < 300
            or (meta.get("error_category") is not None and not truncated)
            or not (
                truncated
                or meta.get("response_status") == "completed"
                or (
                    meta.get("dialect") == "chat"
                    and meta.get("response_status") is None
                    and meta.get("finish_reason") == "stop"
                )
                or (
                    judge
                    and (not valid_grade or rejected)
                    and (
                        (meta.get("dialect") == "responses" and meta.get("response_status") == "incomplete")
                        or (
                            meta.get("dialect") == "chat"
                            and meta.get("response_status") is None
                            and meta.get("finish_reason") in ("length", "content_filter")
                        )
                    )
                )
            )
            or not isinstance(operations, list)
            or not operations
            or not isinstance(report["events"], dict)
            or report["omitted"] is not False
            or report["failure_id"] is not None
        ):
            return False
        if judge and (len(operations) > 1 or report["events"]):
            events = report["events"]
            used = set()
            failed_operations = 0
            for number, operation in enumerate(operations):
                final = number == len(operations) - 1
                op_id, attempt_id = operation.get("operation_id"), operation.get("final_attempt_id")
                attempts = operation.get("http_attempts")
                transport = operation.get("transport_failures")
                if (
                    not nonempty(op_id)
                    or not nonempty(attempt_id)
                    or op_id in populations[2]
                    or attempt_id in populations[4]
                    or operation.get("outcome") != ("completed" if final else "failed")
                    or type(attempts) is not int
                    or attempts < 1
                    or type(transport) is not int
                    or not 0 <= transport <= attempts
                    or any(
                        type(operation.get(key)) not in (int, float)
                        or not math.isfinite(operation[key])
                        or operation[key] < 0
                        for key in ("retry_wait_s", "request_elapsed_ms")
                    )
                ):
                    return False
                owned = {
                    key: event
                    for key, event in events.items()
                    if isinstance(event, dict) and event.get("operation_id") == op_id
                }
                # A failed HTTP attempt or a transport failure (no HTTP status) before the final attempt is its own
                # recorded event of this operation, as for a policy request.
                if len(owned) != attempts - int(final) + transport or transport != sum(
                    event.get("http_status") is None for event in owned.values()
                ):
                    return False
                ids = set()
                for key, event in owned.items():
                    eid = event.get("attempt_id")
                    if (
                        key != event.get("event_id")
                        or not nonempty(key)
                        or not nonempty(eid)
                        or eid in ids
                        or eid in populations[4]
                        or key in used
                        or event_already_registered(key)
                        or event.get("boundary") != "model"
                        or event.get("operation") != "model_request"
                        or event.get("failure_kind") != "model_request_error"
                        or event.get("cause_id") is not None
                        or not (
                            event.get("http_status") is None
                            or (type(event["http_status"]) is int and 400 <= event["http_status"] <= 599)
                        )
                    ):
                        return False
                    ids.add(eid)
                    used.add(key)
                if final:
                    if operation.get("failure_id") is not None or attempt_id in ids:
                        return False
                elif (
                    operation.get("failure_id") not in owned
                    or owned[operation["failure_id"]].get("attempt_id") != attempt_id
                ):
                    return False
                if owned:
                    failed_operations += 1
                populations[2].add(op_id)
                populations[4].update(ids | {attempt_id})
            if used != set(events):
                return False
            if not all(
                nonempty(value)
                for value in (
                    call["model_call_id"],
                    meta["model_ref"]["type"],
                    meta["model_ref"]["name"],
                    meta["response_id"],
                )
            ):
                return False
            identity = (meta["model_ref"]["type"], meta["model_ref"]["name"], meta["response_id"])
            if call["model_call_id"] in populations[0] or identity in populations[1]:
                return False
            populations[0].add(call["model_call_id"])
            populations[1].add(identity)
            recovered_events.update(events)
            recovered["observed_grading_attempt_errors"] += len(used)
            recovered["observed_grading_failed_operations"] += failed_operations
            if valid_grade:
                recovered["judge_recovered_attempts"] += len(used)
                recovered["judge_recovered_operations"] += failed_operations
            return True
        refitted = None if judge or not _policy_call(row, call) else _refitted_refusal(call)
        if refitted is not None:
            # A policy request refused for length and answered after an output-budget refit in this same call.
            identity = (meta["model_ref"]["type"], meta["model_ref"]["name"], meta["response_id"])
            op_ids = {operation["operation_id"] for operation in operations}
            attempt_ids = {operation["final_attempt_id"] for operation in operations}
            if (
                not all(nonempty(value) for value in (call["model_call_id"], *identity))
                or call["model_call_id"] in populations[0]
                or identity in populations[1]
                or op_ids & populations[2]
                or attempt_ids & populations[4]
                or any(event_already_registered(key) for key in refitted[1])
            ):
                return False
            populations[0].add(call["model_call_id"])
            populations[1].add(identity)
            populations[2].update(op_ids)
            populations[4].update(attempt_ids)
            recovered_events.update(refitted[1])
            # Not a retry in one operation: the run's counters never count a refit (``output_budget_refits`` does).
            return True
        if len(operations) != 1:
            return False
        operation = operations[0]
        events = report["events"]
        attempts, transport = operation["http_attempts"], operation["transport_failures"]
        if (
            operation["outcome"] != "completed"
            or operation["failure_id"] is not None
            or type(attempts) is not int
            or attempts < 1
            or type(transport) is not int
            or transport < 0
            # Every failed attempt before the final one is its own recorded event of this operation.
            or len(events) != attempts - 1 + transport
            or not all(
                nonempty(value)
                for value in (
                    call["model_call_id"],
                    meta["model_ref"]["type"],
                    meta["model_ref"]["name"],
                    meta["response_id"],
                    operation["operation_id"],
                    operation["final_attempt_id"],
                )
            )
        ):
            return False
        # A policy request retried inside one completed operation (a timeout, a reset or a 5xx, then an answer) is a
        # recovered attempt, not a trial failure: each failed attempt must join this operation exactly once.
        failed_ids = set()
        for key, event in events.items():
            status = event.get("http_status") if isinstance(event, dict) else None
            if (
                not isinstance(event, dict)
                or key != event.get("event_id")
                or not nonempty(event.get("attempt_id"))
                or event["attempt_id"] in failed_ids
                or event["attempt_id"] in populations[4]
                or event["attempt_id"] == operation["final_attempt_id"]
                or event_already_registered(key)
                or event.get("boundary") != "model"
                or event.get("operation") != "model_request"
                or event.get("operation_id") != operation["operation_id"]
                or event.get("failure_kind") != "model_request_error"
                or event.get("cause_id") is not None
                or not (status is None or (type(status) is int and 400 <= status <= 599))
            ):
                return False
            failed_ids.add(event["attempt_id"])
        if sum(event.get("http_status") is None for event in events.values()) != transport:
            return False
        if operation["final_attempt_id"] in populations[4]:
            return False
        populations[4].add(operation["final_attempt_id"])
        values = (
            call["model_call_id"],
            (meta["model_ref"]["type"], meta["model_ref"]["name"], meta["response_id"]),
            operation["operation_id"],
        )
        if any(value in seen for value, seen in zip(values, populations)):
            return False
        for value, seen in zip(values, populations):
            seen.add(value)
        populations[4].update(failed_ids)
        recovered_events.update(events)
        recovered_policy["policy_recovered_attempts"] += len(events)
        recovered_policy["policy_recovered_operations"] += bool(events)
        return True

    def trajectory_complete(row, observed, calls, artifact, truncated):
        """The trial's model/tool trajectory joins its one agent invocation, turn by turn, call by call."""
        try:
            invocations, turns, tools = observed["invocations"], observed["turns"], observed["tool_calls"]
            if (
                not all(isinstance(items, list) for items in (invocations, calls, turns, tools))
                or len(invocations) != 1
                or not calls
                or len(turns) != len(calls)
                or type(observed["tool_call_count"]) is not int
                or observed["tool_call_count"] != len(tools)
                or not isinstance(observed["gaps"], list)
                or any(gap.get("code") != "resolution_unavailable" for gap in observed["gaps"])
            ):
                return False
            invocation = invocations[0]
            session = invocation["in_session"]
            task_id = row.get("materialized_task_id") if session else input_task_ids.get(_identity(row))
            if (
                type(session) is not bool
                or (session and (collected.checkpoint_enabled is not False or collected.managed_selection is None))
                or not nonempty(task_id)
                or observed["task_id"] != task_id
                or observed["rollout_id"] != maybe_rollout_id_from_run_body(row)
                or not nonempty(invocation["invocation_id"])
                or invocation["status"] != "completed"
                or invocation.get("parent_invocation_id") is not None
                or invocation.get("error_type") is not None
                or invocation.get("stop_reason") is not None
                or invocation["verification_skipped"] is not (None if session else False)
                or (session and invocation["invocation_id"] != "root")
                or len(invocation["model_calls"]) != len(calls)
            ):
                return False
            ordered = []
            for number, turn in enumerate(turns, 1):
                if (
                    turn["invocation_id"] != invocation["invocation_id"]
                    or turn["task_id"] != task_id
                    or turn["rollout_id"] != observed["rollout_id"]
                    or type(turn["turn_no"]) is not int
                    or turn["turn_no"] != number
                    or not isinstance(turn["model_calls"], list)
                    or len(turn["model_calls"]) != 1
                ):
                    return False
                joined = [call for call in calls if matches(turn["model_calls"][0], call)]
                if len(joined) != 1 or not matches(invocation["model_calls"][number - 1], joined[0]):
                    return False
                ordered.append(joined[0])
            requested = {}
            tool_by_id = {tool["tool_call_id"]: tool for tool in tools}
            if len(tool_by_id) != len(tools):
                return False
            for number, (call, turn) in enumerate(zip(ordered, turns), 1):
                if not completed_once(call, truncated=truncated and number == len(ordered)):
                    return False
                inputs, outputs = call["input_items"], call["output_items"]
                if not isinstance(inputs, list) or not isinstance(outputs, list) or not outputs:
                    return False
                # This proof joins client-executed function tools. Hosted/computer/custom operations
                # need their own runtime evidence; an assistant message beside them does not certify them.
                if any(item.get("type") not in {"message", "reasoning", "function_call"} for item in outputs) or any(
                    item.get("type") not in {None, "message", "reasoning", "function_call", "function_call_output"}
                    for item in inputs
                ):
                    return False
                consumed = [item["call_id"] for item in inputs if item.get("type") == "function_call_output"]
                if len(consumed) != len(set(consumed)) or set(consumed) != set(requested):
                    return False
                emitted = [item for item in outputs if item.get("type") == "function_call"]
                for item in emitted:
                    tool_id, name = item["call_id"], item["name"]
                    if not nonempty(tool_id) or not nonempty(name) or tool_id in requested:
                        return False
                    tool = tool_by_id.get(tool_id)
                    if (
                        tool is None
                        or tool["invocation_id"] != invocation["invocation_id"]
                        or tool["tool_name"] != name
                        or tool["status"] != "completed"
                        or tool["error_type"] is not None
                    ):
                        return False
                    requested[tool_id] = name
                # step_count is producer-specific (before/after a tool execution); the explicit tool
                # request/execution/result joins above establish coverage without reinterpreting that counter.
                if type(turn["step_count"]) is not int or turn["step_count"] < 0:
                    return False
                if number == len(ordered):
                    # A truncated or empty final answer may hold only reasoning or a cut-off message.
                    if (
                        emitted
                        or not (truncated or artifact == "model_failure")
                        and not any(
                            item.get("type") == "message"
                            and item.get("role") == "assistant"
                            and item.get("status") == "completed"
                            for item in outputs
                        )
                    ):
                        return False
                elif not emitted:
                    return False
            saved_response = row["response"]
            return (
                set(requested) == set(tool_by_id)
                and saved_response.get("id") == ordered[-1]["response_metadata"]["response_id"]
                and saved_response.get("status") == ("incomplete" if truncated else "completed")
            )
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            return False

    try:
        for row in rows:
            if _identity(row) in final_zero:
                continue
            if _scored_kind(row) is not None:
                continue  # A counted failure with its own recorded kind (``_scored_fault``), like a final zero.
            if _answer_fault(row, collected):
                # A counted model failure (``_answer_fault``), like a final zero: only its answer must be observed.
                if not _observed_incomplete_answer(row):
                    return False
                continue
            if _unparsed_judge_verdict(row):
                continue  # A counted grading fault (``_scored_fault``): its reward is no grade to observe.
            truncated = _incomplete_answer(row)
            prior_recovered_events = set(recovered_events)
            owner = _verification_owner(row, servers)
            if owner is None:
                return False
            # An agent without a resources server grades its own rollouts (verifiers_agent); it has no resources
            # server to look up, and only its own grading record can observe such a trial (below).
            resource = servers[owner] if servers[owner].get("kind") == "resources_servers" else None
            if (
                row.get(FAILURE_CLASS) is not None
                or row.get("failure_kind") is not None
                or row.get(FAILURE_ID) is not None
                or row.get("_ng_failure_events_omitted", False) is not False
                or not isinstance(row.get(FAILURE_EVENTS, {}), dict)
            ):
                return False
            observed = row["ng_trial_observations"]
            verifiers, calls = observed["verifier_invocations"], observed.get("model_calls")
            judge_calls = None
            failed_attempts = []
            single = verifiers[0] if isinstance(verifiers, list) and len(verifiers) == 1 else None
            graded = single.get("grading_operations") if isinstance(single, dict) else None
            # Without a grading operation, a saved grading artifact or the model's own failed answer records the
            # grading; the verifier's captured calls (a judge's) are then its own, never the policy's.
            artifact = None
            recorded = single is not None and _verifier_recorded(single, row, owner)
            if not graded and not recorded:
                artifact = grading_artifact(row) or ("model_failure" if _model_failure(row) else None)
            # An agent without a resources server is observed through its own grading record, or, when no verifier
            # ran, through a saved grading artifact (the environment's reward record, or the agent rubric's own saved
            # score); its own failed answer alone does not observe it.
            if resource is None and not recorded and not (artifact not in (None, "model_failure") and verifiers == []):
                return False
            if artifact is not None and single is not None and isinstance(calls, list):
                owned = single.get("model_calls")
                if not isinstance(owned, list):
                    return False
                judge_calls = []
                for ref in owned:
                    hit = [call for call in calls if matches(ref, call)]
                    if len(hit) != 1 or any(hit[0] is seen for seen in judge_calls):
                        return False
                    judge_calls.append(hit[0])
                calls = [call for call in calls if not any(call is judge for judge in judge_calls)]
            if isinstance(graded, list) and len(graded) == 1 and (graded[0] or {}).get("kind") == "llm_judge":
                # Every dependency is exactly one captured call owned by this verifier invocation, every owned call is
                # a dependency, and only the remaining calls are the policy's.
                dependencies, owned = graded[0].get("dependencies"), single.get("model_calls")
                if not dependencies or not isinstance(dependencies, list) or not isinstance(owned, list):
                    return False
                if not isinstance(calls, list):
                    return False
                judge_calls = []
                for ref in dependencies:
                    hit = [call for call in calls if matches(ref, call)]
                    if len(hit) != 1 or any(hit[0] is seen for seen in judge_calls):
                        return False
                    if sum(1 for item in owned if matches(item, hit[0])) != 1:
                        return False
                    judge_calls.append(hit[0])
                # An owned call the grading does not depend on is a judge request the verifier retried: it counts
                # as a recovered grading attempt when it failed and is wholly recorded, anything else is unknown.
                retried = [item for item in owned if not any(matches(item, call) for call in judge_calls)]
                if len(owned) - len(retried) != len(judge_calls):
                    return False
                failed_attempts = retried_judge_attempts(retried, judge_calls, calls)
                if failed_attempts is None:
                    return False
                claimed = [*judge_calls, *(failed[0] for failed in failed_attempts)]
                calls = [call for call in calls if not any(call is seen for seen in claimed)]
            # Grading coverage: the trial's one verifier (none only beside an environment reward) and how it graded.
            if not isinstance(verifiers, list) or len(verifiers) != (
                0 if not verifiers and (artifact == "environment_reward" or resource is None) else 1
            ):
                return False
            verifier = verifiers[0] if verifiers else None
            if verifier is not None and (
                verifier["status"] != "completed"
                or verifier["failure_kind"] is not None
                or _grading_sandbox_failed(verifier.get("sandbox_observations"))
                or (judge_calls is None and verifier["model_calls"] != [])
                or not nonempty(verifier["invocation_id"])
                or verifier["invocation_id"] in populations[3]
            ):
                return False
            grading = verifier.get("grading_operations") if verifier is not None else None
            if artifact is not None:
                # A saved grading artifact must be bound to the saved answer and score; the model's own failed
                # answer is a counted model failure instead.
                if artifact != "model_failure" and not _bound_answer(row):
                    return False
                # The verifier's own judge replies are part of that grading: each completed once.
                if judge_calls and not all(completed_once(call, judge=True) for call in judge_calls):
                    return False
                grade = None
                artifact_trials.append(_identity(row))
            elif judge_calls is None and _verifier_recorded(verifier, row, owner):
                grade = None
                recorded_trials.append(_identity(row))
            elif not isinstance(grading, list) or len(grading) != 1 or not isinstance(grading[0], dict):
                return False
            else:
                grade = grading[0]
            binding = row.get("_ng_collected_grading_binding")
            if grade is not None and (
                grade.get("kind") != ("programmatic_calculation" if judge_calls is None else "llm_judge")
                or grade.get("outcome")
                not in (
                    ("completed", "unknown")
                    if judge_calls is not None and grading_failures is not None
                    else ("completed",)
                )
                or (judge_calls is None and grade.get("dependencies") != [])
                or not nonempty(grade.get("operation_id"))
                or grade["operation_id"] in grading_ids
                or not isinstance(binding, str)
                or len(binding) != 64
                or grade.get("result_binding_sha256") != binding
            ):
                return False
            if grade is not None:
                grading_ids.add(grade["operation_id"])
            if verifier is not None:
                populations[3].add(verifier["invocation_id"])
            # A judge reply the verifier rejected and asked again is no verdict: the grade rests on its other replies.
            rejected = set()
            if grade is not None and judge_calls is not None:
                rejected = _rejected_judge_replies(grade, len(judge_calls))
                if rejected is None:
                    return False
            # A completed grade that rests on a judge reply cut by its output cap or a content filter has no valid
            # verdict behind it: where the caller counts those, it is an observed grading without a valid verdict.
            cut_reply = (
                grade is not None
                and judge_calls is not None
                and grade["outcome"] == "completed"
                and grading_failures is not None
                and any(_cut_judge_reply(call) for number, call in enumerate(judge_calls) if number not in rejected)
            )
            if (
                grade is not None
                and judge_calls is not None
                and not all(
                    completed_once(
                        call,
                        judge=True,
                        valid_grade=grade["outcome"] == "completed" and not cut_reply,
                        rejected=number in rejected,
                    )
                    for number, call in enumerate(judge_calls)
                )
            ):
                return False
            if not register_failed_attempts(failed_attempts, grade, cut_reply):
                return False
            if cut_reply:
                invalid_grades.append(_identity(row))
            if (
                grade is not None
                and judge_calls is not None
                and grade["outcome"] == "unknown"
                and not _unknown_grading_outcome(row)  # counted once, as ``judge_unparseable`` (``_scored_fault``)
            ):
                invalid_grades.append(_identity(row))
            # An agent invocation that says verification was skipped contradicts any recorded grading.
            if any(
                isinstance(invocation, dict) and invocation.get("verification_skipped") is True
                for invocation in (observed.get("invocations") or [])
            ):
                return False
            # A judge's call is the verifier's own: the agent never asked for it.
            agent_refs = [
                ref
                for invocation in (observed.get("invocations") or [])
                if isinstance(invocation, dict)
                for ref in (invocation.get("model_calls") or [])
            ]
            if judge_calls and any(matches(ref, call) for ref in agent_refs for call in judge_calls):
                return False
            saved_response = row.get("response")
            if not isinstance(saved_response, dict) or saved_response.get("error") is not None:
                return False
            # The agent's own run failed, yet its saved answer was graded: observed, and reported as a fact.
            if any(
                isinstance(invocation, dict) and invocation.get("status") == "failed"
                for invocation in (observed.get("invocations") or [])
            ):
                agent_failed.append(_identity(row))
            # Trajectory evidence: reported, never a coverage condition.
            if not trajectory_complete(row, observed, calls, artifact, truncated):
                incomplete[_identity(row)] = _trajectory_kinds(observed) or ["operation_join_incomplete"]
            # Every recorded model failure is accounted for: a failure is never hidden behind a graded answer.
            fresh = {key: value for key, value in recovered_events.items() if key not in prior_recovered_events}
            # A graded row whose rollout ended on the model's own failed request (its context limit, say) is a model
            # result at any reward: the verifier graded the state the model reached. That request's failure is
            # accounted for; one of an evaluation-side kind is not.
            ended = _ended_on_failed_request(row) if _reward(row) not in (None, 0) else None
            if ended is not None and _row_fault_class(row, ended[0], classification) == FailureClass.MODEL:
                report = (ended[1].get("response_metadata") or {}).get("failure_report")
                events = report.get("events") if isinstance(report, dict) else None
                if isinstance(events, dict):
                    fresh |= {key: event for key, event in events.items() if isinstance(event, dict)}
                if ended[0] == MODEL_CONTEXT_LIMIT and recorded:
                    fresh |= terminal_context_refusals(row, calls, ended[1])
            fresh |= recovered_context_refusals(row, calls, ended_call=ended[1] if ended is not None else None)
            if _unaccounted_failures(row, fresh):
                return False
    except (KeyError, TypeError, ValueError, AttributeError):
        return False
    if judge_recovery is not None:
        judge_recovery.update(recovered)
    if grading_failures is not None:
        grading_failures.extend(invalid_grades)
    if policy_recovery is not None:
        policy_recovery.update(recovered_policy)
    if verifier_recorded is not None:
        verifier_recorded.extend(recorded_trials)
    if artifact_recorded is not None:
        artifact_recorded.extend(artifact_trials)
    if trajectory_incomplete is not None:
        trajectory_incomplete.update(incomplete)
    if agent_failed_graded is not None:
        agent_failed_graded.extend(agent_failed)
    return True


# A sandbox outcome that reports the sandbox did not finish its work; "unknown" means the provider did not report one.
_SANDBOX_FAILURES = frozenset({"failed", "timeout", "oom", "sandbox_error", "cancelled"})


def _teardown_failure_only(item: Mapping) -> bool:
    """Whether a sandbox observation's only failure is its teardown: the producer records a failed close or release
    after the work as outcome ``sandbox_error`` or ``unknown`` with that cleanup error as its ``error_type``."""
    errors = item.get("cleanup_errors")
    return (
        isinstance(errors, list)
        and bool(errors)
        and item.get("outcome") in ("unknown", "sandbox_error")
        and item.get("error_type") == errors[0]
    )


def _grading_sandbox_failed(observations: Any) -> bool:
    """Whether a verifier's sandbox observations report that a grading sandbox failed, or are malformed.

    They are lifecycle evidence of the sandboxes the verification used, not a grading record: a completed or
    unreported outcome, an unconfirmed or failed teardown, a failing test command's exit code and the agent's own
    sandbox outcome do not leave a bound grading unobserved. A verifier sandbox whose outcome is a failure, or that
    records an error other than its teardown's, does.
    """
    if observations is None:
        return False
    if not isinstance(observations, list):
        return True
    return any(
        not isinstance(item, Mapping)
        or (
            item.get("role") == "verifier"
            and not _teardown_failure_only(item)
            and (item.get("outcome") in _SANDBOX_FAILURES or item.get("error_type") is not None)
        )
        for item in observations
    )


def _failed_request(call: Any) -> tuple[str, Any] | None:
    """The failure kind and HTTP status of a captured call whose final model operation failed with its own recorded
    request event, or None."""
    meta = call.get("response_metadata") if isinstance(call, dict) else None
    operations = meta.get("model_operations") if isinstance(meta, dict) else None
    report = meta.get("failure_report") if isinstance(meta, dict) else None
    events = report.get("events") if isinstance(report, dict) else None
    if not isinstance(operations, list) or not operations or not isinstance(operations[-1], dict):
        return None
    final = operations[-1]
    event = events.get(final.get("failure_id")) if isinstance(events, dict) else None
    if (
        final.get("outcome") == "failed"
        and isinstance(event, dict)
        and event.get("boundary") == "model"
        and event.get("operation") == "model_request"
        and event.get("operation_id") == final.get("operation_id")
        and isinstance(event.get("failure_kind"), str)
    ):
        return event["failure_kind"], event.get("http_status")
    return None


# The kind of a request the model server rejected, by the reason it recorded: the conversation outgrew the context
# window (the model's own limit), the request's output budget alone exceeds it, or a request parameter carries a value
# the deployment does not support (both setups the deployment cannot serve, evaluation-side).
LENGTH_REFUSAL_KINDS = {
    "context_length_exceeded": MODEL_CONTEXT_LIMIT,
    "invalid_output_token_parameter": INVALID_OUTPUT_BUDGET,
    "invalid_request_parameter": INVALID_REQUEST_PARAMETER,
}


def _length_refusal_kind(meta: Any) -> str | None:
    """The kind of a captured call rejected with HTTP 4xx on length (``LENGTH_REFUSAL_KINDS``), or None.

    The reason is the call's ``error_category`` or its ``local_response_reason``; the status is the call's own, its
    upstream's, or that of a failure event it reported. A 5xx among them is the server's fault, and an event of another
    kind than a rejected request (a transport failure) is its own cause, never the length's.
    """
    if not isinstance(meta, dict):
        return None
    kinds = {
        LENGTH_REFUSAL_KINDS[reason]
        for reason in (meta.get("error_category"), meta.get("local_response_reason"))
        if isinstance(reason, str) and reason in LENGTH_REFUSAL_KINDS
    }
    if len(kinds) != 1:
        return None
    report = meta.get("failure_report")
    events = report.get("events") if isinstance(report, dict) else None
    events = [event for event in events.values() if isinstance(event, dict)] if isinstance(events, dict) else []
    if any(event.get("failure_kind") not in (None, MODEL_REQUEST_ERROR) for event in events):
        return None
    statuses = [
        status
        for status in [
            meta.get("status_code"),
            meta.get("upstream_status_code"),
            *(event.get("http_status") for event in events),
        ]
        if type(status) is int and status >= 400
    ]
    return kinds.pop() if statuses and all(status <= 499 for status in statuses) else None


def _policy_call(row: Mapping[str, Any], call: Any) -> bool:
    """Whether a captured call is the evaluated policy's: its model is the row's policy server, or none is named."""
    policy = row.get("ng_policy_model_server")
    meta = call.get("response_metadata") if isinstance(call, dict) else None
    model = meta.get("model_ref") if isinstance(meta, dict) else None
    return not isinstance(policy, str) or (isinstance(model, dict) and model.get("name") == policy)


def _is_completed_policy_call(row: Mapping[str, Any], call: Any, model: Mapping[str, Any]) -> bool:
    """Whether ``call`` is a completed call to ``model`` (owned by the evaluated policy) with no failed outcome."""
    if not isinstance(call, dict) or not _policy_call(row, call):
        return False
    meta = call.get("response_metadata")
    if not isinstance(meta, dict) or meta.get("model_ref") != model:
        return False
    status = meta.get("status_code")
    if type(status) is not int or not 200 <= status < 300:
        return False
    if meta.get("error_category") is not None or _is_failed(meta | {"has_response": call.get("has_response")}):
        return False
    operations = meta.get("model_operations")
    report = meta.get("failure_report")
    events = report.get("events") if isinstance(report, dict) else None
    return (
        isinstance(operations, list)
        and bool(operations)
        and isinstance(operations[-1], dict)
        and operations[-1].get("outcome") == "completed"
        and operations[-1].get("failure_id") is None
        and isinstance(report, dict)
        and report.get("omitted") is False
        and report.get("failure_id") is None
        and isinstance(events, dict)
    )


def _later_call_followed(earlier: Mapping[str, Any], later: Mapping[str, Any]) -> bool:
    """Whether ``later`` started after ``earlier`` when timestamps are recorded, or both lack ``started_at``."""
    earlier_start = earlier.get("started_at")
    later_start = later.get("started_at")
    if earlier_start is None and later_start is None:
        return True
    return (
        type(earlier_start) in (int, float)
        and type(later_start) in (int, float)
        and math.isfinite(earlier_start)
        and math.isfinite(later_start)
        and later_start > earlier_start
    )


def _refitted_refusal(call: Any) -> tuple[str, dict[str, dict]] | None:
    """The context-length refusal a model call recovered by resending with a lower output budget, or None.

    A model server may answer a request the engine refused for length (HTTP 400) by lowering its output budget to fit
    and sending it again under the same model call (``output_budget_refit``), counting the prompt with one more
    operation first when the refusal does not state it and once after the answer when its token IDs lack the prompt's.
    The refusal is recovered only when the call records exactly that: its first operation failed once with its only
    event, an HTTP 400 request error, every later operation completed in one attempt, the call answered, and the refit
    lowered the budget below both the requested budget and the window. Returns the refused operation's id and its
    event, keyed by event id.
    """
    meta = call.get("response_metadata") if isinstance(call, dict) else None
    refit = meta.get("output_budget_refit") if isinstance(meta, dict) else None
    if not isinstance(refit, dict):
        return None
    operations, report = meta.get("model_operations"), meta.get("failure_report")
    events = report.get("events") if isinstance(report, dict) else None
    numbers = [refit.get(key) for key in ("requested_max_tokens", "window", "applied_max_tokens")]
    if (
        any(type(number) is not int for number in numbers)
        or not 0 < numbers[2] < min(numbers[:2])
        or meta.get("status_code") != 200
        or not (
            meta.get("response_status") == "completed"
            or (
                meta.get("dialect") == "chat"
                and meta.get("response_status") is None
                and meta.get("finish_reason") == "stop"
            )
        )
        or meta.get("error_category") is not None
        or not isinstance(operations, list)
        or len(operations) not in (2, 3, 4)
        or not all(isinstance(operation, dict) for operation in operations)
        or not isinstance(events, dict)
        or len(events) != 1
        or report.get("failure_id") is not None
        or report.get("omitted") is not False
    ):
        return None
    ((event_id, event),) = events.items()
    first, later = operations[0], operations[1:]
    ids = [operation.get(key) for key in ("operation_id", "final_attempt_id") for operation in operations]
    expected = {
        "event_id": event_id,
        "boundary": "model",
        "operation": "model_request",
        "operation_id": first.get("operation_id"),
        "attempt_id": first.get("final_attempt_id"),
        "cause_id": None,
        "failure_kind": MODEL_REQUEST_ERROR,
        "http_status": 400,
    }
    if (
        not all(isinstance(value, str) and value.strip() for value in (*ids, event_id))
        or len(set(ids)) != len(ids)
        or (first.get("outcome"), first.get("failure_id")) != ("failed", event_id)
        or any((operation.get("outcome"), operation.get("failure_id")) != ("completed", None) for operation in later)
        or any(
            type(operation.get(key)) is not int or operation[key] != count
            for operation in operations
            for key, count in (("http_attempts", 1), ("transport_failures", 0))
        )
        or not isinstance(event, dict)
        or any(event.get(key) != value for key, value in expected.items())
    ):
        return None
    return first["operation_id"], {event_id: event}


def _last_captured_call(calls: list) -> Any:
    """The call a rollout ended on, for an agent whose invocations reference none of its calls.

    The highest capture position (``call_index``, the durable append order). When every call recorded its start
    time, that call must also be the latest started; otherwise the end is ambiguous and there is none.
    """
    if not calls:
        return None
    last = calls[-1]
    starts = [call.get("started_at") if isinstance(call, dict) else None for call in calls]
    if all(type(start) in (int, float) for start in starts) and starts[-1] < max(starts):
        return None
    return last


def infrastructure_timeouts(
    decision: RecoveryDecision,
    collected: CollectedEvidence | None,
    *,
    classification: FailureClassificationConfig | None = None,
) -> set[Identity]:
    """Scored identities whose graded result is an agent timeout with a server-side fault in its window.

    A Harbor graded zero a run without a Store cannot reopen (``is_infrastructure_agent_timeout``): it stays in the
    results, and the trial gate counts it once, as ``AGENT_TIMEOUT_INFRASTRUCTURE``, an evaluation-side fault.
    """
    from nemo_gym.rollouts.rollout_recovery import is_infrastructure_agent_timeout

    scored = set(decision.identities.get(IdentityState.SCORED.value, []))
    return {
        _identity(row)
        for row in ((collected.results or []) if collected is not None else [])
        if _identity(row) in scored
        and is_infrastructure_agent_timeout(row, classification=decision_classification(decision, classification))
    }


def final_zero_trials(
    decision: RecoveryDecision,
    collected: CollectedEvidence | None,
    *,
    classification: FailureClassificationConfig | None = None,
) -> dict[Identity, str]:
    """Scored zeros with a saved policy decision or a failed final policy request, with their failure kinds.

    A consistent saved counted-zero decision retains its own registered failure kind. Otherwise, the last
    policy call of the row's one invocation ends in a failed model operation whose failure event the call
    recorded, and the row's reward is zero. Such a trial is settled as a failure under the benchmark protocol: it
    has no selectable response, and it is counted once, in the trial family. An agent that records no call of its own
    (it has no invocation, or its invocations reference none) ended on a failed request when its last captured call (``_last_captured_call``)
    failed that way; an earlier failed call is no end and stays unaccounted. The kind is keyed on the failure's HTTP
    status (``status_fault_kind``): a 5xx reply is the server's fault, and another model's 4xx rejection is
    evaluation-side. A policy whose own last call was rejected on length (``_length_refusal_kind``) ended there,
    whatever its event's kind: ``model_context_limit`` for the context window, ``invalid_output_budget`` for an output
    budget the window cannot hold. The policy's last call is its last captured one when its invocations reference
    none, since another model's capture may follow.
    """
    classification = decision_classification(decision, classification)
    scored = set(decision.identities.get(IdentityState.SCORED.value, []))
    found: dict[Identity, str] = {}
    infrastructure = infrastructure_timeouts(decision, collected, classification=classification)
    for row in (collected.results or []) if collected is not None else []:
        reward = row.get("reward")
        if _identity(row) not in scored or type(reward) not in (int, float) or reward != 0:
            continue
        if _identity(row) in infrastructure:
            continue  # Counted once, as its agent timeout's server-side fault.
        if (kind := _policy_zero_kind(row)) is not None:
            found[_identity(row)] = kind
            continue
        ended = _ended_on_failed_request(row, classification=classification)
        if ended is not None:
            found[_identity(row)] = ended[0]
    return found


def _ended_on_failed_request(
    row: Mapping[str, Any], *, classification: FailureClassificationConfig | None = None
) -> tuple[Any, Mapping[str, Any]] | None:
    """The failure kind of the request a row's rollout ended on, with that call, or None (``final_zero_trials``).

    The last policy call of the row's one invocation ended in a failed model operation whose failure event the call
    recorded, or, for an agent that recorded no call of its own, its last captured call failed that way; a policy whose
    own last call was rejected on length ended there, whatever its event's kind.
    """
    observed = row.get("ng_trial_observations")
    invocations = observed.get("invocations") if isinstance(observed, dict) else None
    # No invocation names a call: an agent that recorded no tool exchange has none at all.
    unreferenced = isinstance(invocations, list) and all(
        isinstance(item, dict) and item.get("model_calls") == [] for item in invocations
    )
    if unreferenced and isinstance(observed.get("model_calls"), list):
        own = _last_captured_call([call for call in observed["model_calls"] if _policy_call(row, call)])
        if own is not None and (refused := _length_refusal_kind(own.get("response_metadata"))):
            return refused, own
        last = _last_captured_call(observed["model_calls"])
        failed = _failed_request(last)
        if failed is not None:
            return status_fault_kind(
                failed[0], failed[1], policy=_policy_call(row, last), classification=classification
            ), last
        return None
    if not isinstance(invocations, list) or len(invocations) != 1 or not isinstance(invocations[0], dict):
        return None
    refs, calls = invocations[0].get("model_calls"), observed.get("model_calls")
    if not isinstance(refs, list) or not refs or not isinstance(refs[-1], dict) or not isinstance(calls, list):
        return None
    ref = refs[-1]
    last = [
        call
        for call in calls
        if isinstance(call, dict)
        and isinstance(call.get("response_metadata"), dict)
        and (
            call.get("model_call_id") == ref["model_call_id"]
            if ref.get("model_call_id")
            else ref.get("response_id") is not None
            and call["response_metadata"].get("response_id") == ref["response_id"]
            and call["response_metadata"].get("model_ref") == ref.get("model_ref")
        )
    ]
    meta = last[0]["response_metadata"] if len(last) == 1 else None
    if meta is not None and _policy_call(row, last[0]) and (refused := _length_refusal_kind(meta)):
        return refused, last[0]
    operations = meta.get("model_operations") if isinstance(meta, dict) else None
    report = meta.get("failure_report") if isinstance(meta, dict) else None
    if not isinstance(operations, list) or not operations or not isinstance(operations[-1], dict):
        return None
    final = operations[-1]
    events = report.get("events") if isinstance(report, dict) else None
    event = events.get(final.get("failure_id")) if isinstance(events, dict) else None
    if (
        final.get("outcome") == "failed"
        and isinstance(event, dict)
        and event.get("boundary") == "model"
        and event.get("operation") == "model_request"
        and event.get("operation_id") == final.get("operation_id")
        and isinstance(event.get("failure_kind"), str)
    ):
        return status_fault_kind(event["failure_kind"], event.get("http_status"), classification=classification), last[
            0
        ]
    return None


def _graded(row: Mapping[str, Any]) -> bool:
    """Whether the row's one verifier recorded grading operations for it that all completed with a valid verdict.

    An operation without a valid verdict does not resolve the trial; the gate's join decides whether it is a fault.
    """
    observed = row.get("ng_trial_observations")
    verifiers = observed.get("verifier_invocations") if isinstance(observed, dict) else None
    operations = (
        verifiers[0].get("grading_operations") if isinstance(verifiers, list) and len(verifiers) == 1 else None
    )
    return (
        isinstance(operations, list)
        and bool(operations)
        and all(isinstance(item, dict) and item.get("outcome") == "completed" for item in operations)
    )


def _bound_grading(row: Mapping[str, Any], collected: CollectedEvidence) -> bool:
    """Whether the row is ``_graded`` and every grading operation binds its saved answer and score, as the gate
    requires (``_ng_collected_grading_binding``), and names its rejected judge replies well (``_rejected_judge_replies``)."""
    observed = row.get("ng_trial_observations")
    binding = row.get("_ng_collected_grading_binding")
    provenance = (collected.quality or {}).get("provenance")
    servers = provenance.get("servers") if isinstance(provenance, dict) else None
    return (
        _graded(row)
        and _bound_answer(row)
        and isinstance(servers, dict)
        and _verification_owner(row, servers) is not None
        and all(
            item.get("result_binding_sha256") == binding
            and _rejected_judge_replies(item, len(item.get("dependencies") or [])) is not None
            for item in observed["verifier_invocations"][0]["grading_operations"]
        )
    )


def _bound_artifact(row: Mapping[str, Any], collected: CollectedEvidence) -> bool:
    """Whether a saved grading artifact or the model's own failed answer resolves the row, as the gate requires: only
    when its verifier recorded no grading operation, and an artifact other than the model's failed answer must bind
    the saved answer and score to its verification owner."""
    observed = row.get("ng_trial_observations")
    verifiers = observed.get("verifier_invocations") if isinstance(observed, dict) else None
    single = verifiers[0] if isinstance(verifiers, list) and len(verifiers) == 1 else None
    if isinstance(single, dict) and single.get("grading_operations"):
        return False
    if grading_artifact(row) is None:
        return _model_failure(row)
    provenance = (collected.quality or {}).get("provenance")
    servers = provenance.get("servers") if isinstance(provenance, dict) else None
    return _bound_answer(row) and isinstance(servers, dict) and _verification_owner(row, servers) is not None


def _verification_owner(row: Mapping[str, Any], servers: Mapping[str, Any]) -> str | None:
    """Resolve verification from saved routing bindings, including taskset results without ``agent_ref``.

    The environment owns a session's verification. An agent reference on a compatibility result must agree with
    a declared primary agent; without one, its explicit reference retains its existing attribution.
    An agent that grades its own rollouts names itself when neither configuration binds a resources server.
    A Harbor environment server binds none and runs the task's own verifier itself, so it names itself.
    """
    environment_name = row.get("_ng_environment_server")
    environment = servers.get(environment_name) if isinstance(environment_name, str) else None
    if (
        not isinstance(environment, dict)
        or environment.get("kind") != "environment_servers"
        or environment.get("bindings_malformed", False) is not False
        or row.get("_ng_result_type") != environment.get("implementation")
    ):
        return None
    reference = row.get("agent_ref")
    if reference is None:
        agent_name = environment.get("agent_server")
    elif isinstance(reference, dict):
        agent_name = reference.get("name")
        if environment.get("agent_server") is not None and agent_name != environment["agent_server"]:
            return None
    else:
        return None
    agent = servers.get(agent_name) if isinstance(agent_name, str) and agent_name else None
    if not isinstance(agent, dict) or agent.get("kind") != "responses_api_agents":
        return None
    owner = environment.get("resources_server")
    if owner is None:
        if environment.get("implementation") == HARBOR_ENVIRONMENT_SERVER:
            return environment_name
        if reference is None:
            return None
        owner = agent.get("resources_server")
    if owner is None:
        return agent_name
    resource = servers.get(owner) if isinstance(owner, str) and owner else None
    return owner if isinstance(resource, dict) and resource.get("kind") == "resources_servers" else None


def _verifier_recorded(verifier: Any, row: Mapping[str, Any], resources_server: Any) -> bool:
    """Whether the row's verifier saved its own grading record for it, in place of a recorded grading operation.

    The shared verify path records it only for a verify execution that completed without asking any model. It must
    name the row's resources server (or the agent, for an agent that verifies its own rollouts, or the Harbor
    environment server, which runs the task's own verifier), carry the saved score with a ``scored`` verdict and
    bind the saved response and score. A verifier that recorded a grading operation or owns a model call is judged by those, never by the record.
    """
    record = verifier.get("grading_record") if isinstance(verifier, dict) else None
    binding, reward = row.get("_ng_collected_grading_binding"), row.get("reward")
    return (
        isinstance(record, dict)
        and verifier.get("status") == "completed"
        and verifier.get("failure_kind") is None
        and verifier.get("grading_operations") is None
        and verifier.get("model_calls") == []
        and isinstance(resources_server, str)
        and bool(resources_server)
        and record.get("verifier") == resources_server
        and record.get("verdict") == "scored"
        and type(record.get("score")) in (int, float)
        and type(reward) in (int, float)
        and record["score"] == reward
        and isinstance(binding, str)
        and len(binding) == 64
        and record.get("result_binding_sha256") == binding
    )


def _recorded_by_verifier(row: Mapping[str, Any], collected: CollectedEvidence) -> bool:
    """Whether the row's one verifier invocation saved its own grading record for it (``_verifier_recorded``)."""
    provenance = (collected.quality or {}).get("provenance")
    servers = provenance.get("servers") if isinstance(provenance, dict) else None
    owner = _verification_owner(row, servers) if isinstance(servers, dict) else None
    observed = row.get("ng_trial_observations")
    verifiers = observed.get("verifier_invocations") if isinstance(observed, dict) else None
    return (
        owner is not None
        and isinstance(verifiers, list)
        and len(verifiers) == 1
        and _verifier_recorded(verifiers[0], row, owner)
    )


def _verifying_servers(collected: CollectedEvidence) -> str:
    """The resources servers the run binds, from its provenance, for an unobserved-trial reason."""
    provenance = (collected.quality or {}).get("provenance")
    servers = provenance.get("servers") if isinstance(provenance, dict) else None
    names = sorted(
        {
            str(fact["resources_server"])
            for fact in (servers.values() if isinstance(servers, dict) else ())
            if isinstance(fact, dict)
            and fact.get("kind") in {"responses_api_agents", "environment_servers"}
            and fact.get("resources_server")
        }
    )
    return ", ".join(names) if names else "a resources server the run provenance does not name"


def _health_view(decision: RecoveryDecision) -> RecoveryDecision:
    """``decision`` as the trial gate counts it: a scored row planned for a re-judge because its judge gave no verdict
    (``SCORED_UNPARSEABLE_REASON``) is a scored trial whose fault, ``judge_unparseable``, is evaluation-side. The
    recovery action is unchanged; only health reads the row as it stands until the re-judge settles it."""
    planned = {
        item.identity
        for item in decision.evidence
        if item.state == IdentityState.JUDGE_RECOVERABLE and item.reason == SCORED_UNPARSEABLE_REASON
    }
    if not planned:
        return decision
    evidence = [
        item.model_copy(update={"state": IdentityState.SCORED, "failure_kind": None, "reason": None})
        if item.identity in planned and item.state == IdentityState.JUDGE_RECOVERABLE
        else item
        for item in decision.evidence
    ]
    identities: dict[str, list[Identity]] = {}
    for item in evidence:
        identities.setdefault(item.state.value, []).append(item.identity)
    counts = {state: len(ids) for state, ids in identities.items()}
    return decision.model_copy(update={"evidence": evidence, "identities": identities, "counts": counts})


def trial_population(decision: RecoveryDecision) -> int:
    """The trial denominator: every expected trial, including repeats, failed and missing ones, less the rows an
    accepted partial stage omitted and results explicitly excluded by benchmark policy. Both are reported separately."""
    return (
        decision.expected
        - decision.counts.get(IdentityState.OMITTED, 0)
        - decision.counts.get(IdentityState.EXCLUDED, 0)
    )


def trial_counts(
    decision: RecoveryDecision,
    collected: CollectedEvidence | None,
    unobserved_identities: set[Identity] | None = None,
) -> dict[str, Any] | None:
    """Acceptance's trial counts: observed healthy, unhealthy and unobserved, over the expected trials.

    A saved grading artifact or the model's own failed answer (``grading_artifact``, ``_model_failure``) resolves a
    trial too. ``unhealthy`` are the failures the trial gate counts (``trial_faults``, model and evaluation-side). When the
    gate's observation join covers every other trial, its observed gradings without a valid verdict are unhealthy
    too and nothing is unobserved. Otherwise ``unobserved`` are the other scored trials whose verifier recorded
    neither completed grading operations bound to the saved row nor its own grading record: nothing resolved their
    grading, so they are unverified, never healthy. ``observed_healthy`` are the rest; ``verifier_recorded`` of them
    are observed only through the verifier's grading record. None until the run is complete. A caller that passes
    ``unobserved_identities`` gets the identities counted as unobserved added to it.
    """
    decision = _health_view(decision)
    trials = trial_population(decision)
    if not decision.complete or trials <= 0 or collected is None:
        return None
    unhealthy = sum(trial_faults(decision, collected).values())
    invalid_grades: list[Identity] = []
    covered: list[Identity] = []
    if _observed_trial_operations(decision, collected, grading_failures=invalid_grades, verifier_recorded=covered):
        unhealthy += len(invalid_grades)
        return {
            "observed_healthy": trials - unhealthy,
            "unhealthy": unhealthy,
            "unobserved": 0,
            "verifier_recorded": len(covered),
        }
    final_zero = final_zero_trials(decision, collected)
    scored = set(decision.identities.get(IdentityState.SCORED.value, []))
    rows = [
        row
        for row in collected.results or []
        if _identity(row) in scored and _identity(row) not in final_zero and not _scored_fault(row, collected)
    ]
    # The same per-trial evidence the gate validates: a grading bound to the saved row, the verifier's own record, or
    # a bound grading artifact. A mismatched or missing binding stays unobserved, never healthy.
    recorded = sum(1 for row in rows if not _bound_grading(row, collected) and _recorded_by_verifier(row, collected))
    artifacts = sum(
        1
        for row in rows
        if not _bound_grading(row, collected)
        and not _recorded_by_verifier(row, collected)
        and _bound_artifact(row, collected)
    )
    unbound = [row for row in rows if not _bound_grading(row, collected)]
    unobserved = len(unbound) - recorded - artifacts
    if unobserved_identities is not None:
        unobserved_identities.update(
            _identity(row)
            for row in unbound
            if not _recorded_by_verifier(row, collected) and not _bound_artifact(row, collected)
        )
    counts: dict[str, Any] = {
        "observed_healthy": trials - unhealthy - unobserved,
        "unhealthy": unhealthy,
        "unobserved": unobserved,
        "verifier_recorded": recorded,
    }
    if unobserved:
        counts["unobserved_reason"] = (
            f"no completed grading operation or grading record was recorded by the verifier "
            f"({_verifying_servers(collected)})"
        )
    return counts


def _predates_operation_observations(decision: RecoveryDecision, collected: CollectedEvidence | None) -> bool:
    """Whether every scored row was written by a Gym pin from before operation observations were recorded.

    Current pins write ``response_metadata.model_operations`` on every captured model call (a list, or null), and
    the collector reports whether the key was there (``model_operations_recorded``). Only an explicit False on every
    call of every scored row counts. A row without captured calls, or read by a collector that does not report the
    key, proves nothing, so the strict rule applies to it.
    """
    scored = set(decision.identities.get(IdentityState.SCORED.value, []))
    rows = [row for row in (collected.results or []) if _identity(row) in scored] if collected is not None else []
    if not scored or len(rows) != len(scored):
        return False
    for row in rows:
        observed = row.get("ng_trial_observations")
        calls = observed.get("model_calls") if isinstance(observed, dict) else None
        if not isinstance(calls, list) or not calls:
            return False
        for call in calls:
            meta = call.get("response_metadata") if isinstance(call, dict) else None
            if not isinstance(meta, dict) or meta.get("model_operations_recorded") is not False:
                return False
    return True


# Classification is shared with boundary policies; the gate only counts final trial outcomes.
def status_fault_kind(
    kind: Any, http_status: Any, *, policy: bool = True, classification: FailureClassificationConfig | None = None
) -> Any:
    """The shared reporting label for observed HTTP evidence; saved events remain unchanged."""
    return reporting_failure_kind(kind, http_status, policy=policy, config=classification)


UNVERIFIED_NOTE = "unverified: this withholds a pass and is no health failure"


def _health_classification(
    classification: FailureClassificationConfig | None, *, policy_timeout_counts_as_model: bool
) -> FailureClassificationConfig:
    """Express the existing timeout switch as a shared classification override."""
    config = classification or FailureClassificationConfig()
    if policy_timeout_counts_as_model:
        return config
    return config.model_copy(
        update={"by_failure_kind": config.by_failure_kind | {MODEL_POLICY_RESPONSE_TIMEOUT: FailureClass.EVALUATION}}
    )


# The reasons that say an answer ran into its output cap: a chat ``length`` finish, or a responses-API incomplete
# reason (also recorded as the call's finish reason).
CUTOFF_REASONS = frozenset({"length", "max_output_tokens", "max_tokens"})


def _answer_cut_off(response: Mapping[str, Any]) -> bool:
    """Whether the saved answer itself says it was cut off: its ``incomplete_details.reason`` is ``max_output_tokens``
    or ``max_tokens``, or its output tokens reached its ``max_output_tokens``."""
    details = response.get("incomplete_details")
    if isinstance(details, dict) and details.get("reason") in CUTOFF_REASONS - {"length"}:
        return True
    usage, cap = response.get("usage"), response.get("max_output_tokens")
    tokens = usage.get("output_tokens") if isinstance(usage, dict) else None
    return type(cap) is int and cap > 0 and type(tokens) is int and tokens >= cap


def _cut_off(row: Mapping[str, Any]) -> bool:
    """Whether the saved answer carries an actual cutoff signal, not just an incomplete status.

    The answer's ``incomplete_details.reason`` is ``max_output_tokens`` or ``max_tokens``; or the captured call that
    returned it finished for ``length`` or one of those reasons; or its output tokens reached its ``max_output_tokens``.
    """
    response = row.get("response")
    if not isinstance(response, dict):
        return False
    if _answer_cut_off(response):
        return True
    observed = row.get("ng_trial_observations")
    calls = observed.get("model_calls") if isinstance(observed, dict) else None
    return any(
        isinstance(call, dict)
        and isinstance(call.get("response_metadata"), dict)
        and call["response_metadata"].get("response_id") == response.get("id")
        and call["response_metadata"].get("finish_reason") in CUTOFF_REASONS
        for call in (calls if isinstance(calls, list) else [])
    )


def _environment_verified(row: Mapping[str, Any], collected: CollectedEvidence) -> bool:
    """Whether the row's verification owner (``_verification_owner``) is its own environment server: a Harbor
    environment server, whose verifier is the task's test script run against the sandbox the agent left. It grades
    that state whatever the final answer says, so an empty answer cut at the agent's time limit is graded too."""
    provenance = (collected.quality or {}).get("provenance")
    servers = provenance.get("servers") if isinstance(provenance, dict) else None
    environment = row.get("_ng_environment_server")
    return (
        isinstance(servers, dict) and isinstance(environment, str) and _verification_owner(row, servers) == environment
    )


def _recorded_grade(row: Mapping[str, Any], collected: CollectedEvidence | None) -> bool:
    """Whether the row's reward came from a recorded grade: completed grading operations, the verifier's own grading
    record, or a saved grading artifact (``GRADING_ARTIFACTS``). The model's own failed answer is not one."""
    return (
        _graded(row)
        # A shared record also covers an early zero returned for an empty answer; unlike an explicit grading
        # operation, its completion alone does not show that an incomplete, text-free answer was judged. A record of
        # the environment server's own verifier does (``_environment_verified``): it grades the sandbox, not the text.
        or (
            collected is not None
            and (not (_incomplete_answer(row) and _empty_answer(row)) or _environment_verified(row, collected))
            and _recorded_by_verifier(row, collected)
        )
        or grading_artifact(row) is not None
    )


def _answer_fault(row: Mapping[str, Any], collected: CollectedEvidence | None) -> str | None:
    """The model fault of a scored-zero incomplete answer.

    ``TRUNCATED_ANSWER`` when the answer carries a cutoff signal (``_cut_off``), whether the benchmark's rule or a
    recorded grade scored it zero: the cutoff is why it scored zero. Without a cutoff signal, a row whose reward came
    from a recorded grade (``_recorded_grade``) has none, as its score is its grade; otherwise ``EMPTY_ANSWER`` when it
    holds no assistant message with text (``_empty_answer``) and ``MALFORMED_ANSWER`` when it does.
    """
    if type(row.get("reward")) not in (int, float) or row["reward"] != 0 or not _incomplete_answer(row):
        return None
    if _cut_off(row):
        return TRUNCATED_ANSWER
    if _recorded_grade(row, collected):
        return None
    return EMPTY_ANSWER if _empty_answer(row) else MALFORMED_ANSWER


def _policy_zero_kind(row: Mapping[str, Any]) -> str | None:
    """A consistent applied zero keeps its own kind, without reinterpreting diagnostic requests."""
    kind = row.get("failure_kind")
    return kind if is_policy_counted_zero(row) and _known_kind(kind) else None


def _scored_kind(row: Mapping[str, Any], *, classification: FailureClassificationConfig | None = None) -> str | None:
    """The registered failure kind a scored result row records as its own outcome, keyed on its recorded HTTP status
    (``status_fault_kind``), or None. For example Harbor's graded ``agent_timeout`` is a scored main result.

    A persisted outcome decision governs metric admission, independently of fault attribution and the existing
    evaluation-health threshold. Counting a provider failure as zero does not make it a model fault or healthy.
    """
    if (kind := _policy_zero_kind(row)) is not None:
        return kind
    kind, status = _policy_evidence(row)
    return status_fault_kind(kind, status, classification=classification) if _known_kind(kind) else None


def _scored_fault(
    row: Mapping[str, Any],
    collected: CollectedEvidence | None,
    *,
    classification: FailureClassificationConfig | None = None,
) -> str | None:
    """A scored row's one counted fault: its own recorded kind (``_scored_kind``), else its answer's
    (``_answer_fault``), else ``judge_unparseable`` when its saved judge evaluation recorded no verdict
    (``_unparsed_judge_verdict``)."""
    fault = _scored_kind(row, classification=classification) or _answer_fault(row, collected)
    if fault is None and _judge_unparseable(row):
        return JUDGE_UNPARSEABLE
    return fault


def _trajectory_kinds(observed: Any) -> list[str]:
    """The kinds of trajectory evidence a trial lacks: its recorded gaps, and its agent invocations' own shape.

    Recorded gap codes other than ``resolution_unavailable`` (for example ``sandbox_lifecycle_timing_unavailable``,
    ``conversation_unavailable``, ``model_call_ownership_unavailable``), then ``model_call_requests_referenced``
    when a model call's request is only named by its ``payload_ref`` (``model_call_payloads: reference`` or
    ``none``): its input items stay in the run's capture, so its tool results cannot be joined here. Then
    ``invocation_unavailable`` or ``multiple_invocations``, ``in_session_unrecorded`` and ``invocation_<status>`` for
    an invocation that did not record a completed status. Empty when none of these is named.
    """
    if not isinstance(observed, dict):
        return ["trajectory_unavailable"]
    gaps = observed.get("gaps")
    kinds = sorted(
        {
            gap["code"]
            for gap in (gaps if isinstance(gaps, list) else [])
            if isinstance(gap, dict) and isinstance(gap.get("code"), str) and gap["code"] != "resolution_unavailable"
        }
    )
    calls = observed.get("model_calls")
    if any(
        isinstance(call, dict) and call.get("request_referenced") is True
        for call in (calls if isinstance(calls, list) else [])
    ):
        kinds.append("model_call_requests_referenced")
    invocations = observed.get("invocations")
    if not isinstance(invocations, list) or not invocations:
        return kinds + ["invocation_unavailable"]
    if len(invocations) > 1:
        kinds.append("multiple_invocations")
    statuses = sorted(
        {
            str(invocation.get("status"))
            for invocation in invocations
            if isinstance(invocation, dict) and invocation.get("status") != "completed"
        }
    )
    if any(
        isinstance(invocation, dict) and type(invocation.get("in_session")) is not bool for invocation in invocations
    ):
        kinds.append("in_session_unrecorded")
    return kinds + [f"invocation_{status}" for status in statuses]


def trajectory_evidence(incomplete: Mapping[Identity, list[str]], trials: int) -> dict[str, Any]:
    """Trials whose trajectory evidence is incomplete, over the trials, with the count of each missing kind."""
    kinds = Counter(kind for found in incomplete.values() for kind in found)
    return {"incomplete": len(incomplete), "trials": trials, "kinds": dict(sorted(kinds.items()))}


def _trajectory_text(evidence: Mapping[str, Any]) -> str:
    """``trajectory evidence incomplete: N of M (kinds: kind n, ...)``, reported and never a condition."""
    kinds = ", ".join(f"{kind} {n}" for kind, n in evidence["kinds"].items())
    return (
        f"trajectory evidence incomplete: {evidence['incomplete']} of {evidence['trials']} (kinds: {kinds}); "
        "reported, not a coverage or health condition"
    )


def _observed_incomplete_answer(row: Mapping[str, Any]) -> bool:
    """Whether a counted incomplete answer (``_answer_fault``) is the model's own observed answer.

    The trial gate counts such a row as a model failure and reports it as a response failure, so its grading is not
    joined. Its answer must still be observed: the row recorded no failure, its one agent
    invocation ended completed or incomplete (an agent marks a cut-off answer incomplete) without an error, its last
    model call is exactly one captured call that answered in one completed operation, and that call's response is
    the saved answer, or, for an agent that saves its own answer envelope (its own response id), the envelope says it
    was cut off (``_answer_cut_off``) and that call itself finished on a cutoff (``CUTOFF_REASONS``): two independent
    signals that the model's own last reply was cut. A verifier that ran must have completed: a verifier error is never
    read as the model's fault.
    """
    observed = row.get("ng_trial_observations")
    if (
        not isinstance(observed, dict)
        or row.get(FAILURE_CLASS) is not None
        or row.get("failure_kind") is not None
        or row.get(FAILURE_ID) is not None
    ):
        return False
    invocations, verifiers, calls = (
        observed.get(key) for key in ("invocations", "verifier_invocations", "model_calls")
    )
    if (
        not isinstance(invocations, list)
        or len(invocations) != 1
        or not isinstance(invocations[0], dict)
        or not isinstance(calls, list)
        or not isinstance(verifiers, list)
        or len(verifiers) > 1
    ):
        return False
    invocation = invocations[0]
    refs = invocation.get("model_calls")
    if (
        invocation.get("status") not in ("completed", "incomplete")
        or invocation.get("error_type") is not None
        or invocation.get("stop_reason") is not None
        or invocation.get("parent_invocation_id") is not None
        or not isinstance(refs, list)
        or not refs
        or not isinstance(refs[-1], dict)
    ):
        return False
    if verifiers and (
        not isinstance(verifiers[0], dict)
        or verifiers[0].get("status") != "completed"
        or verifiers[0].get("failure_kind") is not None
    ):
        return False
    ref = refs[-1]
    last = [
        call
        for call in calls
        if isinstance(call, dict)
        and isinstance(call.get("response_metadata"), dict)
        and (
            call.get("model_call_id") == ref["model_call_id"]
            if ref.get("model_call_id")
            else ref.get("response_id") is not None
            and call["response_metadata"].get("response_id") == ref["response_id"]
            and call["response_metadata"].get("model_ref") == ref.get("model_ref")
        )
    ]
    if len(last) != 1:
        return False
    meta = last[0]["response_metadata"]
    operations = meta.get("model_operations")
    status = meta.get("status_code")
    return (
        type(status) is int
        and 200 <= status < 300
        and isinstance(operations, list)
        and len(operations) == 1
        and isinstance(operations[0], dict)
        and operations[0].get("outcome") == "completed"
        and operations[0].get("failure_id") is None
        and isinstance(meta.get("response_id"), str)
        and bool(meta["response_id"])
        and (
            meta["response_id"] == (row.get("response") or {}).get("id")
            or (meta.get("finish_reason") in CUTOFF_REASONS and _answer_cut_off(row.get("response") or {}))
        )
    )


def _row_recovered_attempts(row: Mapping[str, Any], *, refits: bool = True) -> list[tuple[str, dict[str, dict]]]:
    """The row's recovered model attempts, by the completed operation that recovered them (``recovered_attempt_joins``).

    Each entry is an operation id and its failure events, keyed by event id, from one answered call of the row. For a
    policy call recovered by an output-budget refit (``_refitted_refusal``), it is the refused operation and its event;
    ``refits=False`` leaves those out.
    """

    def nonempty(value: Any) -> bool:
        return isinstance(value, str) and bool(value.strip())

    observed = row.get("ng_trial_observations")
    calls = observed.get("model_calls") if isinstance(observed, dict) else None
    saved = row.get(FAILURE_EVENTS)
    saved = saved if isinstance(saved, dict) else {}
    found: list[tuple[str, dict[str, dict]]] = []
    seen: set[str] = set()
    for call in calls if isinstance(calls, list) else []:
        refitted = _refitted_refusal(call) if _policy_call(row, call) else None
        if refitted is not None:
            op_id, owned = refitted
            if op_id not in seen and all(
                key not in saved
                or (
                    isinstance(saved[key], dict)
                    and all(saved[key].get(name) == value for name, value in event.items())
                )
                for key, event in owned.items()
            ):
                seen.add(op_id)
                if refits:
                    found.append((op_id, owned))
            continue
        meta = call.get("response_metadata") if isinstance(call, dict) else None
        report = meta.get("failure_report") if isinstance(meta, dict) else None
        events = report.get("events") if isinstance(report, dict) else None
        operations = meta.get("model_operations") if isinstance(meta, dict) else None
        status = meta.get("status_code") if isinstance(meta, dict) else None
        # The health counter's own test of an answered call: a success status and no failure recorded on it.
        if (
            not isinstance(events, dict)
            or not events
            or not isinstance(operations, list)
            or type(status) is not int
            or not 200 <= status < 400
            or _is_failed(meta | {"has_response": call.get("has_response")})
        ):
            continue
        for operation in operations:
            op_id = operation.get("operation_id") if isinstance(operation, dict) else None
            if not nonempty(op_id) or operation.get("outcome") != "completed" or op_id in seen:
                continue
            owned = {
                key: event
                for key, event in events.items()
                if isinstance(event, dict) and event.get("operation_id") == op_id
            }
            tries, transport = operation.get("http_attempts"), operation.get("transport_failures")
            answer = operation.get("final_attempt_id")
            ids = {event.get("attempt_id") for event in owned.values()}
            if (
                not owned
                or type(tries) is not int
                or type(transport) is not int
                or tries < 1
                or transport < 0
                or len(owned) != tries - 1 + transport
                or sum(event.get("http_status") is None for event in owned.values()) != transport
                or not nonempty(answer)
                or answer in ids
                or len(ids) != len(owned)
                or operation.get("failure_id") is not None
                or any(
                    key != event.get("event_id")
                    or not nonempty(event.get("attempt_id"))
                    or event.get("boundary") != "model"
                    or event.get("operation") != "model_request"
                    or event.get("failure_kind") != MODEL_REQUEST_ERROR
                    or event.get("cause_id") is not None
                    or not (
                        event.get("http_status") is None
                        or (type(event["http_status"]) is int and 400 <= event["http_status"] <= 599)
                    )
                    or (
                        key in saved
                        and (
                            not isinstance(saved[key], dict)
                            or any(saved[key].get(name) != value for name, value in event.items())
                        )
                    )
                    for key, event in owned.items()
                )
            ):
                continue
            seen.add(op_id)
            found.append((op_id, owned))
    return found


def _unaccounted_failures(row: Mapping[str, Any], recovered: Mapping[str, Any]) -> bool:
    """Whether the row recorded a model failure that no recovery accounts for.

    Every model failure event the row saved or its captured calls reported must be a recovered attempt (``recovered``: the
    events the coverage join joined, with the row's own ``_row_recovered_attempts``), a saved copy must agree with its
    call's, and every failed model operation must be one whose failure such a recovery accounts for. A trial that
    ended on its failed request is counted separately (``final_zero_trials``) and is never asked this.
    """
    joined = dict(recovered)
    for _, owned in _row_recovered_attempts(row):
        joined.update(owned)
    saved = row.get(FAILURE_EVENTS, {})
    observed = row.get("ng_trial_observations")
    calls = observed.get("model_calls") if isinstance(observed, dict) else None
    if not isinstance(saved, dict) or (calls is not None and not isinstance(calls, list)):
        return True
    for event_id, event in saved.items():
        if (
            isinstance(event, dict)
            and event.get("boundary") in FailureBoundary
            and event["boundary"] != FailureBoundary.MODEL
        ):
            # The enclosing graded result completed. Non-model observations cannot join model attempts and
            # do not contradict that outcome; a selected final failure is counted before this coverage check.
            try:
                observed = FailureEvent.model_validate(event)
            except ValidationError:
                return True
            if observed.event_id != event_id:
                return True
            continue
        if (
            event_id not in joined
            or not isinstance(event, dict)
            or any(event.get(key) != value for key, value in joined[event_id].items())
        ):
            return True
    for call in calls or []:
        meta = call.get("response_metadata") if isinstance(call, dict) else None
        if not isinstance(meta, dict):
            continue
        report = meta.get("failure_report")
        events = report.get("events") if isinstance(report, dict) else None
        if isinstance(events, dict) and any(event_id not in joined for event_id in events):
            return True
        for operation in meta.get("model_operations") or []:
            if isinstance(operation, dict) and operation.get("outcome") == "failed":
                if operation.get("failure_id") not in joined:
                    return True
    return False


def recovered_attempt_joins(decision: RecoveryDecision, collected: CollectedEvidence | None) -> dict[str, int]:
    """Failed model attempts each joined to the completed operation that recovered them, in a scored trial's own call.

    Counted like the run's observed upstream recovery (``observed_upstream_recovery``): a model-request failure event
    whose operation completed in an answered call. Here the event must be in the failure report of the same call
    whose one completed operation it names, as a failed attempt other than the answer, and the operation's attempts
    must account for every failed attempt of it (``http_attempts - 1 + transport_failures``, the HTTP-less ones being
    the transport failures). A copy the row saved must agree, and no event, attempt or operation joins twice. The
    join holds for any model the trial called (its policy, a judge or a simulated user). It says nothing about how
    the trial was graded: whether the final answer is bound to its grading is the coverage join's question
    (``_observed_trial_operations``).
    """
    scored = set(decision.identities.get(IdentityState.SCORED.value, []))
    events_seen: set[str] = set()
    attempts_seen: set[str] = set()
    operations_seen: set[str] = set()
    joined = {"attempts": 0, "operations": 0}
    for row in (collected.results or []) if collected is not None else []:
        if _identity(row) not in scored:
            continue
        # The run's counters never count a refit, so none stands in for a recovered attempt they count.
        for op_id, owned in _row_recovered_attempts(row, refits=False):
            ids = {event["attempt_id"] for event in owned.values()}
            if op_id in operations_seen or events_seen & set(owned) or attempts_seen & ids:
                continue
            events_seen.update(owned)
            attempts_seen.update(ids)
            operations_seen.add(op_id)
            joined["attempts"] += len(owned)
            joined["operations"] += 1
    return joined


def _recovered_note(joined: Mapping[str, int]) -> str:
    """``N failed model attempt(s) were retried and completed in the same operation (...)``, or empty."""
    if not joined["attempts"]:
        return ""
    return (
        f"{joined['attempts']} failed model attempt(s) in {joined['operations']} operation(s) were retried and "
        "completed in the same operation (recovered, no trial failure); "
    )


def decision_classification(
    decision: RecoveryDecision, explicit: FailureClassificationConfig | None = None
) -> FailureClassificationConfig:
    """The resolved recovery policy snapshot supplies the same mapping to all health readers."""
    if explicit is not None:
        return explicit
    saved = decision.outcome_policy or {}
    return FailureClassificationConfig.model_validate(saved.get("classification", {}))


def _row_fault_class(
    row: Mapping[str, Any], fault: str, classification: FailureClassificationConfig | None
) -> FailureClass:
    if (applied := _applied_class(row)) is not None:
        return applied
    kind, status = _policy_evidence(row)
    zero = _policy_zero_kind(row)
    kind = zero or kind
    # Only selected final evidence may provide stage/status; unrelated recovered events cannot classify a verdict.
    if zero == fault or (
        _known_kind(kind) and status_fault_kind(kind, status, classification=classification) == fault
    ):
        return classify_failure(failure_kind=kind, stage=_policy_stage(row), http_status=status, config=classification)
    ended = _ended_on_failed_request(row, classification=classification)
    if ended is not None and ended[0] == fault:
        meta = ended[1].get("response_metadata") or {}
        report, operations = meta.get("failure_report"), meta.get("model_operations")
        events = report.get("events") if isinstance(report, Mapping) else None
        last = operations[-1] if isinstance(operations, list) and operations else None
        event = (
            events.get(last.get("failure_id")) if isinstance(events, Mapping) and isinstance(last, Mapping) else None
        )
        if isinstance(event, Mapping):
            stage = event.get("stage")
            # A length refusal refines a generic or missing event kind. Otherwise keep the
            # observed kind so stage rules still precede HTTP-derived reporting labels.
            return classify_failure(
                failure_kind=fault if _length_refusal_kind(meta) == fault else event.get("failure_kind"),
                stage=cast(FailureStage, stage) if stage in get_args(FailureStage) else None,
                http_status=event.get("http_status"),
                policy=_policy_call(row, ended[1]),
                config=classification,
            )
    return classify_failure(failure_kind=fault, config=classification)


def trial_faults(
    decision: RecoveryDecision,
    collected: CollectedEvidence | None,
    *,
    attributions: Counter | None = None,
    classification: FailureClassificationConfig | None = None,
) -> Counter:
    """Count final trial failures once; classify selected outcomes, never recovered observations."""
    classification = decision_classification(decision, classification)
    decision = _health_view(decision)
    final_zero = final_zero_trials(decision, collected, classification=classification)
    infrastructure = infrastructure_timeouts(decision, collected, classification=classification)
    kinds = Counter()
    failures = {_identity(row): row for row in (collected.failures if collected else [])}
    for evidence in decision.evidence:
        if evidence.state != IdentityState.MODEL_FINAL:
            continue
        kind = status_fault_kind(evidence.failure_kind, evidence.http_status, classification=classification)
        kinds[kind] += 1
        if attributions is not None:
            applied = _applied_class(failures.get(evidence.identity, {}))
            selected = (
                applied
                if applied is not None
                else classify_failure(
                    failure_kind=evidence.failure_kind,
                    stage=evidence.stage,
                    http_status=evidence.http_status,
                    config=classification,
                )
            )
            attributions[kind, selected] += 1
    scored = set(decision.identities.get(IdentityState.SCORED.value, []))
    for row in collected.results or [] if collected is not None else []:
        identity = _identity(row)
        if identity not in scored:
            continue
        fault = (
            AGENT_TIMEOUT_INFRASTRUCTURE
            if identity in infrastructure
            else final_zero.get(identity) or _scored_fault(row, collected, classification=classification)
        )
        if fault is None:
            continue
        kinds[fault] += 1
        if attributions is not None:
            attributions[fault, _row_fault_class(row, fault, classification)] += 1
    return +kinds


def fault_report(
    kinds: Counter,
    trials: int,
    *,
    policy_timeout_counts_as_model: bool = True,
    attributions: Counter | None = None,
    classification: FailureClassificationConfig | None = None,
) -> dict[str, Any]:
    """Report shared classes separately; server is only a subcategory of evaluation."""
    config = _health_classification(classification, policy_timeout_counts_as_model=policy_timeout_counts_as_model)

    def side(found: Counter) -> dict[str, Any]:
        count = sum(found.values())
        return {"count": count, "fraction": count / trials, "kinds": dict(sorted(found.items(), key=str))}

    remaining = kinds.copy()
    classes = {failure_class: Counter() for failure_class in FailureClass}
    for (kind, attribution), count in (attributions or {}).items():
        remaining[kind] -= count
        classes[FailureClass(attribution)][kind] += count
    for kind, count in remaining.items():
        if count:
            classes[classify_failure(failure_kind=kind, config=config)][kind] += count
    evaluation = classes[FailureClass.EVALUATION]
    server_kinds = {kind: n for kind, n in evaluation.items() if is_server_failure(kind, config=config)}
    report = {
        "trials": trials,
        "evaluation": side(evaluation) | {"server": sum(server_kinds.values()), "server_kinds": server_kinds},
        "model": side(classes[FailureClass.MODEL]),
        "unknown": side(classes[FailureClass.UNKNOWN]),
    }
    return report if policy_timeout_counts_as_model else report | {"policy_timeout_counts_as_model": False}


def _fault_text(report: dict[str, Any], limit: float) -> str:
    """``evaluation-side faults: N of M (x%) is [not] below L (server S: kind n; kind n); model faults: ...``."""
    trials, evaluation, model = report["trials"], report["evaluation"], report["model"]
    server = [f"{kind} {n}" for kind, n in evaluation["kinds"].items() if kind in evaluation["server_kinds"]]
    other = [f"{kind} {n}" for kind, n in evaluation["kinds"].items() if kind not in evaluation["server_kinds"]]
    named = ([f"server {evaluation['server']}: {', '.join(server)}"] if server else []) + other
    below = "is below" if evaluation["fraction"] < limit else "is not below"
    return (
        f"evaluation-side faults: {evaluation['count']} of {trials} ({evaluation['fraction']:.2%}) {below} "
        f"{_percent(limit)}" + (f" ({'; '.join(named)})" if named else "") + f"; model faults: {model['count']} of "
        f"{trials} ({model['fraction']:.2%})"
        + (f" ({', '.join(f'{kind} {n}' for kind, n in model['kinds'].items())})" if model["kinds"] else "")
    )
