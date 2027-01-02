# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a rollout returned: its reward as the verifier gave it, and the failure Gym observed, if any."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from nemo_gym.core.failure_kinds import FailureClass, FailureStage, classify_failure
from nemo_gym.core.failure_records import FailureReport
from nemo_gym.core.failure_transport import FailureReportRow
from nemo_gym.rollouts.rollout_outcomes import RolloutFailureRecord
from nemo_gym.rollouts.rollout_recovery import (
    applied_failure_class,
    failure_evidence,
    failure_stage,
    is_infrastructure_agent_timeout,
)


@dataclass(frozen=True)
class TaskFailure:
    """What Gym observed when a rollout failed. It reports; what to do about it is the caller's decision.

    `kind` is Gym's failure kind (the vocabulary is in `nemo_gym/core/failure_kinds.py`; a `<server>:<kind>` kind is an
    environment's own): the cause when the reporter named one, else `environment_server_failed` (the environment
    reported a failure without a kind) or `agent_request_failed` (the `/run` call failed). `domain` is derived from
    it.

    `attribution` says whose failure it is, by the rules `gym eval` recovery applies by default: `model` when the
    evaluated system caused it (for example `model_context_limit`, `agent_timeout` or `malformed_answer`), `evaluation`
    when the evaluation's own infrastructure did (for example `model_transport_error`, a model server's 5xx reply, a
    sandbox provider failure, or an `agent_timeout` whose window held a recorded server-side fault), and `unknown` when
    the evidence does not say (an environment's own `<server>:<kind>`, or `provider_oom_killed` with no stage). It is
    the class the reporter applied, when it saved one, else `classify_failure` of the selected failure's kind, stage
    and HTTP status. A `TaskFailure` built without one classifies `kind`, `stage` and `http_status`. `gym eval`
    reports a `model` failure as a model fault; whether it scores as zero, and whether to run it again, are the
    caller's choices, as `count_failure_classes_as_zero` and the recovery policy are for `gym eval`.

    `source` says who reported the failure. `delivery` is Gym's evidence about whether the `/run` request reached the
    agent: `not_sent` (every connection attempt was refused, so resending cannot start a second episode),
    `possibly_delivered` (it may have been processed) or `delivered`. It is the evidence to use for a retry decision;
    `terminal` is only the reporter's statement that the episode must not be attempted again, and `False` does not mean
    it is safe to retry. `stage` is where in the episode it happened, when the reporter knows. `reason`, `http_status`
    and `exception_type` are diagnostics.
    """

    kind: str
    source: Literal["environment", "collector"]
    delivery: Literal["not_sent", "possibly_delivered", "delivered"]
    stage: Optional[FailureStage] = None
    terminal: bool = False
    reason: Optional[str] = None
    http_status: Optional[int] = None
    exception_type: Optional[str] = None
    attribution: FailureClass | None = None

    def __post_init__(self) -> None:
        attribution = (
            classify_failure(failure_kind=self.kind, stage=self.stage, http_status=self.http_status)
            if self.attribution is None
            else FailureClass(self.attribution)
        )
        object.__setattr__(self, "attribution", attribution)

    @property
    def domain(self) -> str:
        """The layer that observed the failure: the part of `kind` before its first `_` or `:`.

        Names are `<domain>_<condition>` and an environment's own are `<server>:<kind>`, so `agent_run_error` is in
        `agent`, `judge_failed` in `judge` and `myenv:bad_input` in `myenv`. A name with neither, such as `cancelled`,
        is its own domain. It names a layer, not whose failure it was: `model_context_limit` and
        `model_transport_error` are both in `model`. Use `attribution` for that.
        """
        return re.split(r"[_:]", self.kind, maxsplit=1)[0]


@dataclass(frozen=True)
class RolloutOutcome:
    """One rollout's outcome: its reward as the verifier returned it, and the failure if one was reported.

    `reward` is None when no reward exists, as for a failed `/run`. Gym does not turn a failure into a score: when
    `failure.attribution` is `model`, the evaluated system caused the failure and a caller may count it as a loss;
    otherwise the failure says nothing about the system, so retry it or leave it out. A masked rollout keeps the
    reward the verifier returned. `masked` is True when the verifier says that reward is not a valid measurement of
    the evaluated system (for example a lost session reports 0 and masks it), so a caller that computes scores must
    leave masked rollouts out. A failed `/run` has no sample, so its `masked` is False and its `reward` is None.
    `prompt` and `output` are `responses_create_params.input` and `response.output` as JSON text, for display and
    debugging, or None when the result has no such shape (for example a native episode result). `raw` is Gym's own
    `/run` response (the failure record for a failed `/run`), whose keys can change: use it for debugging only.
    """

    reward: Optional[float]
    failure: Optional[TaskFailure] = None
    masked: bool = False
    prompt: Optional[str] = None
    output: Optional[str] = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)


def _raw(result: Mapping[str, Any] | RolloutFailureRecord) -> dict[str, Any]:
    return result.model_dump(mode="json") if isinstance(result, RolloutFailureRecord) else dict(result)


def _outcome(
    result: Mapping[str, Any] | RolloutFailureRecord, *, failure_report: FailureReport | None = None
) -> RolloutOutcome:
    """The typed outcome of `result`, with the failure report collection kept beside it, as `gym eval` saves both."""
    if isinstance(result, RolloutFailureRecord):
        return RolloutOutcome(
            reward=None, failure=_failure_of_record(result, failure_report=failure_report), raw=_raw(result)
        )
    kind, reason = result.get("failure_kind"), result.get("failure_reason")
    failure = None
    if kind:
        evidence = _with_report(result, failure_report)
        failure = TaskFailure(
            kind=str(kind),
            source="environment",
            delivery="delivered",
            stage=failure_stage(evidence),
            reason=None if reason is None else str(reason),
            http_status=failure_evidence(evidence)[1],
            attribution=_result_attribution(evidence),
        )
    prompt = (result.get("responses_create_params") or {}).get("input")
    output = (result.get("response") or {}).get("output")
    return RolloutOutcome(
        reward=result.get("reward"),
        failure=failure,
        masked=bool(result.get("mask_sample")),
        prompt=None if prompt is None else json.dumps(prompt, default=str),
        output=None if output is None else json.dumps(output, default=str),
        raw=_raw(result),
    )


def _result_attribution(result: Mapping[str, Any]) -> FailureClass:
    """Whose failure a result row reports, as `gym eval` recovery reads the same saved row."""
    applied = applied_failure_class(result)
    if applied is not None:
        return applied
    if is_infrastructure_agent_timeout(result):
        return FailureClass.EVALUATION
    kind, http_status = failure_evidence(result)
    return classify_failure(failure_kind=kind, stage=failure_stage(result), http_status=http_status)


def _with_report(row: Mapping[str, Any], failure_report: FailureReport | None) -> Mapping[str, Any]:
    """`row` with `failure_report` merged in as `gym eval` saves it; `row` itself when there is none."""
    if failure_report is None or (not failure_report.events and failure_report.failure_id is None):
        return row
    return FailureReportRow.merged_into(dict(row), failure_report)


def _failure_of_record(record: RolloutFailureRecord, *, failure_report: FailureReport | None = None) -> TaskFailure:
    # The fields of the failures-sidecar row `gym eval` saves for this record, which recovery classifies.
    evidence = _with_report(
        {
            "failure_kind": record.sidecar_failure_class,
            "_ng_failure_http_status": record.http_status,
            "_ng_failure_record": record.model_dump(mode="json"),
        },
        failure_report,
    )
    return TaskFailure(
        kind=record.sidecar_failure_class,
        source=record.source,
        delivery=record.delivery,
        stage=failure_stage(evidence),
        terminal=record.failure.terminal,
        reason=record.failure.failure_reason,
        http_status=failure_evidence(evidence)[1],
        exception_type=record.exception_type,
        attribution=_result_attribution(evidence),
    )
