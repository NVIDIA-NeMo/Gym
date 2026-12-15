# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent-reported causes, independent of environment grading and retry policy."""

import re
from typing import TYPE_CHECKING, Annotated, ClassVar

from aiohttp import ClientResponseError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from nemo_gym.client.openai_client import (
    MODEL_RESPONSE_TIMEOUT_REASON,
    PERMANENT_QUOTA_CODES,
    QUOTA_EXHAUSTION_STATUS_CODES,
    _error_body_is_permanent_quota,
    _parsed_error_codes,
)
from nemo_gym.core.failure_kinds import (
    AGENT_INVALID_OUTPUT,
    AGENT_LIMIT,
    AGENT_TIMEOUT,
    FAILURE_KINDS,
    MODEL_OUTPUT_LIMIT,
    MODEL_POLICY_RESPONSE_TIMEOUT,
    MODEL_REQUEST_ERROR,
    MODEL_REQUEST_REJECTED,
    MODEL_SERVER_QUEUE_TIMEOUT,
    MODEL_TRANSPORT_ERROR,
    PROVIDER_COMMAND_OUTCOME_UNKNOWN,
    PROVIDER_INTERNAL_ERROR,
    PROVIDER_IO_TIMEOUT,
    PROVIDER_OOM_KILLED,
    PROVIDER_PROTOCOL_ERROR,
    PROVIDER_PTY_UNAVAILABLE,
    PROVIDER_REQUEST_FAILED,
    PROVIDER_STATUS_UNAVAILABLE,
    PROVIDER_UNAVAILABLE,
    FailureClassificationConfig,
    classify_failure,
    is_configuration_refusal,
)
from nemo_gym.core.failure_records import FailureBoundary, FailureEvent, FailureReport, ModelFailureDetails
from nemo_gym.core.failure_transport import FailureHeader

# Compatibility imports for existing agent/environment policy consumers.
from nemo_gym.core.outcome_policy import OutcomeAction as OutcomeAction
from nemo_gym.core.outcome_policy import OutcomePolicyConfig as OutcomePolicyConfig
from nemo_gym.core.outcome_policy import choose_action as choose_action
from nemo_gym.core.outcome_policy import failure_outcome_policy as failure_outcome_policy
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.server_runtime.base_environment_server import is_retryable_dependency_status


if TYPE_CHECKING:
    from nemo_gym.core.responses_api_types import NeMoGymResponse


AGENT_OUTCOME_METADATA_KEY = "ng_agent_outcome"
# Response metadata a harness adapter sets to "true" when the last prompt made at least as many model calls as the
# harness's own step limit allows. The harness may only ask for a final answer at that limit (OpenCode adds a note and
# still offers the tools), so the mark says the limit was reached, not how the model answered. The environment decides
# whether a marked answer is scored.
HARNESS_STEP_LIMIT_METADATA_KEY = "harness_step_limit_reached"
# An error code or type as AgentOutcome keeps it: a short lower-case token, never free text from the error body.
_ERROR_CODE_PATTERN = r"^[a-z0-9_.:-]{1,64}$"


# The kinds that name the limit which ended a run: the run's time limit, the harness's own cap on steps, and a model
# reply that stopped at its output-token limit. A harness adapter reports them on an incomplete response too.
LIMIT_FAILURE_KINDS = frozenset({AGENT_TIMEOUT, AGENT_LIMIT, MODEL_OUTPUT_LIMIT})


class AgentOutcome(BaseModel):
    """Additional evidence distinguishing causes of a failed agent response, and the limit that ended an incomplete one.

    Ordinary completion uses response.status alone. A response a limit ended is incomplete or failed, depending on the
    harness, and names the limit with one of ``LIMIT_FAILURE_KINDS`` either way. A context-limit stop likewise states
    ``model_context_limit`` on its ``incomplete`` response (``report_context_limit``). HTTP status here belongs to the
    upstream model request, not the agent endpoint's HTTP 200.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    failure_kind: str
    status_code: int | None = Field(default=None, ge=400, le=599, strict=True)
    # The error code and type of the failed upstream request (``error_body_codes``). A harness that keeps the
    # provider's error body private still states with them that, for example, the key is spent. Left out of the JSON
    # when unset, so an outcome without codes reads as before.
    error_codes: tuple[Annotated[str, Field(pattern=_ERROR_CODE_PATTERN)], ...] | None = Field(
        default=None, min_length=1, max_length=2, exclude_if=lambda value: value is None
    )

    @field_validator("failure_kind")
    @classmethod
    def require_registered_kind(cls, value: str) -> str:
        """Accept the shared vocabulary plus an explicitly undetermined cause."""
        if value != "unknown" and value not in FAILURE_KINDS:
            raise ValueError(f"Unregistered failure kind: {value}")
        return value

    @model_validator(mode="after")
    def require_request_status(self) -> "AgentOutcome":
        if (self.failure_kind == MODEL_REQUEST_ERROR) != (self.status_code is not None):
            raise ValueError("Only model_request_error requires an upstream HTTP status")
        if self.error_codes is not None and self.failure_kind != MODEL_REQUEST_ERROR:
            raise ValueError("Only model_request_error carries upstream error codes")
        return self


def error_body_codes(body: bytes | str) -> tuple[str, ...] | None:
    """The error ``code`` and ``type`` of a model provider's JSON error body, for ``AgentOutcome.error_codes``.

    They are lower-cased. A value that is not a short code, such as a sentence, is left out, so nothing else of the
    body is kept. ``None`` when the body names no code.
    """
    codes = dict.fromkeys(code.lower() for code in _parsed_error_codes(body))
    return tuple(code for code in codes if re.fullmatch(_ERROR_CODE_PATTERN, code)) or None


def reject_configuration_refusal(outcome: AgentOutcome, *, error_message: str) -> AgentOutcome:
    """``model_request_rejected`` for an HTTP 400 whose message says the run's own settings are invalid, else ``outcome``.

    An output limit above the model's cap, or a parameter the model does not accept, is refused on every call whatever
    the conversation holds: the run's configuration is at fault, so the attempt is not graded. Any other 400 stays
    ``model_request_error`` and graded, and so does a refusal that names the context window, the model's own limit.
    """
    if (
        outcome.failure_kind == MODEL_REQUEST_ERROR
        and outcome.status_code == 400
        and is_configuration_refusal(error_message)
    ):
        return AgentOutcome(failure_kind=MODEL_REQUEST_REJECTED)
    return outcome


def report_rejected_request(report: FailureReport) -> FailureReport:
    """``report`` selecting a ``model_request_rejected`` failure caused by the HTTP 400 it selected, else ``report``.

    ``reject_configuration_refusal`` changes only the outcome, and an Environment Server fails a reply whose selected
    failure disagrees with its outcome, whatever its policy. So a report that selects that model request error gains
    an agent-boundary rejection caused by it, and selects the rejection. Every original event keeps its id; a report
    that selects nothing, or something else, is unchanged.
    """
    selected = report.events.get(report.failure_id) if report.failure_id is not None else None
    if selected is None or selected.failure_kind != MODEL_REQUEST_ERROR or selected.http_status != 400:
        return report
    rejection = FailureEvent(
        boundary=FailureBoundary.AGENT,
        failure_kind=MODEL_REQUEST_REJECTED,
        failure_reason="The model endpoint refused the run's own request settings",
        stage=selected.stage,
        cause_id=selected.event_id,
    )
    return FailureReport(
        failure_id=rejection.event_id, events={**report.events, rejection.event_id: rejection}, omitted=report.omitted
    )


class AgentOutcomePolicyConfig(OutcomePolicyConfig):
    """Existing Environment Server defaults for classified failed agent responses."""

    supported_actions: ClassVar[frozenset[OutcomeAction]] = frozenset(
        {OutcomeAction.VERIFY, OutcomeAction.RETRY, OutcomeAction.FAIL}
    )
    classification: FailureClassificationConfig = Field(default_factory=FailureClassificationConfig)

    by_failure_kind: dict[str, OutcomeAction] = Field(
        default_factory=lambda: {
            AGENT_INVALID_OUTPUT: OutcomeAction.VERIFY,
            AGENT_LIMIT: OutcomeAction.VERIFY,
            # A reply that stopped at its output-token limit is the model's result as well: what it produced is
            # graded. ``agent_timeout`` on a failed response keeps the action of its failure class.
            MODEL_OUTPUT_LIMIT: OutcomeAction.VERIFY,
            MODEL_TRANSPORT_ERROR: OutcomeAction.RETRY,
            MODEL_SERVER_QUEUE_TIMEOUT: OutcomeAction.RETRY,
            # Transient sandbox-provider failures reported by an agent: the episode runs again, which is not a
            # replay of the uncertain operation inside the provider.
            **dict.fromkeys(
                (
                    PROVIDER_UNAVAILABLE,
                    PROVIDER_IO_TIMEOUT,
                    PROVIDER_STATUS_UNAVAILABLE,
                    PROVIDER_COMMAND_OUTCOME_UNKNOWN,
                    PROVIDER_PROTOCOL_ERROR,
                    PROVIDER_REQUEST_FAILED,
                    PROVIDER_INTERNAL_ERROR,
                    PROVIDER_PTY_UNAVAILABLE,
                ),
                OutcomeAction.RETRY,
            ),
            # A request the endpoint refused as invalid never reached the model: not graded, not retried.
            MODEL_REQUEST_REJECTED: OutcomeAction.FAIL,
            PROVIDER_OOM_KILLED: OutcomeAction.VERIFY,
            "unknown": OutcomeAction.RETRY,
        }
    )
    by_status_code: dict[Annotated[int, Field(ge=400, le=599)], OutcomeAction] = Field(
        default_factory=lambda: {
            **dict.fromkeys((400, 413, 422), OutcomeAction.VERIFY),
            **dict.fromkeys(filter(is_retryable_dependency_status, range(400, 600)), OutcomeAction.RETRY),
        }
    )
    default_action: OutcomeAction = OutcomeAction.FAIL


def reported_agent_outcome(response: "NeMoGymResponse") -> AgentOutcome | None:
    """The outcome that the agent stated in ``response``, or ``None`` when it stated none or a malformed one.

    An agent states its outcome as JSON under ``ng_agent_outcome`` in the response's metadata. In a ``failed``
    response the outcome names the cause of the failure, which ``report_outcome`` and ``report_sandbox_oom`` write.
    In an ``incomplete`` response it names the limit that ended the turn: ``report_context_limit`` writes
    ``model_context_limit``.
    """
    try:
        return AgentOutcome.model_validate_json((response.metadata or {}).get(AGENT_OUTCOME_METADATA_KEY, ""))
    except ValidationError:
        return None


# Statuses with which a model endpoint refuses the caller's credentials.
CREDENTIAL_REJECTION_STATUS_CODES = frozenset({401, 403})


def agent_outcome_credentials_rejected(response: "NeMoGymResponse") -> bool:
    """Whether a failed reply's outcome is a model endpoint that refused the credentials (HTTP 401 or 403).

    The outcome is a plain ``model_request_error`` with a status, and the default policy ends the episode on it like
    any other unretryable status. No retry can succeed until the credentials are fixed, so the environment reports
    ``PROVIDER_CREDENTIALS_REJECTED`` for it: the kind that makes the collector stop the evaluation with the recover
    hint (``gym eval resubmit --recover``), instead of masking the remaining tasks one by one.
    """
    outcome = reported_agent_outcome(response)
    if response.status != "failed" or outcome is None:
        return False
    return outcome.failure_kind == MODEL_REQUEST_ERROR and outcome.status_code in CREDENTIAL_REJECTION_STATUS_CODES


def agent_outcome_quota_exhausted(response: "NeMoGymResponse") -> bool:
    """Whether a failed reply's outcome is a model endpoint whose key or budget is spent.

    The outcome is a plain ``model_request_error`` with a 422 or 429 status, which the default policy grades (422)
    or retries (429). No call can succeed until the budget is raised or resets, so the environment reports
    ``PROVIDER_QUOTA_EXHAUSTED`` for it, the kind on which the collector stops the evaluation, instead of scoring
    every remaining task as 0. The outcome's ``error_codes``, or the provider's JSON error body in the reply's error
    message, must name ``budget_exceeded`` or ``insufficient_quota``.
    """
    outcome = reported_agent_outcome(response)
    if response.status != "failed" or outcome is None:
        return False
    if outcome.failure_kind != MODEL_REQUEST_ERROR or outcome.status_code not in QUOTA_EXHAUSTION_STATUS_CODES:
        return False
    if any(code in PERMANENT_QUOTA_CODES for code in outcome.error_codes or ()):
        return True
    message = response.error.message if response.error else ""
    # Agents prefix the provider's JSON error body ("Model HTTP 422: {...}"); classify the body itself.
    start = message.find("{")
    return start >= 0 and _error_body_is_permanent_quota(message[start:])


def agent_outcome_policy(
    response: "NeMoGymResponse",
    *,
    config: AgentOutcomePolicyConfig | None = None,
    classification: FailureClassificationConfig | None = None,
) -> OutcomeAction:
    """Apply configured grading/retry rules to a classified failed response.

    Unclassified legacy responses retain their existing grading behavior; malformed
    metadata is an ungraded, nonretryable failure regardless of configuration.
    """
    if response.status != "failed" or (response.metadata or {}).get(AGENT_OUTCOME_METADATA_KEY) is None:
        return OutcomeAction.VERIFY
    outcome = reported_agent_outcome(response)
    if outcome is None:
        # Keep malformed classification in the partial response for diagnosis, not scoring.
        return OutcomeAction.FAIL
    config = config or AgentOutcomePolicyConfig()
    return choose_action(
        failure_kind=outcome.failure_kind,
        http_status=outcome.status_code,
        config=config,
        failure_class=classify_failure(
            failure_kind=outcome.failure_kind,
            http_status=outcome.status_code,
            config=classification or config.classification,
        ),
    )


def confirmed_policy_response_timeout(report: FailureReport | None) -> bool:
    """Whether the selected model operation timed out after upload on every observed attempt.

    Unidentified, mixed, omitted or connecting attempts do not establish a final response timeout.
    """
    if report is None or report.omitted or report.failure_id is None:
        return False
    final = report.events.get(report.failure_id)
    if (
        final is None
        or final.boundary != FailureBoundary.MODEL
        or final.operation != "model_request"
        or not final.operation_id
        or not final.attempt_id
    ):
        return False
    observed = [
        event
        for event in report.events.values()
        if event.boundary == FailureBoundary.MODEL and event.operation == "model_request"
    ]
    # An unidentified attempt cannot be proven to belong to an earlier operation instead of the final one.
    if any(not event.operation_id or not event.attempt_id for event in observed):
        return False
    attempts = [event for event in observed if event.operation_id == final.operation_id]
    return (
        bool(attempts)
        and len({event.attempt_id for event in attempts}) == len(attempts)
        and all(
            event.attempt_id
            and isinstance(event.details, ModelFailureDetails)
            and event.details.request_upload_complete is True
            and event.failure_reason == MODEL_RESPONSE_TIMEOUT_REASON
            for event in attempts
        )
    )


def queued_policy_response_timeout(report: FailureReport | None) -> bool:
    """Whether a confirmed policy response timeout (``confirmed_policy_response_timeout``) waited in the model
    server's queue: every attempt recorded the server's queue at its timeout, with requests waiting.

    An attempt without a queue reading, or with an empty queue, keeps the timeout the model's.
    """
    if not confirmed_policy_response_timeout(report):
        return False
    final = report.events[report.failure_id]
    attempts = [
        event
        for event in report.events.values()
        if event.boundary == FailureBoundary.MODEL
        and event.operation == "model_request"
        and event.operation_id == final.operation_id
    ]
    return all(
        isinstance(event.details, ModelFailureDetails)
        and event.details.server_requests_waiting is not None
        and event.details.server_requests_waiting > 0
        for event in attempts
    )


# The classified policy-request timeout whose outcome an agent boundary selects.
POLICY_TIMEOUT_OPERATION = "agent.policy_request"


def policy_timeout_failure(error: ClientResponseError) -> NgFailureEvent | None:
    """The agent's policy-timeout failure for a failed model reply, or ``None``.

    The kind is ``MODEL_SERVER_QUEUE_TIMEOUT`` when every attempt waited in the model server's queue
    (``queued_policy_response_timeout``), else ``MODEL_POLICY_RESPONSE_TIMEOUT``.

    The reply's report must show that the final model call timed out after its upload on every attempt
    (``confirmed_policy_response_timeout``). The failure is caused by ``error``, so its reply keeps the model's
    attempts; raise it ``from error``.
    """
    report = FailureHeader.decode(error.headers)
    if not confirmed_policy_response_timeout(report):
        return None
    # Waiting in the model server's queue is that server's capacity, not the model's answer.
    queued = queued_policy_response_timeout(report)
    failure = NgFailureEvent(
        boundary=FailureBoundary.AGENT,
        failure_kind=MODEL_SERVER_QUEUE_TIMEOUT if queued else MODEL_POLICY_RESPONSE_TIMEOUT,
        failure_reason=(
            "Policy model request timed out on every attempt while the model server queued requests"
            if queued
            else "Policy model request timed out on every attempt"
        ),
        operation=POLICY_TIMEOUT_OPERATION,
        operation_id=report.events[report.failure_id].operation_id,
    )
    failure.__cause__ = error
    return failure
