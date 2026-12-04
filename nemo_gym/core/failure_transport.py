# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Carry ``FailureReport`` data between Gym servers and into Collection's rows.

Flow for one request a Gym server serves:

1. The server middleware opens a ``RequestFailureLog`` for the request.
2. While the request runs, ``observe_failure`` adds failures that a retry may still recover from (a model
   attempt), and ``observe_reply`` adds the report each reply from another Gym server forwarded.
3. When the request ends, the middleware merges the request's own failure (if it raised) with the log and
   sends the result in the ``FailureHeader``.
4. The caller's ``raise_boundary_failure`` raises the rebuilt failure with separate HTTP details;
   ``raise_for_status`` keeps the HTTP exception compatibility path. Collection saves the report with
   ``FailureReportRow``.
"""

import json
import logging
import re
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nemo_gym.core.failure_kinds import FailureStage, is_namespaced, is_registered
from nemo_gym.core.failure_records import FailureBoundary, FailureReport
from nemo_gym.core.typed_exceptions import NgFailureEvent, failure_report_for


LOGGER = logging.getLogger(__name__)


class FailureHeader:
    """Encode a ``FailureReport`` into one reply header and decode it on the other side.

    aiohttp's client rejects a reply whose header line (name and value) is over 8190 bytes, and the caller then
    sees an unreadable error instead of the real status and body. A report whose JSON is over ``MAX_BYTES`` is
    therefore not sent: the header says ``{"omitted": true}``, and every hop above keeps that flag. The
    scored-despite-failure events of that report still travel, trimmed, beside the flag when they fit.
    """

    NAME: ClassVar[str] = "X-NG-Failure-Report"
    MAX_BYTES: ClassVar[int] = 4096
    _COMPACT_REASON_CHARS: ClassVar[int] = 200
    # A stream's headers are sent before its backend finishes, so a streamed reply carries its report as this field of
    # its terminal event instead, with the same bound and the same omitted flag.
    STREAM_FIELD: ClassVar[str] = "nemo_gym_failure_report"

    @classmethod
    def encode(cls, report: FailureReport) -> dict[str, str]:
        """The reply headers for ``report``; none when it holds nothing."""
        if not report.events and not report.omitted:
            return {}
        value = json.dumps(report.model_dump(mode="json"), ensure_ascii=True, separators=(",", ":"))
        if len(value) > cls.MAX_BYTES:
            LOGGER.warning("Failure report of %d bytes not sent; %d events omitted", len(value), len(report.events))
            value = cls._compact_value(report) or json.dumps({"omitted": True})
        return {cls.NAME: value}

    @classmethod
    def _compact_value(cls, report: FailureReport) -> str | None:
        """What an oversized report keeps: its scored-despite-failure events, trimmed, beside ``omitted``.

        Those events say the rollout was scored from a degraded path, so losing them with the rest would hide it from
        the health check. Their reasons are cut and their details and causes dropped; ``None`` when there are none or
        even these do not fit, and the report is then sent as ``{"omitted": true}`` alone.
        """
        kept = {
            event_id: event.model_copy(
                update={
                    "failure_reason": event.failure_reason[: cls._COMPACT_REASON_CHARS],
                    "exception_type": None,
                    "details": None,
                    "foreign_error": None,
                    "cause_id": None,
                }
            )
            for event_id, event in report.events.items()
            if event.operation == SCORED_DESPITE_FAILURE_OPERATION
        }
        if not kept:
            return None
        value = json.dumps(
            FailureReport(events=kept, omitted=True).model_dump(mode="json"), ensure_ascii=True, separators=(",", ":")
        )
        return value if len(value) <= cls.MAX_BYTES else None

    @classmethod
    def stream_value(cls, report: FailureReport) -> dict[str, Any] | None:
        """The ``STREAM_FIELD`` value for ``report``; ``None`` when it holds nothing."""
        encoded = cls.encode(report)
        return json.loads(encoded[cls.NAME]) if encoded else None

    @classmethod
    def decode_stream_event(cls, payload: Mapping[str, Any] | None) -> FailureReport | None:
        """The report a terminal stream event carries; ``None`` without one. An invalid value is reported as omitted."""
        if not isinstance(payload, Mapping) or cls.STREAM_FIELD not in payload:
            return None
        try:
            value = payload[cls.STREAM_FIELD]
            # The same compact size ``encode`` budgets, so a report it emitted intact is not omitted here.
            if len(json.dumps(value, ensure_ascii=True, separators=(",", ":"))) > cls.MAX_BYTES:
                return FailureReport(omitted=True)
            return _report_keeping_unknown_kinds(value)
        except (ValueError, TypeError, RecursionError):
            LOGGER.warning("Invalid %s stream field; its failure events are omitted", cls.STREAM_FIELD)
            return FailureReport(omitted=True)

    @classmethod
    def decode(cls, headers: Mapping[str, str] | None) -> FailureReport | None:
        """The report in ``headers``; ``None`` without one. An invalid value is reported as omitted."""
        value = headers.get(cls.NAME) if headers is not None else None
        if value is None:
            return None
        try:
            return _report_keeping_unknown_kinds(json.loads(value))
        except (ValueError, TypeError, RecursionError):
            LOGGER.warning("Invalid %s header; its failure events are omitted", cls.NAME)
            return FailureReport(omitted=True)


UNREGISTERED_KIND_PREFIX = "unregistered:"
"""The namespace a forwarded event keeps when its kind is not registered here (a peer on another Gym version)."""


class TransportResendHeader:
    """Carry the transport resends made while a request was served in a reply header of their own.

    A transport resend is another attempt of the same HTTP request that a retry loop starts after the attempt before
    it raised (a connection error, a timeout, or another error the loop retries), counted where it starts
    (``observe_transport_resend``), so a failure that exhausts the retry budget adds nothing. A reconnect aiohttp
    makes inside one ``request()`` call is not seen. It excludes a model
    client's retries of 429 and 5xx replies (``ModelOperationObservation.http_attempts``) and rollout retries (the run
    summary's ``retries/*``). The count stays out of ``FailureReport``, whose ``extra="forbid"`` would make a peer on an
    older version drop the whole report. A reply with no resends carries no header, and so does a Gym server older than
    the header, so the total a caller adds up is a lower bound.
    """

    NAME: ClassVar[str] = "X-NG-Transport-Resend-Count"
    # A plain decimal of at most this many digits; anything else is malformed and adds nothing.
    MAX_DIGITS: ClassVar[int] = 18

    @classmethod
    def encode(cls, count: int) -> dict[str, str]:
        """The reply headers for ``count`` resends; none for 0."""
        return {cls.NAME: str(count)} if count > 0 else {}

    @classmethod
    def decode(cls, headers: Mapping[str, str] | None) -> int:
        """The resends ``headers`` report; 0 without the header or for a malformed value."""
        raw = headers.get(cls.NAME) if isinstance(headers, Mapping) else None
        if raw is None:
            return 0
        if not (isinstance(raw, str) and raw.isascii() and raw.isdigit() and len(raw) <= cls.MAX_DIGITS):
            LOGGER.debug("Ignoring malformed %s header value %r", cls.NAME, raw)
            return 0
        return int(raw)


def _report_keeping_unknown_kinds(value: Any) -> FailureReport:
    """``value`` as a ``FailureReport``. An event whose kind this Gym does not register (a server pinned to another
    version) is kept under ``unregistered:<kind>`` instead of invalidating the whole report; any other invalid value
    still raises."""
    try:
        return FailureReport.model_validate(value)
    except ValidationError:
        events = value.get("events") if isinstance(value, Mapping) else None
        if not isinstance(events, Mapping):
            raise
        renamed = {}
        for key, event in events.items():
            kind = event.get("failure_kind") if isinstance(event, Mapping) else None
            if isinstance(kind, str) and kind and not (is_registered(kind) or is_namespaced(kind)):
                event = {**event, "failure_kind": UNREGISTERED_KIND_PREFIX + kind}
            renamed[key] = event
        return FailureReport.model_validate({**value, "events": renamed})


class ModelOperationObservation(BaseModel):
    """A terminal HTTP retry-loop observation, not proof that every operation or response body was observed."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    operation_id: str = Field(min_length=1)
    outcome: Literal["completed", "failed"]
    final_attempt_id: str | None = None
    failure_id: str | None = None
    http_attempts: int | None = Field(
        default=None,
        ge=1,
        strict=True,
        description="Entries into the HTTP request retry loop; lower transport retry failures are recorded separately.",
    )
    transport_failures: int | None = Field(default=None, ge=0, strict=True)
    retry_wait_s: float | None = Field(
        default=None,
        ge=0,
        strict=True,
        description="Retry sleep budget charged by the existing loop, in requested sleep seconds.",
    )
    request_elapsed_ms: float | None = Field(
        default=None,
        ge=0,
        strict=True,
        description="Retry-loop walltime to its terminal response/error, including waits; successful body drain is measured by the raw capture.",
    )


@dataclass
class RequestFailureLog:
    """The failures observed while one server request is served, other than the request's own failure.

    The server middleware opens one per request with ``capture``; code serving the request reaches it through
    ``current``, so a retry loop deep in a client can record an attempt without threading it through calls.

    A retry loop can fail without end, so the log keeps the first ``MAX_EVENTS`` events and counts the events of
    every later report in ``dropped_events``; the report is then marked ``omitted``. A report is kept or dropped
    whole, so every kept event's causes stay in the log.
    """

    report: FailureReport = field(default_factory=FailureReport)
    model_operations: dict[str, ModelOperationObservation] = field(default_factory=dict)
    dropped_events: int = 0
    # Transport resends started while serving the request, plus those the Gym replies it received reported.
    transport_resends: int = 0

    MAX_EVENTS: ClassVar[int] = 64

    _current: ClassVar[ContextVar["RequestFailureLog | None"]] = ContextVar("ng_request_failure_log", default=None)

    @classmethod
    @contextmanager
    def capture(cls) -> Iterator["RequestFailureLog"]:
        """Make a new log current for the request being served."""
        log = cls()
        token = cls._current.set(log)
        try:
            yield log
        finally:
            cls._current.reset(token)

    @classmethod
    @contextmanager
    def operation(cls) -> Iterator["RequestFailureLog"]:
        """Make a new log current for one operation, such as a dispatched rollout, and keep what it observed.

        On exit its failures, model operations and transport resends also join the log of the request it ran in, if
        any, so opening it inside a Gym server request hides nothing from that request's reply.
        """
        enclosing = cls._current.get()
        with cls.capture() as log:
            try:
                yield log
            finally:
                if enclosing is not None:
                    enclosing.add(log.report)
                    enclosing.transport_resends += log.transport_resends
                    for operation_id, observation in log.model_operations.items():
                        previous = enclosing.model_operations.get(operation_id)
                        enclosing.model_operations[operation_id] = (
                            previous.model_copy(update=observation.model_dump(exclude_none=True))
                            if previous
                            else observation
                        )

    @classmethod
    def current(cls) -> "RequestFailureLog | None":
        """The log of the request being served, or ``None`` outside a Gym server request."""
        return cls._current.get()

    def add_saved(self, saved: object) -> None:
        """Observe a body-carried report; malformed diagnostics must not fail the operation."""
        try:
            report = _report_keeping_unknown_kinds(saved)
        except (ValueError, TypeError, RecursionError):
            LOGGER.warning("Invalid failure_report in a reply body; its failure events are omitted")
            report = FailureReport(omitted=True)
        self.add(report)

    def add(self, report: FailureReport) -> None:
        """Add ``report``'s events as observations; the log never has a ``failure_id`` of its own."""
        kept = self.report.events
        new = {key: event for key, event in report.events.items() if key not in kept}
        omitted = report.omitted
        if len(kept) + len(new) > self.MAX_EVENTS:
            if not self.dropped_events:
                LOGGER.warning(
                    "Failure log of this request is full at %d events; later events are dropped and the report is "
                    "marked omitted",
                    self.MAX_EVENTS,
                )
            self.dropped_events += len(new)
            new, omitted = {}, True
        if not new and (self.report.omitted or not omitted):
            return
        # Both maps were validated when their reports were built, and each report is closed under its causes, so
        # their union is valid. It is not checked again, which would cost the whole history on every insert.
        self.report = FailureReport.model_construct(
            failure_id=None, events=new | kept, omitted=self.report.omitted or omitted
        )

    def discard_scored_despite_failures(self, known_event_ids: Collection[str]) -> None:
        """Keep the scored-despite-failure events observed since ``known_event_ids`` as ordinary diagnostics.

        A caller that retries an attempt whose result it throws away calls this before the next attempt: what the
        discarded attempt swallowed no longer describes the result that will be scored, so it must not mark that
        result. The events stay in the report, with the operation ``DISCARDED_ATTEMPT_OPERATION``.
        """
        if not any(
            event.operation == SCORED_DESPITE_FAILURE_OPERATION and key not in known_event_ids
            for key, event in self.report.events.items()
        ):
            return
        events = {
            key: event.model_copy(update={"operation": DISCARDED_ATTEMPT_OPERATION})
            if event.operation == SCORED_DESPITE_FAILURE_OPERATION and key not in known_event_ids
            else event
            for key, event in self.report.events.items()
        }
        self.report = FailureReport.model_construct(
            failure_id=self.report.failure_id, events=events, omitted=self.report.omitted
        )

    def reply_report(self, error: BaseException | None) -> FailureReport:
        """The report for this request's reply: its own failure (``error``, ``None`` on success) and the log."""
        return failure_report_for(error).merged(self.report)


def report_for_current_request(error: BaseException | None) -> FailureReport:
    """Project the explicit Gym cause chain, preserving its origin IDs."""
    return failure_report_for(error)


def observe_model_operation(
    *,
    operation_id: str,
    outcome: Literal["completed", "failed"],
    final_attempt_id: str | None,
    failure_id: str | None = None,
    http_attempts: int | None = None,
    transport_failures: int | None = None,
    retry_wait_s: float | None = None,
    request_elapsed_ms: float | None = None,
) -> None:
    """Record the client's actual terminal outcome in the existing request observation scope."""
    log = RequestFailureLog.current()
    if log is not None:
        observation = ModelOperationObservation(
            operation_id=operation_id,
            outcome=outcome,
            final_attempt_id=final_attempt_id,
            failure_id=failure_id,
            http_attempts=http_attempts,
            transport_failures=transport_failures,
            retry_wait_s=retry_wait_s,
            request_elapsed_ms=request_elapsed_ms,
        )
        previous = log.model_operations.get(operation_id)
        # A later raise-for-status names the same outcome without measuring the retry loop again.
        log.model_operations[operation_id] = (
            previous.model_copy(update=observation.model_dump(exclude_none=True)) if previous else observation
        )


def observe_transport_resend() -> None:
    """Count one transport resend for the request being served: call as another attempt starts, not as one fails."""
    log = RequestFailureLog.current()
    if log is not None:
        log.transport_resends += 1


def observe_reported_transport_resends(headers: Mapping[str, str] | None) -> None:
    """Add the transport resends a reply from another Gym server reports. Only for Gym replies: an external endpoint
    must not add arbitrary numbers to a request's count."""
    log = RequestFailureLog.current()
    if log is not None:
        log.transport_resends += TransportResendHeader.decode(headers)


def observe_failure(error: BaseException) -> None:
    """Record ``error`` for the request being served, for example a model attempt a retry may replace."""
    log = RequestFailureLog.current()
    if log is not None:
        log.add(failure_report_for(error))


SCORED_DESPITE_FAILURE_OPERATION = "scored_despite_failure"
"""The ``operation`` of an event that ``observe_scored_despite_failure`` records, so a reader can pick these out."""


DISCARDED_ATTEMPT_OPERATION = "discarded_attempt"
"""The ``operation`` a scored-despite-failure event takes once the attempt that swallowed it was discarded."""


def observe_scored_despite_failure(
    *,
    boundary: FailureBoundary | str,
    failure_kind: str,
    failure_reason: str,
    stage: FailureStage | None = None,
) -> None:
    """Record a failure the code carried on past, for the request being served.

    A server calls this where it swallows a failure and goes on to return a normal result: a harness that crashed and
    is scored zero, a judge that was unreachable and fell back to a default reward, a step limit that ended the run.
    The outcome is unchanged. The event travels with the reply and is saved beside the row (``_ng_failure_events``),
    where the ``rollout_scored_despite_failure`` health check counts it, so such a rollout is no longer
    indistinguishable from one that was graded normally. It is not the rollout's own failure: no ``failure_id`` is set.
    """
    observe_failure(
        NgFailureEvent(
            boundary=boundary,
            failure_kind=failure_kind,
            failure_reason=failure_reason[:2000],
            operation=SCORED_DESPITE_FAILURE_OPERATION,
            stage=stage,
        )
    )


SAVED_FAILURE_REPORT_KEY = "ng_saved_failure_report"
"""The key under which a server persists the request's observed failure report beside a result it will replay."""


def with_saved_failure_report(payload: dict[str, Any]) -> dict[str, Any]:
    """``payload`` plus the current request's observed failure events, for a server that persists a result.

    A result served again from disk (a cache hit, a restored checkpoint) did not run again, so the events observed when
    it ran are saved with it and handed back by ``restore_saved_failure_report``. Nothing is added when none were
    observed, so a result without failures is saved as before.
    """
    log = RequestFailureLog.current()
    if log is None or not (log.report.events or log.report.omitted):
        return payload
    return {**payload, SAVED_FAILURE_REPORT_KEY: log.report.model_dump(mode="json")}


def restore_saved_failure_report(payload: dict[str, Any]) -> dict[str, Any]:
    """Observe the failure events saved with ``payload`` in the current request, and return it without them.

    The events keep their ids, so replaying one result any number of times adds each event once. No ``failure_id`` is
    selected: the events are diagnostics, as when they were first observed.
    """
    saved = payload.pop(SAVED_FAILURE_REPORT_KEY, None)
    log = RequestFailureLog.current()
    if saved is not None and log is not None:
        log.add_saved(saved)
    return payload


class StreamFailureReportReader:
    """Read bounded terminal SSE failure reports without changing the relayed response."""

    _MAX_LINE_BYTES: ClassVar[int] = 1 << 20
    # The terminal events of a Responses stream and of an Anthropic Messages stream.
    _TERMINAL_TYPES: ClassVar[frozenset[str]] = frozenset(
        {"response.completed", "response.incomplete", "response.failed", "message_stop", "error"}
    )
    _FIELD: ClassVar[bytes] = FailureHeader.STREAM_FIELD.encode()
    # The report field as a JSON object key: after ``{``, ``,`` or whitespace and before ``:``. Answer text that only
    # mentions the name sits inside a JSON string, where its quotes are escaped, so it never matches.
    _KEY: ClassVar[re.Pattern[bytes]] = re.compile(rb'[{,\s]"' + re.escape(_FIELD) + rb'"\s{0,8}:')
    # Bytes kept from a skipped line's end, enough to find the key across a chunk boundary.
    _KEY_TAIL: ClassVar[int] = len(_FIELD) + 12

    def __init__(self) -> None:
        self._pending = b""
        # Inside a line over ``_MAX_LINE_BYTES``: its bytes are dropped up to its newline, keeping only enough at the
        # end of ``_pending`` to find the report key across chunks. Whether that line carried the key so far.
        self._skipping = False
        self._skipped_field = False
        self.report: FailureReport | None = None

    def _merge(self, report: FailureReport) -> None:
        if self.report is None:
            self.report = report
            return
        conflict = any(
            key in self.report.events and self.report.events[key] != event for key, event in report.events.items()
        ) or bool(self.report.failure_id and report.failure_id and self.report.failure_id != report.failure_id)
        self.report = self.report.merged(report)
        if conflict:
            self.report = self.report.model_copy(update={"omitted": True})

    def feed(self, chunk: bytes) -> None:
        lines = (self._pending + chunk).split(b"\n")
        self._pending = lines.pop()
        for line in lines:
            if self._skipping:
                # The newline that ends an oversized line: the line after it is framed as usual.
                carried = self._skipped_field or self._KEY.search(line) is not None
                self._skipping = self._skipped_field = False
                if carried:
                    self._merge(FailureReport(omitted=True))
                continue
            if len(line) > self._MAX_LINE_BYTES:
                # An oversized event is not read; only one that carries a report key loses failure evidence.
                if self._KEY.search(line) is not None:
                    self._merge(FailureReport(omitted=True))
                continue
            self._read_line(line)
        if self._skipping or len(self._pending) > self._MAX_LINE_BYTES:
            self._skipping = True
            self._skipped_field = self._skipped_field or self._KEY.search(self._pending) is not None
            self._pending = self._pending[-self._KEY_TAIL :]

    def _read_line(self, line: bytes) -> None:
        if not line.startswith(b"data: ") or self._FIELD not in line:
            return
        try:
            payload = json.loads(line[len(b"data: ") :])
        except (ValueError, RecursionError):
            self._merge(FailureReport(omitted=True))
            return
        if not isinstance(payload, dict) or FailureHeader.STREAM_FIELD not in payload:
            return
        event_type = payload.get("type")
        choices = payload.get("choices")
        final_choice = isinstance(choices, list) and any(
            isinstance(choice, dict) and isinstance(choice.get("finish_reason"), str) for choice in choices
        )
        final_usage = choices == [] and isinstance(payload.get("usage"), dict)
        terminal = (isinstance(event_type, str) and event_type in self._TERMINAL_TYPES) or (
            event_type is None and (final_choice or final_usage or isinstance(payload.get("error"), dict))
        )
        if not terminal:
            self._merge(FailureReport(omitted=True))
            return
        report = FailureHeader.decode_stream_event(payload)
        if report is not None:
            self._merge(report)

    def feed_text(self, text: str) -> None:
        """Read an existing capture without copying its entire body or accepting invalid Unicode."""
        try:
            for offset in range(0, len(text), 65536):
                self.feed(text[offset : offset + 65536].encode("utf-8"))
        except UnicodeError:
            self._merge(FailureReport(omitted=True))

    def finish(self) -> FailureReport | None:
        """Close the body; an unfinished data line is not complete report evidence."""
        if self._skipping or self._pending.strip().startswith(b"data:") or self._FIELD in self._pending:
            self._merge(FailureReport(omitted=True))
        self._pending = b""
        self._skipping = self._skipped_field = False
        return self.report

    def observe(self) -> None:
        """Retain model-call observations without selecting an enclosing episode failure."""
        report = self.finish()
        log = RequestFailureLog.current()
        if log is not None and report is not None:
            log.add(report)


def observe_reply(headers: Mapping[str, str] | None) -> None:
    """Record the report a reply from another Gym server forwarded, success or failure."""
    log = RequestFailureLog.current()
    report = FailureHeader.decode(headers)
    if log is not None and report is not None:
        log.add(report)


def reply_failure_report(error: BaseException) -> FailureReport | None:
    """``error``'s explicit cause chain for the reply beside its ``EpisodeFailure``; ``None`` without events.

    The producer keeps its kind, reason, terminality and stage on the failure; a cause's kind stays on its event.
    """
    report = report_for_current_request(error)
    return report if report.events or report.omitted else None


class FailureReportRow:
    """The row keys under which Collection saves a ``FailureReport`` beside a rollout's outcome."""

    EVENTS: ClassVar[str] = "_ng_failure_events"
    FAILURE_ID: ClassVar[str] = "_ng_failure_id"
    OMITTED: ClassVar[str] = "_ng_failure_events_omitted"
    KEYS: ClassVar[tuple[str, ...]] = (EVENTS, FAILURE_ID, OMITTED)

    @classmethod
    def fields(cls, report: FailureReport) -> dict[str, Any]:
        """``report`` as row fields; none for an empty report."""
        fields: dict[str, Any] = {}
        if report.events:
            fields[cls.EVENTS] = {event_id: event.model_dump(mode="json") for event_id, event in report.events.items()}
        if report.failure_id is not None:
            fields[cls.FAILURE_ID] = report.failure_id
        if report.omitted:
            fields[cls.OMITTED] = True
        return fields

    @classmethod
    def report(cls, row: Mapping[str, Any]) -> FailureReport:
        """The report saved in ``row``; an invalid one is reported as omitted, never raised."""
        try:
            return FailureReport(
                failure_id=row.get(cls.FAILURE_ID),
                events=row.get(cls.EVENTS) or {},
                omitted=bool(row.get(cls.OMITTED)),
            )
        except ValidationError:
            LOGGER.warning("Invalid saved failure report; its failure events are omitted")
            return FailureReport(omitted=True)

    @classmethod
    def merged_into(cls, row: dict[str, Any], *reports: FailureReport) -> dict[str, Any]:
        """``row`` with ``reports`` merged into its saved report; ``row``'s own ``failure_id`` wins."""
        report = cls.report(row)
        for extra in reports:
            report = report.merged(extra)
            if report.failure_id is None and extra.failure_id is not None:
                report = report.model_copy(update={"failure_id": extra.failure_id})
        for key in cls.KEYS:
            row.pop(key, None)
        row.update(cls.fields(report))
        return row
