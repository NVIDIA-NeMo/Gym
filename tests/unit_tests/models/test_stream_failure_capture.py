# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-call capture saves a failure after the keepalive events of a Messages stream as it saves it before them.

With ``stream_keepalive_s`` a streamed ``/v1/messages`` request has sent its HTTP status 200 before its backend
call ends, so a later failure reaches the client as a terminal event. The saved call then has the category, the
server fault, the status of the backend and the failure events of a call that failed before the stream opened.
"""

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from aiohttp import ClientResponseError
from fastapi import Body, FastAPI, HTTPException
from fastapi.testclient import TestClient

from nemo_gym.client.server_client import ServerClient
from nemo_gym.core.failure_kinds import FailureClass, FailureClassificationConfig
from nemo_gym.core.failure_records import FailureBoundary
from nemo_gym.core.failure_transport import FailureReportRow, observe_failure, report_for_current_request
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.models.base_responses_api_model import BaseResponsesAPIModelConfig, SimpleResponsesAPIModel
from nemo_gym.rollouts.model_calls import merge_model_call_capture_into_record
from nemo_gym.rollouts.rollout_recovery import (
    captured_model_calls,
    is_infrastructure_agent_timeout,
    is_server_fault_call,
)
from nemo_gym.rollouts.trajectory_builder import _build_trajectory_record
from nemo_gym.server_runtime.request_handling.request_context import install_request_context_isolation
from nemo_gym.server_runtime.request_handling.trace_context import install_trace_context_path
from nemo_gym.trajectory.model_call_record import ModelCallRecord
from tests.unit_tests.core.test_streamed_failure_reports import _keepalive_client


_KEEPALIVE_S = 0.005
# Longer than any test: a failure within the first interval arrives before the stream opens.
_FIRST_INTERVAL_S = 30.0
_ROLLOUT_ID = "0-0"
_REQUESTS = {
    "messages": ("/v1/messages", {"stream": True, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}),
}


def _model_failure(reason: str, event_id: str, status: int = 503) -> NgFailureEvent:
    """A failure event of the model boundary, as the model client builds one for an attempt."""
    return NgFailureEvent(
        boundary=FailureBoundary.MODEL,
        failure_kind="model_request_error",
        failure_reason=reason,
        operation="model_request",
        http_status=status,
        event_id=event_id,
    )


def _upstream_error(status: int) -> ClientResponseError:
    """The error that a reply of the backend with ``status`` raises."""
    error = ClientResponseError(MagicMock(real_url="http://engine.test/v1/chat/completions"), (), status=status)
    error.response_content = b'{"error": {"message": "refused"}}'
    return error


def _client_error(status: int) -> ClientResponseError:
    """The error that the model client raises for such a reply: its cause is the attempt that the client observed."""
    attempt = _model_failure("attempt failed", "attempt", status)
    observe_failure(attempt)
    error = _upstream_error(status)
    error.__cause__ = attempt
    return error


def _typed_failure() -> NgFailureEvent:
    """A failure of the model boundary with one cause."""
    failure = _model_failure("request failed", "final")
    failure.__cause__ = _model_failure("attempt failed", "cause")
    return failure


# Each failure is built inside the request, where the model client observes its attempts.
_FAILURES = {
    "422": lambda: _upstream_error(422),
    "429": lambda: _upstream_error(429),
    "client 422": lambda: _client_error(422),
    "timeout": lambda: TimeoutError("the backend did not answer"),
    "typed": _typed_failure,
    "http 409": lambda: HTTPException(status_code=409, detail="refused"),
    "http 504": lambda: HTTPException(status_code=504, detail="timed out"),
}


class _FailingModel(SimpleResponsesAPIModel):
    """A model server whose backend call fails, after the first keepalive event when the test waits for one."""

    config: BaseResponsesAPIModelConfig
    model_config = {"arbitrary_types_allowed": True}

    def _mints_response_ids(self) -> bool:
        return True

    async def _fail(self) -> None:
        if (keepalive_sent := getattr(self, "_keepalive_sent", None)) is not None:
            async with asyncio.timeout(30):
                await keepalive_sent.wait()
        raise self._failure()

    async def responses(self, body=Body()):
        await self._fail()

    async def chat_completions(self, body=Body()):
        await self._fail()


def _served_app(server: SimpleResponsesAPIModel) -> FastAPI:
    """The app of ``server`` inside the middlewares that ``SimpleServer.run_webserver`` installs, in its order."""
    app = server.setup_webserver()
    server.setup_exception_middleware(app)
    server.setup_cancellation_middleware(app)
    install_trace_context_path(app)
    install_request_context_isolation(app)
    return app


def _saved_row(
    tmp_path: Path,
    route: str,
    failure: str,
    *,
    keepalive: bool,
    after_keepalive: bool = False,
    row: dict | None = None,
) -> dict:
    """Send one streamed request whose backend call fails, and return the rollout row with its saved call.

    ``keepalive`` turns the keepalive events of the route on. ``after_keepalive`` lets the failure arrive after the
    first of them. The row is the one that collection saves: read back from its JSON text.
    """
    capture_dir = tmp_path / f"{route}-{failure}-{keepalive}-{after_keepalive}"
    interval = _KEEPALIVE_S if after_keepalive else _FIRST_INTERVAL_S
    settings = {"stream_keepalive_s": interval} if keepalive else {}
    global_config = {"observability_enabled": True, "model_call_capture_dir": str(capture_dir)}
    server = _FailingModel(
        config=BaseResponsesAPIModelConfig(host="0.0.0.0", port=8099, entrypoint="", name="", **settings),
        server_client=MagicMock(spec=ServerClient, global_config_dict=global_config),
    )
    object.__setattr__(server, "_failure", _FAILURES[failure])
    app = _served_app(server)
    client = _keepalive_client(server, app) if after_keepalive else TestClient(app, raise_server_exceptions=False)
    path, body = _REQUESTS[route]
    reply = client.post(f"/ng-rollout/{_ROLLOUT_ID}{path}", json=body)
    if after_keepalive:
        assert reply.status_code == 200, "the keepalive event opened the stream before the backend call failed"
    row = {"_ng_task_index": 0, "_ng_rollout_index": 0, **(row or {})}
    return json.loads(json.dumps(merge_model_call_capture_into_record(row, [capture_dir])))


def _saved_call(row: dict) -> dict:
    """The one saved call of ``row``."""
    [saved] = row["ng_model_call_capture"]["calls"]
    return saved


def _saved_failure(row: dict) -> dict:
    """What the saved call of ``row`` says about its failure, however the route reported it."""
    saved = _saved_call(row)
    [call] = captured_model_calls(row)
    status, upstream_status = saved["status_code"], saved["upstream_status_code"]
    return {
        "error_category": saved["error_category"],
        "server_fault": is_server_fault_call(call),
        # A reply with an error status relays the status of the backend. A stream that opened first keeps it apart.
        "backend_status": upstream_status if upstream_status is not None else status if (status or 0) >= 400 else None,
        "failure_events": saved["failure_report"]["events"],
    }


@pytest.mark.parametrize(
    ("failure", "category", "server_fault", "backend_status", "failure_id"),
    [
        ("422", "client_error", False, 422, None),
        ("429", "rate_limit", False, 429, None),
        ("client 422", "client_error", False, 422, "attempt"),
        ("timeout", "timeout", False, None, None),
        ("typed", "exception", True, None, "final"),
    ],
)
@pytest.mark.parametrize("route", list(_REQUESTS))
def test_a_failure_is_saved_alike_before_and_after_a_keepalive_event(
    tmp_path: Path,
    route: str,
    failure: str,
    category: str,
    server_fault: bool,
    backend_status: int | None,
    failure_id: str | None,
) -> None:
    early = [_saved_row(tmp_path, route, failure, keepalive=keepalive) for keepalive in (False, True)]
    late = _saved_row(tmp_path, route, failure, keepalive=True, after_keepalive=True)

    late_failure = _saved_failure(late)
    for row in early:
        assert late_failure == _saved_failure(row)
    assert (late_failure["error_category"], late_failure["server_fault"], late_failure["backend_status"]) == (
        category,
        server_fault,
        backend_status,
    )
    assert _saved_call(late)["status_code"] == 200, "the status that the client received before the failure"
    # The late call selects the failure's own event. An early HTTP error that the server answers selects none.
    assert _saved_call(late)["failure_report"]["failure_id"] == failure_id


@pytest.mark.parametrize(
    ("status", "category", "server_fault"), [(504, "timeout", True), (409, "client_error", False)]
)
@pytest.mark.parametrize("route", list(_REQUESTS))
def test_a_late_http_exception_keeps_its_category_without_a_status_of_the_backend(
    tmp_path: Path, route: str, status: int, category: str, server_fault: bool
) -> None:
    early = _saved_row(tmp_path, route, f"http {status}", keepalive=False)
    late = _saved_row(tmp_path, route, f"http {status}", keepalive=True, after_keepalive=True)
    early_call, late_call = _saved_call(early), _saved_call(late)

    assert late_call["error_category"] == early_call["error_category"] == category
    # Recovery decides alike for both calls, also under a rule for this status.
    by_status = FailureClassificationConfig(by_status_code={status: FailureClass.EVALUATION})
    for row in (early, late):
        [call] = captured_model_calls(row)
        assert is_server_fault_call(call) is server_fault
        assert is_infrastructure_agent_timeout(row | {"failure_kind": "agent_timeout"}) is server_fault
        assert is_server_fault_call(call, classification=by_status)
    # The status of an HTTPException is this server's own. The early reply carries it, and the late call saves it
    # as ``local_status_code``, apart from the status of the backend.
    assert (early_call["status_code"], early_call["local_status_code"]) == (status, None)
    saved_statuses = (late_call["status_code"], late_call["upstream_status_code"], late_call["local_status_code"])
    assert saved_statuses == (200, None, status)
    [trajectory_call] = _build_trajectory_record(late, late).model_calls
    assert trajectory_call.response_metadata.local_status_code == status


@pytest.mark.parametrize("route", list(_REQUESTS))
def test_a_late_typed_failure_stays_selected_in_the_saved_call(tmp_path: Path, route: str) -> None:
    episode = NgFailureEvent(boundary="resources_server", failure_kind="judge_failed", failure_reason="judge error")
    episode_fields = FailureReportRow.fields(report_for_current_request(episode))
    row = _saved_row(tmp_path, route, "typed", keepalive=True, after_keepalive=True, row=episode_fields)

    report = ModelCallRecord.model_validate(_saved_call(row)).failure_report
    assert report.failure_id == "final"
    assert report.events["final"].cause_id == "cause" and "cause" in report.events
    # The failure of a model call is an observation of the episode, whose own failure stays the selected one.
    episode_report = FailureReportRow.report(row)
    assert episode_report.failure_id == episode.event_id
    assert {"final", "cause"} <= set(episode_report.events)
