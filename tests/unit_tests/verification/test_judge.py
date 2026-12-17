# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest
from aiohttp import ClientResponseError
from pydantic import BaseModel, ConfigDict

from nemo_gym.core.episode_context import VERIFIER_INVOCATION_HEADER
from nemo_gym.core.typed_exceptions import NgFailureEvent
from nemo_gym.verification.judge import (
    JudgeError,
    _judge_retry_wait_s,
    call_judge,
    judge_error_to_raise,
    judge_failsafe,
    judge_provider_stop_for,
    judge_provider_stopped,
    normalize_math_judge_verdict,
    reraise_judge_errors,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[[ A=B ]]", "[[A=B]]"),
        ("[[ A != B ]]", "[[A!=B]]"),
        ("[[\nA\t! = B\n]]", "[[A!=B]]"),
        ("[[A=B]] then [[ A != B ]]", "[[A=B]] then [[A!=B]]"),
        ("An explanation with spaces: [[ A=B ]]", "An explanation with spaces: [[A=B]]"),
        ("A=B without brackets", "A=B without brackets"),
        ("[[A==B]] [[A≠B]] [[a=b]] [[A=C]]", "[[A==B]] [[A≠B]] [[a=b]] [[A=C]]"),
        ("[ [ A=B ] ]", "[ [ A=B ] ]"),
        ("", ""),
    ],
)
def test_normalize_math_judge_verdict(text: str, expected: str) -> None:
    assert normalize_math_judge_verdict(text) == expected


class _Req(BaseModel):
    model_config = ConfigDict(extra="allow")

    response: dict = {}


class _Verdict(BaseModel):
    verdict: str


def _client(*, status: int, body: bytes) -> MagicMock:
    """A ServerClient stand-in whose post() returns an aiohttp-shaped response."""
    resp = MagicMock(ok=status < 400, status=status)
    resp.read = AsyncMock(return_value=body)
    resp.content.read = AsyncMock(return_value=body)
    resp.raise_for_status = MagicMock(side_effect=RuntimeError(f"HTTP {status}"))
    return MagicMock(post=AsyncMock(return_value=resp))


async def _call(client) -> _Verdict:
    return await call_judge(client, server_name="judge", url_path="/v1/responses", json={}, response_model=_Verdict)


class TestCallJudge:
    @pytest.mark.asyncio
    async def test_success_parses_response_model(self) -> None:
        assert (await _call(_client(status=200, body=b'{"verdict": "CORRECT"}'))).verdict == "CORRECT"

    @pytest.mark.asyncio
    async def test_http_error_reported_as_http_not_validation_error(self) -> None:
        # A 401 body is not a valid _Verdict. Without the status check the failure
        # would surface as an opaque pydantic ValidationError on the error payload.
        with pytest.raises(NgFailureEvent, match="HTTP 401"):
            await _call(_client(status=401, body=b'{"error": {"code": "401"}}'))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "body", "kind"),
        [
            (
                422,
                b'{"error":{"message":"Budget has been exceeded!","type":"budget_exceeded","param":null,"code":"422"}}',
                "provider_quota_exhausted",
            ),
            (429, b'{"error": {"code": "insufficient_quota"}}', "provider_quota_exhausted"),
            (422, b'{"error": {"code": "unprocessable_entity", "message": "bad field"}}', "judge_failed"),
            # A 400 budget_exceeded is a short budget window, not a spent key: it stays a judge failure.
            (400, b'{"error": {"type": "budget_exceeded"}}', "judge_failed"),
        ],
        ids=["422-budget-exceeded", "429-insufficient-quota", "422-validation", "400-budget-window"],
    )
    async def test_a_spent_key_reply_stops_the_judge_without_a_retry(self, status, body, kind) -> None:
        client = _client(status=status, body=body)
        # As aiohttp raises it, so raise_for_status attaches the reply body.
        client.post.return_value.raise_for_status.side_effect = ClientResponseError(
            request_info=MagicMock(), history=(), status=status
        )
        with pytest.raises(NgFailureEvent) as raised:
            await reraise_judge_errors(_call(client))

        assert raised.value.failure_kind == kind
        if kind == "provider_quota_exhausted":
            assert client.post.await_count == 1

    @pytest.mark.asyncio
    async def test_transport_error_becomes_judge_error(self) -> None:
        with pytest.raises(NgFailureEvent, match="judge unreachable"):
            await _call(MagicMock(post=AsyncMock(side_effect=ConnectionError("judge unreachable"))))


class TestRunJudge:
    @pytest.mark.asyncio
    async def test_success_returns_result(self) -> None:
        async def ok():
            return "verdict"

        assert await reraise_judge_errors(ok()) == "verdict"

    @pytest.mark.asyncio
    async def test_exception_reraised_as_judge_error(self) -> None:
        async def boom():
            raise RuntimeError("judge timeout")

        with pytest.raises(NgFailureEvent, match="RuntimeError: judge timeout"):
            await reraise_judge_errors(boom())


class TestJudgeFailsafe:
    @pytest.mark.asyncio
    async def test_success_passes_through(self) -> None:
        async def verify(body):
            return {"reward": 1.0}

        assert await judge_failsafe(verify)(_Req()) == {"reward": 1.0}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("by_keyword", [False, True])
    async def test_judge_error_routed_to_sidecar(self, by_keyword: bool) -> None:
        async def verify(body):
            raise JudgeError("RuntimeError: judge 401")

        req = _Req(response={"final": "answer"})
        # FastAPI injects by keyword (kwargs["body"]); direct callers pass positionally.
        out = await (judge_failsafe(verify)(body=req) if by_keyword else judge_failsafe(verify)(req))
        data = orjson.loads(out.body)
        assert data["reward"] == 0.0
        assert data["mask_sample"] is True
        assert data["failure_kind"] == "judge_failed"
        assert data["failure_reason"] == "RuntimeError: judge 401"
        assert data["instance_config"]["mask_sample"] is True
        assert data["_ng_failure_class"] == "judge_failed"
        assert data["_ng_failure_judge_error"] == "RuntimeError: judge 401"
        # The model's final output is carried for a later judge-only replay.
        assert data["response"] == {"final": "answer"}
        # Transient: never terminal, so resume re-dispatches it.
        assert "_ng_failure_terminal" not in data

    @pytest.mark.asyncio
    async def test_placeholder_reward_is_the_callers(self) -> None:
        async def verify(body):
            raise JudgeError("judge 503")

        data = orjson.loads((await judge_failsafe(verify, placeholder_reward=3.0)(_Req(response={}))).body)
        assert (data["reward"], data["mask_sample"], data["_ng_failure_class"]) == (3.0, True, "judge_failed")

    @pytest.mark.asyncio
    async def test_unparseable_judge_error_keeps_its_kind_on_the_sidecar_row(self) -> None:
        async def verify(body):
            raise JudgeError("no verdict in 3 attempts", failure_kind="judge_unparseable")

        data = orjson.loads((await judge_failsafe(verify)(_Req(response={"final": "answer"}))).body)
        # The kind is the parser's; the routing class stays judge_failed, so --judge-failed-only re-judges it.
        assert (data["failure_kind"], data["_ng_failure_class"], data["mask_sample"]) == (
            "judge_unparseable",
            "judge_failed",
            True,
        )
        assert data["_ng_failure_judge_error"] == "no verdict in 3 attempts"
        assert data["_ng_failure_events"][data["_ng_failure_id"]]["failure_kind"] == "judge_unparseable"

    def test_judge_error_refuses_a_kind_no_parser_owns(self) -> None:
        with pytest.raises(ValueError, match="not a parser judge failure kind"):
            JudgeError("quota", failure_kind="provider_quota_exhausted")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("instance_config", [None, "invalid", {"task": "keep", "mask_sample": False}])
    async def test_mask_contract_overrides_request_defaults_without_mutation(self, instance_config) -> None:
        async def verify(body):
            raise JudgeError("judge offline " + "x" * 3000)

        request = _Req(
            response={"final": "answer"},
            mask_sample=False,
            failure_kind=None,
            instance_config=instance_config,
        )
        original = request.model_dump()
        data = orjson.loads((await judge_failsafe(verify)(request)).body)
        assert data["mask_sample"] is True and data["failure_kind"] == "judge_failed"
        assert data["instance_config"] == {
            **(instance_config if isinstance(instance_config, dict) else {}),
            "mask_sample": True,
        }
        assert data["failure_reason"].startswith("judge offline")
        assert len(data["failure_reason"]) == 2000
        assert data["_ng_failure_judge_error"] == data["failure_reason"]
        assert request.model_dump() == original


async def test_failsafe_keeps_judge_boundary_above_typed_model_cause():
    from nemo_gym.core.failure_records import FailureBoundary
    from nemo_gym.core.typed_exceptions import NgFailureEvent, failure_report_for

    original = NgFailureEvent(
        boundary=FailureBoundary.MODEL,
        failure_kind="model_request_error",
        failure_reason="provider refused",
        operation="model.request",
        http_status=401,
    )
    original_events = failure_report_for(original).events
    original_id = next(iter(original_events))

    async def rejected():
        raise original

    @judge_failsafe
    async def verify(body):
        await reraise_judge_errors(rejected())

    result = await verify(_Req(response={"saved": "answer"}))
    data = orjson.loads(result.body)
    assert data["failure_kind"] == "judge_failed"
    assert data["_ng_failure_class"] == "judge_failed"
    assert data["mask_sample"] is True
    assert data["response"] == {"saved": "answer"}
    events = data["_ng_failure_events"]
    boundary = events[data["_ng_failure_id"]]
    assert boundary.get("failure_kind") == "judge_failed" and boundary["boundary"] == "resources_server"
    assert events[original_id]["http_status"] == 401
    assert events[original_id]["failure_kind"] == "model_request_error"  # the cause keeps its own kind
    assert events[original_id] == original_events[original_id].model_dump(mode="json")


async def test_failsafe_preserves_specific_typed_judge_error_under_own_boundary():
    from nemo_gym.core.failure_records import FailureBoundary
    from nemo_gym.core.typed_exceptions import NgFailureEvent, failure_report_for

    original = NgFailureEvent(
        boundary=FailureBoundary.RESOURCES_SERVER,
        failure_kind="model_request_error",
        failure_reason="provider refused",
        operation="provider.request",
    )
    before = failure_report_for(original).events
    original_id = next(iter(before))

    @judge_failsafe
    async def verify(body):
        async def failed_call():
            raise original

        return await reraise_judge_errors(failed_call())

    data = orjson.loads((await verify(_Req())).body)
    assert data["failure_kind"] == "judge_failed"
    events = data["_ng_failure_events"]
    boundary = events[data["_ng_failure_id"]]
    assert boundary["failure_kind"] == "judge_failed"
    assert boundary["cause_id"] == original_id
    assert events[original_id] == before[original_id].model_dump(mode="json")


def test_judge_selector_does_not_swallow_other_canonical_failures():
    from nemo_gym.core.failure_records import FailureBoundary
    from nemo_gym.verification.judge import is_judge_failure

    for boundary, kind in [
        (FailureBoundary.MODEL, "judge_failed"),
        (FailureBoundary.RESOURCES_SERVER, "model_request_error"),
    ]:
        event = NgFailureEvent(boundary=boundary, failure_kind=kind, failure_reason="not a judge call")
        assert not is_judge_failure(event)


@pytest.mark.asyncio
async def test_a_judge_unparseable_event_is_a_judge_failure_and_keeps_its_kind():
    from nemo_gym.core.failure_records import FailureBoundary
    from nemo_gym.verification.judge import is_judge_failure

    event = NgFailureEvent(
        boundary=FailureBoundary.RESOURCES_SERVER, failure_kind="judge_unparseable", failure_reason="no verdict"
    )

    async def verify(body):
        raise event

    assert is_judge_failure(event)
    data = orjson.loads((await judge_failsafe(verify)(_Req(response={"final": "answer"}))).body)
    assert (data["failure_kind"], data["_ng_failure_class"], data["mask_sample"]) == (
        "judge_unparseable",
        "judge_failed",
        True,
    )


@pytest.mark.asyncio
async def test_judge_calls_use_enclosing_verifier_identity_even_on_failure():
    from nemo_gym.core.episode_context import verifier_invocation_context
    from nemo_gym.verification.judge import is_judge_failure

    client = _client(status=200, body=b'{"verdict":"CORRECT"}')
    await _call(client)
    assert "headers" not in client.post.call_args.kwargs
    with verifier_invocation_context("verify-one"):
        await _call(client)
        await _call(client)
        assert all(
            call.kwargs["headers"] == {VERIFIER_INVOCATION_HEADER: "verify-one"}
            for call in client.post.call_args_list[1:]
        )
        failed = _client(status=400, body=b'{"error":"rejected"}')
        # #5072 raises the judge's typed failure in place of JudgeError.
        with pytest.raises(NgFailureEvent, match="HTTP 400") as failure:
            await _call(failed)
        assert is_judge_failure(failure.value)
        assert failed.post.call_args.kwargs["headers"] == {VERIFIER_INVOCATION_HEADER: "verify-one"}
    await _call(client)
    assert "headers" not in client.post.call_args.kwargs


async def test_a_judge_failure_a_caller_retries_past_stays_an_observation():
    """A consumer that retries after a judge failure and then succeeds still reports that failure, once."""
    from nemo_gym.core.failure_transport import RequestFailureLog
    from nemo_gym.verification.judge import reraise_judge_errors

    async def unreachable():
        raise ConnectionError("judge unreachable")

    async def verdict():
        return "verdict"

    with RequestFailureLog.capture() as log:
        with pytest.raises(NgFailureEvent) as caught:
            await reraise_judge_errors(unreachable())
        # A canonical judge failure passed through again is the same event, not a second one.
        with pytest.raises(NgFailureEvent):
            await reraise_judge_errors(_raise(caught.value))
        assert await reraise_judge_errors(verdict()) == "verdict"
        report = log.reply_report(None)

    assert isinstance(caught.value.__cause__, ConnectionError)
    assert report.failure_id is None  # the request succeeded
    assert list(report.events) == [caught.value.event_id]


async def test_a_recovered_judge_failure_keeps_its_model_cause_in_the_success_report():
    """MODEL -> JUDGE: the observation a successful retry leaves names the model failure as the judge's cause."""
    from nemo_gym.core.failure_records import FailureBoundary
    from nemo_gym.core.failure_transport import RequestFailureLog
    from nemo_gym.verification.judge import reraise_judge_errors

    model = NgFailureEvent(
        boundary=FailureBoundary.MODEL, failure_kind="model_request_error", failure_reason="model refused"
    )

    async def verdict():
        return "verdict"

    with RequestFailureLog.capture() as log:
        with pytest.raises(NgFailureEvent) as caught:
            await reraise_judge_errors(_raise(model))
        assert await reraise_judge_errors(verdict()) == "verdict"
        report = log.reply_report(None)

    judge = caught.value
    assert judge is not model and judge.__cause__ is model
    assert report.failure_id is None
    assert set(report.events) == {judge.event_id, model.event_id}
    assert report.events[judge.event_id].cause_id == model.event_id


async def test_a_parser_judge_error_is_not_observed():
    from nemo_gym.core.failure_transport import RequestFailureLog
    from nemo_gym.verification.judge import reraise_judge_errors

    with RequestFailureLog.capture() as log:
        with pytest.raises(JudgeError):
            await reraise_judge_errors(_raise(JudgeError("no verdict tag")))
        assert log.reply_report(None).events == {}


async def _raise(error: BaseException):
    raise error


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [False, True])
async def test_call_judge_preserves_optional_transport_timeout(explicit):
    from aiohttp import ClientTimeout

    client = _client(status=200, body=b'{"verdict": "CORRECT"}')
    timeout = ClientTimeout(total=17) if explicit else None
    await call_judge(
        client, server_name="judge", url_path="/v1/responses", json={}, response_model=_Verdict, timeout=timeout
    )
    kwargs = client.post.call_args.kwargs
    if explicit:
        assert kwargs["timeout"] is timeout
    else:
        assert "timeout" not in kwargs


@pytest.fixture(autouse=True)
def judge_backoffs(monkeypatch) -> list[int]:
    """The failed attempts ``call_judge`` backed off after; the waits themselves are skipped."""
    backoffs: list[int] = []

    def no_wait(attempt: int) -> float:
        backoffs.append(attempt)
        return 0.0

    monkeypatch.setattr("nemo_gym.verification.judge._judge_retry_wait_s", no_wait)
    return backoffs


def _http_reply(status: int, body: bytes = b'{"error": "unavailable"}') -> MagicMock:
    """An aiohttp-shaped reply whose ``raise_for_status`` raises the ``ClientResponseError`` aiohttp raises."""
    from aiohttp import ClientResponseError, RequestInfo
    from multidict import CIMultiDict, CIMultiDictProxy
    from yarl import URL

    url = URL("http://judge.example.invalid/v1/responses")
    info = RequestInfo(url=url, method="POST", headers=CIMultiDictProxy(CIMultiDict()), real_url=url)
    resp = MagicMock(ok=status < 400, status=status)
    resp.read = AsyncMock(return_value=body)
    resp.content.read = AsyncMock(return_value=body)
    resp.raise_for_status = MagicMock(side_effect=ClientResponseError(info, (), status=status, message="judge error"))
    return resp


def _judge(*replies) -> MagicMock:
    return MagicMock(post=AsyncMock(side_effect=list(replies)))


def _attempts(report) -> list:
    """The judge-call attempt events of ``report``, in attempt order."""
    events = [e for e in report.events.values() if e.operation == "judge.request" and e.attempt_id]
    return sorted(events, key=lambda e: int(e.attempt_id.rsplit("-", 1)[1]))


def _graded_verify(client):
    @judge_failsafe
    async def verify(body):
        verdict = await _call(client)
        return {"reward": 1.0 if verdict.verdict == "CORRECT" else 0.0}

    return verify


async def test_a_judge_that_answers_after_two_503s_scores_the_row_and_keeps_both_failed_attempts(judge_backoffs):
    from nemo_gym.core.failure_transport import RequestFailureLog

    client = _judge(_http_reply(503), _http_reply(503), _http_reply(200, b'{"verdict": "CORRECT"}'))
    with RequestFailureLog.capture() as log:
        row = await _graded_verify(client)(_Req())
        observed = log.reply_report(None)

    assert row == {"reward": 1.0}
    assert client.post.await_count == 3
    assert judge_backoffs == [1, 2]
    attempts = _attempts(observed)
    operation_id = attempts[0].operation_id
    assert [(e.attempt_id, e.http_status, e.failure_kind) for e in attempts] == [
        (f"{operation_id}-1", 503, "judge_failed"),
        (f"{operation_id}-2", 503, "judge_failed"),
    ]
    assert observed.failure_id is None  # the request succeeded


async def test_three_503s_mask_the_row_and_journal_all_three_attempts(judge_backoffs):
    from nemo_gym.core.failure_transport import FailureReportRow, RequestFailureLog

    client = _judge(_http_reply(503), _http_reply(503), _http_reply(503))
    with RequestFailureLog.capture() as log:
        reply = await _graded_verify(client)(_Req(response={"saved": "answer"}))
        observed = log.reply_report(None)

    row = orjson.loads(reply.body)
    assert (row["reward"], row["mask_sample"], row["failure_kind"]) == (0.0, True, "judge_failed")
    assert row["response"] == {"saved": "answer"}
    assert client.post.await_count == 3
    assert judge_backoffs == [1, 2]
    # Collection saves the row's own report merged with the observations its reply forwarded.
    saved = FailureReportRow.report(FailureReportRow.merged_into(dict(row), observed))
    attempts = _attempts(saved)
    assert [e.http_status for e in attempts] == [503, 503, 503]
    assert len({e.operation_id for e in attempts}) == 1
    assert saved.failure_id == attempts[-1].event_id  # the last attempt is the row's failure


async def test_a_400_masks_the_row_after_one_attempt(judge_backoffs):
    from nemo_gym.core.failure_transport import RequestFailureLog

    client = _judge(_http_reply(400), _http_reply(200, b'{"verdict": "CORRECT"}'))
    with RequestFailureLog.capture() as log:
        row = orjson.loads((await _graded_verify(client)(_Req())).body)
        observed = log.reply_report(None)

    assert row["mask_sample"] is True and row["failure_kind"] == "judge_failed"
    assert client.post.await_count == 1
    assert judge_backoffs == []
    assert [e.http_status for e in _attempts(observed)] == [400]


@pytest.mark.parametrize(
    ("status", "attempts"), [(408, 3), (429, 3), (500, 3), (502, 3), (504, 3), (401, 1), (403, 1), (404, 1), (422, 1)]
)
async def test_only_408_429_and_5xx_replies_are_tried_again(status: int, attempts: int):
    client = _judge(*(_http_reply(status) for _ in range(3)))
    with pytest.raises(NgFailureEvent) as failure:
        await _call(client)

    assert client.post.await_count == attempts
    assert failure.value.http_status == status
    assert failure.value.attempt_id.endswith(f"-{attempts}")


async def test_a_timeout_and_a_lost_connection_are_tried_again():
    import asyncio

    client = _judge(asyncio.TimeoutError(), ConnectionResetError("reset"), _http_reply(200, b'{"verdict": "CORRECT"}'))
    assert (await _call(client)).verdict == "CORRECT"
    assert client.post.await_count == 3


async def test_an_unparseable_reply_is_not_tried_again():
    client = _judge(_http_reply(200, b'{"no": "verdict"}'), _http_reply(200, b'{"verdict": "CORRECT"}'))
    with pytest.raises(NgFailureEvent, match="ValidationError"):
        await _call(client)
    assert client.post.await_count == 1


def test_the_backoff_is_full_jitter_exponential_and_capped(monkeypatch):
    from nemo_gym.verification import judge

    monkeypatch.setattr(judge.random, "uniform", lambda low, high: (low, high))
    assert [_judge_retry_wait_s(attempt) for attempt in (1, 2, 3, 4, 5, 6)] == [
        (0, 2.0),
        (0, 4.0),
        (0, 8.0),
        (0, 16.0),
        (0, 30.0),
        (0, 30.0),
    ]


def test_a_row_raises_a_cancellation_then_a_judge_provider_stop_then_its_first_error():
    import asyncio

    from nemo_gym.core.failure_kinds import JUDGE_FAILED, PROVIDER_QUOTA_EXHAUSTED
    from nemo_gym.core.failure_records import FailureBoundary

    failed = NgFailureEvent(
        boundary=FailureBoundary.RESOURCES_SERVER, failure_kind=JUDGE_FAILED, failure_reason="judge failed"
    )
    stop = judge_provider_stopped("budget exceeded", failure_kind=PROVIDER_QUOTA_EXHAUSTED, operation="judge.request")
    bug = ValueError("bug")
    cancelled = asyncio.CancelledError()
    assert judge_error_to_raise([failed, stop]) is stop
    assert judge_error_to_raise([stop, failed]) is stop
    assert judge_error_to_raise([failed, stop, cancelled]) is cancelled
    assert judge_error_to_raise([bug, failed]) is bug


@pytest.mark.parametrize(
    ("status", "body", "stops"),
    [
        (422, b'{"error": {"type": "budget_exceeded", "message": "Budget has been exceeded!"}}', True),
        (429, b'{"error": {"code": "insufficient_quota"}}', True),
        (429, b'{"error": {"code": "rate_limit_exceeded"}}', False),
        (400, b'{"error": {"type": "budget_exceeded"}}', False),
    ],
    ids=["422-budget-exceeded", "429-insufficient-quota", "429-rate-limit", "400-budget-window"],
)
def test_a_handler_that_owns_its_judge_call_gets_a_stop_only_for_a_spent_key(status, body, stops):
    error = ClientResponseError(request_info=MagicMock(), history=(), status=status)
    error.response_content = body

    stop = judge_provider_stop_for(error)

    if stops:
        assert stop.failure_kind == "provider_quota_exhausted"
        assert stop.__cause__ is error
    else:
        assert stop is None


def test_judge_provider_stop_for_keeps_a_stop_and_ignores_an_error_without_a_reply():
    import asyncio

    from nemo_gym.core.failure_kinds import PROVIDER_QUOTA_EXHAUSTED

    stop = judge_provider_stopped("budget exceeded", failure_kind=PROVIDER_QUOTA_EXHAUSTED, operation="judge.request")
    assert judge_provider_stop_for(stop) is stop
    assert judge_provider_stop_for(RuntimeError("HTTP 429")) is None
    assert judge_provider_stop_for(asyncio.CancelledError()) is None


@pytest.mark.parametrize(
    ("code", "kind"),
    [("insufficient_quota", "provider_quota_exhausted"), ("rate_limit_exceeded", "judge_failed")],
    ids=["spent-key", "rate-limit"],
)
async def test_an_openai_sdk_judge_names_a_spent_key_apart_from_a_rate_limit(code: str, kind: str):
    """The OpenAI SDK keeps a failed reply's body on the error's response; the spent-key check reads it there."""
    import httpx
    import openai

    def reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "refused", "type": code, "code": code}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
        sdk = openai.AsyncOpenAI(
            api_key="unused",  # pragma: allowlist secret
            base_url="http://judge.example.invalid/v1",
            max_retries=0,
            http_client=http,
        )
        with pytest.raises(NgFailureEvent) as raised:
            await reraise_judge_errors(
                sdk.chat.completions.create(model="judge", messages=[{"role": "user", "content": "grade"}])
            )

    assert raised.value.failure_kind == kind
    assert isinstance(raised.value.__cause__, openai.RateLimitError)


async def test_a_spent_key_after_a_503_is_the_rows_failure_and_keeps_the_calls_attempt_identity(judge_backoffs):
    """The stop is the call's last attempt: one operation ID, both attempt IDs and both statuses reach the row."""
    from nemo_gym.core.failure_transport import FailureReportRow, RequestFailureLog

    client = _judge(_http_reply(503), _http_reply(429, b'{"error": {"code": "insufficient_quota"}}'))
    with RequestFailureLog.capture() as log:
        reply = await _graded_verify(client)(_Req(response={"saved": "answer"}))
        observed = log.reply_report(None)

    row = orjson.loads(reply.body)
    assert (row["mask_sample"], row["failure_kind"]) == (True, "provider_quota_exhausted")
    assert client.post.await_count == 2 and judge_backoffs == [1]
    saved = FailureReportRow.report(FailureReportRow.merged_into(dict(row), observed))
    attempts = _attempts(saved)
    operation_id = attempts[0].operation_id
    assert [(e.operation_id, e.attempt_id, e.http_status, e.failure_kind) for e in attempts] == [
        (operation_id, f"{operation_id}-1", 503, "judge_failed"),
        (operation_id, f"{operation_id}-2", 429, "provider_quota_exhausted"),
    ]
    assert saved.failure_id == attempts[-1].event_id
